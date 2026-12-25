"""Tests of the lean path's self-snapshot deep target (``self_target_at``, CPU).

``FR_SELF_TARGET_AT``: at a fraction of the wall-clock budget the online encoder is
copied into a frozen snapshot, whose output (from the unmasked input) the decoder's aux
head then predicts at the decoded tokens, on top of the v1.3 losses.
"""

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from olmoearth_pretrain.datatypes import MaskValue
from olmoearth_pretrain.train import time_budget
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from olmoearth_pretrain.train.lean.self_target import (
    build_snapshot_encoder,
    decoded_rows,
    instance_norm_tokens,
    rows_mse,
)
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    compact_dir,
    make_loader,
)
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
    step,
)

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
sys.path.insert(0, str(FAST_RECIPE))

import lean_bench  # noqa: E402
import recipe_common as rc  # noqa: E402

EXACT = {"skip_unused_tokens": True, "supervision_direct": True}
SENSORS = ("sentinel2_l2a", "sentinel1", "landsat")


def tiny_model(head: bool) -> Any:
    """The tiny v1.3 model of the lean tests (2 encoder blocks), with the aux head or not."""
    common = lean_bench.common_components("self_target_test")
    config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    if head:
        encoder = config.encoder_config
        config.aux_target_head_dim = (
            encoder.output_embedding_size or encoder.embedding_size
        )
    torch.manual_seed(0)
    model = config.build()
    model.encoder.blocks = model.encoder.blocks[:2]
    return model


def lean_module(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    model: Any,
    **flags: Any,
) -> tuple[Any, Any]:
    """The lean module (eager, fp32, CPU) on ``model``, bucket 0 prepared; a batch."""
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("self_target_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    loader = make_loader(compact_dir, [bucket], batch=4)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False, **flags).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    module._state(0)
    return module, next(iter(loader))


def perturb(module: nn.Module, seed: int) -> None:
    """Move every parameter (a stand-in for training steps)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(0.01 * torch.randn(p.shape, generator=gen))


def switch(module: Any) -> None:
    """Take the snapshot, then prepare the bucket's self step (its warm-up draws)."""
    module.start_self_target()
    module._state(0)


# ------------------------------------------------------------------ pieces


def test_instance_norm_matches_numpy() -> None:
    """Per sample and channel over the valid tokens; samples without any keep values."""
    rng = np.random.default_rng(0)
    x = rng.normal(2.0, 3.0, size=(5, 3, 4, 2, 6)).astype(np.float32)
    valid = rng.random((5, 3, 4, 2)) > 0.3
    valid[4] = False
    got = instance_norm_tokens(torch.from_numpy(x), torch.from_numpy(valid)).numpy()
    for b in range(4):
        rows = x[b][valid[b]]
        mean, var = rows.mean(0), rows.var(0)
        want = (x[b] - mean) / np.sqrt(var + 1e-5)
        np.testing.assert_allclose(got[b], want, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got[4], x[4] * (1 / np.sqrt(1e-5)), rtol=1e-5)


def test_decoded_rows_and_mse() -> None:
    """Decoded tokens first (stable), up to the bound; the MSE over decoded rows."""
    masks = torch.tensor([[0, 2, 1, 2, 3, 2], [2, 0, 0, 0, 1, 1]])
    order = decoded_rows(masks, 4)
    assert order.tolist() == [[1, 3, 5, 0], [0, 1, 2, 3]]
    assert decoded_rows(masks, 9).shape == (2, 6)
    torch.manual_seed(0)
    pred, tgt = torch.randn(2, 4, 3), torch.randn(2, 4, 3)
    rows = masks.gather(1, order)
    decoded = rows == MaskValue.DECODER.value
    want = (pred - tgt).square().mean(-1)[decoded].mean()
    torch.testing.assert_close(rows_mse(pred, tgt, rows), want)


def assembled(module: Any, batch: Any) -> Any:
    """A loader batch assembled and masked by the module's assembler (seed 0)."""
    data = batch.data
    torch.manual_seed(0)
    return module._assembler(
        data.raw,
        data.col0,
        data.slots,
        data.valid_mt,
        data.present,
        data.timestamps,
        patch_size=data.bucket.patch_size,
        grid=data.bucket.grid,
    )


def unmasked_sensors(module: Any, batch: Any) -> tuple[Any, int]:
    """A batch assembled by the module, unmasked, the decode-only maps left out."""
    sample = assembled(module, batch).unmask()
    drop: dict[str, None] = {}
    for name in sample.modalities:
        if name not in SENSORS:
            drop[name] = None
            drop[f"{name}_mask"] = None
    return type(sample)(**{**sample._asdict(), **drop}), batch.data.bucket.patch_size


@pytest.mark.parametrize(("depth", "avg"), [(None, 1), (1, 1), (2, 2), (None, 2)])
def test_snapshot_output_is_the_layer_target(
    compact_dir: Path,  # noqa: F811
    depth: int | None,
    avg: int,
    highest_precision: None,  # noqa: F811
) -> None:
    """The snapshot's tokens are the (cut) encoder's eval output, or the layer average.

    ``avg == 1``: the online encoder's own output (eval mode: no drop path, no band
    dropout) with its blocks cut to ``depth``. ``avg > 1``: the blocks' result is the
    mean of the last ``avg`` blocks' outputs, each layer-normalized without affine.
    """
    module, batch = lean_module(compact_dir, LeanBucket(2, 3, 5, 1), tiny_model(False))
    encoder = module.model.encoder
    perturb(encoder, 3)
    snapshot = build_snapshot_encoder(encoder, depth, avg)
    kept = depth or len(encoder.blocks)
    assert snapshot.attention_pooler is None and len(snapshot.blocks) == kept
    assert all(not p.requires_grad for p in snapshot.parameters())
    assert snapshot.training and encoder.patch_embeddings.band_dropout_rate >= 0
    sample, patch_size = unmasked_sensors(module, batch)
    got = snapshot(sample, patch_size=patch_size)["tokens_and_masks"]
    if avg == 1:
        reference = copy.deepcopy(encoder).eval()
        reference.blocks = nn.ModuleList(list(reference.blocks)[:kept])
        want = reference(sample, patch_size=patch_size)["tokens_and_masks"]
        assert got.modalities == want.modalities == list(SENSORS)
        for name in SENSORS:
            torch.testing.assert_close(getattr(got, name), getattr(want, name))
        return
    outputs: list[torch.Tensor] = []
    returned: list[torch.Tensor] = []
    hooks = [
        blk.register_forward_hook(lambda m, a, out: outputs.append(out))
        for blk in snapshot.blocks
    ]
    apply_blocks = snapshot._apply_blocks

    def recording(*args: Any) -> Any:
        result = apply_blocks(*args)
        returned.append(result[0])
        return result

    snapshot._apply_blocks = recording  # type: ignore[method-assign,assignment]
    snapshot(sample, patch_size=patch_size)
    for hook in hooks:
        hook.remove()
    assert len(outputs) == kept and len(returned) == 1
    normed = [torch.nn.functional.layer_norm(o, o.shape[-1:]) for o in outputs[-avg:]]
    torch.testing.assert_close(returned[0], sum(n / avg for n in normed))


# ------------------------------------------------------------------ the module


def test_default_off_builds_nothing(compact_dir: Path) -> None:  # noqa: F811
    """Off: no snapshot, no aux head, no extra state, metric names as before."""
    module, _ = lean_module(compact_dir, LeanBucket(2, 3, 5, 1), tiny_model(False))
    assert module.self_target_at is None and module.snapshot_encoder is None
    assert module.model.aux_target_head is None
    assert not module._self_states and not module._head_params
    assert not any(n.startswith("self_target") for n in module._states[0].metric_names)
    with pytest.raises(ValueError, match="aux_target_head_dim"):
        lean_module(
            compact_dir, LeanBucket(2, 3, 5, 1), tiny_model(False), self_target_at=0.5
        )


def test_head_keeps_the_other_weights() -> None:
    """The aux head is built from a forked RNG: every other weight is the same."""
    with_head = dict(tiny_model(True).named_parameters())
    without = dict(tiny_model(False).named_parameters())
    extra = set(with_head) - set(without)
    assert extra and all(n.startswith("aux_target_head.") for n in extra)
    for name, p in without.items():
        assert torch.equal(p, with_head[name]), name


@pytest.mark.parametrize("graph_owned_grads", [False, True])
def test_before_the_switch_is_the_plain_step(
    compact_dir: Path,  # noqa: F811
    graph_owned_grads: bool,
    highest_precision: None,  # noqa: F811
) -> None:
    """On, before the switch: bitwise the step without the option; no head gradient."""
    bucket = LeanBucket(2, 3, 5, 1)
    flags = {**EXACT, "graph_owned_grads": graph_owned_grads}
    plain, batch = lean_module(compact_dir, bucket, tiny_model(False), **flags)
    on, _ = lean_module(
        compact_dir, bucket, tiny_model(True), self_target_at=0.5, **flags
    )
    out_p, grads_p = step(plain, batch)
    out_o, grads_o = step(on, batch)
    assert on._states[0].metric_names == plain._states[0].metric_names
    assert torch.equal(out_p, out_o)
    assert len(grads_p) == len(grads_o)
    for a, b in zip(grads_p, grads_o):
        assert torch.equal(a, b)
    assert all(p.grad is None for p in on._head_params)


@pytest.mark.parametrize("graph_owned_grads", [False, True])
def test_switch_copies_the_encoder_and_freezes_it(
    compact_dir: Path,  # noqa: F811
    graph_owned_grads: bool,
) -> None:
    """The switch copies every online weight exactly; the snapshot never trains.

    Not in the model or the optimizer, no gradients, no shared memory, and unchanged
    by later online updates and optimizer steps.
    """
    module, batch = lean_module(
        compact_dir,
        LeanBucket(2, 3, 5, 1),
        tiny_model(True),
        self_target_at=0.5,
        graph_owned_grads=graph_owned_grads,
        **EXACT,
    )
    snapshot = module.snapshot_encoder
    online = dict(module.model.encoder.named_parameters())
    perturb(module.model.encoder, 1)
    named = dict(snapshot.named_parameters())
    assert named and set(named) <= set(online)
    assert not any(n.startswith("attention_pooler") for n in named)
    assert any(not torch.equal(p, online[n]) for n, p in named.items())
    switch(module)
    assert module._self_target_active
    model_ids = {id(p) for p in module.model.parameters()}
    optim_ids = {id(p) for g in module.optimizer.param_groups for p in g["params"]}
    for name, p in named.items():
        assert torch.equal(p, online[name]), name
        assert p.data_ptr() != online[name].data_ptr()
        assert not p.requires_grad and id(p) not in model_ids | optim_ids
    frozen = {n: p.clone() for n, p in named.items()}
    step(module, batch)
    assert all(p.grad is None for p in snapshot.parameters())
    module.optimizer.step()
    perturb(module.model.encoder, 2)
    step(module, batch)
    for name, p in snapshot.named_parameters():
        assert torch.equal(p, frozen[name]), name
    module.start_self_target()  # a no-op once on
    for name, p in snapshot.named_parameters():
        assert torch.equal(p, frozen[name]), name


@pytest.mark.parametrize("graph_owned_grads", [False, True])
@pytest.mark.parametrize("loss", ["pd", "mse"])
def test_loss_term_only_after_the_switch(
    compact_dir: Path,  # noqa: F811
    graph_owned_grads: bool,
    loss: str,
    highest_precision: None,  # noqa: F811
) -> None:
    """Before: no term, no head gradient. After: the term, the head trains.

    The logged v1.3 loss is unchanged by the switch (same weights, same draws); the
    gradients change; the term is finite and positive; the optimizer steps the head
    only after the switch.
    """
    module, batch = lean_module(
        compact_dir,
        LeanBucket(2, 3, 5, 1),
        tiny_model(True),
        self_target_at=0.5,
        self_target_loss=loss,
        graph_owned_grads=graph_owned_grads,
        **EXACT,
    )
    perturb(module.model.encoder, 4)
    out_before, grads_before = step(module, batch)
    names_before = module._states[0].metric_names
    assert not any(n.startswith("self_target") for n in names_before)
    assert all(p.grad is None for p in module._head_params)
    head_before = [p.clone() for p in module._head_params]
    module.optimizer.step()
    for p, before in zip(module._head_params, head_before):
        assert torch.equal(p, before) and p not in module.optimizer.state
    module.optimizer.zero_grad(set_to_none=False)

    switch(module)
    out_after, grads_after = step(module, batch)
    names_after = module._self_states[0].metric_names
    assert sorted(names_after) == sorted([*names_before, "self_target/loss"])
    values = dict(zip(names_after, out_after))
    term = float(values["self_target/loss"])
    assert np.isfinite(term) and term > 0
    main = names_before[0]
    # (The optimizer step above moved the weights: compare a fresh pair instead.)
    del out_before, grads_before
    assert all(p.grad is not None for p in module._head_params)
    assert all(torch.isfinite(p.grad).all() for p in module._head_params)
    assert any(p.grad.abs().sum() > 0 for p in module._head_params)
    head = [p.clone() for p in module._head_params]
    module.optimizer.step()
    assert any(not torch.equal(p, h) for p, h in zip(module._head_params, head))
    assert np.isfinite(float(values[main]))


def test_the_switch_adds_only_the_term(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """Same weights and draws: the logged v1.3 losses equal those before the switch.

    The step after the switch = the step before + the weighted term: its backward
    differs only by the term's gradient (here: not zero for the encoder).
    """
    bucket = LeanBucket(2, 3, 5, 1)
    module, batch = lean_module(
        compact_dir, bucket, tiny_model(True), self_target_at=0.5, **EXACT
    )
    perturb(module.model.encoder, 5)
    # Prepare the self step first, so both steps start from the same RNG state.
    module._self_state(0)
    out_before, grads_before = step(module, batch)
    module.start_self_target()
    out_after, grads_after = step(module, batch)
    names = module._states[0].metric_names
    after = dict(zip(module._self_states[0].metric_names, out_after))
    for i, name in enumerate(names):
        torch.testing.assert_close(after[name], out_before[i], rtol=1e-6, atol=1e-6)
    assert len(grads_after) == len(grads_before)
    encoder_ids = {id(p) for p in module.model.encoder.parameters()}
    changed = [
        not torch.equal(a, b)
        for p, a, b in zip(module._grad_params, grads_before, grads_after)
        if id(p) in encoder_ids
    ]
    assert any(changed)


def test_batch_fraction_scores_the_first_samples(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """``self_target_batch_frac``: the term of the batch's first samples only."""
    bucket = LeanBucket(2, 3, 5, 1)
    module, batch = lean_module(
        compact_dir,
        bucket,
        tiny_model(True),
        self_target_at=0.5,
        self_target_batch_frac=0.5,
        **EXACT,
    )
    perturb(module.model.encoder, 7)
    switch(module)
    state = module._self_states[0]
    sample = assembled(module, batch)
    module._active_bounds = state.bounds
    try:
        with torch.no_grad():
            decoded = module.model_forward(
                sample,
                bucket.patch_size,
                module.token_exit_cfg,
                location_query_patch_size=bucket.query_patch_size,
                max_length_of_unmasked_tokens=state.bounds.encoder,
                max_length_of_decoded_tokens=state.bounds.decoder,
            )[2]
            half = module._self_target_term(
                sample, decoded, state.bounds, bucket.patch_size
            )
            module.self_target_batch_frac = 1.0
            full = module._self_target_term(
                sample, decoded, state.bounds, bucket.patch_size
            )

            def first(x: Any) -> Any:
                return type(x)(
                    **{k: None if v is None else v[:2] for k, v in x._asdict().items()}
                )

            want = module._self_target_term(
                first(sample), first(decoded), state.bounds, bucket.patch_size
            )
    finally:
        module._active_bounds = None
    assert decoded.batch_size == 4
    torch.testing.assert_close(half, want)
    assert not torch.allclose(half, full)
    with pytest.raises(ValueError, match="batch_frac"):
        lean_module(
            compact_dir,
            bucket,
            tiny_model(True),
            self_target_at=0.5,
            self_target_batch_frac=0.0,
        )


def test_trigger_follows_the_time_budget_progress(
    compact_dir: Path,  # noqa: F811
) -> None:
    """``train_batch`` switches at the first step whose published progress >= at."""
    module, batch = lean_module(
        compact_dir, LeanBucket(2, 3, 5, 1), tiny_model(True), self_target_at=0.4
    )
    recorded: list[tuple[str, Any]] = []
    module._trainer.record_metric = lambda name, value, *a, **k: recorded.append(
        (name, value)
    )
    time_budget._reset_state()
    try:
        time_budget._STATE["progress"] = 0.39
        module.train_batch(batch)
        assert not module._self_target_active
        assert ("self_target/active", 0.0) in recorded
        time_budget._STATE["progress"] = 0.41
        module.train_batch(batch)
        assert module._self_target_active
        assert ("self_target/active", 1.0) in recorded
        assert any(name == "self_target/loss" for name, _ in recorded)
    finally:
        time_budget._reset_state()


def test_with_compile_glue(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """After the switch, compile_glue gives the eager step's numbers (and before).

    The self step reuses the base step's compiled graphs: no new Dynamo graph.
    """
    from torch._dynamo.utils import counters

    bucket = LeanBucket(2, 2, 4, 1)
    flags = {**EXACT, "glue_rewrites": True, "self_target_at": 0.5}
    plain, batch = lean_module(compact_dir, bucket, tiny_model(True), **flags)
    compiled, _ = lean_module(
        compact_dir, bucket, tiny_model(True), compile_glue=True, **flags
    )
    for module in (plain, compiled):
        perturb(module.model.encoder, 6)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    graphs = counters["stats"]["unique_graphs"]
    assert graphs > 0
    for module in (plain, compiled):
        module._self_state(0)
        module.start_self_target()
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    assert counters["stats"]["unique_graphs"] == graphs
    assert plain._self_states[0].metric_names == compiled._self_states[0].metric_names
    assert "self_target/loss" in plain._self_states[0].metric_names
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)


def test_recipe_reads_the_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR_SELF_TARGET_*: unset off (no head); set: the head and the module fields."""
    import lean_common as lc

    common = lean_bench.common_components("self_target_test")
    for name in (
        "FR_SELF_TARGET_AT",
        "FR_SELF_TARGET_W",
        "FR_SELF_TARGET_DEPTH",
        "FR_SELF_TARGET_AVG",
        "FR_SELF_TARGET_NORM",
        "FR_SELF_TARGET_LOSS",
        "FR_SELF_TARGET_TAU",
        "FR_SELF_TARGET_FRAC",
        "FR_SELF_TARGET_CAPTURE",
    ):
        monkeypatch.delenv(name, raising=False)
    config: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.self_target_at is None
    model_config = rc.build_v13_sized_model_config(common, "small_shallow_decoder", 384)
    assert model_config.aux_target_head_dim is None
    monkeypatch.setenv("FR_SELF_TARGET_AT", "0.5")
    monkeypatch.setenv("FR_SELF_TARGET_W", "0.25")
    monkeypatch.setenv("FR_SELF_TARGET_DEPTH", "8")
    monkeypatch.setenv("FR_SELF_TARGET_AVG", "4")
    monkeypatch.setenv("FR_SELF_TARGET_LOSS", "mse")
    monkeypatch.setenv("FR_SELF_TARGET_CAPTURE", "switch")
    monkeypatch.setenv("FR_SELF_TARGET_FRAC", "0.5")
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.self_target_batch_frac == 0.5
    assert (
        config.self_target_at,
        config.self_target_weight,
        config.self_target_depth,
        config.self_target_layer_avg,
        config.self_target_norm,
        config.self_target_loss,
        config.self_target_tau,
        config.self_target_capture,
    ) == (0.5, 0.25, 8, 4, "instance", "mse", 0.1, "switch")
    model_config = rc.build_v13_sized_model_config(common, "small_shallow_decoder", 384)
    assert model_config.aux_target_head_dim == 384
    monkeypatch.setenv("FR_SELF_TARGET_AT", "1.5")
    with pytest.raises(ValueError):
        lc.build_train_module_config(common, 128, 2e-4, 100)
