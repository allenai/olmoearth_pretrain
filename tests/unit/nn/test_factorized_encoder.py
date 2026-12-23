"""Tests of the factorized encoder (CPU): shapes, masking, layouts, evals, lean steps."""

import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.evals.eval_wrapper import get_eval_wrapper
from olmoearth_pretrain.evals.task_types import TaskType
from olmoearth_pretrain.nn.factorized_encoder import (
    FactorizedEncoder,
    FactorizedEncoderConfig,
)
from olmoearth_pretrain.nn.flexi_vit import AttentionPoolerConfig, EncoderConfig
from olmoearth_pretrain.nn.latent_mim import FrozenTargetProjection
from olmoearth_pretrain.nn.pooling import PoolingType
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    compact_dir,
    make_loader,
    restore_matmul_precision,
    tokenization,
)

REPO = Path(__file__).resolve().parents[3]
INPUTS = ["sentinel2_l2a", "sentinel1", "landsat"]
ENC, TGT, DEC, MIS = (v.value for v in MaskValue)


def small_encoder(**cell_kwargs: Any) -> FactorizedEncoder:
    """A small factorized encoder over S2 + S1 + Landsat (v1.3 settings, small widths)."""
    torch.manual_seed(0)
    base = EncoderConfig(
        supported_modality_names=INPUTS,
        embedding_size=64,
        num_heads=2,
        depth=2,
        mlp_ratio=2.0,
        max_patch_size=8,
        min_patch_size=1,
        max_sequence_length=12,
        drop_path=0.0,
        tokenization_config=tokenization(),
        patch_embed_hidden_sizes=[16],
        position_encoding="rope_3d_mixed",
        rope_mixed_base=10000.0,
        rope_temporal_coordinate_scale=1 / 30,
        attention_pooler_config=AttentionPoolerConfig(
            pooler_dim=64,
            pooler_depth=1,
            per_depth_read_proj=True,
            attn_dim=64,
            student_dims=[32, 16],
            student_output_norm=True,
        ),
    )
    kwargs = dict(cell_dim=32, cell_depth=2, cell_num_heads=2)
    kwargs.update(cell_kwargs)
    return FactorizedEncoderConfig.from_encoder_config(base, **kwargs).build()


def make_sample(
    batch: int, hw: int, t: int, mask_values: tuple[int, ...] = (ENC,), seed: int = 0
) -> MaskedOlmoEarthSample:
    """S2 + S1 + Landsat, ``hw`` px square, ``t`` monthly steps, random masks.

    Masks are drawn per (sample, pixel, time) and shared by a modality's bands, as the
    masking strategies produce them.
    """
    g = torch.Generator().manual_seed(seed)
    fields: dict[str, torch.Tensor] = {}
    for name in INPUTS:
        bands = Modality.get(name).num_bands
        fields[name] = torch.randn(batch, hw, hw, t, bands, generator=g)
        choice = torch.randint(len(mask_values), (batch, hw, hw, t, 1), generator=g)
        values = torch.tensor(mask_values)[choice]
        fields[f"{name}_mask"] = values.expand(-1, -1, -1, -1, bands).clone()
    months = torch.arange(t) % 12
    timestamps = torch.stack(
        [torch.full((t,), 15), months, torch.full((t,), 2021)], dim=-1
    )
    return MaskedOlmoEarthSample(
        **fields, timestamps=timestamps[None].expand(batch, -1, -1).clone()
    )


def token_mask_counts(sample: MaskedOlmoEarthSample, patch_size: int) -> int:
    """The most ONLINE_ENCODER tokens of any sample (the static bound the lean path uses)."""
    most = 0
    for b in range(sample.timestamps.shape[0]):
        n = 0
        for name in INPUTS:
            mask = getattr(sample, f"{name}_mask")[b, ::patch_size, ::patch_size, :, 0]
            n += int((mask == ENC).sum())
        most = max(most, n)
    return most


@pytest.fixture
def highest_precision() -> Any:
    """Full fp32 matmuls (an import sets "medium", which runs CPU matmuls in bf16)."""
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(precision)


# ------------------------------------------------------------------ structure


def test_config_builds_the_factorized_encoder_and_a_768_target() -> None:
    """Narrow tokenizer online, a fresh embedding_size projection as the target."""
    encoder = small_encoder()
    assert isinstance(encoder, FactorizedEncoder)
    assert encoder.patch_embeddings.embedding_size == 32
    target = FrozenTargetProjection(encoder)
    assert target.patch_embeddings.embedding_size == 64
    assert all(not p.requires_grad for p in target.parameters())
    wide = small_encoder(narrow_tokenizer=False)
    assert wide.patch_embeddings.embedding_size == 64
    assert FrozenTargetProjection(wide).patch_embeddings.embedding_size == 64


@pytest.mark.parametrize(
    ("patch_size", "query", "grid"), [(1, None, 8), (2, 1, 8), (2, 2, 4), (4, 1, 8)]
)
@pytest.mark.parametrize("slots", [1, 2])
def test_output_shapes(
    patch_size: int, query: int | None, grid: int, slots: int
) -> None:
    """Location tokens, student and per-token outputs have the v1.3 encoder's shapes."""
    encoder = small_encoder(cell_slots=slots).train()
    sample = make_sample(2, 8, 5, (ENC, DEC, MIS))
    out = encoder(
        sample,
        patch_size=patch_size,
        location_query_patch_size=query,
        max_length=token_mask_counts(sample, patch_size),
    )
    assert out["location_tokens"].shape == (2, grid, grid, 64)
    assert out["student_location_tokens"].shape == (2, grid, grid, 32)
    assert out["location_query_positions"].shape == (2, grid * grid, 2)
    assert out["project_aggregated"].shape[0] == 2
    tokens = out["tokens_and_masks"]
    side = 8 // patch_size
    assert tokens.sentinel2_l2a.shape == (2, side, side, 5, 1, 64)
    assert tokens.sentinel1_mask.shape == (2, side, side, 5, 1)
    loss = out["location_tokens"].square().mean()
    loss.backward()
    for name in ("cell_blocks", "cell_read", "cell_query", "cell_null", "blocks"):
        params = [p for n, p in encoder.named_parameters() if n.startswith(name)]
        assert params and all(p.grad is not None for p in params), name


# ------------------------------------------------------------------ masking


@pytest.mark.parametrize("sequence", [True, False])
def test_hidden_tokens_do_not_change_the_output(sequence: bool) -> None:
    """Changing the tokens the encoder may not see leaves every output unchanged."""
    encoder = small_encoder().eval()
    if not sequence:
        encoder.seq_layout_max_tokens = 0
    sample = make_sample(2, 4, 6, (ENC, DEC, MIS, TGT), seed=1)
    patch_size = 1
    tokens = encoder.patch_embeddings(sample, patch_size)
    hidden = {}
    for name in INPUTS:
        mask = tokens[f"{name}_mask"]
        noise = torch.randn_like(tokens[name]) * 5
        hidden[name] = torch.where(
            (mask == ENC)[..., None], tokens[name], tokens[name] + noise
        )
    kwargs: dict[str, Any] = dict(
        timestamps=sample.timestamps,
        patch_size=patch_size,
        input_res=10,
        max_length=token_mask_counts(sample, patch_size),
    )
    with torch.no_grad():
        a = encoder.apply_attn(tokens, **kwargs)[2]
        b = encoder.apply_attn({**tokens, **hidden}, **kwargs)[2]
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])
    torch.testing.assert_close(
        a["student_location_tokens"], b["student_location_tokens"]
    )


@pytest.mark.parametrize("sequence", [True, False])
def test_cells_do_not_mix_before_the_trunk(sequence: bool) -> None:
    """The cell stage and read of one cell depend on that cell's tokens alone."""
    encoder = small_encoder().eval()
    if not sequence:
        encoder.seq_layout_max_tokens = 0
    captured: list[torch.Tensor] = []
    encoder.blocks[0].register_forward_pre_hook(
        lambda module, args, kwargs: captured.append(kwargs["x"].clone()),
        with_kwargs=True,
    )
    sample = make_sample(1, 4, 6, (ENC, DEC), seed=2)
    tokens = encoder.patch_embeddings(sample, 1)
    changed = dict(tokens)
    for name in INPUTS:
        changed[name] = tokens[name].clone()
        # Every token of cell (0, 0); random, since a constant shift is LayerNorm-invariant.
        changed[name][:, 0, 0] += 3.0 * torch.randn_like(changed[name][:, 0, 0])
    kwargs: dict[str, Any] = dict(
        timestamps=sample.timestamps,
        patch_size=1,
        input_res=10,
        max_length=token_mask_counts(sample, 1),
    )
    with torch.no_grad():
        encoder.apply_attn(tokens, **kwargs)
        encoder.apply_attn(changed, **kwargs)
    before, after = captured
    assert not torch.allclose(before[:, 0], after[:, 0])
    torch.testing.assert_close(before[:, 1:], after[:, 1:])


@pytest.mark.parametrize("slots", [1, 3])
def test_sequence_and_grouped_layouts_agree(
    slots: int, highest_precision: None
) -> None:
    """The training (sequence) and eval (grouped) layouts compute the same function."""
    encoder = small_encoder(cell_slots=slots).eval()
    sample = make_sample(3, 8, 4, (ENC, DEC, MIS), seed=3)
    max_length = token_mask_counts(sample, 2)
    with torch.no_grad():
        seq = encoder(
            sample, patch_size=2, location_query_patch_size=1, max_length=max_length
        )
        encoder.seq_layout_max_tokens = 0
        grouped = encoder(
            sample, patch_size=2, location_query_patch_size=1, max_length=max_length
        )
        dynamic = encoder(sample, patch_size=2, location_query_patch_size=1)
    for out in (grouped, dynamic):
        torch.testing.assert_close(
            seq["location_tokens"], out["location_tokens"], atol=2e-5, rtol=1e-4
        )
        torch.testing.assert_close(
            seq["tokens_and_masks"].landsat,
            out["tokens_and_masks"].landsat,
            atol=2e-5,
            rtol=1e-4,
        )


def test_fast_pass_equals_the_masked_pass_without_missing_tokens(
    highest_precision: None,
) -> None:
    """With every token visible, the eval fast pass and the masked pass agree."""
    encoder = small_encoder().eval()
    sample = make_sample(2, 8, 3)
    with torch.no_grad():
        fast = encoder(
            sample, patch_size=2, fast_pass=True, location_query_patch_size=1
        )
        masked = encoder(sample, patch_size=2, location_query_patch_size=1)
    torch.testing.assert_close(
        fast["location_tokens"], masked["location_tokens"], atol=2e-5, rtol=1e-4
    )


def test_token_exits_and_searchlight_are_refused() -> None:
    """No token exits (the target is the frozen projection), no searchlight."""
    encoder = small_encoder()
    sample = make_sample(1, 4, 2)
    with pytest.raises(ValueError, match="token exits"):
        encoder(sample, patch_size=1, token_exit_cfg={n: 0 for n in INPUTS})
    with pytest.raises(NotImplementedError):
        encoder.apply_attn(
            encoder.patch_embeddings(sample, 1),
            sample.timestamps,
            1,
            10,
            searchlight=object(),
        )


# ------------------------------------------------------------------ the recipe model


def recipe_module() -> Any:
    """``scripts/fast_recipe/lean_fact_base.py``, imported."""
    sys.path.insert(0, str(REPO / "scripts" / "fast_recipe"))
    import lean_fact_base

    return lean_fact_base


def recipe_model(name: str = "lean_fact_base") -> Any:
    """A recipe's model (full size), built as a final-eval job builds it."""
    import importlib

    sys.path.insert(0, str(REPO / "scripts" / "fast_recipe"))
    import lean_bench

    module = importlib.import_module(name)
    torch.manual_seed(0)
    return module.build_model_config(lean_bench.common_components("fact_test")).build()


@pytest.fixture(scope="module")
def recipe_model_eval() -> Any:
    """One recipe model for the eval-geometry tests."""
    return recipe_model().eval()


@pytest.mark.parametrize(
    ("patch_size", "query", "grid"),
    [(1, None, 16), (1, 1, 16), (2, 1, 16), (4, 1, 16), (4, 4, 4)],
)
def test_eval_forward_on_16px_windows(
    recipe_model_eval: Any,
    patch_size: int,
    query: int | None,
    grid: int,
    restore_matmul_precision: None,  # noqa: F811
) -> None:
    """The eval call on 16x16 x 12 months of S1 + S2 + Landsat, with and without missing."""
    encoder = recipe_model_eval.encoder
    full = make_sample(2, 16, 12)
    missing = make_sample(2, 16, 12, (ENC, ENC, ENC, MIS), seed=5)
    with torch.no_grad():
        for sample, fast_pass in ((full, True), (missing, False)):
            out = encoder(
                sample,
                patch_size=patch_size,
                fast_pass=fast_pass,
                location_query_patch_size=query,
            )
            assert out["location_tokens"].shape == (2, grid, grid, 768)
            assert out["student_location_tokens"].shape == (2, grid, grid, 128)
            assert torch.isfinite(out["location_tokens"]).all()
    wrapper = get_eval_wrapper(
        encoder,
        task_type=TaskType.CLASSIFICATION,
        patch_size=patch_size,
        pooling_type=PoolingType.MEAN,
        eval_on_student_location_tokens=True,
        eval_student_dim=64,
        use_center_token=True,
        location_query_patch_size=query,
    )
    with torch.no_grad():
        embeddings, labels = wrapper(missing, torch.zeros(2, dtype=torch.long))
    assert embeddings.shape == (2, 64)
    assert labels.shape == (2,)


@pytest.mark.parametrize(("patch_size", "query"), [(1, None), (4, 1)])
def test_small_trunk_recipe_eval_forward(
    patch_size: int,
    query: int | None,
    restore_matmul_precision: None,  # noqa: F811
) -> None:
    """lean_fact_small: ViT-S trunk, 384-d location tokens and target, 128-d student."""
    model = recipe_model("lean_fact_small").eval()
    assert model.encoder.embedding_size == 384
    assert len(model.encoder.blocks) == 12
    assert model.target_encoder.patch_embeddings.embedding_size == 384
    sample = make_sample(2, 16, 12, (ENC, ENC, ENC, MIS), seed=6)
    with torch.no_grad():
        out = model.encoder(
            sample, patch_size=patch_size, location_query_patch_size=query
        )
    assert out["location_tokens"].shape == (2, 16, 16, 384)
    assert out["student_location_tokens"].shape == (2, 16, 16, 128)


def test_eval_interface_attributes(recipe_model_eval: Any) -> None:
    """What the final-eval jobs read off the encoder."""
    encoder = recipe_model_eval.encoder
    assert encoder.attention_pooler is not None
    assert encoder.use_attention_pooler
    assert not hasattr(encoder, "patch_size")
    assert {"sentinel1", "sentinel2_l2a", "landsat"} <= set(
        encoder.supported_modality_names
    )
    assert (encoder.min_patch_size, encoder.max_patch_size) == (1, 8)


def test_checkpoint_round_trip(
    tmp_path: Path,
    restore_matmul_precision: None,  # noqa: F811
) -> None:
    """A saved state dict loads strictly into a model rebuilt from the recipe module."""
    model = recipe_model().eval()
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    torch.manual_seed(123)  # a different init, overwritten by the load
    rebuilt = recipe_model()
    rebuilt.load_state_dict(torch.load(path, weights_only=True), strict=True)
    rebuilt.eval()
    sample = make_sample(1, 8, 12, seed=7)
    with torch.no_grad():
        a = model.encoder(sample, patch_size=2, location_query_patch_size=1)
        b = rebuilt.encoder(sample, patch_size=2, location_query_patch_size=1)
        ta = model.target_encoder(sample, patch_size=1)["tokens_and_masks"]
        tb = rebuilt.target_encoder(sample, patch_size=1)["tokens_and_masks"]
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])
    torch.testing.assert_close(ta.sentinel2_l2a, tb.sentinel2_l2a)
    assert ta.sentinel2_l2a.shape[-1] == 768


@pytest.mark.parametrize(
    "name", ["lean_fact_base", "lean_fact_dec768", "lean_fact_small"]
)
def test_recipe_module_exports_the_eval_builders(name: str) -> None:
    """Final-eval jobs import these from the module; its path is its MODULE_PATH."""
    import importlib

    sys.path.insert(0, str(REPO / "scripts" / "fast_recipe"))
    module = importlib.import_module(name)
    for name in (
        "build_common_components",
        "build_model_config",
        "build_train_module_config",
        "build_dataloader_config",
        "build_trainer_config",
    ):
        assert callable(getattr(module, name)), name
    assert module.__file__ is not None
    assert (REPO / module.MODULE_PATH).resolve() == Path(module.__file__).resolve()


# ------------------------------------------------------------------ lean training


def lean_module(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    batch: int = 3,
) -> Any:
    """A small factorized model on the lean train module (eager, fp32, CPU)."""
    sys.path.insert(0, str(REPO / "scripts" / "fast_recipe"))
    import lean_bench

    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    module_file = recipe_module()
    common = lean_bench.common_components("fact_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    torch.manual_seed(0)
    config = module_file.build_fact_model_config(
        common,
        cell_dim=64,
        cell_depth=1,
        trunk_depth=2,
        decoder_dim=64,
        decoder_heads=1,
    )
    model = config.build()
    loader = make_loader(compact_dir, [bucket], batch=batch)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    return module, loader


SYNC_OPS = {
    "aten._local_scalar_dense",
    "aten.nonzero",
    "aten.masked_select",
    "aten._unique2",
    "aten.unique_consecutive",
    "aten.unique_dim",
}


def host_sync_sites(fn: Any) -> dict[str, int]:
    """Run ``fn``; count host-syncing ops by their innermost ``olmoearth_pretrain`` frame.

    A CUDA graph cannot capture an op that reads a device value on the host (``.item()``,
    ``nonzero``, boolean indexing).
    """
    import traceback

    from torch.utils._python_dispatch import TorchDispatchMode

    hits: dict[str, int] = {}

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            name = str(func.overloadpacket)
            sync = name in SYNC_OPS
            if name in ("aten.index", "aten.index_put", "aten.index_put_"):
                for a in args[1:]:
                    for t in a if isinstance(a, list | tuple) else [a]:
                        if isinstance(t, torch.Tensor) and t.dtype == torch.bool:
                            sync = True
            if sync:
                frames = [
                    f
                    for f in traceback.extract_stack()[:-1]
                    if "/olmoearth_pretrain/" in f.filename
                ]
                where = frames[-1].filename.split("/olmoearth_pretrain/")[-1]
                key = f"{name} @ {where}:{frames[-1].lineno}"
                hits[key] = hits.get(key, 0) + 1
            return func(*args, **(kwargs or {}))

    with Record():
        fn()
    return hits


@pytest.mark.parametrize(
    "bucket", [LeanBucket(2, 2, 4, 1), LeanBucket(1, 4, 3, 1), LeanBucket(4, 2, 3, 4)]
)
def test_lean_steps_on_cpu_without_host_syncs(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    restore_matmul_precision: None,  # noqa: F811
) -> None:
    """Lean steps train (finite, persistent gradients); the encoder adds no host sync.

    On CPU two sites of the shared v1.3 code record syncs (the band-dropout
    ``one_hot`` check and a boolean ``index_put`` in the decoder's ``split_x_y``); both
    are in the v1.3 step too, which the lean path captures as CUDA graphs on GPU, so
    only syncs issued from this encoder's own code fail the test.
    """
    module, loader = lean_module(compact_dir, bucket)
    batches = iter(loader)
    grads = None
    hits: dict[str, int] = {}
    for step in range(3):
        if step == 1:
            box: list[torch.Tensor] = []
            hits = host_sync_sites(
                lambda: box.append(module.run_lean_step(next(batches)))
            )
            out = box[0]
        else:
            out = module.run_lean_step(next(batches))
        assert torch.isfinite(out).all()
        assert module._grad_params is not None
        if grads is None:
            grads = [p.grad for p in module._grad_params]
        else:
            assert all(
                a is b for a, b in zip(grads, (p.grad for p in module._grad_params))
            )
        module.optim_step()
    assert not [k for k in hits if "factorized_encoder" in k], hits
    names = module._states[0].metric_names
    assert any(n.startswith("supervision/") for n in names)
    assert any(n.startswith("student/") for n in names)
    trained = {
        n.split(".")[1]
        for n, p in module.model.named_parameters()
        if n.startswith("encoder.") and p.grad is not None
    }
    assert {"cell_blocks", "cell_read", "blocks", "attention_pooler"} <= trained
