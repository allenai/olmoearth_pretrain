"""Tests of the lean path's opt-in speed-ups (CPU): exactness and semantics."""

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from einops import rearrange

from olmoearth_pretrain.data.lean_loader import LeanDataLoaderConfig
from olmoearth_pretrain.nn.supervision_head import SupervisionHead
from olmoearth_pretrain.train.lean.buckets import (
    BUCKET_PRESETS,
    EncodableUnit,
    LeanBucket,
    cap_location_queries,
    token_bounds,
)
from olmoearth_pretrain.train.lean.gpu_batch import GpuBatchAssembler, build_layouts
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MAPS,
    MODALITIES,
    MT,
    compact_dir,
    make_loader,
    masking_config,
    random_validity,
    tokenization,
)

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "official"))
sys.path.insert(0, str(REPO / "scripts" / "fast_recipe"))
# Imported here, not in the tests: importing them sets the float32 matmul precision to
# "medium" (bf16 CPU GEMMs), which would undo the highest_precision fixture.
import lean_bench  # noqa: E402
import lean_fact_base  # noqa: E402
import recipe_common as rc  # noqa: E402
from v1_3 import base as v13  # noqa: E402

ENC, DEC = 0, 2


@pytest.fixture
def highest_precision() -> Any:
    """Full fp32 matmuls (an import sets "medium", i.e. bf16 CPU GEMMs)."""
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(precision)


# Intra-op threads of the golden step digests: CPU reductions split by the thread count,
# so the bits depend on it (not on the machine's cores). Pinned, so the goldens hold
# under any OMP_NUM_THREADS cap (as test_lean_decunused.DIGEST_THREADS).
DIGEST_THREADS = 4


@pytest.fixture
def digest_threads() -> Any:
    """:data:`DIGEST_THREADS` intra-op threads for the test (then restored)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(DIGEST_THREADS)
    yield
    torch.set_num_threads(threads)


# ------------------------------------------------------------------ bounds


@pytest.mark.parametrize(("grid", "t"), [(1, 1), (2, 3), (3, 4), (4, 12), (5, 7)])
def test_per_bandset_bounds_hold(grid: int, t: int) -> None:
    """No sample has more visible / decoded tokens in a band set than the bounds."""
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    assembler = GpuBatchAssembler(layouts, 0.5, 0.5, 0.5)
    bounds = token_bounds(
        LeanBucket(1, grid, t),
        [EncodableUnit(n, 0, True) for n in MT],
        {n: (1, 1) for n in MAPS},
        0.5,
        0.5,
    )
    rng = np.random.default_rng(grid * 100 + t)
    for full in (True, False):
        for _ in range(5):
            valid = random_validity(256, t, rng, full=full)
            masks = assembler.token_masks(valid, grid, t)
            for name in MT:
                per_bandset = (masks[name] == ENC).flatten(1, -2).sum(1)
                assert int(per_bandset.max()) <= bounds.encoded_per_bandset[name]
                decoded = (masks[name] == DEC).flatten(1).sum(1)
                assert int(decoded.max()) <= bounds.decoded_per_modality[name]


# ------------------------------------------------------------------ query cap


def test_cap_location_queries_coarsens_and_merges() -> None:
    """Over-cap buckets get the finest query size under the cap; weights are kept."""
    buckets = BUCKET_PRESETS["v13_like"]
    capped = cap_location_queries(buckets, 144)
    assert all(
        b.num_location_queries <= 144 or b.query_patch_size == b.patch_size
        for b in capped
    )
    assert sum(b.weight for b in capped) == pytest.approx(
        sum(b.weight for b in buckets)
    )
    keys = {b.key: b for b in capped}
    assert (4, 4, 12, 2) in keys and (4, 4, 12, 1) not in keys  # 256 -> 64 queries
    assert keys[(5, 4, 12, 5)].weight == pytest.approx(0.55 + 0.24)  # 400 merged
    assert keys[(3, 4, 12, 1)].weight == pytest.approx(0.32)  # 144: kept
    assert cap_location_queries(buckets, None) == list(buckets)
    config = LeanDataLoaderConfig(
        work_dir="/tmp/x",
        global_batch_size=2,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=0,
        bucket_preset="v13_like",
        bucket_max_location_queries=144,
        masking_config=masking_config(),
    )
    assert [b.key for b in config.resolved_buckets()] == [b.key for b in capped]


# ------------------------------------------------------------------ supervision


@pytest.mark.parametrize("q", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("n", [1, 3])
def test_direct_supervision_equals_interpolated(
    q: int, n: int, highest_precision: None
) -> None:
    """Predicting at the target resolution = the 8x8 sub-pixel head + bilinear resize."""
    torch.manual_seed(q)
    head = v13.build_supervision_head_config().build(embedding_dim=32, max_patch_size=8)
    tokens = torch.randn(2, n, n + 1, 32)
    target_hw = (n * q, (n + 1) * q)
    for name in head.heads:
        direct = head._direct_prediction(name, tokens, target_hw)
        assert direct is not None
        raw = head.heads[name](tokens.unsqueeze(3))
        c = head.modality_configs[name].num_output_channels
        full = rearrange(raw, "b ph pw t (c i j) -> b (ph i) (pw j) t c", c=c, i=8, j=8)
        reference = SupervisionHead._maybe_interpolate_to_target(
            full, torch.zeros(2, *target_hw, 1, c)
        )
        torch.testing.assert_close(direct, reference, atol=1e-5, rtol=1e-5)


def test_bilinear_weights_match_interpolate() -> None:
    """The axis weights are F.interpolate's."""
    x = torch.randn(1, 1, 1, 24, dtype=torch.float64)
    for out in (3, 6, 9, 12, 15, 21, 24):
        ref = torch.nn.functional.interpolate(
            x, size=(1, out), mode="bilinear", align_corners=False
        )[0, 0, 0]
        got = SupervisionHead.bilinear_weights(out, 24) @ x[0, 0, 0]
        torch.testing.assert_close(got, ref)


# ------------------------------------------------------------------ exact skips


def lean_pair(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    model_kind: str,
    **fast: Any,
) -> tuple[Any, Any, Any]:
    """The same model twice on the lean module: plain, and with the ``fast`` flags."""
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("speedup_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    torch.manual_seed(0)
    if model_kind == "v13":
        model = rc.build_v13_sized_model_config(
            common, "tiny_shallow_decoder", 192
        ).build()
        model.encoder.blocks = model.encoder.blocks[:2]
    else:
        model = lean_fact_base.build_fact_model_config(
            common,
            size_name="tiny_shallow_decoder",
            pooler_dim=192,
            cell_dim=64,
            cell_depth=1,
            trunk_depth=2,
            decoder_dim=None,
            decoder_heads=None,
            decoder_depth=2,
        ).build()
    loader = make_loader(compact_dir, [bucket], batch=4)
    modules = []
    variants: list[dict[str, Any]] = [{}, fast]
    for flags in variants:
        module = LeanLatentMIMTrainModuleConfig(
            **fields, cuda_graphs=False, **flags
        ).build(copy.deepcopy(model), device=torch.device("cpu"))
        module._trainer = lean_bench.StubTrainer(loader)
        module.attach_lean_loader(loader)
        module._state(0)
        modules.append(module)
    return modules[0], modules[1], next(iter(loader))


def step(module: Any, batch: Any) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """One lean step from a fixed seed: its metric vector and gradients."""
    torch.manual_seed(1234)
    out = module.run_lean_step(batch)
    assert module._grad_params is not None
    return out, [p.grad.clone() for p in module._grad_params]


@pytest.mark.parametrize("model_kind", ["v13", "fact"])
@pytest.mark.parametrize(
    "bucket",
    [LeanBucket(2, 2, 4, 1), LeanBucket(1, 4, 3, 1), LeanBucket(4, 2, 3, 4)],
)
@pytest.mark.parametrize(
    "fast",
    [
        {"skip_unused_tokens": True},
        {"supervision_direct": True},
        {"skip_unused_tokens": True, "supervision_direct": True},
    ],
)
def test_exact_speedups_keep_losses_and_gradients(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    model_kind: str,
    fast: dict[str, bool],
    highest_precision: None,
) -> None:
    """Same batch, same seed: every metric and gradient equal up to float rounding."""
    plain, faster, batch = lean_pair(compact_dir, bucket, model_kind, **fast)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(faster, batch)
    names = plain._states[0].metric_names
    assert names == faster._states[0].metric_names
    for name, a, b in zip(names, out_a, out_b):
        torch.testing.assert_close(b, a, rtol=2e-5, atol=2e-6, msg=name)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)
