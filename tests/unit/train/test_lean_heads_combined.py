"""Feature combinations on the lean path (CPU): EuroCrops extra rows with the other options.

``FR_LEAN_EXTRA_ROWS`` + ``FR_EUCROP`` (EuroCrops rows and the crop-type head), the
climate-context head (``FR_ENVCTX``, row layers), the OSM land-use head
(``FR_OSM_LANDUSE``, a side layer), the phenology target (``FR_PHENO_TARGET``) and the
class-balanced CDL loss (``FR_SUP_CLASS_BALANCE``) together; and EuroCrops extra rows
with decode-unused tokens (``FR_LEAN_DECODE_UNUSED``). Every head is zero-initialized,
built from a forked RNG and training-only, and learns only from its own valid rows: an
extra-rows (EuroCrops) step carries no land-use or climate targets (that set has neither
layer), a main-set step no crop-type labels.
"""

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.lean_loader import (
    CompactSourceConfig,
    LeanDataLoader,
    LeanDataLoaderConfig,
)
from olmoearth_pretrain.train.lean.buckets import WIDE_SOURCE, LeanBucket
from olmoearth_pretrain.train.lean.envctx import ENVCTX, KOPPEN
from olmoearth_pretrain.train.lean.envctx import head_dim as envctx_head_dim
from olmoearth_pretrain.train.lean.eucrop import EUCROP
from olmoearth_pretrain.train.lean.eucrop import head_dim as eucrop_head_dim
from olmoearth_pretrain.train.lean.osm_landuse import DEFAULT_CLASSES, OSM_LANDUSE
from olmoearth_pretrain.train.lean.phenology import PHENO_DIM
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MODALITIES,
    compact_dir,
    masking_config,
)
from tests.unit.train.test_lean_envctx import (  # noqa: F401
    row_dir,  # noqa: F401  (fixture)
    write_row_layer,
)
from tests.unit.train.test_lean_eucrop import (  # noqa: F401
    ec_dirs,  # noqa: F401  (fixture)
    first_batch,
    perturb,
)
from tests.unit.train.test_lean_eucrop import ec_module as eucrop_module
from tests.unit.train.test_lean_eucrop import tiny_model as eucrop_tiny_model
from tests.unit.train.test_lean_osmlu import side_dir  # noqa: F401  (fixture)
from tests.unit.train.test_lean_pheno import EXACT
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
)
from tests.unit.train.test_lean_startup import NUM_SAMPLES

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
sys.path.insert(0, str(FAST_RECIPE))

import lean_bench  # noqa: E402
import recipe_common as rc  # noqa: E402

# Parameter-name prefix of each head (registration order).
HEADS = {
    "pheno": "pheno_head.",
    "osmlu": "landuse_head.",
    "envctx": "envctx_head.",
    "eucrop": "eucrop_head.",
}
# The model and term options of this file (cleared, then set by the tests).
ENV = (
    "FR_EUCROP",
    "FR_EUCROP_HIDDEN",
    "FR_ENVCTX",
    "FR_ENVCTX_KOPPEN_W",
    "FR_ENVCTX_HIDDEN",
    "FR_OSM_LANDUSE",
    "FR_OSM_LANDUSE_CLASSES",
    "FR_OSM_LANDUSE_HIDDEN",
    "FR_PHENO_TARGET",
    "FR_PHENO_HIDDEN",
    "FR_SUP_CLASS_BALANCE",
    "FR_SUP_CLASS_BALANCE_CAP",
    "FR_SUP_CLASS_COUNTS",
)
BUCKET = LeanBucket(2, 3, 5, 1)


# ------------------------------------------------------------------ helpers


def combo_loader(
    compact: Path,
    side: Path,
    row: Path | None,
    ec: Path,
    ec_side: Path,
    bucket: LeanBucket = BUCKET,
    ec_row: Path | None = None,
    batch: int = 24,
    num_samples: int | None = None,
) -> LeanDataLoader:
    """The main fixture set with the land-use side layer and the climate row layers.

    Plus the 8 px EuroCrops-like extra set (its ``eucrop`` side layer, and envctx row
    layer ``ec_row`` if given) as extra rows for half of the steps; timeline inputs on.
    ``row`` None: no row layers anywhere.
    """
    main = CompactSourceConfig(
        compact_dir=str(compact),
        training_modalities=MODALITIES,
        num_samples=num_samples,
        side_layers={OSM_LANDUSE: str(side)},
        row_layers=None if row is None else {ENVCTX: str(row), KOPPEN: str(row)},
    ).build()
    extra = CompactSourceConfig(
        compact_dir=str(ec),
        training_modalities=MODALITIES,
        side_layers={EUCROP: str(ec_side)},
        row_layers=None if ec_row is None or row is None else {ENVCTX: str(ec_row)},
    )
    loader = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=batch,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=[bucket],
        num_io_threads=2,
        prefetch_batches=2,
        extra_sources={"ec": extra},
        extra_rows={"ec": 0.5},
        timeline_inputs=True,
    ).build(main)
    loader.reshuffle(1)
    return loader


def combo_module(
    dirs: tuple[Path, Path, Path, Path, Path], model: Any, **flags: Any
) -> Any:
    """The lean module (eager, fp32, CPU) on ``model`` with the combo loader."""
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("combo_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    loader = combo_loader(*dirs)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False, **flags).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    module._state(0)
    return module


def named_step(
    module: Any, batch: Any
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """One step from a fixed seed: metrics by name and gradients by parameter name."""
    torch.manual_seed(1234)
    out = module.run_lean_step(batch)
    names = {id(p): n for n, p in module.model.named_parameters()}
    values = dict(zip(module._states[0].metric_names, out))
    assert module._grad_params is not None
    grads = {names[id(p)]: p.grad.clone() for p in module._grad_params}
    return values, grads


def head_grads(grads: dict[str, torch.Tensor], head: str) -> dict[str, torch.Tensor]:
    """The gradients of one head's parameters."""
    return {n: g for n, g in grads.items() if n.startswith(HEADS[head])}


def same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> None:
    """Bitwise the same tensors under the same names."""
    assert list(a) == list(b)
    for name, value in a.items():
        assert torch.equal(value, b[name]), name


@pytest.fixture
def combo_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """Every option of the combination on (CDL class counts in ``tmp_path``).

    The matmul precision is restored afterwards (the recipe import may change it).
    """
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    counts = tmp_path / "rarecrop_stats.npz"
    np.savez(counts, cdl_code_px=np.arange(1, 257, dtype=np.int64) ** 2)
    for name, value in (
        ("FR_EUCROP", "1"),
        ("FR_ENVCTX", "1"),
        ("FR_ENVCTX_KOPPEN_W", "0.02"),
        ("FR_OSM_LANDUSE", "1"),
        ("FR_PHENO_TARGET", "1"),
        ("FR_SUP_CLASS_BALANCE", "0.5"),
        ("FR_SUP_CLASS_COUNTS", str(counts)),
    ):
        monkeypatch.setenv(name, value)
    precision = torch.get_float32_matmul_precision()
    yield monkeypatch
    torch.set_float32_matmul_precision(precision)


def recipe_model() -> Any:
    """The tiny v1.3 model (2 encoder blocks) with the environment's model options."""
    common = lean_bench.common_components("combo_test")
    config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    torch.manual_seed(0)
    model = config.build()
    model.encoder.blocks = model.encoder.blocks[:2]
    return model


# Every term of the combination (the module's fields; the recipes' FR_* settings).
ALL_FLAGS: dict[str, Any] = {
    **EXACT,
    "pheno_target": True,
    "osm_landuse": True,
    "envctx": True,
    "envctx_koppen_weight": 0.02,
    "eucrop": True,
}


# ------------------------------------------------------------------ the loader


def test_extra_rows_read_their_own_row_and_side_layers(
    compact_dir: Path,  # noqa: F811
    side_dir: Path,  # noqa: F811
    row_dir: Path,  # noqa: F811
    ec_dirs: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    """Row and side layers follow the step's drawn source, and change no other tensor.

    An extra-rows step: the extra set's EuroCrops labels at its rows, no land-use rows,
    the extra set's own climate rows if it has the layer (else zeros, invalid), no
    Koppen rows. A main-set step: the main set's layers, no EuroCrops labels. Without row
    layers every other tensor (and the extra-rows draw) is the same.
    """
    ec, ec_side = ec_dirs
    ec_row = write_row_layer(ec, tmp_path / "ec_envctx", seed=4, koppen=False)
    main_side_valid = np.load(side_dir / "valid.npy")
    main_row = np.load(row_dir / f"{ENVCTX}.npy")
    main_row_valid = np.load(row_dir / "valid.npy")
    main_koppen = np.load(row_dir / f"{KOPPEN}.npy")
    main_koppen_valid = np.load(row_dir / f"{KOPPEN}_valid.npy")
    ec_side_valid = np.load(ec_side / "valid.npy")
    for own in (None, ec_row):
        dirs = (compact_dir, side_dir, row_dir, ec, ec_side)
        loader = combo_loader(*dirs, ec_row=own, batch=4, num_samples=NUM_SAMPLES)
        without = combo_loader(
            compact_dir, side_dir, None, ec, ec_side, batch=4, num_samples=NUM_SAMPLES
        )
        assert set(loader.row_layers) == {ENVCTX, KOPPEN} and not without.row_layers
        seen = set()
        for epoch in (1, 2):
            loader.reshuffle(epoch)
            without.reshuffle(epoch)
            for i in range(loader.total_batches):
                data = loader._make_batch(i).data
                other = without._make_batch(i).data
                t = data.tensors()
                rows = np.asarray(data.rows)
                extra = data.extra_rows is not None
                seen.add(extra)
                # Row layers draw nothing: the same source, rows and other tensors.
                assert data.extra_rows == other.extra_rows
                np.testing.assert_array_equal(rows, other.rows)
                rest = {k: v for k, v in t.items() if not k.startswith("row")}
                assert list(rest) == list(other.tensors())
                for key, value in other.tensors().items():
                    assert torch.equal(rest[key], value), key
                if extra:
                    assert data.extra_rows == "ec"
                    np.testing.assert_array_equal(
                        t[f"side_valid/{EUCROP}"].numpy(), ec_side_valid[rows]
                    )
                    assert not t[f"side/{OSM_LANDUSE}"].any()
                    assert not t[f"side_valid/{OSM_LANDUSE}"].any()
                    assert not t[f"row/{KOPPEN}"].any()
                    assert not t[f"row_valid/{KOPPEN}"].any()
                    if own is None:
                        assert not t[f"row/{ENVCTX}"].any()
                        assert not t[f"row_valid/{ENVCTX}"].any()
                    else:
                        np.testing.assert_array_equal(
                            t[f"row/{ENVCTX}"].numpy(),
                            np.load(own / f"{ENVCTX}.npy")[rows],
                        )
                        np.testing.assert_array_equal(
                            t[f"row_valid/{ENVCTX}"].numpy(),
                            np.load(own / "valid.npy")[rows],
                        )
                else:
                    assert not t[f"side/{EUCROP}"].any()
                    assert not t[f"side_valid/{EUCROP}"].any()
                    np.testing.assert_array_equal(
                        t[f"side_valid/{OSM_LANDUSE}"].numpy(), main_side_valid[rows]
                    )
                    np.testing.assert_array_equal(
                        t[f"row/{ENVCTX}"].numpy(), main_row[rows]
                    )
                    np.testing.assert_array_equal(
                        t[f"row_valid/{ENVCTX}"].numpy(), main_row_valid[rows]
                    )
                    np.testing.assert_array_equal(
                        t[f"row/{KOPPEN}"].numpy(), main_koppen[rows]
                    )
                    np.testing.assert_array_equal(
                        t[f"row_valid/{KOPPEN}"].numpy(), main_koppen_valid[rows]
                    )
        assert seen == {True, False}


# ------------------------------------------------------------------ all heads


def test_recipe_builds_every_head_and_source(
    combo_env: pytest.MonkeyPatch,
    ec_dirs: tuple[Path, Path],  # noqa: F811
) -> None:
    """All options on: every head (zero output, forked RNG), each set's layers, fields."""
    import lean_common as lc

    ec, _ = ec_dirs
    combo_env.setenv("FR_LEAN_EXTRA_ROWS", f"eu={ec}:0.15")
    combo_env.setenv("FR_LEAN_BUCKETS", "v13_like_wide2")
    common = lean_bench.common_components("combo_test")
    config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert config.pheno_head_dim == PHENO_DIM
    assert config.landuse_head_dim == len(DEFAULT_CLASSES)
    assert config.envctx_head_dim == envctx_head_dim(True)
    assert config.eucrop_head_dim == eucrop_head_dim()
    cdl = config.supervision_head_config.modality_configs["cdl"]
    assert cdl.class_weights is not None
    model = recipe_model()
    named = dict(model.named_parameters())
    for head, prefix in HEADS.items():
        assert any(n.startswith(prefix) for n in named), head
    # Forked RNG: every other parameter (names, order, values) is the model's without
    # the options.
    for name in ENV:
        combo_env.delenv(name, raising=False)
    plain = dict(recipe_model().named_parameters())
    rest = [n for n in named if not n.startswith(tuple(HEADS.values()))]
    assert rest == list(plain)
    for name in rest:
        assert torch.equal(named[name], plain[name]), name
    # Zero output at init.
    tokens = torch.randn(2, 5, 192)
    assert not model.pheno_head(tokens).any()
    assert not model.landuse_head(tokens).any()
    assert not model.eucrop_head(tokens).any()
    assert not model.envctx_head(tokens.mean(1)).any()
    # The sets: land use and climate on the main and wide sets, EuroCrops labels only
    # on the extra-rows set.
    combo_env.setenv("FR_EUCROP", "1")
    combo_env.setenv("FR_ENVCTX", "1")
    combo_env.setenv("FR_ENVCTX_KOPPEN_W", "0.02")
    combo_env.setenv("FR_OSM_LANDUSE", "1")
    combo_env.setenv("FR_PHENO_TARGET", "1")
    main = lc.build_dataset_config(common)
    assert set(main.side_layers or {}) == {OSM_LANDUSE}
    assert set(main.row_layers or {}) == {ENVCTX, KOPPEN}
    loader = lc.build_dataloader_config(common, 8)
    assert loader.extra_rows == {"eu": 0.15}
    wide = loader.extra_sources[WIDE_SOURCE]
    assert set(wide.side_layers or {}) == {OSM_LANDUSE}
    assert ENVCTX in (wide.row_layers or {})
    eu = loader.extra_sources["eu"]
    assert eu.side_layers == {EUCROP: str(ec) + "_eucrop"} and eu.row_layers is None
    fields: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert fields.pheno_target and fields.osm_landuse and fields.eucrop
    assert fields.envctx and fields.envctx_koppen_weight == pytest.approx(0.02)


def test_all_heads_step_on_their_own_rows(
    combo_env: pytest.MonkeyPatch,
    compact_dir: Path,  # noqa: F811
    side_dir: Path,  # noqa: F811
    row_dir: Path,  # noqa: F811
    ec_dirs: tuple[Path, Path],  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """EuroCrops extra rows + crop-type, climate, land-use, phenology heads + CDL balance.

    Finite steps; each head's gradient comes only from its own valid rows: on an
    extra-rows step the crop-type and phenology heads train, the land-use and climate
    heads get zero gradients (their terms 0); on a main-set step the reverse for the
    crop-type head. A head's invalid rows change nothing; its rows all invalid zero its
    gradient and leave every other head's gradient bitwise unchanged. Each term (and
    every v1.3 metric) is bitwise the one with that option alone.
    """
    ec, ec_side = ec_dirs
    dirs = (compact_dir, side_dir, row_dir, ec, ec_side)
    model = recipe_model()
    assert model.supervision_head.get_class_weights("cdl") is not None
    for seed, prefix in enumerate(HEADS.values()):
        perturb(getattr(model, prefix[:-1]), seed=5 + seed)
    module = combo_module(dirs, copy.deepcopy(model), **ALL_FLAGS)
    loader = module._loader
    batches = {extra: first_batch(loader, extra) for extra in (True, False)}
    results = {}
    for extra, batch in batches.items():
        values, grads = named_step(module, batch)
        results[extra] = (values, grads)
        for name, value in values.items():
            assert torch.isfinite(value).all(), name
        for prefix in ("pheno/", "osmlu/", "envctx/", "eucrop/", "supervision/cdl"):
            assert any(n.startswith(prefix) for n in values), prefix
        assert "envctx/koppen_loss" in values
        trained = {
            head: any(g.any() for g in head_grads(grads, head).values())
            for head in HEADS
        }
        assert trained == {
            "pheno": True,
            "osmlu": not extra,
            "envctx": not extra,
            "eucrop": extra,
        }, extra
        if extra:
            for key in ("osmlu/loss", "envctx/loss", "envctx/koppen_loss"):
                assert float(values[key]) == 0.0, key
            assert float(values["eucrop/loss_fine"]) > 0
        else:
            for key in ("eucrop/loss_fine", "eucrop/loss_coarse"):
                assert float(values[key]) == 0.0, key
            assert float(values["osmlu/loss"]) > 0 and float(values["envctx/loss"]) > 0

    # Per head: (its batch, its target tensors, its validity tensors).
    layers = {
        "eucrop": (True, [f"side/{EUCROP}"], [f"side_valid/{EUCROP}"]),
        "osmlu": (False, [f"side/{OSM_LANDUSE}"], [f"side_valid/{OSM_LANDUSE}"]),
        "envctx": (
            False,
            [f"row/{ENVCTX}", f"row/{KOPPEN}"],
            [f"row_valid/{ENVCTX}", f"row_valid/{KOPPEN}"],
        ),
    }
    for head, (extra, targets, valids) in layers.items():
        values, grads = results[extra]
        # Other targets on the invalid rows: bitwise the same step.
        batch = copy.deepcopy(batches[extra])
        t = batch.data.tensors()
        for target, valid in zip(targets, valids):
            invalid = ~t[valid]
            assert invalid.any() and (~invalid).any(), valid
            t[target][invalid] = (t[target][invalid] + 3) % 7
        values_b, grads_b = named_step(module, batch)
        same(values_b, values)
        same(grads_b, grads)
        # Every row invalid: no term, no gradient for this head, the others unchanged.
        for valid in valids:
            t[valid][:] = False
        values_c, grads_c = named_step(module, batch)
        for name, g in head_grads(grads_c, head).items():
            assert not g.any(), name
        for other in HEADS:
            if other != head:
                same(head_grads(grads_c, other), head_grads(grads, other))
        for name, value in values_c.items():
            assert torch.isfinite(value).all(), name

    # Each option alone (the same weights and batches): its metrics and head gradients.
    alone: dict[str, dict[str, Any]] = {
        "pheno": {"pheno_target": True},
        "osmlu": {"osm_landuse": True},
        "envctx": {"envctx": True, "envctx_koppen_weight": 0.02},
        "eucrop": {"eucrop": True},
    }
    for head, flags in alone.items():
        single = combo_module(dirs, copy.deepcopy(model), **EXACT, **flags)
        for extra, batch in batches.items():
            values, grads = results[extra]
            values_s, grads_s = named_step(single, batch)
            for name, value in values_s.items():
                assert torch.equal(values[name], value), (head, extra, name)
            same(head_grads(grads_s, head), head_grads(grads, head))


# ------------------------------------------------------------------ decode unused


@pytest.mark.parametrize("fraction", [1.0, 0.5])
def test_eucrop_extra_rows_with_decode_unused(
    compact_dir: Path,  # noqa: F811
    ec_dirs: tuple[Path, Path],  # noqa: F811
    fraction: float,
    highest_precision: None,  # noqa: F811
) -> None:
    """EuroCrops extra rows + crop-type head + decode-unused tokens.

    Finite steps with the raised decoder bounds and the per-kind metrics; the head
    trains only on the extra rows' valid labels. With every unused token decoded
    (``f = 1``, no draw) its term and gradient are bitwise those without decode-unused
    (the head reads the encoder's location tokens); with ``f < 1`` the fraction's draw
    moves the random stream of the rest of the step, so they differ.
    """
    ec, ec_side = ec_dirs
    model = eucrop_tiny_model(True)
    perturb(model.eucrop_head)
    unused: dict[str, Any] = {
        "decode_unused": fraction,
        "decode_unused_kind": "both",
    }
    on, loader = eucrop_module(
        compact_dir, ec, ec_side, BUCKET, copy.deepcopy(model), eucrop=True,
        **EXACT, **unused,
    )  # fmt: skip
    base, _ = eucrop_module(
        compact_dir, ec, ec_side, BUCKET, copy.deepcopy(model), eucrop=True, **EXACT
    )
    assert on._states[0].bounds.decoder > base._states[0].bounds.decoder
    for extra in (True, False):
        batch = first_batch(loader, extra)
        values, grads = named_step(on, batch)
        values_b, grads_b = named_step(base, batch)
        for name, value in values.items():
            assert torch.isfinite(value).all(), name
        kinds = [n for n in values if n.startswith("pd_kind/")]
        assert kinds == [
            f"pd_kind/{m}_{k}"
            for k in ("orig", "temporal", "cross")
            for m in ("loss", "tokens")
        ]
        assert float(values["pd_kind/tokens_temporal"]) > 0
        assert float(values["pd_kind/tokens_cross"]) > 0
        assert not any(n.startswith("pd_kind/") for n in values_b)
        ec_names = [n for n in values if n.startswith("eucrop/")]
        assert ec_names and ec_names == [n for n in values_b if n.startswith("eucrop/")]
        if fraction == 1.0:
            for name in ec_names:
                assert torch.equal(values[name], values_b[name]), name
            same(head_grads(grads, "eucrop"), head_grads(grads_b, "eucrop"))
        trained = any(g.any() for g in head_grads(grads, "eucrop").values())
        assert trained == extra
        if extra:
            # Other labels on the invalid rows: bitwise the same step.
            changed = copy.deepcopy(batch)
            data = changed.data
            invalid = ~data.side_valid[EUCROP]
            assert invalid.any() and (~invalid).any()
            data.side[EUCROP][invalid] = (data.side[EUCROP][invalid] + 7) % 42
            values_c, grads_c = named_step(on, changed)
            same(values_c, values)
            same(grads_c, grads)
            # No valid row: no term, no head gradient.
            data.side_valid[EUCROP][:] = False
            values_d, grads_d = named_step(on, changed)
            assert float(values_d["eucrop/loss_fine"]) == 0.0
            for name, g in head_grads(grads_d, "eucrop").items():
                assert not g.any(), name
        else:
            assert float(values["eucrop/loss_fine"]) == 0.0
