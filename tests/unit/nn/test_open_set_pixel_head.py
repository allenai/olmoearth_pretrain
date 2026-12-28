"""Tests for the per-pixel open-set supervision head (ft_eff run O)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.open_set_pixel_head import (
    OpenSetPixelHead,
    OpenSetPixelHeadConfig,
    cell_interp_weights,
    curated_canonical_mapping,
    finalize_open_set_metrics,
    is_residual_class_name,
    placeholder_canonical_mapping,
)
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionHead,
    SupervisionModalityConfig,
)

D, E, MPS = 12, 6, 8


def _head(
    g2c: list[int], allowed: torch.Tensor, max_pixels: int = 10_000, reg: int = 2
) -> OpenSetPixelHead:
    return OpenSetPixelHead(
        embedding_dim=D,
        max_patch_size=MPS,
        pixel_embedding_dim=E,
        global_to_canonical=torch.tensor(g2c),
        allowed=allowed,
        valid_regression_datasets=torch.tensor([True, False][:reg]),
        max_pixels_per_sample=max_pixels,
        loss_weight=1.0,
    )


def _batch(open_set: torch.Tensor | None, reg: torch.Tensor | None = None):
    b, h, w = (open_set if open_set is not None else reg).shape[:3]
    fields = {
        "timestamps": torch.zeros(b, 2, 3, dtype=torch.long),
        "sentinel2_l2a": torch.zeros(b, h, w, 2, 12),
        "sentinel2_l2a_mask": torch.zeros(b, h, w, 2, 3),
    }
    if open_set is not None:
        fields["open_set"] = open_set
        fields["open_set_mask"] = torch.full_like(open_set, MaskValue.DECODER.value)
    if reg is not None:
        fields["open_set_regression"] = reg
        fields["open_set_regression_mask"] = torch.full_like(
            reg[..., :1], MaskValue.DECODER.value
        )
    return MaskedOlmoEarthSample(**fields)


def test_masked_softmax_matches_manual_ce() -> None:
    """CE over the allowed classes only; removed global ids and nodata are unlabeled."""
    torch.manual_seed(0)
    # global 0..4 -> canonical [0, 1, -1 (removed), 2, 3]
    g2c = [0, 1, -1, 2, 3]
    allowed = torch.ones(4, 4, dtype=torch.bool)
    allowed[0, 1] = allowed[1, 0] = False  # 0 and 1 exclude each other
    head = _head(g2c, allowed)
    b, n, k = 3, 2, 2
    labels = torch.randint(0, 5, (b, n * k, n * k)).float()
    labels[0, 0, 0] = 65535  # nodata
    labels[1, 1, 1] = MISSING_VALUE
    labels[2] = 2  # sample 2: only the removed class -> unlabeled
    tokens = torch.randn(b, n, n, D)
    loss, metrics = head(tokens, _batch(labels[..., None, None]))

    emb = head.pixel_embeddings(tokens, k, k).flatten(1, 2)
    ids = labels.flatten(1).long()
    expected = []
    for s in range(b):
        per = []
        for p in range(ids.shape[1]):
            g = int(ids[s, p])
            if not 0 <= g < 5 or g2c[g] < 0:
                continue
            c = g2c[g]
            logits = head.cls_head(emb[s, p]).masked_fill(~allowed[c], float("-inf"))
            per.append(F.cross_entropy(logits[None], torch.tensor([c])))
        if per:
            expected.append(torch.stack(per).mean())
    assert len(expected) == 2
    torch.testing.assert_close(loss, torch.stack(expected).mean())
    assert metrics["open_set/ce_samples"] == 2


def test_excluded_and_removed_classes_get_no_gradient() -> None:
    """An excluded class's logit never enters its target's softmax."""
    g2c = [0, 1, -1, 2]
    allowed = torch.ones(3, 3, dtype=torch.bool)
    allowed[0, 1] = False
    head = _head(g2c, allowed)
    labels = torch.zeros(1, 4, 4)  # all class 0 (excludes canonical 1)
    labels[0, 0] = 2  # removed -> unlabeled
    loss, _ = head(torch.randn(1, 2, 2, D), _batch(labels[..., None, None]))
    loss.backward()
    assert head.cls_head.bias.grad[1] == 0
    assert head.cls_head.bias.grad[2] != 0 and head.cls_head.bias.grad[0] != 0


def test_only_removed_labels_gives_zero_loss_with_grads() -> None:
    """No usable label: loss 0, but every head parameter still gets a gradient."""
    head = _head([-1, -1, 0], torch.ones(1, 1, dtype=torch.bool))
    labels = torch.zeros(2, 4, 4)
    loss, metrics = head(torch.randn(2, 2, 2, D), _batch(labels[..., None, None]))
    assert float(loss) == 0 and metrics["open_set/ce_samples"] == 0
    loss.backward()
    assert all(p.grad is not None for p in head.parameters())


def test_regression_mse_and_invalid_datasets() -> None:
    """Regression: value in [1, 65535] -> [0, 1]; invalid datasets are ignored."""
    head = _head([0], torch.ones(1, 1, dtype=torch.bool))
    reg = torch.zeros(1, 4, 4, 1, 2)
    reg[0, :2, :, 0, 0] = 1  # dataset 1 (valid)
    reg[0, :2, :, 0, 1] = 65535  # -> 1.0
    reg[0, 2:, :, 0, 0] = 2  # dataset 2 (invalid value_range)
    reg[0, 2:, :, 0, 1] = 100
    tokens = torch.randn(1, 2, 2, D)
    loss, metrics = head(tokens, _batch(None, reg))
    emb = head.pixel_embeddings(tokens, 2, 2)[0, :2].reshape(-1, E)
    pred = head.reg_head(emb)[:, 0]
    torch.testing.assert_close(loss, ((pred - 1.0) ** 2).mean())
    assert metrics["open_set/mse_samples"] == 1


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_pixel_embeddings_match_supervision_head_k_path(k: int) -> None:
    """Same values as SupervisionHead's exact per-cell path (k divides max_ps)."""
    torch.manual_seed(0)
    sup = SupervisionHead(
        {"worldcover": SupervisionModalityConfig("regression", E)}, D, MPS
    )
    head = _head([0], torch.ones(1, 1, dtype=torch.bool))
    w = sup.heads["worldcover"].weight.view(E, MPS, MPS, D)
    bias = sup.heads["worldcover"].bias.view(E, MPS, MPS)
    with torch.no_grad():
        head.pixel_proj.weight.copy_(w.permute(1, 2, 0, 3).reshape(-1, D))
        head.pixel_proj.bias.copy_(bias.permute(1, 2, 0).reshape(-1))
    tokens = torch.randn(2, 3, 2, D)
    ref = sup._predict_at_target(sup.heads["worldcover"], tokens, E, k, k)[:, :, :, 0]
    torch.testing.assert_close(head.pixel_embeddings(tokens, k, k), ref)


@pytest.mark.parametrize("k", [3, 5, 6, 7])
def test_pixel_embeddings_non_divisor_stay_in_cell(k: int) -> None:
    """For k not dividing max_ps: convex sub-cell weights, no neighbour leakage."""
    weights = cell_interp_weights(k, MPS)
    torch.testing.assert_close(weights.sum(1), torch.ones(k))
    assert (weights >= 0).all()
    head = _head([0], torch.ones(1, 1, dtype=torch.bool))
    tokens = torch.randn(1, 2, 2, D)
    out = head.pixel_embeddings(tokens, k, k)
    tokens2 = tokens.clone()
    tokens2[0, 1, 1] += 1.0
    out2 = head.pixel_embeddings(tokens2, k, k)
    torch.testing.assert_close(out[0, :k, :], out2[0, :k, :])
    torch.testing.assert_close(out[0, :, :k], out2[0, :, :k])
    assert not torch.allclose(out[0, k:, k:], out2[0, k:, k:])


def test_class_balanced_sampling() -> None:
    """A rare class gets about half of the draws, never padding or unlabeled pixels."""
    torch.manual_seed(0)
    head = _head([0, 1], torch.ones(2, 2, dtype=torch.bool), max_pixels=20)
    labels = torch.full((64, 1000), -1)
    labels[:, :900] = 0
    labels[:, 900:910] = 1
    idx, keep = head.sample_pixels(labels, 2)
    assert keep.all() and idx.shape == (64, 20)
    drawn = labels.gather(1, idx)
    assert (drawn >= 0).all()
    assert 7 <= (drawn == 1).sum(1).float().mean() <= 10
    # Fewer labeled pixels than P: all of them, the rest padding.
    labels = torch.full((1, 100), -1)
    labels[0, :5] = 0
    idx, keep = head.sample_pixels(labels, 2)
    assert keep.sum() == 5 and set(idx[keep].tolist()) == set(range(5))


def test_change_sample_needs_pre_and_post_encoded() -> None:
    """Change samples whose post side was masked out are not supervised."""
    head = _head([0], torch.ones(1, 1, dtype=torch.bool))
    labels = torch.zeros(2, 4, 4, 1, 1)
    batch = _batch(labels)
    ts = torch.tensor([[1, 0, 2020], [1, 6, 2021]])  # day, month (0-based), year
    mask = torch.full((2, 4, 4, 2, 3), MaskValue.ONLINE_ENCODER.value)
    mask[1, :, :, 1] = MaskValue.DECODER.value  # sample 1: post timestep hidden
    batch = MaskedOlmoEarthSample(
        **{
            **batch.as_dict(),
            "timestamps": ts[None].repeat(2, 1, 1),
            "sentinel2_l2a_mask": mask,
            "open_set_change_boundary": torch.tensor([[1, 1, 2021]] * 2).float(),
        }
    )
    valid = head.change_sample_valid(batch)
    assert valid.tolist() == [True, False]


def test_placeholder_and_curated_mappings(tmp_path: Path) -> None:
    """Placeholder drops residual names and keeps group-local exclusions."""
    assert is_residual_class_name("Background") and is_residual_class_name("non-crop")
    assert is_residual_class_name("no_building") and not is_residual_class_name(
        "Nonnative forest"
    )
    mapping = {
        "open_set": {
            "num_classes": 4,
            "classes": [
                {"global_id": 0, "name": "Wheat"},
                {"global_id": 1, "name": "Other"},
                {"global_id": 2, "name": "Building"},
                {"global_id": 3, "name": "Road"},
            ],
            "training_datasets": [{"global_ids": [0, 1]}, {"global_ids": [2, 3]}],
        },
        "open_set_regression": {"datasets": [{"value_range": [0.0, 1.0]}]},
    }
    g2c, allowed = placeholder_canonical_mapping(mapping)
    assert g2c.tolist() == [0, -1, 1, 2]
    assert allowed.tolist() == [[1, 0, 0], [0, 1, 1], [0, 1, 1]]
    g2c, allowed = curated_canonical_mapping(
        {"global_to_canonical": [0, -1, 1, 1], "classes": ["wheat", "built"]},
        {"exclusions": {"0": [1], "1": [0]}},
        4,
    )
    assert allowed.tolist() == [[True, False], [False, True]]
    # Config round trip with sha256 pinning.
    for name, obj in [
        ("cm.json", mapping),
        ("cc.json", {"global_to_canonical": [0, -1, 1, 1], "classes": ["a", "b"]}),
        ("ex.json", {"exclusions": {}}),
    ]:
        (tmp_path / name).write_text(json.dumps(obj))
    config = OpenSetPixelHeadConfig(
        class_mapping_path=str(tmp_path / "cm.json"),
        canonical_classes_path=str(tmp_path / "cc.json"),
        exclusions_path=str(tmp_path / "ex.json"),
        exclusions_sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="sha256"):
        config.build(D, MPS)
    config.exclusions_sha256 = None
    head = config.build(D, MPS)
    assert head.num_canonical == 2 and head.num_reg_datasets == 1


def _load_filter_module():
    path = (
        Path(__file__).resolve().parents[3]
        / "scripts/official/ft_efficient/select_ft_clean_indices.py"
    )
    spec = importlib.util.spec_from_file_location("select_ft_clean_indices", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ft_clean_filter_collisions(tmp_path: Path) -> None:
    """Square-footprint intersection in the window's UTM CRS; split tags unioned."""
    from pyproj import Transformer

    mod = _load_filter_module()
    crs = "EPSG:32610"
    cx, cy, half = 550_000.0, 5_270_000.0, 160.0
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    offsets = [(0, 0), (790, 0), (0, -790), (810, 0), (0, 810), (5000, 5000)]
    lon, lat = to_ll.transform(
        [cx + dx for dx, _ in offsets], [cy + dy for _, dy in offsets]
    )
    latlon = np.stack([lat, lon], 1)
    windows = pd.DataFrame(
        [dict(crs=crs, cx=cx, cy=cy, half=half, task="t", heldout=True)]
    )
    pairs = mod.find_collisions(latlon, windows, 640.0)
    assert sorted(pairs.sample_idx.tolist()) == [0, 1, 2]

    # Split tags: any val/test tag makes the window held out.
    window = tmp_path / "w"
    window.mkdir()
    meta = {
        "projection": {"crs": crs, "x_resolution": 10, "y_resolution": -10},
        "bounds": [55000, -527016, 55032, -526984],
        "options": {"split": "train", "olmoearth_evals_split": "val"},
    }
    (window / "metadata.json").write_text(json.dumps(meta))
    row = mod._read_window(str(window))
    assert row["heldout"] and row["half"] == 160
    assert row["cx"] == pytest.approx(550_160) and row["cy"] == pytest.approx(5_270_000)


def test_open_set_modalities_are_registered() -> None:
    """The label layers parse and are excluded from normalization."""
    for m in (
        Modality.OPEN_SET,
        Modality.OPEN_SET_REGRESSION,
        Modality.OPEN_SET_CHANGE_BOUNDARY,
    ):
        assert Modality.get(m.name).skip_normalization


@pytest.mark.parametrize("k", [1, 2, 3, 8])
def test_sparse_pixel_embeddings_match_dense(k: int) -> None:
    """pixel_embeddings_at == the dense map gathered at the same pixels (+ grads)."""
    torch.manual_seed(0)
    head = _head([0], torch.ones(1, 1, dtype=torch.bool))
    tokens = torch.randn(3, 2, 3, D, requires_grad=True)
    h, w = 2 * k, 3 * k
    pix = torch.randint(0, h * w, (3, 7))
    sparse = head.pixel_embeddings_at(tokens, k, k, pix)
    dense = head.pixel_embeddings(tokens, k, k).flatten(1, 2)
    ref = dense.gather(1, pix.unsqueeze(-1).expand(-1, -1, E))
    torch.testing.assert_close(sparse, ref)
    probe = torch.randn_like(ref)
    g1 = torch.autograd.grad((sparse * probe).sum(), [tokens, head.pixel_proj.weight])
    g2 = torch.autograd.grad((ref * probe).sum(), [tokens, head.pixel_proj.weight])
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b)


def test_h5_cache_free_space_guard(tmp_path: Path, monkeypatch) -> None:
    """The H5 cache stops growing below cache_min_free_gb (run O's two caches)."""
    import shutil
    from collections import namedtuple

    from upath import UPath

    from olmoearth_pretrain.data.dataset import OlmoEarthDataset

    ds = object.__new__(OlmoEarthDataset)
    ds.cache_dir = UPath(tmp_path)
    ds.cache_min_free_gb = 0.0
    assert ds._cache_has_room()
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(10, 9, 400e9))
    ds.cache_min_free_gb = 500.0
    assert not ds._cache_has_room()
    ds.cache_min_free_gb = 300.0
    assert ds._cache_has_room()


def test_forward_has_no_host_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """No data-dependent host reads (bool / item / tolist / nonzero) in forward."""
    torch.manual_seed(0)
    head = _head([0, 1, -1, 2], torch.ones(3, 3, dtype=torch.bool))
    labels = torch.randint(0, 4, (3, 4, 4)).float()
    labels[2] = 2  # unusable sample
    reg = torch.zeros(3, 4, 4, 1, 2)
    reg[0, :2, :, 0, 0] = 1
    reg[0, :2, :, 0, 1] = 1000
    batch = _batch(labels[..., None, None], reg)
    tokens = torch.randn(3, 2, 2, D)
    head(tokens, batch)  # warm the mixing-weight cache

    def _no_sync(*args: object, **kwargs: object) -> None:
        raise AssertionError("host sync in OpenSetPixelHead.forward")

    for name in ("__bool__", "item", "tolist", "nonzero"):
        monkeypatch.setattr(torch.Tensor, name, _no_sync)
    loss, metrics = head(tokens, batch)
    monkeypatch.undo()
    assert float(loss) > 0 and metrics["open_set/labeled_samples"] == 2


def test_finalize_open_set_metrics_ratios_and_gaps() -> None:
    """Step-level ratios over microbatches; NaN (not 0) when nothing was labeled."""
    acc = {
        "open_set/ce_sum": torch.tensor(6.0),  # e.g. microbatches with 3 + 0 samples
        "open_set/ce_samples": torch.tensor(3.0),
        "open_set/ce_correct": torch.tensor(5.0),
        "open_set/ce_pixels": torch.tensor(20.0),
        "open_set/mse_sum": torch.tensor(0.0),
        "open_set/mse_samples": torch.tensor(0.0),
    }
    counts = dict.fromkeys(acc, 2)
    finalize_open_set_metrics(acc, counts)
    averaged = {k: v / counts[k] for k, v in acc.items()}
    assert "open_set/ce_sum" not in averaged
    torch.testing.assert_close(averaged["open_set/ce"], torch.tensor(2.0))
    torch.testing.assert_close(averaged["open_set/acc"], torch.tensor(0.25))
    assert torch.isnan(averaged["open_set/mse"])


# ----------------------------------------------------------------------------------
# Many-dataset options (favyen/20261224-md-train): per-dataset softmax scope and
# dataset-temperature balancing.
# ----------------------------------------------------------------------------------
_MD_MAPPING = {
    "open_set": {
        "num_classes": 7,
        "classes": [
            {"global_id": 0, "slug": "a", "name": "Wheat"},
            {"global_id": 1, "slug": "a", "name": "Maize"},
            {"global_id": 2, "slug": "b", "name": "wheat"},
            {"global_id": 3, "slug": "b", "name": "Built"},
            {"global_id": 4, "slug": "b", "name": "Other"},
            {"global_id": 5, "slug": "c", "name": "Mine"},
            {
                "global_id": 6,
                "slug": None,
                "name": "road",
                "members": [{"slug": "c"}, {"slug": "d"}],
            },
        ],
        "training_datasets": [
            {"name": "a", "global_ids": [0, 1]},
            {"name": "b", "global_ids": [2, 3, 4]},
            {"name": "__presence_only__", "global_ids": [5, 6]},
        ],
    },
    "open_set_regression": {"datasets": [{"slug": "r", "value_range": [0.0, 1.0]}]},
}
# global -> canonical: wheat shared by a and b; "Other" removed.
_MD_CANON = {
    "global_to_canonical": [0, 1, 0, 2, -1, 3, 4],
    "classes": ["wheat", "maize", "built", "mine", "road"],
}


def _md_files(tmp_path: Path, exclusions: dict, counts: dict | None = None) -> dict:
    paths = {}
    for name, obj in [
        ("cm.json", _MD_MAPPING),
        ("cc.json", _MD_CANON),
        ("ex.json", {"exclusions": exclusions}),
        ("counts.json", counts or {}),
    ]:
        (tmp_path / name).write_text(json.dumps(obj))
        paths[name] = str(tmp_path / name)
    return paths


def _md_head(tmp_path: Path, exclusions: dict, **kwargs) -> OpenSetPixelHead:
    p = _md_files(tmp_path, exclusions, kwargs.pop("counts", None))
    return OpenSetPixelHeadConfig(
        pixel_embedding_dim=E,
        max_pixels_per_sample=10_000,
        loss_weight=1.0,
        class_mapping_path=p["cm.json"],
        canonical_classes_path=p["cc.json"],
        exclusions_path=p["ex.json"],
        dataset_counts_path=p["counts.json"] if "dataset_balance" in kwargs else None,
        **kwargs,
    ).build(D, MPS)


def test_dataset_scope_allowed_rows(tmp_path: Path) -> None:
    """Targets compete only with their own dataset's canonical classes.

    Cross-dataset exclusions (wheat <-> built) are dropped; inside the pooled
    presence-only group the curated exclusions (mine <-> road) still apply.
    """
    exclusions = {"0": [2], "2": [0], "3": [4], "4": [3]}
    head = _md_head(tmp_path, exclusions, softmax_scope="dataset")
    assert head.scoped
    # targets: wheat from a (g0), wheat from b (g2), built (g3), mine (g5), road (g6)
    target = torch.tensor([[0, 0, 2, 3, 4]])
    target_global = torch.tensor([[0, 2, 3, 5, 6]])
    allowed = head.allowed_classes(target, target_global)[0].int().tolist()
    assert allowed == [
        [1, 1, 0, 0, 0],  # a: wheat, maize
        [1, 0, 1, 0, 0],  # b: wheat, built (the removed "Other" has no row)
        [1, 0, 1, 0, 0],  # b: the curated built <-> wheat exclusion is gone
        [0, 0, 0, 1, 0],  # pooled group: mine excludes road
        [0, 0, 0, 0, 1],
    ]
    canonical = _md_head(tmp_path, exclusions)
    assert not canonical.scoped
    assert canonical.allowed_classes(target, target_global)[0].int().tolist()[0] == [
        1,
        1,
        0,
        1,
        1,
    ]


def test_dataset_scope_loss_matches_manual_ce(tmp_path: Path) -> None:
    """Scoped CE equals CE over the target dataset's canonical rows of the shared matrix."""
    torch.manual_seed(0)
    head = _md_head(tmp_path, {}, softmax_scope="dataset")
    labels = torch.tensor(
        [[0.0, 1.0], [2.0, 4.0]]
    )  # a:wheat, a:maize; b:wheat, b:other
    labels = labels[None].repeat(1, 1, 1)  # [1, 2, 2]
    tokens = torch.randn(1, 1, 1, D)
    loss, metrics = head(tokens, _batch(labels[..., None, None]))
    emb = head.pixel_embeddings(tokens, 2, 2).reshape(4, E)
    logits = head.cls_head(emb)
    rows = {0: [0, 1], 2: [0, 2]}  # dataset a: wheat, maize; dataset b: wheat, built
    per = []
    for p, g in enumerate([0, 1, 2, 4]):
        if g == 4:
            continue  # removed class
        c = _MD_CANON["global_to_canonical"][g]
        keep = rows[0] if g in (0, 1) else rows[2]
        sub = logits[p, keep]
        per.append(F.cross_entropy(sub[None], torch.tensor([keep.index(c)])))
    torch.testing.assert_close(loss, torch.stack(per).mean())
    assert metrics["open_set/ce_samples"] == 1


def test_dataset_balance_weights_normalized(tmp_path: Path) -> None:
    """w_d = Z n_d^(tau-1), E_natural[w] = 1; concept classes count all members."""
    counts = {"a": 900, "b": 100, "c": 50, "d": 50, "r": 0}
    head = _md_head(
        tmp_path,
        {},
        softmax_scope="dataset",
        dataset_balance="dataset_temperature",
        balance_temperature=0.5,
        counts=counts,
    )
    assert head.balanced
    n = torch.tensor([900.0, 100, 50, 50], dtype=torch.float64)
    z = n.sum() / n.sqrt().sum()
    w = head.class_balance_weight.double()
    torch.testing.assert_close(w[0], z * 900**-0.5, check_dtype=False)
    torch.testing.assert_close(w[2], z * 100**-0.5, check_dtype=False)
    torch.testing.assert_close(w[6], z * 100**-0.5, check_dtype=False)  # c + d
    assert float((n * (z * n**-0.5)).sum() / n.sum()) == pytest.approx(1.0)
    assert float(head.reg_balance_weight[0]) == 1.0  # no samples -> weight 1

    # The per-pixel CE is scaled by its dataset's weight.
    torch.manual_seed(0)
    tokens = torch.randn(2, 1, 1, D)
    labels = torch.zeros(2, 2, 2)
    labels[1] = 2  # sample 1: dataset b
    loss_bal, _ = head(tokens, _batch(labels[..., None, None]))
    torch.manual_seed(0)
    head.balanced = False
    plain = [
        head(tokens[i : i + 1], _batch(labels[i : i + 1, ..., None, None]))[0]
        for i in range(2)
    ]
    expected = (plain[0] * w[0] + plain[1] * w[2]) / 2
    torch.testing.assert_close(loss_bal.double(), expected)


def test_scope_and_balance_config_validation(tmp_path: Path) -> None:
    """Unknown scope / balance modes and a missing counts file are rejected."""
    with pytest.raises(ValueError, match="softmax_scope"):
        OpenSetPixelHeadConfig(softmax_scope="global").validate()
    with pytest.raises(ValueError, match="dataset_counts_path"):
        OpenSetPixelHeadConfig(dataset_balance="dataset_temperature").validate()


def test_finalize_open_set_metrics_any_prefix() -> None:
    """Every head / view prefix gets its own ratios."""
    acc = {}
    for prefix, ce in [("open_set", 2.0), ("open_set_unmasked_student", 4.0)]:
        acc[f"{prefix}/ce_sum"] = torch.tensor(ce)
        acc[f"{prefix}/ce_samples"] = torch.tensor(1.0)
        acc[f"{prefix}/ce_correct"] = torch.tensor(1.0)
        acc[f"{prefix}/ce_pixels"] = torch.tensor(4.0)
    counts = dict.fromkeys(acc, 1)
    finalize_open_set_metrics(acc, counts)
    assert float(acc["open_set/ce"]) == 2.0
    assert float(acc["open_set_unmasked_student/ce"]) == 4.0
    assert float(acc["open_set_unmasked_student/acc"]) == 0.25


def test_new_class_metrics(tmp_path: Path) -> None:
    """new_ce / new_acc cover only targets with global id >= the threshold; loss unchanged."""
    torch.manual_seed(0)
    counts = {"a": 900, "b": 100, "c": 50, "d": 50}
    base = _md_head(
        tmp_path,
        {},
        softmax_scope="dataset",
        dataset_balance="dataset_temperature",
        counts=counts,
    )
    head = _md_head(
        tmp_path,
        {},
        softmax_scope="dataset",
        dataset_balance="dataset_temperature",
        counts=counts,
        new_class_min_global_id=2,
    )
    head.load_state_dict(base.state_dict())
    # sample 0: dataset a only (old); sample 1: b:wheat (new) + a:maize (old)
    labels = torch.tensor([[[0.0, 1.0], [0.0, 1.0]], [[2.0, 1.0], [65535.0, 65535.0]]])
    tokens = torch.randn(2, 1, 1, D)
    torch.manual_seed(1)
    loss0, m0 = base(tokens, _batch(labels[..., None, None]))
    torch.manual_seed(1)
    loss, m = head(tokens, _batch(labels[..., None, None]))
    torch.testing.assert_close(loss, loss0)
    assert "open_set/new_ce_sum" not in m0
    assert m["open_set/new_ce_samples"] == 1 and m["open_set/new_ce_pixels"] == 1
    emb = head.pixel_embeddings(tokens, 2, 2)[1, 0, 0]
    logits = head.cls_head(emb)[[0, 2]]  # dataset b: wheat, built
    torch.testing.assert_close(
        m["open_set/new_ce_sum"], F.cross_entropy(logits[None], torch.tensor([0]))
    )
    acc = {
        k: v
        for k, v in m.items()
        if k.endswith(("_sum", "_samples", "_correct", "_pixels"))
    }
    cnt = dict.fromkeys(acc, 1)
    finalize_open_set_metrics(acc, cnt)
    assert "open_set/new_ce" in acc and "open_set/new_acc" in acc


def test_concat_repeats(tmp_path: Path) -> None:
    """A sub dataset with repeat r is built once and appears r times."""
    from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig

    class _Ds:
        built = 0

        def __init__(self, n: int) -> None:
            self.n = n

        def prepare(self) -> None:
            pass

        def __len__(self) -> int:
            return self.n

    class _Cfg:
        def __init__(self, n: int) -> None:
            self.n = n

        def build(self) -> _Ds:
            _Ds.built += 1
            return _Ds(self.n)

    cfg = OlmoEarthConcatDatasetConfig(
        dataset_configs=[_Cfg(5), _Cfg(2)], repeats=[1, 3]
    )
    ds = cfg.build()
    assert len(ds) == 11 and _Ds.built == 2
    assert ds.datasets[1] is ds.datasets[3]
    with pytest.raises(ValueError):
        OlmoEarthConcatDatasetConfig(dataset_configs=[_Cfg(1)], repeats=[1, 1]).build()
