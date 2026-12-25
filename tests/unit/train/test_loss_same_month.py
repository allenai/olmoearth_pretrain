"""Same-month false-negative masking in the vectorized patch-discrimination loss.

``ModalityPatchDiscriminationMaskedNegativesVec(same_month_threshold=c)`` (recipes:
``FR_PD_SAME_MONTH_FN``): for the continuous multitemporal modalities, a decoded token's
same-sample, same-month negatives with target cosine > ``c`` leave its softmax; a row
left with no negative is skipped, not its sample.
"""

import math
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.train.loss import ModalityPatchDiscriminationMaskedNegativesVec
from olmoearth_pretrain.train.masking import MaskValue

DEC = MaskValue.DECODER.value
TAU = 0.1
MAPS = ["worldcover"]
FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"


@pytest.fixture(autouse=True)
def highest_precision() -> Any:
    """Full fp32 matmuls: importing the recipe modules sets "medium" (bf16 CPU GEMMs)."""
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(precision)


def loss(threshold: float | None) -> ModalityPatchDiscriminationMaskedNegativesVec:
    """The v1.3 loss settings (maps masked at 0.999) with the option."""
    return ModalityPatchDiscriminationMaskedNegativesVec(
        tau=TAU,
        same_target_threshold=0.999,
        mask_negatives_for_modalities=MAPS,
        same_month_threshold=threshold,
    )


def batch(
    seed: int, b: int = 5, h: int = 3, w: int = 3, t: int = 4, d: int = 8
) -> tuple[TokensAndMasks, TokensAndMasks]:
    """S2 / S1 ``[B, h, w, T, 1, D]`` and a map, with same-month near-duplicate targets.

    Each S2 sample gets a homogeneous patch: in every month, the targets of a few cells
    are the same vector plus small noise (cosine > 0.99), and S1 has one sample whose
    month-0 decoded targets are all duplicates (its rows there lose every negative).
    """
    g = torch.Generator().manual_seed(seed)
    fields: dict[str, torch.Tensor] = {}
    tfields: dict[str, torch.Tensor] = {}
    for name in ("sentinel2_l2a", "sentinel1"):
        mask = torch.randint(0, 4, (b, h, w, t, 1), generator=g)
        mask[0, :, :, 0] = DEC  # sample 0 decodes all of month 0
        target = torch.randn(b, h, w, t, 1, d, generator=g)
        base = torch.randn(b, 1, 1, t, 1, d, generator=g)
        dup = base + 0.01 * torch.randn(b, h, w, t, 1, d, generator=g)
        target[:, :2] = dup[:, :2]  # rows 0-1 of every month: near-duplicates
        if name == "sentinel1":
            target[0, :, :, 0] = dup[0, :, :, 0]  # sample 0, month 0: all duplicates
        fields[name] = torch.randn(b, h, w, t, 1, d, generator=g)
        fields[f"{name}_mask"] = mask
        tfields[name] = target
        tfields[f"{name}_mask"] = mask
    wc_mask = torch.full((b, h, w, 1, 1), DEC)
    fields["worldcover"] = torch.randn(b, h, w, 1, 1, d, generator=g)
    fields["worldcover_mask"] = wc_mask
    tfields["worldcover"] = torch.randn(b, h, w, 1, 1, d, generator=g)
    tfields["worldcover_mask"] = wc_mask
    return TokensAndMasks(**fields), TokensAndMasks(**tfields)


def reference(
    preds: TokensAndMasks, targets: TokensAndMasks, threshold: float
) -> torch.Tensor:
    """Loop reference: per modality, per sample, per decoded row (float64)."""
    total = torch.zeros((), dtype=torch.float64)
    for name in ("sentinel2_l2a", "sentinel1", "worldcover"):
        p = getattr(preds, name).double()
        tg = getattr(targets, name).double()
        mask = getattr(preds, f"{name}_mask")
        b, h, w, t = p.shape[:4]
        months = torch.arange(t).view(1, 1, t, 1).expand(h, w, t, 1).reshape(-1)
        per_sample = []
        for s in range(b):
            dec = (mask[s].reshape(-1) == DEC).nonzero().flatten()
            if len(dec) == 0:
                continue
            ps = F.normalize(p[s].reshape(-1, p.shape[-1])[dec], dim=-1)
            ts = F.normalize(tg[s].reshape(-1, tg.shape[-1])[dec], dim=-1)
            mo = months[dec]
            sim = ts @ ts.T
            rows = []
            for i in range(len(dec)):
                keep = torch.ones(len(dec), dtype=torch.bool)
                if name in MAPS:
                    keep &= ~(sim[i] > 0.999)
                    keep[i] = True
                else:
                    drop = (mo == mo[i]) & (sim[i] > threshold)
                    drop[i] = False
                    if len(dec) > 1 and int(drop.sum()) == len(dec) - 1:
                        continue  # every negative masked: the row is skipped
                    keep &= ~drop
                logits = (ps[i] @ ts.T) / TAU
                logits = logits[keep]
                target_pos = int(keep[: i + 1].sum()) - 1
                rows.append(-torch.log_softmax(logits, 0)[target_pos] * 2 * TAU)
            if name in MAPS and len(dec) > 1:
                same = (sim > 0.999) & ~torch.eye(len(dec), dtype=torch.bool)
                if (same.sum(1) == len(dec) - 1).any():
                    continue  # the maps' whole-sample skip, unchanged
            if rows:
                per_sample.append(torch.stack(rows).mean())
        if per_sample:
            total = total + torch.stack(per_sample).mean()
    return total


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("threshold", [0.9, 0.98])
def test_matches_the_loop_reference(seed: int, threshold: float) -> None:
    """Same-month near-duplicate negatives leave the softmax; all-masked rows skip."""
    preds, targets = batch(seed)
    got = loss(threshold).compute(preds, targets)
    want = reference(preds, targets, threshold)
    torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-6)
    # The near-duplicates matter: the loss differs from the default.
    assert not torch.isclose(got, loss(None).compute(preds, targets))


def test_off_and_unreachable_threshold_are_the_default() -> None:
    """None: the default loss; a threshold no cosine exceeds: bitwise the same."""
    preds, targets = batch(3)
    default = ModalityPatchDiscriminationMaskedNegativesVec(
        tau=TAU, same_target_threshold=0.999, mask_negatives_for_modalities=MAPS
    ).compute(preds, targets)
    assert torch.equal(loss(None).compute(preds, targets), default)
    assert torch.equal(loss(1.0).compute(preds, targets), default)
    stats: dict[str, torch.Tensor] = {}
    loss(1.0).compute(preds, targets, stats=stats)
    assert set(stats) == {
        f"pd_same_month/{k}/{m}"
        for k in ("masked_negatives", "skipped_rows")
        for m in ("sentinel2_l2a", "sentinel1")
    }
    assert all(float(v) == 0.0 for v in stats.values())


def test_rows_skip_not_samples() -> None:
    """A row is skipped only when every one of its negatives is masked.

    S1 sample 0 decodes all of month 0 (near-duplicate targets) and some other months:
    its month-0 rows keep their other-month negatives, so no row is skipped. Decoding
    month 0 only, those 9 rows (and so that sample) are skipped; the other samples
    still count, as the loop reference says.
    """
    preds, targets = batch(4)
    stats: dict[str, torch.Tensor] = {}
    full = loss(0.98).compute(preds, targets, stats=stats)
    assert float(stats["pd_same_month/skipped_rows/sentinel1"]) == 0.0
    assert float(stats["pd_same_month/masked_negatives/sentinel1"]) > 0.0
    # Only month 0 decoded in sample 0: its rows (all near-duplicates) are skipped.
    assert preds.sentinel1_mask is not None
    mask = preds.sentinel1_mask.clone()
    mask[0, :, :, 1:] = 0
    preds = preds._replace(sentinel1_mask=mask)
    targets = targets._replace(sentinel1_mask=mask)
    stats = {}
    only = loss(0.98).compute(preds, targets, stats=stats)
    decoded = (mask == DEC).sum().item()
    assert float(stats["pd_same_month/skipped_rows/sentinel1"]) == pytest.approx(
        9 / decoded
    )
    torch.testing.assert_close(
        only.double(), reference(preds, targets, 0.98), rtol=1e-5, atol=1e-6
    )
    assert torch.isfinite(full) and torch.isfinite(only)


def test_truncated_bound_and_gradients() -> None:
    """The lean decode bound gives the same loss; gradients reach only decoded rows."""
    preds, targets = batch(5)
    bound = {
        name: int((getattr(preds, f"{name}_mask") == DEC).flatten(1).sum(1).max())
        for name in ("sentinel2_l2a", "sentinel1", "worldcover")
    }
    assert preds.sentinel2_l2a is not None and preds.sentinel2_l2a_mask is not None
    s2 = preds.sentinel2_l2a.clone().requires_grad_(True)
    preds = preds._replace(sentinel2_l2a=s2)
    a = loss(0.98).compute(preds, targets)
    b = loss(0.98).compute(preds, targets, max_decoded_tokens=bound)
    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
    grad = torch.autograd.grad(b, s2)[0]
    assert torch.isfinite(grad).all()
    s2_mask: torch.Tensor = preds.sentinel2_l2a_mask
    not_decoded = (s2_mask != DEC).unsqueeze(-1).expand_as(grad)
    assert (grad[not_decoded] == 0).all()
    assert grad.abs().sum() > 0


def test_settings_are_checked() -> None:
    """A threshold must be a cosine."""
    with pytest.raises(ValueError):
        loss(1.5)
    assert math.isclose(loss(0.98).same_month_threshold or 0, 0.98)


def test_recipe_reads_the_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR_PD_SAME_MONTH_FN sets the loss config's threshold (unset/0: absent)."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc

    common = lean_bench.common_components("lean_test")
    monkeypatch.delenv("FR_PD_SAME_MONTH_FN", raising=False)
    config: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert "same_month_threshold" not in config.loss_config.loss_config
    monkeypatch.setenv("FR_PD_SAME_MONTH_FN", "0")
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert "same_month_threshold" not in config.loss_config.loss_config
    monkeypatch.setenv("FR_PD_SAME_MONTH_FN", "0.98")
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.loss_config.loss_config["same_month_threshold"] == 0.98
    built = config.loss_config.build()
    assert built.same_month_threshold == 0.98
    for bad in ("1.5", "-0.2"):
        monkeypatch.setenv("FR_PD_SAME_MONTH_FN", bad)
        with pytest.raises(ValueError):
            lc.build_train_module_config(common, 128, 2e-4, 100)
