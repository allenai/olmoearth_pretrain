"""Tests for olmoearth_pretrain.nn.seasonal and the encoder's seasonal switches."""

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.encodings import timestamps_to_days
from olmoearth_pretrain.nn.flexi_vit import EncoderConfig, PerceiverConfig
from olmoearth_pretrain.nn.seasonal import (
    RANGE_ID,
    RANGES,
    RangeHeads,
    causal_cutoffs,
    center_crop,
    draw_ranges,
    period_index,
    quantize_int8_st,
    range_keep_mask,
    restrict_to_timesteps,
    seasonal_loss,
    valid_timesteps,
)


def _timestamps(b: int, t: int, start_day: int = 6) -> torch.Tensor:
    """30-day period starts from Jan ``start_day`` 2020 (day, month0, year)."""
    base = np.datetime64("2020-01-01") + np.timedelta64(start_day - 1, "D")
    rows = []
    for i in range(t):
        d = (base + np.timedelta64(30 * i, "D")).astype(object)
        rows.append([d.day, d.month - 1, d.year])
    return torch.tensor(rows, dtype=torch.long)[None].repeat(b, 1, 1)


def _sample(b: int = 2, hw: int = 4, t: int = 12) -> MaskedOlmoEarthSample:
    torch.manual_seed(0)
    s2 = torch.rand(b, hw, hw, t, 12)
    mask = torch.full((b, hw, hw, t, 3), MaskValue.ONLINE_ENCODER.value)
    # sample 1 misses its 4th timestep
    mask[1, :, :, 3] = MaskValue.MISSING.value
    s2[1, :, :, 3] = MISSING_VALUE
    return MaskedOlmoEarthSample(
        timestamps=_timestamps(b, t), sentinel2_l2a=s2, sentinel2_l2a_mask=mask
    )


def _encoder(causal: bool = False):
    config = EncoderConfig(
        supported_modality_names=["sentinel2_l2a"],
        embedding_size=32,
        max_patch_size=4,
        min_patch_size=1,
        num_heads=2,
        mlp_ratio=2.0,
        depth=2,
        drop_path=0.0,
        max_sequence_length=12,
        position_encoding="rope_3d_mixed",
        rope_temporal_coordinate_scale=1 / 30,
        rope_mixed_base=10000.0,
        perceiver_config=PerceiverConfig(
            register_dim=32,
            latent_depth=1,
            per_depth_read_proj=True,
            attn_dim=32,
            student_dims=[8],
            student_output_norm=True,
            pixel_latents=True,
            eval_latent_stride=1,
        ),
        temporal_causal=causal or None,
    )
    enc = config.build()
    enc.eval()
    return enc


def test_ranges_enumeration() -> None:
    """78 ordered (a, b) ranges inside the year."""
    assert len(RANGES) == 78
    assert RANGES[RANGE_ID[(3, 7)]] == (3, 7)
    assert all(0 <= a <= b < 12 for a, b in RANGES)


def test_period_index_and_valid() -> None:
    """Periods count from the first timestep; MISSING timesteps are not valid."""
    batch = _sample()
    periods = period_index(batch.timestamps)
    assert periods[0].tolist() == list(range(12))
    valid = valid_timesteps(batch)
    assert valid[0].all()
    assert valid[1].tolist() == [i != 3 for i in range(12)]


def test_draw_ranges_rules() -> None:
    """Column 0 is the prefix; other ranges end inside it and hold data."""
    batch = _sample(b=4)
    periods = period_index(batch.timestamps)
    valid = valid_timesteps(batch)
    rng = np.random.default_rng(0)
    for prefix_only in (False, True):
        for _ in range(50):
            d = draw_ranges(periods, valid, 3, prefix_only, rng)
            for i in range(4):
                x = int(d.x[i])
                assert RANGES[int(d.range_ids[i, 0])] == (0, x)
                for j in range(3):
                    a, b = RANGES[int(d.range_ids[i, j])]
                    assert b <= x
                    if prefix_only:
                        assert a == 0
                    # contains at least one valid period
                    assert valid[i][(periods[i] >= a) & (periods[i] <= b)].any()


def test_heads_identity_at_init() -> None:
    """Both head kinds start as the identity."""
    x = torch.randn(3, 5, 16)
    ids = torch.tensor([0, 10, 77])
    for kind in ("linear", "mlp"):
        heads = RangeHeads(dim=16, kind=kind)
        assert torch.allclose(heads(x, ids), x, atol=1e-6)


def test_quantize_straight_through() -> None:
    """int8 round trip is close and passes gradients unchanged."""
    x = (torch.rand(100) * 1.8 - 0.9).requires_grad_()
    y = quantize_int8_st(x)
    assert (y - x).abs().max() < 0.02
    y.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))


def test_seasonal_loss_valid_mask() -> None:
    """Invalid samples are ignored; an all-invalid batch still has a graph."""
    pred = torch.randn(2, 4, 8, requires_grad=True)
    target = pred.detach().clone()
    target[1] = -target[1]
    loss, m = seasonal_loss(pred, target, torch.tensor([True, False]), 0.0)
    assert loss.item() < 1e-5
    loss, _ = seasonal_loss(pred, target, torch.tensor([False, False]), 1.0)
    loss.backward()  # still has a graph
    assert loss.item() == 0.0


@pytest.mark.parametrize("a,b", [(0, 4), (2, 6), (5, 11)])
def test_masking_equals_slicing(a: int, b: int) -> None:
    """Teacher-style eval forward on a MISSING-masked range == on the sliced input."""
    torch.manual_seed(1)
    enc = _encoder()
    batch = _sample()
    periods = period_index(batch.timestamps)
    keep = range_keep_mask(periods, torch.tensor([a, a]), torch.tensor([b, b]))
    masked = restrict_to_timesteps(batch, keep)
    with torch.no_grad():
        out_masked = enc(masked, patch_size=2)["student_registers"]
        for i in range(2):
            sl = slice(a, b + 1)
            one = MaskedOlmoEarthSample(
                timestamps=batch.timestamps[i : i + 1, sl],
                sentinel2_l2a=batch.sentinel2_l2a[i : i + 1, :, :, sl],
                sentinel2_l2a_mask=batch.sentinel2_l2a_mask[i : i + 1, :, :, sl],
            )
            out_one = enc(one, patch_size=2)["student_registers"]
            assert torch.allclose(out_masked[i : i + 1], out_one, atol=1e-5), (a, b, i)


def test_causal_prefix_reads_equal_sliced_prefix() -> None:
    """A causal encoder's per-prefix read == the same encoder run on only the prefix."""
    torch.manual_seed(2)
    enc = _encoder(causal=True)
    batch = _sample()
    periods = period_index(batch.timestamps)
    xs = [torch.tensor([3, 3]), torch.tensor([7, 5])]
    cut = torch.stack(
        [causal_cutoffs(batch.timestamps, periods, x, 1 / 30) for x in xs], 1
    )
    enc.prefix_cutoffs = cut
    with torch.no_grad():
        out = enc(batch, patch_size=2)
    enc.prefix_cutoffs = None
    grids = out["prefix_student_registers"]
    with torch.no_grad():
        for k, x in enumerate(xs):
            for i in range(2):
                sl = slice(0, int(x[i]) + 1)
                one = MaskedOlmoEarthSample(
                    timestamps=batch.timestamps[i : i + 1, sl],
                    sentinel2_l2a=batch.sentinel2_l2a[i : i + 1, :, :, sl],
                    sentinel2_l2a_mask=batch.sentinel2_l2a_mask[i : i + 1, :, :, sl],
                )
                ref = enc(one, patch_size=2)["student_registers"]
                assert torch.allclose(grids[i : i + 1, k], ref, atol=1e-5), (k, i)


def test_causal_cutoff_uses_rope_time() -> None:
    """The cutoff sits between the last kept and first dropped timestep."""
    ts = _timestamps(1, 12)
    periods = period_index(ts)
    cut = causal_cutoffs(ts, periods, torch.tensor([4]), 1 / 30)
    days = timestamps_to_days(ts)[0] / 30
    assert days[4] < cut[0] < days[5]


@pytest.mark.parametrize("hw,expect", [(4, 4), (3, 2), (1, None)])
def test_center_crop_rounds_to_patch_multiple(hw: int, expect: int | None) -> None:
    """Odd tiles are cropped to a multiple of the patch size; sub-patch tiles skip."""
    out = center_crop(_sample(hw=hw), 16, multiple=2)
    if expect is None:
        assert out is None
    else:
        assert out.sentinel2_l2a.shape[1:3] == (expect, expect)
        assert out.sentinel2_l2a_mask.shape[1:3] == (expect, expect)
