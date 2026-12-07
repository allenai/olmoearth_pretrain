"""Random-crop packed FT dataset and fine-tuned weight EMA (2026-12-07)."""

import torch
from torch import nn
from torch.utils.data import Dataset

from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.evals.datasets.packed import (
    PackedEvalDataset,
    RandomCropPackedDataset,
    build_pack,
)
from olmoearth_pretrain.evals.finetune.train import WeightEMA, _ema_key

H = W = 8
T = 2


class _CoordDataset(Dataset):
    """Samples whose imagery band 0 and label both encode the pixel's (row, col)."""

    def __len__(self) -> int:
        return 3

    def __getitem__(self, i: int) -> tuple[MaskedOlmoEarthSample, torch.Tensor]:
        rows = torch.arange(H).view(H, 1).expand(H, W)
        cols = torch.arange(W).view(1, W).expand(H, W)
        code = (100 * i + 10 * rows + cols).float()
        s2 = torch.zeros(H, W, T, 12)
        s2[..., 0] = code.view(H, W, 1)
        sample = MaskedOlmoEarthSample(
            timestamps=torch.tensor([[1, 0, 2020], [1, 6, 2020]], dtype=torch.int32),
            sentinel2_l2a=s2,
            sentinel2_l2a_mask=torch.zeros(H, W, T, 12, dtype=torch.long),
        )
        return sample, code.long()


def _pack(tmp_path) -> PackedEvalDataset:
    out = str(tmp_path / "train")
    build_pack(_CoordDataset(), out, t_max=T, num_workers=0, chunk=1)
    return PackedEvalDataset(out)


def test_random_crop_aligns_image_and_label(tmp_path) -> None:
    """Imagery, masks and label share one random offset per sample."""
    ds = RandomCropPackedDataset(_pack(tmp_path), crop=4, repeats=2)
    assert len(ds) == 6
    offsets = set()
    torch.manual_seed(0)
    for idx in range(len(ds)):
        sample, label = ds[idx]
        assert label.shape == (4, 4)
        assert sample.sentinel2_l2a.shape == (4, 4, T, 12)
        assert sample.sentinel2_l2a_mask.shape == (4, 4, T, 12)
        assert sample.timestamps.shape == (T, 3)
        img = sample.sentinel2_l2a[:, :, 0, 0].round().long()
        assert torch.equal(img, label)  # same offset for imagery and label
        assert int(label[0, 0]) // 100 == idx // 2  # repeats map to the same window
        # contiguous 4x4 block of the original grid
        r0, c0 = (int(label[0, 0]) % 100) // 10, int(label[0, 0]) % 10
        assert int(label[3, 3]) % 100 == 10 * (r0 + 3) + (c0 + 3)
        offsets.add((r0, c0))
    assert len(offsets) > 1  # crops are random, not fixed


def test_weight_ema_update_and_checkpoint() -> None:
    """Bias-corrected EMA: running mean early, decay-weighted later; checkpoint round trip."""
    torch.manual_seed(0)
    m = nn.Linear(3, 2)
    w0 = m.weight.detach().clone()
    ema = WeightEMA(m, decay=0.5)
    assert torch.allclose(ema.state_dict(m)["weight"], w0)  # no update yet
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)  # one update: exactly the current weights
    assert torch.allclose(ema.state_dict(m)["weight"], w0 + 1.0)
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)  # (0.5 * 0.5 * (w0 + 1) + 0.5 * (w0 + 2)) / (1 - 0.25)
    expect = (0.25 * (w0 + 1.0) + 0.5 * (w0 + 2.0)) / 0.75
    sd = ema.state_dict(m)
    assert torch.allclose(sd["weight"], expect)
    assert torch.allclose(m.weight, w0 + 2.0)  # module untouched
    slow = WeightEMA(m, decay=0.999)  # different decays give different weights
    for _ in range(3):
        with torch.no_grad():
            m.weight.add_(1.0)
        slow.update(m)
        ema.update(m)
    assert not torch.allclose(slow.state_dict(m)["weight"], ema.state_dict(m)["weight"])
    state = ema.to_checkpoint()
    ema2 = WeightEMA(m, decay=0.5)
    ema2.load_checkpoint(state)
    assert ema2.num_updates == 5
    assert torch.allclose(ema2.state_dict(m)["weight"], ema.state_dict(m)["weight"])
    assert _ema_key(0.999) == "ema0.999"
    assert _ema_key(0.9999) == "ema0.9999"
