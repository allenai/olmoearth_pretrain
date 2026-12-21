"""Round-4 FTC fine-tuning options (2026-12-21), all off by default.

* ``pair_average_timesteps`` (FT9, ``ft_timestep_pair_avg``): average adjacent timestep
  pairs of the (normalized) inputs, T -> ceil(T / 2).
* ``consistency_kl`` (FT6 variant b, ``ft_mixed_ps_consistency_alpha``): KL of the
  deploy-patch-size logits to the stop-gradient fine-patch-size logits of the same batch.

FT10 (mixres at FT on models pretrained without it) needs no code here: ft_mixres_fraction
already exists, and FlexiPatchEmbed embeds a patch smaller than its base size by resizing
the input patch to the base size, i.e. with the kernel ``R^T w`` (R = the resize matrix),
which is the exact adjoint form of a resized kernel. A fixed-ps8 model therefore already
has a ps4 patch embedding (use the per-patch resize of the leak-fix harness for it).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.evals.datasets.configs import TaskType
from olmoearth_pretrain.nn.encodings import _DAYS_BEFORE_MONTH, timestamps_to_days

# As ft_timestep_stride: only multi-month series are shortened.
MIN_PAIR_TIMESTEPS = 7
_MISSING = MaskValue.MISSING.value
PAIR_AVG_MODES = ("mid", "first")


def _days_to_timestamps(days: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Inverse of ``timestamps_to_days`` (anchor 2000): days -> (day, month0, year)."""
    year = torch.floor(days / 365.25)
    doy = (days - year * 365.25).clamp(0, 364.999)  # 0-based day of year
    table = _DAYS_BEFORE_MONTH.to(days.device)
    month = (torch.bucketize(doy, table, right=True) - 1).clamp(0, 11)
    day = torch.floor(doy - table[month]) + 1
    out = torch.stack([day, month.to(days.dtype), year + 2000], dim=-1)
    return out.to(like.dtype)


def pair_average_timesteps(
    batch: MaskedOlmoEarthSample, mode: str
) -> MaskedOlmoEarthSample:
    """Average adjacent timestep pairs (0,1), (2,3), ... of every multi-temporal modality.

    Valid-aware: per pixel and channel (or band set, as the mask has it), the mean runs over the pair's non-MISSING
    timesteps; the merged timestep is MISSING only where both are, and otherwise takes
    the smaller mask value of the two (ONLINE_ENCODER in fine-tuning). An odd last
    timestep is kept as it is. Batches with fewer than MIN_PAIR_TIMESTEPS timesteps are
    returned unchanged.

    mode "mid": timestamps = the pair's midpoint (in days, converted back to
    (day, month, year)); "first": the pair's first timestamp, a (day, month) stamp of the
    kind seen in pretraining.
    """
    if not mode or batch.timestamps is None:
        return batch
    if mode not in PAIR_AVG_MODES:
        raise ValueError(f"ft_timestep_pair_avg must be one of {PAIR_AVG_MODES}")
    ts = batch.timestamps
    t = ts.shape[1]
    if t < MIN_PAIR_TIMESTEPS:
        return batch
    n = t // 2
    d = batch.as_dict()
    out = dict(d)
    if mode == "mid":
        days = timestamps_to_days(ts[:, : 2 * n])
        mid = (days[:, 0::2] + days[:, 1::2]) / 2
        new_ts = _days_to_timestamps(mid, ts)
    else:
        new_ts = ts[:, 0 : 2 * n : 2]
    out["timestamps"] = torch.cat([new_ts, ts[:, 2 * n :]], dim=1)
    for name in batch.modalities:
        data = d[name]
        mname = MaskedOlmoEarthSample.get_masked_modality_name(name)
        mask = d.get(mname)
        if not isinstance(data, torch.Tensor) or data.dim() != 5 or data.shape[3] != t:
            continue
        if mask is None:
            raise ValueError(f"{name} has no mask")
        valid = mask != _MISSING
        if mask.shape == data.shape:  # per-channel mask (eval datasets)
            chan = valid
        else:  # [B, H, W, T, S] band-set mask -> per-channel validity
            band_sets = Modality.get(name).bandsets_as_indices()
            if mask.shape[-1] != len(band_sets):
                raise ValueError(f"{name}: mask {mask.shape} vs data {data.shape}")
            chan = torch.zeros_like(data, dtype=torch.bool)
            for s, idx in enumerate(band_sets):
                chan[..., idx] = valid[..., s : s + 1]
        a, b = data[:, :, :, 0 : 2 * n : 2], data[:, :, :, 1 : 2 * n : 2]
        va, vb = chan[:, :, :, 0 : 2 * n : 2], chan[:, :, :, 1 : 2 * n : 2]
        both = va & vb
        # mean of the valid ones; where neither is valid keep the first (still MISSING)
        merged = torch.where(both, (a.float() + b.float()) / 2, a.float())
        merged = torch.where(~va & vb, b.float(), merged).to(data.dtype)
        ma, mb = mask[:, :, :, 0 : 2 * n : 2], mask[:, :, :, 1 : 2 * n : 2]
        out[name] = torch.cat([merged, data[:, :, :, 2 * n :]], dim=3)
        out[mname] = torch.cat([torch.minimum(ma, mb), mask[:, :, :, 2 * n :]], dim=3)
    return MaskedOlmoEarthSample.from_dict(out)


def consistency_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    label: torch.Tensor,
    task_type: TaskType,
    temperature: float,
) -> torch.Tensor:
    """T^2 * KL(softmax(teacher / T) || softmax(student / T)); teacher is detached.

    classification: (B, C) both, mean over samples. segmentation: (B, C, H, W) both
    (pixel space), mean over labeled pixels (label != -1), the pixels the task loss sees.
    """
    t = temperature
    s = student_logits.float() / t
    te = teacher_logits.detach().float() / t
    if task_type == TaskType.SEGMENTATION:
        s, te = s.permute(0, 2, 3, 1), te.permute(0, 2, 3, 1)
    logp_s = F.log_softmax(s, dim=-1)
    logp_t = F.log_softmax(te, dim=-1)
    kl = (logp_t.exp() * (logp_t - logp_s)).sum(-1)
    if task_type == TaskType.SEGMENTATION:
        valid = label != -1
        kl = kl[valid] if valid.any() else kl.new_zeros(1)
    return kl.mean() * (t * t)
