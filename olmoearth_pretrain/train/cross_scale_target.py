"""Cross-scale EMA target: a coarse-patch student predicts a finer-patch EMA teacher.

The student encodes a sample at patch size ``p`` (e.g. 8). The EMA copy of the encoder
(``LatentMIM.ema_target_encoder``) tokenises the same unmasked sample at ``p / r``
(e.g. 4: ``FlexiPatchEmbed`` resizes each requested patch to the kernel size), so it
returns ``r x r`` tokens per student cell. The decoder's aux head predicts all of them
from each cell's decoder token (``PredictorConfig.aux_output_factor = r * r``); this
module moves those predictions onto the teacher's grid so the usual latent loss
applies, with every teacher token of a masked cell as a decode position.

The teacher pass has ``r * r`` times the student's tokens, so it runs on the first
``n`` samples of each microbatch, ``n`` set by a cost budget in linear-equivalent
tokens (``fine_patch_distill.num_distill_samples``).
"""

from torch import Tensor

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.train.fine_patch_distill import (
    num_distill_samples,
    sample_side,
    teacher_tokens_per_sample,
)


def num_cross_scale_samples(
    batch: MaskedOlmoEarthSample,
    modalities: list[str],
    teacher_patch_size: int,
    cost_budget: float | None,
) -> int:
    """Samples of ``batch`` the teacher runs on (all of them without a budget)."""
    if cost_budget is None:
        return batch.batch_size
    side = sample_side(batch, modalities)
    tokens = teacher_tokens_per_sample(batch, modalities, side, teacher_patch_size)
    return num_distill_samples(batch.batch_size, tokens, cost_budget)


def first_samples(batch: MaskedOlmoEarthSample, n: int) -> MaskedOlmoEarthSample:
    """The first ``n`` samples of ``batch`` (every field sliced along the batch dim)."""
    if n >= batch.batch_size:
        return batch
    updates: dict[str, Tensor] = {}
    for name in batch._fields:
        value = getattr(batch, name)
        if value is not None:
            updates[name] = value[:n]
    return batch._replace(**updates)


def aux_to_fine_grid(
    aux: TokensAndMasks, modalities: list[str], ratio: int, n: int
) -> TokensAndMasks:
    """The first ``n`` samples' aux predictions on the ``ratio``-times finer grid.

    ``aux.<modality>`` is ``[B, H, W, T, S, ratio * ratio * D]``: the predictions for
    the ``ratio x ratio`` teacher tokens of each cell, row-major. Returns tokens
    ``[n, H * ratio, W * ratio, T, S, D]`` in float32 and the masks repeated over each
    cell's teacher tokens.
    """
    fields: dict[str, Tensor] = {}
    for name in modalities:
        if not Modality.get(name).is_spatial:
            raise ValueError(f"the cross-scale target needs spatial modalities: {name}")
        tokens = getattr(aux, name)[:n].float()
        mask_name = MaskedOlmoEarthSample.get_masked_modality_name(name)
        mask = getattr(aux, mask_name)[:n]
        b, h, w, t, s, width = tokens.shape
        if width % (ratio * ratio):
            raise ValueError(
                f"aux width {width} is not a multiple of ratio^2 = {ratio * ratio}"
            )
        dim = width // (ratio * ratio)
        tokens = tokens.reshape(b, h, w, t, s, ratio, ratio, dim)
        tokens = tokens.permute(0, 1, 5, 2, 6, 3, 4, 7)
        fields[name] = tokens.reshape(b, h * ratio, w * ratio, t, s, dim)
        fields[mask_name] = mask.repeat_interleave(ratio, dim=1).repeat_interleave(
            ratio, dim=2
        )
    return TokensAndMasks(**fields)
