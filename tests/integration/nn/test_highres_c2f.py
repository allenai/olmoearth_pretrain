"""hr_c_c2f: coarse-to-fine encoder (the first ``coarse_blocks`` on merged fine cells).

* merge / expand round-trip shapes, masks and values at every fine factor, with
  partly visible and fully masked cells;
* ``coarse_blocks`` changes nothing when highres is at ``m = 1`` or absent;
* the coarse blocks see one highres token per base cell at base-grid positions, the
  fine blocks the fine grid; the same under the eval path (``fast_pass``, fine factor
  forced the way the geo-eval-harness wrapper does);
* a train step (small model, small teacher) at every fine factor;
* the hr_c_c2f script: run C's configs + ``coarse_blocks`` and one ViT-Base CPU step.
"""

import itertools
from typing import Any
from unittest.mock import patch

import pytest
import torch

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import (
    MaskedOlmoEarthSample,
    MaskValue,
    OlmoEarthSample,
)
from olmoearth_pretrain.internal.experiment import SubCmd
from olmoearth_pretrain.nn import flexi_vit
from olmoearth_pretrain.nn.flexi_vit import expand_coarse_update, merge_fine_tokens
from olmoearth_pretrain.nn.highres_distillation import HighresDistillationHeadConfig
from olmoearth_pretrain.nn.latent_mim import LatentMIM
from tests.integration.nn.test_highres_fine import _fine_batch, _fine_masking
from tests.integration.nn.test_highres_run_c import (
    HR,
    HR_NIR,
    S2,
    TP,
    B,
    _script_module,
    _small_train_module,
    _tile,
)
from tests.integration.nn.test_highres_run_c_distill import SMALL_TEACHER, _small_model

ONLINE = MaskValue.ONLINE_ENCODER.value


@pytest.mark.parametrize("fine", [1, 2, 3, 4])
def test_merge_expand_round_trip(fine: int) -> None:
    """Coarse token = mean over the cell's visible tokens; the update reaches every one."""
    g, t, s, d = 3, 2, 2, 5
    torch.manual_seed(fine)
    tokens = torch.randn(B, g * fine, g * fine, t, s, d)
    mask = torch.randint(0, 4, (B, g * fine, g * fine, t, s))
    mask[0] = MaskValue.DECODER.value  # nothing visible
    mask[1] = ONLINE  # everything visible
    coarse, coarse_mask = merge_fine_tokens(tokens, mask, fine)
    assert coarse.shape == (B, g, g, t, s, d)
    assert coarse_mask.shape == (B, g, g, t, s)
    cells = tokens.reshape(B, g, fine, g, fine, t, s, d)
    visible = (mask == ONLINE).reshape(B, g, fine, g, fine, t, s)
    assert ((coarse_mask == ONLINE) == visible.any(dim=4).any(dim=2)).all()
    assert (coarse_mask[0] == MaskValue.DECODER.value).all()
    assert (coarse_mask[1] == ONLINE).all()
    if fine > 1:
        # Some cells are partly visible.
        n_visible = visible.sum(dim=(2, 4))
        assert ((n_visible > 0) & (n_visible < fine * fine)).any()
    for b, i, j, k, c in itertools.product(*map(range, (B, g, g, t, s))):
        cell = cells[b, i, :, j, :, k, c]
        vis = visible[b, i, :, j, :, k, c]
        expected = cell[vis].mean(0) if vis.any() else cell.reshape(-1, d).mean(0)
        assert torch.allclose(coarse[b, i, j, k, c], expected, atol=1e-5)
    # No coarse-stage update: the fine tokens come back unchanged.
    assert torch.allclose(
        expand_coarse_update(tokens, coarse, coarse, fine), tokens, atol=1e-6
    )
    update = torch.randn_like(coarse)
    out = expand_coarse_update(tokens, coarse, coarse + update, fine)
    assert out.shape == tokens.shape
    delta = (out - tokens).reshape(B, g, fine, g, fine, t, s, d)
    assert torch.allclose(
        delta, update[:, :, None, :, None].expand_as(delta), atol=1e-5
    )
    if fine == 1:
        assert merge_fine_tokens(tokens, mask, 1) == (tokens, mask)
        assert expand_coarse_update(tokens, coarse, update, 1) is update


def _c2f_pair(coarse_blocks: int = 1) -> tuple[LatentMIM, LatentMIM]:
    """The small distillation model without and with coarse_blocks, same weights."""
    torch.manual_seed(0)
    plain = _small_model()
    torch.manual_seed(0)
    c2f = _small_model()
    c2f.encoder.coarse_blocks = coarse_blocks
    c2f.load_state_dict(plain.state_dict())
    return plain.eval(), c2f.eval()


def _encode(model: LatentMIM, masked: MaskedOlmoEarthSample, patch_size: int):
    with torch.no_grad():
        out = model.encoder(masked, patch_size)["tokens_and_masks"]
    return {k: v for k, v in out.as_dict().items() if v is not None}


@pytest.mark.parametrize("fine", [1, 2, 3])
def test_noop_at_m1_and_without_highres(fine: int) -> None:
    """coarse_blocks only changes the encoder when highres sits on a finer grid."""
    plain, c2f = _c2f_pair()
    patch_size = 2
    batch = _fine_batch(patch_size, fine)
    masked = _fine_masking(64, 64).build().apply_mask(batch, patch_size, 2)
    a, b = _encode(plain, masked, patch_size), _encode(c2f, masked, patch_size)
    assert a.keys() == b.keys()
    same = all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)
    assert same == (fine == 1)
    for name in (HR, HR_NIR):
        assert b[name].shape == a[name].shape
    # No highres at all: identical.
    no_hr = MaskedOlmoEarthSample(
        **{k: v for k, v in masked._asdict().items() if not k.startswith("highres")}
    )
    a, b = _encode(plain, no_hr, patch_size), _encode(c2f, no_hr, patch_size)
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)


class _BlockRecorder:
    """Sequence length and RoPE positions every block is called with."""

    def __init__(self, blocks: Any) -> None:
        self.calls: list[tuple[int, torch.Tensor]] = []
        self.handles = [
            blk.register_forward_pre_hook(self._hook, with_kwargs=True)
            for blk in blocks
        ]

    def _hook(self, _module: Any, _args: Any, kwargs: dict[str, Any]) -> None:
        self.calls.append((kwargs["x"].shape[1], kwargs["rope_positions"]))

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


def _hr_token_count(out: dict[str, torch.Tensor], name: str) -> int:
    return out[name].shape[1:-1].numel()


@pytest.mark.parametrize("fine", [2, 3, 4])
def test_coarse_and_fine_sequences(fine: int) -> None:
    """Block 0 sees one highres token per base cell on the base grid; block 1 the fine grid."""
    _plain, c2f = _c2f_pair()
    patch_size = 2
    batch = _fine_batch(patch_size, fine)
    masked = _fine_masking().build().apply_mask(batch, patch_size, 2)
    # Everything present visible.
    missing = MaskValue.MISSING.value
    masked = MaskedOlmoEarthSample(
        **{
            k: (
                torch.where(v == missing, v, torch.full_like(v, ONLINE))
                if k.endswith("_mask") and v is not None
                else v
            )
            for k, v in masked._asdict().items()
        }
    )
    rec = _BlockRecorder(c2f.encoder.blocks)
    with torch.no_grad():
        out = c2f.encoder(masked, patch_size, fast_pass=True)["tokens_and_masks"]
    rec.remove()
    out = {k: v for k, v in out.as_dict().items() if v is not None}
    (n_coarse, pos_coarse), (n_fine, pos_fine) = rec.calls
    hr_fine = sum(_hr_token_count(out, name) for name in (HR, HR_NIR))
    assert n_fine - n_coarse == hr_fine - hr_fine // (fine * fine)
    g = _tile(patch_size) // patch_size
    assert out[HR].shape[1:3] == (g * fine, g * fine)
    # Every coarse position (all modalities) is a base-grid position; the fine
    # stage adds the fine highres centres.
    base = pos_coarse[0].reshape(-1, 2).unique(dim=0)
    assert len(base) == g * g
    assert len(pos_fine[0].reshape(-1, 2).unique(dim=0)) > g * g


@pytest.mark.parametrize("forced", [2, 4])
def test_eval_path_forced_fine_factor(forced: int) -> None:
    """Highres only, fast_pass, m forced like the eval wrapper: merge and expand by m."""
    _plain, c2f = _c2f_pair()
    n = 8  # highres tokens per side
    torch.manual_seed(1)
    sample = OlmoEarthSample(
        highres=torch.rand(2, n * TP, n * TP, 1, 3),
        highres_nir=torch.rand(2, n * TP, n * TP, 1, 1),
        timestamps=torch.tensor([[[15, 6, 2020]]]).expand(2, -1, -1),
    )
    masked = MaskedOlmoEarthSample.from_olmoearthsample(sample)
    original = flexi_vit.fixed_input_fine_factors
    # Without forcing highres is its own base grid (m = 1): all blocks fine.
    assert original({HR: torch.zeros(2, n, n, 1, 1, 4)}) == {HR: 1}
    rec = _BlockRecorder(c2f.encoder.blocks)
    flexi_vit.fixed_input_fine_factors = lambda tokens: dict.fromkeys(
        original(tokens), forced
    )
    try:
        with torch.no_grad():
            out = c2f.encoder(masked, 1, fast_pass=True)["tokens_and_masks"]
    finally:
        flexi_vit.fixed_input_fine_factors = original
        rec.remove()
    (n_coarse, pos_coarse), (n_fine, _pos_fine) = rec.calls
    assert n_fine == 2 * n * n  # highres + highres_nir, one band set each
    assert n_coarse == n_fine // (forced * forced)
    assert out.highres.shape[1:3] == (n, n)
    assert torch.isfinite(out.highres).all()
    # Coarse positions are the integer base grid, scaled.
    rows = pos_coarse[0, :, 0].unique()
    assert len(rows) == n // forced
    steps = rows.diff()
    assert torch.allclose(steps, steps[0].expand_as(steps))


@pytest.mark.parametrize("fine", [1, 2, 3, 4])
@pytest.mark.parametrize("patch_size", [1, 4])
def test_c2f_train_step(patch_size: int, fine: int) -> None:
    """Train-module forward/backward with both distillation terms at every fine factor."""
    batch = _fine_batch(patch_size, fine)
    for seed in range(40):
        torch.manual_seed(100 * patch_size + seed)
        masked = _fine_masking(64, 64).build().apply_mask(batch, patch_size, 2)
        mask = getattr(masked, f"{HR}_mask")
        if (mask == MaskValue.DECODER.value).any() and (mask == ONLINE).any():
            break
    _plain, model = _c2f_pair()
    model.train()
    train_module = _small_train_module(model)
    model.zero_grad()
    loss, latent, decoded, _target, metrics = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg, location_query_patch_size=1
    )
    assert metrics is not None and torch.isfinite(loss)
    assert torch.isfinite(metrics["loss_terms/hr_distill_enc"])
    assert torch.isfinite(metrics["loss_terms/hr_distill_dec"])
    g = _tile(patch_size) // patch_size
    assert latent.highres.shape[1:3] == decoded.highres.shape[1:3] == (g * fine,) * 2
    loss.backward()
    for i in (0, 1):
        grads = [p.grad for p in model.encoder.blocks[i].parameters()]
        assert all(x is not None and torch.isfinite(x).all() for x in grads)
        assert any((x != 0).any() for x in grads)


def test_hr_c_c2f_script() -> None:
    """Run C's configs + coarse_blocks = 8; one ViT-Base CPU step at m = 2."""
    c2f = _script_module("hr_c_c2f")
    run_c = _script_module("hr_c_fine_distill")
    script = "scripts/official/v1_3/highres/hr_c_c2f.py"
    common = c2f.build_common_components(script, SubCmd.dry_run, "t", "local", [])
    model_config = c2f.build_model_config(common)
    assert model_config.encoder_config.coarse_blocks == 8
    assert model_config.encoder_config.depth == 12
    model_config.encoder_config.coarse_blocks = None
    assert model_config.as_config_dict() == (
        run_c.build_model_config(common).as_config_dict()
    )
    tm_config = c2f.build_train_module_config(common)
    assert tm_config.as_config_dict() == (
        run_c.build_train_module_config(common).as_config_dict()
    )
    dl_config = c2f.build_dataloader_config(common)
    assert dl_config.as_config_dict() == (
        run_c.build_dataloader_config(common).as_config_dict()
    )

    model_config.encoder_config.coarse_blocks = 8
    # A small random teacher: no checkpoint read in tests.
    model_config.highres_distillation_head_config = HighresDistillationHeadConfig(
        **SMALL_TEACHER
    )
    model: LatentMIM = model_config.build()
    assert model.encoder.coarse_blocks == 8
    tm_config.rank_microbatch_size = 2
    tm_config.compile_model = False
    tm_config.dp_config = None
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = tm_config.build(model, device=torch.device("cpu"))
    patch_size, fine = 4, 2
    batch = _fine_batch(patch_size, fine)
    batch = OlmoEarthSample(
        **{k: v[:2] for k, v in batch.as_dict().items() if v is not None}
    )
    torch.manual_seed(0)
    masked = dl_config.masking_config.build().apply_mask(batch, patch_size, 2)
    rec = _BlockRecorder(model.encoder.blocks)
    loss, latent, _decoded, _target, metrics = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg, location_query_patch_size=1
    )
    rec.remove()
    assert metrics is not None and torch.isfinite(loss)
    lengths = [n for n, _ in rec.calls]
    assert len(lengths) == 12
    assert len(set(lengths[:8])) == len(set(lengths[8:])) == 1
    assert lengths[0] < lengths[8]
    assert latent.highres.shape[1] == masked.sentinel2_l2a.shape[1] // patch_size * 2
    assert S2 in latent.as_dict()
    loss.backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    assert Modality.HIGHRES.token_pixels == TP
