"""Round 4 runs Splus / Sdistill: the sandwich encoder with the chunked forward and distillation."""

import copy

import pytest
import torch

from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.nn.sandwich import SandwichConfig
from olmoearth_pretrain.train.fine_patch_distill import fine_patch_distill_loss
from olmoearth_pretrain.train.train_module.latent_mim import LatentMIMTrainModuleConfig

from . import test_chunked_forward as chunked
from . import test_fine_patch_distill as distill
from .test_fine_patch_distill import (  # noqa: F401  (fixtures)
    teacher_dir,
    train_module_config,
)

torch.set_default_device("cpu")


def _sandwich(config: LatentMIMConfig, fine_window: int | None) -> LatentMIMConfig:
    config = copy.deepcopy(config)
    depth = config.encoder_config.depth
    config.encoder_config.sandwich_config = SandwichConfig(
        coarse_block_ids=list(range(1, depth)), factor=2, fine_window=fine_window
    )
    return config


@pytest.mark.parametrize("fine_window", [None, 2])
def test_chunked_forward_matches_full_batch_sandwich(
    set_random_seeds: None, monkeypatch: pytest.MonkeyPatch, fine_window: int | None
) -> None:
    """Splus: chunking the forward leaves the loss and gradients of a sandwich model unchanged."""
    plain = chunked._model_config()
    plain.encoder_config.depth = 2
    monkeypatch.setattr(chunked, "_model_config", lambda: _sandwich(plain, fine_window))
    patch_size, lqps = 2, 1
    loss, grads, full = chunked._loss_and_grads(None, patch_size, lqps)
    assert any("sandwich" in n for n in grads)
    batch = chunked._batch()
    assert full.num_forward_chunks(batch, patch_size, lqps) == 1
    limit = batch.batch_size * 64 // 2
    loss_c, grads_c, module_c = chunked._loss_and_grads(limit, patch_size, lqps)
    assert module_c.num_forward_chunks(batch, patch_size, lqps) == 2
    torch.testing.assert_close(loss_c, loss, rtol=1e-5, atol=1e-6)
    assert grads_c.keys() == grads.keys()
    for name, g in grads.items():
        chunked._assert_grad_close(grads_c[name], g, name)


# Global fine blocks only: the shared distill fixture encodes LATLON, and fine windows need
# every encoded modality on one spatial grid (true for the S2/S1/Landsat recipes).
@pytest.mark.parametrize("fine_window", [None])
def test_distill_trains_sandwich_student(
    samples_without_missing_modalities: list,
    train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
    set_random_seeds: None,
    fine_window: int | None,
) -> None:
    """Sdistill: the per-pixel distillation loss reaches the sandwich blocks and merges."""
    model: LatentMIM = _sandwich(distill._model_config(), fine_window).build()
    patch_size, batch = distill._batch(samples_without_missing_modalities)
    train_module, _ = distill._build(train_module_config, model)
    assert train_module.distill_teacher.sandwich is None
    # the whole train-module step runs (teacher pass + student window + loss wiring)
    torch.manual_seed(0)
    _, _, _, _, extra = train_module.model_forward(
        batch, patch_size, train_module.token_exit_cfg
    )
    assert torch.isfinite(extra["fine_patch_distill_loss"])
    assert extra["fine_patch_distill_loss"] > 0
    # the distill loss alone
    rows0 = torch.tensor([0])
    out = model.encoder(batch, patch_size=patch_size, pixel_window=(rows0, rows0, 4))
    teacher_tokens = train_module.distill_teacher_forward(batch, (rows0, rows0, 4))
    fp, _ = fine_patch_distill_loss(out["window_location_tokens"], teacher_tokens)
    params = {n: p for n, p in model.encoder.named_parameters() if p.requires_grad}
    grads = torch.autograd.grad(fp, list(params.values()), allow_unused=True)
    named = dict(zip(params, grads))
    hit = [n for n, g in named.items() if g is not None and g.abs().sum() > 0]
    assert any("sandwich" in n for n in hit), hit
    assert any(n.startswith("blocks.1.") for n in hit)
    assert any("attention_pooler" in n for n in hit)
