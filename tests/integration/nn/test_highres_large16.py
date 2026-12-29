"""hr_c_large16 (ViT-L student, 16 px highres tokens, m = 1): config and one CPU step."""

from unittest.mock import patch

import torch

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskValue, OlmoEarthSample
from olmoearth_pretrain.internal.experiment import SubCmd
from olmoearth_pretrain.nn.highres_distillation import HighresDistillationHeadConfig
from olmoearth_pretrain.nn.latent_mim import LatentMIM
from tests.integration.nn.test_highres_run_c import HR, _batch, _script_module
from tests.integration.nn.test_highres_run_c_distill import SMALL_TEACHER


def test_hr_c_large16_script_model_forward() -> None:
    """Large encoder, one highres token per base token, teacher patch = token."""
    assert Modality.HIGHRES.token_pixels == 16
    patch_size = 1
    large = _script_module("hr_c_large16")
    fine_distill = _script_module("hr_c_fine_distill")
    script = "scripts/official/v1_3/highres/hr_c_large16.py"
    common = large.build_common_components(script, SubCmd.dry_run, "t", "local", [])
    model_config = large.build_model_config(common)
    enc, dec = model_config.encoder_config, model_config.decoder_config
    assert (enc.embedding_size, enc.depth, enc.num_heads) == (1024, 24, 16)
    assert (dec.encoder_embedding_size, dec.decoder_embedding_size, dec.depth) == (
        1024,
        1024,
        4,
    )
    head_config = model_config.highres_distillation_head_config
    assert head_config.teacher_checkpoint_path == large.TEACHER_CHECKPOINT
    assert head_config.max_window_tokens == 20
    # The Base size is restored for other scripts in the same process.
    base_config = fine_distill.build_model_config(common)
    assert base_config.encoder_config.embedding_size == 768
    loader = large.build_dataloader_config(common)
    assert loader.fine_factor_choices == [1] and loader.fine_factor_probs == [1.0]
    tm_config = large.build_train_module_config(common)
    assert tm_config.rank_microbatch_size == 16
    # A small random teacher: no checkpoint read in tests.
    model_config.highres_distillation_head_config = HighresDistillationHeadConfig(
        **SMALL_TEACHER, max_window_tokens=20
    )
    model: LatentMIM = model_config.build()
    head = model.highres_distillation_head
    assert head is not None
    assert head.teacher_upsample == 1 and head.patches_per_token == 1
    assert head.encoder_head.in_features == 1024
    tm_config.rank_microbatch_size = 2
    tm_config.compile_model = False
    tm_config.dp_config = None
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = tm_config.build(model, device=torch.device("cpu"))
    masking = loader.masking_config.build()
    batch = _batch(patch_size)
    batch = OlmoEarthSample(
        **{k: v[:2] for k, v in batch.as_dict().items() if v is not None}
    )
    for seed in range(20):
        torch.manual_seed(seed)
        masked = masking.apply_mask(batch, patch_size, num_visible=2)
        mask = getattr(masked, f"{HR}_mask")
        if (mask == MaskValue.DECODER.value).any() and (
            mask == MaskValue.ONLINE_ENCODER.value
        ).any():
            break
    loss, _latent, _decoded, _target, metrics = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg, location_query_patch_size=1
    )
    assert metrics is not None and torch.isfinite(loss)
    assert metrics["loss_terms/hr_distill_enc"] > 0
    assert metrics["loss_terms/hr_distill_dec"] > 0
    loss.backward()
    assert (head.encoder_head.weight.grad != 0).any()
    assert (head.decoder_head.weight.grad != 0).any()
