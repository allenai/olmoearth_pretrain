"""A contrastive latent MIM train step with the fixed-input highres modalities.

Batches come from OlmoEarthDataset.__getitem__ on highres H5 samples (two images at
two of twelve months, NIR missing in one sample) and from an osm-like dataset that
lists highres as absent, masked by the v1.2 ``random_time_with_decode`` strategy with
a decode-only map. The loss is finite, the highres patch embeddings get gradients on
highres batches, and a batch without highres trains too.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import pytest
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.collate import collate_double_masked_batched
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataset import GetItemArgs, OlmoEarthDataset
from olmoearth_pretrain.nn.flexi_vit import EncoderConfig, PredictorConfig
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.train_module.contrastive_latentmim import (
    ContrastiveLatentMIMTrainModuleConfig,
)
from tests.unit.data.test_highres import write_highres_h5_dir

from .helper import check_loss_is_a_reasonable_value
from .test_contrastive_latentmim import MockTrainer

S2 = Modality.SENTINEL2_L2A.name
WC = Modality.WORLDCOVER.name
HR = Modality.HIGHRES.name
HR_NIR = Modality.HIGHRES_NIR.name
MODALITIES = [S2, WC, HR, HR_NIR]


def _add_worldcover_and_drop_nir(h5_dir: Path, drop_nir_in: int | None) -> None:
    for i in range(int(h5_dir.name)):
        with h5py.File(h5_dir / f"sample_{i}.h5", "a") as f:
            size = f[S2].shape[0]
            f[WC] = np.random.choice([10, 20, 30], (size, size, 1, 1)).astype(np.uint8)
            if i == drop_nir_in and HR_NIR in f:
                del f[HR_NIR]
                del f["missing_timesteps_masks"][HR_NIR]


def _dataset(h5_dir: Path, absent: list[str] | None = None) -> OlmoEarthDataset:
    dataset = OlmoEarthDataset(
        h5py_dir=h5_dir,  # type: ignore[arg-type]
        training_modalities=MODALITIES,
        dtype=np.float32,
        normalize=True,
        absent_modalities=absent,
    )
    dataset.sample_indices = np.arange(int(h5_dir.name))
    return dataset


def _model() -> LatentMIM:
    encoder = EncoderConfig(
        supported_modality_names=MODALITIES,
        embedding_size=16,
        max_patch_size=8,
        num_heads=2,
        mlp_ratio=1.0,
        depth=2,
        drop_path=0.0,
        max_sequence_length=12,
        patch_embed_hidden_sizes=[8],
    )
    predictor = PredictorConfig(
        supported_modality_names=MODALITIES,
        encoder_embedding_size=16,
        decoder_embedding_size=16,
        depth=1,
        mlp_ratio=1.0,
        num_heads=2,
        max_sequence_length=12,
        drop_path=0.0,
        output_embedding_size=None,
    )
    model = LatentMIMConfig(encoder_config=encoder, decoder_config=predictor).build()
    model.to(device="cpu")
    return model


def _masking_config() -> MaskingConfig:
    return MaskingConfig(
        strategy_config={
            "type": "random_time_with_decode",
            "encode_ratio": 0.5,
            "decode_ratio": 0.5,
            "random_ratio": 0.5,
            "only_decode_modalities": [WC],
        }
    )


def _train_step(model: LatentMIM, samples: list) -> dict[str, float]:
    batch = collate_double_masked_batched(
        samples,
        transform=None,
        masking_strategy=_masking_config().build(),
        masking_strategy_b=None,
    )
    config = ContrastiveLatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=4,
        masking_config=_masking_config(),
        loss_config=LossConfig(
            loss_config={
                "type": "modality_patch_discrimination_masked_negatives_vec",
                "tau": 0.1,
                "same_target_threshold": 0.999,
                "mask_negatives_for_modalities": [WC],
            }
        ),
        contrastive_config=LossConfig(loss_config={"type": "InfoNCE", "weight": 0.05}),
        token_exit_cfg={m: 0 for m in MODALITIES},
        ema_decay=(1.0, 1.0),
        max_grad_norm=1.0,
    )
    train_module = config.build(model, device="cpu")
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        trainer = MockTrainer()
        train_module.on_attach = MagicMock(return_value=None)  # type: ignore
        train_module._attach_trainer(trainer)
        train_module.train_batch(batch)
    return trainer._metrics


def _patch_disc_loss(metrics: dict[str, float]) -> float:
    keys = [k for k in metrics if "PatchDisc" in k]
    assert keys, f"no PatchDisc metric in {list(metrics)}"
    return metrics[keys[0]]


def _highres_grads(model: LatentMIM) -> dict[str, float]:
    grads = {}
    for name, param in model.encoder.named_parameters():
        if "per_modality_embeddings.highres" in name and param.grad is not None:
            grads[name] = float(param.grad.abs().sum())
    return grads


@pytest.mark.parametrize("patch_size, hw_p", [(1, 6), (2, 4), (4, 4), (8, 2)])
def test_train_step_with_highres(
    tmp_path: Path, patch_size: int, hw_p: int, set_random_seeds: None
) -> None:
    """Finite loss and highres gradients, NIR missing in one sample."""
    h5_dir = write_highres_h5_dir(tmp_path, 4)
    _add_worldcover_and_drop_nir(h5_dir, drop_nir_in=1)  # type: ignore[arg-type]
    dataset = _dataset(h5_dir)  # type: ignore[arg-type]
    args = GetItemArgs(
        idx=0, patch_size=patch_size, sampled_hw_p=hw_p, token_budget=2250, target_t=4
    )
    samples = [dataset[args._replace(idx=i)] for i in range(4)]
    model = _model()
    metrics = _train_step(model, samples)
    check_loss_is_a_reasonable_value(_patch_disc_loss(metrics))
    grads = _highres_grads(model)
    assert any("highres_nir" in name for name in grads)
    assert sum(grads.values()) > 0


def test_train_step_without_highres(tmp_path: Path, set_random_seeds: None) -> None:
    """An osm-like batch (highres absent from the dataset) trains without highres."""
    h5_dir = write_highres_h5_dir(tmp_path, 4, with_highres=False, tile=64)
    _add_worldcover_and_drop_nir(h5_dir, drop_nir_in=None)  # type: ignore[arg-type]
    dataset = _dataset(h5_dir, absent=[HR, HR_NIR])  # type: ignore[arg-type]
    args = GetItemArgs(idx=0, patch_size=4, sampled_hw_p=8, token_budget=2250)
    samples = [dataset[args._replace(idx=i)] for i in range(4)]
    assert all(sample.highres is None for _, sample in samples)
    model = _model()
    metrics = _train_step(model, samples)
    check_loss_is_a_reasonable_value(_patch_disc_loss(metrics))
    assert not _highres_grads(model) or sum(_highres_grads(model).values()) == 0
