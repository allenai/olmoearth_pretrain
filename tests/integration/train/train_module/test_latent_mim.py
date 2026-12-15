"""Integration tests for the latent MIM Training Module."""

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig
from olmo_core.train.config import TrainerConfig

from olmoearth_pretrain.data.collate import collate_single_masked_batched
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataset import OlmoEarthSample
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import (
    EncoderConfig,
    PredictorBase,
    PredictorConfig,
    TokensAndMasks,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)

from .helper import check_loss_is_a_reasonable_value

torch.set_default_device("cpu")
logger = logging.getLogger(__name__)


@pytest.fixture
def supported_modality_names() -> list[str]:
    """Return the supported modality names for the test."""
    return [
        Modality.SENTINEL2_L2A.name,
        Modality.SENTINEL1.name,
        Modality.WORLDCOVER.name,
        Modality.LATLON.name,
    ]


@pytest.fixture
def latent_mim_model(
    supported_modality_names: list[str], set_random_seeds: None
) -> LatentMIM:
    """Create a real LatentMIM model for testing."""
    # Create encoder config
    encoder_config = EncoderConfig(
        supported_modality_names=supported_modality_names,
        embedding_size=16,
        max_patch_size=8,
        num_heads=2,
        mlp_ratio=1.0,
        depth=2,
        drop_path=0.1,
        max_sequence_length=12,
    )

    # Create predictor config
    predictor_config = PredictorConfig(
        supported_modality_names=supported_modality_names,
        encoder_embedding_size=16,
        decoder_embedding_size=16,
        depth=2,
        mlp_ratio=1.0,
        num_heads=2,
        max_sequence_length=12,
        drop_path=0.0,
        output_embedding_size=None,
    )

    # Create LatentMIM config
    latent_mim_config = LatentMIMConfig(
        encoder_config=encoder_config,
        decoder_config=predictor_config,
    )

    # Build the model
    model = latent_mim_config.build()
    model.to(device="cpu")
    return model


@pytest.fixture
def optim_config() -> AdamWConfig:
    """Create an AdamWConfig for testing."""
    return AdamWConfig(
        lr=1e-4,
        weight_decay=0.0,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


@pytest.fixture
def train_module_config(
    optim_config: AdamWConfig,
) -> LatentMIMTrainModuleConfig:
    """Create a LatentMIMTrainModuleConfig for testing."""
    token_exit_cfg = {modality: 0 for modality in Modality.names()}
    loss_cfg = {"type": "patch_discrimination"}
    masking_cfg = {"type": "random"}

    # Create the config with all required parameters
    config = LatentMIMTrainModuleConfig(
        optim_config=optim_config,
        rank_microbatch_size=3,
        loss_config=LossConfig(loss_config=loss_cfg),
        masking_config=MaskingConfig(strategy_config=masking_cfg),
        token_exit_cfg=token_exit_cfg,
        ema_decay=(0.996, 1.0),
        max_grad_norm=1.0,
    )
    return config


@pytest.fixture
def trainer_config(tmp_path: Path) -> TrainerConfig:
    """Create a TrainerConfig for testing."""
    return TrainerConfig(
        work_dir=tmp_path,
        save_folder=tmp_path,
    )


class MockTrainer:
    """Mock trainer class for testing."""

    def __init__(self) -> None:
        """Initialize the mock trainer."""
        self._metrics: dict[str, float] = {}
        self.global_step = 0
        self.max_steps = 100

    def record_metric(
        self,
        name: str,
        value: float,
        reduce_type: str,
        namespace: str | None = None,
    ) -> None:
        """Record a metric in the mock trainer.

        Args:
            name: Name of the metric
            value: Value of the metric
            reduce_type: Type of reduction to apply
            namespace: Optional namespace for the metric
        """
        self._metrics[name] = value


def test_train_batch_without_missing_modalities(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    latent_mim_model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
    set_random_seeds: None,
) -> None:
    """Test train batch without missing modalities."""
    # Create a fresh masking strategy for collation (MaskingConfig.build() mutates the config)
    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    batch = collate_single_masked_batched(
        samples_without_missing_modalities,
        transform=None,
        masking_strategy=masking_strategy,
    )
    train_module = train_module_config.build(latent_mim_model, device="cpu")
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        # Mock the trainer property
        mock_trainer = MockTrainer()
        # Create a MagicMock for on_attach
        on_attach_mock = MagicMock(return_value=None)
        # Patch the on_attach method
        train_module.on_attach = on_attach_mock  # type: ignore
        train_module._attach_trainer(mock_trainer)
        train_module.train_batch(batch)
        logger.info(mock_trainer._metrics)
        check_loss_is_a_reasonable_value(mock_trainer._metrics["train/PatchDisc"])


def test_train_batch_with_missing_modalities(
    samples_with_missing_modalities: list[tuple[int, OlmoEarthSample]],
    latent_mim_model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
    set_random_seeds: None,
) -> None:
    """Test train batch with missing modalities."""
    # Create a collated batch with masking (using fresh MaskingConfig since build() mutates)
    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    batch = collate_single_masked_batched(
        samples_with_missing_modalities,
        transform=None,
        masking_strategy=masking_strategy,
    )
    train_module = train_module_config.build(latent_mim_model, device="cpu")
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        # Mock the trainer property
        mock_trainer = MockTrainer()
        # Create a MagicMock for on_attach
        on_attach_mock = MagicMock(return_value=None)
        # Patch the on_attach method
        train_module.on_attach = on_attach_mock  # type: ignore
        train_module._attach_trainer(mock_trainer)
        train_module.train_batch(batch)
        logger.info(mock_trainer._metrics)
        check_loss_is_a_reasonable_value(mock_trainer._metrics["train/PatchDisc"])


def test_train_batch_passes_token_counts(
    samples_with_missing_modalities: list[tuple[int, OlmoEarthSample]],
    latent_mim_model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
    set_random_seeds: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """train_batch counts the tokens on the CPU and passes the model their maxima.

    The samples carry naip_10, which the model does not support: it is left out of
    the count, so the maxima are still the ones the decoder reads from its masks.
    """
    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    # As the dataloader yields it: (patch_size, sample, location_query_patch_size).
    batch = (
        *collate_single_masked_batched(
            samples_with_missing_modalities,
            transform=None,
            masking_strategy=masking_strategy,
        ),
        None,
    )
    assert Modality.NAIP_10.name in batch[1].modalities
    train_module = train_module_config.build(latent_mim_model, device="cpu")

    passed: list[tuple[int | None, int | None]] = []
    computed: list[tuple[int, int]] = []
    model_forward = train_module.model_forward
    split_x_y = PredictorBase.split_x_y

    def recording_model_forward(*args, **kwargs):  # type: ignore[no-untyped-def]
        passed.append(
            (
                kwargs["max_length_of_unmasked_tokens"],
                kwargs["max_length_of_decoded_tokens"],
            )
        )
        return model_forward(*args, **kwargs)

    def recording_split_x_y(tokens, mask, *max_lengths):  # type: ignore[no-untyped-def]
        computed.append(
            (
                int((mask == MaskValue.ONLINE_ENCODER.value).sum(-1).max()),
                int((mask == MaskValue.DECODER.value).sum(-1).max()),
            )
        )
        return split_x_y(tokens, mask, *max_lengths)

    monkeypatch.setattr(train_module, "model_forward", recording_model_forward)
    monkeypatch.setattr(PredictorBase, "split_x_y", staticmethod(recording_split_x_y))
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module.on_attach = MagicMock(return_value=None)  # type: ignore
        train_module._attach_trainer(MockTrainer())
        train_module.train_batch(batch)
    assert passed and passed == computed


def test_train_batch_warns_once_when_the_decoder_lacks_a_modality(
    samples_with_missing_modalities: list[tuple[int, OlmoEarthSample]],
    latent_mim_model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
    set_random_seeds: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no count that holds for the encoder and the decoder, the model counts.

    train_batch passes no maxima and says so once, however many batches follow.
    """
    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    batch = collate_single_masked_batched(
        samples_with_missing_modalities,
        transform=None,
        masking_strategy=masking_strategy,
    )
    train_module = train_module_config.build(latent_mim_model, device="cpu")
    decoder = train_module.model.decoder
    monkeypatch.setattr(
        decoder,
        "supported_modality_names",
        [m for m in decoder.supported_modality_names if m != Modality.SENTINEL1.name],
    )

    class StopStep(Exception):
        """Ends the step once model_forward has been called."""

    passed: list[tuple[int | None, int | None]] = []

    def stopping_model_forward(*args, **kwargs):  # type: ignore[no-untyped-def]
        passed.append(
            (
                kwargs["max_length_of_unmasked_tokens"],
                kwargs["max_length_of_decoded_tokens"],
            )
        )
        raise StopStep

    monkeypatch.setattr(train_module, "model_forward", stopping_model_forward)
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            with pytest.raises(StopStep):
                train_module.train_batch(batch, dry_run=True)
    assert passed == [(None, None)] * 2
    warnings = [r.getMessage() for r in caplog.records if "decoder" in r.getMessage()]
    assert len(warnings) == 1 and Modality.SENTINEL1.name in warnings[0], warnings


def test_band_dropout_enabled_by_train_module(
    supported_modality_names: list[str],
    train_module_config: LatentMIMTrainModuleConfig,
    set_random_seeds: None,
) -> None:
    """Band dropout stays off after model build and turns on after train module build.

    Building the LatentMIM directly (the path fine-tuning uses) must leave band
    dropout disabled. Wrapping it in the pretraining train module must enable it
    on the online encoder while leaving the target encoder disabled.
    """
    encoder_config = EncoderConfig(
        supported_modality_names=supported_modality_names,
        embedding_size=16,
        max_patch_size=8,
        num_heads=2,
        mlp_ratio=1.0,
        depth=2,
        drop_path=0.1,
        max_sequence_length=12,
        band_dropout_rate=0.5,
    )
    predictor_config = PredictorConfig(
        supported_modality_names=supported_modality_names,
        encoder_embedding_size=16,
        decoder_embedding_size=16,
        depth=2,
        mlp_ratio=1.0,
        num_heads=2,
        max_sequence_length=12,
        drop_path=0.0,
        output_embedding_size=None,
    )
    model = LatentMIMConfig(
        encoder_config=encoder_config,
        decoder_config=predictor_config,
    ).build()

    # Configured rate is stored on the encoder, but the patch embeddings start
    # with rate 0.0 (the fine-tuning path stops here and never enables it).
    assert model.encoder.band_dropout_rate == 0.5
    assert model.encoder.patch_embeddings.band_dropout_rate == 0.0
    assert model.target_encoder.patch_embeddings.band_dropout_rate == 0.0

    train_module_config.build(model, device="cpu")

    # Online encoder is now enabled; target encoder (deepcopied before this
    # point) remains off so it always sees full spectral info.
    assert model.encoder.patch_embeddings.band_dropout_rate == 0.5
    assert model.target_encoder.patch_embeddings.band_dropout_rate == 0.0


def test_cast_linear_weights_once_matches_autocast(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    latent_mim_model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """Cast-once Linear weights give the same loss and gradients as plain autocast."""
    import copy

    from olmo_core.config import DType

    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    batch = collate_single_masked_batched(
        samples_without_missing_modalities,
        transform=None,
        masking_strategy=masking_strategy,
    )
    results = []
    for cast_once in (False, True):
        config = copy.deepcopy(train_module_config)
        config.autocast_precision = DType.bfloat16
        config.cast_linear_weights_once = cast_once
        model = copy.deepcopy(latent_mim_model)
        with patch(
            "olmoearth_pretrain.train.train_module.train_module.build_world_mesh"
        ):
            train_module = config.build(model, device=torch.device("cpu"))
            assert (train_module.weight_caster is not None) == cast_once
            mock_trainer = MockTrainer()
            train_module.on_attach = MagicMock(return_value=None)  # type: ignore
            train_module._attach_trainer(mock_trainer)
            torch.manual_seed(0)
            train_module.train_batch(batch)
        grads = {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }
        results.append((mock_trainer._metrics["train/PatchDisc"], grads))

    (loss_ref, grads_ref), (loss_test, grads_test) = results
    assert torch.equal(loss_ref, loss_test)
    assert grads_ref.keys() == grads_test.keys()
    mismatched = [n for n in grads_ref if not torch.equal(grads_ref[n], grads_test[n])]
    assert not mismatched, mismatched


def test_cast_linear_weights_once_with_full_depth_ema_target(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    latent_mim_model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """Cast-once matches autocast with a full-depth target that the EMA updates.

    The target encoder's Linears get bf16 copies too, refreshed at the start of each
    step: after an optimizer step and an EMA update, the next step's targets must use
    the updated target weights, as plain autocast does.
    """
    import copy

    from olmo_core.config import DType

    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    batch = collate_single_masked_batched(
        samples_without_missing_modalities,
        transform=None,
        masking_strategy=masking_strategy,
    )
    depth = len(latent_mim_model.encoder.blocks)
    results = []
    for cast_once in (False, True):
        config = copy.deepcopy(train_module_config)
        config.autocast_precision = DType.bfloat16
        config.cast_linear_weights_once = cast_once
        config.token_exit_cfg = {modality: depth for modality in config.token_exit_cfg}
        config.ema_decay = (0.5, 0.5)
        # The v1.3 recipes' loss, which casts to fp32 itself: the plain
        # patch_discrimination loss cannot take full-depth targets under autocast.
        config.loss_config = LossConfig(
            loss_config={
                "type": "modality_patch_discrimination_masked_negatives_vec",
                "tau": 0.1,
            }
        )
        model = copy.deepcopy(latent_mim_model)
        target_before = copy.deepcopy(model.target_encoder.state_dict())
        with patch(
            "olmoearth_pretrain.train.train_module.train_module.build_world_mesh"
        ):
            train_module = config.build(model, device=torch.device("cpu"))
            mock_trainer = MockTrainer()
            train_module.on_attach = MagicMock(return_value=None)  # type: ignore
            train_module._attach_trainer(mock_trainer)
            losses = []
            for step in range(2):
                mock_trainer.global_step = step
                torch.manual_seed(step)
                train_module.zero_grads()
                train_module.train_batch(batch)
                losses.append(
                    mock_trainer._metrics[f"train/{train_module.total_loss_name}"]
                )
                train_module.optim_step()
        target_after = model.target_encoder.state_dict()
        assert any(
            not torch.equal(target_before[k], target_after[k]) for k in target_after
        ), "the EMA did not move the target encoder"
        results.append(losses)

    (ref_0, ref_1), (test_0, test_1) = results
    assert torch.equal(ref_0, test_0)
    assert torch.equal(ref_1, test_1)


def test_pre_train_skips_compile_warm_up_when_training_complete(
    latent_mim_model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No warm-up when nothing will train: a finished run, or an evaluate job.

    An evaluate job attaches a MockOlmoEarthDataLoader and cancels the run after its
    startup evals, before the train module's pre_train.
    """
    import copy

    from olmoearth_pretrain.internal.utils import MockOlmoEarthDataLoader

    # compile_model_forward raises Dynamo's recompile limit process-wide.
    monkeypatch.setattr(
        torch._dynamo.config,
        "recompile_limit",
        torch._dynamo.config.recompile_limit,
    )
    config = copy.deepcopy(train_module_config)
    config.compile_model_forward = True
    train_module = config.build(latent_mim_model, device=torch.device("cpu"))
    trainer = MagicMock(training_complete=True, data_loader=MockOlmoEarthDataLoader())
    train_module.on_attach = MagicMock(return_value=None)  # type: ignore
    train_module._attach_trainer(trainer)
    with patch.object(train_module, "train_batch") as train_batch:
        train_module.pre_train()
    train_batch.assert_not_called()


def test_on_attach_checks_only_decode_modalities(
    latent_mim_model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The data loader's masking must list the modalities the encoder skips.

    The encoder skips embedding the train module's only_decode_modalities, but the
    masks come from the data loader's masking strategy. Listing more is allowed.
    """
    import copy

    from olmoearth_pretrain.internal.utils import MockOlmoEarthDataLoader

    def masking(only_decode_modalities: list[str]) -> MaskingConfig:
        return MaskingConfig(
            strategy_config={
                "type": "random_time_with_decode",
                "only_decode_modalities": only_decode_modalities,
            }
        )

    config = copy.deepcopy(train_module_config)
    config.masking_config = masking([Modality.WORLDCOVER.name])
    train_module = config.build(latent_mim_model, device=torch.device("cpu"))
    encoder = latent_mim_model.encoder

    def attach(data_loader: object) -> None:
        trainer = MagicMock(
            global_batch_size=3, dp_process_group=None, data_loader=data_loader
        )
        train_module._attach_trainer(trainer)

    def data_loader(only_decode_modalities: list[str]) -> MagicMock:
        return MagicMock(
            min_patch_size=encoder.min_patch_size,
            max_patch_size=encoder.max_patch_size,
            masking_strategy=masking(only_decode_modalities).build(),
        )

    mismatched: list[list[str]] = [[], [Modality.SRTM.name]]
    for only_decode_modalities in mismatched:
        with pytest.raises(ValueError, match="only_decode_modalities"):
            attach(data_loader(only_decode_modalities))
    attach(data_loader([Modality.WORLDCOVER.name]))
    attach(data_loader([Modality.WORLDCOVER.name, Modality.SRTM.name]))
    # An evaluate job's data loader has no masking strategy.
    mock_data_loader = MockOlmoEarthDataLoader()
    mock_data_loader.min_patch_size = encoder.min_patch_size
    mock_data_loader.max_patch_size = encoder.max_patch_size
    attach(mock_data_loader)


def _full_depth_decode_only_module(
    latent_mim_model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
    target_decode_only_from_projection: bool,
) -> tuple[LatentMIMTrainModule, MaskingConfig]:
    """A full-depth EMA target module that masks worldcover as decode-only."""
    import copy

    masking_config = MaskingConfig(
        strategy_config={
            "type": "random_time_with_decode",
            "encode_ratio": 0.5,
            "decode_ratio": 0.5,
            "random_ratio": 0.5,
            "only_decode_modalities": [Modality.WORLDCOVER.name],
        }
    )
    depth = len(latent_mim_model.encoder.blocks)
    config = copy.deepcopy(train_module_config)
    config.masking_config = copy.deepcopy(masking_config)
    config.token_exit_cfg = {modality: depth for modality in config.token_exit_cfg}
    config.loss_config = LossConfig(
        loss_config={
            "type": "modality_patch_discrimination_masked_negatives_vec",
            "tau": 0.1,
        }
    )
    config.target_decode_only_from_projection = target_decode_only_from_projection
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        module = config.build(copy.deepcopy(latent_mim_model), device="cpu")
    module.model.train()  # As train_batch does: the target encoder in eval mode.
    return module, masking_config


def test_target_decode_only_from_projection(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    latent_mim_model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
    set_random_seeds: None,
) -> None:
    """Decode-only maps stay out of a full-depth target's attention.

    Their targets are the exit-0 projection; the other modalities' targets do not
    depend on them. With the option off, the targets are the full pass as before.
    """
    s2, s1, wc = (
        Modality.SENTINEL2_L2A.name,
        Modality.SENTINEL1.name,
        Modality.WORLDCOVER.name,
    )
    for flag in (True, False):
        module, masking_config = _full_depth_decode_only_module(
            latent_mim_model, train_module_config, flag
        )
        patch_size, batch = collate_single_masked_batched(
            samples_without_missing_modalities,
            transform=None,
            masking_strategy=masking_config.build(),
        )
        assert batch.worldcover is not None
        perturbed = batch._replace(worldcover=batch.worldcover + 1.0)

        def targets(x: MaskedOlmoEarthSample) -> TokensAndMasks:
            return module.model_forward(x, patch_size, module.token_exit_cfg)[3]

        target, target_perturbed = targets(batch), targets(perturbed)
        encoder = module.model.target_encoder
        with torch.no_grad():
            full = encoder(
                batch.unmask(), patch_size, token_exit_cfg=module.token_exit_cfg
            )["tokens_and_masks"]
            exit_0 = encoder(
                batch.unmask(),
                patch_size,
                token_exit_cfg={m: 0 for m in module.token_exit_cfg},
            )["tokens_and_masks"]
        assert target.modalities == full.modalities
        if flag:
            for m in (s2, s1):
                assert torch.equal(getattr(target, m), getattr(target_perturbed, m))
            for name in (wc, f"{wc}_mask"):
                assert torch.equal(getattr(target, name), getattr(exit_0, name))
            assert not torch.equal(target.worldcover, target_perturbed.worldcover)
        else:
            for name in target._fields:
                if getattr(full, name) is not None:
                    assert torch.equal(getattr(target, name), getattr(full, name))
            assert not torch.equal(target.sentinel2_l2a, target_perturbed.sentinel2_l2a)


def test_train_batch_with_target_decode_only_from_projection(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    latent_mim_model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
    set_random_seeds: None,
) -> None:
    """A train step with the option gives a finite loss; it needs a full target."""
    import copy

    module, masking_config = _full_depth_decode_only_module(
        latent_mim_model, train_module_config, True
    )
    batch = collate_single_masked_batched(
        samples_without_missing_modalities,
        transform=None,
        masking_strategy=masking_config.build(),
    )
    mock_trainer = MockTrainer()
    module.on_attach = MagicMock(return_value=None)  # type: ignore
    module._attach_trainer(mock_trainer)
    module.train_batch(batch)
    loss = mock_trainer._metrics[f"train/{module.total_loss_name}"]
    assert torch.isfinite(torch.as_tensor(loss))

    config = copy.deepcopy(train_module_config)
    config.target_decode_only_from_projection = True
    projection_only = copy.deepcopy(latent_mim_model)
    from olmoearth_pretrain.nn.latent_mim import FrozenTargetProjection

    projection_only.target_encoder = FrozenTargetProjection(projection_only.encoder)
    with pytest.raises(ValueError, match="full target encoder"):
        config.build(projection_only, device="cpu")
