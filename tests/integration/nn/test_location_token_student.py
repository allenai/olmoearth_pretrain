"""Tests for the detached low-dim student projection ("student")."""

import functools
import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig
from torch._dynamo.testing import CompileCounter
from torch._dynamo.utils import counters
from torch._functorch._aot_autograd.autograd_cache import check_cacheable

from olmoearth_pretrain.data.collate import collate_single_masked_batched
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoader
from olmoearth_pretrain.data.dataset import OlmoEarthDataset
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    PredictorConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.nn.location_token_distillation_head import (
    LocationTokenDistillationHead,
    LocationTokenDistillationHeadConfig,
)
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionHead,
    SupervisionHeadConfig,
    SupervisionModalityConfig,
    SupervisionTaskType,
)
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample, MaskingConfig
from olmoearth_pretrain.train.subpatch_offset_loss import subpatch_offset_loss
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)

logger = logging.getLogger(__name__)

SUPPORTED_MODALITIES = [Modality.SENTINEL2_L2A, Modality.LATLON, Modality.WORLDCOVER]
POOLER_DIM = 16
PROJECTION_DIMS = [8, 4]


def _encoder_config(with_student: bool) -> EncoderConfig:
    config = EncoderConfig(
        supported_modality_names=[m.name for m in SUPPORTED_MODALITIES],
        embedding_size=16,
        num_heads=2,
        depth=2,
        mlp_ratio=4.0,
        max_patch_size=8,
        min_patch_size=1,
        max_sequence_length=12,
        drop_path=0.0,
        spatial_pos_encoding="rope",
        attention_pooler_config=AttentionPoolerConfig(
            pooler_dim=POOLER_DIM,
            pooler_depth=2,
        ),
    )
    if with_student:
        assert config.attention_pooler_config is not None
        config.attention_pooler_config.student_dims = list(PROJECTION_DIMS)
    return config


def _latent_mim_config(
    with_student: bool,
    with_supervision: bool = True,
) -> LatentMIMConfig:
    decoder_config = PredictorConfig(
        supported_modality_names=[m.name for m in SUPPORTED_MODALITIES],
        encoder_embedding_size=16,
        decoder_embedding_size=16,
        num_heads=2,
        depth=2,
        mlp_ratio=4.0,
        max_sequence_length=12,
        drop_path=0.0,
        spatial_pos_encoding="rope",
        use_attention_pooler=True,
        pooler_dim=POOLER_DIM,
    )
    supervision_config = None
    if with_supervision:
        # Regression (not classification) so the random worldcover target is valid.
        supervision_config = SupervisionHeadConfig(
            modality_configs={
                "worldcover": SupervisionModalityConfig(
                    task_type=SupervisionTaskType.REGRESSION,
                    num_output_channels=1,
                    weight=0.02,
                    regression_loss_type="l1",
                )
            },
        )
    return LatentMIMConfig(
        encoder_config=_encoder_config(with_student),
        decoder_config=decoder_config,
        supervision_head_config=supervision_config,
        location_token_distillation_head_config=(
            LocationTokenDistillationHeadConfig() if with_student else None
        ),
    )


def _assert_student_isolated(model_or_encoder: torch.nn.Module) -> None:
    """No encoder-block or primary-AttentionPooler parameter may carry gradient."""
    encoder = getattr(model_or_encoder, "encoder", model_or_encoder)
    for name, param in encoder.named_parameters():
        if name.startswith("attention_pooler.student"):
            continue
        assert param.grad is None or torch.all(param.grad == 0), (
            f"student gradient leaked into encoder parameter {name}"
        )


def test_encoder_location_token_student_detached(
    masked_sample_dict: dict[str, torch.Tensor],
) -> None:
    """The student outputs a max(dims)-wide grid and never grads the encoder."""
    encoder = _encoder_config(True).build()
    x = MaskedOlmoEarthSample(**masked_sample_dict)
    B, H, W = masked_sample_dict["sentinel2_l2a"].shape[:3]
    grid = (H // 4, W // 4)

    output_dict = encoder.forward(x, patch_size=4, input_res=10)
    assert output_dict["location_tokens"].shape == (B, *grid, POOLER_DIM)
    projected = output_dict["student_location_tokens"]
    assert projected.shape == (B, *grid, max(PROJECTION_DIMS))
    assert (
        encoder.attention_pooler is not None
        and encoder.attention_pooler.student is not None
    )
    assert encoder.attention_pooler.student_dims == sorted(
        PROJECTION_DIMS, reverse=True
    )
    # The student lives on the AttentionPooler, not loose on the encoder.
    assert not hasattr(encoder, "register_student")
    # The training-only back-projection heads are not part of the encoder.
    assert not any(
        n.startswith("register_back_projections") for n, _ in encoder.named_parameters()
    )

    encoder.zero_grad()
    projected.sum().backward()
    _assert_student_isolated(encoder)
    assert encoder.attention_pooler.student[0].weight.grad is not None


def test_encoder_registers_grad_without_student_interference(
    masked_sample_dict: dict[str, torch.Tensor],
) -> None:
    """The teacher path still gets gradients; the student stays untouched by it."""
    encoder = _encoder_config(True).build()
    x = MaskedOlmoEarthSample(**masked_sample_dict)
    output_dict = encoder.forward(x, patch_size=4, input_res=10)
    encoder.zero_grad()
    output_dict["location_tokens"].sum().backward()
    assert encoder.attention_pooler is not None
    assert encoder.attention_pooler.learned_query.grad is not None
    assert encoder.attention_pooler.student is not None
    assert encoder.attention_pooler.student[0].weight.grad is None


def test_latentmim_supervision_reads_the_location_tokens(
    masked_sample_dict: dict[str, torch.Tensor],
) -> None:
    """The supervision head runs on the location-token grid next to the student outputs."""
    model: LatentMIM = _latent_mim_config(True).build()
    assert model.supervision_head is not None

    x = MaskedOlmoEarthSample(**masked_sample_dict)
    (_, _, _, _, _, supervision_preds, student_outputs) = model.forward(x, patch_size=4)
    assert supervision_preds is not None and "worldcover" in supervision_preds
    assert student_outputs is not None
    assert student_outputs["student_location_tokens"].shape[-1] == max(PROJECTION_DIMS)
    assert student_outputs["location_tokens"].shape[-1] == POOLER_DIM


def test_latent_mim_owns_the_distillation_head() -> None:
    """One back-projection per Matryoshka prefix, on the head, only when configured."""
    model = _latent_mim_config(True).build()
    head = model.location_token_distillation_head
    assert head is not None
    assert set(head.back_projections.keys()) == {str(d) for d in PROJECTION_DIMS}
    for d in PROJECTION_DIMS:
        assert head.back_projections[str(d)].in_features == d
    assert _latent_mim_config(False).build().location_token_distillation_head is None
    # The encoder itself carries no distillation parameters.
    assert not any(
        n.startswith("register_back_projections")
        for n, _ in model.encoder.named_parameters()
    )


def test_apply_compile_keeps_state_dict_keys() -> None:
    """Compiling changes no state-dict key, so a compiled model matches a fresh one.

    The trainer's load_path check compares them key by key.
    """
    keys = set(_latent_mim_config(True).build().state_dict())
    model = _latent_mim_config(True).build()
    model.apply_compile()
    assert isinstance(model.supervision_head, SupervisionHead)
    assert set(model.state_dict()) == keys


def test_distillation_head_requires_a_student() -> None:
    """A distillation head without a student to distil into is a config error."""
    config = _latent_mim_config(False)
    config.location_token_distillation_head_config = (
        LocationTokenDistillationHeadConfig()
    )
    with pytest.raises(ValueError, match="requires an AttentionPooler with a student"):
        config.validate()


def test_distillation_head_loss_prefixes() -> None:
    """Per-prefix cosine + Gram terms; grads reach the student and heads, never the teacher."""
    torch.manual_seed(0)
    B, N, D = 2, 9, POOLER_DIM
    teacher = torch.randn(B, N, D, requires_grad=True)
    student_source = torch.randn(B, N, max(PROJECTION_DIMS), requires_grad=True)
    student = student_source * 1.0
    head = LocationTokenDistillationHead(
        pooler_dim=D, student_dims=PROJECTION_DIMS, gram_max_tokens=8
    )
    total, metrics = head(teacher, student)
    assert torch.isfinite(total)
    for d in PROJECTION_DIMS:
        assert f"student/distill_cosine_d{d}" in metrics
        assert f"student/distill_gram_d{d}" in metrics
    total.backward()
    assert student_source.grad is not None
    # The teacher is detached inside the head, so no gradient flows back to it.
    assert teacher.grad is None
    for back_projection in head.back_projections.values():
        assert back_projection.weight.grad is not None


def test_attention_pooler_config_rejects_empty_student_dims() -> None:
    """An empty student dim list is a config error, not a silent no-student."""
    config = _encoder_config(True)
    assert config.attention_pooler_config is not None
    config.attention_pooler_config.student_dims = []
    with pytest.raises(ValueError, match="student_dims"):
        config.validate()


def _compiled_train_module(
    tmp_path: Path, h5py_dir: Path, model: LatentMIM, **train_module_kwargs: Any
) -> tuple[LatentMIMTrainModule, OlmoEarthDataLoader]:
    """A ``compile_model_forward`` train module on the CPU, with its data loader.

    ``compile_model_forward=False`` in ``train_module_kwargs`` builds it uncompiled.
    """
    dataset = OlmoEarthDataset(
        h5py_dir=h5py_dir,
        training_modalities=[Modality.SENTINEL2_L2A.name, Modality.WORLDCOVER.name],
        dtype=np.float32,
    )
    dataset.prepare()
    masking_config = MaskingConfig(strategy_config={"type": "random"})
    masking_strategy = masking_config.build()
    data_loader = OlmoEarthDataLoader(
        dataset=dataset,
        work_dir=tmp_path,
        global_batch_size=4,
        min_patch_size=1,
        max_patch_size=2,
        sampled_hw_p_list=[6],
        token_budget=1000000,
        seed=42,
        collator=functools.partial(
            collate_single_masked_batched,
            transform=None,
            masking_strategy=masking_strategy,
        ),
        num_masked_views=1,
        masking_strategy=masking_strategy,
        max_location_queries=512,
    )
    train_module = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4),
        rank_microbatch_size=4,
        masking_config=masking_config,
        token_exit_cfg={modality: 0 for modality in Modality.names()},
        compile_model_forward=train_module_kwargs.pop("compile_model_forward", True),
        **train_module_kwargs,
    ).build(model, device=torch.device("cpu"))
    trainer = MagicMock(training_complete=False, data_loader=data_loader)
    train_module.on_attach = MagicMock(return_value=None)  # type: ignore[method-assign]
    train_module._attach_trainer(trainer)
    return train_module, data_loader


def test_model_forward_outputs_other_than_the_loss_carry_no_autograd_history(
    tmp_path: Path, setup_h5py_dir: Path
) -> None:
    """Only the loss (and the location tokens) of the forward are differentiable.

    Under compile_model_forward, each differentiable output that the loss does not
    use would get a zero-filled gradient in every backward.
    """
    model = _latent_mim_config(True, with_supervision=True).build()
    train_module, data_loader = _compiled_train_module(
        tmp_path, setup_h5py_dir, model, compile_model_forward=False
    )
    patch_size, batch, location_query_patch_size = data_loader.get_mock_batch(2, 2, 2)
    loss, latent, decoded, target_output, extra_metrics = train_module.model_forward(
        batch,
        patch_size,
        train_module.token_exit_cfg,
        location_query_patch_size=location_query_patch_size,
    )
    assert loss.requires_grad
    assert extra_metrics is not None and any(
        k.startswith("supervision/") for k in extra_metrics
    )
    outputs = [*latent, *decoded, *target_output, *extra_metrics.values()]
    tensors = [t for t in outputs if isinstance(t, torch.Tensor)]
    assert tensors
    assert not any(t.requires_grad for t in tensors)


@pytest.fixture
def no_default_device_mode() -> Iterator[None]:
    """Lift a process-wide ``torch.set_default_device`` for the test, as in training.

    Test modules that call it at import leave its TorchFunctionMode on for every
    test after them. Under it Dynamo records tensor methods written in Python, such
    as ``Tensor.split``, as function calls, which fail AOTAutograd's cache check.
    """
    mode = getattr(torch._GLOBAL_DEVICE_CONTEXT, "device_context", None)
    if mode is None:
        yield
        return
    mode.__exit__(None, None, None)
    try:
        yield
    finally:
        mode.__enter__()


@pytest.mark.usefixtures("no_default_device_mode")
def test_compile_warm_up_covers_both_sides_of_gram_max_tokens(
    tmp_path: Path, setup_h5py_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the warm-up, neither the main graph nor the head's graph recompiles.

    The distillation head is compiled as its own graph, specialized on whether a
    microbatch's location tokens exceed gram_max_tokens. Here the warm-up's 6x6 grids
    give 4 x 36 = 144 tokens, over 100, so it must add a grid under it, and that dry
    run must not cost the main graph a compile.
    """
    torch._dynamo.reset()
    counters.clear()
    # compile_model_forward sets Dynamo config process-wide.
    for name in ("recompile_limit", "specialize_float", "automatic_dynamic_shapes"):
        monkeypatch.setattr(
            torch._dynamo.config, name, getattr(torch._dynamo.config, name)
        )
    model = _latent_mim_config(True, with_supervision=False).build()
    head = model.location_token_distillation_head
    assert head is not None
    head.gram_max_tokens = 100
    train_module, data_loader = _compiled_train_module(tmp_path, setup_h5py_dir, model)

    # The same compiles with counting backends: one count per graph Dynamo builds.
    # Each graph must also pass AOTAutograd's cache check, or every job start
    # re-runs AOTAutograd for it (einops.reduce, say, fails the check).
    main_counter, head_counter = CompileCounter(), CompileCounter()

    def cacheable(counter: CompileCounter) -> Callable:
        def backend(gm: torch.fx.GraphModule, example_inputs: list) -> Callable:
            check_cacheable(gm)
            return counter(gm, example_inputs)

        return backend

    train_module._forward_and_losses = torch.compile(  # type: ignore[method-assign]
        type(train_module)._forward_and_losses.__get__(train_module),
        dynamic=True,
        backend=cacheable(main_counter),
    )
    head.compile(dynamic=True, backend=cacheable(head_counter))

    # Main-graph count when each warm-up batch is requested.
    calls: list[tuple[tuple, int]] = []
    get_mock_batch = data_loader.get_mock_batch

    def recording_get_mock_batch(*args: int) -> Any:
        calls.append((args, main_counter.frame_count))
        return get_mock_batch(*args)

    monkeypatch.setattr(data_loader, "get_mock_batch", recording_get_mock_batch)
    train_module.pre_train()

    # The last warm-up batch is the head's: a 5x5 grid (4 x 25 = 100 tokens), on an
    # already compiled shape, so it adds no main-graph compile.
    args, main_frames_before = calls[-1]
    assert args == (1, 1, 1, 5)
    assert main_counter.frame_count == main_frames_before
    assert head_counter.frame_count > 0

    main_frames, head_frames = main_counter.frame_count, head_counter.frame_count
    for sampled_hw_p in (3, 4, 5, 7):  # 36, 64, 100 tokens; 196
        train_module.train_batch(get_mock_batch(1, 1, 1, sampled_hw_p), dry_run=True)
    assert (main_counter.frame_count, head_counter.frame_count) == (
        main_frames,
        head_frames,
    )
    # model_forward calls the head after the compiled _forward_and_losses, not
    # through a torch._dynamo.disable wrapper inside it: no graph break there, which
    # Dynamo would trace up to twice. (This test's patch_discrimination loss breaks
    # on its own, at boolean indexing.)
    disable_breaks = [r for r in counters["graph_break"] if "disable" in r]
    assert not disable_breaks, disable_breaks


@pytest.mark.usefixtures("no_default_device_mode")
def test_finer_location_queries_share_the_main_graph(
    tmp_path: Path, setup_h5py_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Location queries as coarse as the patches and finer ones share a main graph.

    Only finer ones get the sub-patch offset loss. Tested inside the compiled
    function, that condition would split every shape variant's graph in two.
    """
    torch._dynamo.reset()
    # compile_model_forward sets Dynamo config process-wide.
    for name in ("recompile_limit", "specialize_float", "automatic_dynamic_shapes"):
        monkeypatch.setattr(
            torch._dynamo.config, name, getattr(torch._dynamo.config, name)
        )
    model = _latent_mim_config(True, with_supervision=False).build()
    # The v1.3 recipe's loss: this test's default loss breaks the graph.
    loss_config = LossConfig(
        loss_config={"type": "modality_patch_discrimination_masked_negatives_vec"}
    )
    train_module, data_loader = _compiled_train_module(
        tmp_path,
        setup_h5py_dir,
        model,
        loss_config=loss_config,
        subpatch_offset_loss_weight=0.1,
    )
    counter = CompileCounter()
    train_module._forward_and_losses = torch.compile(  # type: ignore[method-assign]
        type(train_module)._forward_and_losses.__get__(train_module),
        dynamic=True,
        backend=counter,
    )
    train_module._subpatch_offset_loss = torch.compile(
        subpatch_offset_loss, dynamic=True, backend="eager"
    )

    train_module.train_batch(data_loader.get_mock_batch(2, 1, 2), dry_run=True)
    main_frames = counter.frame_count
    train_module.train_batch(data_loader.get_mock_batch(2, 1, 1), dry_run=True)
    assert counter.frame_count == main_frames == 1


@pytest.mark.usefixtures("no_default_device_mode")
def test_recompiles_keep_shared_sizes_as_one_symbol(
    tmp_path: Path, setup_h5py_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Graphs compiled after a shape change trace the modalities' heights as one symbol.

    Under automatic dynamic shapes, a recompile gives every size that changed since
    the last compile its own symbol. The patch grid's max over the modalities'
    heights then appears in every index expression downstream, and on the v1.3
    recipe those graphs compiled 2-5x slower than the first.
    """
    torch._dynamo.reset()
    # compile_model_forward sets Dynamo config process-wide.
    for name in ("recompile_limit", "specialize_float", "automatic_dynamic_shapes"):
        monkeypatch.setattr(
            torch._dynamo.config, name, getattr(torch._dynamo.config, name)
        )
    model = _latent_mim_config(False, with_supervision=False).build()
    loss_config = LossConfig(
        loss_config={"type": "modality_patch_discrimination_masked_negatives_vec"}
    )
    train_module, data_loader = _compiled_train_module(
        tmp_path, setup_h5py_dir, model, loss_config=loss_config
    )
    heights: list[tuple[str, str]] = []

    def backend(gm: torch.fx.GraphModule, example_inputs: list) -> Callable:
        inputs = {
            n.target: n.meta.get("example_value")
            for n in gm.graph.nodes
            if n.op == "placeholder"
        }
        s2, worldcover = (
            inputs.get("L_batch_sentinel2_l2a"),
            inputs.get("L_batch_worldcover"),
        )
        if s2 is not None and worldcover is not None:
            heights.append((str(s2.shape[1]), str(worldcover.shape[1])))
        return gm.forward

    train_module._forward_and_losses = torch.compile(  # type: ignore[method-assign]
        type(train_module)._forward_and_losses.__get__(train_module),
        dynamic=True,
        backend=backend,
    )
    # Patch size 1, then 2: the second compile's heights differ from the first's.
    train_module.train_batch(data_loader.get_mock_batch(1, 1, 1), dry_run=True)
    train_module.train_batch(data_loader.get_mock_batch(2, 1, 2), dry_run=True)
    assert len(heights) == 2, heights
    for s2_height, worldcover_height in heights:
        assert s2_height == worldcover_height, heights
