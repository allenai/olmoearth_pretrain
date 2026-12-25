"""A protected location-token core (lean_v13_small_p768core.py), on CPU.

``AttentionPoolerConfig.student_input_dims``: the detached student reads only the first
dims of the location tokens. ``LatentMIMConfig.location_core_dims`` /
``location_core_dropout``: per sample, the decoder sees only those dims (nested dropout);
the supervision heads read all. ``LocationTokenDistillationHeadConfig.teacher_dims``:
the student's distillation target width. All off by default (bitwise unchanged).
"""

import copy
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from olmoearth_pretrain.evals.eval_wrapper import get_eval_wrapper
from olmoearth_pretrain.evals.task_types import TaskType
from olmoearth_pretrain.nn.flexi_vit import AttentionPooler, AttentionPoolerConfig
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.nn.pooling import PoolingType
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from tests.unit.nn.test_factorized_encoder import ENC, MIS, make_sample
from tests.unit.train.test_lean import compact_dir  # noqa: F401  (fixture)
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
    lean_bench,
    rc,
    step,
)

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
MODULE = "scripts/fast_recipe/lean_v13_small_p768core.py"
ENV = (
    "FR_STUDENT_INPUT_DIMS",
    "FR_LOCATION_CORE_DIMS",
    "FR_LOCATION_CORE_DROPOUT",
    "FR_DISTILL_TEACHER_DIMS",
)
# The tiny lean model: 192-d location tokens, a 96-d core.
TINY_DIM, TINY_CORE = 192, 96


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """No core variables from the caller's environment."""
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def tiny_config(core: int | None = None, dropout: float = 0.5, **kw: Any) -> Any:
    """The tiny v1.3 lean model's config, with a core of ``core`` dims (None: off)."""
    common = lean_bench.common_components("core_test")
    return rc.build_v13_sized_model_config(
        common,
        "tiny_shallow_decoder",
        TINY_DIM,
        location_core_dims=core,
        location_core_dropout=dropout,
        **kw,
    )


def tiny_model(core: int | None = None, dropout: float = 0.5, **kw: Any) -> Any:
    """The tiny model (2 encoder blocks), seed 0."""
    torch.manual_seed(0)
    model = tiny_config(core, dropout, **kw).build()
    model.encoder.blocks = model.encoder.blocks[:2]
    return model


def lean_module(compact_dir: Path, bucket: LeanBucket, model: Any, **flags: Any) -> Any:  # noqa: F811
    """``model`` on the lean train module (CPU, eager unless flagged), and a batch."""
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )
    from tests.unit.train.test_lean import make_loader

    common = lean_bench.common_components("core_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    loader = make_loader(compact_dir, [bucket], batch=4)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False, **flags).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    module._state(0)
    return module, next(iter(loader))


def pooler(student_input_dims: int | None) -> AttentionPooler:
    """A small pooler with a [16, 8] student, seed 0."""
    torch.manual_seed(0)
    return AttentionPooler(
        encoder_embedding_size=64,
        pooler_dim=32,
        num_heads=4,
        mlp_ratio=2.0,
        pooler_depth=1,
        use_2d_rope=True,
        student_dims=[16, 8],
        student_output_norm=True,
        student_input_dims=student_input_dims,
    ).eval()


def pooler_inputs() -> dict[str, Any]:
    """Pooler forward inputs: 2 samples, a 3x4 token grid."""
    g = torch.Generator().manual_seed(1)
    positions = torch.stack(
        torch.meshgrid(torch.arange(3.0), torch.arange(4.0), indexing="ij"), dim=-1
    ).reshape(1, 12, 2)
    return {
        "patch_tokens": torch.randn(2, 12, 64, generator=g),
        "patch_positions": positions.expand(2, -1, -1).clone(),
        "visible_mask": torch.rand(2, 12, generator=g) > 0.2,
        "spatial_grid": (3, 4),
        "patch_size": 1,
        "gsd_ratio": 1.0,
    }


# ------------------------------------------------------------------ student input


def test_student_reads_only_the_core() -> None:
    """The student's Linear is core-wide; dims past the core get no gradient from it."""
    attention_pooler = pooler(12)
    assert attention_pooler.student is not None
    assert attention_pooler.student[0].in_features == 12
    with torch.no_grad():
        tokens, _, student = attention_pooler(**pooler_inputs())
    assert tokens.shape[-1] == 32 and student is not None and student.shape[-1] == 16
    assert torch.equal(student, attention_pooler.student(tokens[..., :12]))
    x = torch.randn(2, 3, 4, 32, requires_grad=True)
    attention_pooler.student_readout(x).square().sum().backward()
    assert x.grad is not None
    assert x.grad[..., 12:].abs().max() == 0
    assert x.grad[..., :12].abs().min() > 0


def test_student_input_of_all_dims_is_the_default() -> None:
    """student_input_dims = pooler_dim is the default student, bitwise."""
    plain, full = pooler(None), pooler(32)
    assert plain.student_input_dims is None
    full.load_state_dict(plain.state_dict())
    with torch.no_grad():
        a = plain(**pooler_inputs())
        b = full(**pooler_inputs())
    for x, y in zip(a, b):
        assert x is None and y is None or torch.equal(x, y)


@pytest.mark.parametrize("teacher_dims", [None, TINY_CORE])
def test_distillation_loss_reaches_only_the_core(teacher_dims: int | None) -> None:
    """The student loss (through the student, not the detached teacher) on the core only.

    With ``teacher_dims`` the back-projections map to the core and the target is the
    teacher's core.
    """
    model = tiny_model(TINY_CORE, distill_teacher_dims=teacher_dims)
    head = model.location_token_distillation_head
    width = TINY_DIM if teacher_dims is None else teacher_dims
    for projection in head.back_projections.values():
        assert projection[-1].out_features == width
    tokens = torch.randn(2, 20, TINY_DIM, requires_grad=True)
    student = model.encoder.attention_pooler.student_readout(tokens)
    assert student.shape == (2, 20, 128)
    loss, metrics = head(tokens, student)
    loss.backward()
    assert torch.isfinite(loss) and "student/distill_cosine_d128" in metrics
    assert tokens.grad is not None
    assert tokens.grad[..., TINY_CORE:].abs().max() == 0
    assert tokens.grad[..., :TINY_CORE].abs().sum() > 0


def test_settings_are_checked() -> None:
    """Bad widths and probabilities are rejected."""
    with pytest.raises(ValueError, match="student_input_dims needs a student"):
        AttentionPoolerConfig(pooler_dim=32, student_input_dims=16).validate(
            encoder_num_heads=4, position_encoding="rope"
        )
    with pytest.raises(ValueError, match="student_input_dims must be in"):
        AttentionPoolerConfig(
            pooler_dim=32, student_dims=[16], student_input_dims=33
        ).validate(encoder_num_heads=4, position_encoding="rope")
    with pytest.raises(ValueError, match="location_core_dims must be in"):
        tiny_config(TINY_DIM).validate()
    with pytest.raises(ValueError, match="location_core_dropout"):
        tiny_config(TINY_CORE, 1.5).validate()
    with pytest.raises(ValueError, match="teacher_dims"):
        tiny_config(TINY_CORE, distill_teacher_dims=TINY_DIM + 1).build()


# ------------------------------------------------------------------ decoder dropout


def test_core_dropout_zeroes_only_the_extra_dims() -> None:
    """Per sample: all dims kept, or the core kept and the rest 0; at rate p."""
    model = tiny_model(TINY_CORE, 0.5).train()
    tokens = torch.randn(4000, 2, 3, TINY_DIM) + 3.0
    torch.manual_seed(7)
    out = model._location_core_dropout(tokens)
    assert torch.equal(out[..., :TINY_CORE], tokens[..., :TINY_CORE])
    rest, rest_in = out[..., TINY_CORE:], tokens[..., TINY_CORE:]
    dropped = (rest == 0).flatten(1).all(dim=1)
    kept = (rest == rest_in).flatten(1).all(dim=1)
    assert torch.equal(dropped, ~kept)
    assert 0.46 < dropped.float().mean().item() < 0.54
    # p = 1: every sample core-only; p = 0: no draw, the tokens themselves.
    model.location_core_dropout = 1.0
    assert (model._location_core_dropout(tokens)[..., TINY_CORE:] == 0).all()
    model.location_core_dropout = 0.0

    def no_draw(*args: Any) -> None:
        raise AssertionError("drew with dropout 0")

    model._draw_location_core_only = no_draw
    assert model._location_core_dropout(tokens) is tokens


def test_core_dropout_is_the_identity_in_eval_and_when_off() -> None:
    """Eval mode or no core: the tokens themselves, no random draw."""
    tokens = torch.randn(8, 2, 2, TINY_DIM)
    for model in (tiny_model(TINY_CORE, 0.5).eval(), tiny_model().train()):
        state = torch.get_rng_state()
        assert model._location_core_dropout(tokens) is tokens
        assert torch.equal(torch.get_rng_state(), state)
    assert tiny_model().location_core_dims is None


def capture(module: Any, store: dict[str, torch.Tensor]) -> list[Any]:
    """Hooks recording the decoder's, the supervision heads' and the student's inputs."""
    model = module.model

    def decoder_hook(_: Any, args: Any, kwargs: dict[str, Any]) -> None:
        store["decoder"] = kwargs["location_tokens"].detach().clone()

    def head_hook(_: Any, args: Any) -> None:
        store["heads"] = args[0].detach().clone()

    def student_hook(_: Any, args: Any) -> None:
        store["student"] = args[0].detach().clone()

    return [
        model.decoder.register_forward_pre_hook(decoder_hook, with_kwargs=True),
        model.supervision_head.register_forward_pre_hook(head_hook),
        model.encoder.attention_pooler.student[0].register_forward_pre_hook(
            student_hook
        ),
    ]


def test_lean_step_feeds_the_core_to_the_decoder_only(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """P = 1: the decoder reads core-only tokens, the heads all dims, the student the core."""
    bucket = LeanBucket(2, 2, 4, 1)
    module, batch = lean_module(compact_dir, bucket, tiny_model(TINY_CORE, 1.0))
    store: dict[str, torch.Tensor] = {}
    hooks = capture(module, store)
    out, grads = step(module, batch)
    for hook in hooks:
        hook.remove()
    assert torch.isfinite(out).all()
    assert store["decoder"].shape[-1] == store["heads"].shape[-1] == TINY_DIM
    assert (store["decoder"][..., TINY_CORE:] == 0).all()
    assert torch.equal(
        store["decoder"][..., :TINY_CORE], store["heads"][..., :TINY_CORE]
    )
    assert store["heads"][..., TINY_CORE:].abs().sum() > 0
    assert store["student"].shape[-1] == TINY_CORE


def test_dropout_zero_step_equals_the_plain_step(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """A core with dropout 0 and the full-width student: the plain step, bitwise."""
    bucket = LeanBucket(4, 2, 3, 2)
    flags = {"skip_unused_tokens": True, "supervision_direct": True}
    plain, batch = lean_module(compact_dir, bucket, tiny_model(), **flags)
    core = tiny_model(TINY_CORE, 0.0)
    core.encoder.attention_pooler.student_input_dims = None
    core.encoder.attention_pooler.student[0] = copy.deepcopy(
        plain.model.encoder.attention_pooler.student[0]
    )
    core.load_state_dict(plain.model.state_dict())
    on, _ = lean_module(compact_dir, bucket, core, **flags)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(on, batch)
    assert plain._states[0].metric_names == on._states[0].metric_names
    assert torch.equal(out_a, out_b)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        assert torch.equal(a, b)


def test_lean_steps_train_with_the_core(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """The default dropout: finite steps; the student, its heads and the pooler train."""
    bucket = LeanBucket(2, 3, 5, 1)
    module, batch = lean_module(compact_dir, bucket, tiny_model(TINY_CORE, 0.5))
    model = module.model
    watched = {
        "student": model.encoder.attention_pooler.student[0].weight,
        "norm": model.encoder.attention_pooler.norm.weight,
        "back_projection": model.location_token_distillation_head.back_projections[
            "128"
        ][-1].weight,
    }
    start = {k: v.detach().clone() for k, v in watched.items()}
    for _ in range(3):
        out, _ = step(module, batch)
        assert torch.isfinite(out).all()
        module.optim_step()
    for name, p in watched.items():
        assert not torch.equal(p, start[name]), name


def test_core_dropout_with_compile_glue(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """compile_glue keeps the draw eager: the compiled step is the eager one."""
    bucket = LeanBucket(2, 2, 4, 1)
    flags = {"skip_unused_tokens": True, "supervision_direct": True}
    model = tiny_model(TINY_CORE, 0.5)
    plain, batch = lean_module(compact_dir, bucket, copy.deepcopy(model), **flags)
    compiled, _ = lean_module(
        compact_dir, bucket, copy.deepcopy(model), **flags, compile_glue=True
    )
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    assert plain._states[0].metric_names == compiled._states[0].metric_names
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)


# ------------------------------------------------------------------ recipe + module


def test_recipe_env_overrides(clean_env: pytest.MonkeyPatch) -> None:
    """FR_* set the fields (and override the module's); 0/none/off turn a part off."""
    config = tiny_config()
    pooler_config = config.encoder_config.attention_pooler_config
    assert pooler_config.student_input_dims is None
    assert config.location_core_dims is None
    assert config.location_token_distillation_head_config.teacher_dims is None
    clean_env.setenv("FR_STUDENT_INPUT_DIMS", "64")
    clean_env.setenv("FR_LOCATION_CORE_DIMS", "128")
    clean_env.setenv("FR_LOCATION_CORE_DROPOUT", "0.25")
    clean_env.setenv("FR_DISTILL_TEACHER_DIMS", "64")
    config = tiny_config()
    assert config.encoder_config.attention_pooler_config.student_input_dims == 64
    assert config.location_core_dims == 128 and config.location_core_dropout == 0.25
    assert config.location_token_distillation_head_config.teacher_dims == 64
    config.build()
    for name in ENV:
        clean_env.setenv(name, "off")
    clean_env.setenv("FR_LOCATION_CORE_DROPOUT", "0")
    config = tiny_config(TINY_CORE, distill_teacher_dims=TINY_CORE)
    assert config.encoder_config.attention_pooler_config.student_input_dims is None
    assert config.location_core_dims is None and config.location_core_dropout == 0
    assert config.location_token_distillation_head_config.teacher_dims is None
    clean_env.delenv("FR_LOCATION_CORE_DIMS")
    clean_env.setenv("FR_LOCATION_CORE_DROPOUT", "0.5")
    with pytest.raises(ValueError, match="needs a core"):
        tiny_config()


# The CLI overrides (without "--model.") that rebuild a p768core checkpoint's model from
# a 384-wide module (lean_v13_small_p768core.py's docstring).
DIAG_OVERRIDES = [
    "encoder_config.attention_pooler_config.pooler_dim=768",
    "decoder_config.pooler_dim=768",
    "encoder_config.attention_pooler_config.student_input_dims=384",
    "location_token_distillation_head_config.teacher_dims=384",
]


def build_module_model(
    name: str, seed: int = 0, config_overrides: list[str] | None = None
) -> Any:
    """A recipe module's model, built as checkpoint_sweep_evals.py builds it."""
    from olmoearth_pretrain.internal.all_evals import load_user_module

    module = load_user_module(f"scripts/fast_recipe/{name}.py")
    common = module.build_common_components(
        module.MODULE_PATH, "evaluate", "core_test", "local", []
    )
    config = module.build_model_config(common)
    if config_overrides:
        config = config.merge(config_overrides)
    torch.manual_seed(seed)
    return config.build()


def test_module_builds_and_its_checkpoint_round_trips(tmp_path: Path) -> None:
    """lean_v13_small_p768core: 768-d tokens, a 384-d core; save + rebuild + load.

    The student reads the core and is distilled onto the core; the decoder's view gets
    the core dropout (0.5).
    """
    from olmo_core.distributed.checkpoint import (
        load_model_and_optim_state,
        save_model_and_optim_state,
    )
    from torch.distributed.checkpoint.api import CheckpointException

    trained = build_module_model("lean_v13_small_p768core")
    attention_pooler = trained.encoder.attention_pooler
    assert attention_pooler.pooler_dim == 768
    assert attention_pooler.student_input_dims == 384
    assert attention_pooler.student[0].in_features == 384
    assert attention_pooler.student[0].out_features == 128
    assert trained.location_core_dims == 384 and trained.location_core_dropout == 0.5
    assert trained.supervision_head is not None
    head = trained.location_token_distillation_head
    assert head.teacher_dims == 384
    assert all(p[-1].out_features == 384 for p in head.back_projections.values())
    with torch.no_grad():
        for p in trained.parameters():
            p.add_(0.01)
    save_model_and_optim_state(tmp_path / "core" / "model_and_optim", trained)
    fresh = build_module_model("lean_v13_small_p768core", seed=1)
    load_model_and_optim_state(tmp_path / "core" / "model_and_optim", fresh)
    named = dict(trained.named_parameters())
    for name, p in fresh.named_parameters():
        assert torch.equal(p, named[name]), name
    # Another module's rebuild (diag_teacher_readout.py builds lean_v13_small's 384-d
    # model) loads it with the overrides the module docstring lists.
    small = build_module_model("lean_v13_small", config_overrides=DIAG_OVERRIDES)
    load_model_and_optim_state(tmp_path / "core" / "model_and_optim", small)
    for name, p in small.named_parameters():
        assert torch.equal(p, named[name]), name
    # The plain p768 module's model (its student reads all 768 dims) refuses it.
    p768 = build_module_model("lean_v13_small_p768")
    assert p768.encoder.attention_pooler.student[0].in_features == 768
    assert p768.location_core_dims is None
    with pytest.raises(CheckpointException) as error:
        load_model_and_optim_state(tmp_path / "core" / "model_and_optim", p768)
    assert "Size mismatch" in str(error.value)


def test_existing_configs_and_checkpoints_still_load(tmp_path: Path) -> None:
    """A config dict without the new fields parses to them off; a p768 checkpoint loads."""
    from olmo_core.distributed.checkpoint import (
        load_model_and_optim_state,
        save_model_and_optim_state,
    )

    config = tiny_config()
    old = config.as_config_dict()
    # (None fields are left out of the dict already.)
    old.pop("location_core_dims", None)
    old.pop("location_core_dropout")
    old["encoder_config"]["attention_pooler_config"].pop("student_input_dims", None)
    old["location_token_distillation_head_config"].pop("teacher_dims", None)
    parsed = LatentMIMConfig.from_dict(old)
    assert parsed.location_core_dims is None
    assert parsed.encoder_config.attention_pooler_config.student_input_dims is None
    assert parsed.location_token_distillation_head_config.teacher_dims is None
    trained = build_module_model("lean_v13_small_p768")
    save_model_and_optim_state(tmp_path / "p768" / "model_and_optim", trained)
    fresh = build_module_model("lean_v13_small_p768", seed=1)
    load_model_and_optim_state(tmp_path / "p768" / "model_and_optim", fresh)
    named = dict(trained.named_parameters())
    for name, p in fresh.named_parameters():
        assert torch.equal(p, named[name]), name


def test_eval_path_reads_768_teacher_and_128_student() -> None:
    """The eval rebuild: location tokens 768-d, student 128-d (the core's readout)."""
    sys.path.insert(0, str(FAST_RECIPE))
    encoder = build_module_model("lean_v13_small_p768core").encoder.eval()
    sample = make_sample(2, 8, 4, (ENC, ENC, ENC, MIS), seed=3)
    with torch.no_grad():
        out = encoder(sample, patch_size=4, fast_pass=False)
    assert out["location_tokens"].shape == (2, 2, 2, 768)
    assert out["student_location_tokens"].shape == (2, 2, 2, 128)
    student = encoder.attention_pooler.student
    with torch.no_grad():
        expected = student(out["location_tokens"][..., :384])
    assert torch.equal(out["student_location_tokens"], expected)
    for on_student, width in ((False, 768), (True, 128)):
        wrapper = get_eval_wrapper(
            encoder,
            task_type=TaskType.CLASSIFICATION,
            patch_size=4,
            pooling_type=PoolingType.MEAN,
            eval_on_student_location_tokens=on_student,
        )
        with torch.no_grad():
            embeddings, _ = wrapper(sample, torch.zeros(2, dtype=torch.long))
        assert embeddings.shape == (2, width)
