"""The AttentionPooler's content queries (FR_POOLER_CONTENT_Q) on the lean path (CPU)."""

import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from olmoearth_pretrain.train.lean.buckets import LeanBucket
from tests.unit.train.test_lean import compact_dir  # noqa: F401  (fixture)
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
    lean_pair,
    step,
)

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
ENV = ("FR_POOLER_CONTENT_Q", "FR_POOLER_CONTENT_Q_HIDDEN", "FR_POOLER_CONTENT_Q_DROP")


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """No content-query variables from the caller's environment."""
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def content_module(module: Any) -> Any:
    """The lean module's model's PixelContentQuery (or None)."""
    return module.model.encoder.attention_pooler.content_query


def named_grads(module: Any) -> dict[str, torch.Tensor]:
    """The step's gradients by parameter name."""
    names = {id(p): n for n, p in module.model.named_parameters()}
    return {names[id(p)]: p.grad.clone() for p in module._grad_params}


def test_recipe_env_sets_the_model_config(
    clean_env: pytest.MonkeyPatch,
    highest_precision: None,  # noqa: F811
) -> None:
    """FR_POOLER_CONTENT_Q (+ knobs) -> AttentionPoolerConfig; unset: off."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import recipe_common as rc

    common = lean_bench.common_components("lean_test")
    config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    pooler = config.encoder_config.attention_pooler_config
    assert pooler is not None and not pooler.content_query
    clean_env.setenv("FR_POOLER_CONTENT_Q", "1")
    clean_env.setenv("FR_POOLER_CONTENT_Q_HIDDEN", "128")
    clean_env.setenv("FR_POOLER_CONTENT_Q_DROP", "0.1")
    config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    pooler = config.encoder_config.attention_pooler_config
    assert pooler is not None and pooler.content_query
    assert pooler.content_query_hidden == 128
    assert pooler.content_query_dropout == 0.1
    model = config.build()
    content = model.encoder.attention_pooler.content_query
    # v1.3 tokenization: one band set each for S2, S1 and Landsat.
    assert content.in_dim == 12 * (12 + 2 + 11 + 3)
    assert content.in_proj.out_features == 128


@pytest.mark.parametrize("bucket", [LeanBucket(2, 2, 4, 1), LeanBucket(4, 2, 3, 2)])
def test_zero_init_step_equals_the_default_step(
    compact_dir: Path,  # noqa: F811
    clean_env: pytest.MonkeyPatch,
    bucket: LeanBucket,
    highest_precision: None,  # noqa: F811
) -> None:
    """With dropout 0 (no extra draw), the first lean step is the default model's.

    Every loss and every shared parameter's gradient are bitwise equal; the content
    MLP's last layer gets a gradient (its first layer's is zero until the last moves).
    """
    flags = {"skip_unused_tokens": True, "supervision_direct": True}
    plain, _, batch = lean_pair(compact_dir, bucket, "v13", **flags)
    clean_env.setenv("FR_POOLER_CONTENT_Q", "1")
    clean_env.setenv("FR_POOLER_CONTENT_Q_DROP", "0")
    on, _, _ = lean_pair(compact_dir, bucket, "v13", **flags)
    assert content_module(plain) is None and content_module(on) is not None
    out_a, _ = step(plain, batch)
    grads_a = named_grads(plain)
    out_b, _ = step(on, batch)
    grads_b = named_grads(on)
    assert plain._states[0].metric_names == on._states[0].metric_names
    assert torch.equal(out_a, out_b)
    extra = set(grads_b) - set(grads_a)
    assert extra == {
        f"encoder.attention_pooler.content_query.{n}"
        for n in ("in_proj.weight", "in_proj.bias", "out_proj.weight", "out_proj.bias")
    }
    for name, grad in grads_a.items():
        assert torch.equal(grads_b[name], grad), name
    prefix = "encoder.attention_pooler.content_query."
    assert grads_b[prefix + "out_proj.weight"].abs().sum() > 0
    assert grads_b[prefix + "in_proj.weight"].abs().sum() == 0


def test_lean_steps_train_the_content_mlp(
    compact_dir: Path,  # noqa: F811
    clean_env: pytest.MonkeyPatch,
    highest_precision: None,  # noqa: F811
) -> None:
    """With the default dropout: finite steps, and both MLP layers train."""
    clean_env.setenv("FR_POOLER_CONTENT_Q", "1")
    bucket = LeanBucket(2, 3, 5, 1)
    module, _, batch = lean_pair(compact_dir, bucket, "v13")
    content = content_module(module)
    assert content.dropout == 0.25
    start = {n: p.detach().clone() for n, p in content.named_parameters()}
    for _ in range(3):
        out, _ = step(module, batch)
        assert torch.isfinite(out).all()
        module.optim_step()
    for name, p in content.named_parameters():
        assert not torch.equal(p, start[name]), name


def test_content_query_with_compile_glue(
    compact_dir: Path,  # noqa: F811
    clean_env: pytest.MonkeyPatch,
    highest_precision: None,  # noqa: F811
) -> None:
    """compile_glue compiles the content MLP and keeps its dropout draw eager.

    Same draws and math: the compiled glue gives the eager step's losses and gradients.
    """
    clean_env.setenv("FR_POOLER_CONTENT_Q", "1")
    clean_env.setenv("FR_POOLER_CONTENT_Q_DROP", "0.5")
    bucket = LeanBucket(2, 2, 4, 1)
    flags = {"skip_unused_tokens": True, "supervision_direct": True}
    plain, compiled, batch = lean_pair(
        compact_dir, bucket, "v13", **flags, compile_glue=True
    )
    # A trained-looking MLP, the same in both.
    torch.manual_seed(2)
    weight = torch.randn_like(content_module(plain).out_proj.weight)
    for module in (plain, compiled):
        with torch.no_grad():
            content_module(module).out_proj.weight.copy_(weight)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)
