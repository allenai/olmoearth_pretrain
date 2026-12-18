"""Tests for the Beaker launch config built in olmoearth_pretrain.internal.common."""

import pytest

from olmoearth_pretrain.internal.common import build_launch_config


@pytest.mark.parametrize(
    "env_var", ["EMBEDDING_DIAGNOSTICS_ONLY", "TILING_DIAGNOSTICS_ONLY"]
)
def test_diagnostics_only_env_vars_reach_the_beaker_job(
    env_var: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task-set switches read inside the job must be forwarded from the launch env."""
    monkeypatch.setenv(env_var, "1")
    config = build_launch_config(name="test", cmd=["true"], clusters="ai2/jupiter")
    forwarded = {env.name: env.value for env in config.env_vars}
    assert forwarded.get(env_var) == "1"
