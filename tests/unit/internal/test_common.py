"""Unit tests for the default launch config."""

import functools

import pytest

from olmoearth_pretrain.internal import common
from olmoearth_pretrain.internal.experiment import OlmoEarthBeakerLaunchConfig
from tests.unit.internal.test_experiment import stub_git_repo_state


def test_build_launch_config_forwards_inductor_cache_dir_only_with_weka(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Like UV_CACHE_DIR: off Weka (Augusta) a /weka path is not mounted."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/weka/dfive-default/compile_cache")
    monkeypatch.setattr(common, "get_beaker_username", lambda: "tester")
    monkeypatch.setattr(
        common,
        "OlmoEarthBeakerLaunchConfig",
        functools.partial(OlmoEarthBeakerLaunchConfig, git=stub_git_repo_state()),
    )

    def env_var_names(cluster: str) -> set[str]:
        launch = common.build_launch_config(name="test", cmd=[], clusters=cluster)
        return {env_var.name for env_var in launch.env_vars}

    assert "TORCHINDUCTOR_CACHE_DIR" in env_var_names("ai2/jupiter")
    assert "TORCHINDUCTOR_CACHE_DIR" not in env_var_names("ai2/augusta")
