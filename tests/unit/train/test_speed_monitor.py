"""Unit tests for the speed monitor callback."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from olmoearth_pretrain.train.callbacks.speed_monitor import (
    OlmoEarthSpeedMonitorCallback,
)


def test_per_step_tps_uses_that_steps_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-step tokens per second must not grow with the number of steps."""
    clock = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    recorded: dict[str, list[float]] = {}
    trainer = MagicMock()
    trainer.record_metric = lambda name, value, *args, **kwargs: recorded.setdefault(
        name, []
    ).append(value)

    callback = OlmoEarthSpeedMonitorCallback()
    callback.trainer = trainer
    callback._token_budget = 1000
    callback._encoder_ratio = 0.5
    callback._decoder_ratio = 0.25
    callback._first_step = True
    batch = (4, SimpleNamespace(batch_size=8))

    for _ in range(5):
        callback.pre_load_batch()
        callback.pre_step(batch)
        clock[0] += 2.0
        callback.post_step()

    # 8 samples x 1000 tokens x ratio over 2 seconds; the first step is not recorded.
    assert recorded["throughput/device/TPS Encoded"] == pytest.approx([2000.0] * 4)
    assert recorded["throughput/device/TPS Decoded"] == pytest.approx([1000.0] * 4)
    assert recorded["throughput/device/TPS Target Encoder"] == pytest.approx(
        [4000.0] * 4
    )
