"""Tests for WeightEMACallback (olmoearth_pretrain.train.weight_ema)."""

import json
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed.checkpoint.state_dict as dist_cp_sd
from olmo_core.train.callbacks import CheckpointerCallback, ConfigSaverCallback
from olmo_core.train.checkpoint import Checkpointer
from torch import nn

from olmoearth_pretrain.model_loader import load_pretrain_checkpoint
from olmoearth_pretrain.train import time_budget, weight_ema
from olmoearth_pretrain.train.weight_ema import WeightEMACallback

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"


class _Trainer:
    """The Trainer surface the EMA, checkpointer and config-saver callbacks use."""

    def __init__(self, model: nn.Module, save_folder: Path, optim: Any = None) -> None:
        self.global_step = 0
        self.save_folder = str(save_folder)
        self.callbacks: dict[str, Any] = {}
        self.metrics: list[tuple[str, Any]] = []
        self.checkpointer = Checkpointer(work_dir=save_folder / "work")
        self.block_ephemeral_checkpoints = False
        self.data_loader = None
        optim = optim or torch.optim.AdamW(model.parameters(), lr=1e-3)

        def state_dict_to_save() -> dict[str, Any]:
            options = dist_cp_sd.StateDictOptions(
                flatten_optimizer_state_dict=True, cpu_offload=True
            )
            return {
                "model": dist_cp_sd.get_model_state_dict(model, options=options),
                "optim": dist_cp_sd.get_optimizer_state_dict(
                    model, optim, options=options
                ),
            }

        self.train_module = SimpleNamespace(
            model=model, state_dict_to_save=state_dict_to_save
        )

    def add(self, **callbacks: Any) -> None:
        """Attach callbacks, in the Trainer's order (priority, then insertion)."""
        self.callbacks.update(callbacks)
        for cb in self.callbacks.values():
            cb.trainer = self
        self.callbacks = OrderedDict(
            (k, cb)
            for _, (k, cb) in sorted(
                enumerate(self.callbacks.items()),
                key=lambda x: (x[1][1].priority, -1 * x[0]),
                reverse=True,
            )
        )

    def record_metric(self, name: str, value: Any, *args: Any, **kwargs: Any) -> None:
        """Keep metrics."""
        self.metrics.append((name, value))

    def write_file(self, name: str, contents: Any, dir: Any = None) -> str:
        """As Trainer.write_file."""
        return str(
            self.checkpointer.write_file(dir or self.save_folder, name, contents)
        )

    def state_dict(self) -> dict[str, Any]:
        """The trainer state the Checkpointer saves (callbacks' state included)."""
        return {
            "global_step": self.global_step,
            "callbacks": {k: cb.state_dict() for k, cb in self.callbacks.items()},
        }

    def save_checkpoint(self, ephemeral: bool = False) -> str:
        """As Trainer.save_checkpoint."""
        path = f"{self.save_folder}/step{self.global_step}"
        self.checkpointer.save(path, self.train_module, self.state_dict())
        for cb in self.callbacks.values():
            cb.post_checkpoint_saved(path)
        return path


def _model() -> nn.Module:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4), nn.Linear(4, 2))
    model[1].weight.requires_grad_(False)  # a frozen parameter: not averaged
    return model


def _fake_step(model: nn.Module, step: int) -> None:
    """Stand-in for an optimizer step."""
    g = torch.Generator().manual_seed(step)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn(p.shape, generator=g))


def _trainable(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad
    }


@pytest.fixture(autouse=True)
def reset_progress() -> Any:
    """Leave the time-budget progress at 0."""
    yield
    time_budget._reset_state()


@pytest.mark.parametrize("update_interval", [1, 3])
def test_per_step_decay_math(tmp_path: Path, update_interval: int) -> None:
    """First update copies; then ema = d^k * ema + (1 - d^k) * w every k steps."""
    model = _model()
    trainer = _Trainer(model, tmp_path)
    cb = WeightEMACallback(decay=0.9, update_interval=update_interval)
    trainer.add(weight_ema=cb)
    cb.pre_train()
    assert "1.weight" not in cb.ema and "1.bias" in cb.ema
    ref: dict[str, torch.Tensor] | None = None
    since = 0
    for step in range(1, 11):
        _fake_step(model, step)
        trainer.global_step = step
        cb.post_train_batch()
        weights = {k: v.double() for k, v in _trainable(model).items()}
        if ref is None:
            ref = weights
            continue
        since += 1
        if since == update_interval:
            d = 0.9**update_interval
            ref = {k: d * ref[k] + (1 - d) * weights[k] for k in ref}
            since = 0
    assert ref is not None
    for name, value in cb.ema.items():
        torch.testing.assert_close(value.double(), ref[name], rtol=1e-6, atol=1e-6)
    assert cb.num_updates == 1 + 9 // update_interval
    assert [v for n, v in trainer.metrics if n == "ema/decay"][0] == pytest.approx(
        0.9**update_interval
    )


def test_wall_clock_half_life(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With half_life_s, each update's decay is 0.5 ** (elapsed / half-life)."""
    clock = iter([100.0, 110.0, 130.0])
    monkeypatch.setattr(
        weight_ema, "time", SimpleNamespace(monotonic=lambda: next(clock))
    )
    model = _model()
    trainer = _Trainer(model, tmp_path)
    cb = WeightEMACallback(half_life_s=20.0)
    trainer.add(weight_ema=cb)
    cb.pre_train()
    ref: dict[str, torch.Tensor] = {}
    for step, decay in [(1, None), (2, 0.5**0.5), (3, 0.5)]:
        _fake_step(model, step)
        trainer.global_step = step
        cb.post_train_batch()
        weights = {k: v.double() for k, v in _trainable(model).items()}
        ref = (
            weights
            if decay is None
            else {k: decay * ref[k] + (1 - decay) * weights[k] for k in ref}
        )
    for name, value in cb.ema.items():
        torch.testing.assert_close(value.double(), ref[name], rtol=1e-6, atol=1e-6)


def test_start_step_and_progress(tmp_path: Path) -> None:
    """Nothing is averaged before start_step and start_progress; the start copies."""
    model = _model()
    trainer = _Trainer(model, tmp_path)
    cb = WeightEMACallback(decay=0.5, start_step=3, start_progress=0.5)
    trainer.add(weight_ema=cb)
    cb.pre_train()
    for step, progress in [(1, 0.6), (3, 0.4)]:
        trainer.global_step = step
        time_budget._STATE["progress"] = progress
        cb.post_train_batch()
        assert cb.num_updates == 0
    _fake_step(model, 4)
    trainer.global_step = 4
    time_budget._STATE["progress"] = 0.5
    cb.post_train_batch()
    assert cb.num_updates == 1
    for name, value in _trainable(model).items():
        assert torch.equal(cb.ema[name], value)


def test_final_checkpoint_holds_the_ema(
    tmp_path: Path, restore_matmul_precision: None
) -> None:
    """The final save (checkpointer post_train) writes the EMA as the model.

    Uses the real CheckpointerCallback, Checkpointer, ConfigSaverCallback and the
    Trainer's callback order, then loads both step dirs with the eval loader.
    """
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import recipe_common as rc

    common = lean_bench.common_components("ema_test")
    torch.manual_seed(0)
    model_config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    model = model_config.build()
    trainer = _Trainer(model, tmp_path / "run")
    ema = WeightEMACallback(decay=0.8, save_raw_weights=True)
    ckpt = CheckpointerCallback(save_interval=10**9, pre_train_checkpoint=False)
    saver = ConfigSaverCallback()
    trainer.add(checkpointer=ckpt, config_saver=saver, weight_ema=ema)
    saver._config = {"model": model_config.as_config_dict()}
    assert list(trainer.callbacks)[0] == "weight_ema"  # post_train before the save
    for cb in trainer.callbacks.values():
        cb.pre_train()
    for step in range(1, 6):
        _fake_step(model, step)
        trainer.global_step = step
        for cb in trainer.callbacks.values():
            cb.post_train_batch()
    raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
    averaged = ema.ema
    for cb in trainer.callbacks.values():
        cb.post_train()

    step_dir = tmp_path / "run" / "step5"
    assert (step_dir / "model_and_optim").is_dir() and (
        step_dir / "config.json"
    ).is_file()
    loaded = load_pretrain_checkpoint(step_dir).state_dict()
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    for name, value in loaded.items():
        expected = averaged[name] if name in trainable else raw[name]
        assert torch.equal(value, expected), name
    assert any(not torch.equal(averaged[n], raw[n]) for n in trainable)

    raw_dir = Path(ema.raw_dir(5))
    assert raw_dir == tmp_path / "run" / "raw" / "step5"
    assert json.loads((raw_dir / "config.json").read_text()) == saver.config
    loaded_raw = load_pretrain_checkpoint(raw_dir).state_dict()
    assert loaded_raw.keys() == raw.keys()
    assert all(torch.equal(loaded_raw[k], raw[k]) for k in raw)

    # The EMA is in the checkpoint's trainer state too (for a resumed run).
    state = torch.load(step_dir / "train" / "rank0.pt", weights_only=False)
    saved = state["callbacks"]["weight_ema"]
    assert saved["num_updates"] == ema.num_updates
    assert all(torch.equal(saved["ema"][n], averaged[n]) for n in averaged)


@pytest.fixture
def restore_matmul_precision() -> Any:
    """Undo the float32 matmul precision the recipe imports set."""
    precision = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(precision)


def test_state_round_trip(tmp_path: Path) -> None:
    """A resumed callback continues the saved EMA."""
    model = _model()
    trainer = _Trainer(model, tmp_path)
    cb = WeightEMACallback(decay=0.7)
    trainer.add(weight_ema=cb)
    cb.pre_train()
    for step in range(1, 4):
        _fake_step(model, step)
        trainer.global_step = step
        cb.post_train_batch()
    state = cb.state_dict()

    resumed = WeightEMACallback(decay=0.7)
    trainer2 = _Trainer(model, tmp_path)
    trainer2.add(weight_ema=resumed)
    resumed.load_state_dict(state)
    resumed.pre_train()
    assert resumed.num_updates == cb.num_updates
    for name, value in cb.ema.items():
        assert torch.equal(resumed.ema[name], value)
    _fake_step(model, 4)
    for c, t in ((cb, trainer), (resumed, trainer2)):
        t.global_step = 4
        c.post_train_batch()
    for name, value in cb.ema.items():
        assert torch.equal(resumed.ema[name], value)


def test_disabled_and_not_started_leave_weights(tmp_path: Path) -> None:
    """Disabled: no state, no swap. Never started: the final weights stay raw."""
    model = _model()
    before = _trainable(model)
    trainer = _Trainer(model, tmp_path)
    off = WeightEMACallback(enabled=False)
    late = WeightEMACallback(start_step=100)
    trainer.add(off=off, late=late)
    for cb in (off, late):
        cb.pre_train()
    trainer.global_step = 1
    for cb in (off, late):
        cb.post_train_batch()
        cb.post_train()
    assert off.state_dict() == {}
    assert all(torch.equal(v, before[k]) for k, v in _trainable(model).items())


def test_validation() -> None:
    """Bad settings fail at construction."""
    for kwargs in ({"decay": 1.0}, {"half_life_s": 0.0}, {"update_interval": 0}):
        with pytest.raises(ValueError):
            WeightEMACallback(**kwargs)  # type: ignore[arg-type]


def test_cli_adds_the_callback() -> None:
    """A dotlist override can add the callback to a trainer config."""
    from olmo_core.train import TrainerConfig

    config = TrainerConfig(save_folder="/tmp/x")
    merged = config.merge(
        [
            "callbacks.weight_ema={_CLASS_: "
            "olmoearth_pretrain.train.weight_ema.WeightEMACallback, "
            "half_life_s: 600}"
        ]
    )
    cb = merged.callbacks["weight_ema"]
    assert isinstance(cb, WeightEMACallback) and cb.half_life_s == 600
    assert WeightEMACallback.priority > CheckpointerCallback.priority
