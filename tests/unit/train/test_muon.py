"""Tests for MuonAdamW / MuonAdamWConfig (olmoearth_pretrain.train.muon)."""

import copy
import re
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed.checkpoint.state_dict as dist_cp_sd
from olmo_core.distributed.checkpoint import (
    load_model_and_optim_state,
    save_state_dict,
)
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.optim import AdamWConfig
from torch import nn

from olmoearth_pretrain.train import time_budget
from olmoearth_pretrain.train.muon import (
    MuonAdamW,
    MuonAdamWConfig,
    batched_newton_schulz,
)
from olmoearth_pretrain.train.time_budget import (
    TimeBudgetCosWithWarmup,
    TimeBudgetWSD,
)
from olmoearth_pretrain.train.train_module.latent_mim import LatentMIMTrainModule

from .test_skip_nonfinite_step import _CountHostSyncs

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
BLOCK_MATRIX = re.compile(
    r"^(encoder\.blocks|decoder\.blocks|encoder\.attention_pooler\.(read|self_attn)_blocks)"
    r"\.\d+\.(attn\.(q|k|v|proj)|mlp\.fc[12])\.weight$"
)


@pytest.fixture
def restore_matmul_precision() -> Any:
    """Undo the float32 matmul precision the recipe imports set."""
    precision = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(precision)


@pytest.fixture
def reset_progress() -> Any:
    """Leave the time-budget progress at 0 after the test."""
    yield
    time_budget._reset_state()


def _tiny_v13_model() -> nn.Module:
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import recipe_common as rc

    common = lean_bench.common_components("muon_test")
    torch.manual_seed(0)
    return rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192).build()


def _matrices(seed: int = 0) -> list[nn.Parameter]:
    """Square, wide and tall weights (two of each shape), plus odd sizes."""
    g = torch.Generator().manual_seed(seed)
    shapes = [(16, 16), (16, 16), (8, 32), (8, 32), (32, 8), (32, 8), (12, 20)]
    return [nn.Parameter(torch.randn(*s, generator=g) * 0.1) for s in shapes]


def _set_grads(params: list[torch.Tensor], step: int) -> None:
    g = torch.Generator().manual_seed(100 + step)
    for p in params:
        p.grad = torch.randn(p.shape, generator=g)


def test_v13_param_split(restore_matmul_precision: None) -> None:
    """Muon takes exactly the attention blocks' 2-D weights; AdamW every other parameter."""
    model = _tiny_v13_model()
    config = MuonAdamWConfig.from_adamw(
        AdamWConfig(lr=1e-4, weight_decay=0.02, fused=False)
    )
    optim = config.build(model)
    names = {id(p): n for n, p in model.named_parameters()}
    adamw, muon = optim.param_groups
    assert not adamw["use_muon"] and muon["use_muon"]
    muon_names = [names[id(p)] for p in muon["params"]]
    adamw_names = [names[id(p)] for p in adamw["params"]]
    assert muon_names and all(BLOCK_MATRIX.match(n) for n in muon_names)
    assert not any(BLOCK_MATRIX.match(n) for n in adamw_names)
    # Every trainable parameter in exactly one group, no frozen one in any.
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert sorted(muon_names + adamw_names) == sorted(trainable)
    # Each kind of block is covered (encoder, decoder, both pooler block lists).
    for prefix in (
        "encoder.blocks.",
        "decoder.blocks.",
        "encoder.attention_pooler.read_blocks.",
        "encoder.attention_pooler.self_attn_blocks.",
    ):
        assert any(n.startswith(prefix) for n in muon_names), prefix
    # What stays on AdamW: patch embeddings, norms, biases, heads, student, RoPE freqs.
    for pattern in (
        r"^encoder\.patch_embeddings\..*\.proj\.weight$",
        r"\.norm1\.weight$",
        r"\.attn\.q\.bias$",
        r"\.rope_mixed_freqs$",
        r"^supervision_head\.heads\..*\.weight$",
        r"^encoder\.attention_pooler\.student\..*\.weight$",
        r"^encoder\.attention_pooler\.learned_query$",
        r"^decoder\.to_output_embed\.weight$",
        r"^location_token_distillation_head\..*\.weight$",
    ):
        assert any(re.search(pattern, n) for n in adamw_names), pattern
    # Same LR and weight decay in both groups by default (Moonlight scaling).
    assert muon["lr"] == muon["initial_lr"] == adamw["lr"] == 1e-4
    assert muon["weight_decay"] == adamw["weight_decay"] == 0.02
    assert muon["adjust_lr_fn"] == "match_rms_adamw"


def test_muon_params_patterns(restore_matmul_precision: None) -> None:
    """muon_params restricts Muon to matching 2-D parameters; a dead pattern raises."""
    model = _tiny_v13_model()
    config = MuonAdamWConfig(muon_params=["encoder.blocks.*"])
    names = config.muon_param_names(model)
    assert names and all(n.startswith("encoder.blocks.") for n in names)
    assert all(dict(model.named_parameters())[n].ndim == 2 for n in names)
    with pytest.raises(OLMoConfigurationError):
        MuonAdamWConfig(muon_params=["nope.*"]).muon_param_names(model)


@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("adjust_lr_fn", ["match_rms_adamw", "original"])
def test_unbatched_is_torch_muon_and_adamw(nesterov: bool, adjust_lr_fn: str) -> None:
    """muon_batched=False is torch.optim.Muon bitwise; the AdamW group is torch AdamW."""
    mats = _matrices()
    bias = nn.Parameter(torch.randn(16))
    ref_mats = [nn.Parameter(p.detach().clone()) for p in mats]
    ref_bias = nn.Parameter(bias.detach().clone())
    optim = MuonAdamW(
        [{"params": [bias]}, {"params": mats, "use_muon": True}],
        lr=1e-3,
        weight_decay=0.02,
        muon_lr=0.02,
        muon_weight_decay=0.1,
        muon_nesterov=nesterov,
        muon_adjust_lr_fn=adjust_lr_fn,
        muon_batched=False,
    )
    ref_muon = torch.optim.Muon(
        ref_mats,
        lr=0.02,
        weight_decay=0.1,
        nesterov=nesterov,
        adjust_lr_fn=adjust_lr_fn,
    )
    ref_adamw = torch.optim.AdamW([ref_bias], lr=1e-3, weight_decay=0.02)
    for step in range(3):
        _set_grads(mats + [bias], step)
        _set_grads(ref_mats + [ref_bias], step)
        optim.step()
        ref_muon.step()
        ref_adamw.step()
    for p, r in zip(mats + [bias], ref_mats + [ref_bias]):
        assert torch.equal(p, r)
    for p, r in zip(mats, ref_mats):
        assert torch.equal(
            optim.state[p]["momentum_buffer"], ref_muon.state[r]["momentum_buffer"]
        )


@pytest.mark.parametrize("adjust_lr_fn", ["match_rms_adamw", "original"])
def test_batched_matches_torch_muon(adjust_lr_fn: str) -> None:
    """The batched Newton-Schulz path follows torch.optim.Muon to bf16 rounding."""
    mats = _matrices()
    start = [p.detach().clone() for p in mats]
    ref_mats = [nn.Parameter(p.detach().clone()) for p in mats]
    optim = MuonAdamW(
        [{"params": mats, "use_muon": True}],
        muon_lr=0.02,
        muon_weight_decay=0.1,
        muon_adjust_lr_fn=adjust_lr_fn,
    )
    ref = torch.optim.Muon(
        ref_mats, lr=0.02, weight_decay=0.1, adjust_lr_fn=adjust_lr_fn
    )
    for step in range(3):
        _set_grads(mats, step)
        _set_grads(ref_mats, step)
        optim.step()
        ref.step()
    for p, r, s in zip(mats, ref_mats, start):
        # The momentum is fp32 and identical; the bf16 updates agree to rounding.
        assert torch.equal(
            optim.state[p]["momentum_buffer"], ref.state[r]["momentum_buffer"]
        )
        delta, ref_delta = p - s, r - s
        assert (delta - ref_delta).norm() <= 2e-2 * ref_delta.norm()


def test_batched_newton_schulz_matches_torch() -> None:
    """Stack-wise Newton-Schulz equals torch's per-matrix one to bf16 rounding."""
    from torch.optim._muon import (
        DEFAULT_A,
        DEFAULT_B,
        DEFAULT_C,
        _zeropower_via_newtonschulz,
    )

    coefficients = (DEFAULT_A, DEFAULT_B, DEFAULT_C)
    x = torch.randn(4, 8, 24)
    out = batched_newton_schulz(x, coefficients, 5, 1e-7).float()
    for i in range(4):
        ref = _zeropower_via_newtonschulz(x[i], coefficients, 5, 1e-7).float()
        assert (out[i] - ref).norm() <= 1e-2 * ref.norm()
    # Roughly orthogonal rows: singular values in about [0.5, 1.5].
    singular = torch.linalg.svdvals(out)
    assert singular.min() > 0.4 and singular.max() < 1.6


def _train_module(model: nn.Module, optimizer: torch.optim.Optimizer) -> Any:
    """A train module with only the state that _backward and optim_step use."""
    tm = LatentMIMTrainModule.__new__(LatentMIMTrainModule)
    tm.model = model
    tm._params = list(model.parameters())
    tm.optimizer = optimizer
    tm.scheduler = None
    tm.max_grad_norm = 1.0
    tm._replicate_grad_sync = False
    tm._trainer = MagicMock()
    return tm


def _mlp_and_optim(fused: bool, batched: bool = True) -> tuple[nn.Module, MuonAdamW]:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 3))
    optim = MuonAdamW(
        [
            {"params": [model[0].bias, model[2].bias]},
            {"params": [model[0].weight, model[2].weight], "use_muon": True},
        ],
        lr=1e-2,
        weight_decay=0.02,
        fused=fused,
        muon_batched=batched,
    )
    return model, optim


def _optim_state(
    model: nn.Module, optim: MuonAdamW
) -> dict[tuple[int, str], torch.Tensor]:
    return {
        (i, k): v.clone()
        for i, p in enumerate(model.parameters())
        for k, v in optim.state[p].items()
        if isinstance(v, torch.Tensor)
    }


@pytest.mark.parametrize("bad_microbatch", [None, 0, 1])
def test_fused_muon_adamw_skips_without_host_sync(bad_microbatch: int | None) -> None:
    """With fused AdamW, a non-finite step is skipped on the device in both groups."""
    model, optim = _mlp_and_optim(fused=True)
    tm = _train_module(model, optim)
    # One good step first, so the skipped step has momentum to preserve.
    tm.zero_grads()
    tm._backward(model(torch.randn(5, 4)).square().mean(), 0)
    tm.optim_step()
    weights = [p.detach().clone() for p in model.parameters()]
    state = _optim_state(model, optim)
    momenta = [
        optim.state[p]["momentum_buffer"].clone()
        for p in optim.param_groups[1]["params"]
    ]

    tm.zero_grads()
    with _CountHostSyncs() as syncs:
        for microbatch_idx in range(2):
            loss = model(torch.randn(5, 4)).square().mean()
            if microbatch_idx == bad_microbatch:
                loss = loss + float("nan")
            tm._backward(loss, microbatch_idx)
        tm.optim_step()
    assert syncs.count == 0
    skipped = bad_microbatch is not None
    for p, before in zip(model.parameters(), weights):
        assert torch.equal(p, before) == skipped
    for p, before in zip(optim.param_groups[1]["params"], momenta):
        assert torch.equal(optim.state[p]["momentum_buffer"], before) == skipped
    if skipped:
        # AdamW moments and step counts too.
        after = _optim_state(model, optim)
        assert after.keys() == state.keys()
        assert all(torch.equal(after[k], state[k]) for k in state)


@pytest.mark.parametrize("batched", [True, False])
def test_found_inf_step_matches_plain_step(batched: bool) -> None:
    """On finite gradients the found_inf (device-skip) path updates like a plain step."""
    model, optim = _mlp_and_optim(fused=True, batched=batched)
    reference, reference_optim = _mlp_and_optim(fused=True, batched=batched)
    tm = _train_module(model, optim)
    for _ in range(3):
        x = torch.randn(5, 4)
        tm.zero_grads()
        tm._backward(model(x).square().mean(), 0)
        tm.optim_step()
        reference_optim.zero_grad(set_to_none=True)
        reference(x).square().mean().backward()
        nn.utils.clip_grad_norm_(reference.parameters(), tm.max_grad_norm)
        reference_optim.step()
    for p, r in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p, r, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("scheduler_cls", [TimeBudgetCosWithWarmup, TimeBudgetWSD])
def test_schedule_sets_each_groups_lr(
    scheduler_cls: type, reset_progress: None
) -> None:
    """The wall-clock schedulers drive both groups, each from its own initial LR."""
    model, _ = _mlp_and_optim(fused=False)
    config = MuonAdamWConfig(
        lr=1e-3, muon_lr=4e-3, muon_params=["0.weight", "2.weight"]
    )
    optim = config.build(model)
    assert [g["initial_lr"] for g in optim.param_groups] == [1e-3, 4e-3]
    tm = _train_module(model, optim)
    tm.scheduler = scheduler_cls(warmup=10)
    for step, progress in [(5, 0.0), (20, 0.5), (40, 0.9), (60, 1.0)]:
        tm._trainer.global_step = step
        time_budget._STATE["progress"] = progress
        tm.zero_grads()
        tm._backward(model(torch.randn(5, 4)).square().mean(), 0)
        tm.optim_step()
        lrs = [g["lr"] for g in optim.param_groups]
        expected = [tm.scheduler.get_lr(lr0, step, 0) for lr0 in (1e-3, 4e-3)]
        assert lrs == pytest.approx(expected)
        assert lrs[1] == pytest.approx(4 * lrs[0])
    recorded = {c.args[0] for c in tm._trainer.record_metric.call_args_list}
    assert {"LR (group 0)", "LR (group 1)"} <= recorded


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    """DCP save/load (flattened, as the train module saves) restores both groups exactly."""
    model, optim = _mlp_and_optim(fused=True)
    for _ in range(2):
        optim.zero_grad()
        model(torch.randn(5, 4)).square().mean().backward()
        optim.step()
    options = dist_cp_sd.StateDictOptions(
        flatten_optimizer_state_dict=True, cpu_offload=True
    )
    save_state_dict(
        str(tmp_path / "model_and_optim"),
        {
            "model": dist_cp_sd.get_model_state_dict(model, options=options),
            "optim": dist_cp_sd.get_optimizer_state_dict(model, optim, options=options),
        },
    )
    loaded, loaded_optim = _mlp_and_optim(fused=True)
    load_model_and_optim_state(
        str(tmp_path / "model_and_optim"),
        loaded,
        loaded_optim,
        flatten_optimizer_state=True,
    )
    for p, q in zip(model.parameters(), loaded.parameters()):
        assert torch.equal(p, q)
        assert optim.state[p].keys() == loaded_optim.state[q].keys()
        for key in optim.state[p]:
            assert torch.equal(optim.state[p][key], loaded_optim.state[q][key])
    assert [g["use_muon"] for g in loaded_optim.param_groups] == [False, True]
    # Training on from the loaded state matches training on from the original.
    x = torch.randn(5, 4)
    for m, o in ((model, optim), (loaded, loaded_optim)):
        o.zero_grad()
        m(x).square().mean().backward()
        o.step()
    for p, q in zip(model.parameters(), loaded.parameters()):
        assert torch.equal(p, q)


def test_init_optim_state_is_a_no_op() -> None:
    """DCP's state init (a zero-LR step on zero grads) leaves the weights alone."""
    model, optim = _mlp_and_optim(fused=True)
    weights = [p.detach().clone() for p in model.parameters()]
    dist_cp_sd.get_optimizer_state_dict(model, optim)
    assert all(torch.equal(p, w) for p, w in zip(model.parameters(), weights))
    assert all(p.grad is None for p in model.parameters())


def test_cli_class_swap(restore_matmul_precision: None) -> None:
    """A dotlist override swaps the optimizer and scheduler classes, keeping the fields."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import recipe_common as rc

    common = lean_bench.common_components("muon_cli_test")
    base = rc.V13Recipe("scripts/fast_recipe/v13_base.py").build_train_module_config(
        common
    )
    assert type(base.optim_config) is AdamWConfig
    merged = base.merge(
        [
            "optim_config._CLASS_=olmoearth_pretrain.train.muon.MuonAdamWConfig",
            "optim_config.muon_lr=0.0003",
            "scheduler._CLASS_=olmoearth_pretrain.train.time_budget.TimeBudgetWSD",
            "scheduler.decay_fraction=0.3",
        ]
    )
    assert isinstance(merged.optim_config, MuonAdamWConfig)
    assert merged.optim_config.muon_lr == 0.0003
    for field in ("lr", "betas", "eps", "weight_decay", "fused"):
        assert getattr(merged.optim_config, field) == getattr(base.optim_config, field)
    assert isinstance(merged.scheduler, TimeBudgetWSD)
    assert merged.scheduler.decay_fraction == 0.3
    assert merged.scheduler.warmup == base.scheduler.warmup


def test_recipe_switches(
    monkeypatch: pytest.MonkeyPatch, restore_matmul_precision: None
) -> None:
    """Off by default (same config objects); FR_* or the arguments turn options on."""
    sys.path.insert(0, str(FAST_RECIPE))
    import recipe_common as rc

    from olmoearth_pretrain.train.weight_ema import WeightEMACallback

    for name in ("FR_OPTIM", "FR_SCHEDULE", "FR_EMA", "FR_MUON_LR"):
        monkeypatch.delenv(name, raising=False)
    adamw = AdamWConfig(lr=2e-4, weight_decay=0.02, fused=True)
    assert rc.optim_config(adamw) is adamw
    assert rc.time_budget_scheduler(100, 0.1) == TimeBudgetCosWithWarmup(
        warmup=100, alpha_f=0.1
    )
    assert rc.weight_ema_callback() is None

    muon = rc.optim_config(adamw, "muon")
    assert isinstance(muon, MuonAdamWConfig) and muon.lr == 2e-4 and muon.fused
    wsd = rc.time_budget_scheduler(100, 0.1, "wsd", 0.25, "linear")
    assert wsd == TimeBudgetWSD(
        warmup=100, decay_fraction=0.25, decay_shape="linear", alpha_f=0.0
    )
    ema = rc.weight_ema_callback("0.9995")
    assert isinstance(ema, WeightEMACallback) and ema.decay == 0.9995
    assert ema.half_life_s is None and ema.save_raw_weights

    monkeypatch.setenv("FR_OPTIM", "muon")
    monkeypatch.setenv("FR_MUON_LR", "0.001")
    monkeypatch.setenv("FR_SCHEDULE", "wsd")
    monkeypatch.setenv("FR_EMA", "600s")
    muon = rc.optim_config(adamw)
    assert isinstance(muon, MuonAdamWConfig) and muon.muon_lr == 0.001
    assert isinstance(rc.time_budget_scheduler(100), TimeBudgetWSD)
    ema = rc.weight_ema_callback()
    assert ema is not None and ema.half_life_s == 600.0
    monkeypatch.setenv("FR_OPTIM", "adamw")
    assert rc.optim_config(copy.deepcopy(adamw)) == adamw


@pytest.mark.parametrize("skip", [False, True])
def test_compiled_bucket_update_matches_batched(skip: bool) -> None:
    """muon_compiled: the compiled per-bucket update follows the eager batched one.

    Momenta agree to float rounding and the bf16 Newton-Schulz updates to bf16 rounding,
    with a new LR every step (a device scalar: no recompile); a found_inf step leaves
    the compiled optimizer's weights and momenta bitwise unchanged.
    """
    torch._dynamo.reset()
    mats = _matrices()
    twins = [nn.Parameter(p.detach().clone()) for p in mats]
    start = [p.detach().clone() for p in mats]
    kwargs = {"muon_lr": 0.02, "muon_weight_decay": 0.1}
    eager = MuonAdamW([{"params": mats, "use_muon": True}], **kwargs)
    compiled = MuonAdamW(
        [{"params": twins, "use_muon": True}], muon_compiled=True, **kwargs
    )
    before_skip: list[torch.Tensor] = []
    for step in range(3):
        _set_grads(mats, step)
        _set_grads(twins, step)
        found_inf = torch.tensor(1.0 if (skip and step == 2) else 0.0)
        if skip and step == 2:
            before_skip = [q.detach().clone() for q in twins] + [
                compiled.state[q]["momentum_buffer"].clone() for q in twins
            ]
        for optim in (eager, compiled):
            optim.found_inf = found_inf
            for group in optim.param_groups:
                group["lr"] = 0.02 * (1.0 - 0.1 * step)
            optim.step()
    for p, q, s in zip(mats, twins, start):
        m_eager = eager.state[p]["momentum_buffer"]
        m_comp = compiled.state[q]["momentum_buffer"]
        assert torch.allclose(m_eager, m_comp, rtol=1e-5, atol=1e-6)
        delta, ref_delta = q - s, p - s
        assert (delta - ref_delta).norm() <= 3e-2 * ref_delta.norm()
    if skip:
        after = [q.detach() for q in twins] + [
            compiled.state[q]["momentum_buffer"] for q in twins
        ]
        assert all(torch.equal(a, b) for a, b in zip(after, before_skip))
