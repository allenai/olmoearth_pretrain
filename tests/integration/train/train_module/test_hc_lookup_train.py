"""Train-module tests for the HC lookup path (round 4 arm HClookup).

Re-runs the arm HC train-module tests (``test_hcls_train.py``) on a model whose encoder
has the lookup path, with its zero-initialised output projections made non-zero.
"""

import pytest
import torch

from tests.integration.train.train_module import test_hcls_train as hc


@pytest.fixture(autouse=True)
def _lookup_model(monkeypatch: pytest.MonkeyPatch):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    plain_config = hc._model_config

    def model_config():
        config = plain_config()
        hcls = config.encoder_config.hcls_config
        hcls.lookup_every = 1
        hcls.lookup_attn_dim = 8
        hcls.lookup_num_heads = 2
        hcls.lookup_mlp_dim = 8
        return config

    plain_train_module = hc._train_module

    def train_module():
        tm = plain_train_module()
        enc = tm.model.encoder
        assert enc.hc_lookup is not None and len(enc.hc_lookup) == hc.DEPTH
        with torch.no_grad():
            for name, p in enc.named_parameters():
                if "hc_lookup" in name and (".proj." in name or ".fc2." in name):
                    p.normal_(std=0.3)
        return tm

    monkeypatch.setattr(hc, "_model_config", model_config)
    monkeypatch.setattr(hc, "_train_module", train_module)
    yield
    torch.set_float32_matmul_precision(previous)


def test_every_cell_is_valid() -> None:
    """Location grid = patch grid, all valid, finite."""
    hc.test_every_cell_is_valid()


@pytest.mark.parametrize("ps", [1, 2, 4, 8])
def test_hidden_inputs_do_not_leak(ps: int) -> None:
    """+100 on every hidden S2 value changes no encoder / decoder / student output."""
    hc.test_hidden_inputs_do_not_leak(ps)


def test_no_nan_and_gradients() -> None:
    """Finite loss and grads; every block of both stages and every lookup layer learn."""
    hc.test_no_nan_and_gradients_reach_every_block_of_both_stages()
    train_module = hc._train_module()
    torch.manual_seed(7)
    loss, *_ = train_module.model_forward(hc._batch(), hc.PS, train_module.token_exit_cfg)
    loss.backward()
    for name, p in train_module.model.encoder.named_parameters():
        if "hc_lookup" in name and "rope_mixed_freqs" not in name:
            assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_train_batch_runs() -> None:
    """A full train_batch gives finite metrics."""
    hc.test_train_batch_runs()
