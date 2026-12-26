"""Aux-head metrics on steps without labels (fast-recipe code review B5).

A step can carry no labels for a head (EuroCrops extra-row steps have no land-use or
climate layer, main-set steps no crop-type labels, fully masked rows): its ratio
metrics then log placeholders (``osmlu/skill`` 1, ``envctx/r2`` and the accuracies 0),
which bias averages over steps. Each head also logs a labelled-step flag and the
numerator and denominator sums of those ratios, so a window of steps aggregates as a
ratio of sums. The existing metrics keep their names and values.
"""

import copy
from pathlib import Path
from typing import Any

import pytest
import torch

from olmoearth_pretrain.train.lean.envctx import (
    ENVCTX_DIM,
    NUM_KOPPEN,
    envctx_losses,
    koppen_ce,
    koppen_ce_sums,
    masked_r2,
    masked_sse_sst,
)
from olmoearth_pretrain.train.lean.eucrop import eucrop_ce, eucrop_ce_sums
from tests.unit.train.test_lean import compact_dir  # noqa: F401  (fixture)
from tests.unit.train.test_lean_envctx import row_dir  # noqa: F401  (fixture)
from tests.unit.train.test_lean_eucrop import ec_dirs  # noqa: F401  (fixture)
from tests.unit.train.test_lean_heads_combined import (
    ALL_FLAGS,
    HEADS,
    combo_env,  # noqa: F401  (fixture)
    combo_module,
    first_batch,
    named_step,
    perturb,
    recipe_model,
)
from tests.unit.train.test_lean_osmlu import side_dir  # noqa: F401  (fixture)
from tests.unit.train.test_lean_pheno import EXACT as EXACT_FLAGS
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
)

# The metrics this change adds, per head.
ADDED = {
    "osmlu": ("osmlu/labelled", "osmlu/skill_num", "osmlu/skill_den"),
    "envctx": (
        "envctx/labelled",
        "envctx/sse",
        "envctx/sst",
        "envctx/koppen_correct",
        "envctx/koppen_count",
    ),
    "eucrop": (
        "eucrop/labelled",
        "eucrop/nll_fine",
        "eucrop/nll_coarse",
        "eucrop/hit_fine",
        "eucrop/hit_coarse",
        "eucrop/px_fine",
        "eucrop/px_coarse",
    ),
}


def test_sum_helpers_match_the_ratios() -> None:
    """The ratio functions are their sums' ratios, bitwise, and zero without labels."""
    gen = torch.Generator().manual_seed(0)
    pred = torch.randn(6, 5, generator=gen)
    target = torch.randn(6, 5, generator=gen)
    valid = torch.tensor([True, False, True, True, False, True])
    sse, sst = masked_sse_sst(pred, target, valid)
    assert torch.equal(masked_r2(pred, target, valid), 1.0 - sse / sst)
    none = torch.zeros(6, dtype=torch.bool)
    assert masked_r2(pred, target, none) == 0
    assert masked_sse_sst(pred, target, none) == (0, 0)
    logits = torch.randn(6, NUM_KOPPEN, generator=gen)
    cls = torch.tensor([1, 3, 0, 30, 7, 31])
    loss, acc, correct, count = koppen_ce_sums(logits, cls, valid)
    assert (loss, acc) == koppen_ce(logits, cls, valid)
    assert count == 2 and torch.equal(acc, correct / count)
    assert koppen_ce_sums(logits, cls, none)[2:] == (0, 0)
    shares = torch.rand(2, 3, 4, generator=gen) / 4
    shares[1] = 0
    logits = torch.randn(2, 3, 4, generator=gen)
    w = torch.rand(4, generator=gen) + 0.5
    loss, plain, acc, nll, hit, px = eucrop_ce_sums(logits, shares, w)
    assert (loss, plain, acc) == eucrop_ce(logits, shares, w)
    assert torch.equal(loss, nll / px) and torch.equal(acc, hit / px)
    assert eucrop_ce_sums(logits, torch.zeros_like(shares), w)[3:] == (0, 0, 0)


def test_window_aggregates_are_unbiased() -> None:
    """A labelled and an unlabelled step: the sums give the labelled step's r2.

    The step mean of the logged r2 is half of it (the unlabelled step logs 0).
    """
    gen = torch.Generator().manual_seed(1)
    out = torch.randn(4, ENVCTX_DIM + NUM_KOPPEN, generator=gen)
    target = out[:, :ENVCTX_DIM] + 0.3 * torch.randn(4, ENVCTX_DIM, generator=gen)
    kop = torch.tensor([2, 5, 9, 1])
    steps = [torch.ones(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool)]
    metrics = [envctx_losses(out, target, v, kop, v)[2] for v in steps]
    assert [float(m["envctx/labelled"]) for m in metrics] == [1.0, 0.0]
    r2 = float(metrics[0]["envctx/r2"])
    assert float(metrics[1]["envctx/r2"]) == 0.0
    pooled = 1 - sum(float(m["envctx/sse"]) for m in metrics) / sum(
        float(m["envctx/sst"]) for m in metrics
    )
    assert pooled == pytest.approx(r2, rel=1e-6)
    assert sum(float(m["envctx/r2"]) for m in metrics) / 2 == pytest.approx(r2 / 2)
    acc = sum(float(m["envctx/koppen_correct"]) for m in metrics) / sum(
        float(m["envctx/koppen_count"]) for m in metrics
    )
    assert acc == pytest.approx(float(metrics[0]["envctx/koppen_acc"]))


def test_heads_log_labelled_flags_and_sums(
    combo_env: pytest.MonkeyPatch,  # noqa: F811
    compact_dir: Path,  # noqa: F811
    side_dir: Path,  # noqa: F811
    row_dir: Path,  # noqa: F811
    ec_dirs: tuple[Path, Path],  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """Extra-rows step: land use and climate unlabelled; main-set step: crop type.

    On labelled steps each ratio metric is its sums' ratio; on unlabelled ones the
    sums are 0 (so they add nothing to a window) while the old metrics keep their
    placeholders.
    """
    ec, ec_side = ec_dirs
    dirs = (compact_dir, side_dir, row_dir, ec, ec_side)
    model = recipe_model()
    for seed, prefix in enumerate(HEADS.values()):
        perturb(getattr(model, prefix[:-1]), seed=5 + seed)
    module = combo_module(dirs, copy.deepcopy(model), **ALL_FLAGS)
    names = None
    for extra in (True, False):
        values, _ = named_step(module, first_batch(module._loader, extra))
        if names is None:
            names = list(values)
        assert list(values) == names
        for head, added in ADDED.items():
            for name in added:
                assert name in values, name
        v: dict[str, Any] = {k: float(x) for k, x in values.items()}
        assert v["osmlu/labelled"] == float(not extra)
        assert v["envctx/labelled"] == float(not extra)
        assert v["eucrop/labelled"] == float(extra)
        if extra:
            assert v["osmlu/skill"] == 1.0 and v["envctx/r2"] == 0.0
            for name in (*ADDED["osmlu"], *ADDED["envctx"]):
                assert v[name] == 0.0, name
            assert v["eucrop/acc_coarse"] == pytest.approx(
                v["eucrop/hit_coarse"] / v["eucrop/px_coarse"]
            )
            assert v["eucrop/loss_fine"] == pytest.approx(
                v["eucrop/nll_fine"] / v["eucrop/px_fine"]
            )
        else:
            assert v["osmlu/skill"] == pytest.approx(
                1 - v["osmlu/skill_num"] / v["osmlu/skill_den"], rel=1e-5
            )
            assert v["envctx/r2"] == pytest.approx(
                1 - v["envctx/sse"] / v["envctx/sst"], rel=1e-6
            )
            assert v["envctx/koppen_acc"] == pytest.approx(
                v["envctx/koppen_correct"] / v["envctx/koppen_count"]
            )
            for name in ADDED["eucrop"]:
                assert v[name] == 0.0, name
            assert v["eucrop/acc_fine"] == 0.0


def test_aux_term_registry(
    combo_env: pytest.MonkeyPatch,  # noqa: F811
    compact_dir: Path,  # noqa: F811
    side_dir: Path,  # noqa: F811
    row_dir: Path,  # noqa: F811
    ec_dirs: tuple[Path, Path],  # noqa: F811
) -> None:
    """One registry entry per enabled head, in loss order; the climate term runs first.

    (Code review S1.) The step loops over ``aux_terms``: with every head on, the
    metrics come in registry order, and the term calls in ``term_rank`` order.
    """
    ec, ec_side = ec_dirs
    dirs = (compact_dir, side_dir, row_dir, ec, ec_side)
    module = combo_module(dirs, recipe_model(), **ALL_FLAGS)
    assert [a.name for a in module.aux_terms] == ["pheno", "osmlu", "envctx", "eucrop"]
    assert [a.term_rank for a in module.aux_terms] == [1, 1, 0, 1]
    assert [a.targets is None for a in module.aux_terms] == [False, False, True, False]
    calls: list[str] = []
    for aux in module.aux_terms:
        term = aux.term

        def traced(*args: Any, _term: Any = term, _name: str = aux.name) -> Any:
            calls.append(_name)
            return _term(*args)

        aux.term = traced
    values, _ = named_step(module, first_batch(module._loader, False))
    assert calls == ["envctx", "pheno", "osmlu", "eucrop"]
    prefixes = [
        n.split("/")[0]
        for n in values
        if n.split("/")[0] in ADDED or n.startswith("pheno/")
    ]
    assert list(dict.fromkeys(prefixes)) == ["pheno", "osmlu", "envctx", "eucrop"]
    plain = combo_module(dirs, recipe_model(), **EXACT_FLAGS)
    assert plain.aux_terms == []
