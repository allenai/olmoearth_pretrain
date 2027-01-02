"""``scripts/fast_recipe/refit_student.py``: label heads, the heads<r> student, the copy.

The heads modes read the trained ``LayerNorm -> Linear`` label heads from the checkpoint
and build a student whose first ``r`` rows span their class directions, then top PCs off
them; every mode writes the source's model state with only the student replaced.
"""

import copy
import sys
from pathlib import Path

import pytest
import torch
from olmo_core.distributed.checkpoint import (
    load_model_and_optim_state,
    save_state_dict,
)
from torch import nn

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
if str(FAST_RECIPE) not in sys.path:
    sys.path.insert(0, str(FAST_RECIPE))

import refit_student as rs  # noqa: E402

D = 160  # token width (more than the student's 128 outputs)
HEADS = {"eucrop_head": 12, "landuse_head": 5, "label_heads.tropics": 7}


def _linear_head_shapes(name: str, c: int, d: int = D) -> dict[str, tuple[int, ...]]:
    return {
        f"{name}.0.weight": (d,),
        f"{name}.0.bias": (d,),
        f"{name}.1.weight": (c, d),
        f"{name}.1.bias": (c,),
    }


def test_find_linear_heads() -> None:
    """LayerNorm(D) -> Linear(D, C) modules outside the encoder/decoder, nothing else."""
    shapes: dict[str, tuple[int, ...]] = {}
    for name, c in HEADS.items():
        shapes |= _linear_head_shapes(name, c)
    # Another such head on the tokens (not a lean label head): found too.
    shapes |= _linear_head_shapes("envctx_head", 48)
    # The same pattern inside the encoder, or over another width: not heads.
    shapes |= _linear_head_shapes("encoder.x", 3)
    shapes |= _linear_head_shapes("other", 2, D + 1)
    # The student (Linear -> LayerNorm) and a head with a hidden layer (not a label head).
    shapes |= {
        "encoder.attention_pooler.student.0.weight": (128, D),
        "encoder.attention_pooler.student.0.bias": (128,),
        "encoder.attention_pooler.student.1.weight": (128,),
        "encoder.attention_pooler.student.1.bias": (128,),
        "pheno_head.0.weight": (D,),
        "pheno_head.0.bias": (D,),
        "pheno_head.1.weight": (256, D),
        "pheno_head.1.bias": (256,),
        "pheno_head.3.weight": (4, 256),
        "pheno_head.3.bias": (4,),
    }
    assert rs.find_linear_heads(shapes, D) == {
        "eucrop_head": (12, D),
        "landuse_head": (5, D),
        "label_heads.tropics": (7, D),
        "envctx_head": (48, D),
    }


def test_find_linear_heads_refuses_a_hidden_label_head() -> None:
    """A label head that is not LayerNorm -> Linear is refused, not skipped."""
    shapes = _linear_head_shapes("landuse_head", 5)
    shapes |= {
        "eucrop_head.0.weight": (D,),
        "eucrop_head.0.bias": (D,),
        "eucrop_head.1.weight": (64, D),
        "eucrop_head.1.bias": (64,),
        "eucrop_head.3.weight": (12, 64),
        "eucrop_head.3.bias": (12,),
    }
    with pytest.raises(ValueError, match="'eucrop_head' is not LayerNorm"):
        rs.find_linear_heads(shapes, D)


def _heads_state(gen: torch.Generator) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, c in HEADS.items():
        # eucrop's weights 10x the others': the per-head scaling must absorb it.
        size = 10.0 if name == "eucrop_head" else 1.0
        state[f"{name}.0.weight"] = 1 + 0.3 * torch.randn(D, generator=gen)
        state[f"{name}.0.bias"] = 0.1 * torch.randn(D, generator=gen)
        state[f"{name}.1.weight"] = size * torch.randn(c, D, generator=gen)
        state[f"{name}.1.bias"] = torch.randn(c, generator=gen)
    return state


def test_heads_student() -> None:
    """heads<r>: r head directions (top right singular vectors), then PCs off them."""
    gen = torch.Generator().manual_seed(0)
    state = _heads_state(gen)
    modules = rs.build_head_modules(state, list(HEADS), torch.device("cpu"))
    # Anisotropic tokens with a non-zero mean.
    teacher = torch.randn(2000, D, generator=gen) * torch.linspace(0.1, 2.0, D) + 0.5
    student = nn.Sequential(nn.Linear(D, 128), nn.LayerNorm(128))
    current = student(teacher).detach()
    basis, sv, blocks, info = rs.head_basis(state, modules, teacher, "fro")
    assert len(sv) == sum(HEADS.values())
    for name, block in blocks.items():
        assert float(block.norm()) == pytest.approx(1.0)
        assert info[name]["block_scale"] == pytest.approx(1 / info[name]["fro_norm"])
    # Re-derived: rows of W diag(gamma) off the all-ones vector, unit norm per head.
    ones = torch.ones(D, dtype=torch.float64) / D**0.5
    ref = []
    for name in HEADS:
        m = state[f"{name}.1.weight"].double() * state[f"{name}.0.weight"].double()
        m = m - (m @ ones)[:, None] * ones[None]
        ref.append(m / m.norm())
    vh = torch.linalg.svd(torch.cat(ref), full_matrices=False).Vh
    t = teacher.double()
    centred = t - t.mean(0)
    for r in (8, 16):
        new, extra = rs.fit_heads(
            student, teacher, current, basis, sv, blocks, r, "rms"
        )
        w = new[0].weight.detach().double()
        assert torch.allclose(w @ w.T, torch.eye(128, dtype=torch.float64), atol=1e-5)
        u = w[:r]
        assert torch.allclose(u @ vh[:r].T @ vh[:r], u, atol=1e-5)
        assert float((u @ ones).abs().max()) < 1e-5
        # The other rows: the top PCs of the centred tokens projected off the r rows.
        off = torch.eye(D, dtype=torch.float64) - u.T @ u
        cov = off @ (centred.T @ centred / (len(t) - 1)) @ off
        ev, vec = torch.linalg.eigh(cov)
        top = vec[:, ev.argsort(descending=True)[: 128 - r]]
        assert torch.allclose(w[r:] @ top @ top.T, w[r:], atol=1e-4)
        # The bias centres the tokens; the LayerNorm has zero bias and one gain, which
        # matches the current student's output RMS.
        with torch.no_grad():
            at_mean = new[0](teacher.mean(0, keepdim=True))
            rms = float(new(teacher).pow(2).mean().sqrt())
        assert float(at_mean.abs().max()) < 1e-4
        assert torch.all(new[1].bias == 0)
        assert torch.all(new[1].weight == new[1].weight[0])
        assert rms == pytest.approx(float(current.pow(2).mean().sqrt()), rel=1e-4)
        assert extra["heads_r"] == r and extra["heads_rank"] == len(sv)
    with pytest.raises(ValueError, match="span 24 directions"):
        rs.fit_heads(student, teacher, current, basis, sv, blocks, 25, "rms")
    # heads<r>m: the same directions, each head row scaled so its output std equals the
    # mean std of the PC rows' outputs (the PC rows unchanged up to the common gain).
    plain, _ = rs.fit_heads(student, teacher, current, basis, sv, blocks, 8, "rms")
    matched, extra_m = rs.fit_heads(
        student, teacher, current, basis, sv, blocks, 8, "rms", match_scale=True
    )
    wp = plain[0].weight.detach().double()
    wm = matched[0].weight.detach().double()
    cov_t = centred.T @ centred / (len(t) - 1)
    row_std = ((wm @ cov_t) * wm).sum(1).sqrt()
    assert torch.allclose(row_std[:8], row_std[8:].mean().expand(8), rtol=1e-4)
    # Same directions as the plain mode's rows; the PC rows are identical.
    unit = wm[:8] / wm[:8].norm(dim=1, keepdim=True)
    assert torch.allclose(unit, wp[:8], atol=1e-5)
    assert torch.allclose(wm[8:], wp[8:], atol=1e-6)
    assert (
        extra_m["heads_match_scale"] is not None
        and len(extra_m["heads_match_scale"]) == 8
    )
    # logit_std: each block scaled by 1 / its logits' std (RMS over classes).
    _, _, blocks_l, info_l = rs.head_basis(state, modules, teacher, "logit_std")
    for name, module in modules.items():
        with torch.no_grad():
            std = float(module(teacher).double().std(0).pow(2).mean().sqrt())
        assert info_l[name]["block_scale"] == pytest.approx(1 / std)


class _Pooler(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.student = nn.Sequential(nn.Linear(D, 128), nn.LayerNorm(128))


class _Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention_pooler = _Pooler()
        self.proj = nn.Linear(4, 4)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _Encoder()


def test_write_checkpoint_copies_the_source(tmp_path: Path) -> None:
    """The written checkpoint: the source's tensors, only the student's replaced."""
    torch.manual_seed(0)
    model = _Model()
    # The source also holds a training-only head the module's model lacks.
    source = {k: v.clone() for k, v in model.state_dict().items()}
    source |= {
        k: torch.randn(s) for k, s in _linear_head_shapes("eucrop_head", 3).items()
    }
    src_step = tmp_path / "src" / "step5"
    save_state_dict(str(src_step / "model_and_optim"), {"model": source})
    (src_step / "config.json").write_text("{}")
    state = rs.read_model_state(src_step / "model_and_optim")
    assert set(state) == set(source)
    assert all(torch.equal(state[k], v) for k, v in source.items())
    new = copy.deepcopy(model.encoder.attention_pooler.student)
    with torch.no_grad():
        new[0].weight.mul_(2)
    dst = tmp_path / "out" / "pca" / "step5"
    rs.write_checkpoint(state, model, new, src_step, dst, {"mode": "pca"})
    back = rs.read_model_state(dst / "model_and_optim")
    assert set(back) == set(source)
    changed = {k for k, v in source.items() if not torch.equal(back[k], v)}
    assert changed == {rs.STUDENT_PREFIX + "0.weight"}
    assert sorted(p.name for p in dst.iterdir()) == [
        "config.json",
        "model_and_optim",
        "refit.json",
    ]
    # The eval's load, into a model without the head, reads the new student.
    fresh = _Model()
    load_model_and_optim_state(str(dst / "model_and_optim"), fresh)
    assert torch.equal(fresh.encoder.attention_pooler.student[0].weight, new[0].weight)
    with pytest.raises(FileExistsError):
        rs.write_checkpoint(state, model, new, src_step, dst, {})
