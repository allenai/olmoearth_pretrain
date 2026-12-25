"""Refit the detached 128-d student on the final teacher's eval-geometry tokens (eval-only).

    python scripts/fast_recipe/refit_student.py CKPT_DIR STEP MODULE --out OUT_ROOT
        [--modes identity,pca,v13,v13_masked,scale0.5,scale0.7] [--n-windows 8000]
        [--patch-sizes 1,2,4] [--pixels-per-window 16] [--epochs 12] [--lr 1e-3]

Research note: ``/weka/dfive-default/josiah/fast_recipe/research/innovation_round1.md`` #2.
30 of the 32 final-eval configs read ``encoder.attention_pooler.student`` (``Linear(384 ->
128) + LayerNorm``; its first 64 dims are the Matryoshka prefix). Training fits it online
on the masked encoder's location tokens while the teacher keeps moving; at eval the encoder
sees every (month x sensor) token of a 16x16 window. This script refits only the student,
after training, on the frozen final model's location tokens from unmasked, eval-geometry
windows of the pretraining data, and writes one checkpoint per mode that is a copy of the
source with only ``encoder.attention_pooler.student.*`` replaced, so
``launch_final_evals.sh`` scores it with the stock module, unchanged.

Data: ``--n-windows`` random rows of the compact crop set (``--compact-dir``, default
``fr_c32``, the lean pretraining set; never eval data), each a uniform 16x16 crop of its
stored 32x32 crop with 12 timesteps, Sentinel-2 + Sentinel-1 + Landsat, read and normalized
exactly as the lean loader and :class:`~olmoearth_pretrain.train.lean.gpu_batch.GpuBatchAssembler`
do. Each window is encoded once per patch size (``--patch-sizes``; per-pixel location queries
at patch sizes > 1, as the eval configs), in eval mode, under bf16 autocast and no grad (as
``evals/embeddings.get_embeddings``); ``--pixels-per-window`` random cells of the 16x16
location-token grid are kept per window and patch size.

Modes (each writes ``OUT_ROOT/<mode>/step<STEP>/``):

* ``identity``: the student unchanged (the paired baseline: same load path, same eval job
  layout);
* ``pca``: ``student.0`` = the top-128 principal directions of the (centred) teacher
  tokens, so its first 64 dims are the top-64; ``student.1`` = LayerNorm with a scalar gain
  ``c`` and zero bias, ``c`` set so the output RMS over all dims matches the current
  student's on the same tokens (``pca_rms``); ``--pca-gain-mode clip`` instead matches the
  current student's int8 clip fraction (``pca_clip``);
* ``v13``: the training loss (``LocationTokenDistillationHead``: per prefix, cosine through
  its back-projection + Gram MSE), AdamW ``--lr``, ``--epochs`` epochs over the unmasked
  tokens, from the current student and back-projections;
* ``v13_masked``: the same on tokens of the same windows under the training masks
  (``GpuBatchAssembler.token_masks`` with the module's masking ratios), so the only
  difference from ``v13`` is the encoder's input visibility;
* ``scale<x>``: the current student's LayerNorm weight and bias times ``x`` (scale-only
  control: the int8 round trip clips above |x| = 0.99 and the dense PASTIS probe has no
  input norm).

The checkpoint is a distributed checkpoint written with olmo-core's
``save_model_and_optim_state`` (model only), loaded by the eval job exactly as the source
(``load_model_and_optim_state``), plus the source's ``config.json`` (for
``checkpoint_sweep_evals``' config guard) and ``refit.json`` (settings, statistics, timings).
Runs on one GPU in a few minutes; on CPU only with tiny settings (a smoke test).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from olmo_core.distributed.checkpoint import (
    load_model_and_optim_state,
    save_model_and_optim_state,
)

from olmoearth_pretrain.data.lean_loader import CompactSource, LeanDataLoader
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.internal.all_evals import load_user_module
from olmoearth_pretrain.internal.checkpoint_sweep_evals import (
    check_content_query_config,
)
from olmoearth_pretrain.train.lean.gpu_batch import GpuBatchAssembler, build_layouts

logger = logging.getLogger("refit_student")

COMPACT_DIR = "/weka/dfive-default/josiah/fast_recipe/datasets/fr_c32"
# The eval configs' inputs (year-aligned: S1 + S2 + Landsat), plus one decode-only map so
# GpuBatchAssembler accepts the layouts (it is never encoded).
ENCODED = ["sentinel2_l2a", "sentinel1", "landsat"]
DECODE_ONLY = "worldcover"
WINDOW_PX = 16
TIMESTEPS = 12
STUDENT_PREFIX = "encoder.attention_pooler.student."
INT8_CLIP = (127 / 127.5) ** 2  # |x| above this saturates the eval's power int8 scheme
ENC = MaskValue.ONLINE_ENCODER.value
MIS = MaskValue.MISSING.value


# ----------------------------------------------------------------------------- model


def build_and_load(
    module: str, step_dir: Path
) -> tuple[Any, Any, Any, torch.nn.Module]:
    """The module's model (as checkpoint_sweep_evals builds it) with the step's weights."""
    mod = load_user_module(module)
    common = mod.build_common_components(
        module, "evaluate", "refit_student", "local", []
    )
    model = mod.build_model_config(common).build()
    check_content_query_config(str(step_dir), model)
    load_model_and_optim_state(str(step_dir / "model_and_optim"), model)
    return mod, common, mod.build_dataloader_config(common), model


def config_diffs(step_dir: Path, model_config: dict) -> list[str]:
    """Fields of the step's config.json ``model`` block that differ from the module's."""

    def walk(a: Any, b: Any, path: str, out: list[str]) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted((set(a) | set(b)) - {"_CLASS_"}):
                walk(a.get(k, "<absent>"), b.get(k, "<absent>"), f"{path}.{k}", out)
        elif a != b:
            out.append(f"{path}: checkpoint={str(a)[:80]} module={str(b)[:80]}")

    path = step_dir / "config.json"
    if not path.exists():
        return []
    out: list[str] = []
    walk(json.loads(path.read_text())["model"], model_config, "model", out)
    return out


# ----------------------------------------------------------------------------- data


def read_windows(
    compact_dir: str,
    tokenization_config: Any,
    masking_config: Any,
    n_windows: int,
    seed: int,
    device: torch.device,
    io_threads: int,
) -> tuple[
    dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, GpuBatchAssembler
]:
    """Normalized 16x16 x 12-timestep windows of random rows of the compact set.

    Returns the per-modality data ``[N, 16, 16, 12, C]`` (MISSING_VALUE where missing) and
    token validity ``[N, T_m]`` (on ``device``), the timestamps ``[N, 12, 3]``, and the
    assembler (for the training masks).
    """
    modalities = [*ENCODED, DECODE_ONLY]
    src = CompactSource(compact_dir, modalities)
    src.prepare()
    rng = np.random.default_rng(seed)
    # Oversample, then keep the first n_windows windows with an encodable timestep (a row
    # whose masked modalities hold no data at all is missing everywhere).
    draw = min(len(src), int(n_windows * 1.1) + 16)
    rows = np.sort(rng.choice(len(src), size=draw, replace=False))
    bucket = SimpleNamespace(timesteps=TIMESTEPS, pixels=WINDOW_PX)
    # LeanDataLoader.plan only reads its source: the crop and timestep-window rules of
    # training (here a 16 px crop inside the stored 32 px crop, the whole 12-slot timeline).
    plan = LeanDataLoader.plan(
        SimpleNamespace(source_of=lambda _: src),  # type: ignore[arg-type]
        bucket,  # type: ignore[arg-type]
        rows,
        rng,
    )
    mt_encoded = [src.multitemporal.index(m) for m in ENCODED]
    keep = np.flatnonzero(plan["valid_mt"][:, mt_encoded].any(axis=(1, 2)))[:n_windows]
    if len(keep) < n_windows:
        raise ValueError(f"only {len(keep)} of {draw} windows have encodable data")
    n_data = int(plan["valid_mt"][:, mt_encoded].any(axis=(1, 2)).sum())
    logger.info(
        f"windows: the first {n_windows} of {n_data} drawn rows with encodable data "
        f"({draw - n_data} of {draw} drawn rows have none)"
    )
    rows = rows[keep]
    plan = {k: v[keep] for k, v in plan.items()}
    stored = src.sample_indices[rows]
    raw = {}
    for name in modalities:
        _, s, t_stored, c = src.row_shape(name)
        raw[name] = np.zeros(
            (n_windows, WINDOW_PX, s, t_stored, c),
            dtype=np.dtype(src.storage_dtype[name]),
        )
    mt_index = {m: i for i, m in enumerate(src.multitemporal)}
    st_index = {m: i for i, m in enumerate(src.static)}

    def fill(i: int) -> None:
        for name in modalities:
            if name in mt_index:
                present = plan["mt_present"][i, mt_index[name]]
            else:
                present = plan["present"][i, st_index[name]]
            if present:
                src.read_lines(
                    name, int(stored[i]), int(plan["start_h"][i]), raw[name][i]
                )

    t0 = time.time()
    with ThreadPoolExecutor(io_threads) as pool:
        list(pool.map(fill, range(n_windows)))
    nbytes = sum(a.nbytes for a in raw.values())
    logger.info(
        f"read {n_windows} windows ({nbytes / 2**30:.2f} GiB) in {time.time() - t0:.1f}s"
    )
    src.close()

    layouts = build_layouts(
        modalities,
        src.multitemporal,
        [DECODE_ONLY],
        tokenization_config,
        src.unsigned16,
    )
    strategy = masking_config.build()
    assembler = GpuBatchAssembler(
        layouts,
        encode_ratio=strategy.encode_ratio,
        decode_ratio=strategy.decode_ratio,
        random_ratio=strategy.random_ratio,
    ).to(device)
    # Assemble in chunks (float32 windows: ~1.3 MB each).
    data: dict[str, list[torch.Tensor]] = {m: [] for m in modalities}
    valid: dict[str, list[torch.Tensor]] = {m: [] for m in modalities}
    chunk = 512
    for a in range(0, n_windows, chunk):
        b = min(a + chunk, n_windows)
        torch_raw = {}
        for name in modalities:
            arr = raw[name][a:b]
            if src.storage_dtype[name] == "uint16":
                arr = arr.view(np.int16)
            torch_raw[name] = torch.from_numpy(np.ascontiguousarray(arr)).to(device)
        d, v = assembler.assemble(
            torch_raw,
            torch.from_numpy(plan["start_w"][a:b].astype(np.int64)).to(device),
            torch.from_numpy(plan["slots"][a:b]).to(device),
            torch.from_numpy(plan["valid_mt"][a:b]).to(device),
            torch.from_numpy(plan["present"][a:b]).to(device),
            WINDOW_PX,
        )
        for name in modalities:
            data[name].append(d[name])
            valid[name].append(v[name])
    data_t = {m: torch.cat(x) for m, x in data.items()}
    valid_t = {m: torch.cat(x) for m, x in valid.items()}
    timestamps = torch.from_numpy(plan["timestamps"]).to(device)
    return data_t, valid_t, timestamps, assembler


def pixel_masks(token: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Token masks ``[B, g, g, T, nb]`` -> pixel masks ``[B, g*p, g*p, T, nb]``."""
    b, g, _, t, nb = token.shape
    return (
        token[:, :, None, :, None]
        .expand(b, g, patch_size, g, patch_size, t, nb)
        .reshape(b, g * patch_size, g * patch_size, t, nb)
    )


def unmasked_masks(
    valid: dict[str, torch.Tensor], layouts: dict[str, Any]
) -> dict[str, torch.Tensor]:
    """Eval-style masks: every valid token ONLINE_ENCODER, the rest MISSING."""
    out = {}
    for name in ENCODED:
        v = valid[name]  # [B, T]
        token = torch.where(v, ENC, MIS).to(torch.uint8)
        b, t = v.shape
        out[name] = token[:, None, None, :, None].expand(
            b, WINDOW_PX, WINDOW_PX, t, layouts[name].num_bandsets
        )
    return out


@torch.no_grad()
def encode_tokens(
    encoder: torch.nn.Module,
    data: dict[str, torch.Tensor],
    valid: dict[str, torch.Tensor],
    timestamps: torch.Tensor,
    assembler: GpuBatchAssembler,
    patch_sizes: list[int],
    pixels_per_window: int,
    masked: bool,
    seed: int,
    batch_sizes: dict[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Teacher location tokens, the current student's outputs, and their window index.

    Returns ``[N * len(patch_sizes) * K, 384]`` teacher tokens (float32), the matching
    ``[.., 128]`` student outputs computed inside the encoder (bf16 autocast, as at eval),
    and each token's window index. With ``masked``, each patch size's windows get
    independent training masks (``token_masks`` at that patch size's grid).
    """
    layouts = {m.name: m for m in assembler.layouts}
    n = timestamps.shape[0]
    device = timestamps.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    teacher, student, window = [], [], []
    for ps in patch_sizes:
        grid = WINDOW_PX // ps
        bs = batch_sizes.get(ps, 64)
        t0 = time.time()
        if masked:
            torch.manual_seed(seed + 1000 * ps)  # token_masks draws from the global RNG
        for a in range(0, n, bs):
            b = min(a + bs, n)
            v = {m: x[a:b] for m, x in valid.items()}
            if masked:
                tok = assembler.token_masks(v, grid, TIMESTEPS)
                masks = {m: pixel_masks(tok[m], ps) for m in ENCODED}
            else:
                masks = unmasked_masks(v, layouts)
            fields: dict[str, torch.Tensor] = {"timestamps": timestamps[a:b]}
            for m in ENCODED:
                fields[m] = data[m][a:b]
                fields[MaskedOlmoEarthSample.get_masked_modality_name(m)] = masks[m]
            sample = MaskedOlmoEarthSample(**fields)
            fast_pass = not any(bool((masks[m] != ENC).any()) for m in ENCODED)
            kwargs = {"location_query_patch_size": 1} if ps > 1 else {}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = encoder(sample, patch_size=ps, fast_pass=fast_pass, **kwargs)
            loc = out["location_tokens"]  # [B, 16, 16, D]
            stu = out["student_location_tokens"]
            if loc.shape[1:3] != (WINDOW_PX, WINDOW_PX):
                raise RuntimeError(f"location grid {tuple(loc.shape)} at ps{ps}")
            cells = WINDOW_PX * WINDOW_PX
            pick = torch.stack(
                [
                    torch.randperm(cells, generator=gen)[:pixels_per_window]
                    for _ in range(b - a)
                ]
            ).to(device)  # [B, K]
            rows = torch.arange(b - a, device=device)[:, None].expand_as(pick)
            teacher.append(
                loc.flatten(1, 2)[rows, pick].float().reshape(-1, loc.shape[-1])
            )
            student.append(
                stu.flatten(1, 2)[rows, pick].float().reshape(-1, stu.shape[-1])
            )
            window.append(
                (torch.arange(a, b, device=device)[:, None].expand_as(pick)).reshape(-1)
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        logger.info(
            f"{'masked' if masked else 'unmasked'} ps{ps}: {n} windows in "
            f"{time.time() - t0:.1f}s"
        )
    return torch.cat(teacher), torch.cat(student), torch.cat(window)


# ----------------------------------------------------------------------------- fits


def student_stats(
    student: torch.nn.Module,
    head: torch.nn.Module | None,
    teacher_tr: torch.Tensor,
    teacher_va: torch.Tensor,
    prefixes: list[int],
    seed: int,
) -> dict[str, float]:
    """Held-out statistics of a student on teacher tokens.

    Output RMS and int8 clip fraction per prefix; Gram MSE vs the teacher (cosine
    matrices of a fixed random 2048-token subset); R^2 of a least-squares linear map from
    the prefix back to the teacher (fit on ``teacher_tr``); the v1.3 loss terms with
    ``head`` (its own back-projections) if given.
    """
    out: dict[str, float] = {}
    with torch.no_grad():
        s_tr = student(teacher_tr)
        s_va = student(teacher_va)
        g = torch.Generator(device="cpu").manual_seed(seed)
        idx = torch.randperm(len(teacher_va), generator=g)[:2048].to(teacher_va.device)
        tn = F.normalize(teacher_va[idx], dim=-1)
        tg = tn @ tn.T
        mu = teacher_tr.mean(0)
        tss = ((teacher_va - mu) ** 2).sum()
        for d in prefixes:
            p_va = s_va[:, :d]
            out[f"rms_d{d}"] = float(p_va.pow(2).mean().sqrt())
            out[f"clip_frac_d{d}"] = float((p_va.abs() > INT8_CLIP).float().mean())
            pn = F.normalize(p_va[idx], dim=-1)
            out[f"gram_mse_d{d}"] = float(F.mse_loss(pn @ pn.T, tg))
            x_tr = torch.cat([s_tr[:, :d], torch.ones_like(s_tr[:, :1])], 1).double()
            x_va = torch.cat([p_va, torch.ones_like(p_va[:, :1])], 1).double()
            sol = torch.linalg.lstsq(x_tr.cpu(), teacher_tr.double().cpu()).solution
            pred = (x_va.cpu() @ sol).to(teacher_va.device)
            out[f"lin_r2_d{d}"] = float(1 - ((teacher_va - pred) ** 2).sum() / tss)
        if head is not None:
            total, metrics = head(teacher_va[None], s_va[None])
            out["v13_loss"] = float(total)
            for k, v in metrics.items():
                out[k.replace("student/", "v13_")] = float(v)
    return out


def fit_pca(
    student: torch.nn.Module,
    teacher: torch.Tensor,
    current_out: torch.Tensor,
    gain_mode: str,
) -> tuple[torch.nn.Module, dict[str, float]]:
    """Top-128 principal directions + LayerNorm with a scalar gain (see the module doc)."""
    t = teacher.double()
    mu = t.mean(0)
    cov = (t - mu).T @ (t - mu) / (len(t) - 1)
    ev, vec = torch.linalg.eigh(cov)
    order = ev.argsort(descending=True)
    ev, vec = ev[order], vec[:, order]
    dim = student[0].out_features
    u = vec[:, :dim]  # [D, 128]
    new = copy.deepcopy(student)
    with torch.no_grad():
        new[0].weight.copy_(u.T.float())
        new[0].bias.copy_((-(u.T @ mu)).float())
        new[1].weight.fill_(1.0)
        new[1].bias.zero_()
        unit = new(teacher)
        if gain_mode == "rms":
            gain = float(current_out.pow(2).mean().sqrt() / unit.pow(2).mean().sqrt())
        elif gain_mode == "clip":
            target = float((current_out.abs() > INT8_CLIP).float().mean())
            # The clip fraction falls as the gain falls: bisect on log(gain).
            lo, hi = 1e-3, 10.0
            for _ in range(60):
                mid = math.sqrt(lo * hi)
                frac = float((unit.abs() * mid > INT8_CLIP).float().mean())
                lo, hi = (mid, hi) if frac < target else (lo, mid)
            gain = math.sqrt(lo * hi)
        else:
            raise ValueError(f"unknown pca gain mode {gain_mode!r}")
        new[1].weight.fill_(gain)
    info = {
        "pca_gain": gain,
        "pca_var_frac_128": float(ev[:dim].sum() / ev.sum()),
        "pca_var_frac_64": float(ev[:64].sum() / ev.sum()),
        "pca_ev1_over_mean128": float(ev[0] / ev[:dim].mean()),
    }
    return new, info


def fit_v13(
    student: torch.nn.Module,
    head: torch.nn.Module,
    teacher: torch.Tensor,
    epochs: int,
    lr: float,
    batch: int,
    seed: int,
) -> tuple[torch.nn.Module, torch.nn.Module, dict[str, Any]]:
    """The training loss (LocationTokenDistillationHead) on frozen teacher tokens."""
    torch.manual_seed(seed)
    s = copy.deepcopy(student).float().train()
    h = copy.deepcopy(head).float().train()
    for p in [*s.parameters(), *h.parameters()]:
        p.requires_grad_(True)
    params = [*s.parameters(), *h.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    n = len(teacher)
    steps_per_epoch = max(n // batch, 1)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, total_steps=total, pct_start=0.05
    )
    curve = []
    for ep in range(epochs):
        perm = torch.randperm(n, device=teacher.device)
        acc = 0.0
        for i in range(steps_per_epoch):
            t = teacher[perm[i * batch : (i + 1) * batch]]
            loss, _ = h(t[None], s(t)[None])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            acc += float(loss.detach())
        curve.append(acc / steps_per_epoch)
        logger.info(f"  v13 epoch {ep}: train loss {curve[-1]:.5f}")
    return s.eval(), h.eval(), {"train_curve": curve, "steps": total}


# ----------------------------------------------------------------------------- output


def write_checkpoint(
    model: torch.nn.Module,
    student: torch.nn.Module,
    src_step: Path,
    dst_step: Path,
    info: dict[str, Any],
) -> None:
    """A copy of the source model with only the student's weights replaced (DCP)."""
    if dst_step.exists():
        raise FileExistsError(f"{dst_step} exists; remove it first")
    out = copy.deepcopy(model).cpu()
    sd = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    with torch.no_grad():
        for k, v in sd.items():
            out.get_parameter(STUDENT_PREFIX + k).copy_(v)
    tmp = dst_step.parent / f".{dst_step.name}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    save_model_and_optim_state(str(tmp / "model_and_optim"), out)
    for name in ("config.json", ".metadata.json"):
        if (src_step / name).exists():
            shutil.copy2(src_step / name, tmp / name)
    # Round trip: every tensor of the written checkpoint equals ``out``'s.
    check = copy.deepcopy(out)
    for p in check.parameters():
        p.data.zero_()
    load_model_and_optim_state(str(tmp / "model_and_optim"), check)
    ref = out.state_dict()
    bad = [k for k, v in check.state_dict().items() if not torch.equal(v, ref[k])]
    if bad:
        raise RuntimeError(f"round trip mismatch in {len(bad)} tensors: {bad[:5]}")
    (tmp / "refit.json").write_text(json.dumps(info, indent=1, default=float))
    tmp.rename(dst_step)
    logger.info(f"wrote {dst_step}")


def git_commit() -> str:
    """HEAD of the checkout this runs from."""
    try:
        return subprocess.check_output(
            ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> int:
    """Extract tokens, fit every requested mode, write one checkpoint per mode."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("ckpt_dir", type=Path)
    p.add_argument("step", type=int)
    p.add_argument("module")
    p.add_argument("--out", type=Path, required=True, help="OUT_ROOT/<mode>/step<STEP>")
    p.add_argument("--modes", default="identity,pca,v13,v13_masked,scale0.5,scale0.7")
    p.add_argument("--n-windows", type=int, default=8000)
    p.add_argument("--patch-sizes", default="1,2,4")
    p.add_argument("--pixels-per-window", type=int, default=16)
    p.add_argument("--holdout", type=float, default=0.05, help="windows held out")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=4096, help="tokens per v13 step")
    p.add_argument("--pca-gain-mode", default="rms", choices=["rms", "clip"])
    p.add_argument("--compact-dir", default=COMPACT_DIR)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--io-threads", type=int, default=64)
    p.add_argument("--encode-batch", default="1:32,2:64,4:64", help="ps:batch,...")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save-tokens", type=Path, default=None, help="also save tokens")
    a = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    t_start = time.time()
    timings: dict[str, float] = {}
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ("identity", "pca", "pca_clip", "v13", "v13_masked") and not (
            m.startswith("scale") and float(m[5:]) > 0
        ):
            raise ValueError(f"unknown mode {m!r}")
    patch_sizes = [int(x) for x in a.patch_sizes.split(",")]
    batch_sizes = {
        int(k): int(v) for k, v in (kv.split(":") for kv in a.encode_batch.split(","))
    }
    src_step = a.ckpt_dir / f"step{a.step}"
    for m in modes:
        if (a.out / m / f"step{a.step}").exists():
            raise FileExistsError(f"{a.out / m / f'step{a.step}'} exists")
    device = torch.device(a.device)

    mod, common, dl_config, model = build_and_load(a.module, src_step)
    diffs = config_diffs(src_step, mod.build_model_config(common).as_config_dict())
    for d in diffs:
        logger.info(f"config diff (checkpoint vs module): {d}")
    if any(
        d.startswith("model.encoder_config") and "content_query" not in d for d in diffs
    ):
        raise ValueError("encoder config differs between the checkpoint and the module")
    model = model.to(device).eval()
    pooler = model.encoder.attention_pooler
    student0 = pooler.student
    head0 = model.location_token_distillation_head
    prefixes = sorted(pooler.student_dims, reverse=True)
    timings["load_s"] = time.time() - t_start

    t0 = time.time()
    data, valid, timestamps, assembler = read_windows(
        a.compact_dir,
        dl_config.tokenization_config,
        dl_config.masking_config,
        a.n_windows,
        a.seed,
        device,
        a.io_threads,
    )
    timings["read_s"] = time.time() - t0
    n_hold = max(1, int(round(a.n_windows * a.holdout)))

    t0 = time.time()
    tok, cur, win = encode_tokens(
        model.encoder,
        data,
        valid,
        timestamps,
        assembler,
        patch_sizes,
        a.pixels_per_window,
        masked=False,
        seed=a.seed,
        batch_sizes=batch_sizes,
    )
    timings["encode_unmasked_s"] = time.time() - t0
    tok_m = None
    if "v13_masked" in modes:
        t0 = time.time()
        tok_m, _, win_m = encode_tokens(
            model.encoder,
            data,
            valid,
            timestamps,
            assembler,
            patch_sizes,
            a.pixels_per_window,
            masked=True,
            seed=a.seed + 1,
            batch_sizes=batch_sizes,
        )
        timings["encode_masked_s"] = time.time() - t0
    del data
    # Hold out the last n_hold windows (rows were drawn at random, then sorted).
    tr = win < a.n_windows - n_hold
    va = ~tr
    teacher_tr, teacher_va = tok[tr], tok[va]
    logger.info(
        f"tokens: {len(teacher_tr)} train, {len(teacher_va)} held out, "
        f"dim {tok.shape[1]}; teacher RMS {float(tok.pow(2).mean().sqrt()):.4f}"
    )
    if a.save_tokens is not None:
        a.save_tokens.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "teacher": tok.cpu(),
                "student": cur.cpu(),
                "window": win.cpu(),
                "teacher_masked": None if tok_m is None else tok_m.cpu(),
            },
            a.save_tokens,
        )

    with torch.no_grad():
        # The student as the eval computes it (inside the encoder, bf16) vs in fp32 on the
        # collected tokens: a sanity check that the collected tokens are its inputs.
        recomputed = student0(tok[:4096])
        enc_vs_fp32 = float((recomputed - cur[:4096]).abs().max())
    logger.info(
        f"student in-encoder (bf16) vs fp32 recompute: max |diff| {enc_vs_fp32:.4f}"
    )
    current_tr = student0(teacher_tr).detach()

    base_info = {
        "source": str(src_step),
        "module": a.module,
        "commit": git_commit(),
        "args": {k: str(v) for k, v in vars(a).items()},
        "n_tokens_train": int(len(teacher_tr)),
        "n_tokens_heldout": int(len(teacher_va)),
        "student_in_encoder_vs_fp32_maxdiff": enc_vs_fp32,
        "config_diffs": diffs,
    }
    results: dict[str, dict[str, Any]] = {}
    stats0 = student_stats(student0, head0, teacher_tr, teacher_va, prefixes, a.seed)
    logger.info(f"current student (held-out): {json.dumps(stats0)}")
    if tok_m is not None:
        stats0_m = student_stats(
            student0,
            head0,
            tok_m[win_m < a.n_windows - n_hold],
            tok_m[win_m >= a.n_windows - n_hold],
            prefixes,
            a.seed,
        )
        logger.info(
            f"current student on masked tokens (held-out): {json.dumps(stats0_m)}"
        )
        base_info["current_student_on_masked_tokens"] = stats0_m

    for m in modes:
        t0 = time.time()
        extra: dict[str, Any] = {}
        head_after: torch.nn.Module | None = head0
        if m == "identity":
            new = student0
        elif m.startswith("scale"):
            x = float(m[5:])
            new = copy.deepcopy(student0)
            with torch.no_grad():
                new[1].weight.mul_(x)
                new[1].bias.mul_(x)
            extra["scale"] = x
        elif m in ("pca", "pca_clip"):
            gain_mode = "clip" if m == "pca_clip" else a.pca_gain_mode
            new, extra = fit_pca(student0, teacher_tr, current_tr, gain_mode)
            extra["pca_gain_mode"] = gain_mode
            head_after = None  # its back-projections were fit to another student
        elif m in ("v13", "v13_masked"):
            fit_tokens = teacher_tr
            if m == "v13_masked":
                assert tok_m is not None
                fit_tokens = tok_m[win_m < a.n_windows - n_hold]
            new, head_after, extra = fit_v13(
                student0, head0, fit_tokens, a.epochs, a.lr, a.batch, a.seed
            )
        else:
            raise AssertionError(m)
        fit_s = time.time() - t0
        stats = student_stats(new, head_after, teacher_tr, teacher_va, prefixes, a.seed)
        with torch.no_grad():
            delta = {
                k: float((v - student0.state_dict()[k]).abs().max())
                for k, v in new.state_dict().items()
            }
        info = {
            **base_info,
            "mode": m,
            "fit_s": fit_s,
            "timings": timings,
            "heldout_stats": stats,
            "current_student_heldout_stats": stats0,
            "student_max_abs_change": delta,
            **extra,
        }
        logger.info(f"{m}: fit {fit_s:.1f}s held-out {json.dumps(stats)}")
        t1 = time.time()
        write_checkpoint(model, new, src_step, a.out / m / f"step{a.step}", info)
        logger.info(f"{m}: written in {time.time() - t1:.1f}s")
        results[m] = {
            "fit_s": fit_s,
            **stats,
            **{k: v for k, v in extra.items() if k != "train_curve"},
        }

    summary = {
        **base_info,
        "timings": {**timings, "total_s": time.time() - t_start},
        "current_student": stats0,
        "modes": results,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"refit_summary_step{a.step}.json").write_text(
        json.dumps(summary, indent=1, default=float)
    )
    logger.info(f"done in {time.time() - t_start:.0f}s: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
