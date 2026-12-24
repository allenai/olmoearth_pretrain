"""Packed eval datasets: every sample of a split preprocessed once into flat arrays.

The rslearn-backed eval datasets re-read every window from WEKA on every epoch (a tiled
task such as pastis_year_aligned re-reads the full 128 px window for each of its sixteen
32 px tiles), which leaves fine-tuning data-bound. ``build_pack`` runs a split through the
normal eval dataset once (same crops, tiles and normalization, so samples are identical
up to float16 rounding of the normalized imagery) and writes one ``.npy`` per sample
field. ``PackedEvalDataset`` memory-maps the arrays and rebuilds the same
``(MaskedOlmoEarthSample, label)`` pairs, so the rest of the eval pipeline (collate,
model, metrics) is unchanged. ``localize_pack`` copies a pack to node-local disk once per
job so training reads local NVMe / page cache instead of WEKA.

Layout of one split directory::

    meta.json                 fields, dtypes, per-sample shapes, provenance
    <field>.npy               (N, *padded shape) per sample field (imagery float16,
                              masks uint8, timestamps int32)
    label.npy                 (N, *label shape)
    t.npy                     (N, n_fields) int16: true length of each field's time axis
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess  # nosec
import time
from concurrent.futures import ThreadPoolExecutor
from logging import getLogger
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample

logger = getLogger(__name__)

PACK_FORMAT_VERSION = 1
# Iterable datasets (unknown length): samples are flushed to per-field shard files every
# SHARD_SIZE samples and concatenated into the final memmaps at the end (bounded RAM).
SHARD_SIZE = 2048
DONE_MARKER = "_DONE"
# Node-local root that packs are copied to at job start (override with FT_PACK_LOCAL_ROOT).
DEFAULT_LOCAL_ROOT = "/tmp/ftpack"


def _time_axis(name: str, ndim: int) -> int | None:
    """Axis holding time for a sample field: (H, W, T, C) imagery/masks, (T, 3) timestamps."""
    if name == "timestamps":
        return 0
    if ndim == 4:
        return 2
    return None


def _store_dtype(name: str, tensor: torch.Tensor) -> np.dtype:
    if name == "timestamps":
        return np.dtype(np.int32)
    if name.endswith("_mask"):
        return np.dtype(np.uint8)
    if tensor.is_floating_point():
        return np.dtype(np.float16) if tensor.ndim == 4 else np.dtype(np.float32)
    return np.dtype(np.int32)


def _label_store_dtype(label: torch.Tensor) -> np.dtype:
    if label.is_floating_point():
        return np.dtype(np.float32)
    return np.dtype(np.int16)


def _compact_collate(
    batch: list[tuple[MaskedOlmoEarthSample, torch.Tensor]],
) -> list[tuple[dict[str, tuple[np.ndarray, str]], tuple[np.ndarray, str]]]:
    """Worker side: cast every field to its store dtype as numpy (name -> (array, torch dtype)).

    Numpy arrays reach the main process pickled through the worker pipe instead of as
    torch tensors in /dev/shm (5 GB on the interactive hosts; full-width float32 samples
    from dozens of workers overflow it -> "Bus error"), and float16/uint8 are 2-4x smaller.
    """
    out = []
    for sample, label in batch:
        d = {}
        for k, v in sample.as_dict().items():
            if isinstance(v, torch.Tensor):
                a = v.float().numpy() if v.is_floating_point() else v.numpy()
                d[k] = (a.astype(_store_dtype(k, v)), str(v.dtype).replace("torch.", ""))
        a = label.float().numpy() if label.is_floating_point() else label.numpy()
        out.append(
            (d, (a.astype(_label_store_dtype(label)), str(label.dtype).replace("torch.", "")))
        )
    return out


def build_pack(
    dataset: Dataset,
    out_dir: str,
    t_max: int,
    num_workers: int = 32,
    chunk: int = 16,
    provenance: dict[str, Any] | None = None,
    multiprocessing_context: str | None = "fork",
) -> int:
    """Run ``dataset`` once in order and write its samples to ``out_dir``.

    ``chunk`` consecutive indices go to one worker so tiled datasets reuse their loaded
    window across its tiles. ``t_max`` is the padded time length (every field's time
    axis must fit). Returns the number of samples written. Writes to ``out_dir.partial``
    and renames on success. Workers are forked by default (CPU-only builds): spawned
    workers each re-import the package and receive the pickled dataset one at a time,
    which takes minutes for dozens of workers.
    """
    tmp = out_dir.rstrip("/") + ".partial"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    is_iterable = isinstance(dataset, IterableDataset)
    loader = DataLoader(
        dataset,
        batch_size=chunk,
        num_workers=num_workers,
        collate_fn=_compact_collate,
        shuffle=False,
        prefetch_factor=4 if num_workers > 0 else None,
        multiprocessing_context=multiprocessing_context if num_workers > 0 else None,
    )
    n_total = None if is_iterable else len(dataset)  # type: ignore[arg-type]
    arrays: dict[str, Any] = {}
    fields: dict[str, dict[str, Any]] = {}
    names: list[str] = []
    t_lists: list[np.ndarray] = []
    # Iterable datasets have no length: buffer up to SHARD_SIZE samples per field in RAM,
    # then flush them to <field>.shard<k>.npy; concatenated at the end.
    buffers: dict[str, list[np.ndarray]] = {}
    shard_counts: list[int] = []

    def _flush_shard() -> None:
        if not buffers or not buffers["label"]:
            return
        k_shard = len(shard_counts)
        for k, chunks in buffers.items():
            np.save(os.path.join(tmp, f"{k}.shard{k_shard:05d}.npy"), np.stack(chunks))
            chunks.clear()
        shard_counts.append(len(t_lists) - sum(shard_counts))
    n = 0
    t0 = time.time()

    def _init(d: dict[str, tuple[np.ndarray, str]], label: tuple[np.ndarray, str]) -> None:
        for k, (v, orig) in d.items():
            ax = _time_axis(k, v.ndim)
            shape = list(v.shape)
            if ax is not None:
                if shape[ax] > t_max:
                    raise ValueError(f"{k} has {shape[ax]} timesteps > t_max {t_max}")
                shape[ax] = t_max
            fields[k] = {
                "store_dtype": v.dtype.str,
                "orig_dtype": orig,
                "shape": shape,
                "t_axis": ax,
            }
            names.append(k)
        fields["label"] = {
            "store_dtype": label[0].dtype.str,
            "orig_dtype": label[1],
            "shape": list(label[0].shape),
            "t_axis": None,
        }
        for k, f in fields.items():
            if n_total is not None:
                arrays[k] = np.lib.format.open_memmap(
                    os.path.join(tmp, f"{k}.npy"),
                    mode="w+",
                    dtype=np.dtype(f["store_dtype"]),
                    shape=(n_total, *f["shape"]),
                )
            else:
                buffers[k] = []

    def _put(k: str, i: int, a: np.ndarray) -> np.ndarray | None:
        f = fields[k]
        if a.dtype.str != f["store_dtype"]:
            raise ValueError(f"{k}: dtype {a.dtype} != {f['store_dtype']} (sample {i})")
        ax = f["t_axis"]
        out = np.zeros(f["shape"], dtype=np.dtype(f["store_dtype"]))
        if ax is None:
            if list(a.shape) != f["shape"]:
                raise ValueError(f"{k}: shape {a.shape} != {f['shape']} (sample {i})")
            out[...] = a
        else:
            sl = [slice(None)] * a.ndim
            sl[ax] = slice(0, a.shape[ax])
            out[tuple(sl)] = a
        if n_total is not None:
            arrays[k][i] = out
            return None
        return out

    for batch in loader:
        for d, label in batch:
            if not fields:
                _init(d, label)
            missing = [k for k in names if k not in d]
            if missing:
                raise ValueError(f"sample {n} lacks fields {missing}")
            t_row = np.zeros(len(names), dtype=np.int16)
            for j, k in enumerate(names):
                v = d[k][0]
                ax = fields[k]["t_axis"]
                t_row[j] = v.shape[ax] if ax is not None else 0
                r = _put(k, n, v)
                if r is not None:
                    buffers[k].append(r)
            r = _put("label", n, label[0])
            if r is not None:
                buffers["label"].append(r)
            t_lists.append(t_row)
            n += 1
            if n_total is None and n % SHARD_SIZE == 0:
                _flush_shard()
        if n % 2048 < chunk:
            logger.info(
                f"packed {n}/{n_total if n_total is not None else '?'} samples "
                f"({n / max(time.time() - t0, 1e-6):.1f}/s)"
            )
    if n_total is not None:
        if n != n_total:
            raise RuntimeError(f"wrote {n} samples, dataset length is {n_total}")
        for a in arrays.values():
            a.flush()
        del arrays
    elif n > 0:
        _flush_shard()
        for k, f in fields.items():
            out = np.lib.format.open_memmap(
                os.path.join(tmp, f"{k}.npy"),
                mode="w+",
                dtype=np.dtype(f["store_dtype"]),
                shape=(n, *f["shape"]),
            )
            i0 = 0
            for k_shard, cnt in enumerate(shard_counts):
                sp = os.path.join(tmp, f"{k}.shard{k_shard:05d}.npy")
                out[i0 : i0 + cnt] = np.load(sp, mmap_mode="r")
                i0 += cnt
                os.remove(sp)
            out.flush()
            del out
    np.save(os.path.join(tmp, "t.npy"), np.stack(t_lists))
    meta = {
        "version": PACK_FORMAT_VERSION,
        "n": n,
        "t_max": t_max,
        "names": names,
        "fields": fields,
        "provenance": provenance or {},
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(tmp, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.rename(tmp, out_dir)
    logger.info(f"wrote pack {out_dir}: {n} samples in {meta['seconds']}s")
    return n


def _copy_file(src: str, dst: str) -> None:
    # cp is faster than shutil for multi-GB files on WEKA (larger reads).
    subprocess.run(["cp", src, dst], check=True)  # nosec


def localize_pack(src_dir: str, local_root: str | None = None) -> str:
    """Copy a pack split directory to node-local disk once (file-locked); return its path.

    The local copy lives at ``<local_root>/<last three components of src_dir>``. Returns
    ``src_dir`` unchanged if ``FT_PACK_LOCAL_ROOT`` is set to an empty string.
    """
    local_root = (
        os.environ.get("FT_PACK_LOCAL_ROOT", DEFAULT_LOCAL_ROOT)
        if local_root is None
        else local_root
    )
    if not local_root:
        return src_dir
    rel = os.path.join(*os.path.normpath(src_dir).split(os.sep)[-3:])
    dst = os.path.join(local_root, rel)
    if os.path.exists(os.path.join(dst, DONE_MARKER)):
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst.rstrip("/") + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(os.path.join(dst, DONE_MARKER)):
            return dst
        t0 = time.time()
        if os.path.exists(dst):
            shutil.rmtree(dst)
        os.makedirs(dst)
        files = sorted(os.listdir(src_dir))
        with ThreadPoolExecutor(max(1, min(16, len(files)))) as ex:
            list(
                ex.map(
                    lambda f: _copy_file(os.path.join(src_dir, f), os.path.join(dst, f)),
                    files,
                )
            )
        size = sum(os.path.getsize(os.path.join(dst, f)) for f in files)
        open(os.path.join(dst, DONE_MARKER), "w").close()
        logger.info(
            f"localized pack {src_dir} -> {dst}: {size / 1e9:.1f} GB in "
            f"{time.time() - t0:.0f}s"
        )
    return dst


class PackedEvalDataset(Dataset):
    """Map-style dataset over a pack split directory (see ``build_pack``)."""

    def __init__(
        self,
        pack_dir: str,
        indices: list[int] | None = None,
        label_keep: dict[int, np.ndarray] | None = None,
    ) -> None:
        """Open the pack metadata; arrays are memory-mapped lazily per worker.

        label_keep: optional {pack index: flat label-pixel positions to keep}. Every other
        label pixel of that sample is set to -1 (ignore); used for few-shot "N labeled
        pixels" subsets (evaluator_callback.draw_label_pixels).
        """
        self.pack_dir = pack_dir
        self.label_keep = label_keep
        with open(os.path.join(pack_dir, "meta.json")) as fh:
            self.meta = json.load(fh)
        if self.meta["version"] != PACK_FORMAT_VERSION:
            raise ValueError(f"unsupported pack version {self.meta['version']}")
        self.names: list[str] = self.meta["names"]
        self.fields: dict[str, dict[str, Any]] = self.meta["fields"]
        self.t = np.load(os.path.join(pack_dir, "t.npy"))
        self.indices = indices
        self._arrays: dict[str, np.ndarray] | None = None

    def _open(self) -> dict[str, np.ndarray]:
        if self._arrays is None:
            self._arrays = {
                k: np.load(os.path.join(self.pack_dir, f"{k}.npy"), mmap_mode="r")
                for k in self.fields
            }
        return self._arrays

    def __len__(self) -> int:
        """Number of samples."""
        return self.meta["n"] if self.indices is None else len(self.indices)

    def __getitem__(self, idx: int) -> tuple[MaskedOlmoEarthSample, torch.Tensor]:
        """Rebuild one (sample, label) pair in the original dtypes and time lengths."""
        i = idx if self.indices is None else self.indices[idx]
        arrays = self._open()
        d: dict[str, torch.Tensor] = {}
        for j, k in enumerate(self.names):
            f = self.fields[k]
            a = arrays[k][i]
            ax = f["t_axis"]
            if ax is not None:
                sl = [slice(None)] * a.ndim
                sl[ax] = slice(0, int(self.t[i, j]))
                a = a[tuple(sl)]
            # np.array copies out of the read-only memmap (torch wants writable memory).
            d[k] = torch.from_numpy(np.array(a)).to(getattr(torch, f["orig_dtype"]))
        f = self.fields["label"]
        lab = np.array(arrays["label"][i])
        if self.label_keep is not None:
            keep = self.label_keep[i]
            masked = np.full(lab.shape, -1, dtype=lab.dtype)
            masked.reshape(-1)[keep] = lab.reshape(-1)[keep]
            lab = masked
        label = torch.from_numpy(lab).to(getattr(torch, f["orig_dtype"]))
        return MaskedOlmoEarthSample.from_dict(d), label
