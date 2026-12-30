"""Train a CLIP-style alignment between text and OlmoEarth region embeddings.

Two sources of samples, usable together or alone:

* Class regions: the region embeddings written by ``clipearth.embed`` (the mean OlmoEarth
  embedding over each labeled class in a window), with the class name, a templated
  phrase, and the short and detailed visual descriptions in ``molmoearth_categories.json``.
* Captioned chips (``--captions``, see ``clipearth.captions``): archive chips and their
  quadrants, with GPT-5.5 captions.
* OSM regions (``--osm_regions``/``--osm_texts``): mean archive embeddings inside sampled
  OpenStreetMap areas, with texts from their tags. Drawn alongside class regions; a
  0.5-degree block holdout (``osm_val``) is scored by per-category retrieval.
* Pixel samples (``--pixels``/``--pixel_texts``): the 3x3 mean of unit pixel vectors
  around a labelled pixel (class windows, OSM polygons, GEA-17 points), with the label's
  texts. Drawn alongside class regions.

With ``--context`` the image side also sees the mean over the 2.56 km around each sample
(``Aligner``); captioned chips and quadrants take their chip's mean, and class and OSM
regions, which have no surroundings stored, their own mean.

Every sample's texts are grouped into levels of detail (``--levels``: a name, a short
phrase, and a description of at most two sentences). Each step computes the loss once per
level, with one text of that level per sample, so every image learns all its levels.
Identical texts are one text, so two chips both labelled "dense forest" are positives for
it rather than negatives of each other.

Design, following ``scripts/clip/train_text_align.py``:

* The text encoder is a frozen sentence-transformer and OlmoEarth is frozen; only a
  projection on each side trains. A few thousand classes cannot train a text tower, and
  open-vocabulary queries rely on the pretrained text space.
* Image embeddings are centered on the training mean before projection; without that,
  one dominant direction makes every cosine similarity high.
* Loss: image-to-text cross-entropy over the classes in the batch, plus text-to-image
  with every region of the class as a positive. Many regions in a batch share a class,
  so plain CLIP's one-positive diagonal would push apart matching pairs.

Two optional losses on pixel samples (both off by default):

* ``--closed_set``: a closed-set classifier baseline, one learned weight per training
  category (exact category name over all ``--pixels`` files), with cross-entropy over all
  categories (or those of the sample's dataset). Weights start at the head's text
  embedding of the name (or at random, or stay tied as text + a free delta) and are saved
  in aligner.pt as ``closed_set``; scoring uses them for matching names.
* ``--set_loss_weight``: a set softmax over the class texts of the sample's own dataset
  plus a background text ("none of the listed classes"). Random subsets of the classes
  are kept, and some leave the true class out, which makes the background the target.

A third optional loss on pixel samples (off by default):

* ``--set_sigmoid_weight``: a dataset-conditioned label set loss (the family-B "set loss",
  ``olmoearth_pretrain.nn.text_alignment.label_set_alignment_loss``). Each pixel sample is
  scored against every training class of its own legend (its (pixel file, dataset)
  pair), with a per-pair sigmoid on ``scale * cos + b`` and a learned bias ``b``: the
  positive term softplus(-z_pos) plus the mean of softplus(z_neg) over the other
  classes. No background text, no random subsets. Texts nearly identical to the
  positive's and classes the same location carries in the same dataset (co-labels) are
  not negatives.

``--contrastive_weight 0`` trains with only those losses.

Evaluation:

* ``val``: Molmo's held-out windows (same source datasets as training).
* ``unseen``: every window of a held-out set of source datasets (``--holdout_frac`` of
  dataset slugs, chosen by hash), never seen in training, scored only against the
  classes those datasets use.
* Metrics: zero-shot top-1/top-5 classification of regions, and mean average precision
  of text-to-region retrieval. A class-prototype classifier (mean training embedding per
  class) is reported for ``val`` as the bar the text side should approach.

Run (sentence-transformers is not a project dependency; install it into the project
environment so it keeps the locked torch, rather than ``uv run --with``):
  uv pip install sentence-transformers
  python -m olmoearth_pretrain.clipearth.train --emb_dir <embed out_dir> --out_dir <dir>
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import logging
import os
import re
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from olmoearth_pretrain.clipearth.splits import (
    HELD_CLASS,
    HELD_LOCATION,
    SPLITS,
    SplitSpec,
)

logger = logging.getLogger(__name__)

CATEGORIES = "/weka/oe-training-default/mm-olmo/rs_datasets/molmoearth_categories.json"
VISDESC_KEY = "seg_open_set_visdesc"
# Labels that name no visual content; their regions are dropped.
GENERIC_LABELS = {
    "background",
    "other",
    "others",
    "unknown",
    "unlabeled",
    "unclassified",
    "no data",
    "nodata",
    "none",
    "non field",
    "not field",
    "void",
    "ignore",
}


def norm_key(text: str) -> str:
    """Lowercase alphanumerics separated by single spaces."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def load_regions(emb_dir: str, key: str) -> dict[str, np.ndarray]:
    """Concatenate every part written by ``clipearth.embed``."""
    paths = sorted(
        p
        for p in glob.glob(os.path.join(emb_dir, "*.npz"))
        if not p.endswith(".tmp.npz")
    )
    if not paths:
        raise FileNotFoundError(f"no embedding parts in {emb_dir}")
    window_split: dict[str, str] = {}
    window_slug: dict[str, str] = {}
    window_lat_lon: dict[str, np.ndarray] = {}
    windows, classes, embeddings = [], [], []
    for path in paths:
        part = np.load(path)
        window_split.update(zip(part["window"], part["window_split"]))
        window_slug.update(zip(part["window"], part["window_slug"]))
        tiles, inverse = np.unique(part["tile_window"], return_inverse=True)
        centre = np.zeros((len(tiles), 2))
        np.add.at(centre, inverse, part["tile_lat_lon"])
        centre /= np.bincount(inverse, minlength=len(tiles))[:, None]
        window_lat_lon.update(zip(tiles, centre))
        if len(part["region_class"]):
            windows.append(part["region_window"])
            classes.append(part["region_class"])
            embeddings.append(part[key].astype(np.float32))
    window = np.concatenate(windows)
    lat_lon = np.array([window_lat_lon.get(w, (np.nan, np.nan)) for w in window])
    return {
        "window": window,
        "class": np.concatenate(classes),
        "embedding": np.concatenate(embeddings),
        "split": np.array([window_split[w] for w in window]),
        "slug": np.array([window_slug[w] for w in window]),
        "lat": lat_lon[:, 0],
        "lon": lat_lon[:, 1],
    }


def class_levels(name: str, visdesc: dict[str, dict]) -> dict[str, list[str]]:
    """The texts that describe one class, by level of detail."""
    desc = visdesc.get(name) or visdesc.get(norm_key(name)) or {}
    return {
        "name": [name, f"a satellite image of {name}"],
        "short": [desc["short"]] if desc.get("short") else [],
        "detailed": [desc["detailed"]] if desc.get("detailed") else [],
    }


def text_views(name: str, visdesc: dict[str, dict]) -> list[str]:
    """The texts that describe one class."""
    return [t for texts in class_levels(name, visdesc).values() for t in texts]


def load_osm_regions(regions_path: str, texts_path: str) -> dict:
    """OSM regions and their texts, joined on ``id``.

    Embeddings are means of unit pixel vectors, stored as a unit direction and its
    length, as for caption chips.
    """
    with np.load(regions_path) as stored:
        regions = {key: stored[key] for key in stored.files}
    texts = {}
    with open(texts_path) as f:
        for line in f:
            record = json.loads(line)
            texts[int(record["id"])] = record
    keep = np.array([int(i) in texts for i in regions["id"]])
    regions = {k: v[keep] for k, v in regions.items()}
    norm = regions.get("embedding_norm", np.ones(len(regions["id"]), np.float32))
    return {
        "embedding": regions["embedding"].astype(np.float32) * norm[:, None],
        "split": regions["split"].astype(str),
        "lat": regions.get("lat", np.full(len(regions["id"]), np.nan)),
        "lon": regions.get("lon", np.full(len(regions["id"]), np.nan)),
        "category": np.array([texts[int(i)]["category"] for i in regions["id"]]),
        "levels": [texts[int(i)]["levels"] for i in regions["id"]],
    }


def load_pixel_samples(
    npz_path: str, texts_path: str, max_samples: int | None = None, seed: int = 0
) -> dict:
    """Pixel samples and their texts (``v5/FORMAT.md``).

    ``pixel`` and ``context`` are means of unit pixel vectors stored as a unit direction
    and its length, as for OSM regions. The texts file has one line per ``text_id``;
    samples whose text is missing or whose category names no visual content are
    dropped. ``split`` indexes ``split_names``; a source without splits ("") is all
    ``train``. ``max_samples`` keeps a random subset of the usable samples, in file
    order. An optional ``weight`` scales each sample's draw weight (a subsample's
    inverse inclusion probabilities); without ``context`` a sample is its own context.
    Returns per-sample arrays and ``texts``, text id -> levels.
    """
    with np.load(npz_path) as stored:
        arrays = {key: stored[key] for key in stored.files}
    texts = {}
    with open(texts_path) as f:
        for line in f:
            record = json.loads(line)
            if norm_key(record.get("category", "")) not in GENERIC_LABELS:
                texts[int(record["text_id"])] = record["levels"]
    keep = np.flatnonzero(
        np.isin(arrays["text_id"], np.fromiter(texts, np.int64, len(texts)))
    )
    if max_samples is not None and len(keep) > max_samples:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(keep, max_samples, replace=False))
    n = len(keep)

    def scaled(key: str) -> np.ndarray:
        norm = arrays.get(f"{key}_norm", np.ones(len(arrays["id"]), np.float32))[keep]
        return arrays[key][keep].astype(np.float32) * norm[:, None]

    split = (
        arrays["split_names"][arrays["split"][keep]].astype(str)
        if "split" in arrays
        else np.full(n, "")
    )
    split = np.where(split == "", "train", split)
    dataset = (
        arrays["dataset_names"][arrays["dataset"][keep]].astype(str)
        if "dataset" in arrays
        else np.full(n, "")
    )
    return {
        "id": arrays["id"][keep],
        "dataset": dataset,
        "category": arrays["category"][keep]
        if "category" in arrays
        else np.zeros(n, int),
        "category_names": arrays.get("category_names", np.array([""])).astype(str),
        "lat": arrays["lat"][keep] if "lat" in arrays else np.full(n, np.nan),
        "lon": arrays["lon"][keep] if "lon" in arrays else np.full(n, np.nan),
        "embedding": scaled("pixel"),
        "context": scaled("context" if "context" in arrays else "pixel"),
        "weight": arrays["weight"][keep].astype(np.float64)
        if "weight" in arrays
        else np.ones(n),
        "split": split,
        "text_id": arrays["text_id"][keep],
        "texts": texts,
    }


# Unseen source datasets (windows and their pixels), OSM's 0.5-degree validation blocks,
# GEA-17's test blocks and the geographic caption holdout.
HOLDOUT_SPLITS = ["unseen", "osm_val", "test", "val_caption"]

# Where a sample without a text at some level takes one from instead.
LEVEL_FALLBACK = {
    "name": ("name", "short", "detailed"),
    "short": ("short", "name", "detailed"),
    "detailed": ("detailed", "short", "name"),
}


def _cache_key(model_name: str, onnx_file: str, prefix: str, text: str) -> str:
    raw = f"{model_name}|{onnx_file}|{prefix}|{text}".encode()
    return hashlib.sha1(raw, usedforsecurity=False).hexdigest()


def _load_cache(path: str) -> dict[str, np.ndarray]:
    if not os.path.exists(path):
        return {}
    stored = np.load(path)
    return dict(zip(stored["keys"].tolist(), stored["emb"]))


def _save_cache(path: str, new: dict[str, np.ndarray]) -> None:
    """Merge ``new`` into the cache file on disk and replace it atomically.

    Another run may have added to the file since it was read.
    """
    merged = {**_load_cache(path), **new}
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez(
        tmp,
        keys=np.array(list(merged)),
        emb=np.stack(list(merged.values())).astype(np.float16),
    )
    os.replace(tmp, path)


def encode_texts(
    texts: list[str],
    model_name: str,
    device: str,
    prefix: str = "",
    dims: int | None = None,
    onnx_file: str = "model_q4.onnx",
    cache: str | None = None,
) -> np.ndarray:
    """Frozen text embeddings, L2-normalized after keeping the first ``dims``.

    With ``cache`` (an .npz path), full embeddings are looked up by model, ONNX file,
    prefix and text, and only missing texts are encoded; the cache stores float16.
    """
    if not cache:
        emb = _encode_raw(texts, model_name, device, prefix, onnx_file)
    else:
        keys = [_cache_key(model_name, onnx_file, prefix, t) for t in texts]
        stored = _load_cache(cache)
        missing = [i for i, k in enumerate(keys) if k not in stored]
        if missing:
            todo = list(dict.fromkeys(texts[i] for i in missing))
            logger.info(
                f"encoding {len(todo)} texts not in the cache ({len(stored)} cached)"
            )
            new = _encode_raw(todo, model_name, device, prefix, onnx_file)
            fresh = {
                _cache_key(model_name, onnx_file, prefix, t): e
                for t, e in zip(todo, new)
            }
            _save_cache(cache, fresh)
            stored.update({k: v.astype(np.float16) for k, v in fresh.items()})
        emb = np.stack([stored[k] for k in keys]).astype(np.float32)
    emb = emb[:, :dims].astype(np.float32)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def _encode_raw(
    texts: list[str],
    model_name: str,
    device: str,
    prefix: str = "",
    onnx_file: str = "model_q4.onnx",
) -> np.ndarray:
    """Full, unnormalized text embeddings.

    ``onnx:<dir>`` runs ``<dir>/onnx/<onnx_file>`` (its ``sentence_embedding``
    output), the same file a browser runs through transformers.js; anything else
    is a sentence-transformers model.
    """
    texts = [prefix + t for t in texts]
    if model_name.startswith("onnx:"):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        path = model_name.removeprefix("onnx:")
        tokenizer = AutoTokenizer.from_pretrained(path)  # nosec B615 - local dir
        options = ort.SessionOptions()
        options.intra_op_num_threads = 16
        session = ort.InferenceSession(f"{path}/onnx/{onnx_file}", options)
        output = [o.name for o in session.get_outputs()].index("sentence_embedding")
        batches = []
        for start in range(0, len(texts), 64):
            enc = tokenizer(
                texts[start : start + 64], padding=True, return_tensors="np"
            )
            feeds = {i.name: enc[i.name] for i in session.get_inputs()}
            batches.append(session.run(None, feeds)[output])
        emb = np.concatenate(batches)
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device=device)
        emb = model.encode(texts, batch_size=256, show_progress_bar=False)
        # Free the encoder (Qwen3-8B is ~32 GB in fp32) before the pixel tensors go on the GPU.
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return np.asarray(emb, dtype=np.float32)


def is_holdout(slug: str, fraction: float) -> bool:
    """Deterministically hold out ``fraction`` of source datasets."""
    return (
        int(hashlib.md5(slug.encode(), usedforsecurity=False).hexdigest(), 16) % 1000
        < fraction * 1000
    )


def load_related(
    path: str,
    group_levels: list[dict[str, list[int]]],
    text_index: dict[str, int],
    kinds: tuple[str, ...] = ("same", "broader", "narrower"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Class keys of groups and texts, and the related key pairs of ``path``.

    A group's class key numbers its first name-level text after ``norm_key``; a text takes
    the key of the first group using it (-1 for texts of no group, e.g. distractors).
    ``path`` lines are {name, related: [{name, relation}]}; every listed pair whose
    relation is one of ``kinds`` counts both ways. Returns (group_key, text_key, sorted pair codes ``a * n_keys + b``, n_keys).
    """
    text_of = {i: t for t, i in text_index.items()}
    keys: dict[str, int] = {}
    group_key = np.full(len(group_levels), -1)
    for g, by_level in enumerate(group_levels):
        if by_level.get("name"):
            name = norm_key(text_of[by_level["name"][0]])
            group_key[g] = keys.setdefault(name, len(keys))
    text_key = np.full(len(text_index), -1)
    for g, by_level in enumerate(group_levels):
        for ids in by_level.values():
            for t in ids:
                if text_key[t] < 0:
                    text_key[t] = group_key[g]
    n = len(keys)
    codes = []
    if path:
        for line in open(path):
            r = json.loads(line)
            a = keys.get(norm_key(r["name"]))
            for other in r["related"]:
                if other["relation"] not in kinds:
                    continue
                b = keys.get(norm_key(other["name"]))
                if a is not None and b is not None and a != b:
                    codes += [a * n + b, b * n + a]
    codes_a = np.unique(np.array(codes, np.int64))
    logger.info(f"related: {len(codes_a) // 2} class pairs over {n} class keys")
    return group_key, text_key, codes_a, n


def add_synonyms(
    path: str,
    group_levels: list[dict[str, list[int]]],
    text_index: dict[str, int],
    hold_last: bool,
    excluded: frozenset[str] = frozenset(),
) -> int:
    """Add each class's synonyms to the name level of its groups; returns groups changed.

    A group's class is its first name-level text. With ``hold_last``, a class's last
    synonym is left out when it has two or more, for a paraphrase check. Synonyms whose
    norm_key is in ``excluded`` (held-out classes) are never added.
    """
    by_name = {}
    for line in open(path):
        r = json.loads(line)
        synonyms = (
            r["synonyms"][:-1]
            if hold_last and len(r["synonyms"]) > 1
            else r["synonyms"]
        )
        if synonyms:
            by_name[norm_key(r["name"])] = synonyms
    text_of = {i: t for t, i in text_index.items()}
    changed = 0
    for by_level in group_levels:
        names = by_level.get("name")
        found = names and by_name.get(norm_key(text_of[names[0]]))
        if not found:
            continue
        own = {norm_key(text_of[i]) for i in names}
        by_level["name"] = names + [
            text_index.setdefault(t, len(text_index))
            for t in found
            if norm_key(t) not in own and norm_key(t) not in excluded
        ]
        changed += 1
    logger.info(f"synonyms: {len(by_name)} classes, {changed} groups")
    return changed


def load_distractors(
    path: str,
    holdout: float,
    group_levels: list[dict[str, list[int]]],
    text_index: dict[str, int],
    excluded: frozenset[str] = frozenset(),
) -> np.ndarray:
    """``[groups, W]`` distractor text ids per group, -1 padded; ``W`` is 0 without ``path``.

    A group's class is its first name-level text. Distractor texts are added to
    ``text_index``; a distractor matching one of the group's own names, or in
    ``excluded`` (held-out classes), is dropped, and ``holdout`` of the classes, by name
    hash, get none.
    """
    if not path:
        return np.full((len(group_levels), 0), -1)
    by_name = {}
    for line in open(path):
        r = json.loads(line)
        key = norm_key(r["name"])
        if not r.get("skip") and not is_holdout(key, holdout):
            by_name[key] = r["easy"] + r["hard"]
    width = max(map(len, by_name.values()), default=0)
    out = np.full((len(group_levels), width), -1)
    text_of = {i: t for t, i in text_index.items()}
    for g, by_level in enumerate(group_levels):
        names = by_level.get("name")
        found = names and by_name.get(norm_key(text_of[names[0]]))
        if not found:
            continue
        own = {norm_key(text_of[i]) for i in names}
        ids = [
            text_index.setdefault(t, len(text_index))
            for t in found
            if norm_key(t) not in own and norm_key(t) not in excluded
        ]
        out[g, : len(ids)] = ids
    logger.info(
        f"distractors: {len(by_name)} classes, {(out >= 0).any(1).sum()} groups covered"
    )
    return out


class Aligner(nn.Module):
    """Project image and text embeddings into a shared space.

    With ``native`` the image embedding is used as it is and only text is projected,
    into the image space, so text vectors can be scored directly against stored
    OlmoEarth embeddings. ``dims`` keeps a leading (Matryoshka) prefix of each.

    ``context_widths`` adds a linear context head per image width, summed onto the image
    side: ``normalize(x + W c + b)`` for pixel ``x`` and context mean ``c``. It starts at
    zero, so training begins from the pixel-only aligner, and the text head is unchanged.

    ``pair_latent`` replaces the cosine with a learned pair score: each side goes through
    a linear map to ``pair_latent`` (normalized), and the concatenated pair through two
    layers (``pair_hidden``, GELU, 1). ``similarity`` gives the scores either way.

    ``pair_residual`` (with ``native``) keeps the native cosine and adds that pair score,
    computed from the two embedded sides; its output layer starts at zero, so training
    begins from the plain head. ``text_layers`` sets the native text MLP's depth.
    """

    def __init__(
        self,
        image_dim: int,
        text_dim: int,
        dim: int,
        hidden: int,
        native: bool = False,
        text_linear: bool = False,
        context_widths: list[int] | None = None,
        pair_latent: int | None = None,
        pair_hidden: int = 256,
        pair_residual: bool = False,
        text_layers: int = 2,
    ) -> None:
        """Build the projections and the learnable temperature."""
        super().__init__()
        self.context = nn.ModuleDict()
        for width in context_widths or []:
            head = nn.Linear(width, width)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            self.context[str(width)] = head
        self.native = native
        if native:
            self.image: nn.Module = nn.Identity()
            self.text: nn.Module = (
                nn.Linear(text_dim, image_dim)
                if text_linear
                else nn.Sequential(
                    nn.Linear(text_dim, hidden),
                    nn.GELU(),
                    *[
                        m
                        for _ in range(text_layers - 2)
                        for m in (nn.Linear(hidden, hidden), nn.GELU())
                    ],
                    nn.Linear(hidden, image_dim),
                )
            )
        else:
            self.image = nn.Sequential(
                nn.LayerNorm(image_dim),
                nn.Linear(image_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, dim),
            )
            self.text = nn.Linear(text_dim, dim)
        self.pair: nn.ModuleDict | None = None
        self.pair_residual = pair_residual
        if pair_residual and (pair_latent is None or not native):
            raise ValueError("pair_residual needs native and pair_latent")
        if pair_latent is not None:
            if not pair_residual:
                self.image = nn.Linear(image_dim, pair_latent)
                self.text = nn.Linear(text_dim, pair_latent)
            self.pair = nn.ModuleDict(
                {
                    "hidden": nn.Linear(2 * pair_latent, pair_hidden),
                    "out": nn.Linear(pair_hidden, 1),
                }
            )
            if pair_residual:
                self.pair["image"] = nn.Linear(image_dim, pair_latent)
                self.pair["text"] = nn.Linear(image_dim, pair_latent)
                nn.init.zeros_(self.pair["out"].weight)
                nn.init.zeros_(self.pair["out"].bias)
        self.logit_scale = nn.Parameter(
            torch.tensor(np.log(1 / 0.07), dtype=torch.float32)
        )

    def _pair_scores(self, a: Tensor, b: Tensor) -> Tensor:
        assert self.pair is not None
        return self.pair["out"](F.gelu(a[:, None, :] + b[None, :, :])).squeeze(-1)

    def similarity(self, image: Tensor, text: Tensor, chunk: int = 128) -> Tensor:
        """``[N, K]`` scores of embedded images against embedded texts."""
        if self.pair is None:
            return image @ text.T
        base = image @ text.T if self.pair_residual else 0
        if self.pair_residual:
            image, text = self.pair["image"](image), self.pair["text"](text)
        # hidden([a; b]) = W_a a + W_b b + c: one [chunk, K, hidden] broadcast per chunk.
        latent = image.shape[-1]
        w = self.pair["hidden"].weight
        a = image @ w[:, :latent].T + self.pair["hidden"].bias
        b = text @ w[:, latent:].T
        if not torch.is_grad_enabled():
            return base + torch.cat([self._pair_scores(x, b) for x in a.split(chunk)])
        return base + torch.cat(
            [
                checkpoint(self._pair_scores, x, b, use_reentrant=False)
                for x in a.split(chunk)
            ]
        )

    def embed_image(
        self, x: Tensor, dims: int | None = None, context: Tensor | None = None
    ) -> Tensor:
        """Normalized image-side embedding; ``context`` is already ``dims`` wide."""
        y = self.image(x)[..., :dims]
        if context is not None:
            y = y + self.context[str(y.shape[-1])](context)
        return F.normalize(y, dim=-1)

    def embed_text(self, t: Tensor, dims: int | None = None) -> Tensor:
        """Normalized text-side embedding."""
        return F.normalize(self.text(t)[..., :dims], dim=-1)


def load_center(path: str) -> dict[int, np.ndarray]:
    """Global mean unit vector per embedding width, from ``center_<dims>`` keys."""
    stats = np.load(path)
    return {
        int(k.removeprefix("center_")): stats[k].astype(np.float32)
        for k in stats.files
        if k.startswith("center_")
    }


def native_view(
    embedding: Tensor, dims: int | None, center: Tensor | None = None
) -> Tensor:
    """Embeddings as a native search scores them at width ``dims``.

    The leading ``dims`` are renormalized, as the Studio lab does for a narrower read,
    then the global mean vector is subtracted when centring. ``Aligner.embed_image``
    normalizes the result.
    """
    x = F.normalize(embedding[..., :dims], dim=-1)
    return x if center is None else x - center


def _dot(image: Tensor, text: Tensor) -> Tensor:
    return image @ text.T


def contrastive_loss(
    image: Tensor,
    text: Tensor,
    labels: Tensor,
    scale: Tensor,
    negatives: Tensor | None = None,
    negative_mask: Tensor | None = None,
    exclude: Tensor | None = None,
    similarity: Callable[[Tensor, Tensor], Tensor] | None = None,
) -> Tensor:
    """Symmetric loss with all regions of a class as positives for its text.

    Args:
        image: ``[B, D]`` normalized region embeddings.
        text: ``[U, D]`` normalized embeddings of the batch's ``U`` unique classes.
        labels: ``[B]`` index into ``text`` of each region's class.
        scale: logit scale.
        negatives: ``[E, D]`` normalized extra texts, negatives on the image-to-text side
            only.
        negative_mask: ``[B, E]`` which regions each extra text is a negative for.
        exclude: ``[B, U]`` region-text pairs that are neither positive nor negative
            (related classes); never a region's own text.
        similarity: ``[B, D] x [U, D] -> [B, U]`` scores; the dot product by default.
    """
    sim = similarity or _dot
    logits = scale * sim(image, text)  # [B, U]
    if exclude is not None:
        logits = logits.masked_fill(exclude, float("-inf"))
    if negatives is not None and negative_mask is not None:
        extra = (scale * sim(image, negatives)).masked_fill(
            ~negative_mask, float("-inf")
        )
        image_to_text = F.cross_entropy(torch.cat([logits, extra], 1), labels)
    else:
        image_to_text = F.cross_entropy(logits, labels)
    positives = F.one_hot(labels, text.shape[0]).T.float()  # [U, B]
    log_prob = logits.T.log_softmax(dim=-1)  # over regions, per class
    text_to_image = -log_prob.masked_fill(positives == 0, 0).sum(-1) / positives.sum(-1)
    return (image_to_text + text_to_image.mean()) / 2


# Default "none of the listed classes" texts of the set softmax (``--set_background_texts``).
SET_BACKGROUND_TEXTS = "background|other|none of the above|something else"


class ClosedSet(nn.Module):
    """Closed-set classifier weights, one per training category (``--closed_set``).

    ``init``: "text" starts each weight at the head's text embedding of the category
    name (unnormalized, full width) and then trains it freely; "random" starts it at
    random; "residual" keeps it tied, ``text(name) + delta`` with ``delta`` starting at
    zero, so the text tower moves the weight too. Scores are cosines (a leading
    ``dims`` prefix, renormalized) times a learnable scale of their own.
    """

    def __init__(self, init_weight: Tensor, init: str) -> None:
        """Weights ``[K, width]`` from ``init_weight`` (zeros for "residual")."""
        super().__init__()
        if init == "residual":
            init_weight = torch.zeros_like(init_weight)
        self.weight = nn.Parameter(init_weight.clone())
        self.residual = init == "residual"
        self.logit_scale = nn.Parameter(
            torch.tensor(np.log(1 / 0.07), dtype=torch.float32)
        )

    def weights(self, model: Aligner, name_emb: Tensor) -> Tensor:
        """``[K, width]`` unnormalized weights; ``name_emb`` is the frozen-encoder text of each name."""
        if self.residual:
            return model.text(name_emb) + self.weight
        return self.weight

    def scale(self) -> Tensor:
        """The logit scale, clamped as the contrastive one is."""
        return self.logit_scale.exp().clamp(max=100)


def sample_candidate_sets(
    cand_table: Tensor,
    ds: Tensor,
    pos: Tensor,
    true_pair: Tensor,
    pair_ds: Tensor,
    pair_cat: Tensor,
    subset_prob: float,
    drop_prob: float,
    pad_to: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Candidate classes of each row for the set softmax (``--set_loss_weight``).

    A row's candidates are the training classes ("pairs": dataset, category) of its own
    dataset, ``cand_table[ds]``. With probability ``subset_prob`` a random subset is kept
    instead: ``k`` classes, uniform in 1..n, always including the true class; or, with
    probability ``drop_prob`` of those rows, ``k`` in 1..n-1 of the other classes without
    the true one (the row's target is then the background candidate). Rows of a
    single-class dataset are never dropped unless ``pad_to`` adds classes. ``pad_to`` pads
    every row up to that many candidates with random classes of other datasets whose
    category differs from the true one.

    Args:
        cand_table: ``[n_ds, M]`` pair ids of each dataset, -1 padded.
        ds: ``[R]`` dataset id of each row.
        pos: ``[R]`` column of the true pair in ``cand_table[ds]``.
        true_pair: ``[R]`` true pair id.
        pair_ds: ``[P]`` dataset id of each pair.
        pair_cat: ``[P]`` category id of each pair.
        subset_prob: probability of keeping a random subset.
        drop_prob: probability, given a subset, that it leaves the true class out.
        pad_to: minimum candidate count, filled with other datasets' classes.

    Returns:
        cands ``[R, M + pad_to]`` pair ids (arbitrary where unused), keep (same shape,
        which candidates are scored), dropped ``[R]`` (the true class was left out).
    """
    dev = cand_table.device
    cands = cand_table[ds]
    valid = cands >= 0
    n = valid.sum(1)
    rows = torch.arange(len(ds), device=dev)
    sub = torch.rand(len(ds), device=dev) < subset_prob
    drop = (
        sub & (torch.rand(len(ds), device=dev) < drop_prob) & ((n > 1) | (pad_to > 0))
    )
    # Random keys rank the candidates: the true class first when kept, never when
    # dropped (3); padding never (4).
    key = torch.rand(cands.shape, device=dev).masked_fill(~valid, 4.0)
    key[rows, pos] = torch.where(
        drop, torch.tensor(3.0, device=dev), torch.tensor(-1.0, device=dev)
    )
    u = torch.rand(len(ds), device=dev)
    k_keep = 1 + (u * n).long().clamp(max=n - 1)  # 1..n
    k_drop = 1 + (u * (n - 1).clamp(min=1)).long().clamp(max=(n - 2).clamp(min=0))
    k = torch.where(sub, torch.where(drop, k_drop, k_keep), n)
    rank = key.argsort(1).argsort(1)
    keep = (rank < k[:, None]) & (key < 2.0)
    cands = cands.clamp(min=0)
    if pad_to > 0:
        extra = torch.randint(len(pair_ds), (len(ds), pad_to), device=dev)
        need = (pad_to - keep.sum(1)).clamp(min=0)
        ok = (
            (pair_ds[extra] != ds[:, None])
            & (pair_cat[extra] != pair_cat[true_pair][:, None])
            & (torch.arange(pad_to, device=dev)[None, :] < need[:, None])
        )
        cands = torch.cat([cands, extra], 1)
        keep = torch.cat([keep, ok], 1)
    return cands, keep, drop


def set_softmax_logits(
    image: Tensor,
    cand_text: Tensor,
    keep: Tensor,
    text_emb: Tensor,
    bg_emb: Tensor,
    bg_pick: Tensor | None,
    similarity: Callable[[Tensor, Tensor], Tensor],
    scale: Tensor | float = 1.0,
) -> Tensor:
    """``[R, C + 1]`` scaled scores of each row against its candidates, background last.

    ``cand_text`` ``[R, C]`` indexes ``text_emb`` (``[T, D]``, normalized); unkept
    candidates score -inf. The background column is ``bg_emb[bg_pick]`` per row, or the
    best of all ``bg_emb`` when ``bg_pick`` is None. Masking follows the scaling, so
    the scale's gradient never meets -inf.
    """
    sim = scale * similarity(image, text_emb)  # [R, T]
    scores = sim.gather(1, cand_text.clamp(min=0)).masked_fill(~keep, float("-inf"))
    bg = scale * similarity(image, bg_emb)  # [R, nbg]
    if bg_pick is None:
        bg_col = bg.max(1, keepdim=True).values
    else:
        bg_col = bg.gather(1, bg_pick[:, None])
    return torch.cat([scores, bg_col], 1)


def class_text_matrix(
    model: Aligner,
    view_emb: Tensor,
    class_views: list[list[int]],
    dims: int | None = None,
) -> Tensor:
    """One normalized embedding per class: the mean of its projected views."""
    projected = model.embed_text(view_emb, dims)
    return F.normalize(torch.stack([projected[v].mean(0) for v in class_views]), dim=-1)


def average_precision(scores: np.ndarray, relevant: np.ndarray) -> float:
    """AP of ranking ``scores`` descending against boolean ``relevant``."""
    order = np.argsort(-scores)
    hits = relevant[order]
    if not hits.any():
        return float("nan")
    precision = np.cumsum(hits) / (np.arange(len(hits)) + 1)
    return float((precision * hits).sum() / hits.sum())


def evaluate(
    image: Tensor,
    labels: np.ndarray,
    class_emb: Tensor,
    candidates: np.ndarray,
    similarity: Callable[[Tensor, Tensor], Tensor] | None = None,
) -> dict[str, float]:
    """Zero-shot classification and retrieval among ``candidates`` class indices."""
    sim = similarity or _dot
    scores = sim(image, class_emb[candidates]).cpu().numpy()  # [N, C]
    position = {c: i for i, c in enumerate(candidates)}
    target = np.array([position[c] for c in labels])
    ranks = (scores > scores[np.arange(len(target)), target][:, None]).sum(1)
    aps = [
        average_precision(scores[:, i], target == i)
        for i in range(len(candidates))
        if (target == i).any()
    ]
    per_class = [ranks[target == i] == 0 for i in np.unique(target)]
    return {
        "top1": float((ranks == 0).mean()),
        "top5": float((ranks < 5).mean()),
        "macro_top1": float(np.mean([p.mean() for p in per_class])),
        "retrieval_map": float(np.nanmean(aps)),
        "num_regions": len(target),
        "num_classes": len(candidates),
    }


def caption_retrieval(
    image: Tensor,
    text: Tensor,
    similarity: Callable[[Tensor, Tensor], Tensor] | None = None,
) -> dict[str, float]:
    """Text-to-image retrieval where text ``i`` describes image ``i``."""
    scores = (similarity or _dot)(image, text).T  # [N, N]
    ranks = (scores > scores.diagonal()[:, None]).sum(1).cpu().numpy()
    return {
        "recall_at_1": float((ranks < 1).mean()),
        "recall_at_10": float((ranks < 10).mean()),
        "median_rank": float(np.median(ranks) + 1),
        "num_images": len(ranks),
    }


def main() -> None:
    """Train and evaluate the aligner."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--emb_dir", default="", help="class regions from clipearth.embed"
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument(
        "--embedding", default="region_loc", choices=["region_loc", "region_student"]
    )
    parser.add_argument(
        "--captions",
        default="",
        help="comma-separated captions.jsonl files from the v2 pipeline's caption.py",
    )
    parser.add_argument(
        "--caption_chips",
        default="",
        help="comma-separated chips .npz files, one per --captions file",
    )
    parser.add_argument(
        "--class_boost",
        default="",
        help="REGEX=FACTOR: class regions whose dataset slug matches REGEX are drawn FACTOR "
        "times as often, e.g. to keep crop names' exposure when captions take batch space",
    )
    parser.add_argument(
        "--caption_weights",
        default="",
        help="comma-separated sampling weight per --captions file (default 1 each); a "
        "chip from a file with weight 0.3 is drawn 0.3x as often, e.g. to down-weight "
        "the cleaned GPT-4.1 descriptions. Retrieval is evaluated on the first file only.",
    )
    parser.add_argument("--osm_regions", default="", help="osm_regions.npz")
    parser.add_argument("--osm_texts", default="", help="osm_texts.jsonl")
    parser.add_argument(
        "--osm_weight",
        type=float,
        default=1.0,
        help="sampling weight of an OSM region relative to a class region; OSM regions "
        "share the class-region part of each batch",
    )
    parser.add_argument(
        "--pixels", default="", help="comma-separated pixel sample .npz files"
    )
    parser.add_argument(
        "--pixel_texts",
        default="",
        help="comma-separated texts .jsonl files, one per --pixels file",
    )
    parser.add_argument(
        "--pixel_weights",
        default="",
        help="comma-separated sampling weight per --pixels file, relative to a class "
        "region (default 1 each); pixel samples share the class-region part of each batch",
    )
    parser.add_argument(
        "--pixel_dataset_weights",
        default="",
        help="'REGEX=W;REGEX=W': multiply the draw weight of pixel samples whose dataset name "
        "matches REGEX (re.search; first match wins) by W; W=0 drops them from training",
    )
    parser.add_argument(
        "--pixel_dataset_temperature",
        type=float,
        default=1.0,
        help="within each --pixels file, scale each dataset's total draw weight from n_d to "
        "n_d**T (T=1 proportional, T=0 equal per dataset)",
    )
    parser.add_argument(
        "--class_weight",
        type=float,
        default=1.0,
        help="sampling weight of a class region (times --class_boost)",
    )
    parser.add_argument(
        "--context",
        action="store_true",
        help="with --native, the image side also takes each sample's 2.56 km context "
        "mean through a linear head per width",
    )
    parser.add_argument(
        "--distractors",
        default="",
        help="jsonl of {name, easy, hard[, skip]}: texts each class's region and pixel "
        "samples are scored against as extra negatives at the name level",
    )
    parser.add_argument(
        "--distractor_holdout",
        type=float,
        default=0.1,
        help="fraction of distractor classes, by name hash, left out of training",
    )
    parser.add_argument(
        "--mask_related",
        action="store_true",
        help="a batch text whose class has the sample's class key, or is related to it in "
        "--related, is neither a positive nor a negative for that sample",
    )
    parser.add_argument(
        "--related",
        default="",
        help="jsonl of {name, related: [{name, relation}]} (same/broader/narrower/overlapping)",
    )
    parser.add_argument(
        "--related_kinds",
        default="same,broader,narrower",
        help="relations of --related that are masked",
    )
    parser.add_argument(
        "--synonyms",
        default="",
        help="jsonl of {name, synonyms}: extra name-level texts of each class",
    )
    parser.add_argument(
        "--synonym_holdout_last",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="leave out each class's last synonym (when it has 2+) for evaluation",
    )
    parser.add_argument("--min_visibility", type=float, default=0.5)
    parser.add_argument(
        "--caption_holdout_frac",
        type=float,
        default=0.1,
        help="fraction of 5-degree cells whose chips are held out for evaluation",
    )
    parser.add_argument(
        "--caption_frac",
        type=float,
        default=0.5,
        help="share of each batch drawn from captions when class regions are also used",
    )
    parser.add_argument(
        "--quad_frac",
        type=float,
        default=0.3,
        help="share of caption samples that are quadrants rather than whole chips",
    )
    parser.add_argument("--levels", default="name,short,detailed")
    parser.add_argument("--text_model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument(
        "--text_cache", default="", help=".npz cache of text embeddings, shared by runs"
    )
    parser.add_argument("--text_prefix", default="")
    parser.add_argument("--text_dims", type=int, default=None)
    parser.add_argument("--text_linear", action="store_true")
    parser.add_argument(
        "--pair_latent",
        type=int,
        help="score pairs with Aligner's pair head: each side linear to this width",
    )
    parser.add_argument("--pair_hidden", type=int, default=256)
    parser.add_argument(
        "--pair_residual",
        action="store_true",
        help="with --native and --pair_latent: cosine plus a zero-initialized pair score",
    )
    parser.add_argument(
        "--text_layers", type=int, default=2, help="with --native: text MLP depth"
    )
    parser.add_argument(
        "--text_onnx_file",
        default="model_q4.onnx",
        help="with an onnx: text model; browsers need model_no_gather_q4.onnx",
    )
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--holdout_frac", type=float, default=0.1)
    parser.add_argument(
        "--holdout_eval",
        action="store_true",
        help="train on everything except the held-out splits (HOLDOUT_SPLITS), "
        "overriding --train_on_all, so they can be scored as unseen data",
    )
    parser.add_argument(
        "--train_on_all",
        action="store_true",
        help="train on every sample, held-out splits included; the logged held-out "
        "metrics then measure fit, not generalization",
    )
    parser.add_argument(
        "--split_spec",
        default="",
        help="JSON split spec (clipearth.splits): train without its held-out classes, "
        "held-out regions and their buffer, and score the first two; replaces the "
        "held-out datasets, osm_val, GEA-17 test and caption holdouts",
    )
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument(
        "--save_every",
        type=int,
        default=2000,
        help="write out_dir/checkpoint.pt every N steps (0: never); a rerun with "
        "the same out_dir resumes from it",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--native",
        action="store_true",
        help="score text against the raw image embedding (no image projection)",
    )
    parser.add_argument(
        "--matryoshka",
        default="",
        help="with --native, also train these leading dims, e.g. 64",
    )
    parser.add_argument(
        "--rd_vocab",
        default="",
        help="text file of unlabeled texts (one per line): a relational distillation term keeps the head's "
        "text-text similarity rows close to the frozen encoder's over random batches of them (KgCoOp/LASP-style)",
    )
    parser.add_argument("--rd_weight", type=float, default=0.0, help="weight of the --rd_vocab term")
    parser.add_argument("--rd_batch", type=int, default=512, help="texts per step for the --rd_vocab term")
    parser.add_argument("--rd_temp", type=float, default=0.05, help="softmax temperature of the --rd_vocab term")
    parser.add_argument(
        "--center",
        default="",
        help="with --native, npz of center_<dims> global mean unit vectors: score "
        "normalize(x - center) instead of x, here and in the Studio lab",
    )
    parser.add_argument(
        "--contrastive_weight",
        type=float,
        default=1.0,
        help="weight of the contrastive loss; 0 skips it (e.g. a set-softmax-only run)",
    )
    parser.add_argument(
        "--freeze_text",
        action="store_true",
        help="freeze the text projection (Aligner.text) at its initial value "
        "(random, or --init_from's)",
    )
    parser.add_argument(
        "--init_from",
        default="",
        help="aligner.pt of a trained head to start the Aligner from (same shape; ignored "
        "when resuming from out_dir/checkpoint.pt)",
    )
    parser.add_argument(
        "--closed_set",
        action="store_true",
        help="closed-set classifier baseline: a learned weight per training pixel category "
        "(exact category name, all --pixels files), cross-entropy over the categories; "
        "saved in aligner.pt as closed_set {names, weights}",
    )
    parser.add_argument(
        "--closed_set_weight",
        type=float,
        default=1.0,
        help="weight of the closed-set cross-entropy",
    )
    parser.add_argument(
        "--closed_set_init",
        default="text",
        choices=["text", "random", "residual"],
        help="text: start at the head's text embedding of the name, then free; random; "
        "residual: text(name) + a free delta (tied to the text tower)",
    )
    parser.add_argument(
        "--closed_set_within_dataset",
        action="store_true",
        help="closed-set softmax only over the categories of the sample's own dataset",
    )
    parser.add_argument(
        "--set_loss_weight",
        type=float,
        default=0.0,
        help="weight of the set softmax: each pixel sample scored against its dataset's "
        "class texts (random subsets) plus a background text, whose target is the "
        "background when the subset leaves the true class out",
    )
    parser.add_argument(
        "--set_levels", default="name", help="text levels the set softmax uses"
    )
    parser.add_argument(
        "--set_background_texts",
        default=SET_BACKGROUND_TEXTS,
        help="'|'-separated background texts; each row draws one",
    )
    parser.add_argument(
        "--set_subset_prob",
        type=float,
        default=0.5,
        help="probability that a row's candidates are a random subset of its dataset's classes",
    )
    parser.add_argument(
        "--set_drop_prob",
        type=float,
        default=0.5,
        help="given a subset, probability that it leaves out the true class (target background)",
    )
    parser.add_argument(
        "--set_pad_to",
        type=int,
        default=0,
        help="pad each row's candidates to this many with random classes of other datasets",
    )
    parser.add_argument(
        "--set_max_texts",
        type=int,
        default=64,
        help="cap on the texts per (dataset, category) at each set level",
    )
    parser.add_argument(
        "--set_sigmoid_weight",
        type=float,
        default=0.0,
        help="weight of the dataset-conditioned label set loss: each pixel sample against "
        "all training classes of its own (file, dataset) legend, per-pair sigmoid with a "
        "learned bias (0 = off, the old behaviour)",
    )
    parser.add_argument(
        "--set_sigmoid_init_bias",
        type=float,
        default=0.0,
        help="starting value of the set sigmoid's learned bias",
    )
    parser.add_argument(
        "--set_sigmoid_same_text",
        type=float,
        default=0.95,
        help="candidates whose frozen text embedding is at least this similar to the "
        "positive's are not negatives",
    )
    parser.add_argument(
        "--set_sigmoid_no_colabels",
        action="store_true",
        help="keep co-labels (other classes of the same location in the same dataset) as negatives",
    )
    parser.add_argument(
        "--set_eval",
        action="store_true",
        help="log within-dataset set metrics (on by default with --set_loss_weight or --closed_set)",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    levels = [lv for lv in args.levels.split(",") if lv]
    spec = SplitSpec.load(args.split_spec) if args.split_spec else None
    excluded = spec.held_names if spec else frozenset()
    if not (args.emb_dir or args.captions or args.osm_regions or args.pixels):
        parser.error("give --emb_dir, --captions, --osm_regions, --pixels, or several")
    if bool(args.osm_regions) != bool(args.osm_texts):
        parser.error("--osm_regions and --osm_texts go together")
    if args.context and not args.native:
        parser.error("--context needs --native")
    use_set = args.set_loss_weight > 0
    use_sig = args.set_sigmoid_weight > 0
    if (args.closed_set or use_set or use_sig) and not args.pixels:
        parser.error("--closed_set, --set_loss_weight and --set_sigmoid_weight need --pixels")
    if not (args.contrastive_weight > 0 or args.closed_set or use_set or use_sig):
        parser.error(
            "--contrastive_weight 0 needs --closed_set, --set_loss_weight or --set_sigmoid_weight"
        )
    set_eval = args.set_eval or args.closed_set or use_set or use_sig
    bg_texts = [t for t in args.set_background_texts.split("|") if t.strip()]
    if set_eval and not bg_texts:
        parser.error("--set_background_texts is empty")

    # One table of samples for both sources. A group is what shares texts: a class, a
    # chip or a quadrant. Texts are deduplicated by string across all groups.
    text_index: dict[str, int] = {}
    group_levels: list[dict[str, list[int]]] = []
    embeddings: list[np.ndarray] = []
    # Each sample's context mean (``--context``); its own embedding where none is stored.
    contexts: list[np.ndarray] = []
    sample_group: list[int] = []
    split: list[str] = []
    source: list[str] = []
    # Sampling weight and --captions file index (-1 for class regions) per sample.
    weight: list[float] = []
    origin: list[int] = []

    def add_group(by_level: dict[str, list[str]]) -> int:
        group_levels.append(
            {
                lv: [text_index.setdefault(t, len(text_index)) for t in texts]
                for lv, texts in by_level.items()
                if texts
            }
        )
        return len(group_levels) - 1

    class_names: list[str] = []
    labels = np.zeros(0, dtype=int)
    if args.emb_dir:
        data = load_regions(args.emb_dir, args.embedding)
        keep = np.array([norm_key(c) not in GENERIC_LABELS for c in data["class"]])
        data = {k: v[keep] for k, v in data.items()}
        unseen = np.array(
            [not spec and is_holdout(s, args.holdout_frac) for s in data["slug"]]
        )
        class_names = sorted(set(data["class"]))
        class_index = {c: i for i, c in enumerate(class_names)}
        labels = np.array([class_index[c] for c in data["class"]])
        visdesc = json.load(open(CATEGORIES)).get(VISDESC_KEY, {})
        class_group = [add_group(class_levels(n, visdesc)) for n in class_names]
        embeddings += list(data["embedding"])
        contexts += list(data["embedding"])
        sample_group += [class_group[i] for i in labels]
        if spec:
            split += list(
                spec.assign(
                    spec.held_mask(data["class"]),
                    data["lat"],
                    data["lon"],
                    data["split"],
                )
            )
        else:
            split += ["unseen" if u else str(s) for u, s in zip(unseen, data["split"])]
        source += ["class"] * len(labels)
        if args.class_boost:
            pattern, factor = args.class_boost.rsplit("=", 1)
            boosted = np.array([bool(re.search(pattern, s)) for s in data["slug"]])
            weight += list(np.where(boosted, float(factor), 1.0) * args.class_weight)
            logger.info(
                f"class boost x{factor}: {boosted.sum()} regions in "
                f"{len(set(data['slug'][boosted]))} datasets"
            )
        else:
            weight += [args.class_weight] * len(labels)
        origin += [-1] * len(labels)
        logger.info(
            f"class regions: {(np.array(split) == 'train').sum()} train, "
            f"{(np.array(split) == 'val').sum()} val, {unseen.sum()} unseen "
            f"({len(set(data['slug'][unseen]))} held-out datasets), "
            f"{len(class_names)} classes"
        )

    if args.captions:
        from olmoearth_pretrain.clipearth.captions import (
            geo_holdout,
            load_caption_samples,
        )

        caption_files = args.captions.split(",")
        chip_files = args.caption_chips.split(",")
        if len(caption_files) != len(chip_files):
            parser.error("--captions and --caption_chips need one file each")
        file_weights = (
            [float(w) for w in args.caption_weights.split(",")]
            if args.caption_weights
            else [1.0] * len(caption_files)
        )
        if len(file_weights) != len(caption_files):
            parser.error("--caption_weights needs one weight per --captions file")
        for file_index, (captions_path, chips_path) in enumerate(
            zip(caption_files, chip_files)
        ):
            for sample in load_caption_samples(
                chips_path, captions_path, args.min_visibility
            ):
                embeddings.append(sample["embedding"])
                contexts.append(sample["context"])
                sample_group.append(add_group(sample["levels"]))
                if spec:
                    texts = [t for ts in sample["levels"].values() for t in ts]
                    split.append(
                        HELD_CLASS
                        if any(spec.mentions_held(t) for t in texts)
                        else spec.location([sample["lat"]], [sample["lon"]])[0]
                    )
                else:
                    held = geo_holdout(
                        sample["lat"], sample["lon"], args.caption_holdout_frac
                    )
                    split.append("val_caption" if held else "train")
                source.append(sample["source"])
                weight.append(file_weights[file_index])
                origin.append(file_index)
        src = np.array(source)
        logger.info(
            f"caption samples: {(src == 'chip').sum()} chips, {(src == 'quad').sum()} "
            f"quadrants, {(np.array(split) == 'val_caption').sum()} held out by geography"
        )

    osm_categories: list[str] = []
    osm_labels = np.full(len(split), -1)
    if args.osm_regions:
        osm = load_osm_regions(args.osm_regions, args.osm_texts)
        osm_categories = sorted(set(osm["category"]))
        osm_index = {c: i for i, c in enumerate(osm_categories)}
        osm_labels = np.concatenate(
            [osm_labels, [osm_index[c] for c in osm["category"]]]
        )
        embeddings += list(osm["embedding"])
        contexts += list(osm["embedding"])
        sample_group += [add_group(levels_) for levels_ in osm["levels"]]
        if spec:
            osm["split"] = spec.assign(
                spec.held_mask(osm["category"]),
                osm["lat"],
                osm["lon"],
                np.full(len(osm["lat"]), "train"),
            )
        split += list(osm["split"])
        source += ["osm"] * len(osm["split"])
        weight += [args.osm_weight] * len(osm["split"])
        origin += [-1] * len(osm["split"])
        osm_views = [
            [
                text_index.setdefault(t, len(text_index))
                for t in (c, f"a satellite image of {c}")
            ]
            for c in osm_categories
        ]
        logger.info(
            f"osm regions: {(osm['split'] == 'train').sum()} train, "
            f"{(osm['split'] == 'osm_val').sum()} osm_val, {len(osm_categories)} categories"
        )

    pixel_files = [p for p in args.pixels.split(",") if p]
    pixel_names: list[str] = []
    # For the closed-set and set modes: (first sample index, dataset id, category id) per
    # --pixels file. A dataset is a (file, dataset name) pair; a category is an exact
    # category name across all files.
    pixel_meta: list[tuple[int, np.ndarray, np.ndarray]] = []
    ds_key: dict[tuple[int, str], int] = {}
    cat_key: dict[str, int] = {}
    # For --set_sigmoid_weight's co-labels: (first sample index, lat, lon) per --pixels file.
    pixel_locs: list[tuple[int, np.ndarray, np.ndarray]] = []
    if pixel_files:
        pixel_text_files = args.pixel_texts.split(",")
        if len(pixel_text_files) != len(pixel_files):
            parser.error("--pixels and --pixel_texts need one file each")
        pixel_weights = (
            [float(w) for w in args.pixel_weights.split(",")]
            if args.pixel_weights
            else [1.0] * len(pixel_files)
        )
        if len(pixel_weights) != len(pixel_files):
            parser.error("--pixel_weights needs one weight per --pixels file")
        # Pixels with the same texts, in any file, are one group, so one text is picked
        # for all of them in a batch rather than different views that would be negatives.
        group_of: dict[str, int] = {}
        for file_index, (pixels_path, texts_path) in enumerate(
            zip(pixel_files, pixel_text_files)
        ):
            pixels = load_pixel_samples(pixels_path, texts_path)
            n = len(pixels["split"])
            first_sample = len(split)
            embeddings += list(pixels["embedding"])
            contexts += list(pixels["context"])
            text_group = {}
            for text_id, by_level in pixels["texts"].items():
                key = json.dumps(by_level, sort_keys=True)
                if key not in group_of:
                    group_of[key] = add_group(by_level)
                text_group[text_id] = group_of[key]
            ids = np.fromiter(text_group, np.int64, len(text_group))
            groups = np.fromiter(text_group.values(), np.int64, len(text_group))
            order = np.argsort(ids)
            sample_group += list(
                groups[order][np.searchsorted(ids[order], pixels["text_id"])]
            )
            if spec:
                split += list(
                    spec.assign(
                        spec.held_mask(pixels["category_names"])[pixels["category"]],
                        pixels["lat"],
                        pixels["lon"],
                        np.full(n, "train"),
                    )
                )
            else:
                # Pixels of the held-out source datasets are "unseen", like their windows.
                split += [
                    "unseen" if s == "train" and is_holdout(d, args.holdout_frac) else s
                    for s, d in zip(pixels["split"], pixels["dataset"])
                ]
            source += ["pixel"] * n
            w = pixel_weights[file_index] * pixels["weight"]
            names, inverse = np.unique(pixels["dataset"], return_inverse=True)
            mult = np.ones(len(names))
            if args.pixel_dataset_temperature != 1.0:
                mass = np.bincount(inverse, weights=w, minlength=len(names))
                scale = np.where(mass > 0, mass ** args.pixel_dataset_temperature / np.maximum(mass, 1e-12), 0.0)
                mult *= scale * mass.sum() / max((scale * mass).sum(), 1e-12)
            ruled = np.zeros(len(names), bool)
            for rule in filter(None, args.pixel_dataset_weights.split(";")):
                pattern, value = rule.rsplit("=", 1)
                hit = np.array([re.search(pattern, d) is not None for d in names]) & ~ruled
                mult[hit] *= float(value)
                ruled |= hit
            if args.pixel_dataset_weights or args.pixel_dataset_temperature != 1.0:
                before = np.bincount(inverse, weights=w, minlength=len(names))
                after = before * mult
                logger.info(
                    f"pixel dataset weights {os.path.basename(pixels_path)}: "
                    f"{(mult == 0).sum()} of {len(names)} datasets dropped, "
                    f"draw share kept {after.sum() / max(before.sum(), 1e-12):.3f}; "
                    + ", ".join(f"{d} {b / before.sum():.4f}->{a / max(after.sum(), 1e-12):.4f}"
                                for d, b, a in zip(names, before, after) if abs(a / max(after.sum(), 1e-12) - b / before.sum()) > 0.002 or a == 0)
                )
            weight += list(w * mult[inverse])
            ds_ids = np.array(
                [ds_key.setdefault((file_index, str(d)), len(ds_key)) for d in names]
            )
            cat_ids = np.array(
                [cat_key.setdefault(str(c), len(cat_key)) for c in pixels["category_names"]]
            )
            pixel_meta.append(
                (first_sample, ds_ids[inverse], cat_ids[pixels["category"]])
            )
            if use_sig:
                pixel_locs.append((first_sample, pixels["lat"], pixels["lon"]))
            origin += [file_index] * n
            pixel_names.append(os.path.basename(pixels_path).removesuffix(".npz"))
            logger.info(f"pixel samples: {n} from {pixels_path}")

    split_a, source_a = np.array(split), np.array(source)
    if spec:
        for src in np.unique(source_a):
            in_src = split_a[source_a == src]
            logger.info(
                f"split spec, {src}: "
                + ", ".join(f"{s} {(in_src == s).sum()}" for s in np.unique(in_src))
            )
    weight_a, origin_a = np.array(weight), np.array(origin)
    group_a = np.array(sample_group)
    if args.synonyms:
        # Before the distractors, so a distractor equal to a synonym is dropped.
        add_synonyms(
            args.synonyms, group_levels, text_index, args.synonym_holdout_last, excluded
        )
    # Only class, OSM and pixel samples use their group's distractors.
    group_distractors = load_distractors(
        args.distractors, args.distractor_holdout, group_levels, text_index, excluded
    )
    takes_distractors = np.isin(source_a, ["class", "osm", "pixel"])
    if args.mask_related:
        group_key, text_key, related_codes, n_keys = load_related(
            args.related,
            group_levels,
            text_index,
            tuple(args.related_kinds.split(",")),
        )

    # Texts of the new modes, appended so the other text ids are unchanged.
    cat_names = list(cat_key)
    cat_text_ids = (
        np.array([text_index.setdefault(c, len(text_index)) for c in cat_names])
        if args.closed_set
        else np.zeros(0, int)
    )
    bg_text_ids = np.zeros(0, int)
    if set_eval:
        held_bg = [t for t in bg_texts if spec and spec.class_held(t)]
        if held_bg:
            parser.error(f"background texts name held-out classes: {held_bg}")
        bg_text_ids = np.array(
            [text_index.setdefault(t, len(text_index)) for t in bg_texts]
        )
    texts = [""] * len(text_index)
    for t, i in text_index.items():
        texts[i] = t
    logger.info(f"{len(group_levels)} groups, {len(texts)} unique texts")
    # Candidate texts per group and level, after falling back to the nearest level.
    candidates = [
        {
            lv: next((g[f] for f in LEVEL_FALLBACK.get(lv, (lv,)) if g.get(f)), [])
            for lv in levels
        }
        for g in group_levels
    ]

    device = torch.device(args.device)
    view_emb = torch.from_numpy(
        encode_texts(
            texts,
            args.text_model,
            args.device,
            args.text_prefix,
            args.text_dims,
            args.text_onnx_file,
            args.text_cache or None,
        )
    ).to(device)

    rd_emb = None
    if args.rd_vocab and args.rd_weight > 0:
        rd_texts = [t for t in open(args.rd_vocab).read().split("\n") if t.strip()]
        rd_emb = torch.from_numpy(
            encode_texts(
                rd_texts,
                args.text_model,
                args.device,
                args.text_prefix,
                args.text_dims,
                args.text_onnx_file,
                args.text_cache or None,
            )
        ).to(device)
        logger.info(f"relational distillation over {len(rd_texts)} texts, weight {args.rd_weight}")

    emb = np.stack(embeddings).astype(np.float32)
    del embeddings
    if spec:
        train = ~np.isin(split_a, SPLITS)
    elif args.holdout_eval:
        train = ~np.isin(split_a, HOLDOUT_SPLITS)
    elif args.train_on_all:
        train = np.ones(len(split_a), bool)
    else:
        train = split_a == "train"
    # Native mode scores raw embeddings, as a search over stored embeddings would.
    mean = np.zeros_like(emb[0]) if args.native else emb[train].mean(0)
    image = torch.from_numpy(emb - mean).to(device)
    model = Aligner(
        image.shape[1],
        view_emb.shape[1],
        args.dim,
        args.hidden,
        args.native,
        args.text_linear,
        [int(d) for d in args.matryoshka.split(",") if d] + [emb.shape[1]]
        if args.context
        else None,
        args.pair_latent,
        args.pair_hidden,
        args.pair_residual,
        args.text_layers,
    ).to(device)
    prefixes: list[int | None] = [None] + [
        int(d) for d in args.matryoshka.split(",") if d and args.native
    ]
    if args.center and not args.native:
        parser.error("--center needs --native")
    center = load_center(args.center) if args.center else {}
    # The image side each prefix trains and is scored on.
    images = {
        dims: native_view(
            image,
            dims,
            torch.from_numpy(center[dims or image.shape[1]]).to(device)
            if center
            else None,
        )
        if args.native
        else image
        for dims in prefixes
    }
    # The context side of each prefix, viewed as the image side is.
    context_views = {}
    if args.context:
        context = torch.from_numpy(np.stack(contexts).astype(np.float32)).to(device)
        context_views = {
            dims: native_view(
                context,
                dims,
                torch.from_numpy(center[dims or context.shape[1]]).to(device)
                if center
                else None,
            )
            for dims in prefixes
        }
    del contexts

    def project(dims: int | None, rows: Tensor | np.ndarray | None = None) -> Tensor:
        """Image-side embeddings at ``dims`` of all samples, or of ``rows``."""
        x = images[dims] if rows is None else images[dims][rows]
        c = context_views.get(dims)
        if c is not None and rows is not None:
            c = c[rows]
        return model.embed_image(x, dims, c)

    if args.init_from:
        model.load_state_dict(
            torch.load(args.init_from, map_location=device, weights_only=False)[
                "state_dict"
            ]
        )
        logger.info(f"aligner initialized from {args.init_from}")
    if args.freeze_text:
        for p in model.text.parameters():
            p.requires_grad_(False)
        logger.info("text projection frozen")

    # Pixel datasets and categories (closed-set and set modes). A "pair" is a (dataset,
    # category) with training samples; held-out classes never have any (their samples
    # are held_class), and names the split spec holds are dropped again here.
    extra_modules = nn.ModuleDict()
    closed: ClosedSet | None = None
    pair_codes = np.zeros(0, np.int64)
    if pixel_meta and set_eval:
        n_all, n_cat, n_ds = len(split_a), max(len(cat_names), 1), len(ds_key)
        sample_ds = np.full(n_all, -1)
        sample_cat = np.full(n_all, -1)
        for first, d_ids, c_ids in pixel_meta:
            sample_ds[first : first + len(d_ids)] = d_ids
            sample_cat[first : first + len(c_ids)] = c_ids
        held_cat = np.array(
            [bool(spec and spec.class_held(c)) or not c.strip() for c in cat_names]
            or [True]
        )
        pair_rows = train & (sample_ds >= 0) & ~held_cat[sample_cat.clip(min=0)]
        codes = sample_ds.astype(np.int64) * n_cat + sample_cat
        pair_codes = np.unique(codes[pair_rows])
        pair_ds, pair_cat = pair_codes // n_cat, pair_codes % n_cat
        at = np.searchsorted(pair_codes, codes).clip(max=len(pair_codes) - 1)
        # Every sample whose (dataset, category) has training samples, held_location included.
        sample_pair = np.where(
            (sample_ds >= 0) & (pair_codes[at] == codes), at, -1
        )
        ds_start = np.searchsorted(pair_ds, np.arange(n_ds))
        ds_count = np.bincount(pair_ds, minlength=n_ds)
        cols = np.arange(max(ds_count.max(), 1))
        cand_table = np.where(
            cols[None, :] < ds_count[:, None], ds_start[:, None] + cols[None, :], -1
        )
        pair_pos = np.arange(len(pair_codes)) - ds_start[pair_ds]
        logger.info(
            f"set tables: {n_ds} datasets ({(ds_count == 1).sum()} with one class), "
            f"{len(pair_codes)} (dataset, category) pairs, up to {len(cols)} per dataset, "
            f"{held_cat.sum()} held/empty category names never used"
        )
        cand_table_t = torch.from_numpy(cand_table).to(device)
        pair_ds_t = torch.from_numpy(pair_ds).to(device)
        pair_cat_t = torch.from_numpy(pair_cat).to(device)
        pair_pos_t = torch.from_numpy(pair_pos).to(device)
        sample_ds_t = torch.from_numpy(sample_ds).to(device)
        sample_pair_t = torch.from_numpy(sample_pair).to(device)

        # Texts of each pair per set level: the level's texts (after the level fallback)
        # of every group with training samples of the pair, at most --set_max_texts.
        set_levels = [lv for lv in args.set_levels.split(",") if lv]
        n_groups = len(group_levels)
        combos = np.unique(
            sample_pair[pair_rows].astype(np.int64) * n_groups + group_a[pair_rows]
        )
        table_rng = np.random.default_rng(args.seed + 2)
        pair_text_t: dict[str, Tensor] = {}
        pair_ntext_t: dict[str, Tensor] = {}
        for lv in set_levels:
            lists: list[list[int]] = [[] for _ in range(len(pair_codes))]
            for code in combos.tolist():
                p, g = divmod(code, n_groups)
                gl = group_levels[g]
                lists[p] += next(
                    (gl[f] for f in LEVEL_FALLBACK.get(lv, (lv,)) if gl.get(f)), []
                )
            lists = [list(dict.fromkeys(x)) for x in lists]
            capped = sum(len(x) > args.set_max_texts for x in lists)
            lists = [
                x
                if len(x) <= args.set_max_texts
                else table_rng.choice(x, args.set_max_texts, replace=False).tolist()
                for x in lists
            ]
            width = max(max(map(len, lists), default=1), 1)
            table = np.full((len(lists), width), -1)
            for p, x in enumerate(lists):
                table[p, : len(x)] = x
            pair_text_t[lv] = torch.from_numpy(table).to(device)
            pair_ntext_t[lv] = torch.from_numpy(np.array(list(map(len, lists)))).to(
                device
            )
            logger.info(
                f"set level {lv}: {np.mean(list(map(len, lists))):.2f} texts per pair, "
                f"{sum(not x for x in lists)} pairs without texts, {capped} capped"
            )
        bg_ids_t = torch.from_numpy(bg_text_ids).to(device)

        if args.closed_set:
            closed_cats = np.flatnonzero(
                np.bincount(sample_cat[pair_rows], minlength=n_cat) > 0
            )
            closed_names = [cat_names[c] for c in closed_cats]
            closed_of_cat = np.full(n_cat, -1)
            closed_of_cat[closed_cats] = np.arange(len(closed_cats))
            sample_closed = np.where(
                sample_cat >= 0, closed_of_cat[sample_cat.clip(min=0)], -1
            )
            ds_closed = np.zeros((n_ds, len(closed_cats)), bool)
            ds_closed[pair_ds, closed_of_cat[pair_cat]] = True
            ds_closed_t = torch.from_numpy(ds_closed).to(device)
            closed_name_emb = view_emb[torch.from_numpy(cat_text_ids[closed_cats]).to(device)]
            with torch.no_grad():
                text_init = model.text(closed_name_emb)
            if args.closed_set_init == "random":
                norm = text_init.norm(dim=-1).mean()
                text_init = F.normalize(torch.randn_like(text_init), dim=-1) * norm
            closed = ClosedSet(text_init, args.closed_set_init).to(device)
            extra_modules["closed"] = closed
            no_train = sum(
                1 for c in range(len(cat_names)) if not held_cat[c] and closed_of_cat[c] < 0
            )
            logger.info(
                f"closed set: {len(closed_cats)} categories ({args.closed_set_init} init"
                f"{', within dataset' if args.closed_set_within_dataset else ''}); "
                f"{held_cat.sum()} held/empty names and {no_train} names without "
                "training samples left out"
            )
        if use_sig:
            # Legends: a dataset's classes with drawable training samples (draw weight > 0,
            # so datasets zeroed by --pixel_dataset_weights have no legend and never a row).
            drawable = pair_rows & (weight_a[: len(sample_pair)] > 0) & (sample_pair >= 0)
            pair_drawable = (
                np.bincount(sample_pair[drawable], minlength=len(pair_codes)) > 0
            )
            pair_drawable_t = torch.from_numpy(pair_drawable).to(device)
            sample_sig = np.where(drawable, sample_pair, -1)
            sample_sig_t = torch.from_numpy(sample_sig).to(device)
            pair_count = np.bincount(sample_pair[drawable], minlength=len(pair_codes))
            ds_name = {v: k for k, v in ds_key.items()}
            legends_out = {}
            for d in range(n_ds):
                members = [p for p in range(ds_start[d], ds_start[d] + ds_count[d]) if pair_drawable[p]]
                if not members:
                    continue
                file_index, dname = ds_name[d]
                legends_out[f"{pixel_names[file_index]}::{dname}"] = {
                    cat_names[pair_cat[p]]: int(pair_count[p]) for p in members
                }
            with open(os.path.join(args.out_dir, "set_sigmoid_legends.json"), "w") as f:
                json.dump(legends_out, f, indent=1, sort_keys=True)
            sizes = np.array([len(v) for v in legends_out.values()])
            logger.info(
                f"set sigmoid legends: {len(legends_out)} (file, dataset) legends with drawable "
                f"training samples, {int(pair_drawable.sum())} classes, size median "
                f"{np.median(sizes) if len(sizes) else 0:.0f} max {sizes.max() if len(sizes) else 0}, "
                f"{int((sizes == 1).sum())} single-class (no negatives); "
                f"{int(drawable.sum())} drawable samples"
            )
            # Co-labels: other classes of the same location (rounded to 1e-6 degrees) in the
            # same dataset, e.g. a multi-label GEA point or another year's label. Not negatives.
            colabels: dict[int, np.ndarray] = {}
            if not args.set_sigmoid_no_colabels:
                for first, lat, lon in pixel_locs:
                    idx = first + np.arange(len(lat))
                    ok = sample_pair[idx] >= 0
                    idx, la, lo = idx[ok], lat[ok], lon[ok]
                    key = np.stack(
                        [
                            sample_ds[idx].astype(np.int64),
                            np.round(la * 1e6).astype(np.int64),
                            np.round(lo * 1e6).astype(np.int64),
                        ],
                        1,
                    )
                    _, loc = np.unique(key, axis=0, return_inverse=True)
                    loc = loc.ravel()
                    lp = np.unique(np.stack([loc, sample_pair[idx]], 1), axis=0)
                    n_pairs = np.bincount(lp[:, 0], minlength=loc.max() + 1 if len(loc) else 0)
                    multi = n_pairs > 1
                    start = np.searchsorted(lp[:, 0], np.arange(len(n_pairs)))
                    for i in np.flatnonzero(multi[loc]):
                        l_ = loc[i]
                        co = lp[start[l_] : start[l_] + n_pairs[l_], 1]
                        colabels[int(idx[i])] = co[co != sample_pair[idx[i]]]
                logger.info(
                    f"set sigmoid co-labels: {len(colabels)} samples share a location with "
                    "another class of their dataset"
                )
            has_colabel = np.zeros(len(sample_pair), bool)
            has_colabel[list(colabels)] = True
            sig_bias = nn.ParameterDict(
                {
                    str(dims or 0): nn.Parameter(
                        torch.tensor(float(args.set_sigmoid_init_bias), device=device)
                    )
                    for dims in prefixes
                }
            )
            extra_modules["set_sigmoid_bias"] = sig_bias
        logger.info(
            f"losses: contrastive x{args.contrastive_weight}"
            + (f", closed set x{args.closed_set_weight}" if args.closed_set else "")
            + (
                f", set softmax x{args.set_loss_weight} (levels {set_levels}, subset "
                f"{args.set_subset_prob}, drop {args.set_drop_prob}, pad {args.set_pad_to}, "
                f"backgrounds {bg_texts})"
                if use_set
                else ""
            )
            + (
                f", set sigmoid x{args.set_sigmoid_weight} (levels {set_levels}, init bias "
                f"{args.set_sigmoid_init_bias}, same text >= {args.set_sigmoid_same_text}, "
                f"co-labels {'kept' if args.set_sigmoid_no_colabels else 'excluded'})"
                if use_sig
                else ""
            )
        )

    if use_sig:
        # The set sigmoid's biases take no weight decay (a calibration offset, not a weight).
        sig_ids = {id(p) for p in extra_modules["set_sigmoid_bias"].parameters()}
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": list(model.parameters())
                    + [p for p in extra_modules.parameters() if id(p) not in sig_ids]
                },
                {
                    "params": list(extra_modules["set_sigmoid_bias"].parameters()),
                    "weight_decay": 0.0,
                },
            ],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(extra_modules.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.05
    )

    pools = {
        name: np.flatnonzero(train & (source_a == name))
        for name in ("class", "chip", "quad")
    }
    # OSM regions and pixel samples are drawn with the class regions, by weight.
    pools["class"] = np.flatnonzero(
        train & np.isin(source_a, ["class", "osm", "pixel"])
    )
    caption_frac = args.caption_frac if len(pools["class"]) else 1.0
    if not len(pools["chip"]) and not len(pools["quad"]):
        caption_frac = 0.0
    quad_frac = args.quad_frac if len(pools["chip"]) else 1.0
    if not len(pools["quad"]):
        quad_frac = 0.0

    # Drawing probability within each pool, in proportion to the sample weights.
    draw_p = {k: weight_a[v] / weight_a[v].sum() for k, v in pools.items() if len(v)}
    for k in ("chip", "quad"):
        if k in draw_p and len(set(origin_a[pools[k]])) > 1:
            share = {
                int(o): float(draw_p[k][origin_a[pools[k]] == o].sum())
                for o in np.unique(origin_a[pools[k]])
            }
            logger.info(f"{k} draws by --captions file: {share}")
    if "class" in draw_p:
        region_source = source_a[pools["class"]]
        share = {
            str(name): float(draw_p["class"][region_source == name].sum())
            for name in np.unique(region_source)
        }
        for o, name in enumerate(pixel_names):
            share[name] = float(
                draw_p["class"][
                    (region_source == "pixel") & (origin_a[pools["class"]] == o)
                ].sum()
            )
        logger.info(f"region draws by source: {share}")

    def draw_batch() -> np.ndarray:
        n_caption = round(args.batch_size * caption_frac)
        n_quad = round(n_caption * quad_frac)
        counts = {
            "class": args.batch_size - n_caption,
            "quad": n_quad,
            "chip": n_caption - n_quad,
        }
        parts = [draw(k, n) for k, n in counts.items() if n and len(pools[k])]
        return np.concatenate(parts)

    # rng.choice(replace=False, p=...) costs O(pool) per call, ~0.25 s for 10M pixel
    # samples; inverse-CDF draws with repeats redrawn sample the same distribution.
    draw_cdf = {k: np.cumsum(p) for k, p in draw_p.items()}

    def draw(pool: str, n: int) -> np.ndarray:
        """``n`` distinct samples of ``pool`` by weight (all of it if smaller)."""
        if n >= len(pools[pool]):
            return pools[pool]
        cdf = draw_cdf[pool]
        picked = np.zeros(0, dtype=int)
        while len(picked) < n:
            u = rng.random(n - len(picked)) * cdf[-1]
            new = np.searchsorted(cdf, u, side="right").clip(max=len(cdf) - 1)
            picked = np.unique(np.concatenate([picked, new]))
        return pools[pool][picked]

    def level_texts(batch: np.ndarray, level: str) -> tuple[np.ndarray, np.ndarray]:
        """Pick one text of ``level`` per group in the batch.

        Returns the unique text ids and each sample's index into them.
        """
        groups, inverse = np.unique(group_a[batch], return_inverse=True)
        picked = np.array(
            [
                cands[rng.integers(len(cands))]
                if (cands := candidates[g][level])
                else -1
                for g in groups
            ]
        )[inverse]
        return np.unique(picked, return_inverse=True)

    class_mask = source_a == "class"
    class_split = np.where(class_mask, split_a, "")
    labels_all = np.full(len(split_a), -1)
    labels_all[: len(labels)] = labels
    # Class groups were added first, so they are the first len(class_names) groups.
    class_views = [
        [i for lv in ("name", "short", "detailed") for i in g.get(lv, [])]
        for g in group_levels[: len(class_names)]
    ]

    # Fit only: a fixed subset of each --pixels file against the first-level texts in it.
    pixel_eval = []
    eval_rng = np.random.default_rng(args.seed + 1)
    # "<file>_held" scores only the held-out splits (unseen data under --holdout_eval);
    # with --split_spec, "<file>_held_class" and "<file>_held_location" score each.
    held_masks = (
        [(f"_{s}", split_a == s) for s in (HELD_CLASS, HELD_LOCATION)]
        if spec
        else [("_held", np.isin(split_a, HOLDOUT_SPLITS))]
    )
    for o, name in enumerate(pixel_names):
        in_file = (source_a == "pixel") & (origin_a == o)
        for label, mask in [(name, in_file)] + [
            (name + suffix, in_file & held) for suffix, held in held_masks
        ]:
            rows = np.flatnonzero(mask)
            rows = rows[[bool(candidates[g][levels[0]]) for g in group_a[rows]]]
            if not len(rows):
                continue
            rows = np.sort(eval_rng.choice(rows, min(len(rows), 5000), replace=False))
            first = [candidates[g][levels[0]][0] for g in group_a[rows]]
            text_ids, target = np.unique(first, return_inverse=True)
            pixel_eval.append((label, rows, text_ids, target))

    # The samples scored below; only these are projected at each evaluation.
    val_rows = np.flatnonzero(class_split == "val")
    unseen_rows = np.flatnonzero(class_split == (HELD_CLASS if spec else "unseen"))
    held = np.flatnonzero(
        (split_a == "val_caption") & (source_a == "chip") & (origin_a == 0)
    )
    scored_rows = np.unique(
        np.concatenate(
            [val_rows, unseen_rows, held] + [rows for _, rows, _, _ in pixel_eval]
        )
    ).astype(int)

    def run_eval() -> dict:
        model.eval()
        metrics: dict = {}
        with torch.no_grad():
            for dims in prefixes:
                suffix = f"_{dims}" if dims else ""
                scored = project(dims, scored_rows)

                def projected_rows(rows: np.ndarray) -> Tensor:
                    return scored[np.searchsorted(scored_rows, rows)]

                if class_names:
                    seen_classes = np.unique(
                        labels_all[(class_split == "train") | (class_split == "val")]
                    )
                    class_emb = class_text_matrix(model, view_emb, class_views, dims)
                    metrics["val" + suffix] = evaluate(
                        projected_rows(val_rows),
                        labels_all[val_rows],
                        class_emb,
                        seen_classes,
                        model.similarity,
                    )
                    if len(unseen_rows):
                        metrics["unseen" + suffix] = evaluate(
                            projected_rows(unseen_rows),
                            labels_all[unseen_rows],
                            class_emb,
                            np.unique(labels_all[unseen_rows]),
                            model.similarity,
                        )
                if len(held):
                    for lv in levels:
                        with_text = [i for i in held if candidates[group_a[i]][lv]]
                        first = [candidates[group_a[i]][lv][0] for i in with_text]
                        if len(with_text) > 1:
                            metrics[f"caption_{lv}{suffix}"] = caption_retrieval(
                                projected_rows(np.array(with_text)),
                                model.embed_text(view_emb[first], dims),
                                model.similarity,
                            )
                for name, rows, text_ids, target in pixel_eval:
                    metrics[name + suffix] = evaluate(
                        projected_rows(rows),
                        target,
                        model.embed_text(view_emb[text_ids], dims),
                        np.arange(len(text_ids)),
                        model.similarity,
                    )
                if len(pair_codes):
                    for name, rows, _, _ in pixel_eval:
                        if name.endswith(f"_{HELD_CLASS}"):
                            continue  # held classes have no training pairs
                        r = rows[sample_pair[rows] >= 0]
                        if len(r):
                            metrics["set_" + name + suffix] = set_metrics(
                                projected_rows(r), r, dims
                            )
                        if closed is not None:
                            r = rows[sample_closed[rows] >= 0]
                            if len(r):
                                metrics["closed_" + name + suffix] = closed_metrics(
                                    projected_rows(r), r, dims
                                )
            osm_val = np.flatnonzero((source_a == "osm") & (split_a == "osm_val"))
            if len(osm_val):
                for dims in prefixes:
                    suffix = f"_{dims}" if dims else ""
                    category_emb = class_text_matrix(model, view_emb, osm_views, dims)
                    candidates_val = np.unique(osm_labels[osm_val])
                    projected = project(dims, osm_val)
                    metrics["osm_val" + suffix] = evaluate(
                        projected,
                        osm_labels[osm_val],
                        category_emb,
                        candidates_val,
                        model.similarity,
                    )
                    scores = model.similarity(projected, category_emb).cpu().numpy()
                    metrics["osm_val_category_ap" + suffix] = {
                        osm_categories[c]: average_precision(
                            scores[:, c], osm_labels[osm_val] == c
                        )
                        for c in candidates_val
                    }
            if class_names:
                class_train = class_split == "train"
                val = class_split == "val"
                prototypes = torch.zeros(
                    len(class_names), image.shape[1], device=device
                )
                prototypes.index_add_(
                    0,
                    torch.from_numpy(labels_all[class_train]).to(device),
                    image[torch.from_numpy(class_train).to(device)],
                )
                prototypes = F.normalize(prototypes, dim=-1)
                # Only val regions of classes that have training regions can be scored.
                scorable = np.flatnonzero(val)[
                    np.isin(labels_all[val], labels_all[class_train])
                ]
                metrics["val_prototype"] = evaluate(
                    F.normalize(image[scorable], dim=-1),
                    labels_all[scorable],
                    prototypes,
                    np.unique(labels_all[class_train]),
                )
        model.train()
        return metrics

    def closed_loss(batch: np.ndarray) -> Tensor:
        """Closed-set cross-entropy of the batch's pixel samples of training categories."""
        assert closed is not None
        rows = batch[sample_closed[batch] >= 0]
        if not len(rows):
            return torch.zeros((), device=device)
        target = torch.from_numpy(sample_closed[rows]).to(device)
        weights = closed.weights(model, closed_name_emb)
        outside = (
            ~ds_closed_t[torch.from_numpy(sample_ds[rows]).to(device)]
            if args.closed_set_within_dataset
            else None
        )
        out = []
        for dims in prefixes:
            logits = closed.scale() * model.similarity(
                project(dims, rows), F.normalize(weights[:, :dims], dim=-1)
            )
            if outside is not None:
                logits = logits.masked_fill(outside, float("-inf"))
            out.append(F.cross_entropy(logits, target))
        return sum(out) / len(out)

    def set_loss(batch: np.ndarray) -> Tensor:
        """Set softmax of the batch's pixel samples against their datasets' classes + background."""
        rows_t = torch.from_numpy(batch[sample_pair[batch] >= 0]).to(device)
        if not len(rows_t):
            return torch.zeros((), device=device)
        true_pair = sample_pair_t[rows_t]
        pos = pair_pos_t[true_pair]
        cands, keep, drop = sample_candidate_sets(
            cand_table_t,
            sample_ds_t[rows_t],
            pos,
            true_pair,
            pair_ds_t,
            pair_cat_t,
            args.set_subset_prob,
            args.set_drop_prob,
            args.set_pad_to,
        )
        cols = torch.arange(cands.shape[1], device=device)
        is_true = (cols[None, :] == pos[:, None]) & ~drop[:, None]
        target = torch.where(drop, cands.shape[1], pos)
        bg_pick = torch.randint(len(bg_ids_t), (len(rows_t),), device=device)
        scale = model.logit_scale.exp().clamp(max=100)
        out = []
        for lv in set_levels:
            # One text per pair in play this step, as level_texts picks one per group.
            used = torch.unique(torch.cat([cands[keep], true_pair]))
            n_text = pair_ntext_t[lv][used]
            pick = (torch.rand(len(used), device=device) * n_text).long()
            tid = pair_text_t[lv][used, pick.clamp(max=pair_text_t[lv].shape[1] - 1)]
            tid = tid.masked_fill(n_text == 0, -1)
            loc = torch.searchsorted(used, cands).clamp(max=len(used) - 1)
            cand_tid = tid[loc]
            true_tid = tid[torch.searchsorted(used, true_pair)]
            # A candidate with the true class's text would be a positive scored as a negative.
            k = keep & (used[loc] == cands) & (cand_tid >= 0)
            k &= ~((cand_tid == true_tid[:, None]) & ~is_true)
            ok = true_tid >= 0
            if not ok.any():
                continue
            texts_u, text_of_used = torch.unique(tid.clamp(min=0), return_inverse=True)
            cand_text = text_of_used[loc]
            for dims in prefixes:
                logits = set_softmax_logits(
                    project(dims, rows_t[ok]),
                    cand_text[ok],
                    k[ok],
                    model.embed_text(view_emb[texts_u], dims),
                    model.embed_text(view_emb[bg_ids_t], dims),
                    bg_pick[ok],
                    model.similarity,
                    scale,
                )
                out.append(F.cross_entropy(logits, target[ok]))
        return sum(out) / len(out) if out else torch.zeros((), device=device)

    sig_stats: dict = {}

    def set_sigmoid_loss(batch: np.ndarray) -> Tensor:
        """Dataset-conditioned label set loss (``--set_sigmoid_weight``).

        Each drawable pixel sample against all drawable training classes of its own
        (file, dataset) legend: z = scale * sim + b (a learned bias per prefix width),
        softplus(-z_pos) + mean over the negatives of softplus(z_neg). Negatives leave out
        the true class, candidates whose text (this step's pick, one per class as
        ``level_texts`` picks one per group) is nearly identical to the positive's in the
        frozen text space, and the sample's co-labels. Rows without a negative add nothing.
        """
        rows = batch[sample_sig[batch] >= 0]
        if not len(rows):
            return torch.zeros((), device=device)
        rows_t = torch.from_numpy(rows).to(device)
        true_pair = sample_sig_t[rows_t]
        cands = cand_table_t[sample_ds_t[rows_t]]
        keep = (cands >= 0) & pair_drawable_t[cands.clamp(min=0)]
        is_true = cands == true_pair[:, None]
        co_rows = np.flatnonzero(has_colabel[rows])
        if len(co_rows):
            cands_np = cands.cpu().numpy()
            drop = np.zeros(cands_np.shape, bool)
            for r in co_rows:
                drop[r] = np.isin(cands_np[r], colabels[int(rows[r])])
            keep &= ~torch.from_numpy(drop).to(device)
        cands = cands.clamp(min=0)
        scale = model.logit_scale.exp().clamp(max=100)
        out = []
        stats = []
        for lv in set_levels:
            used = torch.unique(torch.cat([cands[keep], true_pair]))
            n_text = pair_ntext_t[lv][used]
            pick = (torch.rand(len(used), device=device) * n_text).long()
            tid = pair_text_t[lv][used, pick.clamp(max=pair_text_t[lv].shape[1] - 1)]
            tid = tid.masked_fill(n_text == 0, -1)
            texts_u, text_of_used = torch.unique(tid.clamp(min=0), return_inverse=True)
            loc = torch.searchsorted(used, cands).clamp(max=len(used) - 1)
            true_loc = torch.searchsorted(used, true_pair)
            cand_text = text_of_used[loc]
            true_text = text_of_used[true_loc]
            frozen = view_emb[texts_u]
            same = (frozen @ frozen.T)[true_text[:, None], cand_text] >= args.set_sigmoid_same_text
            k = keep & (used[loc] == cands) & (tid[loc] >= 0)
            negative = k & ~is_true & ~same
            ok = (tid[true_loc] >= 0) & negative.any(1)
            if not ok.any():
                continue
            negative = negative[ok]
            for dims in prefixes:
                sim = scale * model.similarity(
                    project(dims, rows_t[ok]), model.embed_text(view_emb[texts_u], dims)
                )
                z = sim + sig_bias[str(dims or 0)]
                z_pos = z.gather(1, true_text[ok][:, None]).squeeze(1)
                z_cand = z.gather(1, cand_text[ok])
                per_row = F.softplus(-z_pos) + (F.softplus(z_cand) * negative).sum(
                    1
                ) / negative.sum(1)
                out.append(per_row.mean())
                with torch.no_grad():
                    best_neg = z_cand.masked_fill(~negative, float("-inf")).max(1).values
                    stats.append(
                        (
                            float(per_row.mean()),
                            float((z_pos > best_neg).float().mean()),
                            int(ok.sum()),
                            float((negative.sum(1) + 1).float().mean()),
                        )
                    )
        if stats:
            sig_stats.update(
                loss=float(np.mean([x[0] for x in stats])),
                top1=float(np.mean([x[1] for x in stats])),
                rows=float(np.mean([x[2] for x in stats])),
                candidates=float(np.mean([x[3] for x in stats])),
                bias={k: float(v.detach()) for k, v in sig_bias.items()},
            )
        return sum(out) / len(out) if out else torch.zeros((), device=device)

    def set_metrics(image: Tensor, rows: np.ndarray, dims: int | None) -> dict:
        """Each row against its dataset's training classes plus the best background text.

        Classes use the first text of the first set level. top1: the true class wins (background included); top1_nobg: among the classes
        only; bg_false: the background wins although the true class is listed;
        bg_recall_dropped: the background wins once the true class is left out.
        """
        pair_tid = pair_text_t[set_levels[0]][:, 0]
        rows_t = torch.from_numpy(rows).to(device)
        true_pair = sample_pair_t[rows_t]
        has = (pair_tid[true_pair] >= 0).cpu().numpy()
        rows_t, true_pair = rows_t[has], true_pair[has]
        image = image[torch.from_numpy(has).to(image.device)]
        pos = pair_pos_t[true_pair]
        cands = cand_table_t[sample_ds_t[rows_t]]
        keep = (cands >= 0) & (pair_tid[cands.clamp(min=0)] >= 0)
        scores = set_softmax_logits(
            image,
            cands.clamp(min=0),
            keep,
            model.embed_text(view_emb[pair_tid.clamp(min=0)], dims),
            model.embed_text(view_emb[bg_ids_t], dims),
            None,
            model.similarity,
        )
        bg_col = scores.shape[1] - 1
        win = scores.argmax(1)
        dropped = scores.clone()
        dropped[torch.arange(len(pos), device=device), pos] = float("-inf")
        return {
            "top1": float((win == pos).float().mean()),
            "top1_nobg": float((scores[:, :-1].argmax(1) == pos).float().mean()),
            "bg_false": float((win == bg_col).float().mean()),
            "bg_recall_dropped": float((dropped.argmax(1) == bg_col).float().mean()),
            "mean_classes": float(keep.sum(1).float().mean()),
            "num_regions": int(len(pos)),
        }

    def closed_metrics(image: Tensor, rows: np.ndarray, dims: int | None) -> dict:
        """The closed-set weights vs the head's text of the same names, among the rows' categories."""
        assert closed is not None
        target = sample_closed[rows]
        present = np.unique(target)
        weights = F.normalize(
            closed.weights(model, closed_name_emb)[:, :dims], dim=-1
        )
        return {
            "weights": evaluate(image, target, weights, present, model.similarity),
            "text": evaluate(
                image,
                target,
                model.embed_text(closed_name_emb, dims),
                present,
                model.similarity,
            ),
        }

    history = []
    start = 1
    ckpt_path = os.path.join(args.out_dir, "checkpoint.pt")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        schedule.load_state_dict(ckpt["schedule"])
        rng.bit_generator.state = ckpt["rng"]
        torch.set_rng_state(ckpt["torch_rng"])
        history = ckpt["history"]
        if "extra" in ckpt:
            extra_modules.load_state_dict(ckpt["extra"])
        start = ckpt["step"] + 1
        logger.info(f"resumed from {ckpt_path} at step {ckpt['step']}")
    for step in range(start, args.steps + 1):
        batch = draw_batch()
        batch_t = torch.from_numpy(batch).to(device)
        scale = model.logit_scale.exp().clamp(max=100)
        losses = []
        # --contrastive_weight 0 skips the contrastive loss (and its text draws).
        for level in levels if args.contrastive_weight > 0 else []:
            unique_texts, targets = level_texts(batch, level)
            keep = unique_texts[targets] >= 0
            level_rows = batch
            if not keep.all():
                # Groups with no text at any level sit out this level.
                unique_texts, targets = np.unique(
                    unique_texts[targets][keep], return_inverse=True
                )
                level_batch = batch_t[torch.from_numpy(keep).to(device)]
                level_rows = batch[keep]
            else:
                level_batch = batch_t
            targets_t = torch.from_numpy(targets).to(device)
            negatives = negative_mask = None
            if group_distractors.shape[1] and level == "name":
                ids = group_distractors[group_a[level_rows]]
                ids[~takes_distractors[level_rows]] = -1
                # A distractor already among the batch's classes is scored there.
                ids[np.isin(ids, unique_texts)] = -1
                extra, inverse = np.unique(ids[ids >= 0], return_inverse=True)
                if len(extra):
                    mask = np.zeros((len(level_rows), len(extra)), bool)
                    mask[np.nonzero(ids >= 0)[0], inverse] = True
                    negative_mask = torch.from_numpy(mask).to(device)
                    negatives = extra
            exclude = None
            if args.mask_related:
                row_key = group_key[group_a[level_rows]][:, None]
                col_key = text_key[unique_texts][None, :]
                related = (row_key == col_key) | np.isin(
                    row_key * n_keys + col_key, related_codes
                )
                related &= (row_key >= 0) & (col_key >= 0)
                related[np.arange(len(targets)), targets] = False
                exclude = torch.from_numpy(related).to(device)
            for dims in prefixes:
                losses.append(
                    contrastive_loss(
                        project(dims, level_batch),
                        model.embed_text(view_emb[unique_texts], dims),
                        targets_t,
                        scale,
                        None
                        if negatives is None
                        else model.embed_text(view_emb[negatives], dims),
                        negative_mask,
                        exclude,
                        model.similarity,
                    )
                )
        loss = sum(losses) / len(losses) if losses else torch.zeros((), device=device)
        if args.contrastive_weight != 1.0:
            loss = args.contrastive_weight * loss
        if closed is not None:
            loss = loss + args.closed_set_weight * closed_loss(batch)
        if use_set:
            loss = loss + args.set_loss_weight * set_loss(batch)
        if use_sig:
            loss = loss + args.set_sigmoid_weight * set_sigmoid_loss(batch)
        if rd_emb is not None:
            pick = torch.randint(len(rd_emb), (args.rd_batch,), device=device)
            raw = rd_emb[pick]
            head = F.normalize(model.embed_text(raw), dim=-1)
            off = ~torch.eye(len(pick), dtype=torch.bool, device=device)
            target = torch.softmax((raw @ raw.T)[off].view(len(pick), -1) / args.rd_temp, dim=1)
            logp = torch.log_softmax((head @ head.T)[off].view(len(pick), -1) / args.rd_temp, dim=1)
            loss = loss + args.rd_weight * F.kl_div(logp, target, reduction="batchmean")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % args.eval_every == 0 or step == args.steps:
            metrics = run_eval()
            history.append(
                {
                    "step": step,
                    "loss": float(loss),
                    **metrics,
                    **({"set_sigmoid": dict(sig_stats)} if use_sig else {}),
                }
            )
            logger.info(json.dumps(history[-1]))
        if args.save_every and step % args.save_every == 0 and step < args.steps:
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(),
                    "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "history": history,
                    **({"extra": extra_modules.state_dict()} if len(extra_modules) else {}),
                    "step": step,
                },
                ckpt_path + ".tmp",
            )
            os.replace(ckpt_path + ".tmp", ckpt_path)

    def modes_export() -> dict:
        """aligner.pt entries of the closed-set and set modes (none otherwise)."""
        out: dict = {}
        if closed is not None:
            with torch.no_grad():
                weights = closed.weights(model, closed_name_emb)
            out["closed_set"] = {
                "names": closed_names,
                "weights": weights.detach().float().cpu().numpy(),
                "scale": float(closed.scale()),
                "init": args.closed_set_init,
                "within_dataset": args.closed_set_within_dataset,
            }
        if use_set:
            out["set_loss"] = {"background_texts": bg_texts}
        if use_sig:
            out["set_sigmoid"] = {
                "weight": args.set_sigmoid_weight,
                "bias": {k: float(v.detach()) for k, v in sig_bias.items()},
            }
        return out

    torch.save(
        {
            "state_dict": model.state_dict(),
            "image_mean": mean,
            "center": center,
            "class_names": class_names,
            "osm_categories": osm_categories,
            "args": vars(args),
            **modes_export(),
        },
        os.path.join(args.out_dir, "aligner.pt"),
    )
    json.dump(history, open(os.path.join(args.out_dir, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
