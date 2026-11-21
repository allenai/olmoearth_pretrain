"""The ``text_emb`` modality: each labelled pixel's text embedding, as a model input or target.

A table (``table.npy``, [labels, DIM] float32 unit rows) maps every label of a label
vocabulary to a DIM-channel text embedding: the vocabulary's EmbeddingGemma embeddings
projected onto their top DIM principal components (fit without the held-out labels, so the
basis carries nothing of them) and made unit length. At load time a window's ``text_label``
raster, after the text holdout, becomes ``text_emb``: each pixel takes one label, from the
first of its channels present in an order drawn per sample, so a sample's map is consistent
(land cover everywhere one sample, OSM where it exists the next). Unlabelled pixels are
MISSING_VALUE in every channel.
"""

from __future__ import annotations

import json
import os

import numpy as np

from olmoearth_pretrain.data.constants import MISSING_VALUE

DIM = 64


class TextEmbeddingTable:
    """Label id -> DIM-channel unit text embedding."""

    def __init__(self, table: np.ndarray):
        """Wrap a [labels, DIM] table."""
        self.table = table.astype(np.float32)

    @classmethod
    def load(cls, path: str) -> TextEmbeddingTable:
        """Load ``table.npy`` from a table dir."""
        return cls(np.load(os.path.join(path, "table.npy")))

    def raster(
        self, text_label: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray | None:
        """[H, W, 1, DIM] from a [H, W, 1, CHANNELS] label raster, or None if no pixel has a label."""
        ids = text_label[:, :, 0, :]
        present = ids != MISSING_VALUE
        if not present.any():
            return None
        order = rng.permutation(ids.shape[-1])
        first = np.argmax(present[..., order], axis=-1)
        chosen = np.take_along_axis(ids[..., order], first[..., None], axis=-1)[..., 0]
        labelled = present.any(axis=-1)
        out = np.full(
            (*ids.shape[:2], 1, self.table.shape[1]), MISSING_VALUE, np.float32
        )
        out[labelled, 0] = self.table[chosen[labelled].astype(np.int64)]
        return out


def build_table(
    vocab_dir: str, holdout_spec: str, out_dir: str, dim: int = DIM
) -> None:
    """Write ``table.npy`` and ``meta.json`` for a vocabulary, the PCA fit without held labels."""
    from olmoearth_pretrain.data.text_holdout import TextHoldout
    from olmoearth_pretrain.data.text_labels import LabelVocabulary

    emb = np.load(os.path.join(vocab_dir, "embeddings.npy")).astype(np.float64)
    held = TextHoldout.load(holdout_spec).held_label_ids(
        LabelVocabulary.load(vocab_dir)
    )
    fit = np.delete(emb, held, axis=0)
    mean = fit.mean(axis=0)
    _, s, vt = np.linalg.svd(fit - mean, full_matrices=False)
    projected = (emb - mean) @ vt[:dim].T
    table = projected / np.linalg.norm(projected, axis=1, keepdims=True)
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "table.npy"), table.astype(np.float32))
    np.savez(os.path.join(out_dir, "pca.npz"), mean=mean, components=vt[:dim])
    variance = float((s[:dim] ** 2).sum() / (s**2).sum())
    meta = {
        "vocab_dir": vocab_dir,
        "holdout_spec": holdout_spec,
        "dim": dim,
        "labels": len(emb),
        "fit_labels": len(fit),
        "variance_kept": round(variance, 4),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def main() -> None:
    """Build a table: ``python -m olmoearth_pretrain.data.text_embedding <vocab> <spec> <out>``."""
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("vocab_dir")
    p.add_argument("holdout_spec")
    p.add_argument("out_dir")
    p.add_argument("--dim", type=int, default=DIM)
    a = p.parse_args()
    build_table(a.vocab_dir, a.holdout_spec, a.out_dir, a.dim)


if __name__ == "__main__":
    main()
