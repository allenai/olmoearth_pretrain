"""Score text-as-a-modality models (scripts/vnext/text_pretrain/text_modality.py).

These models have no text head: text enters as ``text_emb``, a label's EmbeddingGemma
embedding projected onto the table's PCA basis (data/text_embedding.py). A class name
becomes a query by the same route, then one of two paths:

  decoder:  the frozen target projection of one pixel holding the name's vector, which
            is what the decoder learned to predict; images are scored by the decoder's
            text_emb prediction at each pixel.
  textonly: the encoder's location tokens for a tile holding only the name's vector,
            averaged; images are scored by the same encoder's image-only location tokens.

``head.json``'s ``text_modality`` entry ({"checkpoint", "path", "table_dir"}) selects
this in ``evals.terramesh.score.sentence_encoder``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable

import numpy as np
import torch

from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue

PATHS = ("decoder", "textonly")
TILE = 16
PATCH = 4
LOCATION_PATCH = 2
# The latent-MIM loss's temperature (0.1), as the logit scale for the relative score.
SCALE = 10.0


def text_vectors(texts: list[str], table_dir: str, device: str) -> np.ndarray:
    """[N, DIM] unit text_emb vectors for arbitrary texts, as the table's labels got theirs."""
    from sentence_transformers import SentenceTransformer

    meta = json.load(open(os.path.join(table_dir, "meta.json")))
    gemma = json.load(open(os.path.join(meta["vocab_dir"], "meta.json")))
    model = SentenceTransformer(gemma["model"], device=device)
    emb = model.encode(
        texts, prompt_name=gemma["prompt_name"], convert_to_numpy=True
    ).astype(np.float64)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    pca = np.load(os.path.join(table_dir, "pca.npz"))
    v = (emb - pca["mean"]) @ pca["components"].T
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def with_text_emb(
    sample: MaskedOlmoEarthSample, values: torch.Tensor, mask_value: MaskValue
) -> MaskedOlmoEarthSample:
    """``sample`` plus a text_emb field ([B, H, W, 1, DIM]) under one mask value."""
    mask = torch.full(
        (*values.shape[:3], 1, 1),
        mask_value.value,
        dtype=torch.int64,
        device=values.device,
    )
    return sample._replace(text_emb=values, text_emb_mask=mask)


def text_only_sample(
    vectors: torch.Tensor, size: int, timestamps: torch.Tensor
) -> MaskedOlmoEarthSample:
    """One size × size tile per vector, every pixel holding it, and nothing else."""
    values = vectors[:, None, None, None, :].expand(-1, size, size, 1, -1).contiguous()
    empty = MaskedOlmoEarthSample(
        timestamps=timestamps[None].expand(len(vectors), -1, -1).contiguous()
    )
    return with_text_emb(empty, values, MaskValue.ONLINE_ENCODER)


def decode_text(model: torch.nn.Module, sample: MaskedOlmoEarthSample) -> torch.Tensor:
    """[B, H, W, D] unit decoder predictions of text_emb at every pixel of image tiles.

    ``sample`` holds the image modalities only. One encoder pass; then one decoder pass
    per pixel offset within the PATCH × PATCH cell, with the queries shifted onto that
    pixel as in pixel-target training.
    """
    from olmoearth_pretrain.nn.pixel_targets import offsets_to_query_shift
    from olmoearth_pretrain.nn.utils import unpack_encoder_output

    s2 = sample.sentinel2_l2a
    assert s2 is not None
    b, h, w = s2.shape[:3]
    dim = model.target_encoder.patch_embeddings.per_modality_embeddings["text_emb"][
        "text_emb__0"
    ].proj.out_features
    zeros = torch.zeros(b, h, w, 1, 64, device=s2.device)
    x = with_text_emb(sample, zeros, MaskValue.DECODER)
    out = model.encoder(x, patch_size=PATCH, location_query_patch_size=LOCATION_PATCH)
    out.pop("token_norm_stats", None)
    latent, _, kwargs = unpack_encoder_output(out)
    kwargs.pop("student_location_tokens", None)
    grid = torch.empty(b, h, w, dim, device=zeros.device)
    hp, wp = h // PATCH, w // PATCH
    for r in range(PATCH):
        for c in range(PATCH):
            offsets = torch.tensor([r, c], device=zeros.device).expand(b, hp, wp, 2)
            decoded = model.decoder(
                latent,
                timestamps=x.timestamps,
                patch_size=PATCH,
                query_pixel_shift=offsets_to_query_shift(offsets, PATCH),
                **kwargs,
            )
            grid[:, r::PATCH, c::PATCH] = decoded.text_emb.reshape(
                b, hp, wp, dim
            ).float()
    return torch.nn.functional.normalize(grid, dim=-1)


def query_vectors(
    model: torch.nn.Module,
    path: str,
    vectors: np.ndarray,
    timestamps: np.ndarray,
    batch: int = 64,
) -> np.ndarray:
    """[N, D] unit query vectors for text_emb vectors, on ``path``."""
    from olmoearth_pretrain.nn.utils import unpack_encoder_output

    device = next(model.parameters()).device
    ts = torch.from_numpy(timestamps).to(device)
    out = []
    for i in range(0, len(vectors), batch):
        v = torch.from_numpy(vectors[i : i + batch]).to(device)
        with torch.no_grad():
            if path == "decoder":
                x = text_only_sample(v, 1, ts)
                target = model.target_encoder(x, patch_size=1)
                tokens, _, _ = unpack_encoder_output(target)
                q = tokens.text_emb.reshape(len(v), -1).float()
            else:
                x = text_only_sample(v, TILE, ts)
                enc = model.encoder(
                    x, patch_size=PATCH, location_query_patch_size=LOCATION_PATCH
                )
                q = enc["location_tokens"].float().mean(dim=(1, 2))
        out.append(torch.nn.functional.normalize(q, dim=-1).cpu().numpy())
    return np.concatenate(out)


def query_encoder(info: dict) -> Callable[[list[str]], np.ndarray]:
    """``sentence_encoder`` for a head.json with a ``text_modality`` entry."""
    from olmoearth_pretrain.evals.terramesh.embed import load

    cfg = info["text_modality"]
    assert cfg["path"] in PATHS, cfg["path"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(cfg["checkpoint"]).to(device).eval()
    timestamps = np.array(cfg["timestamps"], dtype=np.int64)

    def encode(texts: list[str]) -> np.ndarray:
        v = text_vectors(texts, cfg["table_dir"], device)
        return query_vectors(model, cfg["path"], v, timestamps)

    return encode
