"""Contrastive alignment of the location-token grid with text.

Captions: each crop overlaps a few caption cells (see data/captions.py). The head
averages the location tokens over each (sample, cell), projects them to the text dim and
runs a symmetric InfoNCE against those cells' caption embeddings across the microbatch.

Labels (optional): pixels carry label ids (see data/text_labels.py). The tokens of each
(sample, label) are averaged the same way and classified among the microbatch's labels
plus random distractors from the vocabulary, through the same projection, so captions
and labels share one text space.

Either way, texts nearly identical to the positive ("almost all open water", "water"
and "open water") are not used as negatives.

Label set loss (optional, ``label_set_weight`` > 0; off by default): each (sample, channel,
label) is also scored against the other names of its own source legend only (legends.json,
one name set per source dataset), with a per-pair sigmoid and a learned bias (or a softmax
over the legend), so the head learns to separate the classes of one legend, as the held-out
evals use it. See familyb/setloss/NOTES.md in the piper-text-work session.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.caption_embeddings import CaptionEmbeddings
from olmoearth_pretrain.data.captions import GRID, patch_caption_keys
from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.data.text_holdout import TextHoldout
from olmoearth_pretrain.data.text_labels import CHANNELS, LabelVocabulary


@dataclass
class TextAlignmentHeadConfig(Config):
    """Configuration for the text alignment head.

    Args:
        embeddings_dir: Output of caption_embeddings (embeddings.npy and meta.json).
        text_dim: Matryoshka dim the caption embeddings are truncated to.
        weight: Loss weight.
        init_temperature: Starting softmax temperature; learned from there.
        same_text_threshold: Texts at least this similar to the positive are not
            negatives.
        label_vocab_dir: Embedded label vocabulary (names.json, embeddings.npy) for the
            text_label targets; None trains on captions only.
        label_weight: Weight of the label loss.
        num_label_distractors: Vocabulary labels drawn as extra negatives per microbatch.
        text_holdout_spec: Split spec (data/text_holdout.py) whose held-out labels are
            never drawn as distractors.
        project_text: Map the text into the location-token space with an MLP instead of
            projecting the tokens into the text space; the tokens are used as they are.
        text_hidden: Hidden width of that MLP.
        pair_latent: If set, score (token, text) pairs instead of taking a cosine: each
            side is mapped linearly to this width, the two are concatenated and two
            layers (``pair_hidden`` wide) give the pair's logit.
        pair_hidden: Hidden width of the pair scorer.
        label_set_weight: Weight of the label set loss; 0 (the default) leaves it out and
            the head exactly as without it.
        label_set_loss: "sigmoid" (per (group, legend name) binary loss with a learned
            bias; positive and mean negative terms weigh equally) or "softmax" (cross
            entropy over the legend).
        label_set_legends: legends.json (LabelLegends); None reads it from
            ``label_vocab_dir``.
        label_set_init_bias: Starting value of the sigmoid's learned bias.
    """

    embeddings_dir: str
    text_dim: int = 768
    weight: float = 1.0
    init_temperature: float = 0.07
    same_text_threshold: float = 0.95
    label_vocab_dir: str | None = None
    label_weight: float = 0.1
    num_label_distractors: int = 1024
    text_holdout_spec: str | None = None
    project_text: bool = False
    text_hidden: int = 1024
    pair_latent: int | None = None
    pair_hidden: int = 256
    label_set_weight: float = 0.0
    label_set_loss: str = "sigmoid"
    label_set_legends: str | None = None
    label_set_init_bias: float = 0.0

    def build(self, embedding_dim: int) -> TextAlignmentHead:
        """Build the head for a location-token grid of width ``embedding_dim``."""
        labels = (
            LabelEmbeddings(self.label_vocab_dir, self.text_dim, self.text_holdout_spec)
            if self.label_vocab_dir is not None
            else None
        )
        legends = None
        if self.label_set_weight > 0:
            if labels is None or self.label_vocab_dir is None:
                raise ValueError("label_set_weight > 0 needs label_vocab_dir")
            legends = LabelLegends(
                self.label_set_legends
                or os.path.join(self.label_vocab_dir, "legends.json"),
                labels,
                vocab_dir=self.label_vocab_dir,
            )
        return TextAlignmentHead(
            embeddings=CaptionEmbeddings(self.embeddings_dir, self.text_dim),
            embedding_dim=embedding_dim,
            weight=self.weight,
            init_temperature=self.init_temperature,
            same_text_threshold=self.same_text_threshold,
            labels=labels,
            label_weight=self.label_weight,
            num_label_distractors=self.num_label_distractors,
            text_hidden=self.text_hidden if self.project_text else None,
            pair_latent=self.pair_latent,
            pair_hidden=self.pair_hidden,
            label_set_weight=self.label_set_weight,
            legends=legends,
            label_set_loss=self.label_set_loss,
            label_set_init_bias=self.label_set_init_bias,
        )


class LabelEmbeddings:
    """A label vocabulary's embeddings, held in memory: [labels, dim] unit vectors."""

    def __init__(
        self, path: str, dim: int | None = None, holdout_spec: str | None = None
    ):
        """Read ``embeddings.npy`` and ``meta.json``; ``dim`` truncates (Matryoshka).

        With ``holdout_spec``, its held-out labels are left out of ``distractor_ids``.
        """
        self.meta = json.load(open(os.path.join(path, "meta.json")))
        table = np.load(os.path.join(path, "embeddings.npy")).astype(np.float32)
        table = table[:, : dim or table.shape[1]]
        self.table = torch.from_numpy(
            table / np.linalg.norm(table, axis=1, keepdims=True)
        )
        self.dim = self.table.shape[1]
        keep = np.ones(len(table), bool)
        if holdout_spec is not None:
            vocab = LabelVocabulary.load(path)
            keep[TextHoldout.load(holdout_spec).held_label_ids(vocab)] = False
        self.distractor_ids = torch.from_numpy(np.flatnonzero(keep))

    def __len__(self) -> int:
        """The number of labels."""
        return len(self.table)

    def get(self, ids: Tensor) -> Tensor:
        """Embeddings of ``ids`` on their device."""
        if self.table.device != ids.device:
            self.table = self.table.to(ids.device)
        return self.table[ids]


class LabelLegends:
    """Per-source label sets for the label set loss, held in memory.

    ``legends.json`` (familyb/setloss/scripts/build_legends.py) lists, for every source
    dataset the run trains on, the vocabulary ids its text_label can carry (``ids``), the
    text_label channels it writes (``channels``), its kept training samples (``count``)
    and optionally, per name, the kept samples that carry it (``weights``, aligned with
    ``ids``; else ``count / len(ids)``). The batch carries no source id, so each
    (sample, channel, label) group is assigned the legend that contains the label, is
    allowed on that channel and holds the most of that (sample, channel)'s labels; ties go
    to the legend whose samples carry the label most often.
    """

    def __init__(
        self, path: str, labels: LabelEmbeddings, vocab_dir: str | None = None
    ):
        """Read ``path``; refuses a file made for another vocabulary or naming held labels."""
        doc = json.load(open(path))
        vocab_size = len(labels)
        if doc["vocab_size"] != vocab_size:
            raise ValueError(f"{path}: vocab size {doc['vocab_size']} != {vocab_size}")
        if vocab_dir is not None and "names_sha1" in doc:
            names = open(os.path.join(vocab_dir, "names.json"), "rb").read()
            if hashlib.sha1(names).hexdigest() != doc["names_sha1"]:
                raise ValueError(f"{path} was built for another names.json")
        legends = doc["legends"]
        self.keys = [lg["key"] for lg in legends]
        self.member = torch.zeros(len(legends), vocab_size, dtype=torch.bool)
        self.channels = torch.zeros(len(legends), CHANNELS, dtype=torch.bool)
        weight = torch.zeros(len(legends), vocab_size)
        for k, lg in enumerate(legends):
            self.member[k, lg["ids"]] = True
            self.channels[k, lg["channels"]] = True
            weight[k, lg["ids"]] = torch.tensor(
                lg.get("weights") or [lg["count"] / len(lg["ids"])] * len(lg["ids"]),
                dtype=torch.float32,
            )
        # Labels that are never distractors (held out by the text holdout) are never legend names.
        held = torch.ones(vocab_size, dtype=torch.bool)
        held[labels.distractor_ids] = False
        if (self.member & held).any():
            raise ValueError(f"{path} names held-out labels")
        # [legends, labels] in [0, 1): only breaks ties between equal integer overlaps.
        self.prior = weight.log1p() / (weight.log1p().max() + 1)

    def __len__(self) -> int:
        """The number of legends."""
        return len(self.keys)

    def to(self, device: torch.device) -> LabelLegends:
        """Move the tables to ``device`` (in place)."""
        if self.member.device != device:
            self.member = self.member.to(device)
            self.channels = self.channels.to(device)
            self.prior = self.prior.to(device)
        return self

    def assign(self, ids: Tensor, slot: Tensor, num_slots: int) -> Tensor:
        """Legend index of each group, or -1 if no legend has its label on its channel.

        Args:
            ids: [G] label ids.
            slot: [G] sample * CHANNELS + channel of each group.
            num_slots: Number of (sample, channel) slots.
        """
        self.to(ids.device)
        present = torch.zeros(
            num_slots, self.member.shape[1], dtype=torch.float32, device=ids.device
        )
        present[slot, ids] = 1.0
        overlap = present @ self.member.float().T  # [slots, legends]
        allowed = self.member[:, ids].T & self.channels[:, slot % CHANNELS].T
        score = (overlap[slot] + self.prior[:, ids].T).masked_fill(
            ~allowed, float("-inf")
        )
        legend = score.argmax(dim=1)
        return torch.where(allowed.any(dim=1), legend, torch.full_like(legend, -1))


def text_mlp(text_dim: int, hidden: int, embedding_dim: int) -> nn.Sequential:
    """Text embeddings into the location-token space."""
    return nn.Sequential(
        nn.Linear(text_dim, hidden), nn.GELU(), nn.Linear(hidden, embedding_dim)
    )


class PairScorer(nn.Module):
    """Logits for every (token, text) pair: Linear on each side, concat, two layers."""

    def __init__(self, embedding_dim: int, text_dim: int, latent: int, hidden: int):
        """Initialize the scorer."""
        super().__init__()
        self.image = nn.Linear(embedding_dim, latent)
        self.text = nn.Linear(text_dim, latent)
        self.hidden = nn.Linear(2 * latent, hidden)
        self.out = nn.Linear(hidden, 1)

    def _scores(self, image: Tensor, text: Tensor) -> Tensor:
        # hidden([a; b]) = W_a a + W_b b + c, so the [N, K, hidden] layer is a broadcast sum.
        latent = self.image.out_features
        w = self.hidden.weight
        a = self.image(image) @ w[:, :latent].T + self.hidden.bias
        b = self.text(text) @ w[:, latent:].T
        return self.out(F.gelu(a[:, None, :] + b[None, :, :])).squeeze(-1)

    def forward(self, image: Tensor, text: Tensor) -> Tensor:
        """[N, D] tokens and [K, dim] texts -> [N, K] logits."""
        image, text = image.float(), text.float()
        if torch.is_grad_enabled():
            return checkpoint(self._scores, image, text, use_reentrant=False)
        return self._scores(image, text)


class TextAlignmentHead(nn.Module):
    """Linear projection of pooled location tokens and a learned temperature.

    With ``text_hidden``, the tokens are left as they are and an MLP maps the text into
    their space instead. With ``pair_latent``, a PairScorer gives the logits.
    """

    def __init__(
        self,
        embeddings: CaptionEmbeddings,
        embedding_dim: int,
        weight: float = 1.0,
        init_temperature: float = 0.07,
        same_text_threshold: float = 0.95,
        labels: LabelEmbeddings | None = None,
        label_weight: float = 0.1,
        num_label_distractors: int = 1024,
        text_hidden: int | None = None,
        pair_latent: int | None = None,
        pair_hidden: int = 256,
        label_set_weight: float = 0.0,
        legends: LabelLegends | None = None,
        label_set_loss: str = "sigmoid",
        label_set_init_bias: float = 0.0,
    ):
        """Initialize the head."""
        super().__init__()
        self.embeddings = embeddings
        self.labels = labels
        if labels is not None and labels.dim != embeddings.dim:
            raise ValueError(f"label dim {labels.dim} != caption dim {embeddings.dim}")
        if text_hidden is None:
            self.proj: nn.Module = nn.Linear(embedding_dim, embeddings.dim)
            self.text_proj: nn.Module | None = None
        else:
            self.proj = nn.Identity()
            self.text_proj = text_mlp(embeddings.dim, text_hidden, embedding_dim)
        self.pair: PairScorer | None = None
        if pair_latent is not None:
            self.proj = nn.Identity()
            self.pair = PairScorer(
                embedding_dim, embeddings.dim, pair_latent, pair_hidden
            )
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / init_temperature)))
        # The pair scorer sets its own scale; an unused trainable scale would trip DDP.
        self.log_scale.requires_grad_(self.pair is None)
        self.weight = weight
        self.same_text_threshold = same_text_threshold
        self.label_weight = label_weight
        self.num_label_distractors = num_label_distractors
        if label_set_loss not in ("sigmoid", "softmax"):
            raise ValueError(f"label_set_loss {label_set_loss!r}")
        self.label_set_weight = label_set_weight
        self.label_set_loss = label_set_loss
        self.legends = legends
        if label_set_weight > 0:
            if legends is None or labels is None:
                raise ValueError("label_set_weight > 0 needs labels and legends")
            # Only created when used, so heads without the set loss keep their state dict.
            if label_set_loss == "sigmoid":
                self.label_set_bias = nn.Parameter(torch.tensor(label_set_init_bias))

    def forward(
        self,
        pooled: Tensor,
        text: Tensor,
        targets: Tensor | None = None,
        candidate_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Weighted loss and metrics for pooled tokens [N, D].

        Without ``targets``, ``text`` [N, dim] holds each row's caption: symmetric
        InfoNCE. With ``targets`` [N], ``text`` [K, dim] holds candidate labels and
        each row is classified among them. With ``candidate_mask`` [N, K] as well, the
        label set loss: each row against only its own candidates.
        """
        text = text.float()
        scale = self.log_scale.float().exp().clamp(max=100.0)
        if self.pair is not None:
            logits = self.pair(pooled, text)
        else:
            image = F.normalize(self.proj(pooled).float(), dim=-1)
            mapped = text
            if self.text_proj is not None:
                mapped = F.normalize(
                    self.text_proj(text.to(pooled.dtype)).float(), dim=-1
                )
            logits = scale * image @ mapped.T
        if targets is not None and candidate_mask is not None:
            return self._label_set_loss(logits, text, targets, candidate_mask)
        if targets is not None:
            return self._label_loss(logits, text, targets)
        n = len(text)
        same = (text @ text.T >= self.same_text_threshold) & ~torch.eye(
            n, dtype=torch.bool, device=text.device
        )
        logits = logits.masked_fill(same, float("-inf"))
        target = torch.arange(n, device=text.device)
        loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
        metrics = {
            "text/loss": loss.detach(),
            "text/top1": (logits.argmax(dim=1) == target).float().mean().detach(),
            "text/temperature": (1 / scale).detach(),
            "text/cells": torch.tensor(float(n), device=text.device),
        }
        return self.weight * loss, metrics

    def _label_loss(
        self, logits: Tensor, candidates: Tensor, targets: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        same = (candidates[targets] @ candidates.T >= self.same_text_threshold) & (
            torch.arange(len(candidates), device=targets.device) != targets[:, None]
        )
        logits = logits.masked_fill(same, float("-inf"))
        loss = F.cross_entropy(logits, targets)
        metrics = {
            "text/label_loss": loss.detach(),
            "text/label_top1": (logits.argmax(dim=1) == targets)
            .float()
            .mean()
            .detach(),
            "text/labels": torch.tensor(float(len(targets)), device=targets.device),
        }
        return self.label_weight * loss, metrics

    def _label_set_loss(
        self, logits: Tensor, candidates: Tensor, targets: Tensor, mask: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Each row against its legend: ``mask`` [N, K] marks the row's candidates.

        The target is the positive; the other masked candidates, except texts nearly
        identical to the target, are negatives. Rows without a negative add nothing.
        """
        cols = torch.arange(len(candidates), device=targets.device)
        is_target = cols[None, :] == targets[:, None]
        same = candidates[targets] @ candidates.T >= self.same_text_threshold
        negative = mask & ~same & ~is_target
        has = negative.any(dim=1)
        rows = has.sum().clamp(min=1)
        if self.label_set_loss == "sigmoid":
            z = logits + self.label_set_bias.float()
            positive = F.softplus(-z.gather(1, targets[:, None]).squeeze(1))
            negatives = (F.softplus(z) * negative).sum(1) / negative.sum(1).clamp(min=1)
            per_row = positive + negatives
        else:
            z = logits.masked_fill(~(negative | is_target), float("-inf"))
            per_row = F.cross_entropy(z, targets, reduction="none")
        loss = (per_row * has).sum() / rows
        chosen = logits.masked_fill(~(negative | is_target), float("-inf"))
        top1 = ((chosen.argmax(dim=1) == targets) & has).sum() / rows
        metrics = {
            "text/set_loss": loss.detach(),
            "text/set_top1": top1.detach(),
            "text/set_groups": has.sum().float().detach(),
            "text/set_candidates": ((negative.sum(1) + 1) * has).sum().detach() / rows,
        }
        if self.label_set_loss == "sigmoid":
            metrics["text/set_bias"] = self.label_set_bias.detach().float()
        return self.label_set_weight * loss, metrics


def pool_caption_cells(
    location_tokens: Tensor, caption_cell: Tensor, embeddings: CaptionEmbeddings
) -> tuple[Tensor, Tensor]:
    """Mean location token and caption embedding of each (sample, cell) in the batch.

    Args:
        location_tokens: [B, h, w, D] location-token grid.
        caption_cell: [B, H, W, 1, 2] raster from the batch, H a multiple of h.
        embeddings: Caption embeddings to look the cells up in.

    Returns:
        [N, D] pooled tokens and [N, dim] unit caption embeddings, one row per cell
        that has a caption.
    """
    b, h, w, _ = location_tokens.shape
    keys = patch_caption_keys(caption_cell, caption_cell.shape[1] // h)
    assert keys.shape[1:3] == (h, w), (keys.shape, location_tokens.shape)
    valid = keys[..., 1] != MISSING_VALUE
    sample = torch.arange(b, device=keys.device)[:, None, None].expand(b, h, w)
    group = sample[valid] * GRID * GRID + keys[..., 1][valid].long()
    groups, inverse = group.unique(return_inverse=True)

    tokens = location_tokens[valid]
    pooled = tokens.new_zeros(len(groups), tokens.shape[-1])
    pooled.index_add_(0, inverse, tokens)
    pooled = pooled / torch.bincount(inverse, minlength=len(groups))[:, None]

    window = keys[..., 0][valid].new_zeros(len(groups))
    window[inverse] = keys[..., 0][valid]
    cell = (groups % (GRID * GRID)).to(window.dtype)
    text, has_text = embeddings.lookup(torch.stack([window, cell], dim=-1))
    has_text = has_text.to(pooled.device)
    return pooled[has_text], text.to(pooled.device)[has_text]


def text_alignment_loss(
    head: TextAlignmentHead, location_tokens: Tensor, caption_cell: Tensor, pixels: int
) -> tuple[Tensor, dict[str, Tensor]]:
    """The head's loss on a batch, or zero when it has fewer than two captioned cells.

    Args:
        head: The text alignment head.
        location_tokens: [B, N, D] flattened location-token grid, rows first.
        caption_cell: [B, H, W, 1, 2] raster from the batch.
        pixels: Pixels per location token along each side.
    """
    b, _, d = location_tokens.shape
    grid = location_tokens.reshape(
        b, caption_cell.shape[1] // pixels, caption_cell.shape[2] // pixels, d
    )
    pooled, text = pool_caption_cells(grid, caption_cell, head.embeddings)
    n = len(text)
    if n < 2:
        # Run the head anyway so data-parallel gradient reductions line up across ranks.
        pooled = location_tokens.new_zeros(2, d)
        text = F.normalize(text.new_ones(2, head.embeddings.dim), dim=-1)
        loss, _ = head(pooled, text)
        return loss * 0.0, {"text/cells": torch.tensor(float(n), device=text.device)}
    return head(pooled, text)


def pool_labels(location_tokens: Tensor, text_label: Tensor) -> tuple[Tensor, Tensor]:
    """Mean location token of each (sample, label) in the batch, and the label ids.

    Args:
        location_tokens: [B, h, w, D] location-token grid.
        text_label: [B, H, W, 1, CHANNELS] label ids, H a multiple of h. A token takes
            the labels at its centre pixel, in every channel.

    Returns:
        [G, D] pooled tokens and [G] label ids.
    """
    b, h, w, d = location_tokens.shape
    keys = patch_caption_keys(text_label, text_label.shape[1] // h)
    assert keys.shape[1:3] == (h, w), (keys.shape, location_tokens.shape)
    sample = torch.arange(b, device=keys.device)[:, None, None, None]
    sample = sample.expand(b, h, w, CHANNELS)
    token = torch.arange(b * h * w, device=keys.device).reshape(b, h, w, 1)
    token = token.expand(b, h, w, CHANNELS)
    valid = keys != MISSING_VALUE
    label = keys[valid].long()
    # Labels are below 2**24, so (sample, label) packs into one int64.
    groups, inverse = (sample[valid] * (1 << 24) + label).unique(return_inverse=True)
    tokens = location_tokens.reshape(b * h * w, d)[token[valid]]
    pooled = tokens.new_zeros(len(groups), d)
    pooled.index_add_(0, inverse, tokens)
    pooled = pooled / torch.bincount(inverse, minlength=len(groups))[:, None]
    return pooled, groups % (1 << 24)


def label_alignment_loss(
    head: TextAlignmentHead, location_tokens: Tensor, text_label: Tensor, pixels: int
) -> tuple[Tensor, dict[str, Tensor]]:
    """The head's label loss on a batch, or zero when no token has a label.

    Args:
        head: The text alignment head, built with a label vocabulary.
        location_tokens: [B, N, D] flattened location-token grid, rows first.
        text_label: [B, H, W, 1, CHANNELS] label ids from the batch.
        pixels: Pixels per location token along each side.
    """
    assert head.labels is not None
    b, _, d = location_tokens.shape
    grid = location_tokens.reshape(
        b, text_label.shape[1] // pixels, text_label.shape[2] // pixels, d
    )
    pooled, ids = pool_labels(grid, text_label)
    if len(ids) == 0:
        # Run the head anyway so data-parallel gradient reductions line up across ranks.
        candidates = head.labels.get(torch.arange(2, device=location_tokens.device))
        targets = torch.arange(2, device=location_tokens.device)
        loss, _ = head(location_tokens.new_zeros(2, d), candidates, targets)
        return loss * 0.0, {
            "text/labels": torch.tensor(0.0, device=location_tokens.device)
        }
    pool = head.labels.distractor_ids.to(ids.device)
    distractors = pool[
        torch.randint(len(pool), (head.num_label_distractors,), device=ids.device)
    ]
    candidates = torch.cat([ids, distractors]).unique()
    targets = torch.searchsorted(candidates, ids)
    return head(pooled, head.labels.get(candidates), targets)


def pool_labels_by_channel(
    location_tokens: Tensor, text_label: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Mean location token of each (sample, channel, label), as pool_labels per channel.

    Args:
        location_tokens: [B, h, w, D] location-token grid.
        text_label: [B, H, W, 1, CHANNELS] label ids, H a multiple of h.

    Returns:
        [G, D] pooled tokens, [G] label ids and [G] slots (sample * CHANNELS + channel).
    """
    b, h, w, d = location_tokens.shape
    keys = patch_caption_keys(text_label, text_label.shape[1] // h)
    assert keys.shape[1:3] == (h, w), (keys.shape, location_tokens.shape)
    slot = torch.arange(b * CHANNELS, device=keys.device).reshape(b, 1, 1, CHANNELS)
    slot = slot.expand(b, h, w, CHANNELS)
    token = torch.arange(b * h * w, device=keys.device).reshape(b, h, w, 1)
    token = token.expand(b, h, w, CHANNELS)
    valid = keys != MISSING_VALUE
    label = keys[valid].long()
    groups, inverse = (slot[valid] * (1 << 24) + label).unique(return_inverse=True)
    tokens = location_tokens.reshape(b * h * w, d)[token[valid]]
    pooled = tokens.new_zeros(len(groups), d)
    pooled.index_add_(0, inverse, tokens)
    pooled = pooled / torch.bincount(inverse, minlength=len(groups))[:, None]
    return pooled, groups % (1 << 24), groups // (1 << 24)


def label_set_alignment_loss(
    head: TextAlignmentHead, location_tokens: Tensor, text_label: Tensor, pixels: int
) -> tuple[Tensor, dict[str, Tensor]]:
    """The head's label set loss on a batch, or zero when no group has a legend.

    Each (sample, channel, label) group is scored against the names of its legend
    (LabelLegends.assign). Names of that legend present elsewhere in the same sample on
    another channel (a GEA point with two labels, ...) are left out rather than used as
    negatives; names present on the same channel cover other pixels and stay negatives.
    Deterministic: no random draws, so the label loss's distractors are unchanged.

    Args:
        head: The text alignment head, built with labels and legends.
        location_tokens: [B, N, D] flattened location-token grid, rows first.
        text_label: [B, H, W, 1, CHANNELS] label ids from the batch.
        pixels: Pixels per location token along each side.
    """
    assert head.labels is not None and head.legends is not None
    b, _, d = location_tokens.shape
    device = location_tokens.device
    grid = location_tokens.reshape(
        b, text_label.shape[1] // pixels, text_label.shape[2] // pixels, d
    )
    pooled, ids, slot = pool_labels_by_channel(grid, text_label)
    legend = (
        head.legends.assign(ids, slot, b * CHANNELS) if len(ids) else ids.new_zeros(0)
    )
    keep = legend >= 0
    if not bool(keep.any()):
        # Run the head anyway so data-parallel gradient reductions line up across ranks.
        candidates = head.labels.get(torch.arange(2, device=device))
        targets = torch.arange(2, device=device)
        mask = torch.ones(2, 2, dtype=torch.bool, device=device)
        loss, _ = head(location_tokens.new_zeros(2, d), candidates, targets, mask)
        return loss * 0.0, {"text/set_groups": torch.tensor(0.0, device=device)}
    pooled, ids, slot, legend = pooled[keep], ids[keep], slot[keep], legend[keep]
    vocab_size = head.legends.member.shape[1]
    sample = slot // CHANNELS
    in_sample = torch.zeros(b, vocab_size, dtype=torch.bool, device=device)
    in_sample[sample, ids] = True
    in_slot = torch.zeros(b * CHANNELS, vocab_size, dtype=torch.bool, device=device)
    in_slot[slot, ids] = True
    mask = head.legends.member[legend] & ~(in_sample[sample] & ~in_slot[slot])
    cols = mask.any(dim=0).nonzero().squeeze(1)
    targets = torch.searchsorted(cols, ids)
    return head(pooled, head.labels.get(cols), targets, mask[:, cols])
