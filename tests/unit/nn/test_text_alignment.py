"""Tests for the text alignment head."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.caption_embeddings import CaptionEmbeddings
from olmoearth_pretrain.data.captions import caption_cell_raster
from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.nn.text_alignment import (
    LabelEmbeddings,
    LabelLegends,
    PairScorer,
    TextAlignmentHead,
    label_alignment_loss,
    label_set_alignment_loss,
    pool_caption_cells,
    pool_labels,
    text_alignment_loss,
)

DIM = 8


def write_embeddings(path: Path, num_windows: int, seed: int = 0) -> np.ndarray:
    """Random unit caption embeddings [num_windows, 17, DIM] in a caption_embeddings dir."""
    array = np.random.default_rng(seed).normal(size=(num_windows, 17, DIM))
    array /= np.linalg.norm(array, axis=-1, keepdims=True)
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "embeddings.npy", array.astype(np.float16))
    (path / "meta.json").write_text(json.dumps({"dim": DIM}))
    return array


@pytest.fixture
def embeddings(tmp_path: Path) -> CaptionEmbeddings:
    """Embeddings for 4 windows."""
    write_embeddings(tmp_path / "emb", 4)
    return CaptionEmbeddings(str(tmp_path / "emb"))


def raster(
    window: int, size: int = 8, present: np.ndarray | None = None
) -> torch.Tensor:
    """caption_cell for one window, every cell captioned unless ``present`` says not."""
    present = np.ones(16, dtype=bool) if present is None else present
    return torch.from_numpy(caption_cell_raster(window, present, size, size))


def test_pool_averages_tokens_per_sample_and_cell(
    embeddings: CaptionEmbeddings,
) -> None:
    """Each captioned (sample, cell) gets its tokens' mean and its caption."""
    present = np.ones(16, dtype=bool)
    present[0] = False
    caption_cell = torch.stack([raster(1, present=present), raster(3)])
    # 4 x 4 location tokens over 8 x 8 pixels: one token per cell here.
    tokens = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(2, 4, 4, 1)
    pooled, text = pool_caption_cells(tokens, caption_cell, embeddings)
    assert pooled.shape == (31, 1)
    assert pooled[0, 0] == 1  # sample 0 starts at cell 1
    assert pooled[15, 0] == 16  # sample 1, cell 0
    expected, _ = embeddings.lookup(torch.tensor([[3.0, 0.0]]))
    torch.testing.assert_close(text[15], expected[0])

    # Two location tokens per cell side: four tokens pool into each cell.
    fine = torch.ones(2, 8, 8, 1)
    fine[0, :2, :2] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])[..., None]
    pooled, _ = pool_caption_cells(fine, caption_cell, embeddings)
    assert pooled.shape == (31, 1)
    assert pooled[0, 0] == 1  # cell 0 of sample 0 has no caption: dropped


def test_head_does_not_use_near_identical_captions_as_negatives(
    embeddings: CaptionEmbeddings,
) -> None:
    """A caption repeated in another cell can't count against its own match."""
    head = TextAlignmentHead(embeddings=embeddings, embedding_dim=DIM)
    with torch.no_grad():
        head.proj.weight.copy_(torch.eye(DIM))
        head.proj.bias.zero_()
    text = torch.eye(DIM)[:3]
    text[1] = text[0]
    loss, metrics = head(text.clone(), text)
    assert torch.isfinite(loss)
    assert metrics["text/top1"] == 1

    unmasked = TextAlignmentHead(
        embeddings=embeddings, embedding_dim=DIM, same_text_threshold=2.0
    )
    unmasked.load_state_dict(head.state_dict())
    assert unmasked(text.clone(), text)[0] > loss


def test_loss_without_two_captioned_cells_is_zero_with_gradients(
    embeddings: CaptionEmbeddings,
) -> None:
    """Too few cells still runs the head, so every rank reduces the same gradients."""
    head = TextAlignmentHead(embeddings=embeddings, embedding_dim=3)
    present = np.zeros(16, dtype=bool)
    present[5] = True
    caption_cell = raster(2, present=present)[None]
    tokens = torch.randn(1, 16, 3, requires_grad=True)
    loss, metrics = text_alignment_loss(head, tokens, caption_cell, pixels=2)
    loss.backward()
    assert loss == 0
    assert metrics["text/cells"] == 1
    assert head.proj.weight.grad is not None


@pytest.fixture
def labels(tmp_path: Path) -> LabelEmbeddings:
    """Embeddings of 6 labels: 0 and 1 share a text, the rest are distinct."""
    table = np.eye(DIM, dtype=np.float32)[:6]
    table[1] = table[0]
    path = tmp_path / "labels"
    path.mkdir()
    np.save(path / "embeddings.npy", table)
    (path / "meta.json").write_text(json.dumps({"dim": DIM}))
    return LabelEmbeddings(str(path))


def test_pool_labels_averages_tokens_per_sample_and_label() -> None:
    """A token joins the group of every label at its centre pixel, per sample."""
    label = torch.full((2, 2, 2, 1, 4), float(MISSING_VALUE))
    label[0, :, :, 0, 0] = 3  # all of sample 0 is label 3 ...
    label[0, 0, 0, 0, 1] = 5  # ... and its first token is also label 5
    label[1, :, 1, 0, 0] = 3  # sample 1's right column is label 3
    tokens = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2, 1)
    pooled, ids = pool_labels(tokens, label)
    assert ids.tolist() == [3, 5, 3]
    assert pooled[:, 0].tolist() == [1.5, 0.0, 6.0]


def test_label_loss_ignores_near_identical_labels(
    embeddings: CaptionEmbeddings, labels: LabelEmbeddings
) -> None:
    """A label sharing the target's text is not a negative, even as a distractor."""
    head = TextAlignmentHead(embeddings=embeddings, embedding_dim=DIM, labels=labels)
    with torch.no_grad():
        head.proj.weight.copy_(torch.eye(DIM))
        head.proj.bias.zero_()
    candidates = labels.get(torch.arange(6))
    targets = torch.tensor([0, 2])
    loss, metrics = head(candidates[targets].clone(), candidates, targets)
    assert metrics["text/label_top1"] == 1
    unmasked = TextAlignmentHead(
        embeddings=embeddings,
        embedding_dim=DIM,
        labels=labels,
        same_text_threshold=2.0,
    )
    unmasked.load_state_dict(head.state_dict())
    assert unmasked(candidates[targets].clone(), candidates, targets)[0] > loss


def test_label_loss_without_labels_is_zero_with_gradients(
    embeddings: CaptionEmbeddings, labels: LabelEmbeddings
) -> None:
    """No labelled token still runs the head, so every rank reduces the same gradients."""
    head = TextAlignmentHead(embeddings=embeddings, embedding_dim=3, labels=labels)
    label = torch.full((1, 4, 4, 1, 4), float(MISSING_VALUE))
    tokens = torch.randn(1, 4, 3, requires_grad=True)
    loss, metrics = label_alignment_loss(head, tokens, label, pixels=2)
    loss.backward()
    assert loss == 0
    assert metrics["text/labels"] == 0
    assert head.proj.weight.grad is not None


def test_pair_scorer_matches_concatenating_each_pair() -> None:
    """The broadcast scores equal running every concatenated pair through the layers."""
    torch.manual_seed(0)
    scorer = PairScorer(embedding_dim=5, text_dim=DIM, latent=4, hidden=6)
    image, text = torch.randn(3, 5), torch.randn(7, DIM)
    pairs = torch.cat(
        [
            scorer.image(image)[:, None].expand(3, 7, 4),
            scorer.text(text)[None].expand(3, 7, 4),
        ],
        dim=-1,
    )
    expected = scorer.out(torch.nn.functional.gelu(scorer.hidden(pairs))).squeeze(-1)
    with torch.no_grad():
        assert torch.allclose(scorer(image, text), expected, atol=1e-5)
    assert torch.allclose(scorer(image, text), expected, atol=1e-5)


def test_pair_head_trains_captions_and_labels(
    embeddings: CaptionEmbeddings, labels: LabelEmbeddings
) -> None:
    """Both losses flow into the scorer only; the unused temperature stays frozen."""
    head = TextAlignmentHead(
        embeddings=embeddings, embedding_dim=3, labels=labels, pair_latent=4
    )
    assert not head.log_scale.requires_grad
    caption_cell = torch.stack([raster(0), raster(1)])
    tokens = torch.randn(2, 16, 3, requires_grad=True)
    loss, metrics = text_alignment_loss(head, tokens, caption_cell, pixels=2)
    text_label = torch.full((2, 8, 8, 1, 4), float(MISSING_VALUE))
    text_label[0, :4, ..., 0] = 2
    text_label[1, 4:, ..., 0] = 3
    head.num_label_distractors = 3
    label_loss, label_metrics = label_alignment_loss(head, tokens, text_label, pixels=2)
    (loss + label_loss).backward()
    assert metrics["text/cells"] == 32 and label_metrics["text/labels"] == 2
    assert all(p.grad is not None for p in head.pair.parameters())
    assert tokens.grad is not None and head.log_scale.grad is None


# Label set loss (E8): legends.json, assignment and the per-legend sigmoid / softmax.


def write_legends(path: Path, legends: list[dict], vocab_size: int) -> str:
    """A legends.json with ``legends`` ({key, channels, count, ids})."""
    file = path / "legends.json"
    file.write_text(json.dumps({"vocab_size": vocab_size, "legends": legends}))
    return str(file)


@pytest.fixture
def distinct_labels(tmp_path: Path) -> LabelEmbeddings:
    """Embeddings of 8 distinct labels (one-hot)."""
    path = tmp_path / "distinct"
    path.mkdir()
    np.save(path / "embeddings.npy", np.eye(DIM, dtype=np.float32))
    (path / "meta.json").write_text(json.dumps({"dim": DIM}))
    return LabelEmbeddings(str(path))


@pytest.fixture
def legends(tmp_path: Path, distinct_labels: LabelEmbeddings) -> LabelLegends:
    """A: {0,1,2} on channel 0 (big), B: {2,3,4} on channel 0, C: {5,6} on channel 1."""
    file = write_legends(
        tmp_path,
        [
            {"key": "A", "channels": [0], "count": 1000, "ids": [0, 1, 2]},
            {"key": "B", "channels": [0], "count": 10, "ids": [2, 3, 4]},
            {"key": "C", "channels": [1], "count": 10, "ids": [5, 6]},
        ],
        DIM,
    )
    return LabelLegends(file, distinct_labels)


def test_legend_assignment_by_overlap_then_prior(legends: LabelLegends) -> None:
    """The legend holding most of the slot's labels wins; ties go to the bigger source."""
    # slot 0: labels 2 and 3 (B holds both, A one); slot 4 (sample 1, ch 0): only 2 (tie
    # A/B, A is bigger); slot 5 (sample 1, ch 1): 5 -> C; label 2 on ch 1 -> none; 7 -> none.
    ids = torch.tensor([2, 3, 2, 5, 2, 7])
    slot = torch.tensor([0, 0, 4, 5, 1, 4])
    assert legends.assign(ids, slot, 8).tolist() == [1, 1, 0, 2, -1, -1]


def test_legend_tie_break_uses_per_name_weights(
    tmp_path: Path, distinct_labels: LabelEmbeddings
) -> None:
    """Per-name weights beat the legend's average when given."""
    file = write_legends(
        tmp_path,
        [
            {
                "key": "A",
                "channels": [0],
                "count": 1000,
                "ids": [0, 1],
                "weights": [1, 999],
            },
            {"key": "B", "channels": [0], "count": 10, "ids": [0, 2]},
        ],
        DIM,
    )
    legends = LabelLegends(file, distinct_labels)
    assert legends.assign(torch.tensor([0, 1]), torch.tensor([0, 4]), 8).tolist() == [
        1,
        0,
    ]


def test_legends_refuse_held_labels_and_wrong_vocab(
    tmp_path: Path, distinct_labels: LabelEmbeddings
) -> None:
    """Legends naming a label the holdout keeps out, or made for another vocab, fail."""
    distinct_labels.distractor_ids = torch.tensor([0, 1, 2, 4, 5, 6, 7])  # 3 held
    file = write_legends(
        tmp_path, [{"key": "A", "channels": [0], "count": 1, "ids": [2, 3]}], DIM
    )
    with pytest.raises(ValueError, match="held-out"):
        LabelLegends(file, distinct_labels)
    file = write_legends(
        tmp_path, [{"key": "A", "channels": [0], "count": 1, "ids": [2]}], DIM + 1
    )
    with pytest.raises(ValueError, match="vocab size"):
        LabelLegends(file, distinct_labels)


def set_head(
    embeddings: CaptionEmbeddings,
    labels: LabelEmbeddings,
    legends: LabelLegends,
    **kwargs,
) -> TextAlignmentHead:
    """Head with identity projection and the set loss at weight 1."""
    head = TextAlignmentHead(
        embeddings=embeddings,
        embedding_dim=DIM,
        labels=labels,
        legends=legends,
        label_set_weight=1.0,
        **kwargs,
    )
    with torch.no_grad():
        head.proj.weight.copy_(torch.eye(DIM))
        head.proj.bias.zero_()
    return head


def test_set_sigmoid_matches_manual_computation(
    embeddings: CaptionEmbeddings,
    distinct_labels: LabelEmbeddings,
    legends: LabelLegends,
) -> None:
    """Positive softplus(-z) plus the mean softplus(z) over the row's negatives."""
    torch.manual_seed(0)
    head = set_head(embeddings, distinct_labels, legends, label_set_init_bias=-0.5)
    pooled = torch.randn(3, DIM)
    candidates = distinct_labels.get(torch.arange(5))
    targets = torch.tensor([0, 3, 4])
    mask = torch.tensor(
        [
            [1, 1, 1, 0, 0],  # legend A
            [0, 0, 1, 1, 1],  # legend B
            [0, 0, 0, 0, 1],  # only itself: no negative, adds nothing
        ],
        dtype=torch.bool,
    )
    loss, metrics = head(pooled, candidates, targets, mask)
    scale = head.log_scale.exp()
    z = scale * torch.nn.functional.normalize(pooled, dim=-1) @ candidates.T - 0.5
    sp = torch.nn.functional.softplus
    row0 = sp(-z[0, 0]) + (sp(z[0, 1]) + sp(z[0, 2])) / 2
    row1 = sp(-z[1, 3]) + (sp(z[1, 2]) + sp(z[1, 4])) / 2
    torch.testing.assert_close(loss, (row0 + row1) / 2)
    assert metrics["text/set_groups"] == 2
    assert metrics["text/set_candidates"] == 3
    loss.backward()
    assert head.label_set_bias.grad is not None and head.proj.weight.grad is not None


def test_set_softmax_is_cross_entropy_over_the_legend(
    embeddings: CaptionEmbeddings,
    distinct_labels: LabelEmbeddings,
    legends: LabelLegends,
) -> None:
    """Softmax variant: cross entropy restricted to the row's candidates, no bias."""
    torch.manual_seed(1)
    head = set_head(embeddings, distinct_labels, legends, label_set_loss="softmax")
    assert not hasattr(head, "label_set_bias")
    pooled = torch.randn(1, DIM)
    candidates = distinct_labels.get(torch.arange(5))
    mask = torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.bool)
    loss, _ = head(pooled, candidates, torch.tensor([3]), mask)
    z = head.log_scale.exp() * torch.nn.functional.normalize(pooled, dim=-1)
    z = (z @ candidates.T)[0, 2:]
    torch.testing.assert_close(loss, -torch.log_softmax(z, 0)[1])


def test_set_loss_ignores_near_identical_names(
    embeddings: CaptionEmbeddings, labels: LabelEmbeddings, tmp_path: Path
) -> None:
    """A legend name sharing the target's text is not a negative."""
    file = write_legends(
        tmp_path, [{"key": "A", "channels": [0], "count": 1, "ids": [0, 1, 2]}], 6
    )
    head = set_head(embeddings, labels, LabelLegends(file, labels))
    candidates = labels.get(torch.arange(3))
    mask = torch.ones(1, 3, dtype=torch.bool)
    _, metrics = head(candidates[:1].clone(), candidates, torch.tensor([0]), mask)
    assert metrics["text/set_candidates"] == 2  # target + label 2; label 1 = label 0


def test_label_set_alignment_loss_on_a_batch(
    embeddings: CaptionEmbeddings,
    distinct_labels: LabelEmbeddings,
    legends: LabelLegends,
) -> None:
    """Groups per (sample, channel, label); cross-channel co-labels are not negatives."""
    head = set_head(embeddings, distinct_labels, legends)
    text_label = torch.full((2, 8, 8, 1, 4), float(MISSING_VALUE))
    text_label[0, :4, :, 0, 0] = 0  # sample 0, ch 0: labels 0 and 1 -> legend A
    text_label[0, 4:, :, 0, 0] = 1
    text_label[1, :, :4, 0, 0] = 3  # sample 1, ch 0: label 3 -> legend B
    text_label[1, :, :4, 0, 1] = 5  # ... ch 1: label 5 -> legend C
    text_label[1, :, 4:, 0, 1] = 6
    text_label[1, :, 4:, 0, 0] = 7  # in no legend: skipped
    tokens = torch.randn(2, 16, DIM, requires_grad=True)
    loss, metrics = label_set_alignment_loss(head, tokens, text_label, pixels=2)
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    assert metrics["text/set_groups"] == 5  # 0, 1, 3, 5, 6
    assert tokens.grad is not None and head.label_set_bias.grad is not None

    # A GEA-style point: label 3 in ch 0 and label 4 in ch 1 of the same tokens, both
    # in legend B (allowed on both channels here). Neither is a negative of the other:
    # each group keeps only label 2 as its negative.
    legends.channels[1, :2] = True
    point = torch.full((1, 8, 8, 1, 4), float(MISSING_VALUE))
    point[0, 2:4, 2:4, 0, 0] = 3
    point[0, 2:4, 2:4, 0, 1] = 4
    _, metrics = label_set_alignment_loss(head, torch.randn(1, 16, DIM), point, 2)
    assert metrics["text/set_groups"] == 2
    assert metrics["text/set_candidates"] == 2  # target + label 2


def test_label_set_loss_without_groups_is_zero_with_gradients(
    embeddings: CaptionEmbeddings,
    distinct_labels: LabelEmbeddings,
    legends: LabelLegends,
) -> None:
    """No group with a legend still runs the head, so every rank reduces the same grads."""
    head = set_head(embeddings, distinct_labels, legends)
    text_label = torch.full((1, 8, 8, 1, 4), float(MISSING_VALUE))
    text_label[0, ..., 0, 0] = 7
    tokens = torch.randn(1, 16, DIM, requires_grad=True)
    loss, metrics = label_set_alignment_loss(head, tokens, text_label, pixels=2)
    loss.backward()
    assert loss == 0 and metrics["text/set_groups"] == 0
    assert head.label_set_bias.grad is not None


def test_set_loss_off_by_default_keeps_head_unchanged(
    embeddings: CaptionEmbeddings, labels: LabelEmbeddings
) -> None:
    """Weight 0: same parameters and the same label loss as before the set loss existed."""
    torch.manual_seed(0)
    head = TextAlignmentHead(embeddings=embeddings, embedding_dim=DIM, labels=labels)
    assert head.label_set_weight == 0 and head.legends is None
    assert set(head.state_dict()) == {"proj.weight", "proj.bias", "log_scale"}
    text_label = torch.full((2, 8, 8, 1, 4), float(MISSING_VALUE))
    text_label[0, :4, ..., 0] = 2
    text_label[1, 4:, ..., 0] = 3
    tokens = torch.randn(2, 16, DIM)
    torch.manual_seed(5)
    a, _ = label_alignment_loss(head, tokens, text_label, pixels=2)
    torch.manual_seed(5)
    b, _ = label_alignment_loss(head, tokens, text_label, pixels=2)
    assert a == b
