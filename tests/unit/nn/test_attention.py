"""Unit tests for attention components."""

import pytest
import torch
import torch.nn.functional as F

from olmoearth_pretrain.nn.attention import Attention, Block, DropPath


def _grid_positions(b: int, side: int) -> torch.Tensor:
    rows = torch.arange(side).repeat_interleave(side)
    cols = torch.arange(side).repeat(side)
    grid = torch.stack([rows, cols], dim=-1).float()  # (side*side, 2)
    return grid.unsqueeze(0).expand(b, -1, -1).contiguous()


@pytest.mark.parametrize(
    "position_encoding,num_coords",
    [("rope", 2), ("rope_mixed", 2), ("rope_3d", 3), ("rope_3d_mixed", 3)],
)
def test_compiled_attention_applies_rope(
    position_encoding: str, num_coords: int
) -> None:
    """Compiled attention output must match eager for every RoPE mode.

    Regression test: Dynamo mis-evaluated the ``PositionEncoding.is_rope`` guard in
    Attention.forward when ``self.position_encoding`` is a plain config string
    (str-vs-StrEnum-set membership), so compiled blocks silently skipped RoPE.
    The position_encoding is passed as a plain str, like when built from a config.
    """
    torch._dynamo.reset()
    # head_dim=16 satisfies %4 (2D/mixed modes) and the axial 3D dim split.
    b, h, side, d = 2, 2, 4, 16
    n = side * side
    attn = Attention(
        dim=h * d,
        num_heads=h,
        attn_drop=0.0,
        position_encoding=position_encoding,
    ).eval()

    torch.manual_seed(0)
    x = torch.randn(b, n, h * d)
    positions = _grid_positions(b, side)
    if num_coords == 3:
        # Prepend a nonzero temporal coordinate: (t, row, col).
        t = torch.arange(n).remainder(3).float()
        t = t.unsqueeze(0).expand(b, -1).unsqueeze(-1)
        positions = torch.cat([t, positions], dim=-1)

    with torch.no_grad():
        eager = attn(x, rope_positions=positions)
        compiled = torch.compile(attn, backend="eager", fullgraph=True)(
            x, rope_positions=positions
        )
        # Sanity check that RoPE actually affects the output, so a compiled graph
        # that dropped RoPE could not pass this test vacuously.
        no_rope = Attention(dim=h * d, num_heads=h, attn_drop=0.0).eval()
        no_rope.load_state_dict(attn.state_dict(), strict=False)
        assert not torch.allclose(no_rope(x), eager)

    torch.testing.assert_close(compiled, eager)


def _padded_and_packed(
    lengths: list[int], dim: int = 8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A padded batch (B, N, D), its packed tokens (N_total, D) and cu_seqlens."""
    torch.manual_seed(0)
    n = max(lengths)
    padded = torch.randn(len(lengths), n, dim)
    mask = torch.arange(n)[None] < torch.tensor(lengths)[:, None]
    cu_seqlens = F.pad(torch.tensor(lengths).cumsum(0), (1, 0)).int()
    return padded, padded[mask], cu_seqlens


def test_drop_path_packed_matches_padded() -> None:
    """Packed tokens get the same per-sample drops as the padded batch."""
    lengths = [5, 2, 0, 4, 3]
    padded, packed, cu_seqlens = _padded_and_packed(lengths)
    drop_path = DropPath(0.5).train()
    torch.manual_seed(1)
    out_padded = drop_path(padded)
    torch.manual_seed(1)
    out_packed = drop_path(packed, cu_seqlens=cu_seqlens)
    mask = torch.arange(padded.shape[1])[None] < torch.tensor(lengths)[:, None]
    assert torch.equal(out_packed, out_padded[mask])


def test_drop_path_packed_drops_whole_samples() -> None:
    """Every token of a packed sample shares one keep/drop decision."""
    lengths = [7, 3, 6, 1, 4] * 8
    _, packed, cu_seqlens = _padded_and_packed(lengths)
    out = DropPath(0.5).train()(packed, cu_seqlens=cu_seqlens)
    kept = (out != 0).all(dim=-1)
    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
        assert kept[start:end].all() or not kept[start:end].any()
    assert 0 < kept.float().mean() < 1


@pytest.mark.parametrize("drop_path_rate", [0.0, 0.5])
def test_block_passes_sample_boundaries_to_drop_path(drop_path_rate: float) -> None:
    """Block drops per sample on packed tokens, for self- and cross-attention."""
    block = Block(dim=8, num_heads=2, drop_path=drop_path_rate).train()
    seen = []
    original = block.drop_path.forward

    def record(x: torch.Tensor, cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
        seen.append(cu_seqlens)
        return original(x, cu_seqlens=cu_seqlens)

    block.drop_path.forward = record  # type: ignore[method-assign]
    block.attn.forward = lambda x, **kwargs: torch.zeros_like(x)  # type: ignore[method-assign]
    _, packed, cu_seqlens = _padded_and_packed([3, 4])
    block(packed, cu_seqlens=cu_seqlens)
    block(packed, cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens)
    assert len(seen) == 4
    assert all(c is cu_seqlens for c in seen)
