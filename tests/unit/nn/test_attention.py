"""Unit tests for attention components."""

import pytest
import torch
import torch.nn.functional as F

from olmoearth_pretrain.nn.attention import Attention
from olmoearth_pretrain.nn.encodings import (
    apply_1d_rope,
    apply_2d_axial_rope,
    apply_3d_mixed_rope,
)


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


def _apply_2d_axial_rope_per_axis(
    x: torch.Tensor, positions: torch.Tensor, base: float
) -> torch.Tensor:
    """The previous per-axis 2D axial RoPE: rotate each half, then concatenate."""
    half_dim = x.shape[-1] // 2
    x_row, x_col = x[..., :half_dim], x[..., half_dim:]
    if x.ndim == 4:
        row_pos, col_pos = positions[:, None, :, 0], positions[:, None, :, 1]
    else:
        row_pos, col_pos = positions[:, None, 0], positions[:, None, 1]
    return torch.cat(
        [apply_1d_rope(x_row, row_pos, base), apply_1d_rope(x_col, col_pos, base)],
        dim=-1,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
def test_2d_axial_rope_single_pass_matches_per_axis(
    dtype: torch.dtype, packed: bool
) -> None:
    """One table over the full head dim is bit-identical to the two half passes."""
    torch.manual_seed(0)
    b, h, side, d = 2, 3, 5, 16
    n = side * side
    positions = _grid_positions(b, side) * 1.7  # non-integer coordinates too
    shape = (b * n, h, d) if packed else (b, h, n, d)
    pos = positions.reshape(b * n, 2) if packed else positions
    x = torch.randn(shape, dtype=dtype)

    x_new = x.clone().requires_grad_(True)
    x_ref = x.clone().requires_grad_(True)
    out_new = apply_2d_axial_rope(x_new, pos, base=100.0)
    out_ref = _apply_2d_axial_rope_per_axis(x_ref, pos, base=100.0)
    assert torch.equal(out_new, out_ref)

    upstream = torch.randn(shape, dtype=dtype)
    (out_new * upstream).sum().backward()
    (out_ref * upstream).sum().backward()
    assert x_new.grad is not None and x_ref.grad is not None
    assert torch.equal(x_new.grad, x_ref.grad)


@pytest.mark.parametrize(
    "position_encoding,num_coords",
    [("rope", 2), ("rope_3d_mixed", 3)],
)
def test_self_attention_shares_rope_tables_exactly(
    position_encoding: str, num_coords: int
) -> None:
    """Self-attention builds the RoPE tables once for q and k with no change in result.

    The reference rotates q and k separately with the public per-tensor functions
    (the previous behaviour). Outputs and input gradients must be identical; the
    learnable 3D frequencies' gradient sums the q and k contributions in a
    different order, so it is compared to float32 rounding.
    """
    torch.manual_seed(0)
    b, h, side, d = 2, 2, 4, 16
    n = side * side
    attn = Attention(
        dim=h * d, num_heads=h, attn_drop=0.0, position_encoding=position_encoding
    ).eval()
    positions = _grid_positions(b, side)
    if num_coords == 3:
        t = torch.arange(n).remainder(3).float().unsqueeze(0).expand(b, -1)
        positions = torch.cat([t.unsqueeze(-1), positions], dim=-1)

    def reference(x: torch.Tensor) -> torch.Tensor:
        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(b, n, h, d).transpose(1, 2)

        q = attn.q_norm(heads(attn.q(x)))
        k = attn.k_norm(heads(attn.k(x)))
        v = heads(attn.v(x))
        if num_coords == 2:
            q = apply_2d_axial_rope(q, positions, base=attn.rope_base)
            k = apply_2d_axial_rope(k, positions, base=attn.rope_base)
        else:
            q = apply_3d_mixed_rope(q, positions, attn.rope_mixed_freqs)
            k = apply_3d_mixed_rope(k, positions, attn.rope_mixed_freqs)
        out = F.scaled_dot_product_attention(q, k, v)
        return attn.proj(out.transpose(1, 2).reshape(b, n, h * d))

    x = torch.randn(b, n, h * d)
    x_new = x.clone().requires_grad_(True)
    x_ref = x.clone().requires_grad_(True)
    out_new = attn(x_new, rope_positions=positions)
    out_ref = reference(x_ref)
    assert torch.equal(out_new, out_ref)

    upstream = torch.randn_like(out_ref)
    (out_new * upstream).sum().backward()
    freqs_grad_new = (
        attn.rope_mixed_freqs.grad.clone()
        if attn.rope_mixed_freqs is not None
        else None
    )
    attn.zero_grad()
    (out_ref * upstream).sum().backward()
    assert x_new.grad is not None and x_ref.grad is not None
    assert torch.equal(x_new.grad, x_ref.grad)
    if freqs_grad_new is not None:
        assert attn.rope_mixed_freqs is not None
        torch.testing.assert_close(
            freqs_grad_new, attn.rope_mixed_freqs.grad, rtol=1e-5, atol=1e-7
        )
