"""Factorized encoder: a narrow within-cell stage, one token per patch cell, a wide trunk.

The v1.3 encoder runs every ``(cell, timestep, band set)`` token through twelve d768
blocks. This encoder does the per-token work at a small width and only inside each patch
cell, compresses each cell to one (or ``cell_slots``) d768 token, and runs the d768 trunk
over the spatial grid of cells:

1. **Tokenizer** at ``cell_dim`` (``narrow_tokenizer``; the v1.3 patch embedding, per-pixel
   MLP and flexi resize, just projecting to ``cell_dim``), plus the channel and month
   encodings at that width. With ``narrow_tokenizer=False`` the v1.3 tokenizer runs at
   ``embedding_size`` and a linear layer projects down.
2. **Cell stage**: ``cell_depth`` pre-norm blocks at ``cell_dim`` (64-d heads, the encoder's
   RoPE, so within a cell only time differs) in which a token attends only to the visible
   tokens of its own patch cell, then a LayerNorm.
3. **Cell read**: one cross-attention block at ``embedding_size`` per cell. Its query is a
   learned vector plus a projection of the mean of the cell's tokens; its keys are the
   cell's visible tokens plus one learned "null" key, so a cell with no visible token is
   still defined. Attention runs at ``embedding_size`` with ``num_heads`` heads, K/V
   projected from ``cell_dim``. Output: ``cell_slots`` tokens per cell.
4. **Trunk**: the encoder's ``blocks`` (``depth`` x ``embedding_size``) over the cell tokens
   with dense attention at the cells' ``(row, col)`` (time coordinate 0), then ``norm``.
5. The unchanged :class:`~olmoearth_pretrain.nn.flexi_vit.AttentionPooler` reads the cell
   tokens into the location-token grid (and the detached student).

The output dict is the :class:`~olmoearth_pretrain.nn.flexi_vit.Encoder` one. Its
``tokens_and_masks`` gives every token its cell's trunk output (a broadcast view; mean over
slots): under the AttentionPooler the decoder reads only its shapes and masks.

Two layouts compute the same function. Training (``max_length`` known, at most
``seq_layout_max_tokens`` visible tokens per sample) uses the *sequence* layout: the
visible tokens compacted to ``max_length`` as in the v1.3 encoder, with a same-cell
attention mask. Everything else (evals, large buckets) uses the *grouped* layout
``[batch * cells, tokens per cell, dim]`` with key-padding masks. Every shape follows
from the input shapes and ``max_length``: no host syncs, so a training step can be
captured as a CUDA graph.

Targets: with the narrow tokenizer the online patch embedding is ``cell_dim`` wide, so
:meth:`FactorizedEncoder.build_target_patch_embeddings` gives the projection-only target
encoder a freshly initialised ``embedding_size`` v1.3 tokenizer: the same frozen random
768-d target v1.3 trains against.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.attention import Block
from olmoearth_pretrain.nn.encodings import PositionEncoding
from olmoearth_pretrain.nn.flexi_vit import (
    CompositeEncodings,
    Encoder,
    EncoderConfig,
    MultiModalPatchEmbeddings,
    TokenLayout,
)

logger = logging.getLogger(__name__)


class FactorizedEncoder(Encoder):
    """Encoder with a narrow per-cell stage and a trunk over cells (module docstring)."""

    def __init__(
        self,
        *,
        cell_dim: int = 256,
        cell_depth: int = 2,
        cell_num_heads: int | None = None,
        cell_slots: int = 1,
        narrow_tokenizer: bool = True,
        seq_layout_max_tokens: int = 1024,
        **kwargs: Any,
    ) -> None:
        """Initialize.

        Args:
            cell_dim: Width of the tokenizer (with ``narrow_tokenizer``) and the cell stage.
            cell_depth: Blocks of the cell stage.
            cell_num_heads: Heads of the cell stage (None: ``cell_dim // 64``).
            cell_slots: Trunk tokens per cell.
            narrow_tokenizer: Embed the patches straight to ``cell_dim`` (else at
                ``embedding_size``, then a linear down-projection).
            seq_layout_max_tokens: Largest ``max_length`` that uses the sequence layout.
            **kwargs: :class:`~olmoearth_pretrain.nn.flexi_vit.Encoder` arguments; ``depth``
                is the trunk depth. Requires an ``attention_pooler_config`` and a RoPE
                ``position_encoding``.
        """
        super().__init__(**kwargs)
        if self.attention_pooler is None:
            raise ValueError("the factorized encoder needs an attention_pooler_config")
        if self.has_register_tokens or self.use_flash_attn:
            raise ValueError(
                "the factorized encoder supports neither register tokens nor flash attn"
            )
        if not PositionEncoding.is_rope(self.position_encoding):
            raise ValueError("the factorized encoder needs a RoPE position_encoding")
        if cell_slots < 1 or cell_depth < 0:
            raise ValueError(f"bad cell_slots={cell_slots} / cell_depth={cell_depth}")
        heads = cell_num_heads if cell_num_heads is not None else cell_dim // 64
        if heads < 1 or cell_dim % heads or (cell_dim // heads) % 4:
            raise ValueError(
                f"cell_dim {cell_dim} needs heads ({heads}) with a head dim divisible by 4"
            )
        dim = self.embedding_size
        self.cell_dim = cell_dim
        self.cell_depth = cell_depth
        self.cell_slots = cell_slots
        self.narrow_tokenizer = narrow_tokenizer
        self.seq_layout_max_tokens = seq_layout_max_tokens
        new_modules: list[nn.Module] = []
        if narrow_tokenizer:
            self.patch_embeddings = self._tokenizer(cell_dim)
            if kwargs.get("frozen_patch_embeddings", False):
                for p in self.patch_embeddings.parameters():
                    p.requires_grad = False
            self.composite_encodings = CompositeEncodings(
                cell_dim,
                self.supported_modalities,
                None,
                self.learnable_channel_embeddings,
                self.random_channel_embeddings,
                tokenization_config=self._base_tokenization_config,
                position_encoding=self.position_encoding,
            )
            self.cell_down: nn.Module = nn.Identity()
            new_modules.append(self.patch_embeddings)
        else:
            self.cell_down = nn.Linear(dim, cell_dim)
        drop_path = kwargs.get("drop_path", 0.0)
        qk_norm = kwargs.get("qk_norm", False)
        mlp_ratio = kwargs["mlp_ratio"]
        self.cell_blocks = nn.ModuleList(
            Block(
                cell_dim,
                heads,
                mlp_ratio,
                qkv_bias=True,
                qk_norm=qk_norm,
                norm_layer=nn.LayerNorm,
                drop_path=drop_path,
                position_encoding=self.position_encoding,
                rope_base=self.rope_base,
                rope_mixed_base=self.rope_mixed_base,
                temporal_rope_dim_frac=self.temporal_rope_dim_frac,
                rope_temporal_base=self.rope_temporal_base,
            )
            for _ in range(cell_depth)
        )
        self.cell_norm = nn.LayerNorm(cell_dim)
        self.cell_query = nn.Parameter(torch.empty(cell_slots, dim))
        self.cell_null = nn.Parameter(torch.empty(1, cell_dim))
        nn.init.trunc_normal_(self.cell_query, std=0.02)
        nn.init.trunc_normal_(self.cell_null, std=0.02)
        self.cell_mean_proj = nn.Linear(cell_dim, dim)
        # No drop path: the read is the only path from a cell's tokens to the trunk.
        self.cell_read = Block(
            dim,
            kwargs["num_heads"],
            mlp_ratio,
            qkv_bias=True,
            qk_norm=qk_norm,
            norm_layer=nn.LayerNorm,
            cross_attn=True,
            position_encoding=PositionEncoding.NONE.value,
            attn_dim=dim,
            kv_in_dim=cell_dim,
        )
        new_modules += [self.cell_down, self.cell_blocks, self.cell_mean_proj]
        new_modules.append(self.cell_read)
        for module in new_modules:
            module.apply(self._init_weights)

    # ------------------------------------------------------------------ construction

    def _tokenizer(self, width: int) -> MultiModalPatchEmbeddings:
        """The v1.3 patch embedding (same settings as this encoder's) at ``width``."""
        return MultiModalPatchEmbeddings(
            self.supported_modality_names,
            self.max_patch_size,
            width,
            tokenization_config=self.tokenization_config,
            use_linear_patch_embed=self.use_linear_patch_embed,
            band_dropout_rate=0.0,
            random_band_dropout=self.random_band_dropout,
            band_dropout_modalities=self.band_dropout_modalities,
            patch_embed_hidden_sizes=self.patch_embed_hidden_sizes,
            post_proj_hidden_sizes=self.post_proj_hidden_sizes,
            per_patch_resize=self.per_patch_resize,
        )

    def build_target_patch_embeddings(self) -> nn.Module:
        """The projection-only target's patch embedding (``embedding_size`` wide).

        v1.3 deep-copies the online tokenizer at initialisation; with the narrow
        tokenizer that would make the targets ``cell_dim`` wide, so a fresh
        ``embedding_size`` tokenizer is initialised the same way instead.
        """
        if not self.narrow_tokenizer:
            return deepcopy(self.patch_embeddings)
        target = self._tokenizer(self.embedding_size)
        target.apply(self._init_weights)
        return target

    def apply_compile(self) -> None:
        """Compile the trunk, the cell stage and the read, block by block."""
        super().apply_compile()
        for block in self.cell_blocks:
            block.apply_compile()
        self.cell_read.apply_compile()

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        x: MaskedOlmoEarthSample,
        patch_size: int,
        *args: Any,
        token_exit_cfg: dict | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """:meth:`Encoder.forward`; ``token_exit_cfg`` is not supported.

        The target is the projection-only target (``projection_only_target=True``).
        """
        if token_exit_cfg is not None:
            raise ValueError(
                "the factorized encoder has no token exits; use projection_only_target"
            )
        return super().forward(x, patch_size, *args, **kwargs)

    def _cell_grid(
        self, tokens_only_dict: dict[str, Tensor], only_decode_modalities: list[str]
    ) -> tuple[int, int]:
        """The shared ``(h, w)`` patch grid; every encodable modality must be spatial."""
        grid = self._patch_grid_hw(tokens_only_dict)
        for name, tokens in tokens_only_dict.items():
            if Modality.get(name).is_spatial:
                if tuple(tokens.shape[1:3]) != grid:
                    raise ValueError(
                        f"{name} is on a {tuple(tokens.shape[1:3])} patch grid, not the "
                        f"shared {grid}"
                    )
            elif name not in only_decode_modalities:
                raise NotImplementedError(
                    f"the factorized encoder needs spatial inputs, got {name}"
                )
        return grid

    def _cell_ids(
        self, tokens_only_dict: dict[str, Tensor], layout: TokenLayout
    ) -> Tensor:
        """Row-major patch cell of every token, ``[1, N]`` long, in collapsed order.

        Non-spatial tokens get ``-1``. Built from shapes alone (gabrielt's
        ``build_cell_ids`` from the joint-latent encoder).
        """
        n_h, n_w = self._patch_grid_hw(tokens_only_dict)
        ids: dict[str, Tensor] = {}
        for name in layout.modalities:
            tokens = tokens_only_dict[name]
            shape = (1, *tokens.shape[1:-1])
            if Modality.get(name).is_spatial:
                grid = torch.arange(n_h * n_w, device=tokens.device).view(n_h, n_w)
                ids[name] = grid.view(1, n_h, n_w, *([1] * (len(shape) - 3))).expand(
                    shape
                )
            else:
                ids[name] = torch.full(
                    shape, -1, dtype=torch.long, device=tokens.device
                )
        return layout.collapse(ids)

    def _read_cells(self, tokens: Tensor, member: Tensor | None, cells: int) -> Tensor:
        """The cell read: ``tokens`` ``[G, Nk, cell_dim]`` -> ``[G, cells * slots, D]``.

        Args:
            tokens: Cell-stage outputs (after ``cell_norm``).
            member: ``[G, cells, Nk]`` bool, token ``k`` is a visible token of cell ``c``;
                None means every token belongs to the one cell of its group.
            cells: Cells per group.
        """
        g, nk, _ = tokens.shape
        slots = self.cell_slots
        if member is None:
            mean = tokens.mean(dim=1, keepdim=True)
            mask = None
        else:
            weights = member.to(tokens.dtype)
            counts = weights.sum(dim=-1, keepdim=True).clamp(min=1)
            mean = (weights @ tokens) / counts
            # Column 0 is the null key, which every cell sees.
            mask = torch.cat([member.new_ones(g, cells, 1), member], dim=-1)
            if slots > 1:
                mask = mask.repeat_interleave(slots, dim=1)
            mask = mask[:, None]
        queries = self.cell_query.to(mean.dtype) + self.cell_mean_proj(mean)[:, :, None]
        queries = queries.reshape(g, cells * slots, -1)
        keys = torch.cat(
            [self.cell_null.to(tokens.dtype).expand(g, 1, -1), tokens], dim=1
        )
        return self.cell_read(x=queries, y=keys, attn_mask=mask)

    def _cells_sequence(
        self,
        tokens: Tensor,
        mask: Tensor,
        positions: Tensor,
        cell_ids: Tensor,
        num_cells: int,
        max_length: int,
    ) -> Tensor:
        """Sequence layout: compact the visible tokens, attend within cells."""
        visible = mask == MaskValue.ONLINE_ENCODER.value
        x, indices, valid, _, _ = self.remove_masked_tokens(tokens, visible, max_length)
        positions = self.gather_unmasked(positions, indices, valid)
        length = valid.shape[1]
        cell = cell_ids.expand(x.shape[0], -1).gather(1, indices[:, :length])
        x = self.cell_down(x)
        same = (cell[:, :, None] == cell[:, None, :]) & valid[:, None, :]
        # Each token may also attend to itself, so no row is empty (padding rows).
        same = same | torch.eye(length, dtype=torch.bool, device=x.device)
        attn_mask = same[:, None]
        for blk in self.cell_blocks:
            x = blk(x=x, attn_mask=attn_mask, rope_positions=positions)
        x = self.cell_norm(x)
        cells = torch.arange(num_cells, device=x.device)
        member = (cell[:, None, :] == cells[None, :, None]) & valid[:, None, :]
        return self._read_cells(x, member, num_cells)

    def _cells_grouped(
        self,
        tokens_dict: dict[str, Tensor],
        masks_dict: dict[str, Tensor],
        positions: Tensor,
        layout: TokenLayout,
        only_decode_modalities: list[str],
        fast_pass: bool,
    ) -> Tensor:
        """Grouped layout: ``[B * cells, tokens per cell, dim]`` with key masks."""
        position_dict = layout.split(positions)
        parts, masks, poss = [], [], []
        for name in layout.modalities:
            if name in only_decode_modalities:
                continue
            t = tokens_dict[name]
            b, h, w = t.shape[:3]
            parts.append(t.reshape(b * h * w, -1, t.shape[-1]))
            mask_name = MaskedOlmoEarthSample.get_masked_modality_name(name)
            masks.append(masks_dict[mask_name].reshape(b * h * w, -1))
            pos = position_dict[name]
            poss.append(pos.reshape(b * h * w, -1, pos.shape[-1]))
        x = self.cell_down(torch.cat(parts, dim=1))
        pos = torch.cat(poss, dim=1)
        if fast_pass:
            # As the v1.3 encoder's fast pass: every token takes part.
            valid = None
            attn_mask = None
        else:
            valid = torch.cat(masks, dim=1) == MaskValue.ONLINE_ENCODER.value
            eye = torch.eye(valid.shape[1], dtype=torch.bool, device=x.device)
            attn_mask = (valid[:, None, :] | eye)[:, None]
        for blk in self.cell_blocks:
            x = blk(x=x, attn_mask=attn_mask, rope_positions=pos)
        x = self.cell_norm(x)
        member = None if valid is None else valid[:, None, :]
        return self._read_cells(x, member, 1)

    def _trunk_positions(
        self, batch: int, grid: tuple[int, int], gsd_ratio: float, device: torch.device
    ) -> Tensor:
        """``[B, cells * slots, 2]`` ``(row, col)`` of every trunk token."""
        rows = torch.arange(grid[0], device=device, dtype=torch.float32) * gsd_ratio
        cols = torch.arange(grid[1], device=device, dtype=torch.float32) * gsd_ratio
        row_g, col_g = torch.meshgrid(rows, cols, indexing="ij")
        rc = torch.stack([row_g, col_g], dim=-1).reshape(-1, 2)
        if self.cell_slots > 1:
            rc = rc.repeat_interleave(self.cell_slots, dim=0)
        return rc.unsqueeze(0).expand(batch, -1, -1)

    def apply_attn(
        self,
        x: dict[str, Tensor],
        timestamps: Tensor,
        patch_size: int,
        input_res: int,
        token_exit_cfg: dict[str, int] | None = None,
        fast_pass: bool = False,
        location_query_patch_size: int | None = None,
        searchlight: Any = None,
        only_decode_modalities: list[str] = [],
        max_length: int | None = None,
        compact_pooler_read: bool = False,
    ) -> tuple[dict[str, Tensor], dict[str, Any] | None, dict[str, Any] | None]:
        """Cell stage, cell read, trunk and AttentionPooler (see the module docstring).

        ``compact_pooler_read`` is accepted and ignored: the pooler already reads the
        cell tokens.
        """
        if token_exit_cfg is not None:
            raise ValueError("the factorized encoder has no token exits")
        if searchlight is not None:
            raise NotImplementedError("searchlight is not supported")
        assert self.attention_pooler is not None
        tokens_only_dict, original_masks_dict, layout = (
            self.split_tokens_masks_and_dims(x)
        )
        grid = self._cell_grid(tokens_only_dict, only_decode_modalities)
        num_cells = grid[0] * grid[1]
        tokens_dict = self.composite_encodings.forward(
            {
                name: tokens
                for name, tokens in tokens_only_dict.items()
                if name not in only_decode_modalities
            },
            timestamps,
            patch_size,
            input_res,
        )
        tokens_dict = {**tokens_only_dict, **tokens_dict}
        positions = self.build_rope_positions(
            tokens_only_dict,
            original_masks_dict,
            patch_size,
            input_res,
            timestamps=timestamps,
            only_decode_modalities=only_decode_modalities,
            layout=layout,
        )
        assert positions is not None
        batch = positions.shape[0]
        use_sequence = (
            not fast_pass
            and max_length is not None
            and max_length <= self.seq_layout_max_tokens
        )
        if use_sequence:
            assert max_length is not None
            tokens, mask = self.collapse_and_combine_hwtc(
                {**tokens_dict, **original_masks_dict}, layout
            )
            cells = self._cells_sequence(
                tokens,
                mask,
                positions,
                self._cell_ids(tokens_only_dict, layout),
                num_cells,
                max_length,
            )
        else:
            cells = self._cells_grouped(
                tokens_dict,
                original_masks_dict,
                positions,
                layout,
                only_decode_modalities,
                fast_pass,
            ).reshape(batch, num_cells * self.cell_slots, -1)

        gsd_ratio = (
            CompositeEncodings.calculate_gsd_ratio(input_res, patch_size)
            * self.rope_coordinate_scale
        )
        cell_positions = self._trunk_positions(batch, grid, gsd_ratio, cells.device)
        trunk_positions = cell_positions
        if PositionEncoding.is_3d_rope(self.position_encoding):
            trunk_positions = torch.cat(
                [
                    cell_positions.new_zeros(*cell_positions.shape[:2], 1),
                    cell_positions,
                ],
                dim=-1,
            )
        for blk in self.blocks:
            cells = blk(x=cells, rope_positions=trunk_positions)
        cells = self.norm(cells)

        location_tokens, location_query_positions, student_location_tokens = (
            self.attention_pooler(
                patch_tokens=cells,
                patch_positions=cell_positions,
                visible_mask=None,
                spatial_grid=grid,
                patch_size=patch_size,
                gsd_ratio=gsd_ratio,
                location_query_patch_size=location_query_patch_size,
            )
        )
        location_token_output: dict[str, Any] = {
            "location_tokens": location_tokens,
            "location_query_positions": location_query_positions,
        }
        if student_location_tokens is not None:
            location_token_output["student_location_tokens"] = student_location_tokens

        # Per-token outputs: each token's cell (mean over its slots), broadcast.
        per_cell = cells.reshape(batch, num_cells, self.cell_slots, -1).mean(dim=2)
        per_cell = per_cell.reshape(batch, grid[0], grid[1], -1)
        tokens_per_modality: dict[str, Tensor] = {}
        for name, tokens in tokens_only_dict.items():
            shape = (*tokens.shape[:-1], per_cell.shape[-1])
            if Modality.get(name).is_spatial:
                extra = [1] * (tokens.ndim - 4)
                tokens_per_modality[name] = per_cell.view(
                    batch, grid[0], grid[1], *extra, -1
                ).expand(shape)
            else:
                tokens_per_modality[name] = per_cell.new_zeros(shape)
        tokens_per_modality.update(original_masks_dict)
        return tokens_per_modality, None, location_token_output


@dataclass
class FactorizedEncoderConfig(EncoderConfig):
    """Config of :class:`FactorizedEncoder` (``depth`` is the trunk depth).

    Args:
        cell_dim: Width of the narrow tokenizer and the cell stage.
        cell_depth: Blocks of the cell stage.
        cell_num_heads: Heads of the cell stage (None: ``cell_dim // 64``).
        cell_slots: Trunk tokens per patch cell.
        narrow_tokenizer: Embed patches straight to ``cell_dim``.
        seq_layout_max_tokens: Largest static visible-token bound that uses the
            sequence layout (see :class:`FactorizedEncoder`).
    """

    cell_dim: int = 256
    cell_depth: int = 2
    cell_num_heads: int | None = None
    cell_slots: int = 1
    narrow_tokenizer: bool = True
    seq_layout_max_tokens: int = 1024

    @classmethod
    def from_encoder_config(
        cls, config: EncoderConfig, **cell_kwargs: Any
    ) -> FactorizedEncoderConfig:
        """This config with every field of ``config`` and the given cell settings."""
        values = {f.name: getattr(config, f.name) for f in fields(EncoderConfig)}
        return cls(**values, **cell_kwargs)

    def validate(self) -> None:
        """Validate the configuration."""
        super().validate()
        if self.attention_pooler_config is None:
            raise ValueError("the factorized encoder needs an attention_pooler_config")
        if self.cell_slots < 1 or self.cell_depth < 0:
            raise ValueError("cell_slots must be >= 1 and cell_depth >= 0")

    def build(self) -> FactorizedEncoder:  # type: ignore[override]
        """Build the encoder."""
        self.validate()
        kwargs = self.as_dict(exclude_none=True, recurse=False)
        kwargs.pop("supported_modality_names")
        kwargs["supported_modalities"] = self.supported_modalities
        logger.info(f"FactorizedEncoder kwargs: {kwargs}")
        return FactorizedEncoder(**kwargs)
