"""R1 front-end: OlmoEarth's S2 input goes through a frozen annual compression model first.

The compression model (olmoearth_compress run ``compress_r1_r1``, "R1": per-pixel temporal Transformer + ConvNeXt,
trained to reconstruct every S2/Landsat capture of a year from a 128-d uint8 code per 10 m pixel) encodes the S2
time series of a sample into one code per pixel. Only S2 pixels the encoder may see are encoded (mask value
ONLINE_ENCODER, not missing), so a masked timestep never leaks into the code the online encoder reads; the target
projection gets an unmasked sample and so encodes every timestep. The code is then expanded back to the sample's
timesteps:

- ``decode``: R1's frozen decoder renders the 12 S2 bands at each timestep's date; they are re-normalized with
  OlmoEarth's S2 statistics and go through the unchanged S2 patch embedding.
- ``expand``: R1's decoder trunk (initialized from R1, trained with OlmoEarth) maps (code, date) to a 512-d feature
  per pixel and timestep, which replaces the 12 bands as the S2 patch embedding's input.

S1 and Landsat bypass the front-end. R1 never sees Landsat here (OlmoEarth's is L1; R1 was trained on L2 with 15%
Landsat input dropout).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.data.normalize import load_computed_config
from olmoearth_pretrain.datatypes import MaskValue
from olmoearth_pretrain.nn.r1_front.compress_model import CompressionModel, ModelConfig, time_features

logger = logging.getLogger(__name__)

S2 = "sentinel2_l2a"
OE_STD_MULTIPLIER = 2.0  # dataset.py normalizes with the computed stats, mean +- 2 std -> [0, 1]
# R1's per-band mean / std of S2 reflectance (olmoearth_compress/stats.json), band order = OlmoEarth's
# (B02 B03 B04 B08 B05 B06 B07 B8A B11 B12 B01 B09).
R1_S2_MEAN = (0.1002, 0.12169, 0.12665, 0.28029, 0.16458, 0.24161, 0.26979, 0.28768, 0.21271, 0.15259, 0.09244, 0.29201)
R1_S2_STD = (0.15582, 0.15058, 0.15829, 0.15417, 0.15299, 0.14507, 0.14823, 0.14737, 0.10544, 0.09683, 0.15279, 0.14569)
R1_CLIP = 8.0
EXPAND_DIM = 512  # R1 decoder width (d_dim)
# Work per chunk of the batch: the temporal Transformer's MLP over [pixels, tokens, 4 x 384] and the decoder's
# [pixels x timesteps, 512] hidden state would otherwise need tens of GB at the largest crops.
ENC_PIXELS_PER_CHUNK = 1 << 18
DEC_PIXEL_STEPS_PER_CHUNK = 1 << 21


@dataclass
class R1FrontConfig(Config):
    """Where the compression checkpoint lives and how its code is expanded (``decode`` or ``expand``)."""

    ckpt_path: str
    mode: str = "decode"
    prefix: int = 128

    def validate(self) -> None:
        """Check the mode."""
        if self.mode not in ("decode", "expand"):
            raise ValueError(f"unknown R1 front mode {self.mode}")

    def build(self) -> R1Front:
        """Load the checkpoint into an R1Front."""
        self.validate()
        return R1Front(self.ckpt_path, self.mode, self.prefix)


def days_from_civil(day: torch.Tensor, month0: torch.Tensor, year: torch.Tensor) -> torch.Tensor:
    """Days since 1970-01-01 (proleptic Gregorian), elementwise."""
    m = month0 + 1
    y = year - (m <= 2).long()
    era = torch.div(y, 400, rounding_mode="floor")
    yoe = y - era * 400
    mp = (m + 9) % 12
    doy = torch.div(153 * mp + 2, 5, rounding_mode="floor") + day - 1
    doe = yoe * 365 + torch.div(yoe, 4, rounding_mode="floor") - torch.div(yoe, 100, rounding_mode="floor") + doy
    return era * 146097 + doe - 719468


class R1Front(nn.Module):
    """S2 [B,H,W,T,12] (OlmoEarth-normalized) + mask + timestamps -> per-timestep S2 input from R1's code."""

    def __init__(self, ckpt_path: str, mode: str = "decode", prefix: int = 128):
        """Load R1 (frozen); in ``expand`` mode the decoder trunk stays trainable."""
        super().__init__()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mc = ck["cfg"]["model"]
        cfg = ModelConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in mc.items()})
        if cfg.decoder != "mlp" or "s2" not in cfg.sensors:
            raise ValueError("R1Front needs an MLP decoder with an s2 head")
        self.r1 = CompressionModel(cfg)
        self.r1.load_state_dict(ck["model"])
        self.mode, self.prefix, self.ckpt_path = mode, prefix, ckpt_path
        for p in self.r1.parameters():
            p.requires_grad = False
        if mode == "expand":
            dec = self.r1.decoder
            for mod in (dec.z_in, dec.t_in, dec.layers, dec.norms):
                for p in mod.parameters():
                    p.requires_grad = True
        stats = load_computed_config()[S2]
        bands = Modality.SENTINEL2_L2A.band_order
        mean = torch.tensor([stats[b]["mean"] for b in bands], dtype=torch.float32)
        std = torch.tensor([stats[b]["std"] for b in bands], dtype=torch.float32)
        self.register_buffer("oe_min", mean - OE_STD_MULTIPLIER * std, persistent=False)
        self.register_buffer("oe_max", mean + OE_STD_MULTIPLIER * std, persistent=False)
        self.register_buffer("r1_mean", torch.tensor(R1_S2_MEAN), persistent=False)
        self.register_buffer("r1_std", torch.tensor(R1_S2_STD), persistent=False)
        logger.info(f"R1 front ({mode}) from {ckpt_path}: {sum(p.numel() for p in self.r1.parameters()) / 1e6:.1f}M params")

    @property
    def out_channels(self) -> int:
        """Channels of the S2 tensor the patch embedding sees."""
        return 12 if self.mode == "decode" else EXPAND_DIM

    def train(self, mode: bool = True) -> R1Front:
        """R1 always runs in eval mode (no gradient checkpointing; it has no dropout)."""
        super().train(mode)
        self.r1.eval()
        return self

    def _dates(self, timestamps: torch.Tensor, present: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """timestamps [B,T,3] (day, month0, year), present [B,T] -> rel (years since the first present step), doy."""
        ts = timestamps.long()
        days = days_from_civil(ts[..., 0], ts[..., 1], ts[..., 2])
        jan1 = days_from_civil(torch.ones_like(ts[..., 0]), torch.zeros_like(ts[..., 1]), ts[..., 2])
        doy = (days - jan1).clamp(0, 365).float()
        big = torch.iinfo(torch.long).max
        first = torch.where(present, days, torch.full_like(days, big)).min(1, keepdim=True).values
        first = torch.where(first == big, days[:, :1], first)
        rel = ((days - first).float() / 365.25).clamp(-1.0, 2.0)
        return rel, doy

    def forward(self, s2: torch.Tensor, mask: torch.Tensor, timestamps: torch.Tensor) -> torch.Tensor:
        """s2 [B,H,W,T,12] normalized (MISSING_VALUE where missing), mask [B,H,W,T,bandsets] -> [B,H,W,T,C]."""
        B, H, W, T, C = s2.shape
        s2 = s2.float()
        missing = (s2 == MISSING_VALUE).any(-1)  # [B,H,W,T]
        dn = s2 * (self.oe_max - self.oe_min) + self.oe_min
        refl = dn / 10000.0
        has = ~missing & (refl > 0).any(-1)
        vis = has & (mask[..., 0] == MaskValue.ONLINE_ENCODER.value)
        x = ((refl - self.r1_mean) / self.r1_std).clamp(-R1_CLIP, R1_CLIP)
        x = torch.where(vis[..., None], x, torch.zeros_like(x))
        rel, doy = self._dates(timestamps[:, :T], has.flatten(1, 2).any(1))
        xt, vt = x.permute(0, 3, 4, 1, 2), vis.permute(0, 3, 1, 2)  # [B,T,C,H,W], [B,T,H,W]
        with torch.no_grad(), torch.autocast(s2.device.type, dtype=torch.bfloat16, enabled=s2.is_cuda):
            f = torch.cat([
                self.r1.temporal({"s2": {"x": xt[i:j], "rel": rel[i:j], "doy": doy[i:j]}}, {"s2": vt[i:j]})
                for i, j in _chunks(B, H * W, ENC_PIXELS_PER_CHUNK)
            ])
            f = self.r1.spatial(self.r1.lift(f))
            u = torch.tanh(self.r1.code(self.r1.code_norm(f.permute(0, 2, 3, 1)))).permute(0, 3, 1, 2)
        z = self.r1.dequantize(self.r1.quantize(u.float(), train=False))  # [B,128,H,W]
        dec_chunks = list(_chunks(B, H * W * T, DEC_PIXEL_STEPS_PER_CHUNK))
        if self.mode == "decode":
            with torch.no_grad(), torch.autocast(s2.device.type, dtype=torch.bfloat16, enabled=s2.is_cuda):
                p = torch.cat([self.r1.decoder(z[i:j], self.prefix, "s2", rel[i:j], doy[i:j]).float() for i, j in dec_chunks])
            out_refl = p.permute(0, 3, 4, 1, 2) * self.r1_std + self.r1_mean  # [B,H,W,T,12]
            out = (out_refl * 10000.0 - self.oe_min) / (self.oe_max - self.oe_min)
            return torch.where(missing[..., None], s2, out)
        # expand: the decoder's hidden state before its output heads (trainable trunk, recomputed in backward)
        h = torch.cat([
            checkpoint(self._trunk, z[i:j], rel[i:j], doy[i:j], use_reentrant=False) if torch.is_grad_enabled()
            else self._trunk(z[i:j], rel[i:j], doy[i:j])
            for i, j in dec_chunks
        ])
        return torch.where(missing[..., None], torch.zeros_like(h), h)

    def _trunk(self, z: torch.Tensor, rel: torch.Tensor, doy: torch.Tensor) -> torch.Tensor:
        """R1 decoder up to (not including) its output heads -> [B,H,W,T,512]."""
        dec = self.r1.decoder
        hz = dec.z_in(dec.code_input(z, self.prefix))  # [B,H,W,d]
        oh = torch.zeros(*rel.shape, len(dec.sensors), device=z.device, dtype=hz.dtype)
        oh[..., dec.sensors.index("s2")] = 1
        ht = dec.t_in(torch.cat([time_features(rel, doy, dec.cfg.n_harm).to(hz.dtype), oh], -1))  # [B,T,d]
        h = F.gelu(hz[:, :, :, None] + ht[:, None, None])  # [B,H,W,T,d]
        for lin, nrm in zip(dec.layers, dec.norms):
            h = h + F.gelu(lin(nrm(h)))
        return h


def _chunks(n: int, per_item: int, budget: int):
    """Batch slices [i, j) with (j - i) * per_item <= budget (at least one item each)."""
    step = max(1, budget // max(per_item, 1))
    for i in range(0, n, step):
        yield i, min(n, i + step)
