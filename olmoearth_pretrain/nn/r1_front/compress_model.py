"""Vendored from olmoearth_compress (local repo, /weka/dfive-default/agent/favyen/2026-12-03-favyen-satellite-compression/
olmoearth_compress, commit 11a5121, olmoearth_compress/model.py) so OlmoEarth can load the compression checkpoints.

Annual per-pixel compression model: capture tokens -> per-pixel temporal Transformer -> spatial stage ->
uint8 code z [B,D,H,W] -> implicit decoder D(z, date, sensor) -> band values of any capture of the year."""

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SENSOR_CHANNELS = {"s2": 12, "landsat": 8, "landsat_l1": 11}  # decoded bands
SENSOR_IN_CHANNELS = {"s2": 10, "landsat": 8, "landsat_l1": 11}  # encoder input bands (S2 without B01/B09)


@dataclass
class ModelConfig:
    sensors: tuple = ("s2", "landsat")
    n_harm: int = 8  # Fourier harmonics of DOY and of relative time
    # temporal encoder
    t_dim: int = 384
    t_depth: int = 6
    t_heads: int = 6
    k_enc: dict = field(default_factory=lambda: {"s2": 32, "landsat": 16, "landsat_l1": 8})  # tokens/pixel cap
    grad_ckpt: bool = True
    stem_dim: int = 0  # >0: per-capture 2x conv3x3 stem (5x5 receptive field) features appended to token inputs
    # spatial stage: "convnext" | "none" | "vit" | "na" (5x5 neighbourhood attention)
    spatial: str = "convnext"
    s_dim: int = 512
    s_depth: int = 4
    s_kernel: int = 7
    vit_patch: int = 4
    vit_depth: int = 8
    vit_heads: int = 8
    na_depth: int = 2
    na_window: int = 5
    na_heads: int = 8
    # code
    code_dim: int = 128
    prefixes: tuple = (32, 64, 128)  # Matryoshka prefixes (decoded every step); (128,) = fixed
    # decoder: "mlp" | "harmonic" | "xattn" (date query cross-attends to code tokens)
    decoder: str = "mlp"
    d_dim: int = 512
    d_depth: int = 3
    d_conv: bool = False  # 3x3 conv over the code map before decoding (big-decoder arm)
    harm_k: int = 6  # harmonic decoder: DOY harmonics in the basis
    x_dim: int = 256  # xattn decoder width
    x_depth: int = 4  # cross-attention layers
    x_heads: int = 8
    x_self: int = 2  # self-attention layers over the code tokens (once per pixel)
    x_group: int = 8  # code dims per token (128 -> 16 tokens; prefix p keeps the first p / x_group)
    x_nbr: int = 0  # >0: also attend to the x_nbr x x_nbr neighbourhood of codes (one token per pixel)


def time_features(rel: torch.Tensor, doy: torch.Tensor, n: int) -> torch.Tensor:
    """rel (years since span start), doy (0..365) -> [..., 4n] Fourier features."""
    k = torch.arange(1, n + 1, device=rel.device, dtype=torch.float32)
    a = 2 * math.pi * doy.float().unsqueeze(-1) * k / 365.25
    b = math.pi * rel.float().unsqueeze(-1) * k / 1.5  # period 3 years: monotone within a ~1-year span
    return torch.cat([a.sin(), a.cos(), b.sin(), b.cos()], -1)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp: int = 4):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp * dim), nn.GELU(), nn.Linear(mlp * dim, dim))
        self.heads = heads

    def forward(self, x, mask=None):
        """x [N,L,d]; mask [N,L] bool (True = attend) or None."""
        N, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(N, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        am = None if mask is None else mask[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
        x = x + self.proj(a.transpose(1, 2).reshape(N, L, d))
        return x + self.mlp(self.n2(x))


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, kernel: int = 7):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x):
        y = self.dw(x).permute(0, 2, 3, 1)
        y = self.mlp(self.norm(y)) * self.gamma
        return x + y.permute(0, 3, 1, 2)


class TemporalEncoder(nn.Module):
    """Per pixel: up to k_enc[s] tokens per sensor + one CLS token -> CLS output."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.t_dim
        sd = cfg.stem_dim
        self.inp = nn.ModuleDict({s: nn.Linear(SENSOR_IN_CHANNELS[s] + sd, d) for s in cfg.sensors})
        self.stem = nn.ModuleDict({s: nn.Sequential(nn.Conv2d(SENSOR_IN_CHANNELS[s] + 1, sd, 3, padding=1), nn.GELU(),
                                                    nn.Conv2d(sd, sd, 3, padding=1)) for s in cfg.sensors}) if sd else None
        self.sens = nn.ParameterDict({s: nn.Parameter(torch.zeros(d)) for s in cfg.sensors})
        self.time = nn.Linear(4 * cfg.n_harm, d)
        self.cls = nn.Parameter(torch.zeros(d))
        self.blocks = nn.ModuleList([Block(d, cfg.t_heads) for _ in range(cfg.t_depth)])
        self.norm = nn.LayerNorm(d)
        nn.init.normal_(self.cls, std=0.02)
        for p in self.sens.values():
            nn.init.normal_(p, std=0.02)

    def tokens(self, s: str, b: dict, enc_mask: torch.Tensor):
        """b: batch dict of sensor s; enc_mask [B,T,H,W] -> tokens [N,K,d], valid [N,K] with N = B*H*W."""
        x = b["x"]  # [B,T,C,H,W]
        B, T, C, H, W = x.shape
        K = min(self.cfg.k_enc[s], T)
        m = enc_mask.permute(0, 2, 3, 1).reshape(-1, T)  # [N,T]
        key = m.float() + torch.rand_like(m, dtype=torch.float32) * 0.5
        idx = key.topk(K, dim=1).indices  # valid first, random among valid
        valid = m.gather(1, idx)
        cin = SENSOR_IN_CHANNELS[s]
        if self.stem is None:
            xs = x.permute(0, 3, 4, 1, 2).reshape(-1, T, C)
        else:
            # per-capture spatial context; pixels outside the encode mask (held out / not clear) are zeroed first
            em = enc_mask[:, :, None].to(x.dtype)
            xin = x[:, :, :cin] * em
            f = self.stem[s](torch.cat([xin, em], 2).reshape(B * T, cin + 1, H, W).to(self.time.weight.dtype))
            xa = torch.cat([xin.to(f.dtype), f.view(B, T, -1, H, W)], 2)
            cin = xa.shape[2]
            xs = xa.permute(0, 3, 4, 1, 2).reshape(-1, T, cin)
        xs = xs[..., :cin].gather(1, idx[..., None].expand(-1, -1, cin))
        tf = time_features(b["rel"], b["doy"], self.cfg.n_harm)  # [B,T,F]
        tf = tf[:, None, None].expand(B, H, W, T, tf.shape[-1]).reshape(-1, T, tf.shape[-1])
        tf = tf.gather(1, idx[..., None].expand(-1, -1, tf.shape[-1]))
        tok = self.inp[s](xs.to(self.time.weight.dtype)) + self.time(tf) + self.sens[s]
        return tok, valid

    def forward(self, batch: dict, enc_masks: dict) -> torch.Tensor:
        toks, valids = [], []
        B, _, _, H, W = batch["s2"]["x"].shape
        for s in self.cfg.sensors:
            if s in batch:
                t, v = self.tokens(s, batch[s], enc_masks[s])
                toks.append(t)
                valids.append(v)
        N = B * H * W
        cls = self.cls.expand(N, 1, -1).to(toks[0].dtype)
        x = torch.cat([cls] + toks, 1)
        mask = torch.cat([torch.ones(N, 1, dtype=torch.bool, device=x.device)] + valids, 1)
        for blk in self.blocks:
            if self.cfg.grad_ckpt and self.training:
                x = checkpoint(blk, x, mask, use_reentrant=False)
            else:
                x = blk(x, mask)
        out = self.norm(x[:, 0])  # [N,d]
        return out.view(B, H, W, -1).permute(0, 3, 1, 2)


class SpatialViT(nn.Module):
    """Patchify the 10 m feature map, global attention, unpatchify, add skip, refine with 2 ConvNeXt blocks."""

    def __init__(self, cfg: ModelConfig, max_hw: int = 128):
        super().__init__()
        p, d = cfg.vit_patch, cfg.s_dim
        self.p = p
        self.embed = nn.Conv2d(d, d, p, stride=p)
        n = max_hw // p
        self.pos = nn.Parameter(torch.zeros(1, n * n, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(d, cfg.vit_heads) for _ in range(cfg.vit_depth)])
        self.norm = nn.LayerNorm(d)
        self.unpatch = nn.Linear(d, d * p * p)
        self.refine = nn.Sequential(ConvNeXtBlock(d, 7), ConvNeXtBlock(d, 7))
        self.max_n = n
        self.cfg = cfg

    def forward(self, f):
        B, d, H, W = f.shape
        g = self.embed(f)  # [B,d,h,w]
        h, w = g.shape[-2:]
        pos = self.pos.view(1, self.max_n, self.max_n, d)[:, :h, :w].reshape(1, h * w, d)
        x = g.flatten(2).transpose(1, 2) + pos
        for blk in self.blocks:
            x = checkpoint(blk, x, use_reentrant=False) if (self.cfg.grad_ckpt and self.training) else blk(x)
        x = self.unpatch(self.norm(x))  # [B,hw,d*p*p]
        x = x.view(B, h, w, d, self.p, self.p).permute(0, 3, 1, 4, 2, 5).reshape(B, d, H, W)
        return self.refine(f + x)


class Decoder(nn.Module):
    """Implicit per-pixel decoder. Query = (code map, sensor, capture date) -> band values."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D, d = cfg.code_dim, cfg.d_dim
        npre = len(cfg.prefixes)
        self.conv = nn.Conv2d(D, D, 3, padding=1) if cfg.d_conv else None
        F_ = 4 * cfg.n_harm
        self.sensors = list(cfg.sensors)
        if cfg.decoder == "mlp":
            self.z_in = nn.Linear(D + npre, d)
            self.t_in = nn.Linear(F_ + len(self.sensors), d)
            self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(cfg.d_depth - 1)])
            self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(cfg.d_depth - 1)])
            self.heads = nn.ModuleDict({s: nn.Linear(d, SENSOR_CHANNELS[s]) for s in cfg.sensors})
        else:  # harmonic: z -> per-band coefficients of a fixed temporal basis
            self.nb = 3 + 2 * cfg.harm_k
            self.trunk = nn.Sequential(nn.Linear(D + npre, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
            self.heads = nn.ModuleDict({s: nn.Linear(d, SENSOR_CHANNELS[s] * self.nb) for s in cfg.sensors})

    def basis(self, rel, doy):
        k = torch.arange(1, self.cfg.harm_k + 1, device=rel.device, dtype=torch.float32)
        a = 2 * math.pi * doy.float().unsqueeze(-1) * k / 365.25
        r = (rel.float() - 0.5).unsqueeze(-1)
        return torch.cat([torch.ones_like(r), r, r * r, a.sin(), a.cos()], -1)  # [...,nb]

    def code_input(self, z: torch.Tensor, prefix: int) -> torch.Tensor:
        """z [B,D,H,W] in [-1,1] -> zero beyond prefix, + prefix one-hot -> [B,H,W,D+npre]."""
        if self.conv is not None:
            z = z + self.conv(z)
        B, D, H, W = z.shape
        keep = (torch.arange(D, device=z.device) < prefix).to(z.dtype)
        zz = (z * keep.view(1, D, 1, 1)).permute(0, 2, 3, 1)
        oh = torch.zeros(B, H, W, len(self.cfg.prefixes), device=z.device, dtype=z.dtype)
        oh[..., list(self.cfg.prefixes).index(prefix)] = 1
        return torch.cat([zz, oh], -1)

    def forward(self, z: torch.Tensor, prefix: int, sensor: str, rel: torch.Tensor, doy: torch.Tensor):
        """z [B,D,H,W]; rel/doy [B,Q] query dates -> [B,Q,C,H,W]."""
        zi = self.code_input(z, prefix)  # [B,H,W,Din]
        if self.cfg.decoder == "mlp":
            hz = self.z_in(zi)  # [B,H,W,d]
            oh = torch.zeros(*rel.shape, len(self.sensors), device=z.device, dtype=hz.dtype)
            oh[..., self.sensors.index(sensor)] = 1
            ht = self.t_in(torch.cat([time_features(rel, doy, self.cfg.n_harm).to(hz.dtype), oh], -1))  # [B,Q,d]
            h = F.gelu(hz[:, None] + ht[:, :, None, None])  # [B,Q,H,W,d]
            for lin, nrm in zip(self.layers, self.norms):
                h = h + F.gelu(lin(nrm(h)))
            out = self.heads[sensor](h)  # [B,Q,H,W,C]
            return out.permute(0, 1, 4, 2, 3)
        coef = self.heads[sensor](self.trunk(zi))  # [B,H,W,C*nb]
        B, H, W, _ = coef.shape
        coef = coef.view(B, H, W, -1, self.nb)
        bas = self.basis(rel, doy).to(coef.dtype)  # [B,Q,nb]
        return torch.einsum("bhwcn,bqn->bqchw", coef, bas)


def _neighbourhood(x: torch.Tensor, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x [B,H,W,d] -> neighbours [B,H*W,w*w,d] (zero outside the map) and in-map mask [1,H*W,w*w]."""
    B, H, W, d = x.shape
    u = F.unfold(x.permute(0, 3, 1, 2), w, padding=w // 2)  # [B,d*w*w,HW]
    nb = u.view(B, d, w * w, H * W).permute(0, 3, 2, 1)
    ones = torch.ones(1, 1, H, W, device=x.device, dtype=x.dtype)
    ok = F.unfold(ones, w, padding=w // 2).view(1, w * w, H * W).permute(0, 2, 1) > 0.5
    return nb, ok


class NABlock(nn.Module):
    """Pre-norm transformer block where each pixel attends to its w x w neighbourhood (+ relative position bias)."""

    def __init__(self, dim: int, heads: int, window: int):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.bias = nn.Parameter(torch.zeros(heads, window * window))
        self.heads, self.w = heads, window

    def forward(self, x):
        """x [B,d,H,W] -> [B,d,H,W]."""
        B, d, H, W = x.shape
        h, dh = self.heads, d // self.heads
        y = x.permute(0, 2, 3, 1)
        q, k, v = self.qkv(self.n1(y)).chunk(3, -1)
        kn, ok = _neighbourhood(k, self.w)
        vn, _ = _neighbourhood(v, self.w)
        P = H * W
        q = q.reshape(B, P, h, dh)
        a = torch.einsum("bphd,bpkhd->bphk", q, kn.view(B, P, -1, h, dh)).float() / math.sqrt(dh)
        a = (a + self.bias[None, None]).masked_fill(~ok[:, :, None, :], float("-inf")).softmax(-1).to(vn.dtype)
        o = torch.einsum("bphk,bpkhd->bphd", a, vn.view(B, P, -1, h, dh)).reshape(B, H, W, d)
        y = y + self.proj(o)
        y = y + self.mlp(self.n2(y))
        return y.permute(0, 3, 1, 2)


class NAStack(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList([NABlock(cfg.s_dim, cfg.na_heads, cfg.na_window) for _ in range(cfg.na_depth)])

    def forward(self, f):
        for blk in self.blocks:
            f = checkpoint(blk, f, use_reentrant=False) if (self.cfg.grad_ckpt and self.training) else blk(f)
        return f


class XAttnLayer(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.nq = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.heads = heads

    def forward(self, h, mem, mmask):
        """h [B,Q,P,d] queries; mem [B,P,K,d] code tokens (shared by the Q queries); mmask [B|1,P,K] bool."""
        B, Q, P, d = h.shape
        nh, dh = self.heads, d // self.heads
        q = self.q(self.nq(h)).view(B, Q, P, nh, dh)
        k, v = self.kv(mem).view(B, P, -1, 2, nh, dh).unbind(3)
        a = torch.einsum("bqphd,bpkhd->bqphk", q, k).float() / math.sqrt(dh)
        a = a.masked_fill(~mmask[:, None, :, None, :], float("-inf")).softmax(-1).to(v.dtype)
        h = h + self.o(torch.einsum("bqphk,bpkhd->bqphd", a, v).reshape(B, Q, P, d))
        return h + self.mlp(self.n2(h))


class XAttnDecoder(nn.Module):
    """Code -> tokens of x_group dims (+ group embedding) -> self-attention (once per pixel); each (date, sensor) query
    then cross-attends to the pixel's code tokens (and, with x_nbr, one token per neighbouring pixel's code).
    Prefix p keeps the first p / x_group code tokens; neighbour tokens see the prefix-masked code + prefix one-hot."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D, d = cfg.code_dim, cfg.x_dim
        assert D % cfg.x_group == 0 and all(p % cfg.x_group == 0 for p in cfg.prefixes)
        self.G = D // cfg.x_group
        self.sensors = list(cfg.sensors)
        self.tok = nn.Linear(cfg.x_group, d)
        self.gemb = nn.Parameter(torch.randn(self.G, d) * 0.02)
        self.self_blocks = nn.ModuleList([Block(d, cfg.x_heads) for _ in range(cfg.x_self)])
        self.mem_norm = nn.LayerNorm(d)
        if cfg.x_nbr:
            self.nbr = nn.Linear(D + len(cfg.prefixes), d)
            self.nbr_pos = nn.Parameter(torch.randn(cfg.x_nbr ** 2, d) * 0.02)
            self.nbr_norm = nn.LayerNorm(d)
        self.q_in = nn.Sequential(nn.Linear(4 * cfg.n_harm + len(self.sensors), d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList([XAttnLayer(d, cfg.x_heads) for _ in range(cfg.x_depth)])
        self.out_norm = nn.LayerNorm(d)
        self.heads = nn.ModuleDict({s: nn.Linear(d, SENSOR_CHANNELS[s]) for s in cfg.sensors})

    def _ckpt(self, fn, *a):
        return checkpoint(fn, *a, use_reentrant=False) if (self.cfg.grad_ckpt and self.training) else fn(*a)

    def memory(self, z: torch.Tensor, prefix: int):
        B, D, H, W = z.shape
        P, G = H * W, self.G
        t = self.tok(z.permute(0, 2, 3, 1).reshape(B * P, G, self.cfg.x_group).to(self.gemb.dtype)) + self.gemb
        keep = torch.arange(G, device=z.device) < prefix // self.cfg.x_group
        m = keep[None].expand(B * P, G)
        for blk in self.self_blocks:
            t = self._ckpt(blk, t, m)
        mem = self.mem_norm(t).view(B, P, G, -1)
        mmask = keep.view(1, 1, G).expand(1, P, G)
        if self.cfg.x_nbr:
            kd = (torch.arange(D, device=z.device) < prefix).to(z.dtype)
            oh = torch.zeros(len(self.cfg.prefixes), device=z.device, dtype=z.dtype)
            oh[list(self.cfg.prefixes).index(prefix)] = 1
            zi = torch.cat([z.permute(0, 2, 3, 1) * kd, oh.expand(B, H, W, -1)], -1)
            nb, ok = _neighbourhood(self.nbr(zi.to(self.gemb.dtype)), self.cfg.x_nbr)
            mem = torch.cat([mem, self.nbr_norm(nb + self.nbr_pos)], 2)
            mmask = torch.cat([mmask, ok], 2)
        return mem, mmask

    def forward(self, z: torch.Tensor, prefix: int, sensor: str, rel: torch.Tensor, doy: torch.Tensor):
        """z [B,D,H,W]; rel/doy [B,Q] query dates -> [B,Q,C,H,W]."""
        B, D, H, W = z.shape
        mem, mmask = self.memory(z, prefix)
        oh = torch.zeros(*rel.shape, len(self.sensors), device=z.device, dtype=mem.dtype)
        oh[..., self.sensors.index(sensor)] = 1
        q = self.q_in(torch.cat([time_features(rel, doy, self.cfg.n_harm).to(mem.dtype), oh], -1))  # [B,Q,d]
        h = q[:, :, None].expand(-1, -1, H * W, -1)
        for layer in self.layers:
            h = self._ckpt(layer, h, mem, mmask)
        out = self.heads[sensor](self.out_norm(h))  # [B,Q,P,C]
        return out.view(B, rel.shape[1], H, W, -1).permute(0, 1, 4, 2, 3)


class CompressionModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.temporal = TemporalEncoder(cfg)
        self.lift = nn.Conv2d(cfg.t_dim, cfg.s_dim, 1)
        if cfg.spatial == "convnext":
            self.spatial = nn.Sequential(*[ConvNeXtBlock(cfg.s_dim, cfg.s_kernel) for _ in range(cfg.s_depth)])
        elif cfg.spatial == "vit":
            self.spatial = SpatialViT(cfg)
        elif cfg.spatial == "na":
            self.spatial = NAStack(cfg)
        else:
            self.spatial = nn.Identity()
        self.code_norm = nn.LayerNorm(cfg.s_dim)
        self.code = nn.Linear(cfg.s_dim, cfg.code_dim)
        self.decoder = XAttnDecoder(cfg) if cfg.decoder == "xattn" else Decoder(cfg)

    def forward(self, batch=None, cfg=None, _loss_fn=None):
        """DDP entry point: the training loss function runs inside forward so gradient hooks fire."""
        return _loss_fn(self, batch, cfg)

    def encode_float(self, batch: dict, enc_masks: dict) -> torch.Tensor:
        """-> u [B,D,H,W] in (-1,1) (pre-quantization)."""
        f = self.lift(self.temporal(batch, enc_masks))
        f = self.spatial(f)
        u = torch.tanh(self.code(self.code_norm(f.permute(0, 2, 3, 1))))
        return u.permute(0, 3, 1, 2)

    @staticmethod
    def quantize(u: torch.Tensor, train: bool) -> torch.Tensor:
        """(-1,1) -> uint8 levels 0..255 (as float); train: + U(-0.5,0.5) noise, eval: round."""
        q = (u + 1) * 127.5
        if train:
            return q + (torch.rand_like(q) - 0.5)
        return q.round().clamp(0, 255)

    @staticmethod
    def dequantize(q: torch.Tensor) -> torch.Tensor:
        return q / 127.5 - 1

    def encode_uint8(self, batch: dict, enc_masks: dict) -> torch.Tensor:
        return self.quantize(self.encode_float(batch, enc_masks), False).to(torch.uint8)
