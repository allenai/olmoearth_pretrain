"""The fast-short init options (``recipe_common.apply_model_options``).

``FR_MIMETIC_INIT`` (+ ``FR_MIMETIC_INIT_SCOPE``): mimetic attention init
(``nn.attention.mimetic_init_attention``); ``FR_PATCH_EMBED_INIT``: PCA patch-whitening
init of the online encoder's patch embeddings with statistics of its own. Off, the model
and its init are bit for bit unchanged; on, the intended products and nothing else, the
same parameters and buffers (final evals rebuild the model without the options and load
the checkpoint), and the lean step (eager, CPU, Muon) trains.
"""

import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from olmoearth_pretrain.nn.attention import (
    MIMETIC_DEFAULTS,
    Attention,
    mimetic_init_attention,
)
from olmoearth_pretrain.nn.latent_mim import PATCH_EMBED_INIT_SEED
from olmoearth_pretrain.nn.patch_whitening import (
    random_frames,
    whiten_patch_embeddings,
)
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from tests.unit.train.test_fr_model_options import (
    FAST_RECIPE,
    WHITENED,
    build_tiny,
    correlated_images,
    differing,
    fake_stats_file,
)
from tests.unit.train.test_lean import (  # noqa: F401  (fixtures)
    compact_dir,
    restore_matmul_precision,
)
from tests.unit.train.test_lean_accum import accum_loader, tiny_module

ENV = (
    "FR_MIMETIC_INIT",
    "FR_MIMETIC_INIT_SCOPE",
    "FR_PATCH_EMBED_INIT",
    "FR_PATCH_WHITEN",
    "FR_PATCH_WHITEN_STATS",
    "FR_PATCH_WHITEN_K",
    "FR_PATCH_WHITEN_EPS",
    "FR_PATCH_WHITEN_MODE",
    "FR_PATCH_WHITEN_REST",
    "FR_ZERO_INIT_PROJ",
    "FR_QK_NORM",
    "FR_MLP_ACT",
)
# The online encoder's whitened patch-embedding entries.
EMBED_PARTS = ("pixel_proj.0.weight", "pixel_proj.0.bias", "proj.weight", "proj.bias")
ONLINE_EMBEDS = {
    f"encoder.patch_embeddings.per_modality_embeddings.{m}.{m}__0.{part}"
    for m in WHITENED
    for part in EMBED_PARTS
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    """No option set unless a test sets it; the recipe imports' matmul precision undone."""
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    precision = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(precision)


def config() -> Any:
    """The tiny v1.3 model config through the recipe builder (reads the FR_* options)."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import recipe_common as rc

    return rc.build_v13_sized_model_config(
        lean_bench.common_components("fr_init_options_test"),
        "tiny_shallow_decoder",
        192,
    )


def assert_same_layout(a: nn.Module, b: nn.Module) -> None:
    """Same parameter and buffer names and shapes: a checkpoint of one loads into the other."""
    assert [(n, p.shape) for n, p in a.named_parameters()] == [
        (n, p.shape) for n, p in b.named_parameters()
    ]
    assert [n for n, _ in a.named_buffers()] == [n for n, _ in b.named_buffers()]
    a.load_state_dict(b.state_dict(), strict=True)


@pytest.mark.parametrize("off", ["0", "", "off"])
def test_off_leaves_the_init_unchanged(
    monkeypatch: pytest.MonkeyPatch, off: str
) -> None:
    """Off words parse as off: default fields and the init of the unset options.

    (Bit for bit the init of the code before the options: checked across commits on the
    tiny and ViT-S recipe models when they were added.)
    """
    default = build_tiny()
    monkeypatch.setenv("FR_MIMETIC_INIT", off)
    monkeypatch.setenv("FR_PATCH_EMBED_INIT", off)
    assert differing(default, build_tiny()) == set()
    c = config()
    assert c.mimetic_init is None and c.mimetic_init_scope == ["encoder"]
    assert c.patch_embed_init_stats is None


# ------------------------------------------------------------------ mimetic init


def mimetic_target(
    alpha: float, beta: float, rank: int, dim: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(best rank-rank approximation, full target)`` of ``alpha Z + beta I``."""
    z = torch.randn(dim, dim, generator=generator, dtype=torch.float64) / dim**0.5
    full = alpha * z + beta * torch.eye(dim, dtype=torch.float64)
    u, s, vh = torch.linalg.svd(full)
    return (u[:, :rank] * s[:rank]) @ vh[:rank], full


@pytest.mark.parametrize("cross", [False, True])
def test_mimetic_products(cross: bool) -> None:
    """Per head ``Wq_h^T Wk_h`` is the truncated ``a1 Z_h + b1 I``; ``Wo Wv = a2 Z - b2 I``.

    Self-attention only for the value-output product: cross-attention keeps ``v`` and
    ``proj`` bit for bit.
    """
    dim, heads = 48, 4
    hd = dim // heads
    torch.manual_seed(0)
    attn = Attention(dim, num_heads=heads, cross_attn=cross)
    before = {k: v.clone() for k, v in attn.state_dict().items()}
    a1, b1, a2, b2 = 0.6, 0.8, 0.3, 0.5
    mimetic_init_attention(
        attn, a1, b1, a2, b2, generator=torch.Generator().manual_seed(3)
    )
    g = torch.Generator().manual_seed(3)  # replays the draws: heads in order, then VO
    wq = attn.q.weight.double().view(heads, hd, dim)
    wk = attn.k.weight.double().view(heads, hd, dim)
    for h in range(heads):
        want, _ = mimetic_target(a1, b1, hd, dim, g)
        torch.testing.assert_close(wq[h].T @ wk[h], want, atol=2e-6, rtol=0)
        # Square roots of the singular values on each side: equal spectra.
        torch.testing.assert_close(
            torch.linalg.svdvals(wq[h]), torch.linalg.svdvals(wk[h]), atol=1e-6, rtol=0
        )
    vo = attn.proj.weight.double() @ attn.v.weight.double()
    if cross:
        for name in ("v.weight", "proj.weight", "proj.bias"):
            assert torch.equal(attn.state_dict()[name], before[name])
    else:
        _, full = mimetic_target(a2, -b2, dim, dim, g)
        torch.testing.assert_close(vo, full, atol=2e-6, rtol=0)  # full rank: exact
    assert torch.equal(attn.proj.bias, before["proj.bias"])


def test_mimetic_heads_attend_to_themselves() -> None:
    """At init each head's logit of a token with itself stands far above the others'."""
    dim, heads, n = 192, 3, 512
    torch.manual_seed(0)
    attn = Attention(dim, num_heads=heads)
    mimetic_init_attention(attn, generator=torch.Generator().manual_seed(0))
    x = torch.nn.functional.layer_norm(torch.randn(n, dim), (dim,))
    q = attn.q(x).view(n, heads, -1).transpose(0, 1)
    k = attn.k(x).view(n, heads, -1).transpose(0, 1)
    logits = (q @ k.transpose(1, 2)) * attn.scale  # [heads, n, n]
    self_logit = logits.diagonal(dim1=1, dim2=2)
    others = logits.masked_select(~torch.eye(n, dtype=torch.bool)).view(heads, -1)
    assert (self_logit.mean(1) > others.mean(1) + 3 * others.std(1)).all()
    # The default init has no such preference.
    torch.manual_seed(0)
    plain = Attention(dim, num_heads=heads)
    q = plain.q(x).view(n, heads, -1).transpose(0, 1)
    k = plain.k(x).view(n, heads, -1).transpose(0, 1)
    plain_self = (q * k).sum(-1) * plain.scale
    assert (plain_self.mean(1).abs() < self_logit.mean(1) / 10).all()


def test_mimetic_refuses_wide_attention() -> None:
    """Heads or a self-attention width wider than the input: a clear error."""
    attn = Attention(32, num_heads=4, attn_dim=64)
    with pytest.raises(ValueError, match="no wider than the input"):
        mimetic_init_attention(attn)


def scope_modules(model: nn.Module, scope: list[str]) -> dict[str, Attention]:
    """The attention modules of the scopes, by state-dict prefix."""
    prefixes = {
        "encoder": "encoder.blocks.",
        "pooler": "encoder.attention_pooler.",
        "decoder": "decoder.",
    }
    return {
        name: m
        for name, m in model.named_modules()
        if isinstance(m, Attention) and any(name.startswith(prefixes[s]) for s in scope)
    }


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("", ["encoder"]),
        ("encoder", ["encoder"]),
        ("pooler, decoder", ["pooler", "decoder"]),
        ("all", ["encoder", "pooler", "decoder"]),
    ],
)
def test_mimetic_option_changes_only_its_scope(
    monkeypatch: pytest.MonkeyPatch, raw: str, want: list[str]
) -> None:
    """Only the scope's q/k (and self-attention v/proj) change; the rest bit for bit.

    The draws follow the init seed and come from a forked RNG (every other module,
    built before or after, is unchanged); the layout is the default model's.
    """
    default = build_tiny()
    monkeypatch.setenv("FR_MIMETIC_INIT", "1")
    if raw:
        monkeypatch.setenv("FR_MIMETIC_INIT_SCOPE", raw)
    c = config()
    assert c.mimetic_init == list(MIMETIC_DEFAULTS) and c.mimetic_init_scope == want
    model = build_tiny()
    attns = scope_modules(model, want)
    assert attns and all(name.startswith(("encoder.", "decoder.")) for name in attns)
    expected = set()
    for name, attn in attns.items():
        parts = ("q", "k") if attn.cross_attn else ("q", "k", "v", "proj")
        expected |= {f"{name}.{p}.weight" for p in parts}
    assert differing(default, model) == expected
    assert_same_layout(default, model)
    for attn in attns.values():
        if not attn.cross_attn:  # Wo Wv = 0.4 Z - 0.4 I (full rank)
            vo = attn.proj.weight.double() @ attn.v.weight.double()
            assert abs(vo.diagonal().mean().item() + 0.4) < 0.01
    other_seed = differing(build_tiny(seed=1), model)
    assert expected <= other_seed


def test_mimetic_option_values_and_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Four values set the products; bad values, scopes and combinations raise."""
    monkeypatch.setenv("FR_MIMETIC_INIT", "0.5,0.3,0.2,0.1")
    model = build_tiny()
    attn = model.encoder.blocks[0].attn
    vo = attn.proj.weight.double() @ attn.v.weight.double()
    assert abs(vo.diagonal().mean().item() + 0.1) < 0.01
    for bad in ("0.7,0.7", "yes", "0.7,0.7,0.4,x"):
        monkeypatch.setenv("FR_MIMETIC_INIT", bad)
        with pytest.raises(ValueError, match="FR_MIMETIC_INIT"):
            config()
    monkeypatch.setenv("FR_MIMETIC_INIT", "1")
    for bad in ("encoder,head", "encoder,encoder"):
        monkeypatch.setenv("FR_MIMETIC_INIT_SCOPE", bad)
        with pytest.raises(ValueError, match="mimetic_init_scope"):
            build_tiny()
    monkeypatch.setenv("FR_MIMETIC_INIT_SCOPE", "encoder")
    monkeypatch.setenv("FR_ZERO_INIT_PROJ", "1")
    with pytest.raises(ValueError, match="zero_init_proj"):
        build_tiny()
    # The decoder's attention is cross-attention: its projections are kept.
    monkeypatch.setenv("FR_MIMETIC_INIT_SCOPE", "decoder")
    build_tiny()
    monkeypatch.setenv("FR_MIMETIC_INIT", "0")
    with pytest.raises(ValueError, match="FR_MIMETIC_INIT_SCOPE"):
        config()


# ------------------------------------------------------------------ patch-embedding init


def test_patch_embed_init_whitens_the_online_patches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the online S2/S1/Landsat embeddings change, to a whitening of their patches.

    With ``eps=0:rest=0`` the S2 embedding of the patches the statistics came from has
    zero mean and identity covariance in its frame; the values are those of the patch
    map (``whiten_patch_embeddings``, as ``FR_PATCH_WHITEN=1`` uses it) with this
    option's frame seed.
    """
    stats = str(fake_stats_file(tmp_path / "s.npz"))
    default = build_tiny()
    monkeypatch.setenv("FR_PATCH_EMBED_INIT", f"pca:{stats}:k=48:eps=0:rest=0")
    c = config()
    assert (c.patch_embed_init_stats, c.patch_embed_init_k) == (stats, 48)
    assert (c.patch_embed_init_eps, c.patch_embed_init_rest_scale) == (0.0, 0.0)
    model = build_tiny()
    assert differing(default, model) == ONLINE_EMBEDS
    assert_same_layout(default, model)
    module = model.encoder.patch_embeddings.per_modality_embeddings["sentinel2_l2a"][
        "sentinel2_l2a__0"
    ]
    dim = module.proj.out_features
    images = correlated_images(64, 16, module.pixel_proj[0].in_features, seed=10)
    with torch.no_grad():
        out = module(images).reshape(-1, dim).double()  # base patch size: no resize
    seed = torch.Generator().manual_seed(PATCH_EMBED_INIT_SEED)
    frame = random_frames(dim, [48] * 3, seed)[0]
    coords = out @ frame
    torch.testing.assert_close(
        coords.mean(0), torch.zeros(48).double(), atol=1e-3, rtol=0
    )
    torch.testing.assert_close(
        torch.cov(coords.T), torch.eye(48).double(), atol=5e-3, rtol=0
    )
    whiten_patch_embeddings(
        default.encoder.patch_embeddings,
        stats,
        k=48,
        eps=0.0,
        rest_scale=0.0,
        seed=PATCH_EMBED_INIT_SEED,
    )
    assert differing(default, model) == set()


def test_patch_embed_init_stacks_on_target_whitening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With FR_PATCH_WHITEN=target, each encoder gets the init of its option alone.

    The target is that of target-only whitening, the online encoder that of the
    patch-embedding init alone (each keeps its settings); with FR_PATCH_WHITEN=1 or
    both, which whiten the online encoder too, the option is refused.
    """
    stats = fake_stats_file(tmp_path / "s.npz")
    monkeypatch.setenv("FR_PATCH_EMBED_INIT", f"pca:{stats}")
    online_only = build_tiny().state_dict()
    monkeypatch.setenv("FR_PATCH_WHITEN", "target")
    monkeypatch.setenv("FR_PATCH_WHITEN_STATS", str(stats))
    monkeypatch.setenv("FR_PATCH_WHITEN_MODE", "pixel")
    monkeypatch.setenv("FR_PATCH_WHITEN_EPS", "0.001")
    both = build_tiny().state_dict()
    monkeypatch.delenv("FR_PATCH_EMBED_INIT")
    target_only = build_tiny().state_dict()
    for name in both:
        want = online_only if name.startswith("encoder.") else target_only
        assert torch.equal(both[name], want[name]), name
    monkeypatch.setenv("FR_PATCH_EMBED_INIT", f"pca:{stats}")
    monkeypatch.delenv("FR_PATCH_WHITEN_MODE")
    for whiten in ("1", "both"):
        monkeypatch.setenv("FR_PATCH_WHITEN", whiten)
        with pytest.raises(ValueError, match="patch_whiten_online"):
            build_tiny()


def test_patch_embed_init_spec_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A method other than pca, a bad item, a missing file or a bad value raises."""
    stats = fake_stats_file(tmp_path / "s.npz")
    for bad in (
        "zca",
        f"pca:{stats}:q=1",
        f"pca:{stats}:k",
        f"pca:{stats}:k=abc",
        f"pca:{tmp_path}/x.npz",
    ):
        monkeypatch.setenv("FR_PATCH_EMBED_INIT", bad)
        with pytest.raises(ValueError, match="FR_PATCH_EMBED_INIT"):
            config()
    for bad in ("k=0", "eps=-0.1", "rest=-1"):
        monkeypatch.setenv("FR_PATCH_EMBED_INIT", f"pca:{stats}:{bad}")
        with pytest.raises(ValueError, match="patch_embed_init needs"):
            build_tiny()


def test_patch_embed_init_default_stats_whiten_the_small_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``pca`` alone: the default statistics on Weka (skipped without them)."""
    sys.path.insert(0, str(FAST_RECIPE))
    import recipe_common as rc

    if not Path(rc.PATCH_EMBED_INIT_STATS).exists():
        pytest.skip("no patch-embedding init stats on this machine")
    import lean_bench

    monkeypatch.setenv("FR_PATCH_EMBED_INIT", "pca")
    c = rc.build_v13_sized_model_config(
        lean_bench.common_components("t"), "small_shallow_decoder", 384
    )
    assert c.patch_embed_init_stats == rc.PATCH_EMBED_INIT_STATS
    torch.manual_seed(0)
    model = c.build()
    torch.manual_seed(0)
    monkeypatch.delenv("FR_PATCH_EMBED_INIT")
    default = rc.build_v13_sized_model_config(
        lean_bench.common_components("t"), "small_shallow_decoder", 384
    ).build()
    assert differing(default, model) == ONLINE_EMBEDS


# ------------------------------------------------------------------ lean step


def test_lean_steps_with_both_init_options(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_matmul_precision: None,  # noqa: F811
) -> None:
    """Mimetic init everywhere + the patch-embedding init on target whitening, Muon.

    Finite losses and parameters over three lean steps, and the mimetic matrices move.
    """
    stats = str(fake_stats_file(tmp_path / "s.npz"))
    monkeypatch.setenv("FR_MIMETIC_INIT", "1")
    monkeypatch.setenv("FR_MIMETIC_INIT_SCOPE", "all")
    monkeypatch.setenv("FR_PATCH_EMBED_INIT", f"pca:{stats}")
    monkeypatch.setenv("FR_PATCH_WHITEN", "target")
    monkeypatch.setenv("FR_PATCH_WHITEN_STATS", stats)
    loader = accum_loader(compact_dir, [LeanBucket(2, 2, 4, 1)], batch=4, accum=1)
    module = tiny_module(loader, microbatch=4, max_grad_norm=1.0, muon=True)
    attn = module.model.encoder.blocks[0].attn
    q = attn.q.weight
    start = q.detach().clone()
    # The lean module trains from the mimetic weights (nothing re-initializes them).
    vo = attn.proj.weight.double() @ attn.v.weight.double()
    assert abs(vo.diagonal().mean().item() + 0.4) < 0.01
    batches = iter(loader)
    for _ in range(3):
        loss = module.run_lean_step(next(batches))
        assert torch.isfinite(loss).all()
        module.optim_step()
    assert all(torch.isfinite(p).all() for p in module.model.parameters())
    assert not torch.equal(q, start)
