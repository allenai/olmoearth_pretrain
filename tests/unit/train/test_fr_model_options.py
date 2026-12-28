"""The fast recipe's opt-in model options (``recipe_common.apply_model_options``).

``FR_QK_NORM``, ``FR_ZERO_INIT_PROJ``, ``FR_MLP_ACT`` and ``FR_PATCH_WHITEN``: off, the
model and its init are unchanged; on, each does what it says, and the lean step (eager,
CPU, Muon) trains with all four.
"""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from einops import rearrange
from torch import nn

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.nn.attention import Attention, Block, ReLUSquared
from olmoearth_pretrain.nn.flexi_patch_embed import FlexiPatchEmbed
from olmoearth_pretrain.nn.patch_whitening import (
    BandSetStats,
    load_stats,
    patch_stats,
    random_frames,
    save_stats,
    whiten_patch_embed,
    whiten_pixel_embed,
)
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from tests.unit.train.test_lean import (  # noqa: F401  (fixtures)
    compact_dir,
    restore_matmul_precision,
)
from tests.unit.train.test_lean_accum import accum_loader, tiny_module

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
ENV = (
    "FR_QK_NORM",
    "FR_ZERO_INIT_PROJ",
    "FR_MLP_ACT",
    "FR_PATCH_WHITEN",
    "FR_PATCH_WHITEN_STATS",
    "FR_PATCH_WHITEN_K",
    "FR_PATCH_WHITEN_EPS",
    "FR_PATCH_WHITEN_MODE",
    "FR_PATCH_WHITEN_REST",
)
WHITENED = ("sentinel2_l2a", "sentinel1", "landsat")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    """No option set unless a test sets it; the recipe imports' matmul precision undone."""
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    precision = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(precision)


def build_tiny(seed: int = 0) -> Any:
    """The tiny v1.3 model through the recipe builder (reads the FR_* options)."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import recipe_common as rc

    common = lean_bench.common_components("fr_model_options_test")
    torch.manual_seed(seed)
    return rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192).build()


def blocks(model: nn.Module) -> list[Block]:
    """Every transformer block (encoder, AttentionPooler, decoder)."""
    return [m for m in model.modules() if isinstance(m, Block)]


def differing(a: nn.Module, b: nn.Module) -> set[str]:
    """Names of the state entries that differ between two models of the same shape."""
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sa) == set(sb)
    return {k for k in sa if not torch.equal(sa[k], sb[k])}


def test_options_off_leave_the_model_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset or "0": default fields, GELU, no QK-norm, and the same init bit for bit."""
    model = build_tiny()
    for name in ("FR_QK_NORM", "FR_ZERO_INIT_PROJ", "FR_PATCH_WHITEN"):
        monkeypatch.setenv(name, "0")
    monkeypatch.setenv("FR_MLP_ACT", "")
    again = build_tiny()
    assert differing(model, again) == set()
    assert (
        model.target_encoder.state_dict().keys()
        == again.target_encoder.state_dict().keys()
    )
    for blk in blocks(model):
        assert type(blk.mlp.act) is nn.GELU
        assert isinstance(blk.attn.q_norm, nn.Identity)
        assert blk.attn.proj.weight.abs().sum() > 0
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import recipe_common as rc

    config = rc.build_v13_sized_model_config(
        lean_bench.common_components("t"), "tiny_shallow_decoder", 192
    )
    for c in (config.encoder_config, config.decoder_config):
        assert (
            not c.qk_norm and c.zero_init_proj == "none" and c.mlp_activation == "gelu"
        )
    assert config.patch_whiten_stats is None


# ------------------------------------------------------------------ env booleans

# Every boolean FR_* option of the recipe builders (cleared by the env tests).
BOOL_ENV = (
    "FR_QK_NORM",
    "FR_POOLER_CONTENT_Q",
    "FR_PHENO_TARGET",
    "FR_OSM_LANDUSE",
    "FR_ENVCTX",
    "FR_EUCROP",
    "FR_LEAN_SKIP_UNUSED",
    "FR_LEAN_STATIC",
    "FR_LEAN_DROP_CLOUDY_TARGETS",
)


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        *[(v, True) for v in ("1", "true", "True", "TRUE", "on", "yes", " 1 ")],
        *[(v, False) for v in ("", "0", "false", "False", "off", "no", "none", "NONE")],
    ],
)
def test_env_bool_values(monkeypatch: pytest.MonkeyPatch, raw: str, want: bool) -> None:
    """The strict parser: on and off words (any case), whatever the default."""
    sys.path.insert(0, str(FAST_RECIPE))
    import recipe_common as rc

    monkeypatch.setenv("FR_TEST_FLAG", raw)
    assert rc.env_bool("FR_TEST_FLAG", False) is want
    assert rc.env_bool("FR_TEST_FLAG", True) is want


@pytest.mark.parametrize("raw", ["2", "y", "enable", "off1", "-1"])
def test_env_bool_rejects_other_values(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    """Anything else raises; unset is the default."""
    sys.path.insert(0, str(FAST_RECIPE))
    import recipe_common as rc

    monkeypatch.delenv("FR_TEST_FLAG", raising=False)
    assert rc.env_bool("FR_TEST_FLAG", True) and not rc.env_bool("FR_TEST_FLAG")
    monkeypatch.setenv("FR_TEST_FLAG", raw)
    with pytest.raises(ValueError, match="FR_TEST_FLAG"):
        rc.env_bool("FR_TEST_FLAG")


@pytest.mark.parametrize("off", ["none", "no", "off", "false"])
def test_off_words_build_no_option(monkeypatch: pytest.MonkeyPatch, off: str) -> None:
    """``FR_PHENO_TARGET=none`` etc.: no head, no QK-norm, no content queries."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc
    import recipe_common as rc

    for name in BOOL_ENV:
        monkeypatch.setenv(name, off)
    common = lean_bench.common_components("t")
    config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert config.pheno_head_dim is None and config.landuse_head_dim is None
    assert config.envctx_head_dim is None and config.eucrop_head_dim is None
    assert not config.encoder_config.qk_norm
    assert config.encoder_config.attention_pooler_config is not None
    assert not config.encoder_config.attention_pooler_config.content_query
    fields: Any = lc.build_train_module_config(common, 8, 1e-4, 10)
    assert not fields.pheno_target and not fields.osm_landuse
    assert not fields.envctx and not fields.eucrop
    assert not fields.skip_unused_tokens and not fields.compile_static_forward
    assert fields.drop_cloudy_targets == "off"
    assert not lc.build_dataloader_config(common, 8).timeline_inputs


def test_on_words_and_bad_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """On words turn the flags on; a value that is neither raises at config build."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc
    import recipe_common as rc

    for name in BOOL_ENV:
        monkeypatch.delenv(name, raising=False)
    common = lean_bench.common_components("t")
    monkeypatch.setenv("FR_LEAN_SKIP_UNUSED", "yes")
    monkeypatch.setenv("FR_LEAN_STATIC", "true")
    monkeypatch.setenv("FR_LEAN_DROP_CLOUDY_TARGETS", "on")
    fields: Any = lc.build_train_module_config(common, 8, 1e-4, 10)
    assert fields.skip_unused_tokens and fields.compile_static_forward
    assert fields.drop_cloudy_targets == "cloud_snow"
    monkeypatch.setenv("FR_LEAN_DROP_CLOUDY_TARGETS", "cloud")
    assert lc.cloudy_targets_setting() == "cloud"
    monkeypatch.setenv("FR_LEAN_DROP_CLOUDY_TARGETS", "clouds")
    with pytest.raises(ValueError, match="FR_LEAN_DROP_CLOUDY_TARGETS"):
        lc.cloudy_targets_setting()
    monkeypatch.setenv("FR_PHENO_TARGET", "2")
    with pytest.raises(ValueError, match="FR_PHENO_TARGET"):
        rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    monkeypatch.delenv("FR_PHENO_TARGET")
    monkeypatch.setenv("FR_LEAN_GLUE", "maybe")
    with pytest.raises(ValueError, match="FR_LEAN_GLUE"):
        lc.build_train_module_config(common, 8, 1e-4, 10)
    monkeypatch.delenv("FR_LEAN_GLUE")
    monkeypatch.setenv("FR_PATCH_WHITEN", "off")
    monkeypatch.setenv("FR_ZERO_INIT_PROJ", "no")
    config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert config.patch_whiten_stats is None
    assert config.encoder_config.zero_init_proj == "none"


@pytest.mark.parametrize("mode", ["1", "all"])
def test_zero_init_proj_gives_identity_blocks(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Every MLP fc2 and self-attention attn.proj is zero ("all": cross-attention's too).

    So the encoder blocks (and the pooler's self-attention) return their input.
    """
    default = build_tiny()
    monkeypatch.setenv("FR_ZERO_INIT_PROJ", mode)
    model = build_tiny()
    all_blocks = blocks(model)
    enc = model.encoder
    assert len(all_blocks) == (
        len(enc.blocks)
        + len(enc.attention_pooler.read_blocks)
        + len(enc.attention_pooler.self_attn_blocks)
        + len(model.decoder.blocks)
    )
    zeroed = set()
    for name, blk in model.named_modules():
        if not isinstance(blk, Block):
            continue
        linears = {"mlp.fc2": blk.mlp.fc2}
        if mode == "all" or not blk.attn.cross_attn:
            linears["attn.proj"] = blk.attn.proj
        else:
            # Cross-attention (pooler read, decoder) keeps its projection's init.
            assert blk.attn.proj.weight.abs().sum() > 0
        for suffix, linear in linears.items():
            assert torch.count_nonzero(linear.weight) == 0
            assert torch.count_nonzero(linear.bias) == 0
            zeroed.add(f"{name}.{suffix}.weight")
    assert any(".read_blocks." in n and "attn.proj" in n for n in zeroed) == (
        mode == "all"
    )
    # Only those weights changed (their biases init at zero anyway): the rest of the
    # init (and the RNG stream) is the same.
    assert differing(default, model) == zeroed
    blk = model.encoder.blocks[0].eval()
    x = torch.randn(2, 5, 192)
    positions = torch.randn(2, 5, 3)
    assert torch.equal(blk(x, rope_positions=positions), x)
    monkeypatch.setenv("FR_ZERO_INIT_PROJ", "yes")
    with pytest.raises(ValueError, match="FR_ZERO_INIT_PROJ"):
        build_tiny()


def test_relu2_mlps(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR_MLP_ACT=relu2: squared ReLU in every block's MLP; same parameters and init."""
    default = build_tiny()
    monkeypatch.setenv("FR_MLP_ACT", "relu2")
    model = build_tiny()
    assert differing(default, model) == set()
    for blk in blocks(model):
        assert isinstance(blk.mlp.act, ReLUSquared)
    mlp = model.encoder.blocks[0].mlp
    x = torch.randn(4, 192)
    expected = mlp.fc2(torch.relu(mlp.fc1(x)) ** 2)
    torch.testing.assert_close(mlp(x), expected)
    monkeypatch.setenv("FR_MLP_ACT", "swish")
    with pytest.raises(ValueError, match="mlp_activation"):
        build_tiny()


def test_qk_norm_everywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR_QK_NORM=1: a LayerNorm on q and k in every attention (encoder, pooler, decoder)."""
    monkeypatch.setenv("FR_QK_NORM", "1")
    model = build_tiny()
    attentions = [m for m in model.modules() if isinstance(m, Attention)]
    assert attentions and len(attentions) == len(blocks(model))
    for attn in attentions:
        assert isinstance(attn.q_norm, nn.LayerNorm)
        assert isinstance(attn.k_norm, nn.LayerNorm)
        assert attn.q_norm.normalized_shape == (attn.head_dim,)


# ------------------------------------------------------------------ patch whitening


def correlated_images(n: int, side: int, channels: int, seed: int) -> torch.Tensor:
    """Smooth, channel-correlated synthetic images ``[n, side, side, channels]``."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(channels, channels, generator=g)
    x = torch.randn(n, channels, side // 2, side // 2, generator=g)
    x = nn.functional.interpolate(x, size=(side, side), mode="bilinear")
    x = x + 0.3 * torch.randn(n, channels, side, side, generator=g)
    x = torch.einsum("nchw,dc->nhwd", x, mix)
    return 0.5 + 0.1 * x


def base_patches(images: torch.Tensor, p: int) -> torch.Tensor:
    """``[n, side, side, C]`` -> base-size patches ``[N, p * p * C]`` (``(p1, p2, c)``)."""
    return rearrange(images, "n (h p1) (w p2) c -> (n h w) (p1 p2 c)", p1=p, p2=p)


@pytest.mark.parametrize("hidden", [[16], None])
def test_whitening_decorrelates_patch_embeddings(hidden: list[int] | None) -> None:
    """The whitened embedding of sample patches has identity covariance in its frame."""
    p, c, dim, k = 4, 3, 64, 20
    torch.manual_seed(0)
    module = FlexiPatchEmbed(
        Modality.SENTINEL2_L2A,
        p,
        in_chans=c,
        embedding_size=dim,
        patch_embed_hidden_sizes=hidden,
    ).double()
    images = correlated_images(256, 16, c, seed=1).double()
    patches = base_patches(images, p)
    stats = patch_stats(patches.reshape(-1, c), patches, p)
    (frame,) = random_frames(dim, [k], torch.Generator().manual_seed(0))
    whiten_patch_embed(module, stats, frame, eps=0.0, rest_scale=0.0)
    with torch.no_grad():
        out = module(images).reshape(-1, dim)  # base patch size: no resize
    coords = out @ frame  # the whitened coordinates
    torch.testing.assert_close(
        coords.mean(0), torch.zeros(k, dtype=torch.float64), atol=1e-8, rtol=0
    )
    torch.testing.assert_close(
        torch.cov(coords.T), torch.eye(k, dtype=torch.float64), atol=1e-6, rtol=0
    )
    # Nothing outside the frame (rest_scale=0).
    torch.testing.assert_close(out, coords @ frame.T, atol=1e-8, rtol=0)
    # The top-k principal directions: their variance is the patches' first k eigenvalues.
    proj = (patches - patches.mean(0)) @ torch.from_numpy(stats.patch_evecs[:, :k])
    torch.testing.assert_close(
        proj.var(0).numpy(), stats.patch_evals[:k], rtol=1e-6, atol=1e-10
    )


def test_whitening_with_eps_and_rest_scale_stays_close() -> None:
    """Default eps damps the low directions (variance <= 1); rest_scale adds a little."""
    p, c, dim = 4, 3, 64
    torch.manual_seed(0)
    module = FlexiPatchEmbed(
        Modality.SENTINEL2_L2A,
        p,
        in_chans=c,
        embedding_size=dim,
        patch_embed_hidden_sizes=[16],
    )
    images = correlated_images(256, 16, c, seed=2)
    patches = base_patches(images, p)
    stats = patch_stats(patches.reshape(-1, c), patches, p)
    (frame,) = random_frames(dim, [32], torch.Generator().manual_seed(0))
    info = whiten_patch_embed(module, stats, frame.float())
    with torch.no_grad():
        coords = module(images).reshape(-1, dim).double() @ frame
    var = coords.var(0)
    assert var.max() < 1.05 and var[:4].min() > 0.8
    assert info["whitened_variance"] == pytest.approx(var.sum().item(), rel=0.05)


@pytest.mark.parametrize("hidden", [[16], None])
def test_pixel_whitening_outputs_the_mean_whitened_pixel(
    hidden: list[int] | None,
) -> None:
    """Pixel mode: constant patches come out white; any patch as its mean pixel's map."""
    p, c, dim = 4, 3, 64
    torch.manual_seed(0)
    module = FlexiPatchEmbed(
        Modality.SENTINEL2_L2A,
        p,
        in_chans=c,
        embedding_size=dim,
        patch_embed_hidden_sizes=hidden,
    ).double()
    images = correlated_images(256, 16, c, seed=4).double()
    patches = base_patches(images, p)
    pixels = patches.reshape(-1, c)
    stats = patch_stats(pixels, patches, p)
    (frame,) = random_frames(dim, [c], torch.Generator().manual_seed(0))
    info = whiten_pixel_embed(module, stats, frame, eps=0.0, rest_scale=0.0)
    assert info["k"] == c and info["whitened_variance"] == pytest.approx(c)
    # Every pixel as a constant base patch (a ps=1 token): identity covariance.
    constant = pixels[:, None, None, :].expand(-1, p, p, c)
    with torch.no_grad():
        out = module(constant).reshape(-1, dim)
    coords = out @ frame
    torch.testing.assert_close(
        coords.mean(0), torch.zeros(c, dtype=torch.float64), atol=1e-8, rtol=0
    )
    torch.testing.assert_close(
        torch.cov(coords.T), torch.eye(c, dtype=torch.float64), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(out, coords @ frame.T, atol=1e-8, rtol=0)
    # A textured patch: the map of its mean pixel.
    w_c = torch.from_numpy(
        stats.pixel_evecs / np.sqrt(stats.pixel_evals)[None, :]
    ).T  # [C, C]
    mean_pixel = images.reshape(-1, 16 // p, p, 16 // p, p, c).mean((2, 4))
    expected = (mean_pixel - torch.from_numpy(stats.pixel_mean)) @ w_c.T @ frame.T
    with torch.no_grad():
        textured = module(images)
    torch.testing.assert_close(textured, expected, atol=1e-8, rtol=0)


def test_stats_round_trip(tmp_path: Path) -> None:
    """save_stats / load_stats keep every field."""
    images = correlated_images(32, 8, 2, seed=3)
    patches = base_patches(images, 4)
    stats = patch_stats(patches.reshape(-1, 2), patches, 4)
    path = tmp_path / "s.npz"
    save_stats(path, {"sentinel1__0": stats}, {"note": "test"})
    loaded = load_stats(path)["sentinel1__0"]
    assert loaded.patch_size == 4
    for name in (
        "pixel_mean",
        "pixel_evals",
        "patch_mean",
        "patch_evals",
        "patch_evecs",
    ):
        np.testing.assert_allclose(
            getattr(loaded, name), getattr(stats, name), rtol=1e-6, atol=1e-7
        )


def fake_stats_file(path: Path) -> Path:
    """Stats of random correlated data for the v1.3 encodable band sets (8 px patches)."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench

    tokenization = lean_bench.common_components("t").tokenization_config
    stats: dict[str, BandSetStats] = {}
    for i, name in enumerate(WHITENED):
        c = len(tokenization.get_bandset_indices(name)[0])
        images = correlated_images(64, 16, c, seed=10 + i)
        patches = base_patches(images, 8)
        stats[f"{name}__0"] = patch_stats(patches.reshape(-1, c), patches, 8)
    save_stats(path, stats)
    return path


@pytest.mark.parametrize("mode", ["1", "both", "target"])
def test_patch_whiten_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """FR_PATCH_WHITEN: only the S2/S1/Landsat patch embeddings change.

    ``1``: the online encoder's; ``both``: also the target copy's; ``target``: only the
    target copy's, the same values as with ``both`` (the online encoder bitwise at its
    default init).
    """
    default = build_tiny()
    monkeypatch.setenv("FR_PATCH_WHITEN", mode)
    stats = str(fake_stats_file(tmp_path / "s.npz"))
    monkeypatch.setenv("FR_PATCH_WHITEN_STATS", stats)
    monkeypatch.setenv("FR_PATCH_WHITEN_K", "48")
    model = build_tiny()
    changed = differing(default, model)
    online = {n for n in changed if n.startswith("encoder.")}
    target = {n for n in changed if n.startswith("target_encoder.")}
    assert changed == online | target
    expected = {
        f"encoder.patch_embeddings.per_modality_embeddings.{m}.{m}__0.{part}"
        for m in WHITENED
        for part in (
            "pixel_proj.0.weight",
            "pixel_proj.0.bias",
            "proj.weight",
            "proj.bias",
        )
    }
    expected_target = {n.replace("encoder.", "target_encoder.", 1) for n in expected}
    assert online == (set() if mode == "target" else expected)
    assert target == (set() if mode == "1" else expected_target)
    if mode == "both":
        for name in expected:
            other = name.replace("encoder.", "target_encoder.", 1)
            assert torch.equal(model.state_dict()[name], model.state_dict()[other])
    if mode == "target":
        monkeypatch.setenv("FR_PATCH_WHITEN", "both")
        both = build_tiny().state_dict()
        state = model.state_dict()
        for name in expected_target:
            assert torch.equal(state[name], both[name]), name
    monkeypatch.setenv("FR_PATCH_WHITEN", "yes")
    with pytest.raises(ValueError, match="FR_PATCH_WHITEN"):
        build_tiny()


def test_patch_whiten_pixel_mode_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR_PATCH_WHITEN_MODE=pixel changes only the target's whitening.

    ``patch`` (or unset) is the default map bit for bit; ``pixel`` gives the target
    another map and leaves the online encoder as it was (default init with ``target``,
    the patch map with ``both``); FR_PATCH_WHITEN_REST=0 leaves only the map, of rank
    C; the mode needs a whitened target.
    """
    monkeypatch.setenv(
        "FR_PATCH_WHITEN_STATS", str(fake_stats_file(tmp_path / "s.npz"))
    )
    default = build_tiny().state_dict()
    for whiten in ("target", "both"):
        monkeypatch.setenv("FR_PATCH_WHITEN", whiten)
        monkeypatch.delenv("FR_PATCH_WHITEN_MODE", raising=False)
        patch_map = build_tiny()
        monkeypatch.setenv("FR_PATCH_WHITEN_MODE", "patch")
        assert differing(patch_map, build_tiny()) == set()
        monkeypatch.setenv("FR_PATCH_WHITEN_MODE", "pixel")
        pixel = build_tiny()
        changed = differing(patch_map, pixel)
        assert changed == {
            f"target_encoder.patch_embeddings.per_modality_embeddings.{m}.{m}__0.{part}"
            for m in WHITENED
            for part in ("proj.weight", "proj.bias")
        }
        if whiten == "target":
            online = {
                n for n in differing(pixel, patch_map) if n.startswith("encoder.")
            }
            assert online == set()
            state = pixel.state_dict()
            assert all(
                torch.equal(state[n], default[n])
                for n in default
                if n.startswith("encoder.")
            )
    monkeypatch.setenv("FR_PATCH_WHITEN", "target")
    monkeypatch.setenv("FR_PATCH_WHITEN_REST", "0")
    module = build_tiny().target_encoder.patch_embeddings.per_modality_embeddings[
        "sentinel2_l2a"
    ]["sentinel2_l2a__0"]
    c = module.pixel_proj[0].in_features
    assert torch.linalg.matrix_rank(module.proj.weight.double()) == c
    assert torch.equal(module.proj.bias, torch.zeros_like(module.proj.bias))
    monkeypatch.setenv("FR_PATCH_WHITEN", "1")
    with pytest.raises(ValueError, match="FR_PATCH_WHITEN_MODE"):
        build_tiny()
    monkeypatch.setenv("FR_PATCH_WHITEN", "target")
    monkeypatch.setenv("FR_PATCH_WHITEN_MODE", "pixels")
    with pytest.raises(ValueError, match="FR_PATCH_WHITEN_MODE"):
        build_tiny()


@pytest.mark.parametrize(
    "name,mode",
    [
        ("PATCH_WHITEN_STATS", "patch"),
        ("PATCH_WHITEN_STATS_NODROP", "patch"),
        ("PATCH_WHITEN_STATS_NODROP", "pixel"),
    ],
)
def test_real_stats_whiten_the_small_model(name: str, mode: str) -> None:
    """The stats files on Weka load and whiten the ViT-S model (skipped without them)."""
    sys.path.insert(0, str(FAST_RECIPE))
    import recipe_common as rc

    path = getattr(rc, name)
    if not Path(path).exists():
        pytest.skip("no patch-whitening stats on this machine")
    import lean_bench

    from olmoearth_pretrain.nn.patch_whitening import whiten_patch_embeddings

    common = lean_bench.common_components("t")
    torch.manual_seed(0)
    model = rc.build_v13_sized_model_config(
        common, "small_shallow_decoder", 384
    ).build()
    info = whiten_patch_embeddings(model.encoder.patch_embeddings, path, mode=mode)
    assert set(info) == {f"{m}__0" for m in WHITENED}
    channels = {"sentinel2_l2a__0": 12, "sentinel1__0": 2, "landsat__0": 11}
    for key, summary in info.items():
        k = 128 if mode == "patch" else channels[key]
        assert summary["k"] == k and 1 < summary["whitened_variance"] <= k


def test_target_whitening_from_stats_env_in_the_module_rebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR_PATCH_WHITEN=target + FR_PATCH_WHITEN_STATS through lean_v13_small's builder.

    The builder the in-job eval rebuilds the model with (it inherits the environment):
    the given file whitens the target, the online encoder stays bitwise at its default
    init. The no-band-dropout stats give another S2 and Landsat target than the default
    file, and the same Sentinel-1 one (it never had band dropout).
    """
    sys.path.insert(0, str(FAST_RECIPE))
    import recipe_common as rc

    paths = (rc.PATCH_WHITEN_STATS, rc.PATCH_WHITEN_STATS_NODROP)
    if not all(Path(path).exists() for path in paths):
        pytest.skip("no patch-whitening stats on this machine")
    import lean_bench
    import lean_v13_small

    common = lean_bench.common_components("t")

    def build() -> nn.Module:
        torch.manual_seed(0)
        return lean_v13_small.build_model_config(common).build()

    default = build()
    monkeypatch.setenv("FR_PATCH_WHITEN", "target")
    monkeypatch.setenv("FR_PATCH_WHITEN_EPS", "0.1")
    built = {}
    for path in paths:
        monkeypatch.setenv("FR_PATCH_WHITEN_STATS", path)
        built[path] = build()
        changed = differing(default, built[path])
        assert changed and all(n.startswith("target_encoder.") for n in changed)
    assert (
        differing(*built.values())
        == {n for n in changed if ".sentinel1." not in n}
        != set()
    )


# ------------------------------------------------------------------ lean step


@pytest.mark.parametrize("zero_init", ["1", "all"])
def test_lean_steps_with_all_options(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_matmul_precision: None,  # noqa: F811
    zero_init: str,
) -> None:
    """All four on, Muon, the lean step's exact flags: finite loss, the zero init unwinds.

    ``FR_ZERO_INIT_PROJ=1``: the pooler's read keeps its cross-attention projection,
    so the encoder's zeroed matrices move at step 0 and the ones behind them (fc1) at
    step 1. ``all``: the read is zeroed too, and it is the encoder's only path to the
    losses: step 0 moves the read's projection but gives the encoder no gradient, and
    the location tokens are all the same (the sub-patch offset loss divides by their
    variance, so the gradient norm explodes); step 1 moves the encoder's zeroed
    matrices, step 2 fc1. Muon's update of an all-zero gradient is zero (no division by
    a weight norm), so until then a matrix only decays.
    """
    monkeypatch.setenv("FR_QK_NORM", "1")
    monkeypatch.setenv("FR_ZERO_INIT_PROJ", zero_init)
    monkeypatch.setenv("FR_MLP_ACT", "relu2")
    monkeypatch.setenv("FR_PATCH_WHITEN", "1")
    monkeypatch.setenv(
        "FR_PATCH_WHITEN_STATS", str(fake_stats_file(tmp_path / "s.npz"))
    )
    # Location queries finer than the patches: the sub-patch offset loss is on.
    loader = accum_loader(compact_dir, [LeanBucket(2, 2, 4, 1)], batch=4, accum=1)
    module = tiny_module(loader, microbatch=4, max_grad_norm=1.0, muon=True)
    model = module.model
    read_proj = model.encoder.attention_pooler.read_blocks[0].attn.proj.weight
    fc2 = model.encoder.blocks[0].mlp.fc2.weight
    fc1 = model.encoder.blocks[0].mlp.fc1.weight
    group = next(
        g for g in module.optimizer.param_groups if any(p is fc1 for p in g["params"])
    )
    decay = 1.0 - float(group["lr"]) * group["weight_decay"]
    fc1_start = fc1.detach().clone()
    lag = 1 if zero_init == "all" else 0  # steps before the encoder gets a gradient
    batches = iter(loader)
    grad_norms = []
    for step in range(3):
        loss = module.run_lean_step(next(batches))
        assert torch.isfinite(loss).all()
        module.optim_step()
        grad_norms.append(float(module.trainer.metrics["total grad norm"]))
        assert torch.count_nonzero(read_proj) > 0
        assert (torch.count_nonzero(fc2) > 0) == (step >= lag)
        if step <= lag:
            torch.testing.assert_close(fc1, fc1_start * decay ** (step + 1))
    assert not torch.allclose(fc1, fc1_start * decay**3)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    if zero_init == "1":
        assert grad_norms[0] < 1e3, grad_norms
    else:
        assert grad_norms[0] > 1e6, grad_norms


@pytest.mark.parametrize("raw", [None, "0"])
def test_fast_trainer_arms_the_budget_watchdog(
    monkeypatch: pytest.MonkeyPatch, raw: str | None
) -> None:
    """The watchdog fires 60 s after the deadline; its waits end by the budget's end.

    The budget and reserve are unchanged; FR_BUDGET_WATCHDOG=0 turns it off.
    """
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc
    import recipe_common as rc

    if raw is None:
        monkeypatch.delenv("FR_BUDGET_WATCHDOG", raising=False)
    else:
        monkeypatch.setenv("FR_BUDGET_WATCHDOG", raw)
    monkeypatch.delenv("FR_BUDGET_S", raising=False)
    config = lc.build_trainer_config(
        lean_bench.common_components("t"), "scripts/fast_recipe/lean_v13_small.py"
    )
    callback = config.callbacks["time_budget"]
    assert callback.budget_s == rc.DEFAULT_BUDGET_S == 4 * 3600 - 420
    assert callback.reserve_s == rc.RESERVE_S == 240
    if raw == "0":
        assert callback.watchdog_grace_s is None
        return
    assert callback.watchdog_grace_s == 60.0
    assert (
        callback.watchdog_grace_s
        + callback.watchdog_lock_timeout_s
        + callback.watchdog_save_timeout_s
        == callback.reserve_s
    )


PROGRESS_ENV = (
    "FR_STALL_EXIT_S",
    "FR_STALL_HARD_EXIT_S",
    "FR_MIN_SPS",
    "FR_MIN_SPS_AFTER_S",
    "FR_MIN_SPS_WINDOW_S",
)


@pytest.mark.parametrize(
    "env,expected",
    [
        ({}, {}),
        ({"FR_STALL_EXIT_S": "0", "FR_MIN_SPS": "off"}, {}),
        # The modifiers alone change nothing.
        ({"FR_MIN_SPS_AFTER_S": "60", "FR_MIN_SPS_WINDOW_S": "60"}, {}),
        # The stall exit brings the GIL-free hard exit, 120 s later by default.
        (
            {"FR_STALL_EXIT_S": "900"},
            {"stall_exit_s": 900.0, "stall_hard_exit_s": 1020.0},
        ),
        (
            {"FR_STALL_EXIT_S": "900", "FR_STALL_HARD_EXIT_S": ""},
            {"stall_exit_s": 900.0, "stall_hard_exit_s": 1020.0},
        ),
        (
            {"FR_STALL_EXIT_S": "900", "FR_STALL_HARD_EXIT_S": "1500"},
            {"stall_exit_s": 900.0, "stall_hard_exit_s": 1500.0},
        ),
        (
            {"FR_STALL_EXIT_S": "900", "FR_STALL_HARD_EXIT_S": "0"},
            {"stall_exit_s": 900.0},
        ),
        # Alone it changes nothing.
        ({"FR_STALL_HARD_EXIT_S": "1500"}, {}),
        (
            {"FR_MIN_SPS": "5.0"},
            {
                "min_steps_per_s": 5.0,
                "min_steps_per_s_after_s": 1800.0,
                "min_steps_per_s_window_s": 600.0,
            },
        ),
        (
            {
                "FR_STALL_EXIT_S": "900",
                "FR_MIN_SPS": "5",
                "FR_MIN_SPS_AFTER_S": "0",
                "FR_MIN_SPS_WINDOW_S": "300",
            },
            {
                "stall_exit_s": 900.0,
                "stall_hard_exit_s": 1020.0,
                "min_steps_per_s": 5.0,
                "min_steps_per_s_after_s": 0.0,
                "min_steps_per_s_window_s": 300.0,
            },
        ),
    ],
)
def test_fast_trainer_progress_watchdog_env(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], expected: dict[str, float]
) -> None:
    """FR_STALL_EXIT_S / FR_MIN_SPS (+ modifiers) reach the budget callback.

    Unset (or off): the callback equals the one built before the options (all other
    fields as they were), so the run is unchanged.
    """
    import dataclasses

    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc
    import recipe_common as rc

    from olmoearth_pretrain.train.time_budget import TimeBudgetCallback

    for name in (*PROGRESS_ENV, "FR_BUDGET_WATCHDOG", "FR_BUDGET_S"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    config = lc.build_trainer_config(
        lean_bench.common_components("t"), "scripts/fast_recipe/lean_v13_small.py"
    )
    callback = config.callbacks["time_budget"]
    before = TimeBudgetCallback(
        budget_s=rc.DEFAULT_BUDGET_S,
        reserve_s=rc.RESERVE_S,
        student_tail_s=0.0,
        watchdog_grace_s=rc.WATCHDOG_GRACE_S,
        watchdog_lock_timeout_s=rc.WATCHDOG_LOCK_TIMEOUT_S,
        watchdog_save_timeout_s=rc.RESERVE_S
        - rc.WATCHDOG_GRACE_S
        - rc.WATCHDOG_LOCK_TIMEOUT_S,
    )
    assert callback == dataclasses.replace(before, **expected)


@pytest.mark.parametrize(
    "env",
    [
        {"FR_STALL_EXIT_S": "-5"},
        {"FR_STALL_EXIT_S": "15min"},
        {"FR_STALL_EXIT_S": "900", "FR_STALL_HARD_EXIT_S": "-1"},
        {"FR_STALL_EXIT_S": "900", "FR_STALL_HARD_EXIT_S": "17min"},
        {"FR_MIN_SPS": "nan"},
        {"FR_MIN_SPS": "5", "FR_MIN_SPS_AFTER_S": "-1"},
        {"FR_MIN_SPS": "5", "FR_MIN_SPS_WINDOW_S": "0"},
    ],
)
def test_progress_watchdog_env_refuses_bad_values(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str]
) -> None:
    """A bad value fails when the config is built, not hours into the run."""
    sys.path.insert(0, str(FAST_RECIPE))
    import recipe_common as rc

    for name in PROGRESS_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        rc.progress_watchdog_options()


def test_removed_self_target_option_only_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR_SELF_TARGET_AT (removed, code review S3): a warning, no head, no fields."""
    import dataclasses
    import logging

    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc
    import recipe_common as rc

    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    monkeypatch.setenv("FR_SELF_TARGET_AT", "0.5")
    common = lean_bench.common_components("t")
    with caplog.at_level(logging.WARNING):
        config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
        fields = lc.build_train_module_config(common, 8, 1e-4, 10)
    assert config.aux_target_head_dim is None
    assert "FR_SELF_TARGET_AT='0.5' is ignored" in caplog.text
    names = {f.name for f in dataclasses.fields(LeanLatentMIMTrainModuleConfig)}
    assert not any(n.startswith("self_target") for n in names)
    assert isinstance(fields, LeanLatentMIMTrainModuleConfig)
