"""Tests of the AttentionPooler's opt-in content-conditioned location queries (CPU)."""

import importlib
import math
from typing import Any

import pytest
import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.datatypes import (
    MaskedOlmoEarthSample,
    MaskValue,
    OlmoEarthSample,
)
from olmoearth_pretrain.evals.datasets.utils import eval_collate_fn
from olmoearth_pretrain.evals.task_types import TaskType
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    Encoder,
    EncoderConfig,
)
from olmoearth_pretrain.nn.pooler_content import (
    CENTER,
    CLAMP,
    NUM_MONTHS,
    PixelContentQuery,
)
from olmoearth_pretrain.nn.pooling import PoolingType
from olmoearth_pretrain.nn.tokenization import ModalityTokenization, TokenizationConfig

ENC, TGT, DEC, MIS = (v.value for v in MaskValue)
CONTENT = ["sentinel2_l2a", "sentinel1", "landsat"]
MODALITIES = [*CONTENT, "worldcover"]
POOLER_DIM = 16


@pytest.fixture(autouse=True)
def highest_precision() -> Any:
    """Full fp32 matmuls (another test's import may set bf16 CPU GEMMs)."""
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(precision)


def make_sample(
    batch: int = 2,
    grid: int = 3,
    patch: int = 2,
    months: tuple[int, ...] = (0, 0, 3, 11, 5),
    seed: int = 0,
    absent: tuple[str, ...] = (),
) -> MaskedOlmoEarthSample:
    """A masked sample: random values, random token roles (ENC/TGT/DEC/MIS) per band set.

    Masks are per band set at pixel resolution, constant over each token's pixels (as
    the lean GPU masking makes them). Missing tokens hold ``MISSING_VALUE``.
    """
    g = torch.Generator().manual_seed(seed)
    pixels = grid * patch
    t = len(months)
    tokenization = TokenizationConfig()
    fields: dict[str, Any] = {}
    for name in MODALITIES:
        if name in absent:
            continue
        spec = Modality.get(name)
        steps = t if spec.is_multitemporal else 1
        num_bandsets = tokenization.get_num_bandsets(name)
        data = (
            torch.rand(batch, pixels, pixels, steps, spec.num_bands, generator=g) * 2.0
            - 0.5
        )
        if name in CONTENT:
            roles = torch.randint(
                0, 4, (batch, grid, grid, steps, num_bandsets), generator=g
            )
        else:
            roles = torch.full((batch, grid, grid, steps, num_bandsets), DEC)
        mask = roles.repeat_interleave(patch, 1).repeat_interleave(patch, 2)
        for k, members in enumerate(tokenization.get_bandset_indices(name)):
            missing = (mask[..., k] == MIS)[..., None]
            data[..., members] = torch.where(
                missing, float(MISSING_VALUE), data[..., members]
            )
        fields[name] = data
        fields[MaskedOlmoEarthSample.get_masked_modality_name(name)] = mask.float()
    days = torch.randint(1, 29, (batch, t), generator=g)
    month = torch.tensor(months).expand(batch, t)
    fields["timestamps"] = torch.stack([days, month, torch.full_like(days, 2022)], -1)
    return MaskedOlmoEarthSample(**fields)


def encoder_visible(x: MaskedOlmoEarthSample, name: str, patch: int) -> torch.Tensor:
    """[B, H, W, T, C] whether the online encoder sees each value (independent rule).

    A value is seen when its band set is ONLINE_ENCODER at its pixel and at the first
    pixel of its token, the pixel the patch embedding reads the token's mask from.
    """
    tokenization = TokenizationConfig()
    mask = getattr(x, MaskedOlmoEarthSample.get_masked_modality_name(name))
    data = getattr(x, name)
    token = (
        mask[:, ::patch, ::patch]
        .repeat_interleave(patch, 1)
        .repeat_interleave(patch, 2)
    )
    seen = torch.zeros(data.shape, dtype=torch.bool)
    for k, members in enumerate(tokenization.get_bandset_indices(name)):
        ok = (mask[..., k] == ENC) & (token[..., k] == ENC)
        seen[..., members] = ok[..., None]
    return seen


def reference_features(
    x: MaskedOlmoEarthSample, patch: int, grid: int, s: int
) -> torch.Tensor:
    """Loop reference of :meth:`PixelContentQuery.calendar_features` (default tokenization)."""
    tokenization = TokenizationConfig()
    batch = x.timestamps.shape[0]
    q = grid * patch // s
    months = x.timestamps[..., 1]
    means, bits = [], []
    for name in CONTENT:
        spec = Modality.get(name)
        bandsets = tokenization.get_bandset_indices(name)
        data = getattr(x, name, None)
        mean = torch.zeros(batch, q, q, NUM_MONTHS, spec.num_bands)
        bit = torch.zeros(batch, q, q, NUM_MONTHS, len(bandsets))
        if data is not None:
            seen = encoder_visible(x, name, patch)
            for b in range(batch):
                for i in range(q):
                    for j in range(q):
                        cell = (b, slice(i * s, (i + 1) * s), slice(j * s, (j + 1) * s))
                        for k in range(NUM_MONTHS):
                            ts = [t for t in range(data.shape[3]) if months[b, t] == k]
                            if not ts:
                                continue
                            v = data[cell][:, :, ts]  # [s, s, n_t, C]
                            ok = seen[cell][:, :, ts]
                            for c in range(spec.num_bands):
                                vals = v[..., c][ok[..., c]]
                                if len(vals):
                                    mean[b, i, j, k, c] = (
                                        (vals - CENTER).clamp(-CLAMP, CLAMP).mean()
                                    )
                            for m, members in enumerate(bandsets):
                                bit[b, i, j, k, m] = float(ok[..., members].any())
        means.append(mean)
        bits.append(bit)
    return torch.cat([*means, *bits], -1).flatten(3)


def content_query(dropout: float = 0.0, seed: int = 0) -> PixelContentQuery:
    """A content query on the three content modalities with a random (non-zero) MLP."""
    torch.manual_seed(seed)
    module = PixelContentQuery(
        CONTENT, TokenizationConfig(), POOLER_DIM, hidden_dim=32, dropout=dropout
    )
    torch.nn.init.normal_(module.out_proj.weight)
    torch.nn.init.normal_(module.out_proj.bias)
    return module


def build_encoder(content: bool, seed: int = 0, **pooler: Any) -> Encoder:
    """A small encoder with an AttentionPooler (content queries on or off)."""
    torch.manual_seed(seed)
    config = EncoderConfig(
        supported_modality_names=MODALITIES,
        embedding_size=32,
        num_heads=2,
        depth=1,
        mlp_ratio=2.0,
        drop_path=0.1,
        max_patch_size=4,
        min_patch_size=1,
        max_sequence_length=12,
        position_encoding="rope",
        attention_pooler_config=AttentionPoolerConfig(
            pooler_dim=POOLER_DIM,
            pooler_depth=1,
            student_dims=[8],
            content_query=content,
            content_query_hidden=32,
            **pooler,
        ),
    )
    return config.build()


# ------------------------------------------------------------------ features


@pytest.mark.parametrize(("patch", "s"), [(2, 1), (2, 2), (4, 2)])
def test_features_match_loop_reference(patch: int, s: int) -> None:
    """Calendar-month means of the visible values, then visibility bits, per query cell."""
    grid = 3 if patch == 2 else 2
    x = make_sample(grid=grid, patch=patch, absent=("sentinel1",))
    module = content_query()
    got = module.calendar_features(x, patch, (grid, grid), s)
    assert got.shape == (2, grid * patch // s, grid * patch // s, module.in_dim)
    assert module.in_dim == NUM_MONTHS * (12 + 2 + 11 + 3 + 1 + 2)
    torch.testing.assert_close(got, reference_features(x, patch, grid, s))
    # Months with no timestep are empty; S1 is absent: its slots are zero.
    assert got.view(2, *got.shape[1:3], NUM_MONTHS, -1)[..., 1, :].abs().sum() == 0


def test_only_encoder_visible_values_enter() -> None:
    """Decoded, target-only and missing values, and values of non-ENC tokens, never count."""
    patch, grid = 2, 3
    x = make_sample(grid=grid, patch=patch)
    # A pixel marked ONLINE_ENCODER inside a token whose first pixel is DECODER: the
    # encoder reads the token's mask at its first pixel, so the content must not see it.
    assert x.sentinel2_l2a_mask is not None
    s2_mask = x.sentinel2_l2a_mask.clone()
    s2_mask[:, 0:2, 0:2, :, 0] = DEC
    s2_mask[:, 1, 1, :, 0] = ENC
    x = x._replace(sentinel2_l2a_mask=s2_mask)
    module = content_query().train()  # dropout 0: deterministic
    base_features = module.calendar_features(x, patch, (grid, grid), 1)
    base = module(x, patch, (grid, grid), 1)

    g = torch.Generator().manual_seed(9)
    perturbed: dict[str, Any] = {}
    for name in CONTENT:
        data = getattr(x, name)
        seen = encoder_visible(x, name, patch)
        assert seen.any() and (~seen).any()
        noise = torch.randn(data.shape, generator=g) * 1e3
        noise[0, 0, 0] = float("nan")
        perturbed[name] = torch.where(seen, data, noise)
    y = x._replace(**perturbed)
    torch.testing.assert_close(
        module.calendar_features(y, patch, (grid, grid), 1), base_features
    )
    torch.testing.assert_close(module(y, patch, (grid, grid), 1), base)

    # A visible value does count.
    seen = encoder_visible(x, "sentinel1", patch)
    b, i, j, t, c = (int(v) for v in seen.nonzero()[0])
    assert x.sentinel1 is not None
    data = x.sentinel1.clone()
    data[b, i, j, t, c] += 0.25
    z = x._replace(sentinel1=data)
    assert not torch.equal(module(z, patch, (grid, grid), 1), base)


def test_nothing_visible_gives_zero_features() -> None:
    """Without any ONLINE_ENCODER token (e.g. a decode-only role), the features are 0."""
    x = make_sample()
    masks = {
        MaskedOlmoEarthSample.get_masked_modality_name(n): torch.where(
            getattr(x, MaskedOlmoEarthSample.get_masked_modality_name(n)) == ENC,
            float(DEC),
            getattr(x, MaskedOlmoEarthSample.get_masked_modality_name(n)),
        )
        for n in CONTENT
    }
    features = content_query().calendar_features(x._replace(**masks), 2, (3, 3), 1)
    assert features.abs().sum() == 0


def test_dropout_drops_whole_samples_in_training_only() -> None:
    """Training: a sample's content term is dropped entirely or kept; eval: always kept."""
    x = make_sample(batch=16)
    module = content_query(dropout=0.5)
    torch.manual_seed(3)
    out = module.train()(x, 2, (3, 3), 1)
    dropped = out.flatten(1).abs().sum(1) == 0
    assert dropped.any() and (~dropped).any()
    kept = module.eval()(x, 2, (3, 3), 1)
    assert (kept.flatten(1).abs().sum(1) > 0).all()
    torch.testing.assert_close(out[~dropped], kept[~dropped])
    # No dropout: no random draw at all.
    module = content_query(dropout=0.0).train()
    state = torch.get_rng_state()
    module(x, 2, (3, 3), 1)
    assert torch.equal(torch.get_rng_state(), state)


# ------------------------------------------------------------------ the encoder


def test_default_encoder_has_no_content_query() -> None:
    """Off by default: no module, no parameters."""
    config = AttentionPoolerConfig(pooler_dim=POOLER_DIM)
    assert not config.content_query
    encoder = build_encoder(content=False)
    assert encoder.attention_pooler is not None
    assert encoder.attention_pooler.content_query is None
    assert not any("content_query" in k for k in encoder.state_dict())


def test_content_query_keeps_every_other_init_and_starts_identical() -> None:
    """Same seed: identical shared parameters, RNG state, and outputs (zero-init)."""
    torch.manual_seed(0)
    off = build_encoder(content=False)
    rng_off = torch.get_rng_state()
    on = build_encoder(content=True)
    rng_on = torch.get_rng_state()
    assert torch.equal(rng_off, rng_on)
    state_off, state_on = off.state_dict(), on.state_dict()
    extra = set(state_on) - set(state_off)
    assert extra and all(".content_query." in k for k in extra)
    assert all(torch.equal(state_off[k], state_on[k]) for k in state_off)
    assert on.attention_pooler is not None
    content = on.attention_pooler.content_query
    assert content is not None
    assert content.out_proj.weight.abs().sum() == 0
    assert content.in_proj.weight.abs().sum() > 0

    x = make_sample(grid=2, patch=4)
    for training in (False, True):
        off.train(training)
        on.train(training)
        torch.manual_seed(11)
        out_off = off(x, patch_size=4, location_query_patch_size=1)
        torch.manual_seed(11)
        out_on = on(x, patch_size=4, location_query_patch_size=1)
        for key in ("location_tokens", "student_location_tokens"):
            assert torch.equal(out_on[key], out_off[key]), (training, key)


def test_encoder_feeds_only_visible_values_to_the_pooler() -> None:
    """The query content the pooler gets ignores every value the encoder does not see."""
    encoder = build_encoder(content=True).eval()
    assert encoder.attention_pooler is not None
    content = encoder.attention_pooler.content_query
    assert content is not None
    torch.nn.init.normal_(content.out_proj.weight)
    captured: list[torch.Tensor] = []
    content.register_forward_hook(lambda m, a, out: captured.append(out))
    x = make_sample(grid=2, patch=4)
    encoder(x, patch_size=4, location_query_patch_size=2)
    g = torch.Generator().manual_seed(4)
    y = x._replace(
        **{
            name: torch.where(
                encoder_visible(x, name, 4),
                getattr(x, name),
                torch.randn(getattr(x, name).shape, generator=g) * 1e3,
            )
            for name in CONTENT
        }
    )
    encoder(y, patch_size=4, location_query_patch_size=2)
    assert captured[0].shape == (2, 16, POOLER_DIM)
    torch.testing.assert_close(captured[1], captured[0])


def test_pooler_requires_query_content_when_on() -> None:
    """A caller that bypasses the encoder (e.g. another encoder's forward) fails loudly."""
    encoder = build_encoder(content=True)
    pooler = encoder.attention_pooler
    assert pooler is not None
    tokens = torch.randn(1, 4, 32)
    positions = torch.zeros(1, 4, 2)
    with pytest.raises(ValueError, match="query_content"):
        pooler(tokens, positions, None, (2, 2), 1, 1.0)


@pytest.mark.parametrize("absent", [(), ("sentinel1", "landsat")])
@pytest.mark.parametrize("query_patch", [1, 4])
def test_eval_wrapper_forward(absent: tuple[str, ...], query_patch: int) -> None:
    """The eval path: per-band ONLINE_ENCODER masks, all timesteps visible, missing slots."""
    encoder = build_encoder(content=True)
    assert encoder.attention_pooler is not None
    content = encoder.attention_pooler.content_query
    assert content is not None
    torch.manual_seed(5)
    torch.nn.init.normal_(content.out_proj.weight)
    g = torch.Generator().manual_seed(6)
    items = []
    for _ in range(3):
        fields: dict[str, Any] = {
            name: torch.rand(8, 8, 4, Modality.get(name).num_bands, generator=g)
            for name in CONTENT
            if name not in absent
        }
        fields["timestamps"] = torch.tensor(
            [[15, m, 2022] for m in (2, 5, 8, 9)], dtype=torch.long
        )
        sample = MaskedOlmoEarthSample.from_olmoearthsample(OlmoEarthSample(**fields))
        assert sample.sentinel2_l2a is not None
        assert sample.sentinel2_l2a_mask is not None
        # The last timestep of S2 is missing (as rslearn marks absent slots).
        sample.sentinel2_l2a_mask[:, :, 3] = MIS
        sample.sentinel2_l2a[:, :, 3] = float(MISSING_VALUE)
        items.append((sample, torch.zeros(8, 8)))
    batch, labels = eval_collate_fn(items)
    # Imported by name: mypy following eval_wrapper's imports reports the existing
    # override errors of nn/pooled_modality_predictor.py against Encoder.
    eval_wrapper = importlib.import_module("olmoearth_pretrain.evals.eval_wrapper")
    wrapper = eval_wrapper.OlmoEarthEvalWrapper(
        model=encoder.eval(),
        task_type=TaskType.SEGMENTATION,
        patch_size=4,
        pooling_type=PoolingType.MEAN,
        eval_on_student_location_tokens=True,
        location_query_patch_size=query_patch,
    )
    with torch.no_grad():
        emb, _ = wrapper(batch, labels)
        again, _ = wrapper(batch, labels)
    side = 8 // query_patch
    assert emb.shape == (3, side, side, 8)
    assert torch.isfinite(emb).all()
    assert torch.equal(emb, again)  # no content dropout at eval
    # The content term is used: zeroing it changes the embeddings.
    with torch.no_grad():
        content.out_proj.weight.zero_()
        plain, _ = wrapper(batch, labels)
    assert not torch.allclose(plain, emb)


# ------------------------------------------------------------------ config


def test_config_validates_and_takes_the_eval_override() -> None:
    """Bad knobs are rejected; the final-eval CLI override turns the option on."""
    with pytest.raises(ValueError, match="content_query_dropout"):
        AttentionPoolerConfig(
            pooler_dim=POOLER_DIM, content_query=True, content_query_dropout=1.0
        ).validate(encoder_num_heads=2, position_encoding="rope")
    config = EncoderConfig(
        supported_modality_names=MODALITIES,
        embedding_size=32,
        num_heads=2,
        depth=1,
        position_encoding="rope",
        attention_pooler_config=AttentionPoolerConfig(pooler_dim=POOLER_DIM),
    )
    merged = config.merge(
        [
            "--model.attention_pooler_config.content_query=true",
            "--model.attention_pooler_config.content_query_hidden=64",
        ],
        prefix="model",
    )
    pooler = merged.attention_pooler_config
    assert pooler is not None and pooler.content_query
    assert pooler.content_query_hidden == 64
    encoder = merged.build()
    assert encoder.attention_pooler is not None
    content = encoder.attention_pooler.content_query
    assert content is not None and content.in_proj.out_features == 64
    # Old configs (no content fields) still load, with the option off.
    old = AttentionPoolerConfig(pooler_dim=POOLER_DIM).as_dict()
    for key in ("content_query", "content_query_hidden", "content_query_dropout"):
        old.pop(key)
    restored = EncoderConfig(
        supported_modality_names=MODALITIES, attention_pooler_config=old
    ).attention_pooler_config
    assert restored is not None and not restored.content_query


def test_flops_are_small() -> None:
    """The MLP's cost per location query is a few hundred kFLOP (v1.3 widths)."""
    module = PixelContentQuery(
        CONTENT,
        TokenizationConfig(
            overrides={
                "sentinel2_l2a": ModalityTokenization(
                    band_groups=[list(Modality.SENTINEL2_L2A.band_order)]
                ),
                "landsat": ModalityTokenization(
                    band_groups=[list(Modality.LANDSAT.band_order)]
                ),
            }
        ),
        pooler_dim=384,
    )
    assert module.in_dim == 336  # 12 months x (25 bands + 3 band sets)
    params = sum(p.numel() for p in module.parameters())
    flops_per_query = 2 * (336 * 256 + 256 * 384)
    assert math.isclose(params, 336 * 256 + 256 + 256 * 384 + 384)
    assert flops_per_query < 400_000
