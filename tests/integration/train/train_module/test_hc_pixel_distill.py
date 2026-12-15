"""Training-only pixel distill heads on the HC encoder (FT-efficient arms HC-D2 / HC-D2T).

Mini arm-HC model (as ``test_hcls_train.py``) with the ``location`` and ``tessera``
heads of ``nn/pixel_distill_head.py``, a frozen attention-pooler teacher and a stand-in
TESSERA model.
"""

import copy
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.distributed.checkpoint as dcp
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.data.normalize import Normalizer, Strategy
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    HierarchicalClsConfig,
    PredictorConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.nn.pixel_distill_head import (
    PixelDistillHead,
    PixelDistillHeadConfig,
    offset_features,
)
from olmoearth_pretrain.train.fine_patch_distill import (
    crop_pixel_window,
    fine_patch_distill_loss,
)
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.tessera_distill import (
    S2_TO_TESSERA,
    TesseraTeacher,
    period_doys,
    tessera_distill_loss,
)
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)

torch.set_default_device("cpu")

S2, S1, WC, LATLON = (
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.WORLDCOVER.name,
    Modality.LATLON.name,
)
MODALITIES = [S2, S1, WC, LATLON]
DISTILL_MODALITIES = [S2, S1]
DIM = 16
DEPTH = 3
STAGE_A_DEPTH = 2
WINDOW = 4
ONLINE = MaskValue.ONLINE_ENCODER.value
DECODER = MaskValue.DECODER.value
MISSING = MaskValue.MISSING.value
TESSERA_LOAD = "olmoearth_pretrain.evals.models.tessera.tessera_v2_model.load_model"


class _Trainer:
    def __init__(self) -> None:
        self.metrics: dict[str, float] = {}
        self.global_step = 0
        self.max_steps = 10

    def record_metric(self, name, value, reduce_type=None, namespace=None) -> None:
        self.metrics[name] = value


class _FakeTessera(torch.nn.Module):
    """Stand-in for PixelStudentV11: a fixed linear map of the mean S2 / S1 inputs."""

    repr_dim = 128

    def __init__(self) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(11)
        self.s2 = torch.nn.Parameter(torch.randn(11, 128, generator=g))
        self.s1 = torch.nn.Parameter(torch.randn(3, 128, generator=g))

    def encode(self, s2: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        return s2.mean(1) @ self.s2 + s1.mean(1) @ self.s1


@pytest.fixture(autouse=True)
def _fp32_matmul_highest():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _common() -> dict:
    return dict(
        supported_modality_names=MODALITIES,
        num_heads=2,
        mlp_ratio=1.0,
        max_sequence_length=12,
        drop_path=0.0,
    )


def _model_config(heads: dict[str, int] | None) -> LatentMIMConfig:
    """Mini arm HC; ``heads`` = the pixel distill heads' out dims (None = plain HC)."""
    return LatentMIMConfig(
        encoder_config=EncoderConfig(
            embedding_size=DIM,
            depth=DEPTH,
            max_patch_size=8,
            min_patch_size=1,
            position_encoding="rope_3d_mixed",
            rope_temporal_coordinate_scale=1 / 30,
            attention_pooler_config=AttentionPoolerConfig(
                pooler_dim=DIM, mean_pool=True
            ),
            hcls_config=HierarchicalClsConfig(
                stage_a_dim=8,
                stage_a_depth=STAGE_A_DEPTH,
                stage_a_num_heads=2,
                num_cls=2,
            ),
            **_common(),
        ),
        decoder_config=PredictorConfig(
            encoder_embedding_size=DIM,
            decoder_embedding_size=DIM,
            depth=1,
            use_attention_pooler=True,
            pooler_dim=DIM,
            position_encoding="rope",
            **_common(),
        ),
        projection_only_target=True,
        pixel_distill_head_config=(
            PixelDistillHeadConfig(in_dim=DIM, hidden_dim=DIM, out_dims=heads)
            if heads
            else None
        ),
    )


BOTH = {"location": DIM, "tessera": 128}


def _teacher_config() -> LatentMIMConfig:
    """A v1.3-shaped teacher (attention pooler with per-pixel location queries)."""
    return LatentMIMConfig(
        encoder_config=EncoderConfig(
            embedding_size=DIM,
            depth=2,
            max_patch_size=8,
            position_encoding="rope_3d_mixed",
            attention_pooler_config=AttentionPoolerConfig(
                pooler_dim=DIM, pooler_depth=2, attn_dim=DIM, per_depth_read_proj=True
            ),
            **_common(),
        ),
        decoder_config=PredictorConfig(
            encoder_embedding_size=DIM,
            decoder_embedding_size=DIM,
            depth=1,
            use_attention_pooler=True,
            pooler_dim=DIM,
            position_encoding="rope",
            **_common(),
        ),
        projection_only_target=True,
    )


@pytest.fixture
def teacher_dir(tmp_path: Path) -> Path:
    """A teacher checkpoint (config.json + weights.pth) as the loader reads it."""
    torch.manual_seed(123)
    config = _teacher_config()
    out = tmp_path / "teacher"
    out.mkdir()
    (out / "config.json").write_text(json.dumps({"model": config.as_config_dict()}))
    torch.save(config.build().state_dict(), out / "weights.pth")
    return out


def _train_module(
    teacher_dir: Path | None,
    heads: dict[str, int] | None = BOTH,
    model: LatentMIM | None = None,
    **overrides,
) -> LatentMIMTrainModule:
    torch.manual_seed(0)
    if model is None:
        model = _model_config(heads).build()
    kwargs: dict = dict(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=64,
        loss_config=LossConfig(loss_config={"type": "patch_discrimination"}),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={m: 0 for m in MODALITIES},
        pixel_targets=True,
        ema_decay=(1.0, 1.0),
    )
    if teacher_dir is not None:
        kwargs.update(
            distill_teacher_checkpoint=str(teacher_dir),
            distill_teacher_patch_size=2,
            distill_window_px=WINDOW,
            distill_teacher_cost_budget=1e9,
            distill_modalities=DISTILL_MODALITIES,
        )
        if heads and "tessera" in heads:
            kwargs["distill_tessera_checkpoint"] = "fake.pt"
    kwargs.update(overrides)
    config = LatentMIMTrainModuleConfig(**kwargs)
    with (
        patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"),
        patch(TESSERA_LOAD, lambda ckpt, device: _FakeTessera()),
    ):
        train_module = config.build(model, device=torch.device("cpu"))
    train_module.on_attach = MagicMock(return_value=None)  # type: ignore
    train_module._attach_trainer(_Trainer())
    return train_module


def _batch(
    b: int = 4, t: int = 3, seed: int = 1, ps: int = 2, hw: int = 8
) -> MaskedOlmoEarthSample:
    """Patch-consistent random masks; sample 1's first patch row is hidden."""
    g = torch.Generator().manual_seed(seed)
    n = hw // ps

    def cell_mask(sets: int) -> torch.Tensor:
        m = torch.where(
            torch.rand(b, n, n, t, sets, generator=g) < 0.5, ONLINE, DECODER
        )
        if b > 1:
            m[1, 0] = DECODER
        return m.repeat_interleave(ps, 1).repeat_interleave(ps, 2).float()

    wc = torch.rand(b, hw, hw, 1, 1, generator=g)
    days = torch.randint(1, 25, (b, t, 1), generator=g)
    months = torch.randint(0, 12, (b, t, 1), generator=g)
    return MaskedOlmoEarthSample(
        timestamps=torch.cat([days, months, torch.full((b, t, 1), 2021)], -1),
        sentinel2_l2a=torch.rand(b, hw, hw, t, 12, generator=g),
        sentinel2_l2a_mask=cell_mask(3),
        sentinel1=torch.rand(b, hw, hw, t, 2, generator=g),
        sentinel1_mask=cell_mask(1),
        worldcover=wc,
        worldcover_mask=torch.full((b, hw, hw, 1, 1), DECODER, dtype=torch.float32),
        latlon=torch.randn(b, 2, generator=g),
        latlon_mask=torch.full((b, 1), ONLINE, dtype=torch.float32),
    )


def _window(n: int = 2) -> tuple[torch.Tensor, torch.Tensor, int]:
    return torch.tensor([2, 0][:n]), torch.tensor([1, 4][:n]), WINDOW


# ----------------------------------------------------------------- the head itself


@pytest.mark.parametrize("ps", [1, 2, 4, 8])
def test_head_shapes_and_cell_locality(ps: int) -> None:
    """[n, W, W, out]; a pixel's prediction reads only its own cell's token."""
    torch.manual_seed(0)
    head = PixelDistillHead(DIM, 24, 7)
    grid = 16 // ps
    tokens = torch.randn(3, grid, grid, DIM)
    rows0, cols0 = torch.tensor([3, 0]), torch.tensor([5, 8])
    out = head(tokens, rows0, cols0, 8, ps)
    assert out.shape == (2, 8, 8, 7)
    # Perturb one cell of sample 0: only that cell's window pixels change.
    cell = (rows0[0].item() + 2) // ps, (cols0[0].item() + 6) // ps
    changed = tokens.clone()
    changed[0, cell[0], cell[1]] += 1.0
    delta = (head(changed, rows0, cols0, 8, ps) - out).abs().sum(-1) > 0
    k = torch.arange(8)
    in_cell = ((rows0[0] + k) // ps == cell[0])[:, None] & (
        (cols0[0] + k) // ps == cell[1]
    )[None, :]
    assert torch.equal(delta[0], in_cell)
    assert not delta[1].any()


def test_offset_features_distinguish_pixels_and_patch_sizes() -> None:
    """Same cell, different offsets -> different features; ps 1 has a single offset."""
    rows = torch.arange(8)[None]
    f4 = offset_features(rows, rows, 4)
    assert f4.shape == (1, 8, 8, 24)
    assert torch.allclose(f4[0, 0, 0], f4[0, 4, 4])  # same offset in another cell
    assert not torch.allclose(f4[0, 0, 0], f4[0, 1, 0])
    assert not torch.allclose(f4[0, 0, 0], f4[0, 0, 1])
    f1 = offset_features(rows, rows, 1)
    assert torch.allclose(f1, f1[:, :1, :1].expand_as(f1))
    assert not torch.allclose(f1[0, 0, 0, -8:], f4[0, 0, 0, -8:])  # patch-size code


# ----------------------------------------------------------------- in the model


@pytest.mark.parametrize("ps", [1, 2, 4, 8])
def test_model_window_outputs(ps: int) -> None:
    """Both heads' window predictions come out of LatentMIM.forward at every ps."""
    model = _model_config(BOTH).build()
    batch = _batch(ps=ps, hw=16)
    out = model.forward(batch, patch_size=ps, pixel_window=_window())[6]
    assert out["window_location_tokens"].shape == (2, WINDOW, WINDOW, DIM)
    assert out["window_tessera_tokens"].shape == (2, WINDOW, WINDOW, 128)
    grid = out["location_tokens"].view(4, 16 // ps, 16 // ps, DIM)
    ref = model.pixel_distill_heads["location"](grid, *_window(), ps)
    torch.testing.assert_close(out["window_location_tokens"], ref)
    plain = model.forward(batch, patch_size=ps)[6]
    assert "window_location_tokens" not in plain
    assert float(plain["pixel_distill_zero"]) == 0.0
    assert plain["pixel_distill_zero"].requires_grad


@pytest.mark.parametrize("ps", [1, 2, 4, 8])
def test_hidden_inputs_do_not_reach_the_heads(ps: int) -> None:
    """+100 on every hidden S2 / S1 value changes no head prediction."""
    model = _model_config(BOTH).build()
    batch = _batch(ps=ps, hw=16)
    updates = {}
    for name, spec in ((S2, Modality.SENTINEL2_L2A), (S1, Modality.SENTINEL1)):
        value, mask = getattr(batch, name), getattr(batch, f"{name}_mask")
        noise = torch.zeros_like(value)
        for s, bands in enumerate(spec.bandsets_as_indices()):
            noise[..., bands] = 100.0 * (mask[..., s : s + 1] != ONLINE)
        assert noise.any()
        updates[name] = value + noise
    torch.manual_seed(5)
    a = model.forward(batch, patch_size=ps, pixel_window=_window())[6]
    torch.manual_seed(5)
    b = model.forward(batch._replace(**updates), patch_size=ps, pixel_window=_window())[
        6
    ]
    for key in ("window_location_tokens", "window_tessera_tokens"):
        torch.testing.assert_close(a[key], b[key])


def test_plain_hc_config_is_unchanged_and_has_no_heads() -> None:
    """Heads are off by default; with them the only new keys are the heads'."""
    plain = _model_config(None).build()
    assert plain.pixel_distill_heads is None
    assert (
        LatentMIMConfig.__dataclass_fields__["pixel_distill_head_config"].default
        is None
    )
    with_heads = _model_config(BOTH).build()
    extra = set(with_heads.state_dict()) - set(plain.state_dict())
    assert extra and all(k.startswith("pixel_distill_heads.") for k in extra)
    assert set(plain.state_dict()) <= set(with_heads.state_dict())
    assert set(with_heads.encoder.state_dict()) == set(plain.encoder.state_dict())


def test_config_round_trips_through_a_checkpoint_dict() -> None:
    """A checkpoint config.json (plain dicts) rebuilds the heads."""
    from olmoearth_pretrain.config import Config

    raw = json.loads(json.dumps(_model_config(BOTH).as_config_dict()))
    rebuilt = Config.from_dict(raw)
    assert isinstance(rebuilt.pixel_distill_head_config, PixelDistillHeadConfig)
    assert rebuilt.pixel_distill_head_config.out_dims == BOTH
    assert set(rebuilt.build().state_dict()) == set(
        _model_config(BOTH).build().state_dict()
    )


def test_ft_harness_strict_load_ignores_the_heads() -> None:
    """A plain-HC rebuild (unknown config field stripped) loads the encoder strictly."""
    torch.manual_seed(0)
    trained = _model_config(BOTH).build()
    raw = json.loads(json.dumps(_model_config(BOTH).as_config_dict()))
    raw.pop("pixel_distill_head_config")  # what _strip_unknown_fields does at FT
    from olmoearth_pretrain.config import Config

    torch.manual_seed(1)
    ft_model = Config.from_dict(raw).build()
    state = {
        k: v for k, v in trained.state_dict().items() if k in ft_model.state_dict()
    }
    ft_model.load_state_dict(state, strict=True)
    ft_model.encoder.load_state_dict(trained.encoder.state_dict(), strict=True)
    batch = _batch()
    trained.eval(), ft_model.eval()
    with torch.no_grad():
        a = trained.encoder(batch, patch_size=2)["location_tokens"]
        b = ft_model.encoder(batch, patch_size=2)["location_tokens"]
    assert torch.equal(a, b)


# ----------------------------------------------------------------- train module


def test_teachers_are_frozen_and_outside_the_model(teacher_dir: Path) -> None:
    """Neither teacher is a submodule; the model state has only the heads on top of HC."""
    train_module = _train_module(teacher_dir)
    model = train_module.model
    teacher, tessera = train_module.distill_teacher, train_module.tessera_teacher
    assert teacher is not None and tessera is not None
    assert not teacher.training and not tessera.model.training
    ids = {id(p) for p in model.parameters()}
    for p in list(teacher.parameters()) + list(tessera.model.parameters()):
        assert not p.requires_grad and id(p) not in ids
    saved = torch.load(teacher_dir / "weights.pth")
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, saved[f"encoder.{k}"]), k
    assert not any("teacher" in k or "tessera_teacher" in k for k in model.state_dict())
    assert train_module.total_loss_name.endswith("+fine_patch_distill+tessera_distill")


def test_teacher_tokens_match_a_direct_teacher_forward(teacher_dir: Path) -> None:
    """The fine-patch teacher sees the unmasked crop at ps 2 with per-pixel queries."""
    train_module = _train_module(teacher_dir)
    batch = _batch()
    rows0, cols0, _ = _window()
    tokens = train_module.distill_teacher_forward(batch, (rows0, cols0, WINDOW))
    assert tokens.shape == (2, WINDOW, WINDOW, DIM)
    for b in range(2):
        r, c = int(rows0[b]), int(cols0[b])
        sl = (slice(b, b + 1), slice(r, r + WINDOW), slice(c, c + WINDOW))
        one = MaskedOlmoEarthSample(
            sentinel2_l2a=batch.sentinel2_l2a[sl],
            sentinel2_l2a_mask=torch.zeros_like(batch.sentinel2_l2a_mask[sl]),
            sentinel1=batch.sentinel1[sl],
            sentinel1_mask=torch.zeros_like(batch.sentinel1_mask[sl]),
            timestamps=batch.timestamps[b : b + 1],
        )
        with torch.no_grad():
            ref = train_module.distill_teacher(
                one, patch_size=2, location_query_patch_size=1
            )
        assert torch.allclose(tokens[b], ref["location_tokens"][0], atol=1e-5)


def test_loss_wiring(teacher_dir: Path) -> None:
    """Total = base + w * fine-patch loss + w_t * TESSERA loss, on the teachers' targets."""
    batch = _batch()
    model = _model_config(BOTH).build()
    results = {}
    for w, wt in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 2.0)):
        train_module = _train_module(
            teacher_dir,
            model=copy.deepcopy(model),
            distill_loss_weight=w,
            distill_tessera_loss_weight=wt,
        )
        torch.manual_seed(0)
        loss, _, _, _, extra = train_module.model_forward(
            batch, 2, train_module.token_exit_cfg
        )
        results[(w, wt)] = (loss.detach(), extra)
    base = results[(0.0, 0.0)][0]
    for (w, wt), (loss, extra) in results.items():
        fp, ts = extra["fine_patch_distill_loss"], extra["tessera_distill_loss"]
        assert fp > 0 and ts > 0 and torch.isfinite(fp) and torch.isfinite(ts)
        assert torch.allclose(loss, base + w * fp + wt * ts, atol=1e-5)
        assert extra["fine_patch_distill_samples"] == batch.batch_size
        assert extra["tessera_distill_valid"] == 1.0
        assert -1 <= extra["tessera_distill_cosine"] <= 1


@pytest.mark.parametrize("which", ["location", "tessera"])
def test_each_distill_loss_reaches_both_stages(teacher_dir: Path, which: str) -> None:
    """Either distill loss alone gives every stage-A and stage-B block gradients."""
    train_module = _train_module(teacher_dir)
    model = train_module.model
    batch = _batch()
    window = _window()
    out = model.forward(batch, patch_size=2, pixel_window=window)[6]
    if which == "location":
        target = train_module.distill_teacher_forward(batch, window)
        loss, _ = fine_patch_distill_loss(out["window_location_tokens"], target)
    else:
        crop = crop_pixel_window(batch.unmask(), [S2, S1], *window)
        loss, _ = tessera_distill_loss(
            out["window_tessera_tokens"], *train_module.tessera_teacher(crop)
        )
    loss.backward()
    for prefix, depth in (("hc_blocks", STAGE_A_DEPTH), ("blocks", DEPTH)):
        for i in range(depth):
            grads = [
                p.grad
                for n, p in model.encoder.named_parameters()
                if n.startswith(f"{prefix}.{i}.")
            ]
            assert grads and any(g is not None and g.abs().sum() > 0 for g in grads), (
                prefix,
                i,
            )
    other = "tessera" if which == "location" else "location"
    assert all(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.pixel_distill_heads[which].parameters()
    )
    assert all(p.grad is None for p in model.pixel_distill_heads[other].parameters())
    assert all(p.grad is None for p in train_module.distill_teacher.parameters())


def test_train_batch_runs_with_and_without_a_window(teacher_dir: Path) -> None:
    """train_batch gives finite metrics; a 1-pixel sample (no window) still steps."""
    train_module = _train_module(teacher_dir)
    torch.manual_seed(3)
    train_module.train_batch((2, _batch(), None))
    metrics = train_module.trainer.metrics
    for key in ("fine_patch_distill_loss", "tessera_distill_loss"):
        assert any(key in k for k in metrics), metrics.keys()
    for k, v in metrics.items():
        assert torch.isfinite(torch.as_tensor(v)).all(), k
    assert train_module._draw_distill_window(_batch(ps=1, hw=1)) is None
    train_module.model.zero_grad(set_to_none=True)  # drop train_batch's grads
    loss, *_ = train_module.model_forward(
        _batch(ps=1, hw=1), 1, train_module.token_exit_cfg
    )
    loss.backward()
    assert torch.isfinite(loss)
    for p in train_module.model.pixel_distill_heads.parameters():
        assert p.grad is not None and not p.grad.any()


def test_checkpoint_round_trip(teacher_dir: Path, tmp_path: Path) -> None:
    """The model state (HC + heads, no teacher) round-trips through DCP."""
    model = _train_module(teacher_dir).model
    state = model.state_dict()
    dcp.save(state, checkpoint_id=str(tmp_path / "ckpt"))
    torch.manual_seed(9)
    fresh = _model_config(BOTH).build()
    fresh_state = fresh.state_dict()
    assert set(fresh_state) == set(state)
    dcp.load(fresh_state, checkpoint_id=str(tmp_path / "ckpt"))
    fresh.load_state_dict(fresh_state)
    for k, v in state.items():
        assert torch.equal(fresh.state_dict()[k], v), k


def test_config_errors(teacher_dir: Path) -> None:
    """Heads and their teachers must come together."""
    with pytest.raises(ValueError, match="distill_teacher_checkpoint"):
        _train_module(None)
    with pytest.raises(ValueError, match="go together"):
        _train_module(teacher_dir, distill_tessera_checkpoint=None)
    with pytest.raises(ValueError, match="go together"):
        _train_module(
            teacher_dir, heads={"location": DIM}, distill_tessera_checkpoint="x.pt"
        )
    plain = _train_module(None, heads=None)
    assert plain.distill_teacher is None and plain.tessera_teacher is None
    assert "distill" not in plain.total_loss_name


# ----------------------------------------------------------------- TESSERA inputs


def test_tessera_inputs_invert_the_dataset_normalization() -> None:
    """Raw S2 DN / S1 dB -> dataset normalization -> TesseraTeacher.inputs gives them back."""
    rng = np.random.default_rng(0)
    n, w, t = 2, 4, 3
    dn = rng.integers(1, 9000, (n, w, w, t, 12)).astype(np.float64)
    db = rng.uniform(-30, 0, (n, w, w, t, 2))
    normalizer = Normalizer(Strategy.COMPUTED)
    s2 = torch.from_numpy(normalizer.normalize(Modality.SENTINEL2_L2A, dn)).float()
    s1 = torch.from_numpy(normalizer.normalize(Modality.SENTINEL1, db)).float()
    s2_mask = torch.zeros(n, w, w, t, 3)
    s1_mask = torch.zeros(n, w, w, t, 1)
    s2_mask[0, :, :, 1] = MISSING  # a missing S2 timestep of sample 0
    s2[0, :, :, 1] = MISSING_VALUE
    s1_mask[1, :, :, 2] = MISSING
    s1[1, :, :, 2] = MISSING_VALUE
    timestamps = torch.tensor(
        [
            [[1, 0, 2021], [31, 0, 2021], [2, 2, 2021]],
            [[17, 11, 2020], [16, 0, 2021], [15, 1, 2021]],
        ]
    )
    crop = MaskedOlmoEarthSample(
        timestamps=timestamps,
        sentinel2_l2a=s2,
        sentinel2_l2a_mask=s2_mask,
        sentinel1=s1,
        sentinel1_mask=s1_mask,
    )
    with patch(TESSERA_LOAD, lambda ckpt, device: _FakeTessera()):
        teacher = TesseraTeacher("fake.pt", torch.device("cpu"))
    inputs = teacher.inputs(crop)
    assert inputs is not None
    valid = inputs["s2_masks"].reshape(n, w, w, t)
    assert not valid[0, :, :, 1].any() and valid.sum() == n * w * w * t - w * w
    got = inputs["s2_bands"].reshape(n, w, w, t, 10)
    np.testing.assert_array_equal(got[valid], dn[..., S2_TO_TESSERA][valid])
    assert not got[0, :, :, 1].any()
    units = np.clip((2 * db + 50) * 200, 0, 32767)
    s1_got = inputs["s1_asc_bands"].reshape(n, w, w, t, 2)
    assert not s1_got[1, :, :, 2].any()
    keep = np.ones((n, w, w, t), bool)
    keep[1, :, :, 2] = False
    assert np.abs(s1_got[keep] - units[keep]).max() <= 1.5  # int16 truncation + fp32
    # Day of year at the period start + 15 days (wrapping the year end).
    np.testing.assert_array_equal(
        period_doys(timestamps.numpy()), [[16, 46, 76], [1, 31, 61]]
    )
    doys = inputs["s2_doys"].reshape(n, w * w, t)
    assert (doys[0] == [16, 46, 76]).all() and (doys[1] == [1, 31, 61]).all()

    targets, ok = teacher(crop)
    assert targets.shape == (n, w, w, 128) and ok.all()
    targets2, ok2 = teacher(crop, min_s2_captures=3)
    assert not ok2[0].any() and ok2[1].all() and not targets2[0].any()
    # Missing-everywhere S2: no valid pixel, zero loss that still touches the head.
    gone = crop._replace(sentinel2_l2a_mask=torch.full_like(s2_mask, MISSING))
    targets3, ok3 = teacher(gone)
    assert not ok3.any()
    student = torch.randn(n, w, w, 128, requires_grad=True)
    loss, _ = tessera_distill_loss(student, targets3, ok3)
    assert float(loss) == 0.0 and loss.requires_grad
