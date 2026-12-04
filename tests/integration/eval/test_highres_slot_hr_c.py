"""Highres-slot gb2 eval batches through the hr_c script's model (random init, CPU).

Every ``gb2_<slug>_highres[_nominal]`` LP task is built from its EVAL_TASKS entry
(dataset, patch size, input modalities) on fake 512 px chips, collated, and embedded
by the hr_c ViT-Base encoder through ``OlmoEarthEvalWrapper``: the AttentionPooler's
location-token grid must be ``tokens * patch_size / location_query_patch_size`` per
side, and the linear probe must map it onto the 512 px label grid.
"""

import sys
from pathlib import Path
from typing import Any

import pytest
import torch

import olmoearth_pretrain.evals.datasets.geobench_v2_dataset as gb2
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.evals.datasets import get_eval_dataset
from olmoearth_pretrain.evals.datasets.configs import GB2_HIGHRES_SLUGS
from olmoearth_pretrain.evals.datasets.utils import eval_collate_fn_variable_time
from olmoearth_pretrain.evals.eval_wrapper import get_eval_wrapper
from olmoearth_pretrain.evals.task_types import TaskType
from olmoearth_pretrain.internal.experiment import SubCmd
from tests.unit.eval.datasets.test_geobench_v2_dataset import _FakeLoader

pytest.importorskip("beaker")
from olmoearth_pretrain.internal.all_evals import EVAL_TASKS  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
HIGHRES_TASKS = sorted(
    k for k in EVAL_TASKS if k.startswith("gb2_") and "_highres" in k
)


@pytest.fixture(scope="module")
def hr_c_encoder() -> torch.nn.Module:
    """The hr_c script's encoder (ViT-Base + AttentionPooler), random init."""
    sys.path.insert(0, str(REPO / "scripts/official/v1_3/highres"))
    hr_c = __import__("hr_c")
    common = hr_c.build_common_components(
        "scripts/official/v1_3/highres/hr_c.py", SubCmd.dry_run, "test", "local", []
    )
    model = hr_c.build_model_config(common).build()
    model.eval()
    assert getattr(model.encoder, "use_attention_pooler", False)
    return model.encoder


def test_highres_task_names() -> None:
    """Six slugs x {native, nominal}, plus _rgb for the three NIR slugs."""
    assert len(HIGHRES_TASKS) == 18
    assert {t.split("_highres")[0][len("gb2_") :] for t in HIGHRES_TASKS} == set(
        GB2_HIGHRES_SLUGS
    )


@pytest.mark.parametrize("task_name", HIGHRES_TASKS)
def test_hr_c_embeds_highres_slot_batch(
    task_name: str, hr_c_encoder: torch.nn.Module, monkeypatch: Any
) -> None:
    """Embedding grid of a highres-slot batch and the probe's label alignment."""
    task = EVAL_TASKS[task_name]
    slug = task.dataset.split("-")[1]
    monkeypatch.setitem(gb2.SLUG_TO_DATASET, slug, _FakeLoader(slug, 512))
    ds = get_eval_dataset(
        task.dataset,
        "valid",
        norm_stats_from_pretrained=task.norm_stats_from_pretrained,
        input_modalities=task.input_modalities,
        norm_method=task.norm_method,
        patch_size=task.patch_size,
    )
    batch, labels = eval_collate_fn_variable_time([ds[0]])
    assert sorted(batch.modalities) == sorted(task.input_modalities)
    assert set(batch.modalities) <= set(hr_c_encoder.supported_modality_names)
    assert batch.highres is not None
    tokens = batch.highres.shape[1] // Modality.HIGHRES.token_pixels

    wrapper = get_eval_wrapper(
        hr_c_encoder,
        task_type=TaskType.SEGMENTATION,
        patch_size=task.patch_size,
        pooling_type=task.pooling_type,
        concat_features=False,
        use_pooled_tokens=False,
        eval_on_encoder_tokens=False,
        eval_on_student_location_tokens=False,
        eval_student_dim=None,
        use_center_token=False,
        location_query_patch_size=task.location_query_patch_size,
    )
    with torch.no_grad():
        emb, out_labels = wrapper(batch, labels)
    lq = task.location_query_patch_size or task.patch_size
    grid = tokens * task.patch_size // lq
    assert emb.shape[:3] == (1, grid, grid)
    assert torch.isfinite(emb).all()
    assert out_labels.shape == (1, 512, 512)
    # The linear probe's per-cell output (int(512 / grid) px, then resized to 512)
    # covers the whole chip, like the image's token grid.
    assert int((512**2 / grid**2) ** 0.5) * grid <= 512
