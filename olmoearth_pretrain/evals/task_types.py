"""Task type and split enums for eval modules."""

from enum import StrEnum


class TaskType(StrEnum):
    """Possible task types.

    ``PER_PIXEL_REGRESSION`` is dense (per-pixel) regression; ``WINDOW_REGRESSION``
    is per-sample regression (one target value per window, e.g. vessel length).
    ``POINT_PAIR_CLASSIFICATION`` is per-sample classification of two query points
    (e.g. GeoPathfinder connectivity): labels are [class, row0, col0, row1, col1]
    and the eval wrapper turns the spatial grid into one feature per sample.
    ``DIAGNOSTIC`` has no labels: the eval wrapper keeps the spatial grid so
    label-free diagnostics (e.g. tiling artifacts) can inspect it.
    """

    CLASSIFICATION = "classification"
    SEGMENTATION = "segmentation"
    PER_PIXEL_REGRESSION = "regression"
    WINDOW_REGRESSION = "scalar_regression"
    POINT_PAIR_CLASSIFICATION = "point_pair_classification"
    DIAGNOSTIC = "diagnostic"


# Task types whose model output is one set of class logits per sample.
CLASSIFICATION_TASK_TYPES = (
    TaskType.CLASSIFICATION,
    TaskType.POINT_PAIR_CLASSIFICATION,
)


class SplitName(StrEnum):
    """Standard split names."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"
