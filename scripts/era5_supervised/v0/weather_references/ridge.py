"""Ridge on weather summaries: the reference without a learned encoder.

The summaries are computed here, from the same 448-day series the encoders
read (``eval_data.py``): 100 numbers per window.

* Per ERA5 band (14), the mean over the window's last 8, 30, 90 and 365 days.
* Per band, the mean over the same 8, 30 and 83 days one year earlier (83 days
  is what a 448-day window holds before its last 365), so that a contrast
  between this year and the last is linear in the features.
* The day of year of the window's last day, as sine and cosine.

Model: features standardised on train, then ridge regression, or logistic
regression for a classification eval. The regularisation strength is picked on
val among ``STRENGTHS`` and test is reported at that strength. Metrics are those
of the probes (``olmoearth_pretrain.evals.metrics``). One line per eval goes to
``<root>/ridge.jsonl``.

Usage (repo root; ``eval_data.py`` must have run)::

    python scripts/era5_supervised/v0/weather_references/ridge.py
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import eval_data
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from olmoearth_pretrain.evals.metrics import classification_metrics, regression_metrics

logger = logging.getLogger(__name__)

SPANS = (8, 30, 90, 365)
LAST_YEAR_SPANS = (8, 30, 83)
# Ridge penalty; logistic regression uses its inverse.
STRENGTHS = np.logspace(-2, 4, 13)


def features(split: eval_data.Split) -> np.ndarray:
    """Weather summaries of every window of a split.

    Args:
        split: The split's tensors.

    Returns:
        ``[N, 100]`` features; NaN where a band has no data over a whole span.
    """
    valid = split["valid"]
    series = split["era5"] * valid  # zero where there is no data
    spans = [slice(-span, None) for span in SPANS]
    spans += [slice(-365 - span, -365) for span in LAST_YEAR_SPANS]
    # Mean over the days with data; 0 / 0 gives NaN when a span has none.
    means = [series[:, span].sum(1) / valid[:, span].sum(1) for span in spans]
    angle = 2 * torch.pi * split["timestamps"][:, -1, 0] / 365.25
    columns = [*means, angle.sin()[:, None], angle.cos()[:, None]]
    return torch.cat(columns, 1).numpy()


def fit_and_score(
    entry: eval_data.DirectRslearnTaskEntry,
    x: dict[str, np.ndarray],
    y: dict[str, torch.Tensor],
    strength: float,
) -> dict[str, dict[str, float]]:
    """Fit on train at one regularisation strength and score val and test.

    Args:
        entry: Eval entry.
        x: ``{split: [N, 100]}`` standardised features.
        y: ``{split: [N]}`` labels.
        strength: Ridge penalty.

    Returns:
        ``{"val": metrics, "test": metrics}``.
    """
    scores = {}
    if entry.task_type == "regression":
        model = Ridge(alpha=strength).fit(x["train"], y["train"].numpy())
        for split in ("val", "test"):
            predictions = torch.from_numpy(model.predict(x[split]))
            scores[split] = regression_metrics(predictions, y[split]).metrics
    else:
        model = LogisticRegression(C=1 / strength, max_iter=2000)
        model.fit(x["train"], y["train"].numpy())
        for split in ("val", "test"):
            scores[split] = classification_metrics(
                torch.from_numpy(model.predict(x[split])),
                y[split],
                torch.from_numpy(model.predict_proba(x[split])),
            ).metrics
    return scores


def main() -> None:
    """Fit and score the reference on every eval."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(eval_data.ROOT))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    root = Path(args.root)
    lines = []
    for name, entry in eval_data.tasks().items():
        splits = eval_data.load(name, root)
        scaler = StandardScaler().fit(features(splits["train"]))
        # A missing summary becomes the train mean (0 after standardising).
        x = {s: np.nan_to_num(scaler.transform(features(v))) for s, v in splits.items()}
        y = {s: v["labels"] for s, v in splits.items()}
        key = eval_data.metric(entry)
        runs = {a: fit_and_score(entry, x, y, a) for a in STRENGTHS}
        strength = max(runs, key=lambda a: runs[a]["val"][key])
        lines.append(json.dumps({"task": name, "strength": strength, **runs[strength]}))
        logger.info(
            "%s: %s val %.3f test %.3f at strength %g", name, key,
            runs[strength]["val"][key], runs[strength]["test"][key], strength,
        )  # fmt: skip
    (root / "ridge.jsonl").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
