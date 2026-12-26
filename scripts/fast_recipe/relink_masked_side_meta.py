#!/usr/bin/env python3
"""Relink masked side layers' ``meta.json`` to their distance layer's current build.

Code review round 2, N2. ``build_eval_distance.py mask-side`` records the distance
build a masked side layer came from (``meta["eval_mask"]["distances"]["build_id"]``).
The ``datasets/<set>_osmlu_dm`` layers were masked from the ce2750d5c distances; the
``<set>_evaldist`` directories were then rebuilt (eval windows v2) under new build ids,
so the recorded link no longer resolves. Descals' windows and the distance code did not
change, so the masks should still be exactly those of the current distances.

For each directory this script checks that, and only then relinks:

* the masked-from layer (``meta["masked_from"]``) still has the recorded ``build_id``,
  and the distance layer the masked layer's ``parent_build_id`` and ``num_rows``;
* ``valid.npy`` equals the masked-from layer's ``valid.npy`` and not near, with near
  from the current distances by ``build_eval_distance.near_rows`` (the train side's
  rule), and the recorded counts (``removed``, ``valid_after``) match.

Relinking rewrites only ``meta.json`` (atomically): the current distance ``build_id``
and a ``relinked`` record (the old id, time, commit). No array is touched, and the
masked layer keeps its own ``build_id``. Without ``--write`` it only reports. A
directory that fails a check is left alone (rebuild it with ``mask-side``).

    relink_masked_side_meta.py DIR [DIR ...] [--write]

e.g. ``datasets/fr_c32_osmlu_dm datasets/fr_c64_osmlu_dm datasets/fr_c32x2_osmlu_dm``
(fast-recipe folder).
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from build_common import git_commit, save_json  # noqa: E402
from build_eval_distance import near_rows  # noqa: E402


def read_json(path: str) -> dict[str, Any]:
    """A JSON file."""
    with open(path) as f:
        out: dict[str, Any] = json.load(f)
    return out


def relinked_meta(masked_dir: str) -> tuple[dict[str, Any], str | None]:
    """The masked layer's checked ``meta.json``, relinked; and the old id (None: current).

    Raises ``ValueError`` when a check fails.
    """
    meta = read_json(os.path.join(masked_dir, "meta.json"))
    mask = meta["eval_mask"]
    dist_dir = mask["distances"]["dir"]
    dmeta = read_json(os.path.join(dist_dir, "meta.json"))
    side_dir = meta["masked_from"]["dir"]
    smeta = read_json(os.path.join(side_dir, "meta.json"))
    if smeta.get("build_id") != meta["masked_from"].get("build_id"):
        raise ValueError(
            f"{masked_dir}: masked from {side_dir} build {meta['masked_from'].get('build_id')}, "
            f"which is now {smeta.get('build_id')}"
        )
    for key in ("parent_build_id", "num_rows"):
        if dmeta.get(key) != meta.get(key):
            raise ValueError(
                f"{masked_dir} and {dist_dir} differ in {key}: {meta.get(key)} vs "
                f"{dmeta.get(key)}"
            )
    near, _ = near_rows(dist_dir, list(mask["evals"]), float(mask["km"]))
    source_valid = np.load(os.path.join(side_dir, "valid.npy"))
    valid = np.load(os.path.join(masked_dir, "valid.npy"))
    want = source_valid & ~near
    if valid.shape != want.shape or not np.array_equal(valid, want):
        raise ValueError(
            f"{masked_dir}/valid.npy differs from the mask of the current distances in "
            f"{int((valid != want).sum()) if valid.shape == want.shape else 'shape'} rows"
        )
    counts = mask["counts"]
    got = {"removed": int((source_valid & near).sum()), "valid_after": int(want.sum())}
    if {key: counts.get(key) for key in got} != got:
        raise ValueError(f"{masked_dir}: recorded counts {counts}, current {got}")
    old = mask["distances"].get("build_id")
    if old == dmeta["build_id"]:
        return meta, None
    out = copy.deepcopy(meta)
    out["eval_mask"]["distances"]["build_id"] = dmeta["build_id"]
    out["eval_mask"]["distances"]["relinked"] = {
        "from_build_id": old,
        "check": "valid.npy == masked_from valid.npy & ~near (the current distances), "
        "counts equal; arrays unchanged",
        "git_commit": git_commit(),
        "utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    return out, old


def main() -> int:
    """Command line; exit 1 if any directory fails a check."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dirs", nargs="+", help="masked side-layer directories")
    parser.add_argument("--write", action="store_true", help="rewrite meta.json")
    args = parser.parse_args()
    failed = 0
    for masked_dir in args.dirs:
        try:
            meta, old = relinked_meta(masked_dir)
        except (ValueError, KeyError, OSError) as exc:
            print(f"{masked_dir}: NOT relinked: {exc!r}", flush=True)
            failed += 1
            continue
        new = meta["eval_mask"]["distances"]["build_id"]
        if old is None:
            print(f"{masked_dir}: checked, already linked to {new}", flush=True)
        elif args.write:
            save_json(os.path.join(masked_dir, "meta.json"), meta)
            print(f"{masked_dir}: checked, relinked {old} -> {new}", flush=True)
        else:
            print(f"{masked_dir}: checked, would relink {old} -> {new} (--write)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
