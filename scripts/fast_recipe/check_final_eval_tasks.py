"""Check a module's final-eval tasks against the reference's, field by field.

    python scripts/fast_recipe/check_final_eval_tasks.py [MODULE_PATH] [--ref final_stack10b]
                                                         [--snapshot PATH] [--save-snapshot PATH]

Builds ``build_trainer_config(common)`` of MODULE_PATH (default
scripts/fast_recipe/base_final_evals.py) the way checkpoint_sweep_evals.py does, takes its
downstream_evaluator tasks, and compares every field of each of the 32 configs in
eval_bins.FINAL_TASKS with the task configs logged by the reference's final-eval runs
(W&B josiahs_v1_3_full_validation, group final_evals, ``<ref>_p0..p5``), or with a JSON
snapshot of them. Exit 1 on any difference. Needs WANDB_API_KEY unless --snapshot.
"""

import argparse
import dataclasses
import enum
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_bins import FINAL_TASKS  # noqa: E402

from olmoearth_pretrain.internal.all_evals import load_user_module  # noqa: E402


def _jsonable(v):
    """A task-config value the way the W&B config stores it."""
    if isinstance(v, enum.Enum):
        return v.name  # olmo-core's config dict stores enums by name
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        d = {f.name: _jsonable(getattr(v, f.name)) for f in dataclasses.fields(v)}
        d["_CLASS_"] = f"{type(v).__module__}.{type(v).__qualname__}"
        return d
    if isinstance(v, list | tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    return v


def reference_tasks(ref: str, project: str) -> dict:
    """{task name: logged task config} from the reference's final-eval runs."""
    import wandb

    api = wandb.Api(timeout=180)
    out = {}
    for r in api.runs(f"eai-ai2/{project}", filters={"group": "final_evals"}):
        if r.state == "finished" and r.name.startswith(f"{ref}_p"):
            cfg = api.run("/".join(r.path)).config
            out.update(cfg["trainer"]["callbacks"]["downstream_evaluator"]["tasks"])
    return out


def module_tasks(module_path: str) -> dict:
    """The downstream_evaluator tasks of module_path's trainer config."""
    from olmoearth_pretrain.internal.common import (
        build_common_components as default_common,
    )

    mod = load_user_module(module_path)
    build_common = getattr(mod, "build_common_components", default_common)
    common = build_common(
        module_path, "dry_run_evaluate", "check_tasks", "ai2/jupiter", []
    )
    return dict(
        mod.build_trainer_config(common).callbacks["downstream_evaluator"].tasks
    )


def _same(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        keys = (set(a) | set(b)) - {"_CLASS_"}
        return all(_same(a.get(k), b.get(k)) for k in keys)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    # The W&B config drops fields that postdate the run (logged as None).
    return a == b


def main() -> int:
    """Compare and report."""
    p = argparse.ArgumentParser()
    p.add_argument(
        "module", nargs="?", default="scripts/fast_recipe/base_final_evals.py"
    )
    p.add_argument("--ref", default="final_stack10b")
    p.add_argument("--project", default="josiahs_v1_3_full_validation")
    p.add_argument("--snapshot", help="JSON of the reference task configs (skip W&B)")
    p.add_argument("--save-snapshot", help="write the W&B reference task configs here")
    a = p.parse_args()

    if a.snapshot:
        ref = json.load(open(a.snapshot))
    else:
        ref = reference_tasks(a.ref, a.project)
        if a.save_snapshot:
            json.dump(ref, open(a.save_snapshot, "w"), indent=1, sort_keys=True)
    tasks = module_tasks(a.module)

    bad = 0
    for name in FINAL_TASKS:
        if name not in tasks:
            print(f"MISSING in module: {name}")
            bad += 1
            continue
        if name not in ref:
            print(f"MISSING in reference: {name}")
            bad += 1
            continue
        mine = {
            f.name: _jsonable(getattr(tasks[name], f.name))
            for f in dataclasses.fields(tasks[name])
        }
        theirs = ref[name]
        for field in sorted((set(mine) | set(theirs)) - {"_CLASS_"}):
            m, t = mine.get(field), theirs.get(field)
            if field == "input_modalities" and m is not None and t is not None:
                # DownstreamEvaluatorCallbackConfig.build sorts them in place.
                m, t = sorted(m), sorted(t)
            if field not in theirs and m in (None, False, 0, [], {}):
                continue  # field added after the reference ran, at its no-op default
            if not _same(m, t):
                print(f"DIFF {name}.{field}: module={m!r} reference={t!r}")
                bad += 1
    extra = sorted(set(tasks) - set(FINAL_TASKS))
    print(
        f"{a.module}: {len(tasks)} tasks ({len(extra)} beyond the 32); "
        f"32 compared with {a.snapshot or a.ref}: {bad} differences"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
