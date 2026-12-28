import json
import re

import pandas as pd
import wandb

api = wandb.Api(timeout=600)
ARMS = ["ctrl_s1", "ctrl_s2", "Qr_all", "GS285k", "GS285k_tiles"]
rows = []
for p in [
    "20261006_rc_pix512_d768_knn_lp_evals_withhead",
    "20261007_rc_pix512_d768_knn_lp_evals_nohead",
]:
    for r in api.runs(
        f"eai-ai2/{p}",
        filters={
            "display_name": {
                "$regex": "^v1_3_s2_(ctrl_s1|ctrl_s2|sub_Qr_all|global_GS285k|global_GS285k_tiles)_d768"
            }
        },
    ):
        m = re.match(r"v1_3_s2_(?:sub_|global_)?(.+?)_d768_step667200_(.+)", r.name)
        if not m or m.group(1) not in ARMS:
            continue
        s = r.summary._json_dict
        s = json.loads(s) if isinstance(s, str) else s
        for k, v in s.items():
            if (
                k.startswith("eval/")
                and not k.startswith("eval/test/")
                and isinstance(v, (int, float))
            ):
                rows.append((m.group(1), k[5:], v))
df = pd.DataFrame(rows, columns=["arm", "task", "val"])
best = df.groupby(["arm", "task"]).val.max().unstack(0)
best.to_csv("best_val.csv")
print("tasks per arm:", best.notna().sum().to_dict())
ref = best[["ctrl_s1", "ctrl_s2"]].mean(1)
for a in ARMS:
    k = best[a].notna() & ref.notna()
    d = 100 * (best[a] - ref)[k]
    print(f"{a:13s} vs full mean {d.mean():+.2f}  wins {(d > 0).sum()}/{k.sum()}")
for a, b in [
    ("GS285k_tiles", "GS285k"),
    ("GS285k_tiles", "ctrl_s1"),
    ("GS285k_tiles", "ctrl_s2"),
]:
    k = best[a].notna() & best[b].notna()
    d = 100 * (best[a] - best[b])[k]
    print(f"{a}-{b}: {d.mean():+.2f} wins {(d > 0).sum()}/{k.sum()}")
print(
    pd.DataFrame(
        {
            "GS285k": 100 * (best.GS285k - ref),
            "GS285k_tiles": 100 * (best.GS285k_tiles - ref),
        }
    )
    .round(2)
    .sort_values("GS285k_tiles")
    .to_string()
)
