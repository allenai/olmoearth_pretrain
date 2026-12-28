import json
import re

import pandas as pd
import wandb

api = wandb.Api(timeout=600)
rows = []
for p in ["20260811_aef_trials_w3", "20260807_perceiver_updated_evals"]:
    for r in api.runs(f"eai-ai2/{p}", filters={"display_name": {"$regex": "^gsx_"}}):
        m = re.match(r"gsx_(\w+?)_ps(\d)_d128", r.name)
        arm, ps = m.group(1), int(m.group(2))
        s = r.summary._json_dict
        s = json.loads(s) if isinstance(s, str) else s
        for k, v in s.items():
            if (
                not isinstance(v, (int, float))
                or not k.startswith("eval/")
                or k.startswith("eval/test/")
            ):
                continue
            t = k[5:]
            if "aeftrial" in t:
                ds = t.split("_year_aligned")[0]
                probe = t.rsplit("_", 1)[1]
                rows.append((arm, ps, ds, probe, v))
            elif t.startswith("pastis"):
                rows.append((arm, ps, "pastis", "lp", v))
df = pd.DataFrame(rows, columns=["arm", "ps", "ds", "probe", "v"])
knn = df[df.probe.isin(["knn5", "knn20"])].groupby(["arm", "ps", "ds"]).v.max()
ridge = df[df.probe == "ridge"].groupby(["arm", "ps", "ds"]).v.max()
past = df[df.ds == "pastis"].groupby(["arm", "ps"]).v.max()
arms = ["ctrl1", "ctrl2", "qrall", "gs285k", "gstile"]
for name, ser in [("AEF kNN (best of k=5/20)", knn), ("AEF ridge", ridge)]:
    t = ser.unstack("arm")[arms]
    ref = t[["ctrl1", "ctrl2"]].mean(1)
    print("==", name)
    for ps in [1, 2]:
        x = t.xs(ps, level="ps")
        r = ref.xs(ps, level="ps")
        print(
            f" ps{ps} mean:",
            {a: round(100 * x[a].mean(), 2) for a in arms},
            "| vs full:",
            {
                a: f"{100 * (x[a] - r).mean():+.2f} ({int(((x[a] - r) > 0).sum())}/{len(x)})"
                for a in ["qrall", "gs285k", "gstile"]
            },
        )
    print(
        (100 * (t[["gs285k", "gstile"]].sub(ref, axis=0)))
        .xs(1, level="ps")
        .round(2)
        .to_string()
    )
p = past.unstack("arm")[arms]
print("== PASTIS LP best val:")
print((100 * p).round(2).to_string())
