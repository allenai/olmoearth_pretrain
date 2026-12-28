import pandas as pd
import wandb

api = wandb.Api(timeout=600)
P = "eai-ai2/20260921_perceiver_shapes"


def pull(n):
    rs = list(api.runs(P, filters={"display_name": n}))
    if not rs:
        return pd.Series(dtype=float)
    rows = []
    for h in rs[0].scan_history(page_size=200):
        st = h.get("checkpoint_step")
        for k, v in h.items():
            if (
                k.startswith("eval/")
                and k.endswith("proj128")
                and isinstance(v, (int, float))
                and st is not None
            ):
                rows.append((int(st), k[5:], float(v)))
    return (
        pd.DataFrame(rows, columns=["step", "task", "v"])
        .groupby(["step", "task"])
        .v.last()
    )


names = {
    "ctrl_s1": "v1_3_s2_ctrl_s1",
    "ctrl_s2": "v1_3_s2_ctrl_s2",
    "GS285k_tiles": "v1_3_s2_global_GS285k_tiles",
    "joint": "v1_3_s2_global_joint",
    "tes": "v1_3_s2_global_tes",
    "tes_oe": "v1_3_s2_global_tes_oe",
    "tes_oe_2x": "v1_3_s2_global_tes_oe_2x",
}
D = {k: pull(v + "_loop_evals") for k, v in names.items()}
full = pd.concat([D["ctrl_s1"].rename("a"), D["ctrl_s2"].rename("b")], axis=1).mean(
    axis=1
)
for n in ["GS285k_tiles", "joint", "tes", "tes_oe", "tes_oe_2x"]:
    x = pd.concat([D[n].rename("a"), full.rename("f")], axis=1).dropna()
    print(
        n,
        {
            f"{s // 1000}k": f"{100 * (g.a - g.f).mean():+.2f} ({int((g.a > g.f).sum())}/{len(g)})"
            for s, g in x.groupby(level=0)
        },
    )
