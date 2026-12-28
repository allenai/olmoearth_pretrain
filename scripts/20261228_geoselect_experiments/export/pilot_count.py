"""Count completed layers for the layers in the dataset's current config.json."""

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from rslearn.dataset import Dataset
from upath import UPath

ds = Dataset(UPath(sys.argv[1]))
tag = sys.argv[2]
windows = ds.load_windows(groups=["res_10"])
layers = list(ds.layers)


def done(w):
    return [ln for ln in layers if w.is_layer_completed(ln)]


c = Counter()
full = 0
with ThreadPoolExecutor(32) as ex:
    for d in ex.map(done, windows):
        c.update(d)
        full += len(d) == len(layers)
n = len(windows)
print(
    f"COUNT {tag}: {n} windows; all {len(layers)} layers complete on {full} ({full / max(n, 1):.1%}); "
    f"layer-windows {sum(c.values())}/{n * len(layers)}; least complete "
    f"{sorted((c[ln], ln) for ln in layers)[:3]}",
    flush=True,
)
