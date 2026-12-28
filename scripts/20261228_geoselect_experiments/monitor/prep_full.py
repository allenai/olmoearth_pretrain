import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

E = "/weka/dfive-default/gabrielt/geoselect/export"
now = time.time()
roots = sorted(
    glob.glob(f"{E}/geoselect_joint285k/pass*/p*")
    + glob.glob(f"{E}/geoselect_tes285k/pass*/p*")
)


def one(w):
    p = f"{w}/items.json"
    try:
        st = os.stat(p)
        names = str(json.load(open(p)))
        return (
            now - st.st_mtime,
            "sentinel2_l2a_mo06" in names,
            "sentinel1_mo06" in names,
            os.path.exists(f"{w}/layers/sentinel2_l2a_mo06/completed"),
            os.path.exists(f"{w}/layers/sentinel1_mo06/completed"),
        )
    except FileNotFoundError:
        return None
    except Exception:
        return (-1, False, False, False, False)


for r in roots:
    wd = f"{r}/windows/res_10"
    if not os.path.isdir(wd):
        continue
    ws = [f"{wd}/{w}" for w in os.listdir(wd)]
    with ThreadPoolExecutor(64) as ex:
        a = list(ex.map(one, ws))
    h = [x for x in a if x]
    print(
        f"ROOT {r.replace(E + '/', '')} n={len(ws)} s2_prep={sum(x[1] for x in h)} s1_prep={sum(x[2] for x in h)} s2_mat={sum(x[3] for x in h)} s1_mat={sum(x[4] for x in h)} touched_1h={sum(1 for x in h if 0 <= x[0] < 3600)}",
        flush=True,
    )
