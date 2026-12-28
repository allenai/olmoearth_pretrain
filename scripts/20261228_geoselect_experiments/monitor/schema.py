import glob

import pandas as pd

G = "/weka/dfive-default/gabrielt/geoselect"
fs = (
    [
        f"{G}/global/export_manifest_geoselect.parquet",
        f"{G}/export/export_manifest_extra.parquet",
        f"{G}/export/export_manifest_joint285k.parquet",
        f"{G}/export/export_manifest_tes285k.parquet",
        f"{G}/global/geoselect_windows.parquet",
        f"{G}/tessera_select/tessera_b284684/geoselect_windows.parquet",
        f"{G}/tessera_select/joint_b284684/geoselect_windows.parquet",
    ]
    + sorted(glob.glob(f"{G}/export/*manifest*.parquet"))
    + sorted(glob.glob(f"{G}/global/*manifest*.parquet"))
)
for f in dict.fromkeys(fs):
    try:
        d = pd.read_parquet(f)
        print("==", f, len(d))
        print(d.head(3).to_string())
        if "pass" in d:
            print(d["pass"].value_counts().sort_index().to_dict())
    except Exception as e:
        print("ERR", f, e)
