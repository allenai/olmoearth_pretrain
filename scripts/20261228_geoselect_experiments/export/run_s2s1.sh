# S2 + S1 export job for one export part (one rslearn dataset root), as run on Beaker.
# CONFIG_BUNDLE_B64 = base64 tar.gz of this folder's configs + geoselect_windows.py + pilot_count.py.
# Maps (Landsat, WorldCover, SRTM, CDL, WorldCereal) and OSM/canopy-height parts ran the same way with their own configs.
set -uo pipefail
pip install -q --break-system-packages pyarrow
ROOT=/weka/dfive-default/gabrielt/geoselect/export/geoselect_tes285k/pass0/p04
mkdir -p $ROOT /tmp/cfg && echo "$CONFIG_BUNDLE_B64" | base64 -d | tar xz -C /tmp/cfg
if [ ! -f $ROOT/windows_created ]; then
  cp /tmp/cfg/config_sentinel2_l2a.json $ROOT/config.json
  python3 /tmp/cfg/geoselect_windows.py --manifest /weka/dfive-default/gabrielt/geoselect/export/export_manifest_tes285k.parquet --pass_idx 0 --part 4 --nparts 19 --ds_path $ROOT || { echo "window creation failed"; exit 1; }
  touch $ROOT/windows_created
fi
C="--root $ROOT --group res_10 --no-use-initial-job --retry-max-attempts 8 --retry-backoff-seconds 60"
for m in sentinel2_l2a sentinel1; do
  cp /tmp/cfg/config_$m.json $ROOT/config.json
  echo "=== $m prepare $(date -u +%T)"
  rslearn dataset prepare $C --workers 32 2>&1 | grep --line-buffered -E "Summary|prepared=|Error \(x|Traceback"
  echo "=== $m materialize $(date -u +%T)"
  rslearn dataset materialize $C --workers 64 --ignore-errors 2>&1 | grep --line-buffered -E "Summary|materialized|Error \(x|Traceback"
  python3 /tmp/cfg/pilot_count.py $ROOT $m
done
echo "=== done $(date -u +%T)"
