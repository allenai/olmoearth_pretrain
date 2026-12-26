#!/bin/bash
# A3a TROPICS-PALM data build (CPU only): OSM classes, labels (pass 1), row selection,
# the 32 px compact set and its side layers. Runs in gantry's checkout of
# josiah/fr-tropics (repo root as cwd, the gantry uv env as `python`), every step
# resumable: a finished step's output is kept and skipped on a rerun.
#
# Env: TROPICS_PROCS (worker processes, default 20: a 1-GPU jupiter slot has 22 CPUs;
#      nproc can report the host's CPUs, not the container's),
#      TROPICS_WORK (default datasets/tropics_work), TROPICS_OUT (default datasets).
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1
FAST=/weka/dfive-default/josiah/fast_recipe
WORK=${TROPICS_WORK:-$FAST/datasets/tropics_work}
OUT=${TROPICS_OUT:-$FAST/datasets}
PROCS=${TROPICS_PROCS:-20}
export TROPICS_GIT_COMMIT=$(git rev-parse HEAD)
B=scripts/fast_recipe/build_tropics.py
step() { echo "== $(date -u +%FT%TZ) $*"; }
step "commit $TROPICS_GIT_COMMIT, $PROCS processes, work $WORK"

# 1. Candidates (footprints, countries, eval distances, masks).
[ -f "$WORK/candidates.npz" ] || python $B candidates --work "$WORK"

# 2. OSM classes (osmium in a throwaway env).
if [ ! -f "$WORK/osm_index.npy" ]; then
  step "osm env"
  uv venv -q -p 3.12 /tmp/osmenv
  uv pip install -q --python /tmp/osmenv/bin/python osmium==4.4.0 shapely==2.2.0 \
    rasterio==1.5.2 pyproj numpy h5py hdf5plugin
  POOLS=$(python -c "import sys, json; sys.path.insert(0, 'scripts/fast_recipe'); \
import build_tropics as bt; print(json.dumps({str(v['id']): v['path'] for v in bt.POOLS.values() \
if v['kind'] == 'grid4'}))")
  step "osm"
  /tmp/osmenv/bin/python scripts/fast_recipe/build_tropics_osm.py --work "$WORK" \
    --procs "$PROCS" --align-per-tile 30 --align-tiles 60 --pool-paths "$POOLS"
fi

# 3. Labels on every candidate's grid and its best 32 px windows.
step "labels"
[ -f "$WORK/pass1.npz" ] || python $B labels --work "$WORK" --procs "$PROCS"

# 4. Rows: palm and tree-crop windows, negatives up to half as many, IDN <= 25k.
step "select"
[ -f "$WORK/plan32.npz" ] || python $B select --work "$WORK" --target 60000 \
  --cap IDN=25000 --neg-ratio 0.5

# 5. The compact set (one read per row from its pool; raw open_set band kept).
step "build_compact_crops"
python -m olmoearth_pretrain.dataset.build_compact_crops \
  --source "$(python -c "import sys; sys.path.insert(0, 'scripts/fast_recipe'); \
import build_tropics as bt; print(bt.POOLS['osm705']['path'])")" \
  --plan-file "$WORK/plan32.npz" --out "$OUT/fr_tp32" --crop-px 32 --tile-px 128 \
  --raw-side open_set --workers "$PROCS" --chunk-rows 64 --git-commit "$TROPICS_GIT_COMMIT"

# 6. Side layer, eval-distance row layer, the auditor's row list.
step "layers"
[ -f "$OUT/fr_tp32_tropics/meta.json" ] || python $B layers --work "$WORK" \
  --set "$OUT/fr_tp32:$OUT/fr_tp32_tropics" --evaldist "$OUT/fr_tp32_evaldist" \
  --rows-geo "$FAST/research/tropics_build/rows_geo.npz"

# 7. Loader checks.
step "check"
python $B check --work "$WORK" --set "$OUT/fr_tp32:$OUT/fr_tp32_tropics" \
  --evaldist "$OUT/fr_tp32_evaldist"
step "done"
