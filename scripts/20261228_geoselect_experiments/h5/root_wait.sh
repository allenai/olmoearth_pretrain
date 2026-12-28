set -uo pipefail
pip install -q "ai2-olmoearth-core==0" 2>/dev/null; pip install -q "ai2-olmo-core==2.6.0" albumentations cartopy class-registry gcsfs h5py hdf5plugin matplotlib pandas psutil rasterio shapely torchvision universal-pathlib wandb "rslearn==0.1.19" scikit-image
export PYTHONPATH=/code; cd /code
X=/weka/dfive-default/gabrielt/geoselect/export
S=$X/$SUB; M=$X/maps/$SUB; C=$X/osmchm/$SUB
mkdir -p $O $O/_done
if [ "${WAIT_S1:-0}" = "1" ]; then
  echo "waiting for S1 writing to finish in $S"
  prev=-1
  while true; do
    n=$(python -c "import os,glob;w=glob.glob('$S/windows/res_10/*');print(sum(os.path.exists(x+'/layers/sentinel1_mo06/completed') for x in w), len(w))")
    c=${n% *}; t=${n#* }; echo "S1 $c / $t $(date -u +%T)"
    if [ "$c" = "$prev" ] && [ "$c" -ge $((t*8/10)) ]; then break; fi
    prev=$c; sleep 1800
  done
fi
conv() { echo "CONVERT $1 $(date -u +%T)"; python -m olmoearth_pretrain.dataset_creation.rslearn_to_olmoearth.$1 --ds_path $2 --olmoearth_path $O --workers 32 2>&1 | grep -E "Error|error|Traceback" | tail -3; }
conv sentinel2_l2a $S; conv sentinel1 $S
for m in landsat worldcover srtm cdl worldcereal; do conv $m $M; done
for m in openstreetmap wri_canopy_height_map; do conv $m $C; done
touch $O/_done/$(echo $SUB | tr / _); echo "ROOT_DONE $(date -u +%T)"
