set -uo pipefail
pip install -q "ai2-olmo-core==2.6.0" albumentations cartopy class-registry gcsfs h5py hdf5plugin matplotlib pandas psutil rasterio shapely torchvision universal-pathlib wandb "rslearn==0.1.19" scikit-image
export PYTHONPATH=/code; cd /code
WORK=$O/_h5work; mkdir -p $WORK
until [ "$(ls $O/_done 2>/dev/null | wc -l)" -ge "$NROOTS" ]; do sleep 60; done
if [ "$SHARD" -eq 0 ]; then
  echo "META $(date -u +%T)"
  for m in landsat sentinel1 sentinel2_l2a; do python -m olmoearth_pretrain.dataset_creation.make_meta_summary --olmoearth_path $O --modality $m --time_span year 2>&1 | grep -E "Error|Traceback" | tail -2; done
  for m in cdl openstreetmap srtm worldcereal worldcover wri_canopy_height_map; do python -m olmoearth_pretrain.dataset_creation.make_meta_summary --olmoearth_path $O --modality $m 2>&1 | grep -E "Error|Traceback" | tail -2; done
  echo "RASTERIZE $(date -u +%T)"
  python -m olmoearth_pretrain.dataset_creation.rslearn_to_olmoearth.rasterize_openstreetmap --olmoearth_path $O 2>&1 | grep -E "Error|Traceback" | tail -3
  touch $WORK/tiles_ready
fi
until [ -f $WORK/tiles_ready ]; do sleep 30; done
run() { python -m olmoearth_pretrain.internal.run_h5_conversion --tile_path=$O --supported_modality_names='[cdl,landsat,openstreetmap_raster,sentinel1,sentinel2_l2a,srtm,worldcereal,worldcover,wri_canopy_height_map]' --compression=zstd --compression_opts=3 --tile_size=128 --num_shards=8 --shard_index=$SHARD --work_dir=$WORK --stage=$1 2>&1 | grep -E "Error|Traceback|finished" | tail -3; }
echo "process start $(date -u +%T)"; run process; echo "process done $(date -u +%T)"
if [ "$SHARD" -eq 0 ]; then
  for i in $(seq 0 7); do until [ -f $WORK/processed_${i}_of_8.pkl ]; do sleep 30; done; done
  echo "prepare start $(date -u +%T)"; run prepare; echo "prepare done $(date -u +%T)"
fi
until [ -f $WORK/filtered_samples.pkl ]; do sleep 30; done
echo "write start $(date -u +%T)"; run write; echo "SHARD_DONE $(date -u +%T)"
if [ "$SHARD" -eq 0 ]; then
  H=$(dirname $(find $O -maxdepth 4 -name sample_metadata.csv | head -1)); echo "H5DIR $H"
fi
