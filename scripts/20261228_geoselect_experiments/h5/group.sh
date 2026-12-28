set -uo pipefail
pip install -q "ai2-olmo-core==2.6.0" albumentations cartopy class-registry gcsfs h5py hdf5plugin matplotlib pandas psutil rasterio shapely torchvision universal-pathlib wandb "rslearn==0.1.19" scikit-image
export PYTHONPATH=/code; cd /code
echo "waiting for $NROOTS roots in $O/_done"
until [ "$(ls $O/_done 2>/dev/null | wc -l)" -ge "$NROOTS" ]; do sleep 60; done
echo "META $(date -u +%T)"
for m in landsat sentinel1 sentinel2_l2a; do python -m olmoearth_pretrain.dataset_creation.make_meta_summary --olmoearth_path $O --modality $m --time_span year 2>&1 | grep -E "Error|Traceback" | tail -2; done
for m in cdl openstreetmap srtm worldcereal worldcover wri_canopy_height_map; do python -m olmoearth_pretrain.dataset_creation.make_meta_summary --olmoearth_path $O --modality $m 2>&1 | grep -E "Error|Traceback" | tail -2; done
echo "RASTERIZE $(date -u +%T)"
python -m olmoearth_pretrain.dataset_creation.rslearn_to_olmoearth.rasterize_openstreetmap --olmoearth_path $O 2>&1 | grep -E "Error|Traceback" | tail -3
python -m olmoearth_pretrain.dataset_creation.make_meta_summary --olmoearth_path $O --modality openstreetmap_raster 2>&1 | grep -E "Error|Traceback" | tail -2
echo "H5 $(date -u +%T)"
python -m olmoearth_pretrain.internal.run_h5_conversion --tile_path=$O --supported_modality_names='[cdl,landsat,openstreetmap_raster,sentinel1,sentinel2_l2a,srtm,worldcereal,worldcover,wri_canopy_height_map]' --compression=zstd --compression_opts=3 --tile_size=128 2>&1 | grep -E "Error|Traceback|finished" | tail -3
H=$(dirname $(find $O -maxdepth 4 -name sample_metadata.csv | head -1)); echo "H5DIR $H"
python -c "import pandas as pd;d=pd.read_csv('$H/sample_metadata.csv');print('SAMPLES',len(d));print(d.drop(columns=['sample_index']).astype(bool).mean().round(3).to_dict())"
echo "GROUP_DONE $(date -u +%T)"
