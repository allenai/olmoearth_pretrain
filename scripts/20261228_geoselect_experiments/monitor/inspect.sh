D=/weka/dfive-default/gabrielt/geoselect/olmoearth/tes_pass0/h5py_data_w_missing_timesteps_zstd_3_128_x_4/cdl_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_wri_canopy_height_map
ls -la $D; for d in $D/*/; do echo "$d files=$(ls $d | wc -l)"; ls $d | head -3; wc -l $d/sample_metadata.csv 2>/dev/null; done
G=/weka/dfive-default/gabrielt/geoselect/olmoearth/g285k/h5py_data_w_missing_timesteps_zstd_3_128_x_4/cdl_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_wri_canopy_height_map
ls -la $G
