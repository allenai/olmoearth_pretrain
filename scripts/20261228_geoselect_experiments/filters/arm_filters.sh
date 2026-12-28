pip install -q pyarrow scipy h5py hdf5plugin 2>/dev/null
G=/weka/dfive-default/gabrielt/geoselect/olmoearth/joint_pass0/h5py_data_w_missing_timesteps_zstd_3_128_x_4/cdl_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_wri_canopy_height_map
echo "waiting for joint_pass0 h5"
while true; do D=$(ls -d $G/[0-9]* 2>/dev/null | head -1)
  if [ -n "$D" ]; then N=$(basename $D); F=$(ls $D | wc -l); echo "$N $F $(date -u +%T)"; [ "$F" -ge "$N" ] && break; fi
  sleep 300; done
sleep 120; python /tmp/a.py
