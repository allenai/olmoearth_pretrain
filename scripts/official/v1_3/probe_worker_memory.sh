#!/bin/bash
# Runs the three probe variants at once; see probe_worker_memory.py.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
cd "$(dirname "$0")"
PY=../../../.venv/bin/python
$PY probe_worker_memory.py plain 1 &
MALLOC_ARENA_MAX=2 $PY probe_worker_memory.py arena2 2 &
$PY probe_worker_memory.py trace 3 &
wait
