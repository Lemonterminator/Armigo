#!/usr/bin/env bash
# Dev confirmation 9710001-9710200 (results/act_grasp_speedacc_2026-11-29/confirm/PREREG.md)
set -u
cd /e/digital_twin_armigo
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=.venv/Scripts/python
OUT=F:/scratch/speedacc/confirm200
mkdir -p $OUT/logs
C="--seed0 9710001 --n 200 --out $OUT --open-scale 0.80 --executor public --wrist-segmenter silhouette"
echo "[$(date +%T)] start $(git rev-parse --short HEAD)" >> $OUT/logs/commands.txt
$PY scripts/vla/m2a_perturb.py $C --arms open,w2a --workers 6 > $OUT/logs/script.log 2>&1 &
( $PY scripts/vla/m2a_perturb.py $C --arms live --student-workers 8 > $OUT/logs/act.log 2>&1
  $PY scripts/vla/m2a_perturb.py $C --arms frozen_approach --conditions shift --student-workers 8 > $OUT/logs/act_fa.log 2>&1 )
wait
echo "[$(date +%T)] ALLDONE" >> $OUT/logs/commands.txt
