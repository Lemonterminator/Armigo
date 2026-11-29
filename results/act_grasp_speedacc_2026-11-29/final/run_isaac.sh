#!/usr/bin/env bash
set -u
cd /e/digital_twin_armigo
export PYTHONPATH=src OMP_NUM_THREADS=1 ARMIGO_CALIB_CACHE=F:/scratch/calib_cache
PY=.venv/Scripts/python; F=F:/scratch/speedacc/final; R=results/act_grasp_speedacc_2026-11-29/final
say() { echo "[final] $* $(date +%T)" | tee -a $F/pipeline.log; }
say "isaac restart $(git rev-parse --short HEAD) (first attempt aborted: bridge handshake hang, isaac-soft_aborted_bridgehang)"
$PY scripts/vla/final_m3.py --seeds final --confirm-final --engine isaac --contact soft --out $F/isaac-soft > $F/isaac-soft.log 2>&1; say "isaac-soft exit $?"
$PY scripts/vla/final_stats.py $F/isaac-soft $R/isaac-soft > /dev/null 2>&1
$PY scripts/vla/final_m3.py --seeds final --confirm-final --engine isaac --contact rigid --out $F/isaac-rigid > $F/isaac-rigid.log 2>&1; say "isaac-rigid exit $?"
$PY scripts/vla/final_stats.py $F/isaac-rigid $R/isaac-rigid > /dev/null 2>&1
say ALLDONE
