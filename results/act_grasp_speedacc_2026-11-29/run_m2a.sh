#!/usr/bin/env bash
# M2a full run (2026-11-29): 60 fresh layouts 9700001-9700060 x {static, bias, shift} x six arms, then the ACT arms
# again with near-table replan 10. Open arm = M0's fastest qualified open-loop script (approach scale 0.80).
set -u
cd /e/digital_twin_armigo
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=.venv/Scripts/python
OUT=F:/scratch/speedacc/m2a60
mkdir -p $OUT/logs
C="--seed0 9700001 --n 60 --out $OUT --open-scale 0.80 --executor public --workers 8 --student-workers 8"
echo "[$(date +%T)] start" >> $OUT/logs/commands.txt
$PY scripts/vla/m2a_perturb.py $C --arms open,w2s,w2a > $OUT/logs/script.log 2>&1 &
$PY scripts/vla/m2a_perturb.py $C --arms live,frozen,frozen_approach > $OUT/logs/act.log 2>&1
wait
echo "[$(date +%T)] phase1 done" >> $OUT/logs/commands.txt
$PY scripts/vla/m2a_perturb.py $C --arms live,frozen_approach --near-replan 10 --student-workers 12 > $OUT/logs/act_nr10.log 2>&1
echo "[$(date +%T)] ALLDONE" >> $OUT/logs/commands.txt
