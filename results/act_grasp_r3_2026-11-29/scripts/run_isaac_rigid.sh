#!/bin/bash
# Held-out Isaac (CPU PhysX, default rigid contact) eval of r3 iter-0060. Evaluation only; same flags as the r1/r2/B Isaac 400 run, 6 workers.
set -u
cd /e/digital_twin_armigo/.claude/worktrees/graphify-mlflow-setup-8901a7
export PYTHONPATH=src OMP_NUM_THREADS=1
PY=/e/digital_twin_armigo/.venv/Scripts/python.exe
R=F:/scratch/r3/isaac-rigid
FLAGS="--split train --cameras drift --localise vote --drift-alarm --replan-interval 50 --prior-source perceived --precision fp32 --workers 6 --student-workers 6 --engine isaac --isaac-physics cpu --skip-scripted --ckpt F:/scratch/r3/run/iter-0060"
echo "[isaac] g0 $(date +%T)"
$PY scripts/vla/eval_act_grasp.py --out $R/g0 --seed0 5100001 --n 200 $FLAGS > $R/g0/r3.log 2>&1 || echo "FAILED g0"
echo "[isaac] det200 $(date +%T)"
$PY scripts/vla/eval_act_grasp.py --out $R/det200 --seed0 7100001 --n 200 $FLAGS > $R/det200/r3.log 2>&1 || echo "FAILED det200"
echo "[isaac] done $(date +%T)"
