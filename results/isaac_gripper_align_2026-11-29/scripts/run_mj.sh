#!/usr/bin/env bash
set -u
cd "E:/digital_twin_armigo/.claude/worktrees/fervent-keller-bb7998"
export PYTHONPATH=src OMP_NUM_THREADS=1
PY=E:/digital_twin_armigo/.venv/Scripts/python
SEEDS=$($PY -c "import json;print(','.join(map(str,json.load(open('results/isaac_gripper_align_2026-11-29/seedset.json'))['seeds'])))")
OUT=F:/scratch/isaac-align/script-mujoco
mkdir -p $OUT
echo "start $(date +%T)" | tee $OUT/start.txt
$PY scripts/vla/eval_act_grasp.py --out $OUT --seeds "$SEEDS" --split train --cameras drift --localise vote --drift-alarm --replan-interval 50 --prior-source perceived --precision fp32 --workers 4 --engine mujoco > $OUT/scripted.log 2>&1
echo "done $(date +%T)" | tee -a $OUT/start.txt
