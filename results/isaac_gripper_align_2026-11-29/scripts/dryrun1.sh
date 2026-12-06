#!/usr/bin/env bash
# 1-seed dry run (scripted arm only, 1 worker): confirms ARMIGO_ISAAC_ALIGN reaches the Isaac bridge.
set -u
cd "E:/digital_twin_armigo/.claude/worktrees/fervent-keller-bb7998"
export PYTHONPATH=src OMP_NUM_THREADS=1
export ARMIGO_ISAAC_ALIGN='{"contact":{"stiffness":30000,"damping":300}}'
PY=E:/digital_twin_armigo/.venv/Scripts/python
$PY scripts/vla/eval_act_grasp.py --out "$1" --seeds 5100001 --split train --cameras drift --localise vote --drift-alarm --replan-interval 50 --prior-source perceived --precision fp32 --workers 1 --student-workers 1 --engine isaac --isaac-physics cpu > "$1.log" 2>&1
