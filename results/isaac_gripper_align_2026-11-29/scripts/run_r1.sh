#!/usr/bin/env bash
# usage: run_r1.sh OUT SEEDS [ALIGN_JSON]   (r1 it60 ACT arm, Isaac CPU PhysX, G0 drift protocol)
set -u
cd "E:/digital_twin_armigo/.claude/worktrees/fervent-keller-bb7998"
export PYTHONPATH=src OMP_NUM_THREADS=1
[ -n "${3:-}" ] && export ARMIGO_ISAAC_ALIGN="$3"
PY=E:/digital_twin_armigo/.venv/Scripts/python
mkdir -p "$1"
echo "start $(date +%T) align=${ARMIGO_ISAAC_ALIGN:-none}" | tee "$1/start.txt"
$PY scripts/vla/eval_act_grasp.py --out "$1" --seeds "$2" --split train --cameras drift --localise vote --drift-alarm --replan-interval 50 --prior-source perceived --precision fp32 --workers 6 --student-workers 6 --engine isaac --isaac-physics cpu --ckpt F:/scratch/grpo/r1/iter-0060 --skip-scripted > "$1/r1.log" 2>&1
echo "done $(date +%T)" | tee -a "$1/start.txt"
