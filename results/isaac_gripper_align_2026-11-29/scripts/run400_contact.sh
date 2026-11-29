#!/usr/bin/env bash
# usage: run400_contact.sh OUT_ROOT   (scripted + r1 it60, Isaac CPU PhysX, compliant contact, 400 G0-protocol seeds)
# Seeds 5100001-5100200 (g0) and 7100001-7100200 (det200); one eval_act_grasp call per set runs scripted then r1.
# Same flags as results/act_grasp_isaac_cross_engine_400_2026-11-28/run400.sh, except 6 workers and the contact switch.
set -u
cd "E:/digital_twin_armigo/.claude/worktrees/fervent-keller-bb7998"
export PYTHONPATH=src OMP_NUM_THREADS=1
export ARMIGO_ISAAC_ALIGN='{"contact":{"stiffness":30000,"damping":300}}'
PY=E:/digital_twin_armigo/.venv/Scripts/python
R="$1"
FLAGS="--split train --cameras drift --localise vote --drift-alarm --replan-interval 50 --prior-source perceived --precision fp32 --workers 6 --student-workers 6 --engine isaac --isaac-physics cpu"
mkdir -p "$R/g0" "$R/det200"
echo "start g0 $(date +%T) align=$ARMIGO_ISAAC_ALIGN" | tee -a "$R/progress.txt"
$PY scripts/vla/eval_act_grasp.py --out "$R/g0" --seed0 5100001 --n 200 $FLAGS --ckpt F:/scratch/grpo/r1/iter-0060 > "$R/g0/eval.log" 2>&1
echo "done g0 $(date +%T)" | tee -a "$R/progress.txt"
echo "start det200 $(date +%T)" | tee -a "$R/progress.txt"
$PY scripts/vla/eval_act_grasp.py --out "$R/det200" --seed0 7100001 --n 200 $FLAGS --ckpt F:/scratch/grpo/r1/iter-0060 > "$R/det200/eval.log" 2>&1
echo "done det200 $(date +%T)" | tee -a "$R/progress.txt"
