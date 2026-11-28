#!/usr/bin/env bash
# Isaac 400-seed extension (CPU PhysX) + r1 GPU-vs-CPU check. Reuses drift-cpu (5100001-5100060).
set -u
cd E:/digital_twin_armigo-collection
export PYTHONPATH=src OMP_NUM_THREADS=1
PY=E:/digital_twin_armigo/.venv/Scripts/python
R=F:/scratch/isaac-robust
FLAGS="--split train --cameras drift --localise vote --drift-alarm --replan-interval 50 --prior-source perceived --precision fp32 --workers 12 --student-workers 12 --engine isaac --isaac-physics cpu"
echo "start rest $(date +%T)"
$PY scripts/vla/eval_act_grasp.py --out $R/drift-cpu-rest --seed0 5100061 --n 140 $FLAGS > $R/drift-cpu-rest/scripted.log 2>&1
for a in "B C:/scratch/reverse-act/ablate/clean-lr1e-4/best" "r1 F:/scratch/grpo/r1/iter-0060" "r2 F:/scratch/grpo/r2/iter-0040"; do
  set -- $a
  echo "rest $1 $(date +%T)"
  $PY scripts/vla/eval_act_grasp.py --out $R/drift-cpu-rest --seed0 5100061 --n 140 $FLAGS --ckpt $2 --skip-scripted > $R/drift-cpu-rest/$1.log 2>&1
done
echo "det200 $(date +%T)"
$PY scripts/vla/eval_g0_protocol.py --out $R/drift-cpu-det200 --seeds det200 --engine isaac --isaac-physics cpu --cameras drift scripted B=C:/scratch/reverse-act/ablate/clean-lr1e-4/best r1=F:/scratch/grpo/r1/iter-0060 r2=F:/scratch/grpo/r2/iter-0040 > $R/drift-cpu-det200/protocol.log 2>&1
echo "gpu-check $(date +%T)"
$PY scripts/vla/eval_g0_protocol.py --out $R/gpu-check-r1 --seeds g0 --limit 20 --engine isaac --isaac-physics gpu --cameras drift r1=F:/scratch/grpo/r1/iter-0060 > $R/gpu-check-r1/protocol.log 2>&1
echo "done $(date +%T)"
