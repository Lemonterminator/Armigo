#!/bin/bash
# DR validation: 100 fresh seeds (9500001-9500100, unreserved), arms script/B/r1/r2, DR off/wide/hard. 12 workers.
set -u
cd /e/digital_twin_armigo/.claude/worktrees/graphify-mlflow-setup-8901a7
export PYTHONPATH=src OMP_NUM_THREADS=1
PY=/e/digital_twin_armigo/.venv/Scripts/python.exe
for dr in off wide hard; do
  OUT=F:/scratch/r3/drval/$dr
  COMMON="--out $OUT --seed0 9500001 --n 100 --localise vote --drift-alarm --replan-interval 50 --precision fp32 --workers 12 --student-workers 12 --contact-dr $dr"
  first=1
  for ck in C:/scratch/reverse-act/ablate/clean-lr1e-4/best F:/scratch/grpo/r1/iter-0060 F:/scratch/grpo/r2/iter-0040; do
    extra=""; [ $first = 0 ] && extra="--skip-scripted"; first=0
    echo "[drval] $dr $ck $(date +%T)"
    mkdir -p $OUT
    $PY scripts/vla/eval_act_grasp.py $COMMON $extra --ckpt $ck > $OUT/$(echo $ck | tr '/:' '__').log 2>&1 || echo "[drval] FAILED $dr $ck"
  done
done
echo "[drval] done $(date +%T)"
