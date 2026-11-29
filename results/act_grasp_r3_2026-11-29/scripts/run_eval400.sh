#!/bin/bash
# After r3 training: MuJoCo 400-seed G0 eval (g0 200 + det200 200), nominal physics, fp32, 12 workers.
# r3 = the LAST checkpoint (iter-0060; selection rule fixed before any eval). r1 / script re-run only for the centring probe.
set -u
cd /e/digital_twin_armigo/.claude/worktrees/graphify-mlflow-setup-8901a7
export PYTHONPATH=src OMP_NUM_THREADS=1
PY=/e/digital_twin_armigo/.venv/Scripts/python.exe
R3=F:/scratch/r3/run/iter-0060
for set in "g0 5100001" "det200 7100001"; do
  set -- $set; name=$1; seed0=$2
  OUT=F:/scratch/r3/eval400/$name
  mkdir -p $OUT
  COMMON="--out $OUT --seed0 $seed0 --n 200 --localise vote --drift-alarm --replan-interval 50 --precision fp32 --workers 12 --student-workers 12"
  echo "[eval400] $name r3 $(date +%T)"
  $PY scripts/vla/eval_act_grasp.py $COMMON --skip-scripted --ckpt $R3 > $OUT/r3.log 2>&1 || echo "FAILED r3 $name"
  echo "[eval400] $name r1+script $(date +%T)"
  $PY scripts/vla/eval_act_grasp.py $COMMON --ckpt F:/scratch/grpo/r1/iter-0060 > $OUT/r1.log 2>&1 || echo "FAILED r1 $name"
done
# DR hard check on the fresh 100 seeds (same seeds as drval)
for dr in off hard; do
  OUT=F:/scratch/r3/drval/$dr
  COMMON="--out $OUT --seed0 9500001 --n 100 --localise vote --drift-alarm --replan-interval 50 --precision fp32 --workers 12 --student-workers 12 --contact-dr $dr"
  echo "[eval400] drval r3 $dr $(date +%T)"
  $PY scripts/vla/eval_act_grasp.py $COMMON --skip-scripted --ckpt $R3 > $OUT/r3.log 2>&1 || echo "FAILED drval r3 $dr"
done
echo "[eval400] done $(date +%T)"
