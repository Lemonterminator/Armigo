#!/bin/bash
# GRPO r3: B start, r1 recipe + contact DR (wide) + jaw-centring reward. 60 iterations, 16 workers, output on F:.
set -u
cd /e/digital_twin_armigo/.claude/worktrees/graphify-mlflow-setup-8901a7
export PYTHONPATH=src OMP_NUM_THREADS=1
PY=/e/digital_twin_armigo/.venv/Scripts/python.exe
$PY scripts/vla/grpo_act_grasp.py --run-name r3 --out F:/scratch/r3/run --iterations 60 --groups-per-iter 8 --group-size 8 \
  --workers 16 --save-every 10 --det-eval-every 10 --det-eval-seeds 64 --mlflow-experiment grasp-grpo \
  --contact-dr wide --center-coef 0.3 --shaped-min-std 0.05 \
  --kl-target 0 --kl-coef 0.02 --kl-stop 0 --end-kl-coef 1.0 --epochs 1 --lr 1e-6 --backbone-lr 2e-7 --sigma-init 0.03 \
  > F:/scratch/r3/r3.log 2>&1
echo "exit=$?" >> F:/scratch/r3/r3.log
