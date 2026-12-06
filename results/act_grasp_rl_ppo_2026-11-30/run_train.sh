#!/usr/bin/env bash
# RL round 2026-11-30: PPO main arm and GRPO control in parallel (8 sim workers each, 16 total).
set -u
cd /e/digital_twin_armigo
export PYTHONPATH=src OMP_NUM_THREADS=1 ARMIGO_CALIB_CACHE=F:/scratch/calib_cache
COMMON="--ckpt F:/scratch/grpo/r1/iter-0060 --groups-per-iter 8 --group-size 8 --workers 8 --seed0 9724001 \
 --pool-frac 0.5 --save-every 10 --det-eval-every 10 --det-eval-seeds 96 --reward handoff \
 --kl-target 0 --kl-coef 0.02 --kl-stop 0 --sigma-init 0.03 --end-kl-coef 1.0 --epochs 1 --lr 1e-6 --backbone-lr 2e-7"
PY=.venv/Scripts/python.exe
$PY scripts/vla/grpo_act_grasp.py --run-name rl-ppo --iterations 60 --algo ppo $COMMON > F:/scratch/grpo/rl-ppo.log 2>&1 &
P1=$!
sleep 90  # stagger the two learners' start-up
$PY scripts/vla/grpo_act_grasp.py --run-name rl-grpo --iterations 400 --episode-budget 3840 --algo grpo \
 --shaped-min-std 0.02 $COMMON > F:/scratch/grpo/rl-grpo.log 2>&1 &
P2=$!
wait $P1; echo "ppo exit $?"
wait $P2; echo "grpo exit $?"
