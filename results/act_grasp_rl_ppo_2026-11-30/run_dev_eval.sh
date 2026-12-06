#!/usr/bin/env bash
# RL round dev evaluation on 9740001-9740400 (reserved RL_PPO_DEV_RANGE), M3 runner, MuJoCo, 14 workers.
# Script arm once; each checkpoint as the candidate arm; script rows copied next to each candidate for final_stats.
set -u
cd /e/digital_twin_armigo
export PYTHONPATH=src OMP_NUM_THREADS=1 ARMIGO_CALIB_CACHE=F:/scratch/calib_cache
PY=.venv/Scripts/python.exe
D=F:/scratch/rl/dev
$PY scripts/vla/final_m3.py --seeds rl-dev:400 --engine mujoco --arms script --out $D/script || exit 1
for name in r1:F:/scratch/grpo/r1/iter-0060 ppo:F:/scratch/grpo/rl-ppo/last grpo:F:/scratch/grpo/rl-grpo/last; do
	n=${name%%:*}; ck=${name#*:}
	$PY scripts/vla/final_m3.py --seeds rl-dev:400 --engine mujoco --arms candidate --ckpt $ck --out $D/$n || exit 1
	for c in static bias shift; do mkdir -p $D/$n/$c/script; cp $D/script/$c/script/results.jsonl $D/$n/$c/script/; done
	$PY scripts/vla/final_stats.py $D/$n results/act_grasp_rl_ppo_2026-11-30/dev/$n > /dev/null
	echo "[dev] $n done"
done
