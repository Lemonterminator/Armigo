#!/usr/bin/env bash
# M0 G0 200-layout paired runs (2026-11-29). Five eval dirs, two arms at a time (8 + 8 sim workers <= 16 GL contexts).
# Scripted legacy and scripted public are the same code path (the scripted grasp already lifts on 4 clamp frames and
# both get the same post-lift verify hold), so one scripted run stands for both.
set -u
cd /e/digital_twin_armigo
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=.venv/Scripts/python
OUT=F:/scratch/speedacc/m0_g0_200
COMMON="--seed0 5100001 --n 200 --split train --cameras drift --localise vote --drift-alarm --replan-interval 50 --prior-source perceived --precision fp32 --workers 8 --student-workers 8"
R1=F:/scratch/grpo/r1/iter-0060
mkdir -p $OUT/logs
run() { name=$1; shift; echo "[$(date +%T)] start $name: $*" >> $OUT/logs/commands.txt; $PY scripts/vla/eval_act_grasp.py --out $OUT/$name $COMMON "$@" > $OUT/logs/$name.log 2>&1; echo "[$(date +%T)] end $name exit $?" >> $OUT/logs/commands.txt; }
run scripted &
run r1-legacy --ckpt $R1 --skip-scripted &
wait
run r1-public --ckpt $R1 --skip-scripted --executor public &
run scripted-as085 --approach-scale 0.85 &
wait
run scripted-as080 --approach-scale 0.80
echo ALLDONE >> $OUT/logs/commands.txt
