#!/usr/bin/env bash
# M2b demos on RTX 5090 rendering: shift 9720001-200 x {+,-} and matched no-shift control 9720001-400.
set -u
cd /e/digital_twin_armigo
export PYTHONPATH=src OMP_NUM_THREADS=1
M=F:/scratch/speedacc/m2b
echo "[$(date +%T)] demos start $(git rev-parse --short HEAD)" >> $M/commands.txt
.venv/Scripts/python scripts/vla/m2b_shift_demos.py --seed0 9720001 --n 200 --workers 2 --out $M/demos-shift > $M/shift.log 2>&1
.venv/Scripts/python scripts/vla/m2b_shift_demos.py --seed0 9720001 --n 400 --workers 2 --no-shift --out $M/demos-static > $M/static.log 2>&1
echo "[$(date +%T)] demos done" >> $M/commands.txt
