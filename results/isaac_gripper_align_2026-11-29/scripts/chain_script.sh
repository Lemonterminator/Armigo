#!/usr/bin/env bash
SEEDS=$(E:/digital_twin_armigo/.venv/Scripts/python -c "import json;print(','.join(map(str,json.load(open('E:/digital_twin_armigo/.claude/worktrees/fervent-keller-bb7998/results/isaac_gripper_align_2026-11-29/seedset.json'))['seeds'])))")
R=F:/scratch/isaac-align
RS=$R/run_script.sh
$RS $R/script-base "$SEEDS"
$RS $R/script-contact "$SEEDS" '{"contact":{"stiffness":30000,"damping":300}}'
$RS $R/script-eff048 "$SEEDS" '{"gripper":{"effort_limit":0.48}}'
$RS $R/script-eff096 "$SEEDS" '{"gripper":{"effort_limit":0.96}}'
echo ALLDONE > $R/chain_script.done
