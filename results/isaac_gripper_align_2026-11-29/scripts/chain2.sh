#!/usr/bin/env bash
R=F:/scratch/isaac-align
while [ ! -f $R/chain_script.done ]; do sleep 20; done
SEEDS=$(E:/digital_twin_armigo/.venv/Scripts/python -c "import json;print(','.join(map(str,json.load(open('E:/digital_twin_armigo/.claude/worktrees/fervent-keller-bb7998/results/isaac_gripper_align_2026-11-29/seedset.json'))['seeds'])))")
$R/run_r1.sh $R/r1-base "$SEEDS"
$R/run_r1.sh $R/r1-contact "$SEEDS" '{"contact":{"stiffness":30000,"damping":300}}'
$R/run_script.sh $R/script-contact-k1e5 "$SEEDS" '{"contact":{"stiffness":100000,"damping":600}}'
$R/run_script.sh $R/script-contact-k1e4 "$SEEDS" '{"contact":{"stiffness":10000,"damping":100}}'
echo ALLDONE > $R/chain2.done
