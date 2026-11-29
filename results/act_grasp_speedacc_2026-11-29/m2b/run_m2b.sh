#!/usr/bin/env bash
# M2b (2026-11-29): export the corrective (shift) and matched control (no-shift) demos, merge each with the original
# reverse-demo training set, BC fine-tune r1 on each with the same recipe and budget, evaluate both on the M2a layouts.
# Demos: demos-shift-{a,b} (9720001-200 x {+,-}), demos-static (9720001-400, no shift).
set -u
cd /e/digital_twin_armigo
export PYTHONPATH=src OMP_NUM_THREADS=1
PY=.venv/Scripts/python
LR=/e/il/lerobot-cuda/Scripts/python.exe
R=C:/scratch/reverse-act; M=F:/scratch/speedacc/m2b
R1=F:/scratch/grpo/r1/iter-0060
say() { echo "[m2b] $* $(date +%T)" | tee -a $M/pipeline.log; }
fail() { say "FAILED $*"; exit 1; }

export_set() {  # name dirs...
  local n=$1; shift
  ls -d $(for d in "$@"; do echo $d/episodes/ep_*; done) > $M/$n.list
  split -n l/4 -d $M/$n.list $M/$n.list.
  for k in 0 1 2 3; do
    $LR -m digital_twin_armigo.agent.twin_record --out $M/export-$n/shard-0$k --repo-id local/m2b-$n --student-cameras-only \
      $(cat $M/$n.list.0$k) > $M/export-$n.log.0$k 2>&1 &
  done
  wait
  for k in 0 1 2 3; do [ -f $M/export-$n/shard-0$k/meta/info.json ] || fail "export $n shard $k"; done
  $LR scripts/vla/rollout_and_export.py --merge-shards $M/union-$n local/m2b-$n $R/export/train \
    $M/export-$n/shard-0{0,1,2,3} > $M/merge-$n.log 2>&1 || fail "merge $n"
  $PY scripts/vla/build_grasp_prior_sidecar.py --dataset $M/union-$n --episodes-dir $R/gen-train/episodes $(for d in "$@"; do echo $d/episodes; done) \
    > $M/sidecar-$n.log 2>&1 || fail "sidecar $n"
  say "exported $n: $(wc -l < $M/$n.list) new episodes"
}

train() {  # name
  ARMIGO_MLFLOW_DIR=E:/digital_twin_armigo/mlflow MLFLOW_DISABLE_AGENT_HINT=1 $LR scripts/vla/train.py --family act \
    --dataset $M/union-$1 --val-dataset $R/export/val --out $M/bc-$1 \
    --init-from $R1 --normalizer-from $R1 --grasp-prior-noise clean \
    --lr 1e-5 --env-token-lr 1e-5 --warmup-steps 200 \
    --steps 3000 --eval-every 1000 --save-every 1000 --log-every 50 --seed 42 \
    --num-workers 6 --val-num-workers 4 \
    --mlflow --mlflow-experiment vla-train --run-name m2b-bc-$1 > $M/bc-$1.log 2>&1 || fail "train $1"
  say "trained $1"
}

say "start $(git rev-parse --short HEAD)"
[ -d $M/union-shift ] || export_set shift $M/demos-shift
[ -d $M/union-static ] || export_set static $M/demos-static
[ -d $M/bc-shift/last ] || train shift
[ -d $M/bc-static/last ] || train static
for n in shift static; do
  PYTHONPATH=src ARMIGO_CALIB_CACHE=F:/scratch/calib_cache $PY scripts/vla/m2a_perturb.py --seed0 9700001 --n 60 --out $M/eval-m2a60-$n --open-scale 0.80 \
    --executor public --arms live --ckpt $M/bc-$n/last --student-workers 8 > $M/eval-$n.log 2>&1 || fail "eval $n"
  say "eval $n: $(grep -h 'stable hand-off' $M/eval-$n.log | tr '\n' ' ')"
done
say "ALLDONE"
