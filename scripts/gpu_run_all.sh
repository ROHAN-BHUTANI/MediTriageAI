#!/usr/bin/env bash
# GPU schedule for a free notebook GPU (Colab T4 / Kaggle). Resumable; saves a compact aggregate bundle after EVERY step
# so a reclaimed runtime never loses results again. Priority order: headline model + safety layer first.
# Usage (from the project folder):  nohup bash scripts/gpu_run_all.sh > logs/run_all.log 2>&1 &
# Configs are frozen: each run is scored on TEST exactly once, right after training (no re-selection).
set -u
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
PY="${PY:-python3}"; W="${WORKERS:-2}"; BS="${BS:-128}"
mkdir -p logs
run() { name="$1"; shift
  if [ -f "results/triagesafe/$name/metrics_final.json" ]; then echo "=== SKIP $name"; return; fi
  echo "=== $(date +%T) START $name"
  if [ ! -f "results/triagesafe/$name/metrics_dev.json" ]; then
    $PY scripts/ts_train.py --name "$name" --bs "$BS" --workers "$W" "$@" > "logs/$name.log" 2>&1 || { echo "=== $(date +%T) FAILED $name (see logs/$name.log)"; return; }
  fi
  $PY scripts/ts_train.py --name "$name" --final >> "logs/$name.log" 2>&1
  $PY scripts/gpu_bundle.py
  echo "=== $(date +%T) DONE  $name"; }
safety() { tag="$1"
  $PY scripts/ts_conformal.py --probs "$tag" --reps 50 > "logs/conformal_dev_$(basename $tag).log" 2>&1
  $PY scripts/ts_conformal.py --probs "$tag" --reps 50 --final > "logs/conformal_final_$(basename $tag).log" 2>&1
  $PY scripts/gpu_bundle.py; echo "=== $(date +%T) SAFETY $tag"; }
run fusion_la_full --epochs 2 --test-conds all
safety fusion_la_full/probs_english
safety fusion_la_full/probs_mixed
SUB="--epochs 2 --max-train 100000"
run sub_fusion_la   $SUB
run sub_no_langaug  $SUB --lang-aug 0
run sub_text_only   $SUB --no-tabular
run sub_plain_ce    $SUB --tau 0 --gamma 0
run sub_fusion_s43  $SUB --seed 43
run sub_fusion_s44  $SUB --seed 44
echo "=== $(date +%T) ALL DONE"
