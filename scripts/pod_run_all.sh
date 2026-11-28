#!/usr/bin/env bash
# Sequential TriageSafe experiments for a SHARED GPU pod. Runs only inside ~/triagesafe, uses only its own .venv.
# Usage (from ~/triagesafe):  GPU=0 WORKERS=2 nohup bash scripts/pod_run_all.sh > logs/run_all.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export HF_HOME="$PWD/hf_cache"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
PY="${PY:-.venv/bin/python}"   # Colab: PY=python3
W="${WORKERS:-2}"
BS="${BS:-128}"
mkdir -p logs
run() { name="$1"; shift
  if [ -f "results/triagesafe/$name/metrics_dev.json" ]; then echo "=== SKIP $name (already done)"; return; fi
  echo "=== $(date +%T) START $name"; $PY scripts/ts_train.py --name "$name" --epochs 3 --bs "$BS" --workers "$W" "$@" > "logs/$name.log" 2>&1 \
        && echo "=== $(date +%T) DONE  $name" || echo "=== $(date +%T) FAILED $name (see logs/$name.log)"; }
run fusion_la
run text_only      --no-tabular
run plain_ce       --tau 0 --gamma 0
run no_langaug     --lang-aug 0
run fusion_la_s43  --seed 43
run fusion_la_s44  --seed 44
echo "=== $(date +%T) safety layer + tables"
$PY scripts/ts_conformal.py --probs fusion_la/probs_english > logs/conformal_english.log 2>&1
$PY scripts/ts_conformal.py --probs fusion_la/probs_mixed   > logs/conformal_mixed.log 2>&1
$PY scripts/ts_make_tables.py > logs/tables.log 2>&1
echo "=== $(date +%T) ALL DONE"
