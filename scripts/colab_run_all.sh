#!/usr/bin/env bash
# Colab T4 schedule (~3 h): headline full-data run + comparable 100k-row ablations (same subsample, same seed).
# Resumable: finished runs are skipped. Usage (from the project folder): nohup bash scripts/colab_run_all.sh > logs/run_all.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
PY="${PY:-python3}"; W="${WORKERS:-2}"; BS="${BS:-128}"
mkdir -p logs
run() { name="$1"; shift
  if [ -f "results/triagesafe/$name/metrics_dev.json" ]; then echo "=== SKIP $name"; return; fi
  echo "=== $(date +%T) START $name"
  $PY scripts/ts_train.py --name "$name" --bs "$BS" --workers "$W" "$@" > "logs/$name.log" 2>&1 \
    && echo "=== $(date +%T) DONE  $name" || echo "=== $(date +%T) FAILED $name (see logs/$name.log)"; }
run fusion_la_full --epochs 2
SUB="--epochs 2 --max-train 100000"
run sub_fusion_la   $SUB
run sub_text_only   $SUB --no-tabular
run sub_plain_ce    $SUB --tau 0 --gamma 0
run sub_no_langaug  $SUB --lang-aug 0
run sub_fusion_s43  $SUB --seed 43
run sub_fusion_s44  $SUB --seed 44
$PY scripts/ts_conformal.py --probs fusion_la_full/probs_english --reps 100 > logs/conformal_english.log 2>&1
$PY scripts/ts_conformal.py --probs fusion_la_full/probs_mixed   --reps 100 > logs/conformal_mixed.log 2>&1
echo "=== $(date +%T) ALL DONE"
