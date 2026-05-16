#!/usr/bin/env bash
# EUDisinfo、ISOTFakeNews：A1 + A2 × VaN / Z-CoT / DeF_Spec；防御 Doubao-Seed-1.6-flash；攻击读 outputs/cache
set -euo pipefail
LAB="/root/ip/PCoT_Adversarial_Defense_Lab"
CACHE_DIR="$LAB/outputs/cache"
cd "$LAB"

export PCOT_MAX_WORKERS="${PCOT_MAX_WORKERS:-4}"
export DOUBAO_API_MODEL="${DOUBAO_API_MODEL:-doubao-seed-1-6-flash-250828}"
export DOUBAO_THINKING="${DOUBAO_THINKING:-disabled}"

LOG="${LOG:-/tmp/doubao16flash_eudisinfo_isot_threeprompts.log}"
: > "$LOG"

run_pair() {
  local out_tag="$1"
  local ds="$2"
  local cache="$3"
  local folder_tag="$4"
  local prompt="$5"

  echo "=== A1 $out_tag $folder_tag ($prompt) ===" | tee -a "$LOG"
  python run_experiment.py \
    --dataset "$ds" --content-col content --label-col label \
    --model Doubao-Seed-1.6-flash --prompt-type "$prompt" --detector simple_detection \
    --simple-variants 1 --complex-variants 0 --max-samples 0 \
    --attack-cache-in "$cache" \
    --output-prefix "A1_${out_tag}_simple_${folder_tag}_doubao16flash_cached"

  echo "=== A2 $out_tag $folder_tag + stage3 ($prompt) ===" | tee -a "$LOG"
  python run_experiment.py \
    --dataset "$ds" --content-col content --label-col label \
    --model Doubao-Seed-1.6-flash --prompt-type "$prompt" --detector pcot \
    --simple-variants 1 --complex-variants 0 --max-samples 0 \
    --attack-provider deepseek --enable-stage3-cove \
    --attack-cache-in "$cache" \
    --output-prefix "A2_${out_tag}_simple_${folder_tag}_doubao16flash_stage3cove_cached"
}

run_dataset() {
  local out_tag="$1"
  local ds="$2"
  local cache="$3"
  echo "########## DATASET $out_tag ##########" | tee -a "$LOG"
  run_pair "$out_tag" "$ds" "$cache" "VaN" "VaN"
  run_pair "$out_tag" "$ds" "$cache" "ZCoT" "Z-CoT"
  run_pair "$out_tag" "$ds" "$cache" "DeFSpec" "DeF_Spec"
}

run_dataset "EUDisinfo" \
  "$LAB/data/EUDisinfo/test.csv" \
  "$CACHE_DIR/EUDisinfo_simple_VaN_deepseek_full.csv"

run_dataset "ISOTFakeNews" \
  "$LAB/data/ISOTFakeNews/test.csv" \
  "$CACHE_DIR/ISOT_simple_fixed.csv"

echo "ALL_DONE" | tee -a "$LOG"
