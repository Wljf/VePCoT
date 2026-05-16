#!/usr/bin/env bash
# EUDisinfo、ISOTFakeNews、MultiDis：各数据集 A1+A2 × VaN / Z-CoT / DeF_Spec
# 防御：Qwen（默认 qwen2.5-14b-instruct）；攻击：simple，读各自 outputs/cache 缓存
set -euo pipefail
LAB="/root/ip/PCoT_Adversarial_Defense_Lab"
cd "$LAB"

export QWEN_API_MODEL="${QWEN_API_MODEL:-qwen2.5-14b-instruct}"
export PCOT_MAX_WORKERS="${PCOT_MAX_WORKERS:-2}"

LOG="${LOG:-/tmp/eudisinfo_isot_multidis_qwen2514_threeprompts.log}"
: > "$LOG"

run_pair() {
  local out_tag="$1"   # 用于 output 前缀，如 EUDisinfo、ISOTFakeNews、MultiDis
  local ds="$2"
  local cache="$3"
  local folder_tag="$4" # VaN / ZCoT / DeFSpec
  local prompt="$5"     # VaN / Z-CoT / DeF_Spec

  echo "=== A1 $out_tag $folder_tag ($prompt) ===" | tee -a "$LOG"
  python run_experiment.py \
    --dataset "$ds" --content-col content --label-col label \
    --model Qwen --prompt-type "$prompt" --detector simple_detection \
    --simple-variants 1 --complex-variants 0 --max-samples 0 \
    --attack-cache-in "$cache" \
    --output-prefix "A1_${out_tag}_simple_${folder_tag}_qwen2514_cached"

  echo "=== A2 $out_tag $folder_tag + stage3 ($prompt) ===" | tee -a "$LOG"
  python run_experiment.py \
    --dataset "$ds" --content-col content --label-col label \
    --model Qwen --prompt-type "$prompt" --detector pcot \
    --simple-variants 1 --complex-variants 0 --max-samples 0 \
    --attack-provider deepseek --enable-stage3-cove \
    --attack-cache-in "$cache" \
    --output-prefix "A2_${out_tag}_simple_${folder_tag}_qwen2514_stage3cove_cached"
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
  "$LAB/outputs/cache/EUDisinfo_simple_VaN_deepseek_full.csv"

run_dataset "ISOTFakeNews" \
  "$LAB/data/ISOTFakeNews/test.csv" \
  "$LAB/outputs/cache/ISOT_simple_fixed.csv"

run_dataset "MultiDis" \
  "$LAB/data/MultiDis/test.csv" \
  "$LAB/outputs/cache/MultiDis_simple_fixed.csv"

echo "ALL_DONE" | tee -a "$LOG"
