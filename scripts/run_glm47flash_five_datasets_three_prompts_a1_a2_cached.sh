#!/usr/bin/env bash
# CoAID、ECTF、EUDisinfo、ISOTFakeNews、MultiDis：各数据集 A1+A2 × VaN / Z-CoT / DeF_Spec
# 防御：GLM-4.5-Air（智谱）；攻击：读 outputs/cache 预生成缓存（simple）
set -euo pipefail
LAB="/root/ip/PCoT_Adversarial_Defense_Lab"
CACHE_DIR="$LAB/outputs/cache"
cd "$LAB"

# GLM 易 429：可用 GLM_PCOT_MAX_WORKERS 单独收紧相对 PCOT_MAX_WORKERS 的上限
export PCOT_MAX_WORKERS="${PCOT_MAX_WORKERS:-2}"
export GLM_PCOT_MAX_WORKERS="${GLM_PCOT_MAX_WORKERS:-2}"

LOG="${LOG:-/tmp/glm45air_five_datasets_threeprompts.log}"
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
    --model GLM-4.5-Air --prompt-type "$prompt" --detector simple_detection \
    --simple-variants 1 --complex-variants 0 --max-samples 0 \
    --attack-cache-in "$cache" \
    --output-prefix "A1_${out_tag}_simple_${folder_tag}_glm45air_cached"

  echo "=== A2 $out_tag $folder_tag + stage3 ($prompt) ===" | tee -a "$LOG"
  python run_experiment.py \
    --dataset "$ds" --content-col content --label-col label \
    --model GLM-4.5-Air --prompt-type "$prompt" --detector pcot \
    --simple-variants 1 --complex-variants 0 --max-samples 0 \
    --attack-provider deepseek --enable-stage3-cove \
    --attack-cache-in "$cache" \
    --output-prefix "A2_${out_tag}_simple_${folder_tag}_glm45air_stage3cove_cached"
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

run_dataset "CoAID" \
  "$LAB/data/CoAID/test.csv" \
  "$CACHE_DIR/CoAID_simple_fixed.csv"

run_dataset "ECTF" \
  "$LAB/data/ECTF/test.csv" \
  "$CACHE_DIR/ECTF_simple_VaN_deepseek_full.csv"

run_dataset "EUDisinfo" \
  "$LAB/data/EUDisinfo/test.csv" \
  "$CACHE_DIR/EUDisinfo_simple_VaN_deepseek_full.csv"

run_dataset "ISOTFakeNews" \
  "$LAB/data/ISOTFakeNews/test.csv" \
  "$CACHE_DIR/ISOT_simple_fixed.csv"

run_dataset "MultiDis" \
  "$LAB/data/MultiDis/test.csv" \
  "$CACHE_DIR/MultiDis_simple_fixed.csv"

echo "ALL_DONE" | tee -a "$LOG"
