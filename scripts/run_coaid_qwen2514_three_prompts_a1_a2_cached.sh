#!/usr/bin/env bash
# CoAID（常被称作 COVID 假新闻集）：A1+A2 × VaN / Z-CoT / DeF_SpeC（--prompt-type DeF_Spec）
# 防御：--model Qwen（默认网关模型 qwen2.5-14b-instruct，可用 QWEN_API_MODEL 覆盖）
# 攻击：simple，读 outputs/cache/CoAID_simple_fixed.csv
set -euo pipefail
LAB="/root/ip/PCoT_Adversarial_Defense_Lab"
CACHE="$LAB/outputs/cache/CoAID_simple_fixed.csv"
DS="$LAB/data/CoAID/test.csv"
cd "$LAB"

export QWEN_API_MODEL="${QWEN_API_MODEL:-qwen2.5-14b-instruct}"
export PCOT_MAX_WORKERS="${PCOT_MAX_WORKERS:-1}"

LOG="${LOG:-/tmp/coaid_qwen2514_threeprompts.log}"
: > "$LOG"

run_pair() {
  local tag="$1" prompt="$2"
  echo "=== A1 CoAID $tag ($prompt) ===" | tee -a "$LOG"
  python run_experiment.py \
    --dataset "$DS" --content-col content --label-col label \
    --model Qwen --prompt-type "$prompt" --detector simple_detection \
    --simple-variants 1 --complex-variants 0 --max-samples 0 \
    --attack-cache-in "$CACHE" \
    --output-prefix "A1_CoAID_simple_${tag}_qwen2514_cached"

  echo "=== A2 CoAID $tag + stage3 ($prompt) ===" | tee -a "$LOG"
  python run_experiment.py \
    --dataset "$DS" --content-col content --label-col label \
    --model Qwen --prompt-type "$prompt" --detector pcot \
    --simple-variants 1 --complex-variants 0 --max-samples 0 \
    --attack-provider deepseek --enable-stage3-cove \
    --attack-cache-in "$CACHE" \
    --output-prefix "A2_CoAID_simple_${tag}_qwen2514_stage3cove_cached"
}

run_pair "VaN" "VaN"
run_pair "ZCoT" "Z-CoT"
run_pair "DeFSpec" "DeF_Spec"

echo "ALL_DONE" | tee -a "$LOG"
