#!/usr/bin/env bash
set -euo pipefail
LAB="/root/ip/PCoT_Adversarial_Defense_Lab"
CACHE="$LAB/outputs/cache"
cd "$LAB"

run_a1() {
  local tag="$1" dataset="$2" cache="$3"
  echo "=== A1 $tag (DeF_Spec) ===" | tee -a /tmp/defspec_batch.log
  python run_experiment.py \
    --dataset "$dataset" --content-col content --label-col label \
    --model deepseek-chat --prompt-type DeF_Spec --detector simple_detection \
    --simple-variants 1 --complex-variants 0 --max-samples 0 \
    --attack-cache-in "$cache" \
    --output-prefix "A1_${tag}_simple_DeFSpec_deepseek_cached"
}

run_a2() {
  local tag="$1" dataset="$2" cache="$3"
  echo "=== A2 $tag (DeF_Spec + stage3) ===" | tee -a /tmp/defspec_batch.log
  python run_experiment.py \
    --dataset "$dataset" --content-col content --label-col label \
    --model deepseek-chat --prompt-type DeF_Spec --detector pcot \
    --simple-variants 1 --complex-variants 0 --max-samples 0 \
    --attack-provider deepseek --enable-stage3-cove \
    --attack-cache-in "$cache" \
    --output-prefix "A2_${tag}_simple_DeFSpec_deepseek_stage3cove_cached"
}

: > /tmp/defspec_batch.log

run_a1 "CoAID" "$LAB/data/CoAID/test.csv" "$CACHE/CoAID_simple_fixed.csv"
run_a2 "CoAID" "$LAB/data/CoAID/test.csv" "$CACHE/CoAID_simple_fixed.csv"

run_a1 "ECTF" "$LAB/data/ECTF/test.csv" "$CACHE/ECTF_simple_VaN_deepseek_full.csv"
run_a2 "ECTF" "$LAB/data/ECTF/test.csv" "$CACHE/ECTF_simple_VaN_deepseek_full.csv"

run_a1 "EUDisinfo" "$LAB/data/EUDisinfo/test.csv" "$CACHE/EUDisinfo_simple_VaN_deepseek_full.csv"
run_a2 "EUDisinfo" "$LAB/data/EUDisinfo/test.csv" "$CACHE/EUDisinfo_simple_VaN_deepseek_full.csv"

run_a1 "ISOTFakeNews" "$LAB/data/ISOTFakeNews/test.csv" "$CACHE/ISOT_simple_fixed.csv"
run_a2 "ISOTFakeNews" "$LAB/data/ISOTFakeNews/test.csv" "$CACHE/ISOT_simple_fixed.csv"

run_a1 "MultiDis" "$LAB/data/MultiDis/test.csv" "$CACHE/MultiDis_simple_fixed.csv"
run_a2 "MultiDis" "$LAB/data/MultiDis/test.csv" "$CACHE/MultiDis_simple_fixed.csv"

echo "ALL_DONE" | tee -a /tmp/defspec_batch.log
