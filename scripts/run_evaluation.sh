#!/usr/bin/env bash
# Evaluate every trained model on the TEST split (inference only, light GPU use)
# and collect per-model test metrics + confusion matrices + top-confusion pairs.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

run_eval() {
    local name="$1"; shift
    echo "[EVAL] START $name $(date '+%H:%M:%S')"
    if python -m src.evaluate "$@" > "logs/eval_$name.log" 2>&1; then
        echo "[EVAL] DONE  $name $(date '+%H:%M:%S')"
    else
        echo "[EVAL] FAILED $name (exit $?) $(date '+%H:%M:%S')"
    fi
}

run_eval baseline_resnet50   --config configs/baseline_resnet50.yaml   --checkpoint results/baseline_resnet50/best.pth
run_eval resnet50_se         --config configs/resnet50_se.yaml         --checkpoint results/resnet50_se/best.pth
run_eval resnet50_cbam       --config configs/resnet50_cbam.yaml       --checkpoint results/resnet50_cbam/best.pth
run_eval efficientnet_b3     --config configs/efficientnet_b3.yaml     --checkpoint results/efficientnet_b3/best.pth
run_eval efficientnet_b3_cbam --config configs/efficientnet_b3_cbam.yaml --checkpoint results/efficientnet_b3_cbam/best.pth
run_eval hybrid              --config configs/hybrid.yaml              --checkpoint results/hybrid/best.pth
run_eval tomato_resnet50_cbam --config configs/tomato_resnet50_cbam.yaml --checkpoint results/tomato_resnet50_cbam/best.pth

echo "[EVAL] ALL DONE $(date '+%H:%M:%S')"
