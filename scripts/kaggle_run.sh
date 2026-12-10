#!/usr/bin/env bash
# A whole experiment in one command, for a Kaggle notebook (or any machine):
# the checks, the four fold runs, the out-of-fold RMSE without and with
# test-time augmentation, and a submission from the four fold models.
#
#   bash scripts/kaggle_run.sh configs/convnext_tiny_1024.yaml models/convnext_tiny_1024 submissions/convnext_tiny_1024.csv
#
# With two GPUs (Kaggle's "GPU T4 x2") folds 0-1 train on one and folds 2-3 on
# the other at the same time; with one, all four in turn. Everything is also
# written to run.log (appended, so several runs in one notebook share it); each
# GPU's fold runs log to OUT/gpu0.log and OUT/gpu1.log. DRY_RUN=1 prints the
# commands instead of running them.
set -euo pipefail

config=${1:?usage: kaggle_run.sh CONFIG OUT SUBMISSION}
out=${2:?usage: kaggle_run.sh CONFIG OUT SUBMISSION}
submission=${3:?usage: kaggle_run.sh CONFIG OUT SUBMISSION}

run() { echo "+ $*"; [ -n "${DRY_RUN:-}" ] || "$@"; }
exec > >(tee -a run.log) 2>&1
start=$SECONDS
gpus=$(nvidia-smi --list-gpus 2>/dev/null | wc -l || true)
echo "== $(date -u '+%F %T') UTC  $config -> $out, $gpus GPU(s), commit $(git log -1 --format=%h 2>/dev/null || echo '?')"
[ -n "${DRY_RUN:-}" ] || mkdir -p "$out"

# The timm, huggingface_hub and safetensors versions requirements.txt pins (the
# Docker image has them; Kaggle's preinstalled ones may differ, and a newer
# huggingface_hub breaks timm 1.0.11's weight download).
pins=$(grep -E '^(timm|huggingface_hub|safetensors)==' requirements.txt | cut -d' ' -f1 | tr '\n' ' ')
if [ -n "$pins" ] && ! python -c "
import sys
from importlib.metadata import version
sys.exit(any(version(n) != v for n, v in (p.split('==') for p in sys.argv[1:])))" $pins 2>/dev/null; then
    run pip install -q $pins
fi

echo "== the checks"
run python scripts/sanity.py --config "$config"

echo "== the fold runs"
if [ "$gpus" -ge 2 ] || [ -n "${GPU_IDS:-}" ]; then
    read -r g0 g1 <<< "${GPU_IDS:-0 1}"           # GPU_IDS="0 0": both halves on one GPU (a test)
    if [ -n "${DRY_RUN:-}" ]; then
        echo "+ CUDA_VISIBLE_DEVICES=$g0 SKIP_SANITY=1 bash scripts/run_folds.sh $config $out 0 1 > $out/gpu0.log &"
        echo "+ CUDA_VISIBLE_DEVICES=$g1 SKIP_SANITY=1 bash scripts/run_folds.sh $config $out 2 3 > $out/gpu1.log &"
    else
        CUDA_VISIBLE_DEVICES=$g0 SKIP_SANITY=1 bash scripts/run_folds.sh "$config" "$out" 0 1 > "$out/gpu0.log" 2>&1 & p0=$!
        CUDA_VISIBLE_DEVICES=$g1 SKIP_SANITY=1 bash scripts/run_folds.sh "$config" "$out" 2 3 > "$out/gpu1.log" 2>&1 & p1=$!
        status=0
        wait $p0 || status=1
        wait $p1 || status=1
        grep -hE "validation RMSE|Error|Traceback" "$out/gpu0.log" "$out/gpu1.log" || true
        if [ $status -ne 0 ]; then echo "!! a fold run failed: see $out/gpu0.log / gpu1.log"; exit 1; fi
    fi
else
    run env SKIP_SANITY=1 bash scripts/run_folds.sh "$config" "$out"
fi
echo "   training took $(( (SECONDS - start) / 60 )) min"

echo "== out-of-fold RMSE"
for views in 1 2; do
    if ls "$out"/*_val_tta$views.csv >/dev/null 2>&1 || [ -n "${DRY_RUN:-}" ]; then
        echo "-- $views view(s)"
        run python scripts/oof.py "$out" --pattern "*_val_tta$views.csv"
    fi
done
echo "-- the config's test-time augmentation (what the submission uses)"
run python scripts/oof.py "$out"

echo "== the submission: the four fold models averaged"
run python -m src.predict "$out"/*_fold[0-3]_seed*.pt --batch-size 8 --out "$submission"
run python scripts/check_submission.py "$submission"
echo "== done in $(( (SECONDS - start) / 60 )) min"
