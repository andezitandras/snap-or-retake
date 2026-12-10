#!/usr/bin/env bash
# One experiment step: the checks, the fold runs, the out-of-fold RMSE.
#
#   bash scripts/run_folds.sh configs/convnext_tiny.yaml models/convnext_tiny            # folds 0-3
#   bash scripts/run_folds.sh configs/convnext_tiny.yaml models/convnext_tiny 0 1        # only these folds
#
# The same command on a laptop (inside `docker compose run --rm dev`) and in a
# Kaggle notebook. Stops before training if a check fails. The out-of-fold RMSE
# (scripts/oof.py) is printed once all four *_val.csv files are in OUT, so two
# halves run on two GPUs end with it, whichever finishes last:
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_folds.sh CONFIG OUT 0 1 &
#   CUDA_VISIBLE_DEVICES=1 bash scripts/run_folds.sh CONFIG OUT 2 3 &
#   wait
set -euo pipefail

config=${1:?usage: run_folds.sh CONFIG OUT [FOLD ...]}
out=${2:?usage: run_folds.sh CONFIG OUT [FOLD ...]}
shift 2
folds=${*:-0 1 2 3}

if [ -z "${SKIP_SANITY:-}" ]; then          # SKIP_SANITY=1: the caller ran the checks already
    python scripts/sanity.py --config "$config"
fi
for k in $folds; do
    python -m src.train --fold "$k" --config "$config" --out "$out"
done
if [ "$(ls "$out"/*fold[0-3]_*_val.csv 2>/dev/null | wc -l)" -eq 4 ]; then
    python scripts/oof.py "$out"
fi
