"""The out-of-fold predictions of an ensemble: the members' validation predictions, averaged.

    python scripts/blend.py models/ensemble_768tta2_1024tta4 models/convnext_tiny_tta2 models/convnext_tiny_1024

Each member folder holds one <name>_fold<k>_seed<s>_val.csv per fold (as
train.py or scripts/rescore.py write them). For every fold the members'
predictions are averaged photograph by photograph, with equal weights fixed in
advance (never tuned on these folds, which would flatter the score), and
written to ensemble_fold<k>_val.csv in the first folder. scripts/oof.py then
scores the ensemble exactly as it scores a single model. src/predict.py
averages the members' test predictions the same way, so the submission is
the ensemble measured here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def fold_file(folder: Path, k: int) -> Path:
    hits = sorted(folder.glob(f"*_fold{k}_seed*_val.csv"))
    if len(hits) != 1:
        raise SystemExit(f"{folder}: expected one *_fold{k}_seed*_val.csv, found {len(hits)}")
    return hits[0]


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    out, members = Path(sys.argv[1]), [Path(m) for m in sys.argv[2:]]
    out.mkdir(parents=True, exist_ok=True)
    for k in range(4):
        frames = [pd.read_csv(fold_file(m, k)) for m in members]
        first = frames[0]
        for m, f in zip(members[1:], frames[1:], strict=True):
            if not f["image_id"].equals(first["image_id"]):
                raise SystemExit(f"fold {k}: {m} lists other photographs, or in another order")
        res = first.drop(columns="pred").assign(pred=sum(f["pred"] for f in frames) / len(frames))
        res.to_csv(out / f"ensemble_fold{k}_val.csv", index=False)
    print(f"{len(members)} members, equal weights -> {out}")


if __name__ == "__main__":
    main()
