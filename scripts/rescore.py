"""Score trained fold models again, with test-time augmentation, without training them again.

    python scripts/rescore.py models/convnext_tiny models/convnext_tiny_tta2 --tta 2

Every *_fold<k>_seed*.pt checkpoint in the first folder predicts the
photographs of its own validation fold, rebuilt from the config stored in it
(`assign_folds`, the same split as in train.py), in `--tta` flipped views
(src/evaluate.py). The predictions go to <name>_val.csv in the second folder,
with the same columns as train.py writes, so scripts/oof.py and the error
analysis read them unchanged. The validation loader uses the training batch
size, as train.py does, so --tta 1 reproduces the original files exactly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data import TARGET, Photos, assign_folds, cache_path, train_table, worker_init
from src.evaluate import TTA_VIEWS, predict, rmse
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", help="folder with the four fold checkpoints")
    ap.add_argument("out", help="folder for the new *_val.csv files")
    ap.add_argument("--tta", type=int, required=True, choices=sorted(TTA_VIEWS))
    a = ap.parse_args()

    checkpoints = sorted(Path(a.models).glob("*_fold[0-9]_seed*.pt"))
    if not checkpoints:
        raise SystemExit(f"no fold checkpoints in {a.models}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ck in checkpoints:
        model, cfg = load_checkpoint(ck)
        k = int(torch.load(ck, map_location="cpu", weights_only=False)["fold"])
        df = train_table(cfg)
        df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
        va = df[df["fold"] == k]
        t = cfg["train"]
        dl = DataLoader(Photos([cache_path(cfg, "train", i) for i in va["image_id"]], va[TARGET],
                               size=cfg["data"]["image_size"]),
                        batch_size=t["batch_size"], num_workers=t["num_workers"], worker_init_fn=worker_init)
        p = predict(model, dl, t["amp"], tta=a.tta)
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        res.to_csv(out / f"{ck.stem}_val.csv", index=False)
        ok = res["eval_ok"] == 1
        print(f"{ck.stem}: validation RMSE {rmse(res.loc[ok, TARGET], res.loc[ok, 'pred']):.4f} "
              f"on {int(ok.sum())} photographs (eval_ok, {a.tta} view{'s' if a.tta > 1 else ''})", flush=True)


if __name__ == "__main__":
    main()
