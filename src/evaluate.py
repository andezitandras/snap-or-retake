"""Predictions for a loader of photographs, and the metric they are scored with."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.config import autocast, device
from src.loss import to_prediction

# Test-time augmentation: views of a photograph that move pixels without
# resampling them, the same as the training augmentation. 2 = and mirrored;
# 4 = and upside down, and both (for a model trained with rot180 as well).
TTA_VIEWS = {
    1: [()],
    2: [(), (-1,)],
    4: [(), (-1,), (-2, -1), (-2,)],
}


@torch.no_grad()
def predict(model: nn.Module, loader, amp: bool = True, tta: int = 1) -> np.ndarray:
    """Usability in [0, 1] for every photograph of the loader, in order.

    With `tta` > 1 each photograph is predicted in that many flipped views
    and the predictions are averaged. Every view is the same photograph, so
    the prediction is still a function of that one image and the weights.
    """
    if tta not in TTA_VIEWS:
        raise ValueError(f"tta must be one of {sorted(TTA_VIEWS)}, not {tta}")
    dev = device()
    model.to(dev).eval()
    out = []
    for x, _ in loader:
        x = x.to(dev, non_blocking=True)
        p = 0
        for dims in TTA_VIEWS[tta]:
            with autocast(dev, amp):
                p = p + to_prediction(model(x.flip(dims) if dims else x))
        out.append((p / len(TTA_VIEWS[tta])).cpu())
    return torch.cat(out).numpy()


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
