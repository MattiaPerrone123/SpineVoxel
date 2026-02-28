"""
Shared utilities for training and inference.
Kept small — only things used by more than one script live here.
"""

import random
import numpy as np
import torch


def set_seed(seed: int=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_batch(batch, device):
    """
    Unpack a DataLoader batch and move to device.
    Returns x (B,1,Z,Y,X) float and y01 (B,1,Z,Y,X) binary float.
    """
    x, y, meta=batch
    x=x.to(device, non_blocking=True).float()
    y01=(y > 0).float().unsqueeze(1).to(device, non_blocking=True)
    return x, y01, meta


def dice_score(pred: np.ndarray, gt: np.ndarray, eps: float=1e-8) -> float:
    """
    Hard Dice between two binary numpy arrays of any shape.
    Both should already be thresholded to {0, 1}.
    """
    inter=(pred * gt).sum()
    denom=pred.sum() + gt.sum()
    return float((2 * inter + eps) / (denom + eps))
