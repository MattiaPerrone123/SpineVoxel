"""
Visualization utilities for SpineVoxel.
All functions work with numpy arrays or torch tensors.
No SimpleITK dependency here — convert upstream before calling.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch


def _to_np(x) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _slice_2d(vol: np.ndarray, axis: int, idx: int) -> np.ndarray:
    """Extract a 2D slice from a (z,y,x) volume along the given axis."""
    if axis == 0: return vol[idx, :, :]    # axial    – fix z -> (y,x)
    if axis == 1: return vol[:, idx, :]    # coronal  – fix y -> (z,x)
    if axis == 2: return vol[:, :, idx]    # sagittal – fix x -> (z,y)
    raise ValueError("axis must be 0 (z), 1 (y), or 2 (x)")


def _best_slice_idx(mask: np.ndarray, axis: int) -> int:
    """Return the slice index with the largest foreground area."""
    if not np.any(mask > 0):
        return mask.shape[axis] // 2
    axes=tuple(a for a in range(3) if a != axis)
    return int(np.argmax((mask > 0).sum(axis=axes)))


def _pick_slices(n: int, mid: int) -> list:
    d=max(1, n // 20)
    return [max(0, mid-d), mid, min(n-1, mid+d)]


def show_triplet(
    img,
    mask=None,
    title: str="",
    axis: int=2,
    alpha: float=0.35,
    use_best_slice: bool=True,
):
    """
    Show three slices of a volume with an optional mask overlay.

    img  : (z,y,x) or (1,z,y,x) array / tensor
    mask : (z,y,x) array / tensor, or None
    axis : 0=axial, 1=coronal, 2=sagittal
    """
    img=_to_np(img)
    if img.ndim == 4: img=img[0]
    mask=_to_np(mask) if mask is not None else None

    n=img.shape[axis]
    mid=_best_slice_idx(mask, axis) if (use_best_slice and mask is not None) else n // 2
    idxs=_pick_slices(n, mid)

    fig, axs=plt.subplots(1, 3, figsize=(12, 4))
    for ax, idx in zip(axs, idxs):
        ax.imshow(_slice_2d(img, axis, idx), cmap="gray", origin="lower")
        if mask is not None:
            sl=_slice_2d(mask, axis, idx)
            if np.any(sl > 0):
                ax.imshow(np.ma.masked_where(sl <= 0, sl),
                          cmap="autumn", alpha=alpha,
                          interpolation="nearest", origin="lower")
        ax.set_title(f"{title}\naxis={axis}, idx={idx}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def show_triplet_overlay(
    img,
    gt,
    pred,
    title: str="",
    axis: int=2,
    alpha: float=0.35,
):
    """
    Show three slices with ground truth (autumn) and prediction (winter) overlaid.

    img, gt, pred : (z,y,x) arrays / tensors
    """
    img=_to_np(img)
    gt=_to_np(gt)
    pred=_to_np(pred)

    n=img.shape[axis]
    mid=_best_slice_idx(gt, axis)
    idxs=_pick_slices(n, mid)

    fig, axs=plt.subplots(1, 3, figsize=(15, 5))
    for ax, idx in zip(axs, idxs):
        ax.imshow(_slice_2d(img, axis, idx), cmap="gray", origin="lower")

        gt_sl=_slice_2d(gt, axis, idx)
        if np.any(gt_sl > 0):
            ax.imshow(np.ma.masked_where(gt_sl <= 0, gt_sl),
                      cmap="autumn", alpha=alpha, origin="lower")

        pred_sl=_slice_2d(pred, axis, idx)
        if np.any(pred_sl > 0):
            ax.imshow(np.ma.masked_where(pred_sl <= 0, pred_sl),
                      cmap="winter", alpha=alpha, origin="lower")

        ax.set_title(f"{title}\naxis={axis}, idx={idx}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def show_loader(
    dataloader,
    n_batches: int=1,
    samples_per_batch: int=2,
    axis: int=2,
    alpha: float=0.35,
):
    """Visualise a few samples from a DataLoader for a quick sanity check."""
    for b, (xb, yb, meta) in enumerate(dataloader):
        if b >= n_batches:
            break
        for i in range(min(xb.shape[0], samples_per_batch)):
            case=meta.get("case_id", [None]*xb.shape[0])[i] if isinstance(meta, dict) else None
            center=meta.get("center_zyx", [None]*xb.shape[0])[i] if isinstance(meta, dict) else None
            title=f"batch={b} sample={i} | {case} | center={center}"
            show_triplet(xb[i], yb[i], title=title, axis=axis, alpha=alpha)