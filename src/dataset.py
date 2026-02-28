"""
PyTorch datasets and dataloaders for SpineVoxel.
Supports patch-based and full-volume training modes.
"""

from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from . import config


# ── Pair discovery ────────────────────────────────────────────────────────────

def get_pairs(preproc_dir: str) -> List[Tuple[Path, Path]]:
    """Return sorted (image, mask) path pairs from a preprocessed directory."""
    preproc_dir=Path(preproc_dir)
    img_dir=preproc_dir / "images_preproc"
    msk_dir=preproc_dir / "masks_preproc"

    pairs=[]
    for ip in sorted(img_dir.glob(config.IMAGE_EXT)):
        n=ip.name.lower()
        if config.IMAGE_INCLUDE not in n or config.IMAGE_EXCLUDE in n:
            continue
        mp=msk_dir / ip.name
        if mp.exists():
            pairs.append((ip, mp))

    if not pairs:
        raise RuntimeError(f"No image/mask pairs found in {preproc_dir}")
    return pairs


def split_pairs(pairs, val_frac=0.2, seed=0):
    rng=np.random.default_rng(seed)
    idx=np.arange(len(pairs))
    rng.shuffle(idx)
    n_val=int(round(len(pairs) * val_frac))
    return [pairs[i] for i in idx[n_val:]], [pairs[i] for i in idx[:n_val]]


# ── Patch extraction ──────────────────────────────────────────────────────────

def extract_patch(img, msk, center_zyx, patch_zyx):
    """
    Extract a patch from img (1,Z,Y,X) and msk (Z,Y,X) centred at center_zyx.
    Handles boundary cases by padding with zeros.
    """
    _, Z, Y, X=img.shape
    pz, py, px=patch_zyx
    cz, cy, cx=center_zyx

    z0, y0, x0=cz - pz//2, cy - py//2, cx - px//2
    z1, y1, x1=z0+pz, y0+py, x0+px

    # clamp to volume bounds
    z0c, z1c=max(0, z0), min(Z, z1)
    y0c, y1c=max(0, y0), min(Y, y1)
    x0c, x1c=max(0, x0), min(X, x1)

    xi=img[:, z0c:z1c, y0c:y1c, x0c:x1c]
    yi=msk[z0c:z1c, y0c:y1c, x0c:x1c]

    # pad if we hit a boundary
    pad=(
        max(0, -x0), max(0, x1-X),
        max(0, -y0), max(0, y1-Y),
        max(0, -z0), max(0, z1-Z),
    )
    if any(pad):
        xi=F.pad(xi, pad, value=0.0)
        yi=F.pad(yi, pad, value=0)

    return xi[:, :pz, :py, :px], yi[:pz, :py, :px]


def center_crop_or_pad(img, msk, target_zyx):
    _, Z, Y, X=img.shape
    cz, cy, cx=Z//2, Y//2, X//2
    return extract_patch(img, msk, (cz, cy, cx), target_zyx)


# ── Datasets ──────────────────────────────────────────────────────────────────

class PatchDataset(Dataset):
    """
    Samples random patches around foreground voxels (or random locations).
    Each volume contributes patches_per_volume patches per epoch.
    """

    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        patch_zyx: Tuple[int, int, int]=(64, 192, 192),
        fg_prob: float=0.85,
        patches_per_volume: int=16,
        seed: int=0,
    ):
        self.pairs=pairs
        self.patch_zyx=patch_zyx
        self.fg_prob=fg_prob
        self.ppv=patches_per_volume
        self.seed=seed
        self.index=[(i, j) for i in range(len(pairs)) for j in range(patches_per_volume)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, j=self.index[k]
        ip, mp=self.pairs[i]
        rng=np.random.default_rng(self.seed + i*100_000 + j)

        img=torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(str(ip))).astype(np.float32))[None]
        msk=torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(str(mp))).astype(np.int64))

        if rng.random() < self.fg_prob:
            fg=(msk > 0).nonzero(as_tuple=False)
            if fg.numel() > 0:
                chosen=fg[int(rng.integers(0, fg.shape[0]))]
                center=tuple(chosen.tolist())
            else:
                center=tuple(int(rng.integers(0, s)) for s in msk.shape)
        else:
            center=tuple(int(rng.integers(0, s)) for s in msk.shape)

        xp, yp=extract_patch(img, msk, center, self.patch_zyx)
        return xp, yp.long(), {"case_id": ip.stem, "center_zyx": center}


class VolumeDataset(Dataset):
    """
    Returns full volumes. If vol_shape is set, applies a center crop/pad so
    batches can be stacked (requires bs=1 if vol_shape is None).
    """

    def __init__(self, pairs: List[Tuple[Path, Path]], vol_shape: Optional[Tuple[int, int, int]]=None):
        self.pairs=pairs
        self.vol_shape=vol_shape

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, mp=self.pairs[i]
        img=torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(str(ip))).astype(np.float32))[None]
        msk=torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(str(mp))).astype(np.int64))

        if self.vol_shape is not None:
            img, msk=center_crop_or_pad(img, msk, self.vol_shape)

        return img, msk.long(), {"case_id": ip.stem}


# ── Loader factory ────────────────────────────────────────────────────────────

def make_loaders(
    preproc_dir: str,
    mode: str="patch",          # "patch" | "volume"
    patch_zyx: Tuple[int, int, int]=(64, 192, 192),
    fg_prob: float=0.85,
    patches_per_volume: int=16,
    vol_shape: Optional[Tuple[int, int, int]]=None,
    val_frac: float=0.2,
    seed: int=0,
    batch_size: int=2,
    num_workers: int=0,
):
    pairs=get_pairs(preproc_dir)
    train_pairs, val_pairs=split_pairs(pairs, val_frac=val_frac, seed=seed)

    if mode == "patch":
        train_ds=PatchDataset(train_pairs, patch_zyx=patch_zyx, fg_prob=fg_prob,
                              patches_per_volume=patches_per_volume, seed=seed)
        val_ds=PatchDataset(val_pairs, patch_zyx=patch_zyx, fg_prob=fg_prob,
                            patches_per_volume=max(1, patches_per_volume//2), seed=seed+123)

    elif mode == "volume":
        if vol_shape is None and batch_size != 1:
            raise ValueError("mode='volume' with vol_shape=None requires batch_size=1.")
        train_ds=VolumeDataset(train_pairs, vol_shape=vol_shape)
        val_ds=VolumeDataset(val_pairs, vol_shape=vol_shape)

    else:
        raise ValueError(f"mode must be 'patch' or 'volume', got '{mode}'")

    train_dl=DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                        num_workers=num_workers, pin_memory=True)
    val_dl=DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)
    return train_dl, val_dl
