"""
Preprocessing pipeline for SpineVoxel.
Handles label mapping, intensity normalization, and the Preprocessor class.
"""

from pathlib import Path
from typing import Literal, Optional, Tuple
import numpy as np
import SimpleITK as sitk

from .image_utils import (
    orient_to_lps, resample_to_spacing, resample_to_reference,
    to_numpy, crop_pad_3d, apply_crop_pad
)
from . import config


# ── Label mapping ─────────────────────────────────────────────────────────────

LabelMode=Literal["master", "disc_binary", "three_class"]

def map_labels(mask: np.ndarray, mode: LabelMode) -> np.ndarray:
    """
    Raw label schema:
      vertebrae 1..N (1=L5, 2=L4, …), cord/canal 100, discs 201.. (201=L5-S1, …)

    Modes:
      master      – keep original IDs
      disc_binary – discs → 1, everything else → 0
      three_class – bg=0, disc=1, vertebra=2, cord=3
    """
    m=mask.astype(np.int32)

    if mode == "master":
        return m

    if mode == "disc_binary":
        out=np.zeros_like(m, dtype=np.uint8)
        out[m >= config.LABEL_DISC_MIN]=1
        return out

    if mode == "three_class":
        out=np.zeros_like(m, dtype=np.uint8)
        out[m >= config.LABEL_DISC_MIN]=1
        out[(m >= 1) & (m < config.LABEL_CORD)]=2
        out[m == config.LABEL_CORD]=3
        return out

    raise ValueError(f"Unknown label_mode: {mode}")


# ── Intensity ops ─────────────────────────────────────────────────────────────

def winsorize(img: np.ndarray, roi: np.ndarray, lo: float=0.5, hi: float=99.5) -> np.ndarray:
    x=img.astype(np.float32)
    if not np.any(roi):
        return x
    p_lo, p_hi=np.percentile(x[roi], [lo, hi])
    return np.clip(x, p_lo, p_hi)


def normalize(img: np.ndarray, roi: np.ndarray, mode: str="zscore") -> np.ndarray:
    x=img.astype(np.float32)
    if not np.any(roi):
        return x
    vals=x[roi]

    if mode == "zscore":
        return (x - vals.mean()) / (vals.std() + 1e-8)

    if mode == "minmax":
        vmin, vmax=float(vals.min()), float(vals.max())
        return (x - vmin) / (vmax - vmin + 1e-8)

    raise ValueError(f"Unknown normalization mode: {mode}")


# ── Preprocessor ──────────────────────────────────────────────────────────────

class Preprocessor:
    """
    Full preprocessing pipeline:
      1. Orient to LPS
      2. Resample to isotropic spacing
      3. Winsorize + normalize intensity
      4. Optionally crop/pad to a fixed volume shape (for full-volume training)
      5. Map labels (if a mask is provided)

    fixed_shape_mode:
      "none" – geometry-preserving, variable output size (use for inference/QA)
      "full" – center crop/pad to target_zyx (use for fixed-shape training)
      "tile" – no crop/pad here; tiling is handled by the DataLoader
    """

    def __init__(
        self,
        target_spacing: Tuple[float, float, float]=config.TARGET_SPACING,
        normalization: str=config.NORMALIZATION,
        do_winsorize: bool=True,
        winsor_lo: float=config.WINSOR_LO,
        winsor_hi: float=config.WINSOR_HI,
        label_mode: LabelMode="master",
        fixed_shape_mode: str="none",
        target_zyx: Tuple[int, int, int]=config.TARGET_ZYX,
    ):
        self.target_spacing=target_spacing
        self.normalization=normalization
        self.do_winsorize=do_winsorize
        self.winsor_lo=winsor_lo
        self.winsor_hi=winsor_hi
        self.label_mode=label_mode
        self.fixed_shape_mode=fixed_shape_mode
        self.target_zyx=target_zyx

    def preprocess(self, img: sitk.Image, msk: Optional[sitk.Image]=None) -> dict:
        original_img=img

        img=orient_to_lps(img)
        if msk is not None:
            msk=orient_to_lps(msk)

        img_r=resample_to_spacing(img, self.target_spacing, is_label=False)
        msk_r=resample_to_spacing(msk, self.target_spacing, is_label=True) if msk is not None else None

        img_np=to_numpy(img_r).astype(np.float32)
        msk_np=to_numpy(msk_r).astype(np.int32) if msk_r is not None else None

        crop_meta=None
        if self.fixed_shape_mode == "full":
            img_np, crop_meta=crop_pad_3d(img_np, self.target_zyx, pad_value=0)
            if msk_np is not None:
                msk_np=apply_crop_pad(msk_np, crop_meta, pad_value=0)

        roi=img_np != 0
        if self.do_winsorize:
            img_np=winsorize(img_np, roi, lo=self.winsor_lo, hi=self.winsor_hi)
        img_np=normalize(img_np, roi, mode=self.normalization)

        msk_np_out=map_labels(msk_np, mode=self.label_mode) if msk_np is not None else None

        # Back to sitk
        img_out=sitk.GetImageFromArray(img_np.astype(np.float32))
        msk_out=None
        if msk_np_out is not None:
            dtype=np.int32 if self.label_mode == "master" else np.uint8
            msk_out=sitk.GetImageFromArray(msk_np_out.astype(dtype))

        if self.fixed_shape_mode == "full":
            img_out.SetSpacing(self.target_spacing)
            if msk_out is not None:
                msk_out.SetSpacing(self.target_spacing)
        else:
            img_out.CopyInformation(img_r)
            if msk_out is not None:
                msk_out.CopyInformation(msk_r)

        return {
            "image": img_out,
            "mask": msk_out,
            "original_image": original_img,
            "crop_meta": crop_meta,
        }

    def postprocess_mask(self, pred_mask: sitk.Image, original_image: sitk.Image) -> sitk.Image:
        """Resample a predicted mask back to the original image space."""
        return resample_to_reference(pred_mask, original_image, is_label=True)


# ── Dataset runner ────────────────────────────────────────────────────────────

def run_preprocessing(
    images_dir: str,
    masks_dir: str,
    out_dir: str,
    label_mode: LabelMode="master",
    contains: str=config.IMAGE_INCLUDE,
    do_winsorize: bool=True,
    winsor_lo: float=config.WINSOR_LO,
    winsor_hi: float=config.WINSOR_HI,
    normalization: str=config.NORMALIZATION,
    fixed_shape_mode: str="none",
    target_zyx: Tuple[int, int, int]=config.TARGET_ZYX,
    max_cases: Optional[int]=None,
    subset_mode: str="first",
    seed: int=0,
    out_suffix: str="",
):
    """
    Preprocess all image/mask pairs in images_dir and save to out_dir.

    subset_mode: "first" | "random"
    """
    images_dir=Path(images_dir)
    masks_dir=Path(masks_dir)
    out_dir=Path(out_dir)

    out_img_dir=out_dir / f"images_preproc{out_suffix}"
    out_msk_dir=out_dir / f"masks_preproc{out_suffix}"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_msk_dir.mkdir(parents=True, exist_ok=True)

    pre=Preprocessor(
        normalization=normalization,
        do_winsorize=do_winsorize,
        winsor_lo=winsor_lo,
        winsor_hi=winsor_hi,
        label_mode=label_mode,
        fixed_shape_mode=fixed_shape_mode,
        target_zyx=target_zyx,
    )

    image_paths=sorted(
        p for p in images_dir.glob(config.IMAGE_EXT)
        if contains.lower() in p.name.lower()
        and config.IMAGE_EXCLUDE not in p.name.lower()
    )

    if max_cases is not None and max_cases < len(image_paths):
        if subset_mode == "random":
            rng=np.random.default_rng(seed)
            idx=rng.choice(len(image_paths), size=max_cases, replace=False)
            image_paths=[image_paths[i] for i in sorted(idx)]
        else:
            image_paths=image_paths[:max_cases]

    skipped=0
    for img_path in image_paths:
        mask_path=masks_dir / img_path.name
        if not mask_path.exists():
            print(f"[SKIP] No mask for {img_path.name}")
            skipped += 1
            continue

        img=sitk.ReadImage(str(img_path))
        msk=sitk.ReadImage(str(mask_path))
        out=pre.preprocess(img, msk)

        sitk.WriteImage(out["image"], str(out_img_dir / img_path.name))
        sitk.WriteImage(out["mask"],  str(out_msk_dir / img_path.name))

    processed=len(image_paths) - skipped
    print(f"Done. Processed {processed} / {len(image_paths)} cases.")
