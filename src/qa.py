"""
QA / sanity checks for SpineVoxel preprocessed outputs.
Verifies preprocessing correctness and round-trip fidelity.
"""

from pathlib import Path
from typing import Optional
import numpy as np
import SimpleITK as sitk

from .image_utils import(
    orient_to_lps, resample_to_spacing, resample_to_reference,
    to_numpy, crop_pad_3d, invert_crop_pad, axis_bounds
)
from .visualization import show_triplet
from . import config


def check_case(
    orig_img_path: Path,
    orig_msk_path: Path,
    pre_img_path: Path,
    pre_msk_path: Path,
    show: bool=True,
    alpha: float=0.35,
    view_axis: int=2,
    fixed_shape: bool=False,
) -> dict:
    """
    Sanity check one case.

    fixed_shape: set to True if the preprocessed files were saved with
                 fixed_shape_mode="full" (crop/pad to config.TARGET_ZYX).
                 The function will invert the crop/pad before the round-trip
                 resample so you get a proper overlay on the original image.
    """
    orig_img=sitk.ReadImage(str(orig_img_path))
    orig_msk=sitk.ReadImage(str(orig_msk_path))
    pre_img=sitk.ReadImage(str(pre_img_path))
    pre_msk=sitk.ReadImage(str(pre_msk_path))

    print(f"\n=== {orig_img_path.name} ===")
    print(f"  Original  spacing={orig_img.GetSpacing()}  size={orig_img.GetSize()}")
    print(f"  Preproc   spacing={pre_img.GetSpacing()}  size={pre_img.GetSize()}")
    print(f"  Pre mask  spacing={pre_msk.GetSpacing()}  size={pre_msk.GetSize()}")

    x=to_numpy(pre_img).astype(np.float32)
    m=to_numpy(pre_msk)

    unique_labels=np.unique(m)
    print(f"  Labels: {unique_labels[:20]}{'...' if len(unique_labels) > 20 else ''}")

    roi=x != 0
    if np.any(roi):
        vals=x[roi]
        print(f"  Intensity (img!=0): mean={vals.mean():.3f}  std={vals.std():.3f}")
    else:
        print("  WARNING: empty ROI in preprocessed image")

    mask_roi=m > 0
    if np.any(mask_roi):
        print(f"  Intensity (mask>0): mean={x[mask_roi].mean():.3f}  std={x[mask_roi].std():.3f}")
    else:
        print("  WARNING: mask is entirely empty")

    # ── Round-trip: preprocessed mask -> original space ───────────────────────
    if not fixed_shape:
        rt=sitk.Resample(pre_msk, orig_img, sitk.Transform(),
                         sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    else:
        # 1. Rebuild the 1mm-space image to recover geometry
        orig_lps=orient_to_lps(orig_img)
        ref_1mm=resample_to_spacing(orig_lps, config.TARGET_SPACING, is_label=False)
        ref_shape_zyx=to_numpy(ref_1mm).shape

        # 2. Invert the crop/pad to get back to 1mm space
        m_fixed=to_numpy(pre_msk).astype(np.uint8)
        _, crop_meta=crop_pad_3d(
            np.zeros(ref_shape_zyx, dtype=np.uint8),  # dummy – we only need the meta
            m_fixed.shape,
        )
        # NOTE: crop_pad_3d meta maps src->target, but here we want the inverse.
        # We compute fresh meta from ref_shape_zyx -> fixed shape.
        z, y, x_=ref_shape_zyx
        Zt, Yt, Xt=m_fixed.shape
        (z0, z1), (dz0, dz1)=axis_bounds(z, Zt)
        (y0, y1), (dy0, dy1)=axis_bounds(y, Yt)
        (x0, x1), (dx0, dx1)=axis_bounds(x_, Xt)
        meta={
            "src_shape_zyx": ref_shape_zyx,
            "target_shape_zyx": m_fixed.shape,
            "src_slices": (slice(z0, z1), slice(y0, y1), slice(x0, x1)),
            "dst_slices": (slice(dz0, dz1), slice(dy0, dy1), slice(dx0, dx1)),
        }
        m_1mm=invert_crop_pad(m_fixed, meta, fill_value=0)

        m_1mm_img=sitk.GetImageFromArray(m_1mm.astype(np.uint8))
        m_1mm_img.CopyInformation(ref_1mm)
        rt=resample_to_reference(m_1mm_img, orig_img, is_label=True)

    print(f"  Round-trip spacing={rt.GetSpacing()}  size={rt.GetSize()}")

    if show:
        show_triplet(x, m, title=f"Preprocessed: {orig_img_path.name}",
                     axis=view_axis, alpha=alpha)
        show_triplet(
            to_numpy(orig_img).astype(np.float32),
            to_numpy(rt),
            title=f"Original + round-trip mask: {orig_img_path.name}",
            axis=view_axis, alpha=alpha,
        )

    return {
        "case": orig_img_path.name,
        "orig_spacing": orig_img.GetSpacing(),
        "orig_size": orig_img.GetSize(),
        "pre_spacing": pre_img.GetSpacing(),
        "pre_size": pre_img.GetSize(),
        "labels": unique_labels,
        "rt_spacing": rt.GetSpacing(),
        "rt_size": rt.GetSize(),
    }


def check_folder(
    images_dir: str,
    masks_dir: str,
    preproc_dir: str,
    n: Optional[int]=5,
    mode: str="first",
    seed: int=0,
    show: bool=True,
    alpha: float=0.35,
    view_axis: int=2,
    pre_img_subdir: str="images_preproc",
    pre_msk_subdir: str="masks_preproc",
    fixed_shape: bool=False,
) -> list:
    """
    Run check_case over n cases from images_dir.

    mode: "first" picks the first n alphabetically, "random" samples randomly.
    pre_img_subdir / pre_msk_subdir: subdirectories inside preproc_dir.
    """
    images_dir, masks_dir, preproc_dir=map(Path, (images_dir, masks_dir, preproc_dir))
    pre_img_dir=preproc_dir / pre_img_subdir
    pre_msk_dir=preproc_dir / pre_msk_subdir

    imgs=sorted(
        p for p in images_dir.glob(config.IMAGE_EXT)
        if config.IMAGE_INCLUDE in p.name.lower()
    )

    if n is not None and n < len(imgs):
        if mode == "random":
            rng=np.random.default_rng(seed)
            imgs=[imgs[i] for i in sorted(rng.choice(len(imgs), size=n, replace=False))]
        else:
            imgs=imgs[:n]

    results=[]
    for ip in imgs:
        mp=masks_dir / ip.name
        pre_ip=pre_img_dir / ip.name
        pre_mp=pre_msk_dir / ip.name

        missing=[p for p in (mp, pre_ip, pre_mp) if not p.exists()]
        if missing:
            print(f"[SKIP] {ip.name}: missing {[str(p) for p in missing]}")
            continue

        results.append(check_case(
            ip, mp, pre_ip, pre_mp,
            show=show, alpha=alpha, view_axis=view_axis,
            fixed_shape=fixed_shape,
        ))

    print(f"\nChecked {len(results)} / {len(imgs)} cases.")
    return results
