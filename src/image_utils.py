"""
Low-level SimpleITK geometry helpers shared across preprocessing and QA.
Nothing here depends on config so it can be used standalone.
"""

from typing import Tuple
import numpy as np
import SimpleITK as sitk


def orient_to_lps(img: sitk.Image) -> sitk.Image:
    f=sitk.DICOMOrientImageFilter()
    f.SetDesiredCoordinateOrientation("LPS")
    return f.Execute(img)


def resample_to_spacing(
    img: sitk.Image,
    target_spacing: Tuple[float, float, float],
    is_label: bool=False,
) -> sitk.Image:
    in_spacing=img.GetSpacing()
    in_size=img.GetSize()
    out_size=[int(round(in_size[i] * (in_spacing[i] / target_spacing[i]))) for i in range(3)]

    interp=sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear

    res=sitk.ResampleImageFilter()
    res.SetOutputSpacing(target_spacing)
    res.SetSize(out_size)
    res.SetOutputDirection(img.GetDirection())
    res.SetOutputOrigin(img.GetOrigin())
    res.SetTransform(sitk.Transform())
    res.SetDefaultPixelValue(0)
    res.SetInterpolator(interp)
    return res.Execute(img)


def resample_to_reference(
    img: sitk.Image,
    reference: sitk.Image,
    is_label: bool=False,
) -> sitk.Image:
    interp=sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear

    res=sitk.ResampleImageFilter()
    res.SetReferenceImage(reference)
    res.SetTransform(sitk.Transform())
    res.SetDefaultPixelValue(0)
    res.SetInterpolator(interp)
    return res.Execute(img)


def to_numpy(img: sitk.Image) -> np.ndarray:
    """sitk Image -> numpy (z, y, x)."""
    return sitk.GetArrayFromImage(img)


# ── Center crop / pad ─────────────────────────────────────────────────────────

def axis_bounds(n, nt):
    """Return (src_start, src_end) and (dst_start, dst_end) for one axis."""
    if n >= nt:
        s0=(n - nt) // 2
        return (s0, s0 + nt), (0, nt)
    else:
        d0=(nt - n) // 2
        return (0, n), (d0, d0 + n)


def crop_pad_3d(arr: np.ndarray, target_zyx: Tuple[int, int, int], pad_value=0):
    """
    Center crop or pad a (z,y,x) array to target_zyx.
    Returns the transformed array and a meta dict so the same transform
    can be applied to a paired mask via apply_crop_pad.
    """
    z, y, x=arr.shape
    Zt, Yt, Xt=target_zyx

    (z0, z1), (dz0, dz1)=axis_bounds(z, Zt)
    (y0, y1), (dy0, dy1)=axis_bounds(y, Yt)
    (x0, x1), (dx0, dx1)=axis_bounds(x, Xt)

    out=np.full((Zt, Yt, Xt), pad_value, dtype=arr.dtype)
    out[dz0:dz1, dy0:dy1, dx0:dx1]=arr[z0:z1, y0:y1, x0:x1]

    meta={
        "src_shape_zyx": (z, y, x),
        "target_shape_zyx": (Zt, Yt, Xt),
        "src_slices": (slice(z0, z1), slice(y0, y1), slice(x0, x1)),
        "dst_slices": (slice(dz0, dz1), slice(dy0, dy1), slice(dx0, dx1)),
    }
    return out, meta


def apply_crop_pad(arr: np.ndarray, meta: dict, pad_value=0) -> np.ndarray:
    """Apply the same crop/pad meta computed from crop_pad_3d to another array (e.g. a mask)."""
    expected=meta["src_shape_zyx"]
    if arr.shape != expected:
        raise ValueError(f"Expected shape {expected}, got {arr.shape}")

    Zt, Yt, Xt=meta["target_shape_zyx"]
    out=np.full((Zt, Yt, Xt), pad_value, dtype=arr.dtype)
    out[meta["dst_slices"][0], meta["dst_slices"][1], meta["dst_slices"][2]] = \
        arr[meta["src_slices"][0], meta["src_slices"][1], meta["src_slices"][2]]
    return out


def invert_crop_pad(arr: np.ndarray, meta: dict, fill_value=0) -> np.ndarray:
    """
    Inverse of crop_pad_3d: maps a fixed-shape tensor back to original space.
    Useful when a prediction lives in the fixed tensor grid and needs to go
    back to the resampled (1mm) grid before final resample to original image.
    """
    out=np.full(meta["src_shape_zyx"], fill_value, dtype=arr.dtype)
    sz, sy, sx=meta["src_slices"]
    dz, dy, dx=meta["dst_slices"]
    out[sz, sy, sx]=arr[dz, dy, dx]
    return out
