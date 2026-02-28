"""
SpineVoxel ONNX inference.
Runs locally without MONAI — only requires onnxruntime.

Two entry points:
  - predict()    production use: raw image in -> mask in original space out
  - qa_loader()  development use: runs over a DataLoader and reports Dice
"""

from pathlib import Path
from typing import Optional
import numpy as np
import SimpleITK as sitk
import onnxruntime as ort

from .dataset import make_loaders
from .preprocessing import Preprocessor
from .image_utils import invert_crop_pad, orient_to_lps, resample_to_spacing, to_numpy
from .utils import set_seed, dice_score
from .visualization import show_triplet_overlay
from . import config


# ── Constants ─────────────────────────────────────────────────────────────────

THRESHOLD=0.5
VAL_FRAC=0.2


# ── Load model ────────────────────────────────────────────────────────────────

def load_session(onnx_path: Path) -> ort.InferenceSession:
    session=ort.InferenceSession(str(onnx_path))
    print(f"ONNX model loaded from {onnx_path}")
    print(f"  Input  : {session.get_inputs()[0].name}  {session.get_inputs()[0].shape}")
    print(f"  Output : {session.get_outputs()[0].name}  {session.get_outputs()[0].shape}")
    return session


def run_inference(session: ort.InferenceSession, x_np: np.ndarray) -> np.ndarray:
    """
    Run ONNX inference on a (1,1,Z,Y,X) float32 array.
    Returns probabilities of the same shape.
    """
    input_name=session.get_inputs()[0].name
    output_name=session.get_outputs()[0].name
    logits=session.run([output_name], {input_name: x_np})[0]
    return 1 / (1 + np.exp(-logits))   # sigmoid


# ── Production inference ──────────────────────────────────────────────────────

def predict(
    session: ort.InferenceSession,
    image_path: Path,
    thr: float=THRESHOLD,
    save_path: Optional[Path]=None,
) -> sitk.Image:
    """
    Full production pipeline: raw image in, mask in original space out.

      1. Preprocess  (orient LPS, resample to 1mm, normalize, crop/pad)
      2. Run ONNX inference
      3. Invert crop/pad  (fixed shape -> 1mm resampled space)
      4. Resample back to original image space

    Args:
        session    : loaded ONNX session from load_session()
        image_path : path to raw .mha / .nii.gz image
        thr        : sigmoid threshold for binarization
        save_path  : if provided, saves the output mask here

    Returns:
        predicted mask as a SimpleITK image in the original image space
    """
    # 1. Load and preprocess
    preprocessor=Preprocessor(
        fixed_shape_mode="full",
        label_mode="disc_binary",
    )
    img=sitk.ReadImage(str(image_path))
    out=preprocessor.preprocess(img)

    # 2. Inference
    x_np=to_numpy(out["image"]).astype(np.float32)
    x_np=x_np[np.newaxis, np.newaxis]   # (1,1,Z,Y,X)

    probs=run_inference(session, x_np)
    pred_np=(probs[0, 0] > thr).astype(np.uint8)   # (Z,Y,X) in fixed-shape space

    # 3. Invert crop/pad: fixed-shape space -> 1mm resampled space
    orig_lps=orient_to_lps(out["original_image"])
    ref_1mm=resample_to_spacing(orig_lps, config.TARGET_SPACING, is_label=False)
    ref_shape_zyx=to_numpy(ref_1mm).shape

    pred_1mm_np=invert_crop_pad(pred_np, out["crop_meta"], fill_value=0)

    pred_1mm=sitk.GetImageFromArray(pred_1mm_np.astype(np.uint8))
    pred_1mm.CopyInformation(ref_1mm)

    # 4. Resample from 1mm space -> original image space
    mask_orig=preprocessor.postprocess_mask(pred_1mm, out["original_image"])

    if save_path is not None:
        sitk.WriteImage(mask_orig, str(save_path))
        print(f"Saved mask to {save_path}")

    return mask_orig


# ── QA loop (development only) ────────────────────────────────────────────────

def qa_loader(
    session: ort.InferenceSession,
    dataloader,
    n_cases: int=3,
    thr: float=THRESHOLD,
    view_axis: int=2,
) -> list:
    """
    Run inference on n_cases from a DataLoader, print Dice, and show overlays.
    Expects already-preprocessed data — for development/QA only.
    Returns a list of dicts with case-level results.
    """
    results=[]
    for k, batch in enumerate(dataloader):
        if k >= n_cases:
            break

        x, y, meta=batch
        x_np=x.numpy().astype(np.float32)
        y_np=(y.numpy() > 0).astype(np.float32)[:, np.newaxis]   # (B,1,Z,Y,X)

        probs=run_inference(session, x_np)
        pred=(probs > thr).astype(np.float32)

        d=dice_score(pred, y_np)
        pred_fg=float(pred.mean())
        gt_fg=float(y_np.mean())

        case_id=meta.get("case_id", [f"case_{k}"])[0] if isinstance(meta, dict) else f"case_{k}"
        title=f"{case_id} | dice={d:.3f} | pred_fg={pred_fg:.4f}  gt_fg={gt_fg:.4f}"
        print(title)

        if pred_fg < 1e-6:
            print("  WARNING: prediction is empty")
        if pred_fg > 0.9:
            print("  WARNING: prediction is nearly all-ones")

        show_triplet_overlay(
            x_np[0, 0], y_np[0, 0], pred[0, 0],
            title=title, axis=view_axis,
        )

        results.append({"case": case_id, "dice": d, "pred_fg": pred_fg, "gt_fg": gt_fg})

    return results