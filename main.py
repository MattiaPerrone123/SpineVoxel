"""
SpineVoxel — MVP main.

Goal: run a minimal end-to-end inference sanity check from one script:
- load .env
- resolve paths
- load ONNX session
- run predict() on one raw image
- (optional) visualize overlay

Training (train.py) remains separate (Colab/MONAI).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

import SimpleITK as sitk

from src.inference import load_session, predict
from src.utils import set_seed


# ── Config / Paths ────────────────────────────────────────────────────────────

load_dotenv()

DATA_DIR = Path(os.environ["SPINEVOXEL_DATA_DIR"])
ONNX_PATH = Path(os.environ["SPINEVOXEL_MODEL_PATH"])

RAW_IMAGES = DATA_DIR / "images"
PRED_DIR = DATA_DIR / "predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    set_seed(0)

    # Load ONNX session once
    session = load_session(ONNX_PATH)

    # Pick any raw image to test on (edit this filename)
    test_image = RAW_IMAGES / "20_t2.mha"
    if not test_image.exists():
        raise FileNotFoundError(f"Test image not found: {test_image}")

    # Output path
    save_path = PRED_DIR / f"{test_image.stem}_mask.mha"

    # Predict
    mask = predict(session, test_image, save_path=save_path)

    # Basic sanity prints
    print(f"Input:  {test_image}")
    print(f"Saved:  {save_path}")
    print(f"Mask size: {mask.GetSize()}  spacing: {mask.GetSpacing()}")

    # Optional visualization (safe to comment out if running headless)
    try:
        from src.image_utils import to_numpy
        from src.visualization import show_triplet_overlay

        orig = sitk.ReadImage(str(test_image))
        orig_np = to_numpy(orig).astype("float32")
        mask_np = to_numpy(mask).astype("uint8")

        show_triplet_overlay(
            orig_np, mask_np, mask_np,
            title="MVP prediction on original space"
        )
    except Exception as e:
        print(f"(Visualization skipped) Reason: {e}")


if __name__ == "__main__":
    main()