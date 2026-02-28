"""
SpineVoxel training script.
Intended to run in Google Colab with MONAI installed.
Uses make_loaders from dataset.py — copy the src/ folder to Colab before running.
"""

import os
from pathlib import Path
import numpy as np
import torch
from monai.networks.nets import UNet
from monai.losses import DiceLoss

from src.dataset import make_loaders
from src.utils import set_seed, to_batch
from src import config


# ── Config ────────────────────────────────────────────────────────────────────

PREPROC_DIR=os.environ.get("SPINEVOXEL_DATA_DIR", ".")
CKPT_DIR=Path(PREPROC_DIR) / "ckpt_unet3d"

EPOCHS=50
VAL_FRAC=0.2
BATCH_SIZE=1
NUM_WORKERS=0

# Loader mode: "volume" for fixed-shape preprocessed files, "patch" for on-the-fly patching
LOADER_MODE="volume"
PATCH_ZYX=(64, 192, 192)
FG_PROB=0.85
PATCHES_PER_VOL=16

# UNet architecture
CHANNELS=(16, 32, 64, 128, 256)
STRIDES=(2, 2, 2, 2)


# ── Setup ─────────────────────────────────────────────────────────────────────

set_seed(0)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp=(device.type == "cuda")
print(f"Device: {device}  |  AMP: {use_amp}")

CKPT_DIR.mkdir(parents=True, exist_ok=True)


# ── Data ──────────────────────────────────────────────────────────────────────

train_dl, val_dl=make_loaders(
    preproc_dir=PREPROC_DIR,
    mode=LOADER_MODE,
    patch_zyx=PATCH_ZYX,
    fg_prob=FG_PROB,
    patches_per_volume=PATCHES_PER_VOL,
    val_frac=VAL_FRAC,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
)
print(f"Train batches: {len(train_dl)}  |  Val batches: {len(val_dl)}")


# ── Model ─────────────────────────────────────────────────────────────────────

model=UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=1,
    channels=CHANNELS,
    strides=STRIDES,
    num_res_units=2,
).to(device)


# ── Loss / optimizer ──────────────────────────────────────────────────────────

dice_loss=DiceLoss(sigmoid=True, squared_pred=True, smooth_nr=1e-5, smooth_dr=1e-5)
bce_loss=torch.nn.BCEWithLogitsLoss()

def loss_fn(logits, y01):
    return dice_loss(logits, y01) + 0.5 * bce_loss(logits, y01)

optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
scaler=torch.cuda.amp.GradScaler(enabled=use_amp)


# ── Metrics ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def batch_dice(logits, y01, thr=0.5, eps=1e-8):
    p=(torch.sigmoid(logits) > thr).float()
    y=(y01 > 0.5).float()
    inter=(p * y).sum(dim=(2, 3, 4))
    denom=p.sum(dim=(2, 3, 4)) + y.sum(dim=(2, 3, 4))
    return ((2 * inter + eps) / (denom + eps)).mean().item()


# ── Train / eval loops ────────────────────────────────────────────────────────

def train_one_epoch():
    model.train()
    total_loss, total_dice, n=0.0, 0.0, 0
    for batch in train_dl:
        x, y01, _=to_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits=model(x)
            loss=loss_fn(logits, y01)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        total_dice += batch_dice(logits, y01)
        n += 1
    return total_loss / max(1, n), total_dice / max(1, n)


@torch.no_grad()
def evaluate():
    model.eval()
    total_loss, total_dice, n=0.0, 0.0, 0
    for batch in val_dl:
        x, y01, _=to_batch(batch, device)
        logits=model(x)
        total_loss += loss_fn(logits, y01).item()
        total_dice += batch_dice(logits, y01)
        n += 1
    return total_loss / max(1, n), total_dice / max(1, n)


# ── Checkpoint / export helpers ───────────────────────────────────────────────

def save_checkpoint(path, epoch, best_dice):
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_dice": best_dice,
        "arch": {"channels": CHANNELS, "strides": STRIDES},
    }, path)


def export_onnx(path, example_input):
    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model, example_input, str(path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes=None,
        )


# ── Training loop ─────────────────────────────────────────────────────────────

example_x, _, _=to_batch(next(iter(train_dl)), device)
example_x=example_x[:1]

best_dice=-1.0
for ep in range(1, EPOCHS + 1):
    tr_loss, tr_dice=train_one_epoch()
    va_loss, va_dice=evaluate()
    print(f"Epoch {ep:03d}/{EPOCHS} | "
          f"tr_loss={tr_loss:.4f} tr_dice={tr_dice:.4f} | "
          f"va_loss={va_loss:.4f} va_dice={va_dice:.4f}")

    if va_dice > best_dice:
        best_dice=va_dice
        save_checkpoint(CKPT_DIR / "best.ckpt.pt", ep, best_dice)
        export_onnx(CKPT_DIR / "best.onnx", example_x)
        print(f"  ✓ saved best (dice={best_dice:.4f})")

print(f"\nDone. Best val dice: {best_dice:.4f}")
