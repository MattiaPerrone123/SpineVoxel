"""
Central configuration for SpineVoxel.
All paths, spacing constants, and label schema live here.
"""

from pathlib import Path

# ── Spacing ──────────────────────────────────────────────────────────────────
TARGET_SPACING=(1.0, 1.0, 1.0)   # (x, y, z) in mm — isotropic 1mm

# ── Volume shape (z, y, x) ───────────────────────────────────────────────────
TARGET_ZYX=(320, 320, 64)

# ── Intensity normalization ───────────────────────────────────────────────────
NORMALIZATION="zscore"   # "zscore" | "minmax"
WINSOR_LO=0.5
WINSOR_HI=99.5

# ── Label schema ──────────────────────────────────────────────────────────────
# Vertebrae : 1..N  (1=L5, 2=L4, 3=L3, …)
# Cord/canal: 100
# Discs     : 201.. (201=L5-S1, 202=L4-L5, …)
LABEL_VERTEBRA_MAX=99
LABEL_CORD=100
LABEL_DISC_MIN=201

# ── File filters ──────────────────────────────────────────────────────────────
IMAGE_INCLUDE="t2"       # keep only files with this substring
IMAGE_EXCLUDE="space"    # skip files with this substring
IMAGE_EXT="*.mha"
