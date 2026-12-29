"""
Project configuration in one place.
Every other script imports from here, so a path or setting is changed only once.
"""

from pathlib import Path

# ---------- Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "dataset" / "EBHI-SEG"
OUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
CKPT_DIR = OUT_DIR / "checkpoints"
SPLIT_DIR = OUT_DIR / "splits"        # train/val/test.csv manifests

for _d in (OUT_DIR, FIG_DIR, TABLE_DIR, CKPT_DIR, SPLIT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------- Data ----------
IMG_EXT = ".png"          # all images share the same format
IMG_SIZE = 224            # every image is 224x224 (verified in the audit)
MASK_THRESHOLD = 127      # grayscale anti-aliased mask: > 127 is treated as foreground

# Class names exactly as they appear in the dataset folders
CLASSES = [
    "Adenocarcinoma",
    "High-grade IN",
    "Low-grade IN",
    "Normal",
    "Polyp",
    "Serrated adenoma",
]

# ---------- Splitting ----------
# Two-stage split with StratifiedGroupKFold:
#   - Stage 1: 20% of patients -> test       (n_splits = N_FOLDS)
#   - Stage 2: 20% of the rest -> validation (n_splits = VAL_FOLDS)
# Approximate result: 64% train / 16% val / 20% test
SEED = 42
N_FOLDS = 5
VAL_FOLDS = 5

# ---------- Evaluation ----------
EPS = 1e-6                # avoids division by zero in Dice/IoU
