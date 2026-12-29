"""
Step 2: Leakage-free data split (train / validation / test)
===========================================================
This file does one thing only: take the 2226 images, split them into three
groups, and save the split as three CSV files the rest of the project reads.

Two rules are enforced here:
  1) Split by slide_group (patient), never by image.
     Reason: images from the same patient are adjacent tiles of the same slide,
     so they look almost identical. If one tile is in train and another in test,
     the model has effectively "seen" the test sample and the score is fake.
  2) Stratified: each class keeps the same proportion in all three groups.

Outputs:
  outputs/splits/train.csv
  outputs/splits/validation.csv
  outputs/splits/test.csv
  outputs/splits/split_meta.json        (record: seed, sizes, fingerprints)
  outputs/tables/split_summary.md       (distribution table)
  outputs/figures/split_distribution.png
"""

import json
import re
import sys
from hashlib import md5

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from config import (
    CLASSES, DATA_ROOT, FIG_DIR, IMG_EXT, MASK_THRESHOLD,
    N_FOLDS, PROJECT_ROOT, SEED, SPLIT_DIR, TABLE_DIR, VAL_FOLDS,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
plt.rcParams["figure.dpi"] = 110

# Patient id from the filename: GT2001837-1-400-001.png -> GT2001837
# Only the numeric part is kept (without -1) so all slides of one patient stay together.
PATIENT_RE = re.compile(r"^(GT[A-Za-z]*\d+)")


# =====================================================================
# 1) Build the index: each row = one image + mask path + patient
# =====================================================================
def build_index() -> tuple[pd.DataFrame, list[str]]:
    rows, skipped = [], []

    for cls in CLASSES:
        for img_path in sorted((DATA_ROOT / cls / "image").glob(f"*{IMG_EXT}")):
            lbl_path = DATA_ROOT / cls / "label" / img_path.name
            if not lbl_path.exists():
                skipped.append(f"{cls}/{img_path.name}")
                continue

            m = PATIENT_RE.match(img_path.name)
            patient = m.group(1).upper() if m else img_path.stem.upper()

            # Foreground ratio: used later to flag "full" masks
            mask = np.asarray(Image.open(lbl_path))
            fg = float((mask > MASK_THRESHOLD).mean())

            rows.append(
                {
                    "category": cls,
                    "filename": img_path.name,
                    # sample_id is unique across classes (46 filenames repeat across classes)
                    "sample_id": f"{cls}_{img_path.stem}",
                    "slide_group": patient,
                    "image_path": img_path.relative_to(PROJECT_ROOT).as_posix(),
                    "mask_path": lbl_path.relative_to(PROJECT_ROOT).as_posix(),
                    "fg_ratio": fg,
                    "is_full_mask": fg > 0.99,
                }
            )
    return pd.DataFrame(rows), skipped


# =====================================================================
# 2) Two-stage split
# =====================================================================
def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ----- Stage 1: hold out 20% as test -----
    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    trainval_idx, test_idx = next(
        outer.split(df, y=df["category"], groups=df["slide_group"])
    )
    trainval = df.iloc[trainval_idx]
    test = df.iloc[test_idx]

    # ----- Stage 2: hold out 20% of the rest as validation -----
    #   (20% of the remaining 80% = 16% of the total)
    inner = StratifiedGroupKFold(n_splits=VAL_FOLDS, shuffle=True, random_state=SEED + 1)
    train_idx, val_idx = next(
        inner.split(trainval, y=trainval["category"], groups=trainval["slide_group"])
    )

    df = df.copy()
    df.loc[trainval.index[train_idx], "split"] = "train"
    df.loc[trainval.index[val_idx], "split"] = "validation"
    df.loc[test.index, "split"] = "test"
    return df


# =====================================================================
# 3) Verification: the most important part of this file
# =====================================================================
def verify(df: pd.DataFrame) -> dict:
    s = df["split"]
    groups = {name: set(df.loc[s == name, "slide_group"]) for name in s.unique()}

    # (a) no patient appears in more than one split
    overlaps = {
        "train&test": groups["train"] & groups["test"],
        "train&val": groups["train"] & groups["validation"],
        "val&test": groups["validation"] & groups["test"],
    }
    for name, inter in overlaps.items():
        assert not inter, f"Leakage! patient found in {name}: {sorted(inter)[:5]}"

    # (b) every image appears exactly once
    assert df["sample_id"].is_unique, "duplicate sample_id found"
    assert s.notna().all(), "some images have no split"

    # (c) every class must appear in every split
    counts = df.pivot_table(index="category", columns="split",
                            values="sample_id", aggfunc="count").fillna(0)
    for split in ("train", "validation", "test"):
        assert (counts[split] > 0).all(), f"empty class in {split}"

    # (d) each class proportion stays close to the overall proportion (+-5pp)
    overall = df["category"].value_counts(normalize=True)
    for split in ("train", "validation", "test"):
        part = df[s == split]["category"].value_counts(normalize=True)
        diff = (part.reindex(overall.index).fillna(0) - overall).abs()
        assert (diff < 0.05).all(), f"class distribution is not balanced in {split}: {diff}"

    return {
        "groups": {k: len(v) for k, v in groups.items()},
        "overlap": sum(len(v) for v in overlaps.values()),
    }


# =====================================================================
# 4) Save + plot + report
# =====================================================================
def save(df: pd.DataFrame) -> dict:
    order = ["category", "filename", "sample_id", "slide_group",
             "image_path", "mask_path", "fg_ratio", "is_full_mask"]

    sizes = {}
    for split in ["train", "validation", "test"]:
        part = df[df["split"] == split][order]
        part.to_csv(SPLIT_DIR / f"{split}.csv", index=False)
        sizes[split] = len(part)

    # fingerprint: a stable hash per split, proving the split is reproducible
    fingerprint = {
        split: md5("\n".join(sorted(df.loc[df["split"] == split, "sample_id"]))
                   .encode()).hexdigest()[:16]
        for split in sizes
    }

    meta = {
        "seed": SEED,
        "n_folds": N_FOLDS,
        "val_folds": VAL_FOLDS,
        "total_images": int(len(df)),
        "total_groups": int(df["slide_group"].nunique()),
        "sizes": sizes,
        "fractions": {k: round(v / len(df), 4) for k, v in sizes.items()},
        "fingerprint": fingerprint,
        "class_counts": df.pivot_table(index="category", columns="split",
                                       values="sample_id", aggfunc="count")
                           .fillna(0).astype(int).to_dict(),
    }
    (SPLIT_DIR / "split_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def save_summary(df: pd.DataFrame) -> None:
    tab = df.pivot_table(index="category", columns="split",
                         values="sample_id", aggfunc="count").fillna(0).astype(int)
    tab = tab[["train", "validation", "test"]].reindex(CLASSES)
    tab.loc["TOTAL"] = tab.sum()

    full = df[df["is_full_mask"]].pivot_table(
        index="category", columns="split", values="sample_id", aggfunc="count"
    ).reindex(index=CLASSES, columns=["train", "validation", "test"]).fillna(0).astype(int)

    lines = [
        "# Split Summary - EBHI-SEG\n",
        f"- Seed: `{SEED}` | 2226 images | {df['slide_group'].nunique()} patients",
        "- Method: StratifiedGroupKFold (split by patient, balanced by class)\n",
        "## Images per split\n",
        tab.to_markdown(),
        "",
        "## Class proportion inside each split\n",
        (tab.drop("TOTAL") / tab.drop("TOTAL").sum()).round(3).to_markdown(),
        "",
        "## Full masks (fg > 0.99) - they inflate Dice if not excluded from evaluation\n",
        full.to_markdown(),
    ]
    (TABLE_DIR / "split_summary.md").write_text("\n".join(lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 4))
    tab.drop("TOTAL").plot(kind="bar", ax=ax,
                           color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_title("Images per class in each split")
    ax.set_ylabel("images")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "split_distribution.png")
    plt.close(fig)


# =====================================================================
def main() -> None:
    print("=" * 70)
    print("Building index...")
    df, skipped = build_index()
    print(f"  images with a mask: {len(df)}   |   images without a mask (skipped): {len(skipped)}")
    if skipped:
        print(f"  {skipped}")
    print(f"  patients (slide_group): {df['slide_group'].nunique()}")

    print("\nSplitting...")
    df = assign_splits(df)

    print("Checking for leakage...")
    checks = verify(df)
    print(f"  train/val/test patients: {checks['groups']}")
    print(f"  cross-split overlap: {checks['overlap']}  [OK]")

    meta = save(df)
    save_summary(df)

    print("\nFinal result:")
    for split in ["train", "validation", "test"]:
        n = meta["sizes"][split]
        print(f"  {split:11s} {n:5d} images  ({meta['fractions'][split]:.1%})"
              f"   patients={checks['groups'][split]}")

    print("\nPer-class distribution:")
    tab = df.pivot_table(index="category", columns="split",
                         values="sample_id", aggfunc="count").fillna(0).astype(int)
    print(tab[["train", "validation", "test"]].to_string())

    print(f"\nSaved to: {SPLIT_DIR}")
    print("fingerprint:", meta["fingerprint"])


if __name__ == "__main__":
    main()
