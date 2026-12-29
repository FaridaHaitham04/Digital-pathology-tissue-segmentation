"""
Step 1: Data Audit / EDA
========================
This script does not train any model. Its job is to answer questions we must
settle before writing a single line of deep learning code:

  1. Does every image have a matching mask? (image <-> label pairing)
  2. Are there duplicate images? (duplicates)
  3. How much of the image does the mask cover? Are any masks empty/wrong?
  4. Do the H&E stain colours differ between classes?
  5. How many images does each slide/patient have? (critical for splitting)

Outputs:
  outputs/tables/dataset_index.csv     -> table of every image and its paths
  outputs/tables/audit_summary.md      -> text report
  outputs/tables/mask_stats.csv        -> per-image mask statistics
  outputs/tables/class_counts.csv      -> images vs slides per class
  outputs/figures/fig1_class_distribution.png
  outputs/figures/fig2_samples_per_class.png
  outputs/figures/fig3_mask_ratio.png
  outputs/figures/fig4_mask_intensity.png
"""

import hashlib
import re
import sys
from collections import Counter

# The Windows terminal uses cp1256 and cannot print every character
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")  # write figures to disk without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from config import (
    CLASSES, DATA_ROOT, FIG_DIR, IMG_EXT, IMG_SIZE, MASK_THRESHOLD, TABLE_DIR,
)

plt.rcParams["figure.dpi"] = 110


# =====================================================================
# 1) Build the data index (each row = one image)
# =====================================================================
def build_index() -> pd.DataFrame:
    rows = []
    for cls in CLASSES:
        img_dir = DATA_ROOT / cls / "image"
        lbl_dir = DATA_ROOT / cls / "label"
        for img_path in sorted(img_dir.glob(f"*{IMG_EXT}")):
            lbl_path = lbl_dir / img_path.name
            rows.append(
                {
                    "class": cls,
                    "filename": img_path.name,
                    "image_path": str(img_path),
                    "label_path": str(lbl_path) if lbl_path.exists() else None,
                    # Slide id = everything before the last dash.
                    # Examples: GT2001837-1-400-001 / GTDC2100277-1-400-001 / GTxc2012436-2-400-001
                    #        -> GT2001837-1 / GTDC2100277-1 / GTXC2012436-2
                    # Uppercased because the same slide appears as both GTdc and GTDC
                    "slide_id": (
                        re.match(r"^(GT[A-Za-z]*\d+-\d+)", img_path.name).group(1).upper()
                        if re.match(r"^(GT[A-Za-z]*\d+-\d+)", img_path.name)
                        else img_path.stem.upper()
                    ),
                }
            )
    return pd.DataFrame(rows)


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =====================================================================
# 2) Audit
# =====================================================================
def main() -> None:
    df = build_index()
    report: list[str] = []
    add = report.append

    add("# Data Audit - EBHI-SEG\n")

    # ---------- 2.1 Basic counts ----------
    add("## 1) Counts\n")
    add(f"- Total images: **{len(df)}**")
    add(f"- Images without a mask: **{df['label_path'].isna().sum()}**")
    add(f"- Distinct slides/patients: **{df['slide_id'].nunique()}**\n")

    per_cls = (
        df.groupby("class")
        .agg(images=("filename", "size"), slides=("slide_id", "nunique"))
        .reindex(CLASSES)
    )
    per_cls["img_per_slide"] = (per_cls["images"] / per_cls["slides"]).round(2)
    add(per_cls.to_markdown())
    add("")

    # ---------- 2.2 Missing masks ----------
    lbl_only = []
    for cls in CLASSES:
        img_stems = {p.stem for p in (DATA_ROOT / cls / "image").glob(f"*{IMG_EXT}")}
        lbl_stems = {p.stem for p in (DATA_ROOT / cls / "label").glob(f"*{IMG_EXT}")}
        for s in sorted(lbl_stems - img_stems):
            lbl_only.append((cls, s))
        # images without a mask
        for s in sorted(img_stems - lbl_stems):
            add(f"- [WARN] image without mask: `{cls}/{s}`")
    if lbl_only:
        add(f"- [WARN] masks without an image: {lbl_only}")
    add("")

    # ---------- 2.3 Duplicates ----------
    # (a) file-level duplicates: exactly the same bytes
    df["md5"] = [file_md5(p) for p in df["image_path"]]
    dup_files = df[df.duplicated("md5", keep=False)].sort_values("md5")

    # (b) pixel-level duplicates: same pixels but re-encoded/re-saved
    df["px_hash"] = [
        hashlib.md5(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8).tobytes()).hexdigest()
        for p in df["image_path"]
    ]
    dup_px = df[df.duplicated("px_hash", keep=False)].sort_values("px_hash")

    add("## 2) Duplicates\n")
    add(f"- Byte-identical images: **{len(dup_files)}** "
        f"({dup_files['md5'].nunique()} groups)")
    add(f"- Pixel-identical images: **{len(dup_px)}** "
        f"({dup_px['px_hash'].nunique()} groups)\n")
    if len(dup_px):
        add("Examples of pixel-identical images:\n")
        add("| class | filename |")
        add("|---|---|")
        for _, r in dup_px.head(12).iterrows():
            add(f"| {r['class']} | `{r['filename']}` |")
        add("")

    # ---------- 2.4 Mask statistics ----------
    rows = []
    empty_or_full = []
    sizes = Counter()
    for _, r in df.iterrows():
        if pd.isna(r["label_path"]):
            continue
        m = np.asarray(Image.open(r["label_path"]))
        sizes[(m.shape[0], m.shape[1])] += 1
        fg = float((m > MASK_THRESHOLD).mean())
        rows.append({"class": r["class"], "filename": r["filename"],
                     "fg_ratio": fg, "raw_mean": float(m.mean()),
                     "raw_min": int(m.min()), "raw_max": int(m.max())})
        if fg < 0.01 or fg > 0.99:
            empty_or_full.append((r["class"], r["filename"], round(fg, 3)))

    mdf = pd.DataFrame(rows)
    add("## 3) Masks\n")
    add(f"- Observed mask sizes: {dict(sizes)}  (i.e. all {IMG_SIZE}x{IMG_SIZE}?)")
    add(f"- Near-empty (<1% fg) or near-full (>99%) masks: **{len(empty_or_full)}**")
    if empty_or_full:
        add(f"  - examples: {empty_or_full[:10]}")
    add("")
    # Per-class outlier table: these are images where the annotator either
    # labelled the whole image or labelled nothing. If there are many, the model
    # learns "predict all white" and the metrics become misleading.
    ext = mdf.groupby("class").apply(
        lambda g: pd.Series(
            {
                "fg=0": int((g["fg_ratio"] < 0.01).sum()),
                "fg=1": int((g["fg_ratio"] > 0.99).sum()),
                "total": len(g),
            }
        ),
        include_groups=False,
    ).reindex(CLASSES)
    add("Outlier masks per class (fg=0 means empty, fg=1 means the whole image is labelled):\n")
    add(ext.to_markdown())
    add("")
    add("Foreground (target region) ratio per class:\n")
    stat = (
        mdf.groupby("class")["fg_ratio"]
        .agg(["mean", "std", "min", "max"])
        .reindex(CLASSES)
        .round(3)
    )
    add(stat.to_markdown())
    add("")

    # ---------- 2.5 Image colours (staining) ----------
    color_rows = []
    for _, r in df.iterrows():
        a = np.asarray(Image.open(r["image_path"]).convert("RGB"), dtype=np.float32)
        color_rows.append(
            {"class": r["class"], "R": a[..., 0].mean(),
             "G": a[..., 1].mean(), "B": a[..., 2].mean(),
             "brightness": a.mean()}
        )
    cdf = pd.DataFrame(color_rows)
    add("## 4) Image colour / brightness (H&E staining)\n")
    add(cdf.groupby("class")[["R", "G", "B", "brightness"]]
        .mean().reindex(CLASSES).round(1).to_markdown())
    add("")

    # ================= Save =================
    df.to_csv(TABLE_DIR / "dataset_index.csv", index=False)
    mdf.to_csv(TABLE_DIR / "mask_stats.csv", index=False)
    per_cls.to_csv(TABLE_DIR / "class_counts.csv")
    (TABLE_DIR / "audit_summary.md").write_text("\n".join(report), encoding="utf-8")

    # ================= Figures =================
    # fig1: class distribution
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(CLASSES))
    ax.bar(x - 0.2, per_cls["images"], 0.4, label="images", color="#4C72B0")
    ax.bar(x + 0.2, per_cls["slides"], 0.4, label="slides (patients)", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(" ", "\n") for c in CLASSES], fontsize=8)
    ax.set_ylabel("count")
    ax.set_title("EBHI-SEG: images vs unique slides per class")
    ax.legend()
    for i, v in enumerate(per_cls["images"]):
        ax.text(i - 0.2, v, str(v), ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_class_distribution.png")
    plt.close(fig)

    # fig2: samples (image | mask | overlay) per class
    n_cls, n_col = len(CLASSES), 3
    fig, axes = plt.subplots(n_cls, n_col, figsize=(7, 2.1 * n_cls))
    for i, cls in enumerate(CLASSES):
        sub = df[(df["class"] == cls) & df["label_path"].notna()].sample(
            3, random_state=0
        )
        for j in range(3):
            r = sub.iloc[j % len(sub)]
            img = np.asarray(Image.open(r["image_path"]).convert("RGB"))
            msk = np.asarray(Image.open(r["label_path"])) > MASK_THRESHOLD
            if j == 0:
                axes[i, 0].imshow(img); axes[i, 0].set_ylabel(cls, fontsize=8)
            elif j == 1:
                axes[i, 1].imshow(msk, cmap="gray")
            else:
                ov = img.copy(); ov[msk] = [255, 0, 0]
                axes[i, 2].imshow(ov)
            for j2 in range(3):
                axes[i, j2].set_xticks([]); axes[i, j2].set_yticks([])
    axes[0, 0].set_title("image", fontsize=9)
    axes[0, 1].set_title("ground-truth mask", fontsize=9)
    axes[0, 2].set_title("overlay (red = fg)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_samples_per_class.png")
    plt.close(fig)

    # fig3: foreground ratio distribution per class
    fig, ax = plt.subplots(figsize=(9, 4))
    data = [mdf.loc[mdf["class"] == c, "fg_ratio"].values for c in CLASSES]
    bp = ax.boxplot(data, tick_labels=[c.replace(" ", "\n") for c in CLASSES],
                    patch_artist=True, showfliers=False)
    for b in bp["boxes"]:
        b.set_facecolor("#9ecae1")
    ax.set_ylabel("foreground ratio")
    ax.set_title("Mask foreground ratio per class (0 = empty, 1 = full)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_mask_ratio.png")
    plt.close(fig)

    # fig4: histogram of raw mask values
    sample = mdf.sample(min(300, len(mdf)), random_state=0)
    vals = []
    for _, r in sample.iterrows():
        p = df.loc[df["filename"] == r["filename"], "label_path"].iloc[0]
        vals.append(np.asarray(Image.open(p)).ravel())
    vals = np.concatenate(vals)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(vals, bins=64, color="#55A868")
    ax.set_yscale("log")
    ax.set_xlabel("raw pixel value in mask")
    ax.set_ylabel("count (log)")
    ax.set_title("Mask pixel values: two peaks => binary mask with soft edges")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_mask_intensity.png")
    plt.close(fig)

    # Quick summary in the terminal
    print("\n".join(report))


if __name__ == "__main__":
    main()
