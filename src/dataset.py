"""
PyTorch Dataset for EBHI-Seg.

Reads the split manifests produced by 01_make_splits.py and returns
(image, mask) tensors ready for a DataLoader.

Design choices:
- Images are loaded from the original PNG files (no .npy cache).
- Masks are binarized with MASK_THRESHOLD (> 127 => foreground).
- Augmentation is applied on-the-fly and only when augment=True.
  Geometric transforms are applied to image and mask together;
  color jitter is applied to the image only.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

try:
    from config import IMG_SIZE, MASK_THRESHOLD, PROJECT_ROOT, SPLIT_DIR
except ModuleNotFoundError:
    from src.config import IMG_SIZE, MASK_THRESHOLD, PROJECT_ROOT, SPLIT_DIR


class EBHIDataset(Dataset):
    """EBHI-Seg binary segmentation dataset.

    Args:
        split: One of "train", "validation", "test", or a path to a CSV file.
        augment: Whether to apply random augmentation. Defaults to True for
            train and False for validation/test.
        return_meta: When True, __getitem__ also returns a metadata dict with
            sample_id, category, and is_full_mask (useful for evaluation).
    """

    def __init__(
        self,
        split: str = "train",
        augment: bool | None = None,
        return_meta: bool = False,
    ) -> None:
        self.split = split
        self.csv_path = self._resolve_split_path(split)
        self.df = pd.read_csv(self.csv_path).reset_index(drop=True)
        self.augment = (split == "train") if augment is None else bool(augment)
        self.return_meta = return_meta

        required = {"image_path", "mask_path", "category", "sample_id", "is_full_mask"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"Split CSV is missing columns: {sorted(missing)}")

    @staticmethod
    def _resolve_split_path(split: str) -> Path:
        candidate = Path(split)
        if candidate.suffix.lower() == ".csv":
            return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)
        return SPLIT_DIR / f"{split}.csv"

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        image = self._load_image(row["image_path"])
        mask = self._load_mask(row["mask_path"])

        if self.augment:
            image, mask = self._apply_augmentation(image, mask)

        image_t = self._image_to_tensor(image)
        mask_t = self._mask_to_tensor(mask)

        if self.return_meta:
            meta = {
                "sample_id": row["sample_id"],
                "category": row["category"],
                "is_full_mask": bool(row["is_full_mask"]),
                "fg_ratio": float(row["fg_ratio"]),
            }
            return image_t, mask_t, meta
        return image_t, mask_t

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load_image(self, rel_path: str) -> Image.Image:
        path = PROJECT_ROOT / rel_path
        with Image.open(path) as img:
            return img.convert("RGB")

    def _load_mask(self, rel_path: str) -> Image.Image:
        path = PROJECT_ROOT / rel_path
        with Image.open(path) as img:
            return img.convert("L")

    # ------------------------------------------------------------------
    # Augmentation (train only by default)
    # ------------------------------------------------------------------
    def _apply_augmentation(self, image: Image.Image, mask: Image.Image):
        # Horizontal flip
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        # Vertical flip
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

        # Random 90-degree rotation
        k = random.randint(0, 3)
        if k:
            angle = k * 90
            image = image.rotate(angle, expand=False)
            mask = mask.rotate(angle, expand=False)

        # Random crop then resize back to the original size
        if random.random() < 0.5:
            image, mask = self._random_crop(image, mask, scale_min=0.85, scale_max=1.0)

        # Color jitter (image only; mask must remain unchanged)
        image = self._color_jitter(
            image,
            brightness=0.2,
            contrast=0.2,
            saturation=0.1,
        )

        return image, mask

    @staticmethod
    def _random_crop(
        image: Image.Image,
        mask: Image.Image,
        scale_min: float = 0.85,
        scale_max: float = 1.0,
    ):
        w, h = image.size
        scale = random.uniform(scale_min, scale_max)
        crop_w = max(1, int(round(w * scale)))
        crop_h = max(1, int(round(h * scale)))
        if crop_w == w and crop_h == h:
            return image, mask

        left = random.randint(0, w - crop_w)
        top = random.randint(0, h - crop_h)
        box = (left, top, left + crop_w, top + crop_h)

        image = image.crop(box).resize((w, h), Image.BILINEAR)
        # Nearest-neighbor preserves binary labels after resize.
        mask = mask.crop(box).resize((w, h), Image.NEAREST)
        return image, mask

    @staticmethod
    def _color_jitter(
        image: Image.Image,
        brightness: float = 0.0,
        contrast: float = 0.0,
        saturation: float = 0.0,
    ) -> Image.Image:
        if brightness > 0:
            factor = random.uniform(max(0.0, 1.0 - brightness), 1.0 + brightness)
            image = ImageEnhance.Brightness(image).enhance(factor)
        if contrast > 0:
            factor = random.uniform(max(0.0, 1.0 - contrast), 1.0 + contrast)
            image = ImageEnhance.Contrast(image).enhance(factor)
        if saturation > 0:
            factor = random.uniform(max(0.0, 1.0 - saturation), 1.0 + saturation)
            image = ImageEnhance.Color(image).enhance(factor)
        return image

    # ------------------------------------------------------------------
    # Tensor conversion
    # ------------------------------------------------------------------
    @staticmethod
    def _image_to_tensor(image: Image.Image) -> torch.Tensor:
        arr = np.asarray(image, dtype=np.float32) / 255.0
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected RGB image with 3 channels, got shape {arr.shape}")
        arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
        return torch.from_numpy(arr.copy())

    @staticmethod
    def _mask_to_tensor(mask: Image.Image) -> torch.Tensor:
        arr = np.asarray(mask, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected grayscale mask, got shape {arr.shape}")
        binary = (arr > MASK_THRESHOLD).astype(np.float32)
        return torch.from_numpy(binary).unsqueeze(0)  # (1, H, W)


def _smoke_test() -> None:
    """Quick sanity check for shapes, ranges, and augmentation behavior."""
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("=== EBHIDataset smoke test ===")
    for split in ["train", "validation", "test"]:
        ds = EBHIDataset(split=split, return_meta=True)
        image, mask, meta = ds[0]
        print(f"\n[{split}] size={len(ds)}")
        print(f"  image: shape={tuple(image.shape)} dtype={image.dtype} "
              f"min={image.min():.3f} max={image.max():.3f}")
        print(f"  mask:  shape={tuple(mask.shape)} dtype={mask.dtype} "
              f"unique={torch.unique(mask).tolist()}")
        print(f"  meta:  category={meta['category']} is_full_mask={meta['is_full_mask']}")

        assert image.shape == (3, IMG_SIZE, IMG_SIZE)
        assert mask.shape == (1, IMG_SIZE, IMG_SIZE)
        assert image.min() >= 0.0 and image.max() <= 1.0
        assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})

    # Check that train augmentation produces variation.
    ds_aug = EBHIDataset("train", augment=True)
    ds_plain = EBHIDataset("train", augment=False)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    x_aug, _ = ds_aug[0]
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    x_plain, _ = ds_plain[0]
    # Not guaranteed to differ on every sample/seed, but usually does.
    changed = not torch.equal(x_aug, x_plain)
    print(f"\n[augmentation] train sample changed when augment=True: {changed}")

    # Check that validation has no augmentation by default.
    assert EBHIDataset("validation").augment is False
    assert EBHIDataset("test").augment is False
    assert EBHIDataset("train").augment is True
    print("[defaults] train augment=True, val/test augment=False")

    print("\nSmoke test passed.")


if __name__ == "__main__":
    _smoke_test()
