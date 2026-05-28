"""
dataset.py - Custom PyTorch Dataset for the DRIVE retinal vessel segmentation dataset.

DRIVE Dataset Structure expected:
    data/
    ├── train/
    │   ├── images/    ← RGB retinal fundus images  (.tif or .png)
    │   └── masks/     ← Binary vessel masks         (.tif or .png)
    ├── val/
    │   ├── images/
    │   └── masks/
    └── test/
        ├── images/
        └── masks/

Dataset source: https://drive.grand-challenge.org/
  - 40 colour fundus photographs (20 train, 20 test)
  - Each image: 565 × 584 pixels
  - Manual vessel annotations by two human experts

Usage:
    from dataset import DriveDataset
    from transforms import get_train_transforms

    train_ds = DriveDataset(img_dir, mask_dir, transform=get_train_transforms())
"""

import os
import glob
import logging
from pathlib import Path
from typing import Tuple, Optional, Callable

import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.config as cfg

logger = logging.getLogger(__name__)


class DriveDataset(Dataset):
    """
    PyTorch Dataset for DRIVE retinal vessel segmentation.

    Each sample consists of:
        - image : RGB retinal fundus photograph → tensor (3, H, W)
        - mask  : Binary vessel map             → tensor (1, H, W)  values ∈ {0, 1}

    Args:
        img_dir  : Directory containing input images.
        mask_dir : Directory containing ground-truth masks.
        transform: Albumentations Compose pipeline to apply to each sample.
    """

    SUPPORTED_EXTS = ("*.tif", "*.tiff", "*.png", "*.jpg", "*.jpeg", "*.bmp")

    def __init__(self, img_dir: str, mask_dir: str,
                 transform: Optional[Callable] = None):
        self.img_dir   = Path(img_dir)
        self.mask_dir  = Path(mask_dir)
        self.transform = transform

        # Collect all image paths and sort for deterministic ordering
        self.image_paths = sorted(self._gather_files(self.img_dir))
        self.mask_paths  = sorted(self._gather_files(self.mask_dir))

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"No images found in {img_dir}. "
                "Please download the DRIVE dataset and run scripts/download_drive.py."
            )

        if len(self.image_paths) != len(self.mask_paths):
            raise RuntimeError(
                f"Image/mask count mismatch: "
                f"{len(self.image_paths)} images vs {len(self.mask_paths)} masks."
            )

        logger.info(
            f"DriveDataset initialized: {len(self.image_paths)} samples "
            f"from '{img_dir}'"
        )

    def _gather_files(self, directory: Path) -> list:
        """Return a flat list of all supported image files in a directory."""
        files = []
        for ext in self.SUPPORTED_EXTS:
            files.extend(directory.glob(ext))
        return [str(f) for f in files]

    def __len__(self) -> int:
        """Return total number of samples."""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load, preprocess, and return one (image, mask) pair.

        Args:
            idx: Sample index.

        Returns:
            image: Float tensor (3, H, W), normalized.
            mask : Float tensor (1, H, W), values ∈ {0.0, 1.0}.
        """
        # ── Load image (BGR → RGB) ──────────────────────────────────────
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"Could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)   # Convert to RGB

        # ── Load mask (grayscale) ───────────────────────────────────────
        mask_path = self.mask_paths[idx]
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise IOError(f"Could not read mask: {mask_path}")

        # ── Binarize mask ───────────────────────────────────────────────
        # DRIVE masks are stored as 0/255 → convert to 0/1 float
        mask = (mask > 127).astype(np.float32)

        # ── Apply augmentations ─────────────────────────────────────────
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]   # CxHxW float tensor
            mask  = augmented["mask"]    # HxW float tensor

        # Add channel dimension to mask: HxW → 1xHxW
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        return image.float(), mask.float()

    def get_sample_info(self, idx: int) -> dict:
        """Return metadata for a sample without loading tensors (useful for debugging)."""
        return {
            "index"     : idx,
            "image_path": self.image_paths[idx],
            "mask_path" : self.mask_paths[idx],
        }


# ─────────────────────────────────────────────
#  DATALOADER FACTORY
# ─────────────────────────────────────────────
def get_dataloaders(
    train_transform=None,
    val_transform=None,
    test_transform=None,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    Build train, validation, and optional test DataLoaders.

    Args:
        train_transform: Augmentation pipeline for training set.
        val_transform  : Transform pipeline for validation set.
        test_transform : Transform pipeline for test set (None → skip test loader).

    Returns:
        Tuple of (train_loader, val_loader, test_loader | None).
    """
    from src.transforms import get_train_transforms, get_val_transforms

    if train_transform is None:
        train_transform = get_train_transforms()
    if val_transform is None:
        val_transform = get_val_transforms()

    train_ds = DriveDataset(cfg.TRAIN_IMG_DIR, cfg.TRAIN_MASK_DIR, transform=train_transform)
    val_ds   = DriveDataset(cfg.VAL_IMG_DIR,   cfg.VAL_MASK_DIR,   transform=val_transform)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY and (cfg.DEVICE == "cuda"),
        drop_last=True,       # Drop incomplete last batch to stabilize BatchNorm
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=cfg.PIN_MEMORY and (cfg.DEVICE == "cuda"),
    )

    test_loader = None
    if os.path.exists(cfg.TEST_IMG_DIR) and len(os.listdir(cfg.TEST_IMG_DIR)) > 0:
        if test_transform is None:
            test_transform = get_val_transforms()
        test_ds = DriveDataset(cfg.TEST_IMG_DIR, cfg.TEST_MASK_DIR, transform=test_transform)
        test_loader = DataLoader(
            test_ds,
            batch_size=1,          # Process test images one at a time
            shuffle=False,
            num_workers=cfg.NUM_WORKERS,
        )

    logger.info(
        f"DataLoaders ready | Train: {len(train_ds)} samples | "
        f"Val: {len(val_ds)} samples"
    )
    return train_loader, val_loader, test_loader
