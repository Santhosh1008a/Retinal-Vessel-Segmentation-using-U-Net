"""
download_drive.py - Helper script to organise the DRIVE dataset.

The DRIVE dataset must be downloaded manually from:
  https://drive.grand-challenge.org/

After downloading, extract and place the files so the folder structure matches:
    DRIVE/
    ├── training/
    │   ├── images/          ← 20 colour fundus photos (XX_training.tif)
    │   ├── 1st_manual/      ← Ground truth masks      (XX_manual1.gif)
    │   └── mask/            ← FOV masks                (XX_training_mask.gif)
    └── test/
        ├── images/          ← 20 colour fundus photos (XX_test.tif)
        ├── 1st_manual/      ← Ground truth masks
        └── mask/

Running this script will:
  1. Read from the raw DRIVE folder
  2. Convert GIF masks to PNG
  3. Split training data 80/20 into train/ and val/
  4. Copy test data into data/test/
"""

import os
import sys
import shutil
import random
import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image   # Needed to read GIF masks

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import src.config as cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
logger = logging.getLogger(__name__)


def convert_gif_to_png(src_path: str, dst_path: str):
    """Read a GIF mask and save as PNG (OpenCV cannot read GIF)."""
    img = Image.open(src_path).convert("L")   # Grayscale
    img.save(dst_path)


def prepare_drive_dataset(drive_root: str, val_ratio: float = 0.2, seed: int = cfg.SEED):
    """
    Organise raw DRIVE data into the project's data/ directory structure.

    Args:
        drive_root: Path to the extracted DRIVE dataset root folder.
        val_ratio : Fraction of training data to use for validation.
        seed      : Random seed for reproducible train/val split.
    """
    drive_root = Path(drive_root)

    # Verify structure
    train_img_src  = drive_root / "training" / "images"
    train_mask_src = drive_root / "training" / "1st_manual"
    test_img_src   = drive_root / "test"     / "images"
    test_mask_src  = drive_root / "test"    / "mask"

    for p in [train_img_src, train_mask_src, test_img_src, test_mask_src]:
        if not p.exists():
            raise FileNotFoundError(
                f"Expected DRIVE folder not found: {p}\n"
                "Make sure you extracted the DRIVE dataset correctly."
            )

    # Collect training images (sorted for reproducibility)
    train_imgs = sorted(train_img_src.glob("*.tif"))
    if not train_imgs:
        raise RuntimeError(f"No .tif images found in {train_img_src}")

    logger.info(f"Found {len(train_imgs)} training images.")

    # Train / Val split
    random.seed(seed)
    random.shuffle(train_imgs)
    split_idx  = int(len(train_imgs) * (1 - val_ratio))
    train_list = train_imgs[:split_idx]
    val_list   = train_imgs[split_idx:]

    logger.info(f"Split: {len(train_list)} train | {len(val_list)} val")

    # Create destination directories
    for d in [cfg.TRAIN_IMG_DIR, cfg.TRAIN_MASK_DIR,
              cfg.VAL_IMG_DIR,   cfg.VAL_MASK_DIR,
              cfg.TEST_IMG_DIR,  cfg.TEST_MASK_DIR]:
        Path(d).mkdir(parents=True, exist_ok=True)

    def copy_pair(img_path: Path, src_mask_dir: Path,
                  dst_img_dir: str, dst_mask_dir: str):
        """Copy one image and its corresponding mask to destination folders."""
        # Image (TIF → copy as-is)
        dst_img = Path(dst_img_dir) / img_path.name
        shutil.copy2(img_path, dst_img)

        # Mask — DRIVE stores masks as GIF; convert to PNG
        stem       = img_path.stem.replace("_training", "").replace("_test", "")
        mask_gif   = src_mask_dir / f"{stem}_manual1.gif"

        if not mask_gif.exists():
            # Try alternative naming convention
            mask_gifs = list(src_mask_dir.glob(f"{stem}*.gif"))
            if mask_gifs:
                mask_gif = mask_gifs[0]
            else:
                logger.warning(f"  Mask not found for: {img_path.name}")
                return

        dst_mask = Path(dst_mask_dir) / (img_path.stem + "_mask.png")
        convert_gif_to_png(str(mask_gif), str(dst_mask))

    # ── Copy train split ────────────────────────────────────────────
    logger.info("Copying training images...")
    for img_path in train_list:
        copy_pair(img_path, train_mask_src, cfg.TRAIN_IMG_DIR, cfg.TRAIN_MASK_DIR)

    # ── Copy val split ──────────────────────────────────────────────
    logger.info("Copying validation images...")
    for img_path in val_list:
        copy_pair(img_path, train_mask_src, cfg.VAL_IMG_DIR, cfg.VAL_MASK_DIR)

    # ── Copy test images ─────────────────────────────────────────────
    logger.info("Copying test images...")
    test_imgs = sorted(test_img_src.glob("*.tif"))
    for img_path in test_imgs:
        copy_pair(img_path, test_mask_src, cfg.TEST_IMG_DIR, cfg.TEST_MASK_DIR)

    logger.info("✓ DRIVE dataset prepared successfully!")
    logger.info(f"  Train: {len(list(Path(cfg.TRAIN_IMG_DIR).glob('*')))} images")
    logger.info(f"  Val  : {len(list(Path(cfg.VAL_IMG_DIR).glob('*')))} images")
    logger.info(f"  Test : {len(list(Path(cfg.TEST_IMG_DIR).glob('*')))} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare the DRIVE dataset for training."
    )
    parser.add_argument(
        "--drive-root", type=str, required=True,
        help="Path to the extracted DRIVE dataset root folder."
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.2,
        help="Fraction of training set to use as validation (default: 0.2)."
    )
    args = parser.parse_args()
    prepare_drive_dataset(args.drive_root, val_ratio=args.val_ratio)
