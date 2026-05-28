"""
transforms.py - Image and mask augmentation/transformation pipeline.

Uses Albumentations for joint image+mask transformations (both image and mask
are always transformed identically, which is critical for segmentation tasks).

Key augmentations implemented:
  - Resize (always applied)
  - Horizontal and vertical flips
  - Random rotation
  - Brightness/contrast adjustment (image only)
  - Normalization
  - ToTensorV2 conversion
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.config as cfg


def get_train_transforms() -> A.Compose:
    """
    Build the training augmentation pipeline.

    For training we apply random geometric + photometric augmentations to
    improve the model's ability to generalize across different patient images
    and imaging conditions.

    Returns:
        Albumentations Compose object that accepts 'image' and 'mask' kwargs.
    """
    return A.Compose([
        # ── Spatial transforms (applied identically to image AND mask) ──
        A.Resize(height=cfg.IMAGE_HEIGHT, width=cfg.IMAGE_WIDTH, p=1.0),

        A.HorizontalFlip(p=cfg.HFLIP_PROB),
        A.VerticalFlip(p=cfg.VFLIP_PROB),

        A.Rotate(
            limit=cfg.ROTATE_LIMIT,   # Rotate by up to ±45°
            border_mode=0,            # Fill borders with constant black (0)
            p=0.4
        ),

        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.1,
            rotate_limit=15,
            border_mode=0,
            p=0.3,
        ),

        # ── Photometric transforms (image only — masks are unaffected) ──
        A.RandomBrightnessContrast(
            brightness_limit=cfg.BRIGHTNESS,
            contrast_limit=cfg.CONTRAST,
            p=0.4
        ),

        A.GaussianBlur(blur_limit=(3, 5), p=0.2),

        A.CLAHE(
            clip_limit=2.0,
            tile_grid_size=(8, 8),
            p=0.3,
        ),

        # ── Normalization & tensor conversion ──
        A.Normalize(mean=cfg.MEAN, std=cfg.STD),
        ToTensorV2(),   # Converts HxWxC numpy → CxHxW torch tensor
    ])


def get_val_transforms() -> A.Compose:
    """
    Build the validation/test transformation pipeline (no augmentation).

    Only resize, normalize, and convert to tensor are applied so that
    evaluation metrics reflect true performance without stochasticity.

    Returns:
        Albumentations Compose object.
    """
    return A.Compose([
        A.Resize(height=cfg.IMAGE_HEIGHT, width=cfg.IMAGE_WIDTH, p=1.0),
        A.Normalize(mean=cfg.MEAN, std=cfg.STD),
        ToTensorV2(),
    ])


def get_inference_transforms() -> A.Compose:
    """
    Build the inference pipeline for single custom images.

    Identical to validation transforms; no augmentation applied.

    Returns:
        Albumentations Compose object.
    """
    return A.Compose([
        A.Resize(height=cfg.IMAGE_HEIGHT, width=cfg.IMAGE_WIDTH, p=1.0),
        A.Normalize(mean=cfg.MEAN, std=cfg.STD),
        ToTensorV2(),
    ])
