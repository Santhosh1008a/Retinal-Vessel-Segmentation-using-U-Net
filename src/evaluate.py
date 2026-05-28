"""
evaluate.py - Comprehensive evaluation of trained U-Net on test/val set.

Computes:
  - Dice Coefficient (per batch + overall average)
  - IoU / Jaccard Index
  - Pixel Accuracy
  - Pixel-level Confusion Matrix
  - Per-image metric CSV report

Usage:
    python -m src.evaluate --checkpoint saved_models/best_model.pth
"""

import os
import sys
import argparse
import logging
import csv
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.config as cfg
from src.model import build_model
from src.dataset import DriveDataset, get_dataloaders
from src.transforms import get_val_transforms
from src.utils import (
    load_checkpoint, compute_all_metrics,
    plot_confusion_matrix, save_prediction_samples
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  [%(levelname)s]  %(message)s")


def evaluate(
    model: nn.Module,
    loader,
    device: str = cfg.DEVICE,
    split_name: str = "Test",
    save_confusion_matrix: bool = True,
) -> dict:
    """
    Evaluate the model on a DataLoader and compute aggregate metrics.

    Args:
        model               : Trained U-Net (on device).
        loader              : DataLoader for evaluation split.
        device              : Compute device.
        split_name          : Label for logging (e.g., 'Val', 'Test').
        save_confusion_matrix: Whether to generate and save confusion matrix plot.

    Returns:
        Dictionary with aggregate metrics:
            'dice', 'iou', 'pixel_acc', 'loss'
    """
    model.eval()
    criterion = nn.BCEWithLogitsLoss()

    all_loss  = []
    all_dice  = []
    all_iou   = []
    all_acc   = []

    all_preds   = []
    all_targets = []

    per_image_records = []

    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(loader):
            images = images.to(device)
            masks  = masks.to(device)

            preds = model(images)
            loss  = criterion(preds, masks)

            metrics = compute_all_metrics(preds, masks)

            all_loss.append(loss.item())
            all_dice.append(metrics["dice"])
            all_iou .append(metrics["iou"])
            all_acc .append(metrics["pixel_acc"])

            # Accumulate for global confusion matrix
            all_preds.append(preds.detach().cpu())
            all_targets.append(masks.detach().cpu())

            # Per-image records (for batch_size=1 test loader)
            for i in range(images.size(0)):
                img_metrics = compute_all_metrics(
                    preds[i:i+1], masks[i:i+1]
                )
                per_image_records.append({
                    "image_idx": batch_idx * loader.batch_size + i,
                    "dice"     : img_metrics["dice"],
                    "iou"      : img_metrics["iou"],
                    "pixel_acc": img_metrics["pixel_acc"],
                })

    # ── Aggregate metrics ──────────────────────────────────────────
    results = {
        "loss"     : float(np.mean(all_loss)),
        "dice"     : float(np.mean(all_dice)),
        "iou"      : float(np.mean(all_iou)),
        "pixel_acc": float(np.mean(all_acc)),
        "dice_std" : float(np.std(all_dice)),
        "iou_std"  : float(np.std(all_iou)),
    }

    # ── Print report ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  {split_name} Set Evaluation Results")
    print("=" * 60)
    print(f"  Loss              : {results['loss']:.4f}")
    print(f"  Dice Coefficient  : {results['dice']:.4f} ± {results['dice_std']:.4f}")
    print(f"  IoU Score         : {results['iou']:.4f} ± {results['iou_std']:.4f}")
    print(f"  Pixel Accuracy    : {results['pixel_acc']*100:.2f}%")
    print("=" * 60 + "\n")

    # ── Save per-image CSV ─────────────────────────────────────────
    csv_path = os.path.join(cfg.OUTPUTS_DIR, f"{split_name.lower()}_per_image_metrics.csv")
    _save_per_image_csv(per_image_records, csv_path)

    # ── Confusion matrix ───────────────────────────────────────────
    if save_confusion_matrix:
        all_preds_cat   = torch.cat(all_preds,   dim=0)
        all_targets_cat = torch.cat(all_targets, dim=0)
        cm_path = os.path.join(
            cfg.PLOTS_DIR, f"{split_name.lower()}_confusion_matrix.png"
        )
        plot_confusion_matrix(all_preds_cat, all_targets_cat, save_path=cm_path)

    return results


def _save_per_image_csv(records: list, csv_path: str):
    """Save per-image metrics to a CSV file for detailed analysis."""
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_idx", "dice", "iou", "pixel_acc"])
        writer.writeheader()
        writer.writerows(records)
    logger.info(f"Per-image metrics saved → {csv_path}")


def evaluate_from_checkpoint(checkpoint_path: str, split: str = "test"):
    """
    Load a checkpoint and run evaluation on a data split.

    Args:
        checkpoint_path: Path to saved .pth checkpoint file.
        split          : One of 'train', 'val', 'test'.
    """
    device = cfg.DEVICE
    logger.info(f"Loading model from: {checkpoint_path}")

    model = build_model(device=device)
    load_checkpoint(checkpoint_path, model)

    transform = get_val_transforms()

    if split == "val":
        dataset = DriveDataset(cfg.VAL_IMG_DIR, cfg.VAL_MASK_DIR, transform=transform)
    elif split == "test":
        dataset = DriveDataset(cfg.TEST_IMG_DIR, cfg.TEST_MASK_DIR, transform=transform)
    else:
        dataset = DriveDataset(cfg.TRAIN_IMG_DIR, cfg.TRAIN_MASK_DIR, transform=transform)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
    )

    results = evaluate(model, loader, device=device, split_name=split.capitalize())
    return results


# ─────────────────────────────────────────────
#  CLI ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate U-Net on retinal vessel segmentation.")
    parser.add_argument(
        "--checkpoint", type=str, default=cfg.BEST_MODEL_PATH,
        help="Path to model checkpoint (.pth file)."
    )
    parser.add_argument(
        "--split", type=str, default="test", choices=["train", "val", "test"],
        help="Dataset split to evaluate on."
    )
    args = parser.parse_args()
    evaluate_from_checkpoint(args.checkpoint, split=args.split)
