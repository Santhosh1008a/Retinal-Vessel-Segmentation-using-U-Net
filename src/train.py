"""
train.py - Training loop for Retinal Vessel Segmentation U-Net.

Features:
  - One epoch train + one epoch validation functions
  - Early stopping to prevent overfitting
  - ReduceLROnPlateau scheduler
  - MLflow experiment tracking (parameters, metrics, model artifact)
  - Automatic checkpoint saving (best model + latest checkpoint)
  - Prediction sample visualization every N epochs
  - Training history dictionary returned for downstream plotting
"""

import os
import sys
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import mlflow
import mlflow.pytorch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.config as cfg
from src.utils import (
    save_checkpoint, compute_all_metrics,
    plot_training_curves, save_prediction_samples, create_directories
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  SINGLE EPOCH — TRAIN
# ─────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    scaler,                        # torch.cuda.amp.GradScaler (may be None on CPU)
) -> dict:
    """
    Run one full training epoch.

    Args:
        model    : U-Net model (on device).
        loader   : Training DataLoader.
        optimizer: Adam optimizer.
        criterion: BCEWithLogitsLoss.
        device   : 'cuda' or 'cpu'.
        scaler   : Mixed-precision gradient scaler (None on CPU).

    Returns:
        Dictionary with average 'loss', 'dice', 'iou', 'pixel_acc' for this epoch.
    """
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    running_iou  = 0.0
    running_acc  = 0.0

    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device,  non_blocking=True)

        # ── Forward pass (with optional AMP) ───────────────────────
        if scaler is not None:
            with torch.cuda.amp.autocast():
                preds = model(images)
                loss  = criterion(preds, masks)
        else:
            preds = model(images)
            loss  = criterion(preds, masks)

        # ── Backward pass ───────────────────────────────────────────
        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # ── Accumulate metrics ──────────────────────────────────────
        running_loss += loss.item()
        metrics = compute_all_metrics(preds.detach(), masks)
        running_dice += metrics["dice"]
        running_iou  += metrics["iou"]
        running_acc  += metrics["pixel_acc"]

        if (batch_idx + 1) % 5 == 0:
            logger.debug(
                f"  Batch [{batch_idx+1}/{len(loader)}] "
                f"Loss: {loss.item():.4f} | Dice: {metrics['dice']:.4f}"
            )

    n = len(loader)
    return {
        "loss"     : running_loss / n,
        "dice"     : running_dice / n,
        "iou"      : running_iou  / n,
        "pixel_acc": running_acc  / n,
    }


# ─────────────────────────────────────────────
#  SINGLE EPOCH — VALIDATION
# ─────────────────────────────────────────────

def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> dict:
    """
    Run one full validation epoch (no gradient computation).

    Args:
        model    : U-Net model (on device).
        loader   : Validation DataLoader.
        criterion: BCEWithLogitsLoss.
        device   : 'cuda' or 'cpu'.

    Returns:
        Dictionary with average 'loss', 'dice', 'iou', 'pixel_acc'.
    """
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    running_iou  = 0.0
    running_acc  = 0.0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks  = masks.to(device,  non_blocking=True)

            preds = model(images)
            loss  = criterion(preds, masks)

            running_loss += loss.item()
            metrics = compute_all_metrics(preds, masks)
            running_dice += metrics["dice"]
            running_iou  += metrics["iou"]
            running_acc  += metrics["pixel_acc"]

    n = len(loader)
    return {
        "loss"     : running_loss / n,
        "dice"     : running_dice / n,
        "iou"      : running_iou  / n,
        "pixel_acc": running_acc  / n,
    }


# ─────────────────────────────────────────────
#  FULL TRAINING PIPELINE
# ─────────────────────────────────────────────

def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str = cfg.DEVICE,
) -> dict:
    """
    Run the full training loop with MLflow tracking.

    Args:
        model       : U-Net model moved to device.
        train_loader: Training DataLoader.
        val_loader  : Validation DataLoader.
        device      : Compute device.

    Returns:
        history dict with lists: 'train_loss', 'val_loss',
        'train_dice', 'val_dice', 'train_iou', 'val_iou'.
    """
    create_directories()

    # ── Loss function ──────────────────────────────────────────────────
    # pos_weight can help with class imbalance (vessels are rare in images)
    # We keep it at 1 for simplicity; increase if vessel pixels are rare
    criterion = nn.BCEWithLogitsLoss()

    # ── Optimizer ──────────────────────────────────────────────────────
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.LEARNING_RATE,
        weight_decay=cfg.WEIGHT_DECAY,
    )

    # ── Learning rate scheduler ────────────────────────────────────────
    # Reduces LR when validation loss plateaus → helps escape local minima
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=cfg.LR_PATIENCE,
        factor=cfg.LR_FACTOR,
        min_lr=cfg.MIN_LR,
    )

    # ── Automatic Mixed Precision (AMP) ────────────────────────────────
    # AMP uses float16 for compute and float32 for accumulation → 2× speedup on GPU
    scaler = torch.cuda.amp.GradScaler() if device == "cuda" else None

    # ── History tracking ───────────────────────────────────────────────
    history = {
        "train_loss": [], "val_loss": [],
        "train_dice": [], "val_dice": [],
        "train_iou" : [], "val_iou" : [],
    }

    best_val_dice    = 0.0
    early_stop_count = 0

    # ── MLflow experiment ──────────────────────────────────────────────
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"unet_{time.strftime('%Y%m%d_%H%M%S')}"):

        # Log hyperparameters to MLflow
        mlflow.log_params({
            "epochs"       : cfg.NUM_EPOCHS,
            "batch_size"   : cfg.BATCH_SIZE,
            "learning_rate": cfg.LEARNING_RATE,
            "weight_decay" : cfg.WEIGHT_DECAY,
            "image_size"   : f"{cfg.IMAGE_HEIGHT}x{cfg.IMAGE_WIDTH}",
            "features"     : str(cfg.FEATURES),
            "dropout"      : cfg.DROPOUT,
            "optimizer"    : "Adam",
            "loss"         : "BCEWithLogitsLoss",
            "device"       : device,
        })

        logger.info(f"\n{'='*60}")
        logger.info("  Starting training...")
        logger.info(f"  Device : {device}")
        logger.info(f"  Epochs : {cfg.NUM_EPOCHS}")
        logger.info(f"{'='*60}\n")

        for epoch in range(1, cfg.NUM_EPOCHS + 1):
            epoch_start = time.time()

            # ── Train ─────────────────────────────────────────────────
            train_metrics = train_one_epoch(
                model, train_loader, optimizer, criterion, device, scaler
            )

            # ── Validate ──────────────────────────────────────────────
            val_metrics = validate_one_epoch(model, val_loader, criterion, device)

            # ── Scheduler step ────────────────────────────────────────
            scheduler.step(val_metrics["loss"])
            current_lr = optimizer.param_groups[0]["lr"]

            # ── Record history ────────────────────────────────────────
            history["train_loss"].append(train_metrics["loss"])
            history["val_loss"  ].append(val_metrics["loss"])
            history["train_dice"].append(train_metrics["dice"])
            history["val_dice"  ].append(val_metrics["dice"])
            history["train_iou" ].append(train_metrics["iou"])
            history["val_iou"   ].append(val_metrics["iou"])

            # ── Log to MLflow ──────────────────────────────────────────
            mlflow.log_metrics({
                "train_loss"     : train_metrics["loss"],
                "val_loss"       : val_metrics["loss"],
                "train_dice"     : train_metrics["dice"],
                "val_dice"       : val_metrics["dice"],
                "train_iou"      : train_metrics["iou"],
                "val_iou"        : val_metrics["iou"],
                "train_pixel_acc": train_metrics["pixel_acc"],
                "val_pixel_acc"  : val_metrics["pixel_acc"],
                "learning_rate"  : current_lr,
            }, step=epoch)

            epoch_time = time.time() - epoch_start

            # ── Console summary ────────────────────────────────────────
            logger.info(
                f"Epoch [{epoch:3d}/{cfg.NUM_EPOCHS}] "
                f"({epoch_time:.1f}s) | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Dice: {val_metrics['dice']:.4f} | "
                f"Val IoU: {val_metrics['iou']:.4f} | "
                f"LR: {current_lr:.2e}"
            )

            # ── Save best model ────────────────────────────────────────
            if val_metrics["dice"] > best_val_dice:
                best_val_dice = val_metrics["dice"]
                save_checkpoint(
                    {
                        "epoch"               : epoch,
                        "model_state_dict"    : model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_dice"            : best_val_dice,
                        "val_iou"             : val_metrics["iou"],
                        "config"              : {
                            "features"    : cfg.FEATURES,
                            "in_channels" : cfg.IMAGE_CHANNELS,
                            "out_channels": cfg.OUT_CHANNELS,
                        },
                    },
                    path=cfg.BEST_MODEL_PATH,
                )
                mlflow.log_metric("best_val_dice", best_val_dice, step=epoch)
                early_stop_count = 0
                logger.info(f"  ✓ New best model saved! Val Dice: {best_val_dice:.4f}")
            else:
                early_stop_count += 1

            # ── Save periodic checkpoint ───────────────────────────────
            if epoch % cfg.SAVE_EVERY_N_EPOCHS == 0:
                save_checkpoint(
                    {
                        "epoch"               : epoch,
                        "model_state_dict"    : model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "history"             : history,
                    },
                    path=cfg.LATEST_CHECKPOINT_PATH,
                )

            # ── Save prediction samples ────────────────────────────────
            if epoch % cfg.SAVE_EVERY_N_EPOCHS == 0:
                _save_val_samples(model, val_loader, device, epoch)

            # ── Early stopping ─────────────────────────────────────────
            if early_stop_count >= cfg.EARLY_STOPPING_PATIENCE:
                logger.info(
                    f"\nEarly stopping triggered after {epoch} epochs "
                    f"(no improvement for {cfg.EARLY_STOPPING_PATIENCE} epochs)."
                )
                break

        # ── Post-training ──────────────────────────────────────────────
        logger.info(f"\nTraining complete! Best Val Dice: {best_val_dice:.4f}")

        # Save training curves plot
        curves_path = os.path.join(cfg.PLOTS_DIR, "training_curves.png")
        plot_training_curves(history, save_path=curves_path)
        mlflow.log_artifact(curves_path)

        # Log final model to MLflow
        mlflow.pytorch.log_model(model, artifact_path="unet_model")

    return history


# ─────────────────────────────────────────────
#  HELPER — SAVE VALIDATION SAMPLES
# ─────────────────────────────────────────────

def _save_val_samples(model, val_loader, device, epoch):
    """
    Grab one batch from validation loader and save prediction visualizations.
    """
    model.eval()
    with torch.no_grad():
        images, masks = next(iter(val_loader))
        images = images.to(device)
        preds  = model(images)
    save_prediction_samples(images, masks, preds, epoch)
    model.train()
