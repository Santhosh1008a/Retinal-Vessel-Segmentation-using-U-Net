"""
utils.py - Utility functions for training, evaluation, and visualization.

Includes:
  - Directory setup
  - Seed fixing for reproducibility
  - Metric computation (Dice, IoU, Pixel Accuracy)
  - Checkpoint save/load helpers
  - Loss/metric curve plotting
  - Prediction sample saving
  - Confusion matrix generation
"""

import os
import random
import logging
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import cv2

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.config as cfg

# ─────────────────────────────────────────────
#  LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  DIRECTORY HELPERS
# ─────────────────────────────────────────────
def create_directories():
    """
    Create all required project directories if they do not already exist.
    Call this once at the start of training or inference.
    """
    dirs = [
        cfg.SAVED_MODELS_DIR,
        cfg.OUTPUTS_DIR,
        cfg.LOGS_DIR,
        cfg.PRED_DIR,
        cfg.PLOTS_DIR,
        cfg.TRAIN_IMG_DIR,
        cfg.TRAIN_MASK_DIR,
        cfg.VAL_IMG_DIR,
        cfg.VAL_MASK_DIR,
        cfg.TEST_IMG_DIR,
        cfg.TEST_MASK_DIR,
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    logger.info("All project directories are ready.")


# ─────────────────────────────────────────────
#  REPRODUCIBILITY
# ─────────────────────────────────────────────
def set_seed(seed: int = cfg.SEED):
    """
    Fix random seeds for Python, NumPy, and PyTorch to ensure reproducibility.

    Args:
        seed: Integer seed value (default from config).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Make cuDNN deterministic (may slow training slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Random seed set to {seed}.")


# ─────────────────────────────────────────────
#  METRICS
# ─────────────────────────────────────────────
def dice_coefficient(preds: torch.Tensor, targets: torch.Tensor,
                     threshold: float = cfg.THRESHOLD, smooth: float = 1e-6) -> float:
    """
    Compute the Dice Similarity Coefficient (DSC) between predictions and targets.

    DSC = 2 * |A ∩ B| / (|A| + |B|)
    DSC = 1 means perfect overlap; 0 means no overlap.

    Args:
        preds  : Raw logits or probabilities tensor (N, 1, H, W).
        targets: Binary ground-truth masks tensor (N, 1, H, W).
        threshold: Sigmoid threshold to binarize predictions.
        smooth : Laplace smoothing to avoid division by zero.

    Returns:
        Scalar Dice score (float, range [0, 1]).
    """
    # Apply sigmoid if the model outputs raw logits
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()

    # Flatten along spatial dimensions for element-wise comparison
    preds   = preds.view(-1)
    targets = targets.view(-1)

    intersection = (preds * targets).sum()
    dice = (2.0 * intersection + smooth) / (preds.sum() + targets.sum() + smooth)
    return dice.item()


def iou_score(preds: torch.Tensor, targets: torch.Tensor,
              threshold: float = cfg.THRESHOLD, smooth: float = 1e-6) -> float:
    """
    Compute Intersection over Union (IoU / Jaccard index).

    IoU = |A ∩ B| / |A ∪ B|

    Args:
        preds  : Raw logits tensor (N, 1, H, W).
        targets: Binary ground-truth masks tensor (N, 1, H, W).
        threshold: Binarization threshold.
        smooth : Smoothing constant.

    Returns:
        Scalar IoU score (float, range [0, 1]).
    """
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()

    preds   = preds.view(-1)
    targets = targets.view(-1)

    intersection = (preds * targets).sum()
    union        = preds.sum() + targets.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou.item()


def pixel_accuracy(preds: torch.Tensor, targets: torch.Tensor,
                   threshold: float = cfg.THRESHOLD) -> float:
    """
    Compute pixel-level accuracy: fraction of correctly classified pixels.

    Args:
        preds  : Raw logits tensor (N, 1, H, W).
        targets: Binary ground-truth masks tensor (N, 1, H, W).
        threshold: Binarization threshold.

    Returns:
        Scalar accuracy (float, range [0, 1]).
    """
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()
    correct = (preds == targets).float().sum()
    total   = targets.numel()
    return (correct / total).item()


def compute_all_metrics(preds: torch.Tensor, targets: torch.Tensor) -> dict:
    """
    Compute Dice, IoU, and Pixel Accuracy in one call.

    Returns:
        Dictionary with keys: 'dice', 'iou', 'pixel_acc'.
    """
    return {
        "dice"      : dice_coefficient(preds, targets),
        "iou"       : iou_score(preds, targets),
        "pixel_acc" : pixel_accuracy(preds, targets),
    }


# ─────────────────────────────────────────────
#  CHECKPOINT HELPERS
# ─────────────────────────────────────────────
def save_checkpoint(state: dict, path: str):
    """
    Save a model checkpoint dictionary to disk.

    Args:
        state: Dictionary containing model state, optimizer state, epoch, etc.
        path : Full file path where the checkpoint will be saved.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    logger.info(f"Checkpoint saved → {path}")


def load_checkpoint(path: str, model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer = None) -> dict:
    """
    Load a model checkpoint from disk.

    Args:
        path     : Full file path of the saved checkpoint.
        model    : PyTorch model to load weights into.
        optimizer: (Optional) Optimizer to restore state into.

    Returns:
        The full checkpoint dictionary.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=cfg.DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(f"Model weights loaded from {path} (epoch {checkpoint.get('epoch', '?')})")

    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info("Optimizer state restored.")

    return checkpoint


# ─────────────────────────────────────────────
#  VISUALIZATION — TRAINING CURVES
# ─────────────────────────────────────────────
def plot_training_curves(history: dict, save_path: str = None):
    """
    Plot and optionally save training/validation loss and metric curves.

    Args:
        history  : Dictionary with lists: 'train_loss', 'val_loss',
                   'train_dice', 'val_dice', 'train_iou', 'val_iou'.
        save_path: File path to save the figure. If None, displays interactively.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Training History — Retinal Vessel Segmentation", fontsize=14, fontweight="bold")

    # --- Loss ---
    axes[0].plot(epochs, history["train_loss"], "b-o", markersize=3, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"],   "r-o", markersize=3, label="Val Loss")
    axes[0].set_title("Loss (BCEWithLogitsLoss)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)

    # --- Dice ---
    axes[1].plot(epochs, history["train_dice"], "b-o", markersize=3, label="Train Dice")
    axes[1].plot(epochs, history["val_dice"],   "r-o", markersize=3, label="Val Dice")
    axes[1].set_title("Dice Coefficient")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Score")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    # --- IoU ---
    axes[2].plot(epochs, history["train_iou"], "b-o", markersize=3, label="Train IoU")
    axes[2].plot(epochs, history["val_iou"],   "r-o", markersize=3, label="Val IoU")
    axes[2].set_title("IoU Score")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("IoU")
    axes[2].set_ylim(0, 1)
    axes[2].legend()
    axes[2].grid(True, alpha=0.4)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Training curves saved → {save_path}")
    else:
        plt.show()

    plt.close()


# ─────────────────────────────────────────────
#  VISUALIZATION — PREDICTION SAMPLES
# ─────────────────────────────────────────────
def save_prediction_samples(images, masks, preds, epoch: int, num_samples: int = 4):
    """
    Save a grid of (image | ground-truth mask | predicted mask) for visual inspection.

    Args:
        images     : Batch of input images as tensors (N, C, H, W).
        masks      : Batch of ground-truth masks as tensors (N, 1, H, W).
        preds      : Batch of raw model logits as tensors (N, 1, H, W).
        epoch      : Current epoch number (used in filename).
        num_samples: How many samples to visualize from the batch.
    """
    preds_bin = (torch.sigmoid(preds) > cfg.THRESHOLD).float()

    n = min(num_samples, images.size(0))
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]  # Ensure 2-D axes array

    fig.suptitle(f"Prediction Samples — Epoch {epoch}", fontsize=13, fontweight="bold")

    col_titles = ["Input Image", "Ground Truth Mask", "Predicted Mask"]
    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=11)

    for i in range(n):
        # Denormalize image for display
        img = images[i].cpu().permute(1, 2, 0).numpy()
        img = (img * np.array(cfg.STD) + np.array(cfg.MEAN)).clip(0, 1)

        gt_mask   = masks[i].cpu().squeeze().numpy()
        pred_mask = preds_bin[i].cpu().squeeze().numpy()

        axes[i, 0].imshow(img)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(gt_mask, cmap="gray")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(pred_mask, cmap="gray")
        axes[i, 2].axis("off")

    plt.tight_layout()
    save_path = os.path.join(cfg.PRED_DIR, f"epoch_{epoch:03d}_samples.png")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info(f"Prediction samples saved → {save_path}")


# ─────────────────────────────────────────────
#  VISUALIZATION — CONFUSION MATRIX
# ─────────────────────────────────────────────
def plot_confusion_matrix(preds: torch.Tensor, targets: torch.Tensor,
                          save_path: str = None, threshold: float = cfg.THRESHOLD):
    """
    Compute and plot the pixel-level binary confusion matrix.

    Rows → Actual  (0=Background, 1=Vessel)
    Cols → Predicted

    Args:
        preds     : Raw logits tensor (N, 1, H, W).
        targets   : Binary ground-truth mask tensor (N, 1, H, W).
        save_path : File path to save the figure.
        threshold : Binarization threshold.
    """
    preds_bin = (torch.sigmoid(preds) > threshold).long()

    y_true = targets.view(-1).cpu().numpy()
    y_pred = preds_bin.view(-1).cpu().numpy()

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=["Background", "Vessel"])

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Pixel-Level Confusion Matrix", fontsize=12, fontweight="bold")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Confusion matrix saved → {save_path}")
    else:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────
#  IMAGE HELPERS
# ─────────────────────────────────────────────
def overlay_mask_on_image(image: np.ndarray, mask: np.ndarray,
                          alpha: float = 0.5, color: tuple = (0, 255, 0)) -> np.ndarray:
    """
    Overlay a binary segmentation mask on a BGR image with a chosen color.

    Args:
        image : Input BGR image as numpy array (H, W, 3), uint8.
        mask  : Binary mask as numpy array (H, W), values in {0, 1} or {0, 255}.
        alpha : Transparency for the overlay (0=fully transparent, 1=fully opaque).
        color : BGR color for the vessel overlay.

    Returns:
        BGR image with mask overlaid.
    """
    # Ensure mask is uint8 binary
    mask_bin = (mask > 0.5).astype(np.uint8) * 255
    colored_mask = np.zeros_like(image, dtype=np.uint8)
    colored_mask[mask_bin > 0] = color

    output = cv2.addWeighted(image, 1.0, colored_mask, alpha, 0)
    return output
