"""
predict.py - Inference on a single custom retinal image.

Given a path to a retinal fundus image, this script:
  1. Loads the trained U-Net checkpoint
  2. Preprocesses the image (resize, normalize)
  3. Runs forward pass
  4. Post-processes the binary mask
  5. Saves side-by-side visualization (image | mask | overlay)

Usage:
    python -m src.predict --image path/to/retinal.png
    python -m src.predict --image path/to/retinal.png --checkpoint saved_models/best_model.pth
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.config as cfg
from src.model import build_model
from src.transforms import get_inference_transforms
from src.utils import load_checkpoint, overlay_mask_on_image

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  [%(levelname)s]  %(message)s")


def preprocess_image(image_path: str) -> tuple:
    """
    Load and preprocess a single retinal image for inference.

    Args:
        image_path: Path to the input retinal image.

    Returns:
        Tuple (tensor, original_image):
            tensor        - (1, 3, H, W) float tensor ready for the model.
            original_image - Original BGR numpy array (for visualization).
    """
    # Load image
    original = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if original is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    # Apply inference transforms
    transform = get_inference_transforms()
    augmented = transform(image=original_rgb)
    tensor = augmented["image"].unsqueeze(0).float()  # Add batch dimension

    return tensor, original_rgb


def predict_single(
    image_path: str,
    checkpoint_path: str = cfg.BEST_MODEL_PATH,
    threshold: float = cfg.THRESHOLD,
    device: str = cfg.DEVICE,
    save_output: bool = True,
) -> np.ndarray:
    """
    Run vessel segmentation inference on a single image.

    Args:
        image_path     : Path to input retinal image.
        checkpoint_path: Path to trained model checkpoint.
        threshold      : Sigmoid threshold for binarizing output.
        device         : Compute device.
        save_output    : Whether to save the visualization image.

    Returns:
        Binary mask as numpy array (H, W), values ∈ {0, 1}.
    """
    logger.info(f"Running inference on: {image_path}")

    # ── Load model ─────────────────────────────────────────────────
    model = build_model(device=device)
    load_checkpoint(checkpoint_path, model)
    model.eval()

    # ── Preprocess ─────────────────────────────────────────────────
    tensor, original_rgb = preprocess_image(image_path)
    tensor = tensor.to(device)

    # ── Inference ──────────────────────────────────────────────────
    with torch.no_grad():
        logit = model(tensor)                          # (1, 1, H, W)
        prob  = torch.sigmoid(logit)                   # Convert logit → probability
        mask  = (prob > threshold).float()             # Binarize

    # Convert to numpy
    mask_np = mask.squeeze().cpu().numpy()             # (H, W), values ∈ {0, 1}
    prob_np = prob.squeeze().cpu().numpy()             # (H, W), values ∈ [0, 1]

    logger.info(
        f"Prediction complete | "
        f"Vessel pixels: {int(mask_np.sum())} / {mask_np.size} "
        f"({mask_np.mean()*100:.2f}%)"
    )

    # ── Visualize & save ───────────────────────────────────────────
    if save_output:
        output_path = _build_output_path(image_path)
        _save_prediction_visualization(
            original_rgb, prob_np, mask_np, output_path
        )

    return mask_np


def _build_output_path(image_path: str) -> str:
    """Build output file path based on input filename."""
    stem = Path(image_path).stem
    Path(cfg.PRED_DIR).mkdir(parents=True, exist_ok=True)
    return os.path.join(cfg.PRED_DIR, f"{stem}_prediction.png")


def _save_prediction_visualization(
    image: np.ndarray,
    prob_map: np.ndarray,
    binary_mask: np.ndarray,
    output_path: str,
):
    """
    Save a 4-panel visualization:
        [Original] | [Probability Heatmap] | [Binary Mask] | [Overlay]

    Args:
        image       : Original RGB image (H, W, 3).
        prob_map    : Sigmoid probability map (H, W), values ∈ [0, 1].
        binary_mask : Binarized prediction (H, W), values ∈ {0, 1}.
        output_path : Path to save the figure.
    """
    # Create overlay (green vessels on original image)
    image_bgr  = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    overlay    = overlay_mask_on_image(image_bgr, binary_mask, alpha=0.4, color=(0, 255, 0))
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle("Retinal Vessel Segmentation — Prediction", fontsize=14, fontweight="bold")

    panels = [
        (image,       "Original Image",       None),
        (prob_map,    "Probability Heatmap",   "jet"),
        (binary_mask, "Binary Mask",           "gray"),
        (overlay_rgb, "Overlay (vessels = green)", None),
    ]

    for ax, (data, title, cmap) in zip(axes, panels):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    # Add colorbar for probability heatmap
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    plt.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Prediction visualization saved → {output_path}")


def batch_predict(image_dir: str, checkpoint_path: str = cfg.BEST_MODEL_PATH):
    """
    Run inference on all images in a directory.

    Args:
        image_dir      : Directory containing retinal images.
        checkpoint_path: Path to trained model checkpoint.
    """
    image_dir = Path(image_dir)
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    image_files = [f for f in image_dir.iterdir() if f.suffix.lower() in extensions]

    if not image_files:
        logger.warning(f"No image files found in: {image_dir}")
        return

    logger.info(f"Running batch inference on {len(image_files)} images...")

    for img_path in sorted(image_files):
        try:
            predict_single(str(img_path), checkpoint_path=checkpoint_path)
        except Exception as e:
            logger.error(f"Failed on {img_path.name}: {e}")

    logger.info("Batch inference complete.")


# ─────────────────────────────────────────────
#  CLI ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run retinal vessel segmentation on a single image."
    )
    parser.add_argument(
        "--image", type=str, required=True,
        help="Path to input retinal image."
    )
    parser.add_argument(
        "--checkpoint", type=str, default=cfg.BEST_MODEL_PATH,
        help="Path to trained model checkpoint."
    )
    parser.add_argument(
        "--threshold", type=float, default=cfg.THRESHOLD,
        help="Sigmoid threshold for binarization (default: 0.5)."
    )
    parser.add_argument(
        "--batch-dir", type=str, default=None,
        help="Directory of images for batch inference (overrides --image)."
    )
    args = parser.parse_args()

    if args.batch_dir:
        batch_predict(args.batch_dir, checkpoint_path=args.checkpoint)
    else:
        predict_single(
            args.image,
            checkpoint_path=args.checkpoint,
            threshold=args.threshold,
        )
