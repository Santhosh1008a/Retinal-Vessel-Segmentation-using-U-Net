"""
main.py - Main entry point for Retinal Vessel Segmentation project.

Supports three modes:
  1. train    - Train U-Net from scratch (or resume from checkpoint)
  2. evaluate - Evaluate a trained checkpoint on val/test split
  3. predict  - Run inference on a single custom image

Usage Examples:
    # Train from scratch
    python main.py --mode train

    # Resume training from latest checkpoint
    python main.py --mode train --resume saved_models/latest_checkpoint.pth

    # Evaluate on test set
    python main.py --mode evaluate --checkpoint saved_models/best_model.pth --split test

    # Predict on a custom image
    python main.py --mode predict --image data/test/images/01_test.tif

    # Launch Gradio app
    python app/app.py
"""

import os
import sys
import argparse
import logging

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import src.config as cfg
from src.utils import set_seed, create_directories
from src.config import print_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  TRAIN
# ─────────────────────────────────────────────

def run_train(args):
    """Initialize and run the full training pipeline."""
    from src.model import build_model
    from src.dataset import get_dataloaders
    from src.train import train
    from src.utils import load_checkpoint

    print_config()
    set_seed(cfg.SEED)
    create_directories()

    # Build model
    model = build_model(device=cfg.DEVICE)

    # Optionally resume from a checkpoint
    if args.resume and os.path.exists(args.resume):
        logger.info(f"Resuming from checkpoint: {args.resume}")
        load_checkpoint(args.resume, model)
    elif args.resume:
        logger.warning(f"Checkpoint not found at {args.resume}. Starting fresh.")

    # Build data loaders
    train_loader, val_loader, _ = get_dataloaders()

    # Start training
    history = train(model, train_loader, val_loader, device=cfg.DEVICE)

    logger.info("Training finished successfully.")
    logger.info(f"Best model saved at: {cfg.BEST_MODEL_PATH}")
    logger.info(f"Plots saved at     : {cfg.PLOTS_DIR}")
    logger.info(f"Predictions saved  : {cfg.PRED_DIR}")


# ─────────────────────────────────────────────
#  EVALUATE
# ─────────────────────────────────────────────

def run_evaluate(args):
    """Load a checkpoint and evaluate on a dataset split."""
    from src.evaluate import evaluate_from_checkpoint

    checkpoint = args.checkpoint or cfg.BEST_MODEL_PATH
    split      = args.split or "test"

    logger.info(f"Evaluating checkpoint: {checkpoint}  |  Split: {split}")
    results = evaluate_from_checkpoint(checkpoint_path=checkpoint, split=split)

    logger.info("Evaluation complete.")
    logger.info(f"  Dice Score    : {results['dice']:.4f}")
    logger.info(f"  IoU Score     : {results['iou']:.4f}")
    logger.info(f"  Pixel Accuracy: {results['pixel_acc']*100:.2f}%")


# ─────────────────────────────────────────────
#  PREDICT
# ─────────────────────────────────────────────

def run_predict(args):
    """Run inference on a single image."""
    from src.predict import predict_single

    if not args.image:
        logger.error("Please provide --image path for prediction mode.")
        sys.exit(1)

    checkpoint = args.checkpoint or cfg.BEST_MODEL_PATH
    mask = predict_single(
        image_path=args.image,
        checkpoint_path=checkpoint,
        threshold=args.threshold,
        device=cfg.DEVICE,
    )
    logger.info(f"Segmentation mask shape: {mask.shape}")
    logger.info(f"Vessel coverage        : {mask.mean()*100:.2f}%")


# ─────────────────────────────────────────────
#  ARGUMENT PARSER
# ─────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Retinal Vessel Segmentation using U-Net",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Train from scratch:
    python main.py --mode train

  Resume training:
    python main.py --mode train --resume saved_models/latest_checkpoint.pth

  Evaluate on val set:
    python main.py --mode evaluate --split val

  Predict on custom image:
    python main.py --mode predict --image path/to/retinal.png
        """,
    )

    parser.add_argument(
        "--mode", type=str, required=True,
        choices=["train", "evaluate", "predict"],
        help="Operating mode: 'train', 'evaluate', or 'predict'.",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume training from.",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to model checkpoint for evaluate/predict.",
    )
    parser.add_argument(
        "--split", type=str, default="test",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate on (default: test).",
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="Path to input image for predict mode.",
    )
    parser.add_argument(
        "--threshold", type=float, default=cfg.THRESHOLD,
        help=f"Sigmoid threshold for binarization (default: {cfg.THRESHOLD}).",
    )

    return parser


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()

    dispatch = {
        "train"   : run_train,
        "evaluate": run_evaluate,
        "predict" : run_predict,
    }

    dispatch[args.mode](args)
