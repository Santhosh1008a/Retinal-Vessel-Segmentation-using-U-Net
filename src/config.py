"""
config.py - Central configuration file for the Retinal Vessel Segmentation project.

All hyperparameters, paths, and settings are defined here.
Modify this file to customize training behavior without touching other source files.
"""

import os
import torch

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR          = os.path.join(BASE_DIR, "data")
TRAIN_IMG_DIR     = os.path.join(DATA_DIR, "train", "images")
TRAIN_MASK_DIR    = os.path.join(DATA_DIR, "train", "masks")
VAL_IMG_DIR       = os.path.join(DATA_DIR, "val", "images")
VAL_MASK_DIR      = os.path.join(DATA_DIR, "val", "masks")
TEST_IMG_DIR      = os.path.join(DATA_DIR, "test", "images")
TEST_MASK_DIR     = os.path.join(DATA_DIR, "test", "masks")

SAVED_MODELS_DIR  = os.path.join(BASE_DIR, "saved_models")
OUTPUTS_DIR       = os.path.join(BASE_DIR, "outputs")
LOGS_DIR          = os.path.join(BASE_DIR, "outputs", "logs")
PRED_DIR          = os.path.join(BASE_DIR, "outputs", "predictions")
PLOTS_DIR         = os.path.join(BASE_DIR, "outputs", "plots")

# ─────────────────────────────────────────────
#  IMAGE SETTINGS
# ─────────────────────────────────────────────
IMAGE_HEIGHT = 256          # Height to resize images to
IMAGE_WIDTH  = 256          # Width to resize images to
IMAGE_CHANNELS = 3          # RGB input images
MASK_CHANNELS  = 1          # Binary segmentation masks

# Normalization parameters (ImageNet statistics for pre-trained compatibility)
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# ─────────────────────────────────────────────
#  TRAINING HYPERPARAMETERS
# ─────────────────────────────────────────────
BATCH_SIZE     = 4          # Number of samples per mini-batch
NUM_EPOCHS     = 20         # Total training epochs
LEARNING_RATE  = 5e-5       # Initial learning rate for Adam
WEIGHT_DECAY   = 1e-5       # L2 regularization to prevent overfitting
DROPOUT        = 0.3        # Dropout probability in bottleneck
NUM_WORKERS    = 2          # Parallel data loading workers
PIN_MEMORY     = True       # Speed up host-to-device transfer when using GPU

# Learning rate scheduler settings
LR_PATIENCE    = 5          # Epochs to wait before reducing LR
LR_FACTOR      = 0.5        # Multiply LR by this factor on plateau
MIN_LR         = 1e-7       # Minimum learning rate floor

# ─────────────────────────────────────────────
#  U-NET ARCHITECTURE SETTINGS
# ─────────────────────────────────────────────
FEATURES = [32, 64, 128, 256]  # Channel sizes at each encoder stage
OUT_CHANNELS = 1                  # Binary segmentation → 1 output channel

# ─────────────────────────────────────────────
#  AUGMENTATION SETTINGS
# ─────────────────────────────────────────────
AUGMENT_TRAIN = True        # Enable augmentations during training
HFLIP_PROB    = 0.5         # Probability of horizontal flip
VFLIP_PROB    = 0.3         # Probability of vertical flip
ROTATE_LIMIT  = 45          # Max rotation angle in degrees
BRIGHTNESS    = 0.2         # Max brightness adjustment
CONTRAST      = 0.2         # Max contrast adjustment

# ─────────────────────────────────────────────
#  TRAINING CONTROL
# ─────────────────────────────────────────────
EARLY_STOPPING_PATIENCE = 10   # Stop if no improvement after this many epochs
SEED = 42                       # Random seed for reproducibility
SAVE_EVERY_N_EPOCHS = 5        # Save checkpoint every N epochs

# ─────────────────────────────────────────────
#  DEVICE CONFIGURATION
# ─────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────
#  MLFLOW EXPERIMENT TRACKING
# ─────────────────────────────────────────────
MLFLOW_EXPERIMENT_NAME = "Retinal-Vessel-Segmentation"
MLFLOW_TRACKING_URI    = "mlruns"          # Local MLflow tracking directory

# ─────────────────────────────────────────────
#  MODEL CHECKPOINT PATHS
# ─────────────────────────────────────────────
BEST_MODEL_PATH       = os.path.join(SAVED_MODELS_DIR, "best_model.pth")
LATEST_CHECKPOINT_PATH = os.path.join(SAVED_MODELS_DIR, "latest_checkpoint.pth")

# ─────────────────────────────────────────────
#  EVALUATION THRESHOLDS
# ─────────────────────────────────────────────
THRESHOLD = 0.5             # Sigmoid threshold for binary prediction

def print_config():
    """Print the current configuration to the console."""
    print("=" * 60)
    print("   RETINAL VESSEL SEGMENTATION — CONFIGURATION")
    print("=" * 60)
    print(f"  Device         : {DEVICE}")
    print(f"  Image Size     : {IMAGE_HEIGHT}x{IMAGE_WIDTH}")
    print(f"  Batch Size     : {BATCH_SIZE}")
    print(f"  Epochs         : {NUM_EPOCHS}")
    print(f"  Learning Rate  : {LEARNING_RATE}")
    print(f"  U-Net Features : {FEATURES}")
    print(f"  Train Data     : {TRAIN_IMG_DIR}")
    print(f"  Val Data       : {VAL_IMG_DIR}")
    print(f"  Best Model     : {BEST_MODEL_PATH}")
    print("=" * 60)
