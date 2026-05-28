"""
__init__.py - Makes src/ a Python package.

Exposes the most commonly used symbols at the package level so you can do:
    from src import build_model, DriveDataset, get_train_transforms
"""

from src.model    import UNet, build_model
from src.dataset  import DriveDataset, get_dataloaders
from src.transforms import get_train_transforms, get_val_transforms, get_inference_transforms
from src.utils    import (
    set_seed, create_directories,
    dice_coefficient, iou_score, pixel_accuracy,
    save_checkpoint, load_checkpoint,
    plot_training_curves, save_prediction_samples,
    plot_confusion_matrix,
)
import src.config as config

__all__ = [
    # Model
    "UNet", "build_model",
    # Data
    "DriveDataset", "get_dataloaders",
    # Transforms
    "get_train_transforms", "get_val_transforms", "get_inference_transforms",
    # Utils
    "set_seed", "create_directories",
    "dice_coefficient", "iou_score", "pixel_accuracy",
    "save_checkpoint", "load_checkpoint",
    "plot_training_curves", "save_prediction_samples",
    "plot_confusion_matrix",
    # Config
    "config",
]
