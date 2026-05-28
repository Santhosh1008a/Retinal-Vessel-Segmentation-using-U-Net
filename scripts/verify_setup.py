"""
verify_setup.py - Quick sanity-check script to verify project setup.

Run this BEFORE training to make sure everything is configured correctly.

Usage:
    python scripts/verify_setup.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def check(description, condition, fix_hint=""):
    status = "✓" if condition else "✗"
    print(f"  [{status}] {description}")
    if not condition and fix_hint:
        print(f"       → {fix_hint}")
    return condition


def main():
    print("\n" + "=" * 60)
    print("  Retinal Vessel Segmentation — Setup Verification")
    print("=" * 60)

    all_ok = True

    # ── Python packages ────────────────────────────────────────────────
    print("\n[1] Python packages")
    packages = {
        "torch"         : "pip install torch",
        "torchvision"   : "pip install torchvision",
        "cv2"           : "pip install opencv-python",
        "numpy"         : "pip install numpy",
        "albumentations": "pip install albumentations",
        "matplotlib"    : "pip install matplotlib",
        "sklearn"       : "pip install scikit-learn",
        "mlflow"        : "pip install mlflow",
        "gradio"        : "pip install gradio",
        "PIL"           : "pip install Pillow",
    }
    for pkg, install_cmd in packages.items():
        try:
            __import__(pkg)
            check(f"{pkg} installed", True)
        except ImportError:
            check(f"{pkg} installed", False, fix_hint=install_cmd)
            all_ok = False

    # ── CUDA ─────────────────────────────────────────────────────────
    print("\n[2] Hardware")
    import torch
    cuda_ok = torch.cuda.is_available()
    check("CUDA available", cuda_ok,
          fix_hint="Training will use CPU (slower). Install CUDA-enabled PyTorch for GPU.")
    if cuda_ok:
        check(f"GPU: {torch.cuda.get_device_name(0)}", True)

    # ── Project structure ─────────────────────────────────────────────
    print("\n[3] Project directories")
    import src.config as cfg
    dirs_to_check = [
        (cfg.TRAIN_IMG_DIR,  "data/train/images/"),
        (cfg.TRAIN_MASK_DIR, "data/train/masks/"),
        (cfg.VAL_IMG_DIR,    "data/val/images/"),
        (cfg.VAL_MASK_DIR,   "data/val/masks/"),
        (cfg.TEST_IMG_DIR,   "data/test/images/"),
        (cfg.TEST_MASK_DIR,  "data/test/masks/"),
        (cfg.SAVED_MODELS_DIR, "saved_models/"),
        (cfg.OUTPUTS_DIR,    "outputs/"),
    ]
    for dir_path, label in dirs_to_check:
        exists = os.path.exists(dir_path)
        check(f"{label} exists", exists,
              fix_hint=f"mkdir -p {dir_path}")
        if not exists:
            all_ok = False

    # ── Dataset files ─────────────────────────────────────────────────
    print("\n[4] Dataset files")
    train_imgs = list(Path(cfg.TRAIN_IMG_DIR).glob("*")) if os.path.exists(cfg.TRAIN_IMG_DIR) else []
    val_imgs   = list(Path(cfg.VAL_IMG_DIR).glob("*"))   if os.path.exists(cfg.VAL_IMG_DIR)   else []
    test_imgs  = list(Path(cfg.TEST_IMG_DIR).glob("*"))  if os.path.exists(cfg.TEST_IMG_DIR)  else []

    data_ok = len(train_imgs) > 0
    check(f"Training images found ({len(train_imgs)})", data_ok,
          fix_hint="Run: python scripts/download_drive.py --drive-root <DRIVE_DIR>")
    check(f"Validation images found ({len(val_imgs)})",  len(val_imgs) > 0)
    check(f"Test images found ({len(test_imgs)})",        len(test_imgs) > 0)
    if not data_ok:
        all_ok = False

    # ── Model instantiation ───────────────────────────────────────────
    print("\n[5] Model architecture")
    try:
        import torch
        from src.model import build_model
        model = build_model(device="cpu")
        dummy = torch.randn(1, 3, 256, 256)
        out   = model(dummy)
        shape_ok = out.shape == (1, 1, 256, 256)
        check("U-Net forward pass (1×3×256×256 → 1×1×256×256)", shape_ok)
        check(f"Total parameters: {model.count_parameters():,}", True)
    except Exception as e:
        check(f"U-Net instantiation failed: {e}", False)
        all_ok = False

    # ── Transforms ───────────────────────────────────────────────────
    print("\n[6] Transforms")
    try:
        import numpy as np
        from src.transforms import get_train_transforms, get_val_transforms
        dummy_img  = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        dummy_mask = np.random.rand(512, 512).astype(np.float32)
        t = get_train_transforms()
        aug = t(image=dummy_img, mask=dummy_mask)
        check("Train transforms work", aug["image"].shape == (3, 256, 256))
        t2 = get_val_transforms()
        aug2 = t2(image=dummy_img, mask=dummy_mask)
        check("Val transforms work",   aug2["image"].shape == (3, 256, 256))
    except Exception as e:
        check(f"Transforms failed: {e}", False)
        all_ok = False

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    if all_ok:
        print("  ✓ All checks passed! You're ready to train.")
        print("\n  Next steps:")
        print("    1. Prepare dataset: python scripts/download_drive.py --drive-root <DIR>")
        print("    2. Start training : python main.py --mode train")
        print("    3. Track metrics  : mlflow ui")
    else:
        print("  ✗ Some checks failed. Please fix the issues above.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
