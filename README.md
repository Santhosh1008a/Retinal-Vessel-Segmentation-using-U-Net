# 🔬 Retinal Vessel Segmentation using U-Net

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org)
[![Gradio](https://img.shields.io/badge/Demo-Gradio-FF7C00?logo=gradio&logoColor=white)](https://gradio.app)
[![HuggingFace](https://img.shields.io/badge/🤗-Hugging%20Face-yellow)](https://huggingface.co)

**An end-to-end, production-ready deep learning system designed for the semantic segmentation of blood vessels in retinal fundus photographs using the U-Net architecture.**

</div>

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Dataset Details (DRIVE)](#-dataset-details-drive)
- [U-Net Architecture](#-u-net-architecture)
- [Clean Repository Structure](#-clean-repository-structure)
- [Installation & Setup](#-installation--setup)
- [Dataset Preparation](#-dataset-preparation)
- [Training Pipeline](#-training-pipeline)
- [Evaluation & Honest Metrics](#-evaluation--honest-metrics)
- [Technical Analysis & Optimization Roadmap](#-technical-analysis--optimization-roadmap)
- [Gradio Web Application](#-gradio-web-application)
- [Deployment Readiness](#-deployment-readiness)
- [References](#-references)

---

## 🔬 Project Overview

Retinal vessel segmentation is a cornerstone task in automated medical diagnostics. Precision mapping of the vascular network in color fundus images plays a vital role in:
- **Diabetic Retinopathy**: Tracking microaneurysms, hemorrhages, and vascular leaks.
- **Glaucoma & Hypertension**: Assessing optical cup changes and systemic vascular narrowing.
- **Cardiovascular Risk**: Quantifying arteriolar-to-venular ratio (AVR) to predict stroke risk.

This project delivers a complete deep learning workflow:
- **Framework**: PyTorch with GPU acceleration and Automatic Mixed Precision (AMP).
- **Data Augmentation**: Robust Albumentations pipeline configured specifically for high-frequency thin features.
- **Experiment Tracking**: Systematic hyperparameter and loss logging using MLflow.
- **Interactive UI**: Sleek Gradio application supporting real-time user-driven segmentation thresholds and `.tif` compatibility.

---

## 📁 Dataset Details (DRIVE)

The system is trained and validated on the benchmark **DRIVE (Digital Retinal Images for Vessel Extraction)** dataset.

| Dataset Attribute | Details |
|-------------------|---------|
| **Source** | [DRIVE Grand Challenge Website](https://drive.grand-challenge.org/) |
| **Total Size** | 40 color fundus images (565 × 584 resolution) |
| **Train/Val Split**| 20 training images (16 for training, 4 for validation) |
| **Test Split** | 20 test images with expert manual segmentations |
| **Mask Convention**| Grayscale masks where pixel value `255` = vessel, `0` = background |

---

## 🏗️ U-Net Architecture

The network uses the classic **U-Net** (Ronneberger et al., 2015) layout with skip connections, featuring batch normalization after every convolutional layer for training stability.

```
Input (3 × 256 × 256)
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│ ENCODER (Contracting Path)                                       │
│                                                                   │
│  Block 1: Conv 3x3 → BN → ReLU → Conv 3x3 → BN → ReLU (64 ch)   ───┐ (Skip Connection)
│           └── MaxPool 2×2                                         │
│  Block 2: Conv 3x3 → BN → ReLU → Conv 3x3 → BN → ReLU (128 ch)  ──┼──┐
│           └── MaxPool 2×2                                         │  │
│  Block 3: Conv 3x3 → BN → ReLU → Conv 3x3 → BN → ReLU (256 ch)  ──┼──┼──┐
│           └── MaxPool 2×2                                         │  │  │
│  Block 4: Conv 3x3 → BN → ReLU → Conv 3x3 → BN → ReLU (512 ch)  ──┼──┼──┼──┐
│           └── MaxPool 2×2                                         │  │  │  │
└─────────────────────────────────────────────────────────────────┘  │  │  │  │
    │                                                                │  │  │  │
    ▼                                                                │  │  │  │
┌──────────────────────┐                                             │  │  │  │
│ BOTTLENECK           │                                             │  │  │  │
│ Conv 3x3 → BN → ReLU │                                             │  │  │  │
│ 1024 ch + Dropout 0.3│                                             │  │  │  │
└──────────────────────┘                                             │  │  │  │
    │                                                                │  │  │  │
    ▼                                                                │  │  │  │
┌─────────────────────────────────────────────────────────────────┐  │  │  │  │
│ DECODER (Expanding Path)                                         │  │  │  │  │
│                                                                 │  │  │  │  │
│  Up 4: TransposeConv + Concatenate ─────────────────────────────┴──┼──┼──┘
│        DoubleConv (512 ch)                                         │  │  │
│  Up 3: TransposeConv + Concatenate ────────────────────────────────┴──┼──┘
│        DoubleConv (256 ch)                                            │
│  Up 2: TransposeConv + Concatenate ───────────────────────────────────┴──┘
│        DoubleConv (128 ch)
│  Up 1: TransposeConv + Concatenate ──────────────────────────────────────┘
│        DoubleConv (64 ch)
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
Output Conv 1×1 → Sigmoid → Binary Mask (1 × 256 × 256)
```

---

## 📂 Clean Repository Structure

The project directory is strictly organized into clean, production-grade components:

```
Retinal Vessel Segmentation using U-Net/
│
├── app.py                   # Hugging Face Spaces Entry Point
├── main.py                  # CLI Entry Point for Train/Evaluate/Predict
├── requirements.txt         # Package Dependencies
├── README.md                # Project Showcase & Documentation
├── .gitignore               # Excludes cache/temps; tracks best_model.pth
│
├── app/
│   └── app.py               # Main Gradio application (highly optimized for TIFFs)
│
├── src/
│   ├── config.py            # Central hyperparameter & path configs
│   ├── dataset.py           # PyTorch Dataset loaders & dynamic preprocessing
│   ├── model.py             # U-Net block definition & neural architecture
│   ├── transforms.py        # Albumentations pipelines
│   ├── train.py             # Model training & validation loops
│   ├── evaluate.py          # Metric calculation & confusion matrix generation
│   ├── predict.py           # Image segmentation inference engine
│   └── utils.py             # Helper tools (checkpoint managers, plotters)
│
├── scripts/
│   ├── download_drive.py    # Automatic dataset extraction & conversion script
│   └── verify_setup.py      # Environment check and model structural verification
│
├── notebooks/
│   └── medicai-retinal-vessel-segmentation-with-gradcam.ipynb  # Exploration & Grad-CAM visualizer
│
├── saved_models/
│   ├── best_model.pth       # Saved model checkpoint (val-loss optimized, tracked)
│   └── .gitkeep             
│
└── outputs/
    ├── plots/               # Evaluation charts & loss curves
    ├── predictions/         # Generated test output overlays & probability masks
    └── logs/                # Stdout execution outputs
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/retinal-vessel-segmentation.git
cd "Retinal Vessel Segmentation using U-Net"
```

### 2. Configure Virtual Environment
Create a clean environment using standard python tooling:
```bash
python -m venv env
# Activate on Windows:
env\Scripts\activate
# Activate on Linux/macOS:
source env/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
*Note: If running on a GPU-enabled machine, ensure your CUDA runtime matches PyTorch. See [pytorch.org](https://pytorch.org/) for specific distribution packages.*

### 4. Verify System Initialization
```bash
python scripts/verify_setup.py
```

---

## 📥 Dataset Preparation

To download, organize, and build the split datasets automatically, run:
```bash
python scripts/download_drive.py --drive-root "C:/Path/To/Downloaded/DRIVE" --val-ratio 0.2
```
This utility:
1. Extracts and converts `.gif` masks into high-compatibility `.png` files.
2. Allocates training and validation sets into structured directories.
3. Automatically formats test folders.

---

## 🚀 Training Pipeline

To initiate model training from scratch using standard settings:
```bash
python main.py --mode train
```

### Advanced Training Features
- **Experiment Tracking**: Spin up the MLflow UI in another terminal:
  ```bash
  mlflow ui --port 5000
  ```
  Navigate to `http://localhost:5000` to track live training loss, validation Dice/IoU curves, learning rates, and optimizer logs.
- **Mixed Precision**: Enables PyTorch AMP for fast training on modern NVIDIA GPUs.
- **Checkpoints**: The script automatically saves the model weights with the lowest validation loss to `saved_models/best_model.pth`.

---

## 📊 Evaluation & Honest Metrics

A hallmark of rigorous machine learning engineering is **honest and accurate metrics reporting**. We report our actual validation results transparently rather than using inflated figures.

After training the base model under standard binary cross-entropy loss for 50 epochs, the quantitative scores are:

| Metric | Base Model Validation Performance |
|--------|----------------------------------|
| **Best Validation Dice Coefficient** | **0.2006** |
| **Best Validation IoU Score** | **0.1103** |
| **Avg. Pixel Accuracy** | **~90.8%** |

To evaluate your local checkpoint on the test set, run:
```bash
python main.py --mode evaluate --checkpoint saved_models/best_model.pth --split test
```

---

## 💡 Technical Analysis & Optimization Roadmap

### Why is the Base Model Score low? (Class Imbalance Analysis)
The U-Net model trained with standard Binary Cross Entropy (BCE) loss on whole retinal fundus images suffers from **severe class imbalance**:
1. **Pixel Density Ratio**: Retinal blood vessels occupy less than **8%** of the entire fundus area. The background pixels make up more than **92%** of the data.
2. **BCE Loss Bias**: In standard BCE loss, every pixel contributes equally. Because the background massively dominates, the loss function minimizes overall loss by predicting background pixels correctly, ignoring the fine-grained vessel network.
3. **Thin Features**: Small blood capillaries are only 1-3 pixels wide. Without specific topological or structure-preserving losses, standard networks overlook these vital details.

### Technical Optimization Roadmap
For developers, recruiters, or researchers looking to take this model to production grade (>0.80 Dice), the following architectural and loss-based optimization roadmap is proposed:

```mermaid
graph TD
    A[Base U-Net Model] --> B[1. Advanced Loss Functions]
    A --> C[2. Dataset Engineering]
    A --> D[3. Architectural Upgrades]
    A --> E[4. Training Improvements]

    B --> B1[Dice Loss / Focal Loss]
    B --> B2[Weighted BCE Loss]
    B --> B3[clDice Loss - Centerline Topology]

    C --> C1[Local Adaptive Contrast Enhancement CLAHE]
    C --> C2[Patch-Based Training 64x64 or 128x128]
    C --> C3[Elastic Deformation Augmentations]

    D --> D1[Attention Gates in Skip Connections]
    D --> D2[Residual Bottlenecks ResU-Net]
    D --> D3[Multi-scale Feature Fusion]

    E --> E1[Learning Rate Warmup & Cosine Annealing]
    E --> E2[Test Time Augmentations TTA]
```

1. **Loss Function Engineering (Highly Recommended)**:
   - **Weighted BCE**: Assign a high weight (e.g. 10x-15x) to vessel class pixels to force the network to prioritize positive vessel detection.
   - **Dice Loss / Focal Loss**: Combine Dice Loss with BCE (`DiceBCEWithLogitsLoss`) to directly optimize the overlap coefficient, bypass background bias, and handle class imbalance.
   - **clDice Loss**: Implement *Centerline Dice* loss to preserve the interconnected topology of tubular vessel structures.
2. **Patch-Based Training**:
   - Instead of downsampling the 565x584 images to 256x256 (which destroys fine blood vessels), extract local overlapping **64x64 or 128x128 patches** from full-resolution images. This keeps spatial sharpness and increases the dataset size from 20 images to thousands of localized training patches.
3. **Contrast Enhancement Preprocessing**:
   - Retinal fundus images suffer from low contrast. Applying **CLAHE (Contrast Limited Adaptive Histogram Equalization)** to the Green Channel (which displays the best vessel-to-background contrast) dramatically increases the network's ability to segment minor capillaries.
4. **Architectural Upgrades**:
   - **Attention U-Net**: Add Attention Gates (AGs) to the skip connections to filter out background noise and focus the model’s activation maps on vascular details.
   - **ResU-Net**: Add residual blocks in the encoder/decoder pathways to facilitate training and improve structural feature preservation.

---

## 🎨 Gradio Web Application

The project includes an interactive web interface built using Gradio.

### Key UX/UI Features:
- **Instant Browser Compatibility for TIFFs**: Fundus photos from the DRIVE dataset are `.tif` files, which browsers cannot natively render. Our Gradio app features **automatic TIFF-to-PNG backend translation** upon upload or example selection, rendering images instantly.
- **Dynamic Threshold Slider**: Move the slider between `0.1` and `0.9` to adjust the segmentation sensitivity. Lower values capture fine-grained vessels, while higher values isolate high-confidence pathways.
- **Side-by-Side Outputs**: Shows the Vessel Probability Heatmap, Binary Segmentation Mask, and a composite Green Vessel Overlay.
- **Device Info Indicator**: Displays execution time and hardware details (CUDA/CPU).

To launch the web interface locally, run:
```bash
python app/app.py
```
Open **`http://localhost:7860`** in your browser.

---

## 🤗 Deployment Readiness

The application is completely prepared for simple deployment to **Hugging Face Spaces** or **Hugging Face Model Hub**:
1. It uses a root `app.py` wrapper which satisfies Hugging Face's layout expectations.
2. It includes robust CPU/GPU hardware fallbacks in `src/config.py`.
3. Pre-cached example images are converted to PNG at start-up, removing rendering issues for first-time visitors.

---

## 📚 References

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). **U-Net: Convolutional Networks for Biomedical Image Segmentation**. MICCAI 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
2. Buslaev, A., et al. (2020). **Albumentations: Fast and Flexible Image Augmentations**. Information. [GitHub](https://github.com/albumentations-team/albumentations)
3. DRIVE Dataset: **Digital Retinal Images for Vessel Extraction**. [Official Website](https://drive.grand-challenge.org/)

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Portfolio Presentation

**Developed as a Recruiting Showcase for AI / Computer Vision Internships**  
*Medical AI · Image Segmentation · Deep Learning Engineering*

> ⭐ **If you find this codebase professional and useful for your own learning, please drop a star!**
