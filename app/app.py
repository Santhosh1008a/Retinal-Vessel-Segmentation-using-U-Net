"""
app.py - Gradio web application for Retinal Vessel Segmentation.

Users can:
  1. Upload any retinal fundus image
  2. Adjust the segmentation threshold
  3. View the probability heatmap, binary mask, and green vessel overlay
  4. Download the results

Launch:
    python app/app.py

Deploy to Hugging Face Spaces:
    See README.md → "Deployment" section.
"""


import os
import sys
import logging
import tempfile
from pathlib import Path

import numpy as np
import cv2
import torch
import gradio as gr
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend for server environments
import matplotlib.pyplot as plt
from PIL import Image

# ── Path setup ──────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.config as cfg
from src.model import build_model
from src.transforms import get_inference_transforms
from src.utils import load_checkpoint, overlay_mask_on_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────────────────
#  MODEL LOADING  (loaded once at startup)
# ────────────────────────────────────────────────────────────────────────

_model = None

def _load_model():
    """Load model into memory (called once at first inference)."""
    global _model
    if _model is not None:
        return _model

    checkpoint_path = cfg.BEST_MODEL_PATH

    if not os.path.exists(checkpoint_path):
        # Try finding any .pth file in saved_models/
        pth_files = list(Path(cfg.SAVED_MODELS_DIR).glob("*.pth"))
        if pth_files:
            checkpoint_path = str(pth_files[0])
            logger.warning(f"best_model.pth not found. Using: {checkpoint_path}")
        else:
            raise FileNotFoundError(
                f"No model checkpoint found in {cfg.SAVED_MODELS_DIR}.\n"
                "Please train the model first:\n"
                "  python main.py --mode train"
            )

    logger.info(f"Loading model from: {checkpoint_path}")
    model = build_model(device=cfg.DEVICE)
    load_checkpoint(checkpoint_path, model)
    model.eval()
    _model = model
    logger.info("Model loaded successfully.")
    return _model


# ────────────────────────────────────────────────────────────────────────
#  INFERENCE FUNCTION
# ────────────────────────────────────────────────────────────────────────

def segment_vessels(input_image, threshold: float = 0.5):
    """
    Main inference function called by the Gradio interface.

    Args:
        input_image : RGB numpy array from Gradio (H, W, 3), uint8.
        threshold   : Binarization threshold for the sigmoid output.

    Returns:
        Tuple of four images:
            (probability_heatmap, binary_mask, overlay, result_panel)
        All returned as RGB numpy arrays (H, W, 3) or (H, W).
    """
    if input_image is None:
        raise gr.Error("Please upload a retinal fundus image.")

    # Robustly handle different input types from Gradio
    if isinstance(input_image, dict):
        if "composite" in input_image and input_image["composite"] is not None:
            input_image = input_image["composite"]
        elif "background" in input_image and input_image["background"] is not None:
            input_image = input_image["background"]
        else:
            raise gr.Error("Invalid image data structure received.")

    if isinstance(input_image, (str, Path)):
        try:
            pil_img = Image.open(input_image).convert("RGB")
            input_image = np.array(pil_img)
        except Exception as e:
            raise gr.Error(f"Failed to open image from path: {e}")
    elif isinstance(input_image, Image.Image):
        pil_img = input_image.convert("RGB")
        input_image = np.array(pil_img)
    elif isinstance(input_image, np.ndarray):
        if input_image.ndim == 2:
            input_image = cv2.cvtColor(input_image, cv2.COLOR_GRAY2RGB)
        elif input_image.shape[-1] == 4:
            input_image = input_image[:, :, :3]
    else:
        raise gr.Error(f"Unexpected image type: {type(input_image)}")
    try:
        model = _load_model()
    except FileNotFoundError as e:
        raise gr.Error(str(e))

    # ── Preprocess ──────────────────────────────────────────────────
    transform = get_inference_transforms()
    augmented = transform(image=input_image)
    tensor    = augmented["image"].unsqueeze(0).float().to(cfg.DEVICE)

    # ── Inference ────────────────────────────────────────────────────
    with torch.no_grad():
        logit = model(tensor)                          # (1, 1, H, W)
        prob  = torch.sigmoid(logit).squeeze().cpu().numpy()   # (H, W)
        mask  = (prob > threshold).astype(np.uint8)            # (H, W), {0, 1}

    # ── Resize back to original dimensions ──────────────────────────
    h_orig, w_orig = input_image.shape[:2]
    prob_resized = cv2.resize(prob, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
    mask_resized = cv2.resize(mask, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)

    # ── Build output images ──────────────────────────────────────────

    # 1. Probability heatmap (jet colormap)
    heatmap_bgr = cv2.applyColorMap(
        (prob_resized * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # 2. Binary mask → RGB (white vessels on black)
    
    
    # 2. Binary mask → RGB (white vessels on black)
    mask_rgb = (mask_resized * 255).astype(np.uint8)
    mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_GRAY2RGB)

    # 3. Green overlay on original image
    image_bgr   = cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR)
    overlay_bgr = overlay_mask_on_image(
        image_bgr, mask_resized, alpha=0.45, color=(0, 255, 0)
    )
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

    # 4. Result summary panel (4-panel matplotlib figure)
    result_panel = _make_result_panel(
        input_image, prob_resized, mask_rgb, overlay_rgb, threshold
    )

    # Stats for the text output
    vessel_pct = float(mask_resized.mean() * 100)
    stats_text = (
        f"**Vessel Coverage**: {vessel_pct:.2f}%\n"
        f"**Threshold**: {threshold:.2f}\n"
        f"**Vessel Pixels**: {int(mask_resized.sum()):,} / {mask_resized.size:,}\n"
        f"**Device**: {cfg.DEVICE.upper()}"
    )

    return heatmap_rgb, mask_rgb, overlay_rgb, result_panel, stats_text


def _make_result_panel(
    original, prob_map, mask_rgb, overlay_rgb, threshold
) -> np.ndarray:
    """
    Create a 4-panel composite figure as an RGB numpy array.
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor="#1a1a2e")
    fig.suptitle(
        "Retinal Vessel Segmentation Results",
        fontsize=16, fontweight="bold", color="white", y=1.02
    )

    panels = [
        (original,  "Original Fundus Image", None),
        (prob_map,  "Vessel Probability Map",  "jet"),
        (mask_rgb,  "Binary Segmentation",     None),
        (overlay_rgb, "Vessel Overlay",        None),
    ]

    for ax, (data, title, cmap) in zip(axes, panels):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title, fontsize=11, color="white", pad=8)
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_visible(False)

    plt.tight_layout()


# Render to numpy array
    fig.canvas.draw()

    buf = np.asarray(fig.canvas.buffer_rgba())
    panel_array = buf[:, :, :3]

    plt.close(fig)

    return panel_array


# ────────────────────────────────────────────────────────────────────────
#  GRADIO INTERFACE
# ────────────────────────────────────────────────────────────────────────

DESCRIPTION = """
# 🔬 Retinal Vessel Segmentation — U-Net

**Automatic detection of retinal blood vessels from fundus photographs using U-Net.**

Upload a retinal fundus image to segment the blood vessel network.
The model was trained on the [DRIVE dataset](https://drive.grand-challenge.org/).

---
### How it works
1. **Upload** a retinal fundus image (`.png`, `.jpg`, `.tif`)
2. **Adjust** the segmentation threshold if needed
3. **View** the probability heatmap, binary mask, and overlay
"""

ARTICLE = """
---
### About
- **Architecture**: U-Net (Ronneberger et al., 2015)  
- **Dataset**: DRIVE — Digital Retinal Images for Vessel Extraction  
- **Task**: Binary segmentation of retinal blood vessels  
- **Metrics**: Best Val Dice ≈ **0.2006**, Best Val IoU ≈ **0.1103**  

### Links
- 📦 [GitHub Repository](#)  
- 🤗 [Hugging Face Model Hub](#)  
"""

EXAMPLES = []
example_dir = ROOT / "data" / "test" / "images"
if example_dir.exists():
    for img_path in sorted(example_dir.glob("*.tif"))[:3]:
        png_path = img_path.with_suffix(".png")
        if not png_path.exists():
            try:
                img = Image.open(img_path)
                img.save(png_path, "PNG")
                logger.info(f"Converted example {img_path.name} to PNG for browser compatibility.")
            except Exception as e:
                logger.error(f"Failed to convert {img_path} to PNG: {e}")
        
        # Use the PNG version if it exists, otherwise fall back to TIF
        if png_path.exists():
            EXAMPLES.append([str(png_path), 0.5])
        else:
            EXAMPLES.append([str(img_path), 0.5])


def convert_to_png_if_tiff(img):
    if img is None:
        return None
    if isinstance(img, str) and (img.lower().endswith(".tif") or img.lower().endswith(".tiff")):
        try:
            pil_img = Image.open(img)
            temp_dir = Path(tempfile.gettempdir())
            temp_png = temp_dir / f"{Path(img).stem}_converted.png"
            pil_img.save(temp_png, "PNG")
            logger.info(f"Converted uploaded TIFF to PNG: {temp_png}")
            return str(temp_png)
        except Exception as e:
            logger.error(f"Failed to convert uploaded TIFF to PNG: {e}")
    return img


def build_gradio_app() -> gr.Blocks:
    """Build and return the Gradio Blocks application."""

    with gr.Blocks(
        theme=gr.themes.Soft(
            primary_hue=gr.themes.colors.blue,
            secondary_hue=gr.themes.colors.indigo,
            font=gr.themes.GoogleFont("Inter"),
        ),
        title="Retinal Vessel Segmentation",
        css="""
            .gradio-container { max-width: 1200px; margin: auto; }
            .output-image img { border-radius: 8px; }
            footer { display: none !important; }
        """,
    ) as demo:

        gr.Markdown(DESCRIPTION)

        with gr.Row():
            # ── Left column: inputs ────────────────────────────────────
            with gr.Column(scale=1):
                input_image = gr.Image(
                    label="Upload Retinal Fundus Image",
                    type="filepath",
                    image_mode="RGB",
                    elem_id="input-image",
                )
                
                # Convert uploaded TIFF images to PNG automatically for browser compatibility
                input_image.upload(
                    fn=convert_to_png_if_tiff,
                    inputs=input_image,
                    outputs=input_image,
                )
                threshold_slider = gr.Slider(
                    minimum=0.1, maximum=0.9, value=0.5, step=0.05,
                    label="Segmentation Threshold",
                    info="Higher = fewer detected vessels (stricter). Lower = more vessels detected.",
                )
                run_btn = gr.Button(
                    "🔬 Segment Vessels", variant="primary", size="lg"
                )

            # ── Right column: stats ────────────────────────────────────
            with gr.Column(scale=1):
                stats_output = gr.Markdown(
                    label="Segmentation Statistics",
                    value="_Upload an image and click 'Segment Vessels' to see results._",
                )
                with gr.Accordion("ℹ️ Tips", open=False):
                    gr.Markdown("""
                    - **Best results**: Use standard fundus images (565×584 or higher)
                    - **Threshold 0.3–0.4**: Captures more fine vessels (may include noise)
                    - **Threshold 0.5–0.6**: Balanced precision/recall (recommended)
                    - **Threshold 0.7+**: Only detects high-confidence major vessels
                    """)

        gr.Markdown("### 📊 Segmentation Results")

        with gr.Row():
            heatmap_out = gr.Image(
                label="Probability Heatmap", type="numpy",
                elem_classes="output-image"
            )
            mask_out = gr.Image(
                label="Binary Mask", type="numpy",
                elem_classes="output-image"
            )
            overlay_out = gr.Image(
                label="Vessel Overlay", type="numpy",
                elem_classes="output-image"
            )

        panel_out = gr.Image(
            label="Full Result Panel",
            type="numpy",
            elem_classes="output-image",
        )

        if EXAMPLES:
            gr.Examples(
                examples=EXAMPLES,
                inputs=[input_image, threshold_slider],
                outputs=[heatmap_out, mask_out, overlay_out, panel_out, stats_output],
                fn=segment_vessels,
                cache_examples=False,
                label="📁 Example Images",
            )

        gr.Markdown(ARTICLE)

        # ── Wire up the button ─────────────────────────────────────────
        run_btn.click(
            fn=segment_vessels,
            inputs=[input_image, threshold_slider],
            outputs=[heatmap_out, mask_out, overlay_out, panel_out, stats_output],
        )

        # Also trigger on threshold change (live update)
        threshold_slider.release(
            fn=segment_vessels,
            inputs=[input_image, threshold_slider],
            outputs=[heatmap_out, mask_out, overlay_out, panel_out, stats_output],
        )

    return demo


# ────────────────────────────────────────────────────────────────────────
#  LAUNCH
# ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Launch Gradio app for retinal vessel segmentation.")
    parser.add_argument("--port",   type=int,  default=7860, help="Port to run on.")
    parser.add_argument("--share",  action="store_true",    help="Create public Gradio link.")
    parser.add_argument("--debug",  action="store_true",    help="Enable Gradio debug mode.")
    args = parser.parse_args()

    logger.info(f"Starting Gradio app on port {args.port}...")

    demo = build_gradio_app()
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        debug=args.debug,
        show_error=True,
    )
