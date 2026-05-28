---
title: Retinal Vessel Segmentation
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "4.7.1"
app_file: app.py
pinned: false
license: mit
tags:
  - medical-imaging
  - image-segmentation
  - retinal-vessels
  - u-net
  - pytorch
  - computer-vision
  - deep-learning
  - fundus-photography
datasets:
  - DRIVE
models:
  - u-net
---

# Retinal Vessel Segmentation using U-Net

Automatic segmentation of retinal blood vessels from fundus photographs using a trained U-Net model.

## Usage

1. Upload a retinal fundus image
2. Adjust the segmentation threshold
3. View the vessel probability map, binary mask, and overlay

## Model

- **Architecture**: U-Net (Ronneberger et al., 2015)
- **Dataset**: DRIVE (Digital Retinal Images for Vessel Extraction)
- **Input**: RGB fundus photographs (resized to 256×256)
- **Output**: Binary vessel segmentation mask
