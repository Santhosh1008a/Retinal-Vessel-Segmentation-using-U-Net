"""
app.py (root level) - Hugging Face Spaces entry point.

This file is required by Hugging Face Spaces (app_file: app.py).
It simply imports and launches the Gradio app from app/app.py.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.app import build_gradio_app

demo = build_gradio_app()

if __name__ == "__main__":
    demo.launch()
