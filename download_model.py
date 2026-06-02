#!/usr/bin/env python3
"""
download_model.py
Download model LaMa yang sudah dikonversi ke TorchScript.
Jalankan sekali sebelum deploy: python download_model.py
"""

import os
import urllib.request
from pathlib import Path

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "lama_model.pt"

# LaMa model (TorchScript export) dari HuggingFace
# Ini adalah versi ringan yang sudah di-export
MODEL_URL = (
    "https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.pt"
)


def download_model():
    MODEL_DIR.mkdir(exist_ok=True)

    if MODEL_PATH.exists():
        print(f"✓ Model sudah ada di {MODEL_PATH}")
        return

    print("⬇  Mengunduh model LaMa (~200MB)...")
    print(f"   URL: {MODEL_URL}")

    def progress(block, block_size, total):
        downloaded = block * block_size
        if total > 0:
            pct = min(downloaded / total * 100, 100)
            bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
            print(f"\r   [{bar}] {pct:.1f}%", end="", flush=True)

    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=progress)
        print(f"\n✓ Model berhasil diunduh: {MODEL_PATH}")
    except Exception as e:
        print(f"\n✗ Gagal mengunduh: {e}")
        print("  Fallback: akan menggunakan OpenCV inpainting")
        MODEL_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    download_model()
