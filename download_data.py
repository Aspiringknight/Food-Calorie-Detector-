"""
download_data.py — Download Food Image Dataset
===============================================
Downloads a 10-class subset of the Food-101 dataset (~160 MB).
This is a "10 percent" version, perfect for fast training while
still having a good variety of food classes.

Usage:
    python download_data.py
"""

import os
import zipfile
from pathlib import Path
import requests

DATA_DIR = Path("./data")
IMAGE_DIR = DATA_DIR / "10_food_classes_10_percent"

# ──────────────────────────────────────────────────────────────
# Dataset Source (10 classes, 10% of data, ~160 MB)
# ──────────────────────────────────────────────────────────────
DATASET_URL = "https://storage.googleapis.com/ztm_tf_course/food_vision/10_food_classes_10_percent.zip"

def download_and_extract(url, target_dir):
    """Download a zip file and extract it."""
    zip_path = DATA_DIR / "food_data.zip"

    print(f"\n  [Downloading] dataset...")
    print(f"     URL: {url}")

    try:
        response = requests.get(url, timeout=120, stream=True)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0

        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = (downloaded / total_size) * 100
                    print(f"     Progress: {downloaded/1024/1024:.1f} MB / "
                          f"{total_size/1024/1024:.1f} MB ({pct:.0f}%)", end="\r")

        print(f"\n  [Done] Downloaded: {zip_path.stat().st_size / 1024 / 1024:.1f} MB")

        # Extract
        print(f"  [Extracting] to {target_dir}...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(DATA_DIR) # The zip contains a folder named 10_food_classes_10_percent
        print(f"  [Done] Extracted successfully")

        # Clean up zip
        zip_path.unlink()

    except requests.RequestException as e:
        print(f"  [Error] Download failed: {e}")
        return False

    return True

def verify_dataset(target_dir):
    """Ensure dataset is in ImageFolder format: train/class/ and test/class/"""
    train_dir = target_dir / "train"
    test_dir = target_dir / "test"

    if train_dir.exists() and test_dir.exists():
        classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
        print(f"\n  [Summary] Dataset:")
        print(f"     Classes: {classes}")
        return classes
    else:
        print(f"  [Warning] Expected train/ and test/ subdirectories in {target_dir}")
        return []

def main():
    print("=" * 60)
    print("  Food Calorie Detector - Dataset Downloader")
    print("=" * 60)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if IMAGE_DIR.exists():
        print(f"\n  [Info] Dataset already exists at {IMAGE_DIR}")
        print(f"     Skipping download. Delete the folder to re-download.")
    else:
        success = download_and_extract(DATASET_URL, IMAGE_DIR)
        if not success:
            return

    classes = verify_dataset(IMAGE_DIR)

    if classes:
        print(f"\n  [Success] Dataset ready with {len(classes)} classes!")
        print(f"     Next step: python train.py")

    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
