"""
# Preprocessing Module
This module contains the core logic for preprocessing the raw DRIVE dataset.
It handles:
1.  Loading raw `.tif` (images) and `.gif` (masks) files.
2.  Applying PCA to convert 3-channel RGB images to 1-channel 8-bit
    grayscale images.
3.  Binarizing and cleaning mask files.
4.  Saving the processed images and masks in `.png` format.

## Design
- `load_raw_image(path)`: Loads a `.tif` or `.gif` file and ensures
  it's in 'RGB' format, ready for PCA.
- `load_raw_mask(path)`: Loads a `.gif` mask, converts to 'L' (grayscale),
  and binarizes it to 0/255.
- `preprocess_image_with_pca(img_array)`: The core of your requirement.
  Takes an (H, W, 3) NumPy array, fits PCA(n=1), and scales the
  result to an 8-bit (0-255) (H, W) array.
- `save_processed_image(img_array, path)`: Saves a NumPy array as a
  grayscale PNG.

## Usage
These functions are intended to be called by a script, e.g., `scripts/preprocess.py`.

```python
# In scripts/preprocess.py (Simplified)
from src.preprocessing import (
    load_raw_image, 
    load_raw_mask,
    preprocess_image_with_pca,
    save_processed_image
)
import os

# 1. Load raw RGB image
rgb_pil_img = load_raw_image('data/raw/DRIVE/training/images/21_training.tif')

# 2. Convert to NumPy
rgb_array = np.array(rgb_pil_img)

# 3. Apply PCA preprocessing
gray_pca_array = preprocess_image_with_pca(rgb_array)

# 4. Save processed image
os.makedirs('data/processed/train/images', exist_ok=True)
save_processed_image(
    gray_pca_array,
    'data/processed/train/images/21_training.png'
)

# 5. Process mask
mask_pil_img = load_raw_mask('data/raw/DRIVE/training/1st_manual/21_training.gif')
mask_array = np.array(mask_pil_img) # Already binarized by load_raw_mask
os.makedirs('data/processed/train/masks', exist_ok=True)
save_processed_image(
    mask_array, 
    'data/processed/train/masks/21_training.png'
)
```
"""

import os
import cv2
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

def load_raw_image(path: str) -> Image.Image:
    """Loads image and ensures it is RGB for PCA."""
    img = Image.open(path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    return img

def preprocess_image_with_pca_clahe(img_array: np.ndarray) -> np.ndarray:
    """
    Combines PCA for channel reduction and CLAHE for vessel enhancement.
    """
    h, w, c = img_array.shape
    img_reshaped = img_array.reshape(-1, c)
    
    # 1. PCA to reduce 3 channels to 1
    pca = PCA(n_components=1)
    img_pca = pca.fit_transform(img_reshaped)
    
    # Scale to 0-255 for OpenCV
    scaler = MinMaxScaler(feature_range=(0, 255))
    img_scaled = scaler.fit_transform(img_pca)
    img_gray = img_scaled.reshape(h, w).astype(np.uint8)
    
    # 2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # clipLimit 2.0 and tileGridSize (8,8) are standard for medical imaging
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_img = clahe.apply(img_gray)
    
    return enhanced_img

def save_processed_image(img_array: np.ndarray, path: str):
    """Saves 8-bit grayscale array as PNG."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = Image.fromarray(img_array, mode='L')
    img.save(path)

if __name__ == '__main__':
    # Example usage:
    print("--- Testing Preprocessing Module ---")
    
    # 1. Create a dummy RGB image (3 channels)
    dummy_rgb = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    print(f"Original shape: {dummy_rgb.shape}")
    
    # 2. Apply PCA
    gray_pca = preprocess_image_with_pca_clahe(dummy_rgb)
    print(f"PCA shape: {gray_pca.shape}")
    print(f"PCA dtype: {gray_pca.dtype}")
    print(f"PCA min/max: {gray_pca.min()} / {gray_pca.max()}")

    assert gray_pca.shape == (100, 100)
    assert gray_pca.dtype == np.uint8
    assert gray_pca.min() >= 0 and gray_pca.max() <= 255
    print("\nTest PASSED: PCA conversion and scaling successful.")