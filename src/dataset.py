"""
# PyTorch Dataset for Vessel Segmentation
This module defines the `VesselDataset` class, a custom `torch.utils.data.Dataset`
for loading the preprocessed DRIVE dataset images and masks.

## Design
- Inherits from `torch.utils.data.Dataset`.
- `__init__`: Takes the path to the processed image and mask directories.
  It expects files to be in PNG format.
- `__len__`: Returns the total number of images.
- `__getitem__`:
    1. Loads an image and its corresponding mask by index.
    2. Converts them to NumPy arrays.
    3. Normalizes pixel values to the `[0, 1]` range (float).
    4. Applies optional augmentations (via the `transform` hook).
    5. Converts arrays to PyTorch Tensors.
    6. Adds a channel dimension (C, H, W) as expected by CNNs.
    
## Dependencies
- This class is designed to work *after* `scripts/preprocess.py` has been run.
- It expects all images and masks to be in `.png` format.
- It assumes filenames in `image_dir` and `mask_dir` match.

## Usage
```python
from dataset import VesselDataset
from torch.utils.data import DataLoader
# (Assuming 'albumentations' is used for transforms)
# import albumentations as A
# from albumentations.pytorch import ToTensorV2

# transform = A.Compose([
#     A.RandomRotate90(),
#     A.Flip(),
#     A.Normalize(mean=0.5, std=0.5), # If needed
#     ToTensorV2() # This will handle tensor conversion
# ])

# If no transforms, use transform=None
train_dataset = VesselDataset(
    image_dir='data/processed/DRIVE_png/training/images',
    mask_dir='data/processed/DRIVE_png/training/masks',
    transform=None
)
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

# Get one batch
images, masks = next(iter(train_loader))
print(f"Images batch shape: {images.shape}") # [B, 1, H, W]
print(f"Masks batch shape: {masks.shape}")   # [B, 1, H, W]
```
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

class VesselDataset(Dataset):
    """
    Custom PyTorch Dataset for loading preprocessed 
    DRIVE blood vessel segmentation data.
    """
    def __init__(self, image_dir: str, mask_dir: str, transform=None):
        """
        Args:
            image_dir (str): Directory path containing the processed .png images.
            mask_dir (str): Directory path containing the processed .png masks.
            transform (callable, optional): Optional transform (e.g., augmentations)
                                            to be applied to the sample.
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform

        # Get all image filenames. We assume they end with .png
        self.image_files = [
            f for f in os.listdir(image_dir) if f.endswith('.png')
        ]

    def __len__(self) -> int:
        """Returns the total number of samples."""
        return len(self.image_files)

    def __getitem__(self, idx: int) -> (torch.Tensor, torch.Tensor):
        """
        Fetches the sample (image and mask) at the given index.

        Args:
            idx (int): The index of the sample.

        Returns:
            (torch.Tensor, torch.Tensor): A tuple of (image, mask) tensors.
                                          Shape: [1, H, W]
        """
        # Get the filename for the given index
        img_name = self.image_files[idx]
        
        # Construct full paths
        img_path = os.path.join(self.image_dir, img_name)
        
        # Assume mask name is identical to image name
        mask_path = os.path.join(self.mask_dir, img_name)

        if not os.path.exists(mask_path):
            # Handle potential mismatch, e.g., _manual1 suffix
            # This logic should be hardened based on your preprocess.py naming
            mask_name = img_name.replace('.png', '_manual1.png') # Example guess
            mask_path = os.path.join(self.mask_dir, mask_name)
            if not os.path.exists(mask_path):
                 raise FileNotFoundError(
                     f"Cannot find mask for {img_name} at {mask_path} or {os.path.join(self.mask_dir, img_name)}"
                 )
        
        # Load image and mask
        # Open as 'L' (8-bit grayscale)
        image = Image.open(img_path).convert("L")
        mask = Image.open(mask_path).convert("L")

        # Convert to numpy arrays
        image = np.array(image, dtype=np.float32)
        mask = np.array(mask, dtype=np.float32)

        # Normalize to [0, 1] range
        image = image / 255.0
        # Binarize mask to be strictly 0.0 or 1.0
        mask = (mask > 128).astype(np.float32) 
        
        # Apply augmentations if any
        if self.transform:
            # Assumes an augmentation library like albumentations
            # that can transform image and mask together
            sample = self.transform(image=image, mask=mask)
            image = sample['image']
            mask = sample['mask']

        # Convert to PyTorch tensors
        # Note: If using ToTensorV2 from albumentations, this is done automatically.
        # This is the manual way if transform=None.
        if not self.transform:
            image = torch.from_numpy(image)
            mask = torch.from_numpy(mask)
        
            # Add channel dimension: (H, W) -> (1, H, W)
            image = image.unsqueeze(0)
            mask = mask.unsqueeze(0)

        return image, mask