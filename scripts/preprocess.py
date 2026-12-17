"""
# Script: Preprocess Raw Data
This script runs the full preprocessing pipeline.

## Function
1.  Loads a configuration file.
2.  Initializes a logger.
3.  Scans the raw data directory (e.g., `data/raw/DRIVE`).
4.  Processes both 'train' and 'test' splits.
5.  For each image:
    - Loads the raw 3-channel .tif image.
    - Gets its dimensions (width, height) and saves to metadata.
    - Applies the PCA-based conversion to 1-channel grayscale.
    - Saves the processed image as a .png.
6.  For each corresponding mask:
    - Loads the raw .gif mask.
    - Binarizes it (0 or 255).
    - Saves the processed mask as a .png.
7.  Saves a `metadata.json` file with image sizes.

## How to Run
```bash
python scripts/preprocess.py --config configs/local_config.yaml
```
"""

import os
import glob
import argparse
import numpy as np
from tqdm import tqdm
from typing import Dict, Any

# --- [ NEW CODE ] ---
# This block forces Python to see the 'src' folder
import sys
# Get the directory of this script (e.g., 'blaze/scripts')
script_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory (e.g., 'blaze/')
project_root = os.path.dirname(script_dir)
# Add the project root to Python's path
sys.path.append(project_root)
# --- [ END NEW CODE ] ---

# Import from our source modules
from src.config_loader import load_config
from src.utils import setup_logger, get_image_size, save_json
from src.preprocessing import (
    load_raw_image, 
    load_raw_mask, 
    preprocess_image_with_pca, 
    save_processed_image
)

def process_split(config: Dict[str, Any], split: str, logger) -> Dict[str, Any]:
    """
    Processes a single data split (e.g., 'train' or 'test').

    Args:
        config (Dict): The loaded configuration dictionary.
        split (str): The name of the split ('train' or 'test').
        logger: The logger instance.

    Returns:
        Dict[str, Any]: A dictionary of metadata (image sizes).
    """
    logger.info(f"--- Starting processing for '{split}' split ---")
    
    # Get paths from config
    raw_dir = os.path.join(config['data']['raw_root'], 'DRIVE', split)
    processed_dir = os.path.join(config['data']['processed_root'], 'DRIVE_png', split)
    
    # Find all raw images
    # DRIVE uses .tif for images
    logger.info(f"Scanning for raw images in {os.path.join(raw_dir, 'images')}...")
    image_paths = sorted(glob.glob(os.path.join(raw_dir, 'images', '*.tif')))
    
    if not image_paths:
        logger.warning(f"No raw images found in {os.path.join(raw_dir, 'images')}")
        return {}

    metadata = {}
    
    for img_path in tqdm(image_paths, desc=f"Processing {split} images"):
        # Get a clean filename (e.g., '21_training')
        base_name = os.path.basename(img_path).split('.')[0]
        
        try:
            # --- 1. Process Image ---
            
            # Get and store image size
            width, height = get_image_size(img_path)
            metadata[f"{base_name}.png"] = {'width': width, 'height': height}
            
            # Load raw 3-channel image
            rgb_pil_img = load_raw_image(img_path)
            rgb_array = np.array(rgb_pil_img)
            
            # Apply PCA preprocessing
            gray_pca_array = preprocess_image_with_pca(rgb_array)
            
            # Save processed image
            img_save_path = os.path.join(processed_dir, 'images', f"{base_name}.png")
            save_processed_image(gray_pca_array, img_save_path)

            # --- 2. Process Masks ---
            
            # DRIVE has different mask names/locations per split
            if split == 'training':
                # Training split has '1st_manual'
                mask_path = os.path.join(raw_dir, '1st_manual', f"{base_name.split('_')[0]}_manual1.gif")
                mask_save_dir = os.path.join(processed_dir, 'masks')
                
                if not os.path.exists(mask_path):
                     logger.error(f"Mask not found at {mask_path}")
                     continue

                mask_pil_img = load_raw_mask(mask_path)
                save_processed_image(np.array(mask_pil_img), os.path.join(mask_save_dir, f"{base_name}.png"))
                
            elif split == 'test':
                # Test split has two manuals and a fov mask
                mask_sets = {
                    'masks_manual1': '1st_manual',
                    'masks_manual2': '2nd_manual',
                    'fov_masks': 'mask'
                }
                
                for save_folder, raw_folder in mask_sets.items():
                    # e.g., 01_manual1.gif or 01_test_mask.gif
                    mask_name_base = base_name.split('_')[0]
                    
                    if raw_folder == 'mask':
                        mask_path = os.path.join(raw_dir, raw_folder, f"{mask_name_base}_test_mask.gif")
                    else:
                        mask_path = os.path.join(raw_dir, raw_folder, f"{mask_name_base}_manual1.gif")

                    if not os.path.exists(mask_path):
                        logger.warning(f"Mask file not found, skipping: {mask_path}")
                        continue
                        
                    mask_save_dir = os.path.join(processed_dir, save_folder)
                    mask_pil_img = load_raw_mask(mask_path)
                    save_processed_image(np.array(mask_pil_img), os.path.join(mask_save_dir, f"{base_name}.png"))

        except Exception as e:
            logger.error(f"Failed to process {base_name}: {e}")
            
    logger.info(f"--- Finished processing for '{split}' split ---")
    return metadata

def main():
    # Set up argument parser to get the config file
    parser = argparse.ArgumentParser(description="Preprocess raw DRIVE dataset.")
    parser.add_argument(
        '--config', 
        type=str, 
        required=True, 
        help="Path to the environment config file (e.g., configs/local_config.yaml)"
    )
    args = parser.parse_args()
    
    # --- [ NEW CODE ] ---
    # Make the config path absolute, relative to the project root
    config_path = os.path.join(project_root, args.config)
    # --- [ END NEW CODE ] ---
    
    # Load configuration
    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    # Set up logger
    log_path = os.path.join(config.get('log_dir', 'logs'), 'preprocessing.log')
    logger = setup_logger(log_path)
    logger.info(f"Configuration loaded from {args.config}")

    # Process both splits
    all_metadata = {}
    train_meta = process_split(config, 'training', logger)
    all_metadata.update(train_meta)
    
    test_meta = process_split(config, 'test', logger)
    all_metadata.update(test_meta)

    # Save metadata
    meta_save_path = os.path.join(config['data']['processed_root'], 'DRIVE_png', 'metadata.json')
    save_json(all_metadata, meta_save_path)
    logger.info(f"Metadata saved to {meta_save_path}")
    logger.info("Preprocessing complete.")

if __name__ == "__main__":
    main()