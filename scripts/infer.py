"""
# Script: Run Inference
This script runs a trained model on a single input image to produce a
segmentation mask.

## Function
1.  Takes three arguments:
    - `--input`: Path to a raw, 3-channel RGB image (.tif, .png, etc.).
    - `--output`: Path to save the resulting 1-channel binary mask (.png).
    - `--checkpoint`: Path to the trained model checkpoint (.pth).
2.  Loads the model.
3.  Loads the input image.
4.  Applies the *exact same* PCA preprocessing as used in training.
5.  Runs the trained model to get the mask.
6.  Converts the mask to a binary (0/255) image and saves it.

## How to Run
```bash
python scripts/infer.py \
    --input "path/to/my_new_image.png" \
    --output "path/to/my_output_mask.png" \
    --checkpoint "outputs/checkpoints/pda_unet_best_dice.pth"

    python scripts/infer.py --input "path/to/my_new_image.png"     --output "path/to/my_output_mask.png"  --checkpoint "outputs/checkpoints/pda_unet_best_dice.pth" --config "configs\local_config.yaml"
```
"""

import os
import argparse
import torch
import numpy as np
from PIL import Image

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
from src.utils import setup_logger
from src.model import PDA_UNET
from src.preprocessing import load_raw_image, preprocess_image_with_pca_clahe, save_processed_image

def run_inference(model, device, input_image_path, output_image_path):
    """
    Runs inference on a single image.
    """
    try:
        # 1. Load and Preprocess Input Image
        logger.info(f"Loading raw image from {input_image_path}...")
        # load_raw_image ensures it's RGB
        rgb_pil_img = load_raw_image(input_image_path)
        rgb_array = np.array(rgb_pil_img)
        
        # Apply the same PCA preprocessing from training
        logger.info("Applying PCA preprocessing...")
        gray_pca_array = preprocess_image_with_pca_clahe(rgb_array)
        
        # 2. Convert to Tensor
        # Normalize to [0, 1]
        img_tensor = torch.from_numpy(gray_pca_array).float() / 255.0
        # Add Batch and Channel dimensions: (H, W) -> (1, 1, H, W)
        img_tensor = img_tensor.unsqueeze(0).unsqueeze(0).to(device)
        
        logger.info(f"Input tensor shape: {img_tensor.shape}")

        # 3. Run Model
        logger.info("Running model inference...")
        model.eval()
        with torch.no_grad():
            logits = model(img_tensor)
            # Apply sigmoid and threshold
            probs = torch.sigmoid(logits)
            mask_tensor = (probs > 0.5).float()
            
        # 4. Post-process and Save Output
        # Remove Batch and Channel dimensions: (1, 1, H, W) -> (H, W)
        mask_array = mask_tensor.squeeze().cpu().numpy()
        
        # Convert from [0.0, 1.0] to [0, 255]
        output_array = (mask_array * 255).astype(np.uint8)
        
        # Save the final mask
        save_processed_image(output_array, output_image_path)
        logger.info(f"Inference complete. Mask saved to {output_image_path}")

    except FileNotFoundError as e:
        logger.error(f"Error: Input file not found. {e}")
    except Exception as e:
        logger.error(f"An error occurred during inference: {e}")

def main():
    parser = argparse.ArgumentParser(description="Run PDA-UNET inference on a single image.")
    parser.add_argument(
        '--input', 
        type=str, 
        required=True, 
        help="Path to the input RGB image file."
    )
    parser.add_argument(
        '--output', 
        type=str, 
        required=True, 
        help="Path to save the output binary mask."
    )
    parser.add_argument(
        '--checkpoint', 
        type=str, 
        required=True, 
        help="Path to the trained model checkpoint (.pth file)."
    ); 
    
    args = parser.parse_args()

    #  --- [ NEW CODE ] ---
    # Make the config path absolute, relative to the project root
    # config_path = os.path.join(project_root, args.config)
    # --- [ END NEW CODE ] ---
    
    # 1. Set Up Environment and Logger
    # We can use a simple print logger for this script
    global logger
    logger = setup_logger(os.path.join('logs', 'inference.log')) # Use the util logger
    logger.info("--- Starting Inference ---")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # 2. Load Model
    logger.info(f"Loading model from {args.checkpoint}...")
    # Assume 1 in/1 out channel, as this is specific to our project
    model = PDA_UNET(in_channels=1, out_channels=1).to(device)
    
    try:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    except FileNotFoundError:
        logger.error(f"Checkpoint file not found at {args.checkpoint}")
        return
    except Exception as e:
        logger.error(f"Error loading model checkpoint: {e}")
        return
    
    # 3. Run Inference
    run_inference(model, device, args.input, args.output)

if __name__ == "__main__":
    main()