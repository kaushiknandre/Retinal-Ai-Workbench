"""
# Script: Evaluate Model (Updated with Pixel Accuracy)
This script loads a trained model checkpoint and evaluates its performance
on the test dataset.

## Function
1.  Loads configuration and a specific model checkpoint.
2.  Initializes a logger.
3.  Loads the processed test dataset (using manual 1).
4.  Iterates through the test data, calculating loss, Dice, IoU,
    and **Pixel Accuracy**.
5.  Logs the final, averaged metrics.
6.  Saves the final metrics to `evaluation_metrics.json`.

## How to Run
```bash
python scripts/evaluate.py \
    --config configs/local_config.yaml \
    --checkpoint outputs/checkpoints/pda_unet_best_dice.pth
```
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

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
from src.utils import setup_logger, save_json
from src.dataset import VesselDataset
from src.model import PDA_UNET

# --- [ Loss & Metric Definitions ] ---

class DiceBCELoss(nn.Module):
    def __init__(self, weight_bce=0.5, weight_dice=0.5, smooth=1e-6):
        super(DiceBCELoss, self).__init__()
        self.weight_bce = weight_bce
        self.weight_dice = weight_dice
        self.smooth = smooth
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce = self.bce_loss(logits, targets)
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum()
        dice_score = (2. * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        dice_loss = 1. - dice_score
        return (self.weight_bce * bce) + (self.weight_dice * dice_loss)

def calculate_metrics(logits, targets, smooth=1e-6):
    """
    Calculates Dice, IoU, and Pixel Accuracy.
    Assumes logits (raw model output) are provided.
    """
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    
    # Flatten
    preds = preds.view(-1)
    targets = targets.view(-1)
    
    # --- Calculate TP, FP, TN, FN ---
    TP = (preds * targets).sum()
    FP = (preds * (1 - targets)).sum()
    FN = ((1 - preds) * targets).sum()
    TN = ((1 - preds) * (1 - targets)).sum()
    
    # --- 1. Pixel Accuracy (The metric you requested) ---
    total_pixels = targets.numel()
    accuracy = (TP + TN) / total_pixels
    
    # --- 2. Dice Coefficient (F1-Score) ---
    dice = (2. * TP + smooth) / (2. * TP + FP + FN + smooth)
    
    # --- 3. IoU (Jaccard) ---
    iou = (TP + smooth) / (TP + FP + FN + smooth)
    
    return dice, iou, accuracy

# --- [ Main Execution ] ---

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained PDA-UNET model.")
    parser.add_argument(
        '--config', 
        type=str, 
        required=True, 
        help="Path to the environment config file."
    )
    parser.add_argument(
        '--checkpoint', 
        type=str, 
        required=True, 
        help="Path to the model checkpoint (.pth file)."
    )
    args = parser.parse_args()

    # --- [ NEW CODE ] ---
    # Make the config path absolute, relative to the project root
    config_path = os.path.join(project_root, args.config)
    # --- [ END NEW CODE ] ---

    # 1. Load Config and Logger
    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
        
    log_path = os.path.join(config.get('log_dir', 'logs'), 'evaluation.log')
    logger = setup_logger(log_path)
    logger.info(f"Configuration loaded from {args.config}")
    logger.info(f"Loading checkpoint from {args.checkpoint}")

    # 2. Set Up Environment
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # 3. Load Test Dataset
    data_config = config['data']
    test_img_dir = os.path.join(data_config['processed_root'], 'DRIVE_png', 'test', 'images')
    test_mask_dir = os.path.join(data_config['processed_root'], 'DRIVE_png', 'test', 'masks_manual1')

    test_dataset = VesselDataset(image_dir=test_img_dir, mask_dir=test_mask_dir)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training'].get('num_workers', 4),
        pin_memory=True
    )
    logger.info(f"Test data: {len(test_dataset)} samples.")

    # 4. Initialize Model and Load Checkpoint
    model = PDA_UNET(
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels']
    ).to(device)
    
    try:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        logger.info("Model checkpoint loaded successfully.")
    except FileNotFoundError:
        logger.error(f"Checkpoint file not found at {args.checkpoint}")
        return
    except Exception as e:
        logger.error(f"Error loading checkpoint: {e}")
        return
        
    model.eval()
    criterion = DiceBCELoss()

    # 5. Run Evaluation Loop
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_acc = 0.0 # <-- New
    
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            
            logits = model(images)
            loss = criterion(logits, masks)
            
            dice, iou, acc = calculate_metrics(logits, masks)
            
            total_loss += loss.item()
            total_dice += dice.item()
            total_iou += iou.item()
            total_acc += acc.item() # <-- New
            
    # 6. Calculate and Log Final Metrics
    avg_loss = total_loss / len(test_loader)
    avg_dice = total_dice / len(test_loader)
    avg_iou = total_iou / len(test_loader)
    avg_acc = total_acc / len(test_loader) # <-- New
    
    logger.info("--- Evaluation Complete ---")
    logger.info(f"  Final Test Loss:     {avg_loss:.4f}")
    logger.info(f"  Final Test Dice:     {avg_dice:.4f}  <-- Main score")
    logger.info(f"  Final Test IoU:      {avg_iou:.4f}")
    logger.info(f"  Final Test Accuracy: {avg_acc:.4f}  <-- Your metric")
    
    # 7. Save Metrics
    metrics = {
        'model_checkpoint': args.checkpoint,
        'test_loss': avg_loss,
        'test_dice': avg_dice,
        'test_iou': avg_iou,
        'test_accuracy': avg_acc # <-- New
    }
    metrics_path = os.path.join(config['outputs']['metrics_dir'], 'evaluation_metrics.json')
    save_json(metrics, metrics_path)
    logger.info(f"Evaluation metrics saved to {metrics_path}")

if __name__ == "__main__":
    main()