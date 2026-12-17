"""
# Script: Train Model (Updated with Pixel Accuracy)
This script handles the main model training and validation loop.

## Function
1.  Loads configuration.
2.  Sets up logger.
3.  Initializes the PDA-UNET model, loss function, and optimizer.
4.  Loads the processed training and validation (test split) data.
5.  Iterates for a set number of epochs:
    - Runs one epoch of training.
    - Runs one epoch of validation.
    - Calculates loss, Dice, IoU, and **Pixel Accuracy**.
    - Logs the metrics for the epoch.
    - Stores the metrics in a history dictionary.
6.  Saves model checkpoints (latest and best).
7.  Saves the final `training_metrics.json` with all epoch history.

## How to Run
```bash
python scripts/train.py --config configs/local_config.yaml
```
"""

import os
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
# --- [ FIX ] ---
# Use the modern torch.amp instead of torch.cuda.amp
from torch.amp import GradScaler, autocast
# --- [ END FIX ] ---
from tqdm import tqdm
import numpy as np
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
from src.utils import setup_logger, save_json
from src.dataset import VesselDataset
from src.model import PDA_UNET

# --- [ Loss & Metric Definitions ] ---

class DiceBCELoss(nn.Module):
    """
    Combined Dice Loss and Binary Cross-Entropy Loss.
    """
    def __init__(self, weight_bce=0.5, weight_dice=0.5, smooth=1e-6):
        super(DiceBCELoss, self).__init__()
        self.weight_bce = weight_bce
        self.weight_dice = weight_dice
        self.smooth = smooth
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        # BCE Loss
        bce = self.bce_loss(logits, targets)

        # Dice Loss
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
    # Formula: (TP + TN) / (TP + FP + FN + TN)
    # A simpler way is (TP + TN) / total_pixels
    total_pixels = targets.numel()
    accuracy = (TP + TN) / total_pixels
    
    # --- 2. Dice Coefficient (F1-Score) ---
    # Formula: 2*TP / (2*TP + FP + FN)
    dice = (2. * TP + smooth) / (2. * TP + FP + FN + smooth)
    
    # --- 3. IoU (Jaccard) ---
    # Formula: TP / (TP + FP + FN)
    iou = (TP + smooth) / (TP + FP + FN + smooth)
    
    return dice, iou, accuracy

# --- [ Training & Validation Functions ] ---

def train_one_epoch(model, loader, optimizer, criterion, scaler, device, logger):
    """
    Runs a single epoch of training.
    """
    model.train()
    total_loss = 0.0
    
    # Use tqdm for a progress bar
    for images, masks in tqdm(loader, desc="Training"):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        
        # Use mixed precision (autocast)
        # --- [ FIX ] ---
        # Make autocast device-aware and disable it on CPU
        with autocast(device_type=device.type, enabled=(device.type == 'cuda')):
        # --- [ END FIX ] ---
            logits = model(images)
            loss = criterion(logits, masks)
            
        # Backpropagation
        optimizer.zero_grad()
        # --- [ FIX ] ---
        # scaler.scale(loss).backward() etc. will correctly
        # do nothing if scaler is disabled (on CPU)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        # --- [ END FIX ] ---
        
        total_loss += loss.item()
        
    return total_loss / len(loader)

def validate_one_epoch(model, loader, criterion, device, logger):
    """
    Runs a single epoch of validation.
    """
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_acc = 0.0 # <-- New
    
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Validating"):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            
            logits = model(images)
            loss = criterion(logits, masks)
            
            # Get all three metrics
            dice, iou, acc = calculate_metrics(logits, masks)
            
            total_loss += loss.item()
            total_dice += dice.item()
            total_iou += iou.item()
            total_acc += acc.item() # <-- New
            
    avg_loss = total_loss / len(loader)
    avg_dice = total_dice / len(loader)
    avg_iou = total_iou / len(loader)
    avg_acc = total_acc / len(loader) # <-- New
    
    return avg_loss, avg_dice, avg_iou, avg_acc # <-- New

# --- [ Main Execution ] ---

def main():
    parser = argparse.ArgumentParser(description="Train PDA-UNET model.")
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

    # 1. Load Config and Logger
    try:
        config = load_config(config_path) # Pass the new absolute path
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
        
    log_path = os.path.join(config.get('log_dir', 'logs'), 'training.log')
    logger = setup_logger(log_path)
    logger.info(f"Configuration loaded from {args.config}")

    # 2. Set Up Environment
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # 3. Load Datasets
    data_config = config['data']
    train_img_dir = os.path.join(data_config['processed_root'], 'DRIVE_png', 'training', 'images')
    train_mask_dir = os.path.join(data_config['processed_root'], 'DRIVE_png', 'training', 'masks')
    
    val_img_dir = os.path.join(data_config['processed_root'], 'DRIVE_png', 'test', 'images')
    val_mask_dir = os.path.join(data_config['processed_root'], 'DRIVE_png', 'test', 'masks_manual1')

    train_dataset = VesselDataset(image_dir=train_img_dir, mask_dir=train_mask_dir)
    val_dataset = VesselDataset(image_dir=val_img_dir, mask_dir=val_mask_dir)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training'].get('num_workers', 4),
        # --- [ FIX ] ---
        # Only use pin_memory if on a CUDA device
        pin_memory=(device.type == 'cuda')
        # --- [ END FIX ] ---
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training'].get('num_workers', 4),
        # --- [ FIX ] ---
        # Only use pin_memory if on a CUDA device
        pin_memory=(device.type == 'cuda')
        # --- [ END FIX ] ---
    )
    logger.info(f"Training data: {len(train_dataset)} samples. Validation data: {len(val_dataset)} samples.")

    # 4. Initialize Model, Loss, Optimizer
    model = PDA_UNET(
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels']
    ).to(device)
    
    criterion = DiceBCELoss()
    optimizer = optim.Adam(
        model.parameters(), 
        lr=config['training']['learning_rate']
    )
    # --- [ FIX ] ---
    # Initialize scaler to be device-aware and disable on CPU
    # Removed the incorrect 'device_type' argument
    scaler = GradScaler(enabled=(device.type == 'cuda'))
    # --- [ END FIX ] ---
    
    # 5. Training Loop
    best_val_dice = 0.0
    # Add 'val_accuracy' to our history
    training_history = {
        "epoch": [], 
        "train_loss": [], 
        "val_loss": [], 
        "val_dice": [], 
        "val_iou": [],
        "val_accuracy": [] # <-- New
    }
    
    os.makedirs(config['outputs']['checkpoint_dir'], exist_ok=True)
    
    logger.info(f"--- Starting training for {config['training']['epochs']} epochs ---")
    
    for epoch in range(1, config['training']['epochs'] + 1):
        logger.info(f"\n===== Epoch {epoch}/{config['training']['epochs']} =====")
        
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, logger)
        val_loss, val_dice, val_iou, val_acc = validate_one_epoch(model, val_loader, criterion, device, logger)
        
        # Log and store metrics
        logger.info(f"Epoch {epoch} Summary:")
        logger.info(f"  Train Loss:   {train_loss:.4f}")
        logger.info(f"  Val Loss:     {val_loss:.4f}")
        logger.info(f"  Val Dice:     {val_dice:.4f}  <-- This is your main score")
        logger.info(f"  Val IoU:      {val_iou:.4f}")
        logger.info(f"  Val Accuracy: {val_acc:.4f}  <-- This is the misleading score")
        
        training_history['epoch'].append(epoch)
        training_history['train_loss'].append(train_loss)
        training_history['val_loss'].append(val_loss)
        training_history['val_dice'].append(val_dice)
        training_history['val_iou'].append(val_iou)
        training_history['val_accuracy'].append(val_acc) # <-- New
        
        # 6. Save Checkpoints
        latest_path = os.path.join(config['outputs']['checkpoint_dir'], 'pda_unet_latest.pth')
        torch.save(model.state_dict(), latest_path)
        
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_path = os.path.join(config['outputs']['checkpoint_dir'], 'pda_unet_best_dice.pth')
            torch.save(model.state_dict(), best_path)
            logger.info(f"New best model saved to {best_path} (Val Dice: {val_dice:.4f})")

    # 7. Save Final Metrics
    metrics_path = os.path.join(config['outputs']['metrics_dir'], 'training_metrics.json')
    save_json(training_history, metrics_path)
    logger.info(f"Training complete. Final metrics saved to {metrics_path}")

if __name__ == "__main__":
    main()