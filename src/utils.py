"""
# Utilities Module
This file provides general-purpose helper functions used across the project.

## Features
- `setup_logger(log_file_path)`: Configures and returns a logger instance
  that writes to both a specified file and the console.
- `get_image_size(path)`: A helper to extract the (width, height)
  of an image file without loading the full image data. This fulfills
  the requirement to get dimensions from the file itself.
- `save_json(data, filepath)`: A simple utility to save
  dictionaries (like metrics or metadata) to a JSON file.
- `load_json(filepath)`: Loads a JSON file into a Python dictionary.

## Usage
```python
# In train.py
from src.utils import setup_logger, save_json
logger = setup_logger('logs/training.log')
logger.info("Starting training...")

metrics = {'dice': 0.95, 'iou': 0.90}
save_json(metrics, 'outputs/evaluation_metrics.json')

# In preprocess.py
from src.utils import get_image_size, save_json
width, height = get_image_size('data/raw/DRIVE/training/images/21_training.tif')
metadata = {'21_training.tif': {'width': width, 'height': height}}
save_json(metadata, 'data/processed/metadata.json')
```
"""

import logging
import sys
import os
import json
from PIL import Image
from typing import Tuple, Dict, Any

def setup_logger(log_file_path: str, 
                 log_level: int = logging.INFO) -> logging.Logger:
    """
    Configures and returns a logger that writes to file and console.

    Args:
        log_file_path (str): Path to the log file.
        log_level (int, optional): The logging level. Defaults to logging.INFO.

    Returns:
        logging.Logger: A configured logger instance.
    """
    # Ensure log directory exists
    log_dir = os.path.dirname(log_file_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    # Get the root logger
    logger = logging.getLogger()
    logger.setLevel(log_level)
    
    # Clear existing handlers to avoid duplicate logs
    if logger.hasHandlers():
        logger.handlers.clear()

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Create file handler
    file_handler = logging.FileHandler(log_file_path)
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger

def get_image_size(path: str) -> Tuple[int, int]:
    """
    Gets the (width, height) of an image file without loading it fully.
    
    Args:
        path (str): The file path to the image.
        
    Returns:
        Tuple[int, int]: A tuple of (width, height).
    """
    try:
        with Image.open(path) as img:
            return img.size # (width, height)
    except Exception as e:
        print(f"Error opening image {path} to get size: {e}", file=sys.stderr)
        return (0, 0)

def save_json(data: Dict, filepath: str):
    """
    Saves a dictionary to a JSON file with pretty printing.
    
    Args:
        data (Dict): The dictionary to save.
        filepath (str): The destination JSON file path.
    """
    # Ensure directory exists
    dir_name = os.path.dirname(filepath)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
        
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=4)

def load_json(filepath: str) -> Dict[str, Any]:
    """
    Loads a JSON file into a Python dictionary.
    
    Args:
        filepath (str): The source JSON file path.
        
    Returns:
        Dict[str, Any]: The loaded dictionary.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"JSON file not found at: {filepath}")
        
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data

if __name__ == '__main__':
    # --- Test Logger ---
    print("--- Testing Logger ---")
    logger = setup_logger('logs_demo/test.log')
    logger.info("This is an info message.")
    logger.warning("This is a warning message.")
    print(f"Log file created at: {os.path.abspath('logs_demo/test.log')}")

    # --- Test JSON ---
    print("\n--- Testing JSON Utils ---")
    demo_data = {'a': 1, 'b': {'c': "test"}}
    save_json(demo_data, 'logs_demo/test.json')
    print(f"JSON file saved at: {os.path.abspath('logs_demo/test.json')}")
    loaded_data = load_json('logs_demo/test.json')
    assert demo_data == loaded_data
    print("JSON save/load test PASSED.")
    
    # --- Test Image Size ---
    print("\n--- Testing Image Size ---")
    # Create a dummy image to test
    dummy_img = Image.new('RGB', (123, 456))
    dummy_path = 'logs_demo/test_img.png'
    dummy_img.save(dummy_path)
    width, height = get_image_size(dummy_path)
    print(f"Image: {dummy_path}, Size: {width}x{height}")
    assert (width, height) == (123, 456)
    print("Get image size test PASSED.")