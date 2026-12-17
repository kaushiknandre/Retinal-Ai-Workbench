
# Blood Vessel Segmentation using PDA-UNET

This project implements a complete pipeline for segmenting blood vessels from retinal images using a **PDA-UNET** architecture. The model is trained on the **DRIVE dataset**.

The pipeline includes:
* **Preprocessing**: Converts raw RGB `.tif` images to 8-bit grayscale using **Principal Component Analysis (PCA)**.
* **PDA-UNET Model**: A U-Net variant featuring a **Pyramid Dilated (ASPP)** bottleneck and **Attention Gates** on skip connections for improved feature-focus.
* **Flexible Configuration**: Easily switch between `local` and `cloud` (e.g., Colab, Kaggle) environments by changing a config file.
* **Full Workflow**: Scripts for preprocessing, training, evaluation, and inference.



## Project Structure

```

pda-unet-segmentation/
│
├── .gitignore
├── README.md
├── requirements.txt
│
├── configs/
│   ├── base\_config.yaml       \# Shared settings
│   ├── local\_config.yaml      \# Settings for local machine
│   └── cloud\_config.yaml      \# Settings for Colab/Kaggle
│
├── data/
│   ├── raw/                   \# Raw DRIVE dataset goes here
│   │   └── DRIVE/
│   └── processed/             \# PNGs created by preprocess.py
│       └── DRIVE\_png/
│
├── docs/
│   ├── setup.md               \# Detailed setup guide
│   └── execution.md           \# Step-by-step run guide
│
├── logs/
│   ├── preprocessing.log
│   └── training.log
│
├── notebooks/                 \# Jupyter notebooks for experimentation
│
├── outputs/
│   ├── checkpoints/           \# Trained .pth models
│   ├── inference\_results/     \# Masks from infer.py
│   └── metrics/               \# .json files for metrics
│
├── scripts/
│   ├── preprocess.py          \# Script to process raw data
│   ├── train.py               \# Script to train the model
│   ├── evaluate.py            \# Script to test the best model
│   └── infer.py               \# Script to run on a new image
│
└── src/
├── **init**.py
├── config\_loader.py       \# Config loading logic
├── dataset.py             \# PyTorch Dataset class
├── model.py               \# PDA-UNET architecture
├── preprocessing.py       \# PCA and image loading logic
└── utils.py               \# Logger, helpers, etc.

```

## Quick Start

### 1. Setup
Get your environment, data, and configuration set up by following the **[Detailed Setup Guide](docs/setup.md)**.

### 2. Execution
Run the full pipeline (preprocess, train, evaluate, infer) by following the **[Step-by-Step Execution Guide](docs/execution.md)**.

use python version 3.12.2
pip version 25.3