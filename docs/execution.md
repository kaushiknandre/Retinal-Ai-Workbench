# Execution Guide

This guide provides the step-by-step commands to run the full project pipeline.

**Important**: For every command, you must specify which configuration file to use with the `--config` flag.
* For local use: `--config configs/local_config.yaml`
* For cloud use: `--config configs/cloud_config.yaml`

---

## 1. Preprocessing

This script converts the raw `.tif` and `.gif` files from the `data/raw/` directory into processed 8-bit grayscale `.png` files, saving them in `data/processed/`. This only needs to be run once.

```bash
python scripts/preprocess.py --config configs/local_config.yaml
````

You can monitor its progress in the console and check `logs/preprocessing.log` for details.

-----

## 2\. Training

This script loads the preprocessed data, builds the PDA-UNET model, and runs the training loop for the number of epochs specified in your config file.

```bash
python scripts/train.py --config configs/local_config.yaml
```

**During training:**

  * A progress bar will show training and validation progress for each epoch.
  * Logs are saved to `logs/training.log`.
  * The model with the best validation Dice score is saved to `outputs/checkpoints/pda_unet_best_dice.pth`.
  * The latest epoch's model is saved to `outputs/checkpoints/pda_unet_latest.pth`.
  * A complete epoch-by-epoch history is saved to `outputs/metrics/training_metrics.json`.

-----

## 3\. Evaluation

This script loads your best-trained checkpoint and evaluates it against the test dataset (using the first manual mask). It provides the final, definitive metrics for your model.

```bash
python scripts/evaluate.py \
    --config configs/local_config.yaml \
    --checkpoint "outputs/checkpoints/pda_unet_best_dice.pth"
```

The final metrics (Test Loss, Test Dice, Test IoU) will be printed to the console and saved in `outputs/metrics/evaluation_metrics.json`.

-----

## 4\. Inference

This script allows you to use your trained model to generate a segmentation mask for a new, single image.

```bash
python scripts/infer.py \
    --input "path/to/your_new_image.tif" \
    --output "outputs/inference_results/my_mask.png" \
    --checkpoint "outputs/checkpoints/pda_unet_best_dice.pth"
```

```bash
python scripts/infer.py --input "data/raw/DRIVE/test/images/09_test.tif"  --output "outputs/inference_resu
lts/09_mask.png"  --checkpoint "outputs/checkpoints/pda_unet_best_dice.pth"
```



**Arguments:**

  * `--input`: Path to your raw, 3-channel RGB image.
  * `--output`: Path where you want to save the 8-bit binary mask.
  * `--checkpoint`: Path to your trained `.pth` model file.

The script will automatically apply the same PCA preprocessing to your input image before running the model.

```