Here is the minimal, step-by-step guide to set up and run your project in Google Colab using the **fastest method** (using the local Colab machine, not slow Google Drive I/O).

-----

### On Your Local PC (Do this first)

1.  Find your `pda-unet-segmentation` project folder.
2.  **Zip up the entire folder.** Name it `pda-unet.zip`.
3.  Go to your Google Drive, and create a **new folder** named `Colab_Vessel_Project`.
4.  Upload two files into that new `Colab_Vessel_Project` folder:
      * `pda-unet.zip` (your complete project)
      * `DRIVE.zip` (your dataset)

-----

### In Your Google Colab Notebook

Open a new notebook and run these cells one by one.

#### Step 1: Set GPU Runtime

Go to **`Runtime`** \> **`Change runtime type`** and select **`T4 GPU`**.

#### Step 2: Mount Drive & Copy Files

Run this cell. This copies your files from Google Drive to Colab's fast local machine.

```python
from google.colab import drive
drive.mount('/content/drive')

# 1. Copy your project and data from Drive to Colab's fast SSD
print("Copying project ZIP...")
!cp /content/drive/MyDrive/Colab_Vessel_Project/pda-unet.zip /content/

print("Copying data ZIP...")
!cp /content/drive/MyDrive/Colab_Vessel_Project/DRIVE.zip /content/

print("Done copying.")
```

#### Step 3: Unzip Project & Install Dependencies

Run this cell. It unzips your project, moves you into the folder, and installs all requirements.

```bash
# 2. Unzip the project
!unzip -q /content/pda-unet.zip -d /content/

# 3. Move into the project directory
%cd /content/pda-unet-segmentation

# 4. Install requirements
!pip install -r requirements.txt
```

#### Step 4: Create the Colab Config File

Run this cell. You don't need to edit any YAML files. This code **creates the perfect `cloud_config.yaml`** for you, pointing to the fast local paths.

```python
# 5. Create the perfect config file for this Colab session

config_text = """
env: cloud

# --- 1. Data Paths (Using fast Colab local storage) ---
data:
  raw_root: "/content/pda-unet-segmentation/data/raw"
  processed_root: "/content/pda-unet-segmentation/data/processed"

# --- 2. Output Paths (Using fast Colab local storage) ---
log_dir: "/content/pda-unet-segmentation/logs"
outputs:
  checkpoint_dir: "/content/pda-unet-segmentation/outputs/checkpoints"
  metrics_dir: "/content/pda-unet-segmentation/outputs/metrics"
  inference_dir: "/content/pda-unet-segmentation/outputs/inference_results"

# --- 3. Model Parameters ---
model:
  in_channels: 1
  out_channels: 1

# --- 4. Training Hyperparameters ---
training:
  learning_rate: 0.001
  epochs: 50
  batch_size: 16  # A good starting size for the T4 GPU
  num_workers: 2    # The recommended number for Colab
"""

# Write the config to the file
with open('configs/cloud_config.yaml', 'w') as f:
    f.write(config_text)

print("Created 'configs/cloud_config.yaml' successfully!")
```

#### Step 5: Unzip Data

Run this cell. It moves your `DRIVE.zip` and runs the `unzip_data.py` script.

```bash
# 6. Move the data zip into the project
!mv /content/DRIVE.zip /content/pda-unet-segmentation/

# 7. Run the unzip script
!python unzip_data.py
```

#### Step 6: Preprocess and Train\!

Run these cells. This is the final step.

```bash
# 8. Run Preprocessing
!python scripts/preprocess.py --config configs/cloud_config.yaml
```

```bash
# 9. Run Training!
!python scripts/train.py --config configs/cloud_config.yaml
```

#### Step 7: Save Your Results

After training is finished, run this cell to save your trained models (`.pth` files) and log files back to your Google Drive.

```bash
# 10. Zip up all your results (checkpoints, logs, metrics)
!zip -r /content/outputs.zip /content/pda-unet-segmentation/outputs /content/pda-unet-segmentation/logs

# 11. Copy the results ZIP back to your Google Drive
!cp /content/outputs.zip /content/drive/MyDrive/Colab_Vessel_Project/

print("SUCCESS: Saved 'outputs.zip' back to your Google Drive!")
```