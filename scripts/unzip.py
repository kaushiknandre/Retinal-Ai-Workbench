"""
# Script: Unzip Data
This utility script finds a dataset ZIP file in the project's root
directory and extracts it to the correct location (`data/raw/`).

## Function
1.  Looks for a ZIP file (default: 'DRIVE.zip') in the root folder.
2.  Checks if the target directory ('data/raw/DRIVE') already exists.
    - If it does, the script exits to avoid re-extracting.
    - This check can be skipped using the --force flag.
3.  Extracts the ZIP contents to the 'data/raw/' directory.
4.  Confirms that the expected 'DRIVE' folder was created.

## How to Run
Place your dataset (e.g., 'DRIVE.zip') in the root of the project.

# To run with default 'DRIVE.zip'
python unzip_data.py

# To specify a different zip file
python unzip_data.py --file "my_other_dataset.zip"

# To force re-extraction (deletes 'data/raw/DRIVE' first)
python unzip_data.py --force
"""

import os
import sys
import zipfile
import argparse
import shutil

# --- Configuration ---
# The default name of the zip file to look for
DEFAULT_ZIP_NAME = "DRIVE.zip"

# The directory where the data should be extracted to
TARGET_EXTRACT_PATH = os.path.join("data", "raw")

# The name of the folder we expect to be created after extraction
EXPECTED_CONTENT_DIR = os.path.join(TARGET_EXTRACT_PATH, "DRIVE")
# ---

def main():
    parser = argparse.ArgumentParser(description="Unzip the dataset into data/raw/")
    parser.add_argument(
        "--file",
        type=str,
        default=DEFAULT_ZIP_NAME,
        help=f"The name of the zip file to extract. Default: {DEFAULT_ZIP_NAME}"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-extraction even if the 'data/raw/DRIVE' directory already exists."
    )
    args = parser.parse_args()

    zip_file_path = args.file

    # 1. Check if the ZIP file exists
    if not os.path.exists(zip_file_path):
        print(f"Error: ZIP file not found at '{zip_file_path}'.")
        print("Please download the DRIVE dataset and place it in the project root.")
        sys.exit(1)
        
    # 2. Check if the target directory already exists
    if os.path.exists(EXPECTED_CONTENT_DIR) and not args.force:
        print(f"Data directory '{EXPECTED_CONTENT_DIR}' already exists.")
        print("Skipping extraction. Use --force to re-extract.")
        sys.exit(0)
        
    # 3. Handle --force flag
    if os.path.exists(EXPECTED_CONTENT_DIR) and args.force:
        print(f"Force flag set. Removing existing directory: '{EXPECTED_CONTENT_DIR}'")
        try:
            shutil.rmtree(EXPECTED_CONTENT_DIR)
        except Exception as e:
            print(f"Error: Could not remove existing directory. {e}")
            sys.exit(1)
            
    # 4. Create the target extraction path if it doesn't exist
    os.makedirs(TARGET_EXTRACT_PATH, exist_ok=True)

    # 5. Extract the data
    print(f"Extracting '{zip_file_path}' to '{TARGET_EXTRACT_PATH}'...")
    try:
        with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
            zip_ref.extractall(TARGET_EXTRACT_PATH)
        print("Extraction complete.")
    except zipfile.BadZipFile:
        print(f"Error: '{zip_file_path}' is not a valid ZIP file.")
        sys.exit(1)
    except Exception as e:
        print(f"An error occurred during extraction: {e}")
        sys.exit(1)
        
    # 6. Final verification
    if os.path.exists(EXPECTED_CONTENT_DIR):
        print(f"Success! Data is now available in '{EXPECTED_CONTENT_DIR}'.")
    else:
        print(f"Warning: Extraction finished, but the expected directory")
        print(f"'{EXPECTED_CONTENT_DIR}' was not found.")
        print("Please check the contents of your ZIP file.")

if __name__ == "__main__":
    main()