
## Blood Vessels Segmentation Project File Structure

```markdown
give me a file structure for training and inferece of trained model. The project is blood vessels segemntation using PCA(preprocessing) and PDA-UNET architechture.

**Key requirements**
- The model is being trained on the PDA-UNET architecture.
- The model needs to be trained on DRIVE data set.
- The model might be trained in cloud (Colab, Kaggle, etc. like notebook environment)/on device.
- The images are preprocessed with PCA from RGB to 8-bit grayscale images.
- By setting environment from device to cloud the configurations should be changed.
- You need to convert the .tif, .gif(without any motion), into a standard .png image format and store them for training, testing and inference.
- the project requires logging.
- the images size is to be extracted from the images itself instead specifying manually.
- include documentation for setup and execution.

**file structure of drive dataset**
DRIVE
|-test
|--1st_manual
|--2nd_manual
|--images
|--mask
|-training
|--1st_manual
|--images
|--mask
```

## coding
```markdown
now let's code the project files.

- config_loader.py
- dataset.py
- preprocessing.py
- utils.py


**Instructions**
- write clean code.
- write documentation in file itself in the markdown format.
- write comments for key lines like explaining what is going on.
- use the modular functions and objects mixed approach.
```