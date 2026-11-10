Kidney tumor segmentation project using the [KiTS23 dataset](https://kits-challenge.org/kits23/).

### 1. Clone the repository

```bash
git clone https://github.com/cmlowry206/CHEM277B_FinalProject
cd CHEM277B_FinalProject
```

### 2. Set up the Conda environment

Create the environment using the provided `environment.yml`:

```bash
conda env create -f environment.yml
```

Activate it:

```bash
conda activate kits
```

Update environment with latest environment.yml file:

```bash
conda env update -f environment.yml --prune
```

### 3. Download the dataset

Download a subset of the KiTS23 dataset directly from Hugging Face.

To download the first 10 cases (default):

```bash
python scripts/download_kits_subset.py
```

To specify a different number of cases:

```bash
python scripts/download_kits_subset.py --num-cases 20
```

The script downloads both the original CT images and their corresponding segmentation masks. It skips files that are already downloaded.

### 4. Dataset organization

Downloaded files are stored locally in the following structure:

```text
data/
├── images/
│   ├── case_00000.nii.gz
│   ├── case_00001.nii.gz
│   └── ...
└── segmentations/
    ├── case_00000.nii.gz
    ├── case_00001.nii.gz
    └── ...
```

Each CT image has a matching segmentation mask with the same filename.

**Note:** The `data/` directory is included in `.gitignore`. Dataset files are stored locally and are not pushed to GitHub. Each team member should run the download script independently.

### 5. Running

The python/ directory has python scripts for running the unet model and processing the images. To run:

`python python/run.py`

The script will process all the images in the data/ folder with a 80/20 split for training and validation.

### Running the Edited Baseline

Download 20 cases:

```bash
python scripts/download_kits_subset.py --num-cases 20
```

From the repo root, train the model by running:

```bash
python baseline_edits/run_edits_v1.py
```

The checkpoint with lowest validation loss is saved as `unet_20cases.keras`.

After training, run:
```bash
python baseline_edits/evaluate_baseline.py
```

This loads the saved model, generates predictions for each slice, and reconstructs full-volume masks. It calculates per-class Dice for each patient and mean foreground Dice. It also generates overlays comparing ground truth and predicted masks.


### 6. Dependencies

The initial Conda environment includes:

- Python 3.10
- NumPy
- NiBabel
- Matplotlib
- JupyterLab
- Hugging Face Hub

Additional dependencies for model development and training will be added as needed.

### Dataset Information and License

Dataset distribution:

- [Official GitHub repository](https://github.com/neheller/kits23): Contains annotations, segmentation masks, and dataset tools.
- [Hugging Face dataset](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging): Hosts the original CT imaging files and additional interpolated images.

We use the original CT images and their corresponding consolidated segmentation masks. We currently do not plan to use the interpolated images and raw annotation files.

**Data license:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).

### References

This `README.md` was written with assistance from AI tools.