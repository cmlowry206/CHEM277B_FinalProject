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

### Running the edited baseline

The edited baseline uses a 2.5D U-Net for multiclass segmentation of the KiTS23 dataset. It predicts four classes: background (0), kidney (1), tumor (2), and cyst (3).

The model takes three neighboring axial CT slices as input and predicts the segmentation of the center slice.

Download 20 cases (or more):

```bash
python scripts/download_kits_subset.py --num-cases 20
```

The splits.json file defines a fixed, reproducible split of the 489 labeled KiTS23 cases:

Training: 391 patients (80%)

Validation: 49 patients (10%)

Testing: 49 patients (10%)

The training and evaluation scripts automatically select the locally downloaded patients belonging to the appropriate split. This allows different model architectures to use consistent patient assignments.

From the repo root, train the model by running:

```bash
python baseline_edits/run_edits_v1.py
```

The training pipeline:

Uses three neighboring axial CT slices as input, resized to 256 × 256.

Clips CT intensities to −54 to 242 HU and normalizes them to [0, 1].

Retains all foreground-containing training slices.

Includes tumor-containing slices twice per epoch.

Samples additional background-only slices at a ratio of 0.25 per foreground slice.

Uses a combined sparse categorical cross-entropy and foreground Dice loss.

Reports foreground Dice and IoU during training.

Validation uses every slice without sampling.

The model with the lowest validation loss is saved as `unet_shared_split.keras` in the current working directory.

After training, run:
```bash
python baseline_edits/evaluate_baseline.py
```

This loads the saved checkpoint and generates predictions for complete CT volumes from the downloaded validation patients.

The evaluation script reports:

Per-class Dice for kidney, tumor, and cyst, plus mean foreground Dice.

KiTS23 region Dice for kidney and masses, kidney mass, and tumor.

Ground-truth and predicted voxel counts.

Visual overlays comparing CT images, ground-truth masks, and predicted masks.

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