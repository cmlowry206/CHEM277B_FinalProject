# Kidney tumor segmentation project using the [KiTS23 dataset](https://kits-challenge.org/kits23/).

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

### 5. Running the baseline U-Net

The updated baseline uses a 2.5D U-Net for multiclass segmentation of the KiTS23 dataset.

The model predicts four mutually exclusive classes:
- Background (0)
- Kidney (1)
- Tumor (2)
- Cyst (3)

It takes three neighboring axial CT slices as input and predicts the segmentation of the center slice.

To download the first 30 cases:

```bash
python scripts/download_kits_subset.py --num-cases 30
```

The download script skips files that are already present.

The `splits.json` file defines fixed patient-level splits for the 489 labeled KiTS23 cases.

The training and evaluation scripts select locally downloaded patients according to these assignments. This allows different architectures to use consistent patient splits and avoids patient overlap between training, validation, and testing.

Downloading 30 cases does not mean all 30 are used for training. For the first 30 downloaded cases, the fixed splits contain 19 training patients, 5 validation patients, and 6 test patients.

To train the model, from the repository root, run:

```bash
python baseline_edits/run_edits_v1.py
```

The training pipeline:
- Uses three adjacent axial CT slices, resized to 256 × 256.
- Clips CT intensities to −54 to 242 HU and normalizes them to [0, 1].
- Retains all foreground-containing training slices.
- Includes tumor-containing slices twice per epoch.
- Samples background-only slices at a ratio of 0.25 per foreground slice.
- Uses combined sparse categorical cross-entropy and foreground Dice loss.
- Tracks foreground soft Dice and IoU during training.
- Uses all validation slices without sampling or shuffling.
- Sets random seeds for reproducibility.

The U-Net uses encoder filters of 16, 32, 64, 128, and 256, with skip connections and a four-channel softmax output.

Training uses Adamax with a learning rate of 0.001, a batch size of 1, and 10 epochs.

The model with the lowest validation loss is saved as `unet_shared_split.keras` in the repository root. Epoch-level training and validation metrics are saved to `results/unet/history.csv`.

The pipeline also creates uncompressed NIfTI files in data/nii_cache/ to enable memory-mapped access. These files require additional disk space.

After training, run:

```bash
python baseline_edits/evaluate_baseline.py
```

The evaluation script loads the best checkpoint and reconstructs full 3D segmentation volumes for the downloaded validation patients. It calculates:
- Per-class 3D Dice for kidney, tumor, and cyst.
- Mean foreground Dice across defined classes.
- KiTS23 region Dice for kidney and masses (labels 1, 2, 3), kidney mass (labels 2, 3), and tumor (label 2).
- Ground-truth and predicted voxel counts.

Training-time Dice and IoU are soft, batch-level metrics. Evaluation uses hard segmentation labels and calculates Dice over complete patient volumes.

Evaluation outputs are saved to:

```text
results/unet/
├── history.csv
├── metrics.csv
└── figures/
    ├── case_00001_overlay.png
    └── ...
```

The figures compare original CT slices, ground-truth masks, and predicted segmentation masks.

The baseline was trained using the first 30 downloaded cases, corresponding to 19 training and 5 validation patients under the fixed split.

Mean patient-level validation Dice:
- Kidney: 0.780
- Tumor: 0.083
- Kidney and masses (KiTS23): 0.718

The model achieved relatively strong kidney segmentation in several patients, but tumor segmentation remains challenging.

These preliminary results are based on only five validation patients and should not be interpreted as performance on the complete KiTS23 dataset.

The baseline establishes a reference for future comparisons with Fractal U-Net and Transformer-based segmentation architectures.

### 6. Dependencies

The initial Conda environment includes:

- Python 3.10
- NumPy
- NiBabel
- Matplotlib
- JupyterLab
- Hugging Face Hub

Additional dependencies for model development and training will be added as needed.

### Dataset information and license

Dataset distribution:

- [Official GitHub repository](https://github.com/neheller/kits23): Contains annotations, segmentation masks, and dataset tools.
- [Hugging Face dataset](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging): Hosts the original CT imaging files and additional interpolated images.

We use the original CT images and their corresponding consolidated segmentation masks. We currently do not plan to use the interpolated images and raw annotation files.

**Data license:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).

### References

- [Automated 3D Segmentation of Kidneys and Tumors in MICCAI KiTS 2023 Challenge](https://arxiv.org/pdf/2310.04110).
- Functionality adapted from Markus' `Unet architecture.ipynb` notebook.
- This `README.md` was written with help from AI tools.