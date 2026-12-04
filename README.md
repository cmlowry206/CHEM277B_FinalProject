# Kidney Tumor Segmentation

Kidney tumor segmentation project using the [KiTS23 dataset](https://kits-challenge.org/kits23/). We use a multiclass U-Net baseline and a fractal-inspired U-Net to segment kidneys, tumors, and cysts in abdominal CT scans. Both architectures support 2D and 2.5D inputs and use the same training and evaluation pipeline.

## 1. Clone the repository

```bash
git clone https://github.com/cmlowry206/CHEM277B_FinalProject
cd CHEM277B_FinalProject
```

The repository is private; GitHub access is required. Run the commands below from the repository root.

## 2. Set up the Conda environment

Create and activate the environment defined in `environment.yml`:

```bash
conda env create -f environment.yml
conda activate kits
```
If the environment already exists, update it after changes to `environment.yml`:

```bash
conda env update -f environment.yml --prune
```

The pipeline uses Python, TensorFlow/Keras, NumPy, NiBabel, Matplotlib, and Hugging Face Hub. Refer to `environment.yml` for the environment specification.

## 3. Download the dataset

The download script retrieves all 489 CT image and segmentation mask pairs from a pinned revision of the [KiTS-Challenge-Imaging dataset on Hugging Face](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging). It checks the patient IDs in [`reference/all_splits.json`](reference/all_splits.json) before downloading. Hugging Face Hub reuses previously downloaded files.

```bash
python scripts/download_kits_subset.py
python scripts/download_kits_subset.py --dir my_data
```

Downloading the full dataset requires substantial storage and time, especially once the NIfTI cache is generated.

## 4. Downloaded dataset organization

By default, downloaded data are stored locally in the gitignored data/ directory:

```text
data/
├── images/
│   ├── case_00000.nii.gz
│   └── ...
├── segmentations/
│   ├── case_00000.nii.gz
│   └── ...
└── nii_cache/
```

## 5. Train and evaluate a U-Net

### Model and preprocessing

Each model predicts four mutually exclusive pixel classes:
- 0: Background
- 1: Kidney
- 2: Tumor
- 3: Cyst

Use `--dim` for 2.5D input: three neighboring axial CT slices predict the center-slice segmentation. Without `--dim`, the input is a single 2D slice. Both modes resize inputs to 256 × 256 pixels.

The shared pipeline clips CT intensities to −54 to 242 HU, normalizes them to [0, 1], and uses integer multiclass masks. During training, it retains all foreground-containing slices, repeats tumor-containing slices twice per epoch, and samples background-only slices at a ratio of 0.25 per foreground slice. Validation uses every slice once, without sampling or shuffling.

Both models use combined sparse categorical cross-entropy and foreground Dice loss, with soft foreground Dice and IoU monitored during training. Training uses Adamax (learning rate 0.001), batch size 1, and seed 42. The standard U-Net has encoder filters 16, 32, 64, 128, and 256 and a four-channel softmax output. The Fractal U-Net uses additional multi-path convolutional blocks.

### Training

After downloading the data, use `run.py` to train the model. For a new experiment directory, the script checks that all 489 image and mask pairs are present, then generates `splits.json` by sorting and shuffling the expected patient IDs with a fixed seed. The experiment directory holds the checkpoints, metrics, and configuration. An existing experiment directory uses its saved `splits.json`.

The `run.py` script takes the following arguments:
```bash
--data DATA             directory containing images/ and segmentations/         (default 'ProjectRoot/data')
--epochs EPOCHS         number of ADDITIONAL epochs to train                    (default 1)
--dir DIR               directory to save (or load) results and configurations  (default 'ProjectRoot/unet_results')
--run-fractal           use Fractal U-Net instead of standard U-Net             (default regular U-Net)
--dim                   use 2.5D (three-slice) input                            (default 2D (one slice))
```

Examples:

```bash
# Train 2.5D U-Net for 10 epochs: (data in /data, results in unet_results/)
python python/run.py --dim --epochs 10

# Train 2D U-Net for 1 epoch, use custom data and results directories : (data in /my_data, results in my_unet_results/)
python python/run.py --data ~/my_data --dir ~/my_unet_results
```

Each invocation's `--epochs` value means additional epochs. The default is 1 epoch. To resume the same experiment for five more epochs, rerun the command with the same arguments, but with `--epochs 5`. The script loads `latest_model.keras` with its saved optimizer state and appends to `history.csv`. `best_model.keras` is kept separately and updated only if validation loss improves. The script also checks the saved `run_config.json` to prevent accidentally changing settings on subsequent runs. Use a new `--dir` for each different experiment.

### Evaluate the best checkpoint

Evaluation reads `run_config.json` to recover the exact validation patients, input dimensionality, and CT preprocessing settings. To reevaluate an experiment after results already exist, add `--overwrite-evaluation`.

The script reconstructs the complete 3D segmentation for each validation patient and computes hard, patient-level 3D Dice for kidney, tumor, and cyst; mean foreground Dice across applicable classes; and the three overlapping KiTS23 regions: kidney and masses (labels 1, 2, 3), kidney mass (labels 2, 3), and tumor (label 2). A missing class in both ground truth and prediction receives `NaN` rather than a misleading score. These evaluation metrics differ from the training-time, batch-level soft Dice and IoU.

Each experiment keeps its results together:

```text
data/experiments/unet_80_15/
├── splits.json
├── run_config.json
├── history.csv
├── best_model.keras
├── latest_model.keras
├── metrics.csv
└── figures/
    ├── case_XXXXX_overlay.png
    └── ...
```

The overlay figures compare CT images with ground-truth and predicted masks. Saved checkpoints and NIfTI data should remain out of Git.

Example evaluation commands:
Evaluate the standard U-Net experiment using the model with the lowest validation loss:

```bash
# Evaluate model saved in default unet_results/ directory on data in default data/ directory:
python python/evaluate.py

# Evalute model save in non default location on data in non default location
python python/evaluate.py --data ~my_data --dir ~my_unet_results
```

## 6. Dataset information, license, and references

- [KiTS23 challenge](https://kits-challenge.org/kits23/)
- [Official KiTS23 GitHub repository](https://github.com/neheller/kits23)
- [Hugging Face imaging dataset](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging)
- [Automated 3D Segmentation of Kidneys and Tumors in MICCAI KiTS 2023 Challenge](https://arxiv.org/pdf/2310.04110)

We use the original CT images and corresponding consolidated segmentation masks, not the interpolated images or raw annotation files. The dataset is distributed under Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0). The baseline architecture was adapted from Dr. Hohle's `Unet architecture.ipynb` notebook.

This README and portions of the code were written with assistance from AI tools.