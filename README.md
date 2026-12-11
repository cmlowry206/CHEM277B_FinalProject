# Kidney Tumor Segmentation

Kidney tumor segmentation project using the [KiTS23 dataset](https://kits-challenge.org/kits23/). We use a multiclass U-Net baseline and a fractal-inspired U-Net to segment kidneys, tumors, and cysts in abdominal CT scans. Both architectures support 2D and 2.5D inputs and use the same training and evaluation pipeline.

## 1. Clone the repository

```bash
git clone https://github.com/cmlowry206/CHEM277B_FinalProject
cd CHEM277B_FinalProject
```

Run the commands below from the repository root.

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

## 3. Download the dataset

The download script retrieves all 489 CT image and segmentation mask pairs from a pinned revision of the [KiTS-Challenge-Imaging dataset on Hugging Face](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging). It checks the patient IDs in [`reference/all_splits.json`](reference/all_splits.json) before downloading. Hugging Face Hub reuses previously downloaded files.

```bash
python scripts/download_kits_subset.py
python scripts/download_kits_subset.py --dir ~/my_data
```

Downloading the full dataset requires substantial storage and time, especially once the NIfTI cache is generated.

The script has an optional --num-cases argument to download a subset of cases (based on the references split file so the train/validation/test cases remain the same).

**A full sample run script is provided to show the entire flow with only 10 cases. See section at the very bottom.**

## 4. Downloaded dataset organization

By default, downloads go into the gitignored `data/` directory. Training and evaluation create `nii_cache/` as needed for uncompressed volumes.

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

## 5. Train and evaluate a model

### Model and preprocessing

Each model predicts four mutually exclusive pixel classes:
- 0: Background
- 1: Kidney
- 2: Tumor
- 3: Cyst

Use `--dim` for 2.5D input: three neighboring axial CT slices predict the center-slice segmentation. Without `--dim`, the input is a single 2D slice. Both modes resize inputs to 256 × 256 pixels.

The shared pipeline clips CT intensities to −54 to 242 HU and scales them to [0, 1]. The clipping bounds come from [Myronenko et al](https://arxiv.org/pdf/2310.04110). Masks use integer class labels. During training, the pipeline retains all foreground-containing slices, includes one extra copy of each tumor-containing slice per epoch, and samples background-only slices at a ratio of 0.25 per foreground slice. Validation uses every slice once, without sampling or shuffling.

Both models use combined sparse categorical cross-entropy and foreground Dice loss, with soft foreground Dice and IoU monitored during training. Training uses Adamax (learning rate 0.001), a default batch size of 1, and seed 42. The standard U-Net has encoder filters 16, 32, 64, 128, and 256 and a four-channel softmax output. The Fractal U-Net uses additional multi-path convolutional blocks.

### Training

After downloading the data, use `run.py` to train the model. If the experiment directory does not yet exist, the script checks for all 489 image and mask pairs, creates the directory, and generates `splits.json` by sorting and shuffling the expected patient IDs with a fixed seed. This assigns 391 patients to training, 49 to validation, and 49 to testing. An existing experiment directory uses its saved `splits.json`, which can be supplied in advance for a smaller experiment.

Run `python python/run.py --help` to see the training options.

```text
--data DATA        Directory containing images/ and segmentations/ (default: data/)
--dir DIR          Experiment directory (default: unet_results/)
--epochs EPOCHS    Additional epochs to train (default: 1)
--run-fractal      Use Fractal U-Net (default: standard U-Net)
--dim              Use three-slice 2.5D input (default: single-slice 2D)
--batch-size N     Batch size for training and validation (default: 1)
--precision MODE   float32 or mixed_float16 (default: float32)
```

Default paths are relative to the repository root. On the full dataset, the preprocessed training and validation arrays alone use about 27 GiB of RAM in `float32` or 16 GiB in `mixed_float16`.

```bash
# Train 2.5D U-Net for 10 epochs with the default data and experiment paths
python python/run.py --dim --epochs 10

# Train 2D U-Net for one epoch with custom data and experiment paths
python python/run.py --data ~/my_data --dir ~/my_unet_results
```

Each invocation's `--epochs` value means additional epochs. The default is 1 epoch. To resume the same experiment for five more epochs, rerun the command with the same arguments, but with `--epochs 5`. The script loads `latest_model.keras` with its saved optimizer state and appends to `history.csv`. `best_model.keras` is kept separately and updated only if validation loss improves. The script also checks the saved `run_config.json` to prevent accidentally changing settings on subsequent runs. Use a new `--dir` for each different experiment.

## 6. Evaluate the best checkpoint

Evaluation loads `best_model.keras` from the experiment directory and reads `run_config.json` for the input dimensions and CT preprocessing settings. Pass the same `--dir` and `--data` paths used for training if you used custom paths. Inference uses a separate `--batch-size` with a default of 8.

Evaluation defaults to `--split val` and uses the validation patients recorded in `run_config.json`. Once model choices are final, use `--split test` to evaluate the held-out patients listed in `splits.json`. To replace existing results for the selected split, add `--overwrite-evaluation`.

The script reconstructs the complete 3D segmentation for each patient and computes hard, patient-level 3D Dice for kidney, tumor, and cyst. It also reports mean foreground Dice across applicable classes and Dice for three overlapping KiTS23 regions. Kidney and masses combines labels 1-3, kidney mass combines labels 2 and 3, and tumor uses label 2. These metrics differ from the training-time, batch-level soft Dice and IoU.

Our held-out test set comes from the public KiTS23 training cohort. We record `NaN` when a region is absent from both prediction and ground truth. The [official challenge](https://github.com/neheller/kits23) evaluates a separate test cohort, also reports Surface Dice, and assigns a Dice of 1 when both masks are empty.

The experiment directory holds the checkpoints, configuration, and results. The test CSV and figures appear only after running test evaluation.

```text
unet_results/
├── splits.json
├── run_config.json
├── history.csv
├── best_model.keras
├── latest_model.keras
├── metrics.csv
├── figures/
│   ├── case_XXXXX_overlay.png
│   └── ...
├── test_metrics.csv
└── test_figures/
    ├── case_XXXXX_overlay.png
    └── ...
```

The overlay figures compare CT images with ground-truth and predicted masks. Saved checkpoints and NIfTI data should remain out of Git.

```bash
# Evaluate the validation patients with the default paths
python python/evaluate.py

# Evaluate the validation patients with custom paths
python python/evaluate.py --data ~/my_data --dir ~/my_unet_results

# Evaluate the held-out test patients for that experiment
python python/evaluate.py --data ~/my_data --dir ~/my_unet_results --split test
```

## 7. Plot Results

A plotting script is provided in `python/plot.py`

It takes in a directory to save the plots to as well as an optional option to only create a certain plot. The directory results to parse are a positional argument

```bash
usage: plot.py [-h] [--plot {means,hist,dice,iou,loss,overlay,all}] [--save-to SAVE_TO] dirs [dirs ...]

Generate plots for model training and evaluation.

positional arguments:
  dirs

options:
  -h, --help            show this help message and exit
  --plot {means,hist,dice,iou,loss,overlay,all}
                        what type of plot to create. Options are {plots} (default all)
  --save-to SAVE_TO     directory to save plots to (default /plot_results)
```

The following plots are created:
- `dice_coef_plots.png` : training and validation dice coefficients over epochs
- `dice_histograms.png` : histogram of kidney, tumor, and cyst dice scores for test cases after evaluation
- `dice_means.png` : mean kidney, tumor, and cyst dice scores across all test cases after evalation
- `iou_coef_plots.png` : training and validation iou coefficients over epochs
- `loss_plots.png` : training and validation loss over epochs
- `overlays/` : a directory containing side by side overlays of all test case images

There is one extra plot routine but it is not used on automatically created data so it is commented out.

### Full-dataset experiment results

We trained four configurations for 20 epochs each using batch size 8 and mixed float16 precision: 2D U-Net, 2.5D U-Net, 2D Fractal U-Net, and 2.5D Fractal U-Net. For each configuration, we evaluated the checkpoint with the lowest validation loss on 49 validation patients and 49 held-out test patients.

View the experiment results on [Google Drive](https://drive.google.com/drive/u/1/folders/1fE2CxpVBzh69BLaTMyDeOMFfxbjoqJnL).

Each experiment folder contains:
- `history.csv` with per-epoch training and validation metrics
- `splits.json` and `run_config.json` with patient assignments and run settings
- `metrics.csv` and `figures/` with validation Dice scores and overlays
- `test_metrics.csv` and `test_figures/` with held-out test Dice scores and overlays
- `best_model.keras` with the lowest-validation-loss checkpoint used for evaluation
- `latest_model.keras` with the final checkpoint, including optimizer state, for resuming training

## 6. Dataset information, license, and references

- [KiTS23 challenge](https://kits-challenge.org/kits23/)
- [Official KiTS23 GitHub repository](https://github.com/neheller/kits23)
- [Hugging Face imaging dataset](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging)
- [Automated 3D Segmentation of Kidneys and Tumors in MICCAI KiTS 2023 Challenge](https://arxiv.org/pdf/2310.04110)

We use the original CT images and corresponding consolidated segmentation masks, not the interpolated images or raw annotation files. The dataset is distributed under Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).

The baseline architecture was adapted from Dr. Hohle's `Unet architecture.ipynb` notebook.

This README and portions of the code were written with assistance from AI tools.

## Sample run script on 10 cases

The full dataset contains almost 500 cases and takes hours to run. For an example working run, we've provided a script `scripts/run_sample.sh` that runs a sample flow on only 10 cases. Run as is with no arguments but see script itself if you want to modify directory locations, epochs, etc.