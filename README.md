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

The download script retrieves original CT images and matching segmentation masks from a pinned revision of the [KiTS-Challenge-Imaging dataset on Hugging Face](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging). Previously downloaded files are reused by the Hugging Face Hub.

For a quick local subset, download the first 10 available patients (default) or specify a count:

```bash
python scripts/download_kits_subset.py
python scripts/download_kits_subset.py --num-cases 30
```

To download all 489 labeled patients or use a custom data directory:

```bash
python scripts/download_kits_subset.py --num-cases all
python scripts/download_kits_subset.py --num-cases 30 --dir my_data
```

The labeled patient IDs omit case_00300 through case_00399; the downloader selects actual available cases instead of assuming every number in the range exists. Downloading the full dataset requires substantial storage and time, especially once the NIfTI cache is generated.

### Reproducible random subsets (recommended for experiments)

The repository-root `splits.json` defines the fixed patient assignments: 391 training, 49 validation, and 49 held-out test cases. To randomly choose a specific number of patients within the fixed training and validation groups:

```bash
python scripts/download_kits_subset.py --num-train 80 --num-val 15 --dir data
```

This uses seed `123` for subset selection and writes:

```bash
subsets/subset_80train_15val_seed123.json
```

The manifest records the exact selected training and validation patient IDs. The held-out test cases are never selected by this mode. With the same master split and seed, increasing a requested count retains the patients selected by a smaller count. Manifests can be committed to Git; the CT data should not be.

## 4. Dataset organization and patient splits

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

Each CT image has a matching segmentation with the same filename. The pipeline decompresses downloaded NIfTI files into `nii_cache/` for memory-mapped slice access; this cache uses additional disk space.

Keep the repository-root `splits.json` unchanged. It is the source of truth for patient-level training, validation, and test assignments. In the original master split, `case_00001` and `case_00008` were assigned to validation because they informed early model development. Using fixed assignments prevents patients from switching groups as additional cases are downloaded.

`create_splits.py` produces an experiment-specific `splits.json` containing only locally downloaded cases, while preserving their master assignments:

```bash
python scripts/create_splits.py --data data --out data/experiments/unet_80_15/splits.json
```

The script creates the output directory if necessary, checks for matching segmentation files, and refuses to overwrite an existing split with different contents. You can supply a different master file with `--master` if needed. Derived splits do not necessarily have an 80/10/10 ratio because they reflect whichever master-assigned cases are downloaded.

Difference between the two files: an experiment `splits.json` lists the downloaded patients and their permanent assignments; a subset manifest selects exactly which training/validation patients to use in a particular run. If `--manifest` is omitted, training uses all available training and validation patients listed in that experiment's splits.json.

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

### Example: reproducible 80-train / 15-validation experiment

After downloading the cases with `--num-train 80 --num-val 15`, create a results directory's split file:

```bash
python scripts/create_splits.py \
    --data data \
    --out data/experiments/unet_80_15/splits.json
```

Train the standard 2.5D U-Net for 10 epochs:

```bash
python python/run.py \
    --data data \
    --dir data/experiments/unet_80_15 \
    --manifest subsets/subset_80train_15val_seed123.json \
    --dim \
    --epochs 10
```

`--data` defaults to the repository’s `data/` directory; `--dir` defaults to `unet_results/`. The chosen `--dir` must already contain `splits.json`; `create_splits.py` creates that directory in the example above. `--manifest` is optional, but recommended for controlled subset comparisons. Training verifies that all selected patients are present and belong to the correct split.

Each invocation's `--epochs` value means additional epochs. The default is 1 epoch. To resume the same experiment for five more epochs, rerun the command with the same `--data`, `--dir`, `--manifest`, `--dim`, and architecture flags, but with `--epochs 5`. The script loads `latest_model.keras` with its saved optimizer state and appends to `history.csv`. `best_model.keras` is kept separately and updated only if validation loss improves. The script also checks the saved `run_config.json` to prevent accidentally changing architecture, dimensions, or patient cohorts when resuming. Use a new `--dir` for each different experiment.

To train the Fractal U-Net on the same patients, create a separate experiment directory and use `--run-fractal`:

```bash
python scripts/create_splits.py \
    --data data \
    --out data/experiments/fractal_80_15/splits.json

python python/run.py \
    --data data \
    --dir data/experiments/fractal_80_15 \
    --manifest subsets/subset_80train_15val_seed123.json \
    --run-fractal \
    --dim \
    --epochs 10
```

### Evaluate the best checkpoint

Evaluate the standard U-Net experiment using the model with the lowest validation loss:

```bash
python python/evaluate_baseline.py \
    --data data \
    --dir data/experiments/unet_80_15 \
    --manifest subsets/subset_80train_15val_seed123.json
```

Evaluation reads `run_config.json` to recover the exact validation patients, input dimensionality, and CT preprocessing settings. The optional `--manifest` verifies that the requested manifest matches the recorded cohorts. To reevaluate an experiment after results already exist, add `--overwrite-evaluation`.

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

The overlay figures compare CT images with ground-truth and predicted masks. Saved checkpoints and NIfTI data should remain out of Git; the small JSON manifests and selected result summaries can be shared separately.

### Previous baseline results (historical)
An earlier 10-epoch 2.5D baseline used the first 30 downloaded cases, with 19 training patients and five validation patients under the fixed master assignments (six held-out test cases). Its mean patient-level validation Dice scores were:
- Kidney: 0.780
- Tumor: 0.083
- Kidney and masses (KiTS23): 0.718

These results are preliminary, based on only five validation patients, and are not results from the reorganized pipeline's integration smoke tests. Larger, consistently selected training/validation cohorts will be used for architecture comparisons.

## 6. Dataset information, license, and references

- [KiTS23 challenge](https://kits-challenge.org/kits23/)
- [Official KiTS23 GitHub repository](https://github.com/neheller/kits23)
- [Hugging Face imaging dataset](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging)
- [Automated 3D Segmentation of Kidneys and Tumors in MICCAI KiTS 2023 Challenge](https://arxiv.org/pdf/2310.04110)

We use the original CT images and corresponding consolidated segmentation masks, not the interpolated images or raw annotation files. The dataset is distributed under Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0). The baseline architecture was adapted from Dr. Hohle's `Unet architecture.ipynb` notebook.

This README and portions of the code were written with assistance from AI tools.