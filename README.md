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

The download script retrieves original CT images and matching segmentation masks from a pinned revision of the [KiTS-Challenge-Imaging dataset on Hugging Face](https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging). The downloader creates `data/` by default and reuses files already downloaded.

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

The labeled patient IDs omit case_00300 through case_00399. The downloader selects available cases. Allow disk space for both the downloads and the preprocessed slice cache.

## 4. Downloaded dataset organization

The gitignored `data/` directory contains the downloaded scans, masks, and generated cache.

```text
data/
├── images/
│   ├── case_00000.nii.gz
│   └── ...
├── segmentations/
│   ├── case_00000.nii.gz
│   └── ...
└── slice_cache/
```

Training and evaluation preprocess missing cases in parallel and save resized
images and masks in `slice_cache/` under the selected data directory. Later
runs reuse the cache, including across 2D and 2.5D experiments.

## 5. Train and evaluate a U-Net

### Model and preprocessing

Each model predicts four mutually exclusive pixel classes:
- 0: Background
- 1: Kidney
- 2: Tumor
- 3: Cyst

Use `--dim` for 2.5D input: three neighboring axial CT slices predict the center-slice segmentation. Without `--dim`, the input is a single 2D slice. Both modes resize inputs to 256 × 256 pixels.

The shared pipeline clips CT intensities to −54 to 242 HU, normalizes them to [0, 1], and uses integer multiclass masks. During training, it retains all foreground-containing slices, repeats tumor-containing slices twice per epoch, and samples background-only slices at a ratio of 0.25 per foreground slice. Validation uses every slice once, without sampling or shuffling.

Both models use combined sparse categorical cross-entropy and foreground Dice loss, with soft foreground Dice and IoU monitored during training. Training uses Adamax (learning rate 0.001) and seed 42. The default training settings are batch size 1 and float32. Validation during training uses batch size 1. The standard U-Net has encoder filters 16, 32, 64, 128, and 256 and a four-channel softmax output. The Fractal U-Net uses additional multi-path convolutional blocks.

### Training

After downloading the data, run `python/run.py` from the repository root.
For a new experiment, choose a `--dir` that does not exist yet and let the
script create it. If you choose a nested path, its parent directory must
exist. The script writes a seeded patient split to `splits.json` in that
experiment directory. The same downloaded patient IDs and `--num-cases`
setting produce the same split. An existing experiment directory must
contain `splits.json`, which the script reuses.

| Option | Behavior and default |
| --- | --- |
| `--data DATA` | Dataset containing `images/` and `segmentations/`. Defaults to `data/`. |
| `--dir DIR` | Experiment directory. Defaults to `unet_results/`. |
| `--num-cases N` | Number of patients in a new split. Defaults to all downloaded patients. |
| `--epochs N` | Additional epochs to train. Defaults to 1. |
| `--run-fractal` | Selects Fractal U-Net. The default is standard U-Net. |
| `--dim` | Selects 2.5D input. The default is 2D. |
| `--batch-size N` | Training batch size. Defaults to 1. |
| `--precision POLICY` | `float32` or `mixed_float16`. Defaults to `float32`. |
| `--require-gpu` | Stops before preprocessing if TensorFlow cannot see a GPU. |
| `--cache-workers N` | Parallel cache workers. Defaults to 6. |
| `--slice-cache DIR` | Sets the cache location. Defaults to `slice_cache/` under `--data`. |

Train a fresh 2D U-Net experiment with mixed FP16 on a GPU.

```bash
python python/run.py --dir data/unet_2d_fp16 --epochs 10 \
  --batch-size 8 --precision mixed_float16 --require-gpu
```

Run a small 2.5D Fractal experiment on a ten-patient subset.

```bash
python python/run.py --dir data/fractal_25d_smoke --num-cases 10 --run-fractal --dim
```

Each invocation's `--epochs` value means additional epochs. The default is 1 epoch. To resume the same experiment for five more epochs, rerun the command with the same arguments, but with `--epochs 5`. The script loads `latest_model.keras` with its saved optimizer state and appends to `history.csv`. `best_model.keras` is kept separately and updated only if validation loss improves. The script also checks the saved `run_config.json` to prevent accidentally changing settings on subsequent runs. Use a new `--dir` for each different experiment.

### Evaluate the best checkpoint

Evaluation loads `best_model.keras`, selected by validation loss. It reads the
saved input dimensions and preprocessing settings from `run_config.json`
and uses the same data and slice cache as training. Inference defaults to
batch size 16, configurable with `--batch-size`.

| Split | Patients | Outputs inside `--dir` |
| --- | --- | --- |
| `--split val` (default) | Validation IDs recorded in `run_config.json` | `metrics.csv` and `figures/` |
| `--split test` | Held-out test IDs from `splits.json` | `test_metrics.csv` and `test_figures/` |

Use the same `--dir` and `--data` as training. If you set a custom
`--slice-cache` during training, pass it here too. Add
`--overwrite-evaluation` to replace existing outputs for the selected
split. Run the test evaluation after the model and evaluation settings
are finalized.

```bash
python python/evaluate.py --dir data/unet_2d_fp16
python python/evaluate.py --dir data/unet_2d_fp16 --split test
```

The script reconstructs a native-resolution 3D segmentation per patient
and computes hard Dice for kidney, tumor, cyst, and three KiTS23 regions.
The regions are kidney and masses (labels 1, 2, 3), kidney mass (labels 2,
3), and tumor (label 2). Mean foreground Dice averages the available
class scores. A class missing from both ground truth and prediction
receives `NaN`. Overlays show the CT image beside the ground truth and
prediction. The experiment also contains `splits.json`,
`run_config.json`, `history.csv`, and both checkpoints.

Keep checkpoints, downloaded data, and generated caches out of Git.
Share selected result summaries separately from the active experiment
directories.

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