"""Train the baseline U-Net using fixed KiTS23 patient splits.

Optionally use a subset manifest to select exactly which patients to train
and validate on, regardless of which other cases are stored locally.

Written with assistance from AI tools.
"""

import argparse
import json
import re
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger, ModelCheckpoint
from tensorflow.keras.optimizers import Adamax

from tools_edits_v1 import (
    prepare_files,
    make_dataset,
    unet,
    combined_loss,
    iou_coef,
    dice_coef,
)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "--manifest",
    type=Path,
    default=None,
    help="JSON file specifying the exact train and validation patient IDs",
)
parser.add_argument(
    "--run-name",
    required=True,
    help="Unique experiment name, for example unet_80train_15val_seed123",
)
args = parser.parse_args()

# Run names are directory names, so allow only simple, portable characters.
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
    parser.error("--run-name must contain only letters, numbers, underscores, and hyphens")

run_dir = Path("results/unet") / args.run_name
if run_dir.exists():
    parser.error(f"Run directory already exists: {run_dir}. Choose a new --run-name.")

# Training configuration
data_dir = Path("data")
batch_size = 1  # Number of slices processed per weight update
epochs = 10

# Load the fixed patient-level splits for consistent architecture comparisons
with open("splits.json", "r") as f:
    splits = json.load(f)

if args.manifest is not None:
    with open(args.manifest, "r") as f:
        manifest = json.load(f)

    train_list = manifest["train"]
    val_list = manifest["val"]

    # Manifests may select only patients in their corresponding master splits.
    if len(train_list) != len(set(train_list)) or len(val_list) != len(set(val_list)):
        raise ValueError("Manifest contains duplicate patient IDs")
    train_ids = set(train_list)
    val_ids = set(val_list)
    if train_ids & val_ids:
        raise ValueError("Manifest has patients in both training and validation")
    if not train_ids <= set(splits["train"]) or not val_ids <= set(splits["val"]):
        raise ValueError("Manifest IDs must belong to their corresponding splits.json groups")

    print(f"Using patient subset from {args.manifest}")
else:
    # Original behavior: use all locally downloaded train/validation patients.
    train_ids = set(splits["train"])
    val_ids = set(splits["val"])

# Decompress NIfTI files for memory-mapped slice access (requires disk space).
# Note: prepare_files currently processes all locally downloaded cases.
pairs = prepare_files(data_dir, data_dir / "nii_cache")

# Select only patients belonging to the requested training/validation groups.
train_pairs = [pair for pair in pairs if pair[0].stem in train_ids]
val_pairs = [pair for pair in pairs if pair[0].stem in val_ids]

# Fail rather than silently train/evaluate on an incomplete selected subset.
if args.manifest is not None:
    available_ids = {pair[0].stem for pair in pairs}
    missing_train = sorted(train_ids - available_ids)
    missing_val = sorted(val_ids - available_ids)
    if missing_train or missing_val:
        raise FileNotFoundError(
            f"Missing selected patients: train={missing_train}, val={missing_val}"
        )

print("Training cases:", [p[0].stem for p in train_pairs])
print("Validation cases:", [p[0].stem for p in val_pairs])

assert train_pairs, "No training cases found."
assert val_pairs, "No validation cases found."

# Reserve a new directory for this run so earlier results cannot be overwritten.
run_dir.mkdir(parents=True, exist_ok=False)

# Record the exact cohorts and training settings for reproducible evaluation.
run_config = {
    "run_name": args.run_name,
    "model": "unet",
    "manifest": str(args.manifest) if args.manifest else None,
    "train": sorted(pair[0].stem for pair in train_pairs),
    "val": sorted(pair[0].stem for pair in val_pairs),
    "seed": 42,
    "batch_size": batch_size,
    "epochs": epochs,
    "optimizer": "Adamax",
    "learning_rate": 0.001,
}
with open(run_dir / "run_config.json", "x") as f:
    json.dump(run_config, f, indent=2)

# Save the best checkpoint and training history within this specific run.
callbacks = [
    ModelCheckpoint(
        run_dir / "best_model.keras",
        monitor="val_loss",
        verbose=1,
        save_best_only=True,
    ),
    CSVLogger(run_dir / "history.csv"),
]

# Set random seed before creating datasets and initializing the model
tf.keras.utils.set_random_seed(42)

# Training samples foreground/tumor slices; validation uses every slice.
train_ds, n_train = make_dataset(train_pairs, training=True, batch_size=batch_size)
val_ds, n_val = make_dataset(val_pairs, training=False, batch_size=batch_size)
print(
    f"Train: {len(train_pairs)} scans / {n_train} slices; "
    f"validation: {len(val_pairs)} scans / {n_val} slices"
)

# Combined sparse cross-entropy and foreground Dice loss for four-class masks.
# Track soft foreground IoU and Dice separately for monitoring.
model = unet()
model.compile(
    optimizer=Adamax(learning_rate=0.001),
    loss=combined_loss,
    metrics=[iou_coef, dice_coef],
)
model.summary()

# Train the model and save the best checkpoint and epoch-level metrics
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    callbacks=callbacks,
)