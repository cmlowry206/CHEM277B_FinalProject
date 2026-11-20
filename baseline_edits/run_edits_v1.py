"""
Train the baseline 2.5D multiclass U-Net using fixed KiTS23 patient splits in splits.json.

Written with help from AI tools.
"""

import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger
from tensorflow.keras.optimizers import Adamax

from tools_edits_v1 import *

import argparse

# reduce Tensorflow warnings - 2 is show errors but not warnings
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "unet_results"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "--data",
    type=Path,
    default=DATA_DIR,
    help=f"full path to data directory (default {DATA_DIR})",
)
parser.add_argument(
    "--epochs",
    type=int,
    default=1,
    help=f"number of epochs to run (default 1)",
)
parser.add_argument(
    "--dir",
    type=Path,
    default=MODEL_DIR,
    help=f"EXISTING directory for model info, should include splits.json, will have saved unet and history -  (default {MODEL_DIR})",
)

args = parser.parse_args()

# Training configuration; keep identical across architectures for fair comparison
batch_size = 1 # Number of slices processed per weight

model_path = args.dir / "unet.keras"
logger_path = args.dir / "history.csv"
splits_path = args.dir / "splits.json"

# directory and splits should exist before running
if not args.dir.is_dir() or not splits_path.exists():
    raise FileNotFoundError(f"{MODEL_DIR} or splits.json does not exist")

# make sure data directory exists
if not args.data.is_dir():
    raise FileNotFoundError(f"{DATA_DIR} does not exist")

# Save the model with the lowest validation loss and log metrics after each epoch
callbacks = [
    ModelCheckpoint(
        model_path,
        monitor="val_loss",
        verbose=1,
        save_best_only=True
    ),
    CSVLogger(logger_path, append = True)
]

# Decompress NIfTI files once to allow memory-mapped access to CT slices.
# Uncompressed files need additional disk space.
pairs = prepare_files(args.data, args.data / 'nii_cache')

# Load the fixed patient-level splits for consistent comparisons across architectures
with open(splits_path, "r") as f:
    splits = json.load(f)

train_ids = set(splits["train"])
val_ids = set(splits["val"])

# Select downloaded patients belonging to each split
train_pairs = [
    pair for pair in pairs
    if pair[0].stem in train_ids
]

val_pairs = [
    pair for pair in pairs
    if pair[0].stem in val_ids
]

print("Training cases:", [p[0].stem for p in train_pairs])
print("Validation cases:", [p[0].stem for p in val_pairs])

assert train_pairs, "No training cases found."
assert val_pairs, "No validation cases found."

# Set random seed before creating datasets and initializing the model
tf.keras.utils.set_random_seed(42)

# Training uses slice sampling; validation includes all slices
train_ds, n_train = make_dataset(train_pairs, training=True, batch_size=batch_size)
val_ds, n_val = make_dataset(val_pairs, training=False, batch_size=batch_size)

print(f'Train: {len(train_pairs)} scans / {n_train} slices; '
      f'validation: {len(val_pairs)} scans / {n_val} slices')

if model_path.exists():
    model = tf.keras.models.load_model(model_path)


if model_path.exists():
    model = tf.keras.models.load_model(model_path, compile=False)

    model.compile(
        optimizer=Adamax(learning_rate=0.001),
        loss=combined_loss,
        metrics=[iou_coef, dice_coef]
    )
else:
    # Use combined cross-entropy and Dice loss for multiclass segmentation.
    # Track foreground Dice and IoU instead of pixel accuracy, which can be misleading because background pixels dominate CT images.
    model = unet()
    model.compile(Adamax(learning_rate = 0.001), loss = combined_loss,
                  metrics = [iou_coef, dice_coef])

    model.summary()

# Train the model and save the best checkpoint and epoch-level metrics
model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)