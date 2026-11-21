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

# Training configuration; keep identical across architectures for fair comparison
data_dir = Path('data')
batch_size = 1 # Number of slices processed per weight
epochs = 10

# Create directory for training results
results_dir = Path("results/unet")
results_dir.mkdir(parents=True, exist_ok=True)

# Save the model with the lowest validation loss and log metrics after each epoch
callbacks = [
    ModelCheckpoint(
        "unet_shared_split.keras",
        monitor="val_loss",
        verbose=1,
        save_best_only=True
    ),
    CSVLogger(results_dir / "history.csv")
]

# Decompress NIfTI files once to allow memory-mapped access to CT slices.
# Uncompressed files need additional disk space.
pairs = prepare_files(data_dir, data_dir / 'nii_cache')

# Load the fixed patient-level splits for consistent comparisons across architectures
with open("splits.json", "r") as f:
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

# Use combined cross-entropy and Dice loss for multiclass segmentation.
# Track foreground Dice and IoU instead of pixel accuracy, which can be misleading because background pixels dominate CT images.
model = unet()
model.compile(Adamax(learning_rate = 0.001), loss = combined_loss,
              metrics = [iou_coef, dice_coef])

model.summary()

# Train the model and save the best checkpoint and epoch-level metrics
model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)