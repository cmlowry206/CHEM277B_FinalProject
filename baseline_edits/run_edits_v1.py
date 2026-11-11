from pathlib import Path
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger
from tensorflow.keras.optimizers import Adamax
from tools_edits_v1 import *
import json

# data directory to run
data_dir = Path('data')
# batch size is how many slices the model processes before it updates weights once
batch_size = 1
epochs = 10

# Create directory for training results
results_dir = Path("results/unet")
results_dir.mkdir(parents=True, exist_ok=True)

# Save the best model and training metrics after each epoch
callbacks = [
    ModelCheckpoint(
        "unet_shared_split.keras",
        monitor="val_loss",
        verbose=1,
        save_best_only=True
    ),
    CSVLogger(results_dir / "history.csv")
]

# Uncompress once to enable memory-mapped slice access; needs disk space.
pairs = prepare_files(data_dir, data_dir / 'nii_cache')

# Use splits.json for consistent splits across architectures
# Syntax help from AI

# Load the fixed patient splits
with open("splits.json", "r") as f:
    splits = json.load(f)

train_ids = set(splits["train"])
val_ids = set(splits["val"])

# Select locally downloaded patients belonging to each split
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

# Set random seed for reproducible training
tf.keras.utils.set_random_seed(42)

train_ds, n_train = make_dataset(train_pairs, training=True, batch_size=batch_size)
val_ds, n_val = make_dataset(val_pairs, training=False, batch_size=batch_size)
print(f'Train: {len(train_pairs)} scans / {n_train} slices; '
      f'validation: {len(val_pairs)} scans / {n_val} slices')

model = unet()
model.compile(Adamax(learning_rate = 0.001), loss = combined_loss, # change to combined cross-entropy and Dice loss (multiclass)
              metrics = [iou_coef, dice_coef]) # drop accuracy from metrics since most pixels are background
model.summary()
model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks) # does the training