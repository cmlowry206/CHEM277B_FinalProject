from pathlib import Path
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import Adamax
from tools_edits_v1 import *

# data directory to run
data_dir = Path('data')
# batch size is how many slices the model processes before it updates weights once
batch_size = 2
epochs = 10

# Saves the model with the lowest validation loss
callbacks  = [ModelCheckpoint('unet_20cases.keras', monitor='val_loss', verbose = 1, save_best_only = True)]

# Uncompress once to enable memory-mapped slice access; needs disk space.
pairs = prepare_files(data_dir, data_dir / 'nii_cache')

# Compare 10-case and 20-case models on identical validation scans
val_ids = {"case_00008", "case_00001"}

train_pairs = [
    pair for pair in pairs
    if pair[0].stem not in val_ids
]

val_pairs = [
    pair for pair in pairs
    if pair[0].stem in val_ids
]

train_ds, n_train = make_dataset(train_pairs, training=True, batch_size=batch_size)
val_ds, n_val = make_dataset(val_pairs, training=False, batch_size=batch_size)
print(f'Train: {len(train_pairs)} scans / {n_train} slices; '
      f'validation: {len(val_pairs)} scans / {n_val} slices')

model = unet()
model.compile(Adamax(learning_rate = 0.001), loss = combined_loss, # change to combined cross-entropy and Dice loss (multiclass)
              metrics = [iou_coef, dice_coef]) # drop accuracy from metrics since most pixels are background
model.summary()
model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks) # does the training