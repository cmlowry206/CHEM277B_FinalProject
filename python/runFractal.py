from pathlib import Path
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import Adamax
from FractalTools import *
from tools import *

# data directory to run
data_dir = Path('data')
# batch size needs to be 1 because the data is too large to do multiple at a time
batch_size = 1
epochs = 10
callbacks  = [ModelCheckpoint('unet.keras', verbose = 0, save_best_only = True)]

# Uncompress once to enable memory-mapped slice access; needs disk space.
pairs = prepare_files(data_dir, data_dir / 'nii_cache')
train_pairs, val_pairs = train_test_split(pairs, test_size=0.2, random_state=42)
train_ds, n_train = make_dataset(train_pairs, training=True, batch_size=batch_size)
val_ds, n_val = make_dataset(val_pairs, training=False, batch_size=batch_size)
print(f'Train: {len(train_pairs)} scans / {n_train} slices; '
      f'validation: {len(val_pairs)} scans / {n_val} slices')

frc_m  = build_fractal_unet()
#frc_m .summary()
frc_m.compile(optimizer="adam", loss="binary_crossentropy")
#frc_m..fit(train_images, train_masks, batch_size=8, epochs=50)

model = fractal_unet(frc_m)
model.compile(Adamax(learning_rate = 0.001), loss = dice_loss,
              metrics = ['accuracy', iou_coef, dice_coef])
model.summary()
model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)