from pathlib import Path
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import Adamax
from tools import *
from data_prep import *

# data directory to run
data_dir = Path('data')
# batch size needs to be 1 because the data is too large to do multiple at a time
batch_size = 1
epochs = 10
callbacks  = [ModelCheckpoint('unet.keras', verbose = 0, save_best_only = True)]

# Uncompress once to enable memory-mapped slice access; needs disk space.
pairs = prepare_files(data_dir, data_dir / 'nii_cache')
train_pairs, val_pairs = train_test_split(pairs, test_size=0.2, random_state=42)

#Choose Dimension=Ture or False for 2.5D or 2D slices respectively
train_ds, n_train = make_dataset(train_pairs, dimension=True, training=True, batch_size=batch_size, min_clip=-1000, max_clip=1000, normalize=True)
val_ds, n_val = make_dataset(val_pairs, dimension=True, training=False, batch_size=batch_size, min_clip=-1000, max_clip=1000, normalize=True)
print(f'Train: {len(train_pairs)} scans / {n_train} slices; '
      f'validation: {len(val_pairs)} scans / {n_val} slices')

model = unet(dimension=True)
model.compile(Adamax(learning_rate = 0.001), loss = dice_loss,
              metrics = ['accuracy', iou_coef, dice_coef])
model.summary()
model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
