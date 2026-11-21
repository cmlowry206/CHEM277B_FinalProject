"""
Functionality for preprocessing, slice sampling, standard 2.5D U-Net architecture, and loss/metric functions.

Written with help from AI tools.
"""

from pathlib import Path

import numpy as np
import nibabel as nib

import tensorflow as tf
from tensorflow.keras.layers import Input, Activation, BatchNormalization, Conv2D, Conv2DTranspose, MaxPooling2D, concatenate
from tensorflow.keras.models import Model

SIZE = (256, 256)

def prepare_files(data_dir, cache_dir="data/nii_cache"):
    """
    Convert compressed NIfTI files to uncompressed files that can be memory-mapped during training.
    """
    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir)

    pairs = []
    images = sorted((data_dir / "images").glob("*.nii.gz"))

    if not images:
        raise FileNotFoundError(f"No .nii.gz images in {data_dir / 'images'}")

    for image in images:
        mask = data_dir / "segmentations" / image.name

        if not mask.exists():
            raise FileNotFoundError(f"Missing mask for {image.name}")

        image_out = (cache_dir / "images" / image.name.removesuffix(".gz"))
        mask_out = (cache_dir / "segmentations" / image.name.removesuffix(".gz"))

        for source, target, dtype in (
            (image, image_out, np.float32),
            (mask, mask_out, np.uint8),
        ):
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)

                nii = nib.load(str(source))
                data = np.asarray(nii.dataobj, dtype=dtype)

                nib.save(nib.Nifti1Image(data, nii.affine, nii.header.copy()), str(target))

                del data

        a = nib.load(str(image_out))
        b = nib.load(str(mask_out))

        if a.shape != b.shape or len(a.shape) != 3:
            raise ValueError(f"Shape mismatch for {image.name}: "
                             f"{a.shape} vs {b.shape}")

        if not np.allclose(a.affine, b.affine, atol=1e-3):
            raise ValueError(f"Affine mismatch for {image.name}")

        pairs.append((image_out, mask_out, a.shape[0]))

    return pairs

def preprocess_slice(vol, z):
    """
    Preprocess three adjacent axial CT slices into one 2.5D input.

    Input: 3D CT volume (Z, H, W) and center-slice index z.
    Output: (256, 256, 3) float32 array.

    Refactored into a standalone function so training and evaluation can use the same process.
    """
    depth = vol.shape[0]

    # Extract center slice and its immediate neighbors
    neighbors = [vol[min(max(z + delta, 0), depth - 1)]
                 for delta in (-1, 0, 1)]

    # Stack the three slices as channels
    x = np.stack(neighbors, axis=-1).astype(np.float32)

    # Clip CT intensities and normalize to [0, 1].
    # Specific values (in HU units) referenced from Myronenko et al.
    x = np.clip(x, -54, 242)
    x = (x + 54.0) / 296.0

    # Resize to model input dimensions (256 x 256)
    x = tf.image.resize(x, SIZE, method="bilinear").numpy().astype(np.float32)

    return x

def make_dataset(pairs, training=False, batch_size=1, neg_per_pos=0.25, tumor_repeat=2, seed=42):
    """
    Generate 2.5D image stacks and center-slice segmentation masks.

    Assumes CT volumes have shape (Z, H, W).

    Input: (256, 256, 3) float32.
    Target: (256, 256, 1) int32.

    When training=True:
    - Keep every slice containing kidney, tumor, or cyst.
    - Repeat tumor-containing slices tumor_repeat times per epoch.
    - Sample neg_per_pos background-only slices per foreground slice.
    - Shuffle the selected slices using a seeded random generator.

    When training=False:
    - Use every slice exactly once, without sampling or shuffling.

    Validation uses every slice exactly once without sampling.

    The seed makes sampling reproducible across runs while allowing different background selections and slice orders each epoch.
    """

    indices = [(i, z)
               for i, (_, _, depth) in enumerate(pairs)
               for z in range(depth)]

    if not indices:
        raise ValueError("No slices found")

    if training:
        # Identify slices containing foreground and tumor
        has_fg = []
        has_tumor = []

        for _, mask_path, _ in pairs:
            seg = np.asanyarray(nib.load(str(mask_path), mmap=True).dataobj)

            has_fg.extend((seg > 0).any(axis=(1, 2)))
            has_tumor.extend((seg == 2).any(axis=(1, 2)))

        has_fg = np.array(has_fg)
        has_tumor = np.array(has_tumor)

        pos_idx = np.flatnonzero(has_fg)
        neg_idx = np.flatnonzero(~has_fg)
        tumor_idx = np.flatnonzero(has_tumor)

        if len(pos_idx) == 0:
            raise ValueError("No slices with foreground found")

        # Sample fewer background-only slices
        n_neg = min(int(neg_per_pos * len(pos_idx)), len(neg_idx))

        # Each tumor-containing slice appears tumor_repeat times total.
        # This increases tumor representation without duplicating entire CT volumes.
        n_extra_tumor = max(tumor_repeat - 1, 0) * len(tumor_idx)

        n_samples = len(pos_idx) + n_neg + n_extra_tumor

        print(f"Foreground slices: {len(pos_idx)}")
        print(f"Tumor slices: {len(tumor_idx)}")
        print(f"Extra tumor samples: {n_extra_tumor}")

    else:
        n_samples = len(indices)

    # Seeded generator keeps random state between epochs
    rng = np.random.default_rng(seed)

    def samples():
        images = [np.asanyarray(nib.load(str(p[0]), mmap=True).dataobj)
                  for p in pairs]

        masks = [np.asanyarray(nib.load(str(p[1]), mmap=True).dataobj)
                 for p in pairs]

        if training:

            # Randomly select background-only slices
            chosen_neg = rng.choice(neg_idx, size=n_neg, replace=False)

            # Include all foreground slices, extra tumor slices, and sampled background-only slices
            extra_tumor = np.tile(tumor_idx, max(tumor_repeat - 1, 0))

            order = np.concatenate([
                pos_idx,
                extra_tumor,
                chosen_neg
            ])

            rng.shuffle(order)

        else:
            # Validation uses every slice exactly once
            order = np.arange(len(indices))

        for k in order:
            i, z = indices[k]

            vol = images[i]
            seg = masks[i]

            # Shared preprocessing for training and evaluation
            x = preprocess_slice(vol, z)

            # Multiclass segmentation of center slice; 0 background, 1 kidney, 2 tumor, 3 cyst
            y = (np.asarray(seg[z])).astype(np.int32)[..., None]
            y = tf.image.resize(y, SIZE, method="nearest").numpy().astype(np.int32)

            yield x, y

    # Specify image and integer-mask shapes for the TensorFlow dataset
    spec = (tf.TensorSpec((*SIZE, 3), tf.float32), tf.TensorSpec((*SIZE, 1), tf.int32))

    ds = tf.data.Dataset.from_generator(samples, output_signature=spec)

    # found this setting that saves the number of slices to show in the tensorflow progress instead of 'Unknown'
    ds = ds.apply(tf.data.experimental.assert_cardinality(n_samples))

    return (ds.batch(batch_size).prefetch(1), n_samples)

# From Markus' Unet architecture.ipynb.
# The filters go from 16->256 instead of 64->1024 to improve run time.
def unet(input_size = (256, 256, 3)):
    inputs = Input(input_size)

    # First DownConvolution / Encoder Leg will begin, so start with Conv2D
    conv1 = Conv2D(filters = 16, kernel_size = (3, 3), padding = "same")(inputs)
    bn1   = Activation("relu")(conv1)
    conv1 = Conv2D(filters = 16, kernel_size = (3, 3), padding = "same")(bn1)
    bn1   = BatchNormalization(axis = 3)(conv1)
    bn1   = Activation("relu")(bn1)
    pool1 = MaxPooling2D(pool_size = (2, 2))(bn1)

    conv2 = Conv2D(filters = 32, kernel_size = (3, 3), padding = "same")(pool1)
    bn2   = Activation("relu")(conv2)
    conv2 = Conv2D(filters = 32, kernel_size = (3, 3), padding = "same")(bn2)
    bn2   = BatchNormalization(axis = 3)(conv2)
    bn2   = Activation("relu")(bn2)
    pool2 = MaxPooling2D(pool_size = (2, 2))(bn2)

    conv3 = Conv2D(filters = 64, kernel_size = (3, 3), padding = "same")(pool2)
    bn3   = Activation("relu")(conv3)
    conv3 = Conv2D(filters = 64, kernel_size = (3, 3), padding = "same")(bn3)
    bn3   = BatchNormalization(axis = 3)(conv3)
    bn3   = Activation("relu")(bn3)
    pool3 = MaxPooling2D(pool_size = (2, 2))(bn3)

    conv4 = Conv2D(filters = 128, kernel_size = (3, 3), padding = "same")(pool3)
    bn4   = Activation("relu")(conv4)
    conv4 = Conv2D(filters = 128, kernel_size = (3, 3), padding = "same")(bn4)
    bn4   = BatchNormalization(axis = 3)(conv4)
    bn4   = Activation("relu")(bn4)
    pool4 = MaxPooling2D(pool_size = (2, 2))(bn4)

    conv5 = Conv2D(filters = 256, kernel_size = (3, 3), padding = "same")(pool4)
    bn5   = Activation("relu")(conv5)
    conv5 = Conv2D(filters = 256, kernel_size = (3, 3), padding = "same")(bn5)
    bn5   = BatchNormalization(axis = 3)(conv5)
    bn5   = Activation("relu")(bn5)

    """ Now UpConvolution / Decoder Leg will begin, so start with Conv2DTranspose
    The gray arrows (in the above image) indicate the skip connections that concatenate the encoder feature map with the decoder, which helps the backward flow of gradients for improved training. """
    """ After every concatenation we again apply two consecutive regular convolutions so that the model can learn to assemble a more precise output """

    up6   = concatenate([Conv2DTranspose(128, kernel_size = (2, 2), strides = (2, 2), padding = "same")(bn5), conv4], axis = 3)
    conv6 = Conv2D(filters = 128, kernel_size = (3, 3), padding = "same")(up6)
    bn6   = Activation("relu")(conv6)
    conv6 = Conv2D(filters = 128, kernel_size = (3, 3), padding = "same")(bn6)
    bn6   = BatchNormalization(axis = 3)(conv6)
    bn6   = Activation("relu")(bn6)

    up7   = concatenate([Conv2DTranspose(64, kernel_size = (2, 2), strides = (2, 2), padding = "same")(bn6), conv3], axis = 3)
    conv7 = Conv2D(filters = 64, kernel_size = (3, 3), padding = "same")(up7)
    bn7   = Activation("relu")(conv7)
    conv7 = Conv2D(filters = 64, kernel_size = (3, 3), padding = "same")(bn7)
    bn7   = BatchNormalization(axis = 3)(conv7)
    bn7   = Activation("relu")(bn7)

    up8   = concatenate([Conv2DTranspose(32, kernel_size = (2, 2), strides = (2, 2), padding = "same")(bn7), conv2], axis = 3)
    conv8 = Conv2D(filters = 32, kernel_size = (3, 3), padding = "same")(up8)
    bn8   = Activation("relu")(conv8)
    conv8 = Conv2D(filters = 32, kernel_size = (3, 3), padding = "same")(bn8)
    bn8   = BatchNormalization(axis = 3)(conv8)
    bn8   = Activation("relu")(bn8)

    up9   = concatenate([Conv2DTranspose(16, kernel_size = (2, 2), strides = (2, 2), padding = "same")(bn8), conv1], axis = 3)
    conv9 = Conv2D(filters = 16, kernel_size = (3, 3), padding = "same")(up9)
    bn9   = Activation("relu")(conv9)
    conv9 = Conv2D(filters = 16, kernel_size = (3, 3), padding = "same")(bn9)
    bn9   = BatchNormalization(axis = 3)(conv9)
    bn9   = Activation("relu")(bn9)

    # Final U-Net output layer is four channel softmax (class probabilities for each pixel)
    conv10 = Conv2D(filters = 4, kernel_size = (1, 1), activation = "softmax")(bn9)

    return Model(inputs = [inputs], outputs = [conv10])

# Replace three original binary functions from Markus' Unet architecture.ipynb notebook.

def one_hot_labels(y_true):
    """
    Convert integer labels (0, 1, 2, 3) into one-hot encoded labels with shape (batch, 256, 256, 4).
    
    Need four channels for Dice/IoU calculations.
    """
    y_true = tf.cast(tf.squeeze(y_true, axis=-1), tf.int32)
    return tf.one_hot(y_true, depth=4, dtype=tf.float32)

@tf.keras.utils.register_keras_serializable()
def dice_coef(y_true, y_pred, smooth=1.0):
    """
    Multiclass Dice coefficient.

    Calculate mean soft Dice across foreground classes present in the batch.

    Background is excluded. If no foreground class is present, the metric returns 0.
    """
    y_true = one_hot_labels(y_true)

    intersection = tf.reduce_sum(y_true * y_pred, axis=[0, 1, 2])
    denominator = tf.reduce_sum(y_true + y_pred, axis=[0, 1, 2])

    dice = (2 * intersection + smooth) / (denominator + smooth)

    # Only include foreground classes present in ground truth
    present = tf.reduce_sum(y_true, axis=[0, 1, 2]) > 0
    mask = tf.cast(present[1:], tf.float32)

    return tf.math.divide_no_nan(
        tf.reduce_sum(dice[1:] * mask),
        tf.reduce_sum(mask)
    )

@tf.keras.utils.register_keras_serializable()
def dice_loss(y_true, y_pred):
    """
    Multiclass Dice loss.
    
    Converts Dice into loss than can be minimized.

    Foreground-containing batches receive Dice loss; background-only batches receive zero Dice loss.
    """
    y_true_one_hot = one_hot_labels(y_true)

    # No Dice loss contribution for entirely background-only batches
    has_foreground = tf.reduce_any(y_true_one_hot[..., 1:] > 0)

    return tf.where(
        has_foreground,
        1.0 - dice_coef(y_true, y_pred),
        0.0
    )

@tf.keras.utils.register_keras_serializable()
def iou_coef(y_true, y_pred, smooth=1.0):
    """
    Multiclass IoU coefficient.

    Measures soft intersection over union across foreground classes.
    """
    y_true = one_hot_labels(y_true)

    intersection = tf.reduce_sum(y_true * y_pred, axis=[0, 1, 2])
    union = tf.reduce_sum(y_true + y_pred, axis=[0, 1, 2]) - intersection

    iou = (intersection + smooth) / (union + smooth)

    present = tf.reduce_sum(y_true, axis=[0, 1, 2]) > 0
    mask = tf.cast(present[1:], tf.float32)

    return tf.math.divide_no_nan(
        tf.reduce_sum(iou[1:] * mask),
        tf.reduce_sum(mask)
    )

@tf.keras.utils.register_keras_serializable()
def combined_loss(y_true, y_pred):
    """
    Combined cross-entropy and Dice loss; minimized during training.

    Cross-entropy penalizes incorrect class probabilities at individual pixels.
    
    Dice loss encourages overlap with foreground structures.
    """
    labels = tf.cast(tf.squeeze(y_true, axis=-1), tf.int32)

    cross_entropy = tf.keras.losses.sparse_categorical_crossentropy(
        labels, y_pred
    )

    return tf.reduce_mean(cross_entropy) + dice_loss(y_true, y_pred)