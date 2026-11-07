
from pathlib import Path
import numpy as np
import nibabel as nib
import tensorflow as tf
from tensorflow.keras.layers import Input, Activation, BatchNormalization, Conv2D, Conv2DTranspose, MaxPooling2D, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K

SIZE = (256, 256)

def prepare_files(data_dir, cache_dir="data/nii_cache"):
    """
    Convert compressed NIfTI files to uncompressed files
    that can be memory-mapped during training.

    This function was written with AI tools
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


def make_dataset(pairs, training=False, batch_size=1):
    """
    Generate 2.5D image stacks and center-slice masks.

    Assumes volume shape (Z, H, W).

    Input:  (256, 256, 3)
    Target: (256, 256, 1)

    This function was written with AI tools
    """

    indices = [(i, z)
               for i, (_, _, depth) in enumerate(pairs)
               for z in range(depth)]

    if not indices:
        raise ValueError("No slices found")

    def samples():
        images = [np.asanyarray(nib.load(str(p[0]), mmap=True).dataobj)
                  for p in pairs]

        masks = [np.asanyarray(nib.load(str(p[1]), mmap=True).dataobj)
                 for p in pairs]

        order = np.arange(len(indices))

        if training:
            np.random.default_rng().shuffle(order)

        for k in order:
            i, z = indices[k]

            vol = images[i]
            seg = masks[i]
            depth = vol.shape[0]

            neighbors = [vol[min(max(z + delta, 0), depth - 1)]
                         for delta in (-1, 0, 1)]

            x = np.stack(neighbors, axis=-1).astype(np.float32)

            # Example CT intensity window.
            # Adjust for the anatomy being segmented.
            x = np.clip(x, -1000, 1000)
            x = (x + 1000.0) / 2000.0

            x = tf.image.resize(x, SIZE, method="bilinear").numpy().astype(np.float32)

            # Binary segmentation of center slice.
            y = (np.asarray(seg[z]) > 0).astype(np.float32)[..., None]

            y = tf.image.resize(y, SIZE, method="nearest").numpy().astype(np.float32)

            yield x, y

    spec = (tf.TensorSpec((*SIZE, 3), tf.float32), tf.TensorSpec((*SIZE, 1), tf.float32))

    ds = tf.data.Dataset.from_generator(samples, output_signature=spec)

    return (ds.batch(batch_size).prefetch(1), len(indices))

'''
This is from Markus' Unet architecture.ipynb with the only modification
being that the filters go from 16->256 instead of 64->1024
This is to improve run time
'''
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

    conv10 = Conv2D(filters = 1, kernel_size = (1, 1), activation = "sigmoid")(bn9)

    return Model(inputs = [inputs], outputs = [conv10])

# function to create dice coefficient (from Markus' notebook)
def dice_coef(y_true, y_pred, smooth = 100):
    y_true_flatten = K.flatten(y_true)
    y_pred_flatten = K.flatten(y_pred)

    intersection = K.sum(y_true_flatten * y_pred_flatten)
    union = K.sum(y_true_flatten) + K.sum(y_pred_flatten)
    return (2 * intersection + smooth) / (union + smooth)

# function to create dice loss (from Markus' notebook)
def dice_loss(y_true, y_pred, smooth = 100):
    return -dice_coef(y_true, y_pred, smooth)

# function to create iou coefficient (from Markus' notebook)
def iou_coef(y_true, y_pred, smooth = 100):
    intersection = K.sum(y_true * y_pred)
    sum = K.sum(y_true + y_pred)
    iou = (intersection + smooth) / (sum - intersection + smooth)
    return iou
