"""
Loss and create_splits functions.

Written with AI help.
"""

import tensorflow as tf
import numpy as np
import json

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

def create_splits(data_dir, splits_path, num_cases = None):
    """
        Creates a splits.json file (specified by splits_path) by iterating
        over all the images in data_dir/images, shuffling them and assigning
        each to be in a training, validation, and test group (80/10/10 split).
        Optional num_cases arg specifies how many cases to add to the splits.json
        If not provided, all cases will be added
    """
    # look in subfolder images
    data = data_dir / "images"

    # make sure data directory exists
    if not data.is_dir():
        raise FileNotFoundError(f"{data} does not exist")

    # Sort the list first so that the same downloaded patient set and seed 42 produce the same split across different machines
    # This does not guarantee cross-dataset-size consistency but we agreed that was fine since we are training on all the data
    images = sorted(
        f.name.removesuffix(".nii.gz")
        for f in data.glob("case_*.nii.gz")
        if f.is_file()
    )

    # Add a minimum check for the current 80/10/10 split logic
    if num_cases is None:
        num_cases = len(images)

    if num_cases < 6:
        raise ValueError(
            "At least 6 cases are required for nonempty train, val, and test splits."
        )

    if len(images) < num_cases:
        raise ValueError(f"Need at least {num_cases} in data directory")

    rng = np.random.default_rng(42)
    rng.shuffle(images)

    i = int(num_cases * 0.8)
    j = i + int((num_cases - i) * 0.5)

    # 80% training, 10% validation, 10% testing
    train_ids = images[:i]
    val_ids = images[i:j]
    test_ids = images[j:num_cases]

    # Sort IDs for readability
    splits = {
        "train": sorted(train_ids),
        "val": sorted(val_ids),
        "test": sorted(test_ids)
    }

    # Verify the split
    assert len(set(train_ids + val_ids + test_ids)) == num_cases

    # Save to JSON
    with open(splits_path, "w") as f:
        json.dump(splits, f, indent=4)

    print(f"Saved splits to {splits_path}")
    print(f"Training patients: {len(train_ids)}")
    print(f"Validation patients: {len(val_ids)}")
    print(f"Testing patients: {len(test_ids)}")
