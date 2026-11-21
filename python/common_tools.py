"""
    loss/metric loss/metric functions.
"""

import tensorflow as tf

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
