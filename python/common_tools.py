"""Shared loss functions, segmentation metrics, and patient splitting tools.

Implements multiclass segmentation metrics for the four KiTS23 labels: 0 = background, 1 = kidney, 2 = tumor, 3 = cyst.

Training minimizes a combination of sparse categorical cross-entropy and foreground Dice loss.
Dice and IoU metrics are calculated using soft class probabilities and averaged over foreground classes present in the ground-truth batch.

Also provides deterministic patient-level train/validation/test splits.

The multiclass functions replace the original binary segmentation functions from Markus' U-Net architecture notebook.

This script was written with assistance from AI tools.
Please see comments which aim to demonstrate our understanding.
"""

import tensorflow as tf
import numpy as np
import json

def one_hot_labels(y_true):
    """
    Convert integer segmentation labels into one-hot class channels.

    Parameters
    ----------
    y_true : tf.Tensor
        Ground-truth labels with shape (batch, H, W, 1).
        Each pixel contains an integer class label from 0 to 3.

    Returns
    -------
    tf.Tensor
        One-hot labels with shape (batch, H, W, 4), using float32.

    Notes
    -----
    One-hot encoding allows direct channel-wise comparison with the four probabilities produced by the model's softmax layer.
    """

    # Remove the singleton label channel to get (batch, H, W).
    y_true = tf.cast(tf.squeeze(y_true, axis=-1), tf.int32)

    # Expand each integer label into four class indicators.
    return tf.one_hot(y_true, depth=4, dtype=tf.float32)

def mean_present_foreground(one_hot, scores):
    """
    Average scores over foreground classes present in the batch.

    Background (class 0) is always excluded.
    Foreground classes absent from the ground truth do not contribute to the average.

    Parameters
    ----------
    one_hot : tf.Tensor
        One-hot ground-truth labels with four class channels.
    scores : tf.Tensor
        Per-class Dice or IoU scores with shape (4,).

    Returns
    -------
    tf.Tensor
        Mean score across present foreground classes.
        Returns zero if none are present.
    """

    # Count the ground-truth pixels of each class over the batch and spatial dimensions, then exclude background.
    present = tf.reduce_sum(one_hot, axis=[0, 1, 2])[1:] > 0

    # Convert the Boolean presence indicators into numeric weights.
    mask = tf.cast(present, tf.float32)

    # Include only the present foreground class scores.
    # divide_no_nan returns zero when no foreground class is present.
    return tf.math.divide_no_nan(tf.reduce_sum(scores[1:] * mask), tf.reduce_sum(mask))


@tf.keras.utils.register_keras_serializable()
def dice_coef(y_true, y_pred, smooth=1.0):
    """
    Calculate the mean soft Dice coefficient for present foreground classes.

    Dice measures the overlap between ground truth and predictions.
    Predicted class probabilities are used directly rather than converting them to discrete class labels.

    Background and absent ground-truth classes are excluded from the final average.

    Parameters
    ----------
    y_true : tf.Tensor
        Integer segmentation labels, shape (batch, H, W, 1).
    y_pred : tf.Tensor
        Predicted class probabilities, shape (batch, H, W, 4).
    smooth : float
        Smoothing constant to stabilize the Dice calculation.

    Returns
    -------
    tf.Tensor
        Mean foreground Dice, or zero if no foreground is present.
    """

    # Match the four-channel representation of the predictions.
    y_true = one_hot_labels(y_true)

    # Sum the soft overlap for each class across the entire batch.
    intersection = tf.reduce_sum(y_true * y_pred, axis=[0, 1, 2])

    # Sum the ground-truth and predicted class volumes.
    denominator = tf.reduce_sum(y_true + y_pred, axis=[0, 1, 2])

    # Calculate a soft Dice score independently for each class.
    dice = (2 * intersection + smooth) / (denominator + smooth)

    # Return the average over present foreground classes only.
    return mean_present_foreground(y_true, dice)

@tf.keras.utils.register_keras_serializable()
def dice_loss(y_true, y_pred):
    """
    Convert foreground Dice into a loss for optimization.

    For batches containing foreground pixels, the loss is 1 - Dice.
    For background-only batches, Dice loss is set to zero.

    Background-only batches can still contribute cross-entropy loss through combined_loss().
    """

    # Check whether any foreground pixel exists in the batch.
    has_foreground = tf.reduce_any(y_true > 0)

    # Avoid penalizing the foreground overlap objective when the batch contains only background pixels.
    return tf.where(has_foreground, 1.0 - dice_coef(y_true, y_pred), 0.0)

@tf.keras.utils.register_keras_serializable()
def iou_coef(y_true, y_pred, smooth=1.0):
    """
    Calculate mean soft Intersection over Union (IoU).

    IoU measures predicted/ground-truth overlap relative to their union.
    The soft version uses predicted class probabilities.

    Like Dice, scores are averaged over foreground classes present in the ground-truth batch.

    Parameters
    ----------
    y_true : tf.Tensor
        Integer segmentation labels, shape (batch, H, W, 1).
    y_pred : tf.Tensor
        Predicted class probabilities, shape (batch, H, W, 4).
    smooth : float
        Smoothing constant for numerical stability.

    Returns
    -------
    tf.Tensor
        Mean foreground IoU, or zero if no foreground is present.
    """

    y_true = one_hot_labels(y_true)

    # Soft intersection for each segmentation class.
    intersection = tf.reduce_sum(y_true * y_pred, axis=[0, 1, 2])

     # Soft union = (ground-truth volume + predicted volume) - intersection.
    union = tf.reduce_sum(y_true + y_pred, axis=[0, 1, 2]) - intersection

    # Calculate a soft IoU score for each class.
    iou = (intersection + smooth) / (union + smooth)

    return mean_present_foreground(y_true, iou)

@tf.keras.utils.register_keras_serializable()
def combined_loss(y_true, y_pred):
    """
    Calculate the combined cross-entropy and foreground Dice loss.

    Sparse categorical cross-entropy penalizes incorrect pixel-level class probabilities, using the original integer class labels.

    Dice loss encourages overlap with foreground structures.
    The two losses are added with equal coefficients.

    Returns
    -------
    tf.Tensor
        Scalar loss minimized by the optimizer during training.
    """

    # Sparse cross-entropy expects integer class labels without the extra singleton channel dimension.
    labels = tf.cast(tf.squeeze(y_true, axis=-1), tf.int32)

    # Calculate cross-entropy for each pixel.
    cross_entropy = tf.keras.losses.sparse_categorical_crossentropy(labels, y_pred)

    # Average pixel-level cross-entropy and add Dice loss.
    return tf.reduce_mean(cross_entropy) + dice_loss(y_true, y_pred)

def create_splits(patient_ids, splits_path):
    """
    Create and save deterministic patient-level dataset splits.

    Patient IDs are sorted before seeded shuffling so the same patient set and random seed generate the same assignments, regardless of the original input ordering.

    Assigns approximately 80% of patients to training and divides the remainder between validation and testing.

    Parameters
    ----------
    patient_ids : iterable of str
        Patient IDs to divide into train, validation, and test sets.
    splits_path : str or Path
        Destination path for the JSON file containing assignments.

    Returns
    -------
    None
        Writes a JSON file containing train, val, and test patient IDs.
    """

    # Sorting removes dependence on input or filesystem ordering.
    shuffled_ids = sorted(patient_ids)

    # Shuffle the sorted list reproducibly using seed 42.
    np.random.default_rng(42).shuffle(shuffled_ids)

    n_patients = len(shuffled_ids)

    # Assign the first ~80% of shuffled patients to training.
    train_end = int(n_patients * 0.8)

    # Divide the remaining patients between validation and testing.
    val_end = train_end + (n_patients - train_end) // 2

    # Sort IDs within each cohort for readability.
    # This does not change which patients belong to each cohort.
    splits = {
        "train": sorted(shuffled_ids[:train_end]),
        "val": sorted(shuffled_ids[train_end:val_end]),
        "test": sorted(shuffled_ids[val_end:]),
    }

    # Save patient assignments for later training and evaluation.
    # The destination's parent directory must already exist.
    with open(splits_path, "w") as f:
        json.dump(splits, f, indent=4)

    # Display the save path and patient counts.
    print(f"Saved splits to {splits_path}")
    print(f"Training patients: {len(splits['train'])}")
    print(f"Validation patients: {len(splits['val'])}")
    print(f"Testing patients: {len(splits['test'])}")
