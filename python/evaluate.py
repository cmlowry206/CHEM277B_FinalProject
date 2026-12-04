"""Evaluate trained 2D/2.5D multiclass KiTS23 segmentation models.

Loads the best model checkpoint and training configuration from an experiment directory, then evaluates the selected validation or test patients.

Each 3D CT scan is preprocessed slice by slice using the same CT intensity window and 2D/2.5D input representation used during training.
Model inference runs in batches.
The model predicts four class probabilities per pixel.
Predictions are resized to the original scan resolution, converted to integer labels, and combined into a full 3D segmentation volume.

For each patient, the script saves:
- Hard 3D Dice scores for kidney, tumor, and cyst classes.
- Dice scores for the combined KiTS23 anatomical regions.
- A PNG comparing a representative CT slice, ground truth, and prediction.

Validation and test results are stored separately to avoid overwriting one another.

This script was written with assistance from AI tools.
Please see comments which aim to demonstrate our understanding.
"""

# Suppress TensorFlow informational messages and warnings.
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import tensorflow as tf

from data_prep import SIZE, prepare_files, preprocess_slice

# Default paths relative to the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "unet_results"

# Number of axial slices processed in each inference batch, which can differ from the batch size used during training.
DEFAULT_BATCH_SIZE = 8

def predict_volume(
        model, vol, dimension=True, min_clip=-54, max_clip=242,
        normalize=True, *, batch_size=DEFAULT_BATCH_SIZE
):
    """
    Predict a complete 3D segmentation from a CT volume.

    Preprocesses every axial slice using the training CT intensity settings.
    For 2D, the input is one slice.
    For 2.5D, the input contains the previous, center, and next slices as channels.

    The model produces four class probabilities per pixel.
    These probabilities are resized to the original scan resolution before selecting the most likely class using argmax.

    Parameters
    ----------
    model : tf.keras.Model
        Trained segmentation model with four output class channels.
    vol : np.ndarray
        Original CT volume with shape (Z, H, W).
    dimension : bool
        True for 2.5D inputs; False for 2D inputs.
    min_clip, max_clip : float
        CT intensity window used during training.
    normalize : bool
        Whether CT intensities were normalized during training.
    batch_size : int
        Number of center slices to predict per batch.

    Returns
    -------
    np.ndarray
        Predicted integer segmentation labels with shape (Z, H, W).
        Labels are 0 = background, 1 = kidney, 2 = tumor, 3 = cyst.
    """

    # Preserve the original volume dimensions for reconstruction.
    depth, height, width = vol.shape

    # Allocate the full-resolution 3D prediction.
    prediction = np.zeros((depth, height, width), dtype=np.uint8)

    # Preprocess every axial slice once for this inference run.
    # Store the resulting 256x256 slices for subsequent batching.
    prepared = np.empty((depth, *SIZE), dtype=np.float32)

    for z in range(depth):
        prepared[z] = preprocess_slice(
            vol[z],
            min_clip=min_clip,
            max_clip=max_clip,
            normalize=normalize,
        )[..., 0]

    # Process center slices in batches to limit GPU memory usage.
    for start in range(0, depth, batch_size):
        end = min(start + batch_size, depth)

        if dimension:

            # For 2.5D, stack neighboring axial slices into three channels.
            # At volume boundaries, duplicate the nearest valid slice.
            centers = np.arange(start, end)

            images = np.stack((
                prepared[np.maximum(centers - 1, 0)],
                prepared[start:end],
                prepared[np.minimum(centers + 1, depth - 1)],
            ), axis=-1)

        else:

            # For 2D, each input contains only its center slice.
            # Add a singleton channel axis.
            images = prepared[start:end, ..., None]

        # Run inference without updating model weights.
        # Flatten the output structure, expecting one probability tensor.
        probabilities, = tf.nest.flatten(model([images], training=False))

        # Stop if predictions contain NaN or infinite values, since these would invalidate subsequent scoring.
        probabilities = tf.debugging.check_numerics(probabilities, f"Non-finite model probabilities in batch starting at slice {start}")

        # Resize the class probabilities to the original CT dimensions, allowing comparison against the native-resolution masks.
        probabilities = tf.image.resize(probabilities, (height, width), method="bilinear")

        # Convert four class probabilities into one integer label per pixel by selecting the most probable class with argmax.
        labels = tf.argmax(probabilities, axis=-1, output_type=tf.int32)

        # Store the predicted slices in their original Z positions.
        prediction[start:end] = tf.cast(labels, tf.uint8).numpy()

    return prediction

def dice_overlap(true_mask, pred_mask):
    """
    Calculate hard Dice overlap between two Boolean masks.

    Dice = 2 * intersection / (ground-truth size + prediction size).

    The function is dimension-independent.
    In this evaluation pipeline, it receives complete 3D Boolean masks.

    Parameters
    ----------
    true_mask : np.ndarray
        Boolean mask indicating the ground-truth region.
    pred_mask : np.ndarray
        Boolean mask indicating the predicted region.

    Returns
    -------
    float
        Hard Dice coefficient between 0 and 1.
        Returns NaN if both masks are empty.
    """

    # Count the total positive voxels in both masks.
    total = (np.count_nonzero(true_mask) + np.count_nonzero(pred_mask))

    # If neither mask contains the region, overlap is undefined.
    if total == 0:
        return np.nan

    # '&' identifies voxels belonging to both the true and predicted regions.
    return 2 * np.count_nonzero(true_mask & pred_mask) / total

def dice_per_class(y_true, y_pred):
    """
    Calculate hard 3D Dice for each foreground class.

    Evaluates kidney, tumor, and cyst separately, excluding background.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth integer segmentation volume (Z, H, W).
    y_pred : np.ndarray
        Predicted integer segmentation volume (Z, H, W).

    Returns
    -------
    dict
        Dice scores for kidney, tumor, cyst, and mean_foreground.

        An individual class receives NaN when it is absent from
        both the ground truth and prediction. Such NaN scores
        are excluded from the mean_foreground calculation.
    """

    # Require predictions and ground truth to have the same shape.
    if y_true.shape != y_pred.shape:
        raise ValueError("Ground truth and prediction shapes must match.")

    # Class IDs defined by the KiTS23 segmentation labels.
    class_names = {
        1: "kidney",
        2: "tumor",
        3: "cyst",
    }

    # Convert each integer class into a Boolean volume, then calculate hard Dice across every voxel of the 3D scan.
    scores = {
        name: dice_overlap(y_true == label, y_pred == label)
        for label, name in class_names.items()
    }

    # Calculate an unweighted mean over defined foreground scores.
    # NaN values occur when the class is absent from both volumes.
    valid_scores = [
        score for score in scores.values()
        if not np.isnan(score)
    ]

    scores["mean_foreground"] = (float(np.mean(valid_scores)) if valid_scores else np.nan)

    return scores

def dice_kits23(y_true, y_pred, *, tumor_dice):
    """
    Calculate Dice for the combined KiTS23 evaluation regions.

    The anatomical regions combine the underlying integer labels:
    - kidney_and_masses: kidney (1), tumor (2), cyst (3)
    - kidney_mass: tumor (2), cyst (3)
    - tumor: tumor (2) alone

    The tumor score is reused from dice_per_class().

    Parameters
    ----------
    y_true, y_pred : np.ndarray
        Ground-truth and predicted integer segmentation volumes.
    tumor_dice : float
        Previously calculated tumor Dice score.

    Returns
    -------
    dict
        Scores for kidney_and_masses, kidney_mass, and tumor.
        A region absent from both volumes receives NaN.
    """

    if y_true.shape != y_pred.shape:
        raise ValueError("Ground truth and prediction shapes must match.")

    # Combine individual labels into the larger evaluation regions.
    regions = {
        "kidney_and_masses": [1, 2, 3],
        "kidney_mass": [2, 3],
    }

    # np.isin creates Boolean masks identifying voxels belonging to any label in the selected anatomical region.
    scores = {
        name: dice_overlap(
            np.isin(y_true, labels),
            np.isin(y_pred, labels)
        )
        for name, labels in regions.items()
    }

    # Tumor alone is identical to the per-class tumor Dice.
    return {**scores, "tumor": tumor_dice}

def plot_overlay(vol, y_true, y_pred, z, save_path):
    """
    Save a three-panel comparison of one axial CT slice.

    Panels show the unmodified CT image, ground-truth segmentation overlay, and predicted segmentation overlay.

    Segmentation colors:
    - Kidney: lime
    - Tumor: red
    - Cyst: cyan

    Parameters
    ----------
    vol : np.ndarray
        Original CT volume (Z, H, W).
    y_true, y_pred : np.ndarray
        Ground-truth and predicted segmentation volumes.
    z : int
        Axial slice index to display.
    save_path : str or Path
        Destination of the PNG visualization.

    Returns
    -------
    None
        Saves the figure to disk.
    """

    if not (0 <= z < vol.shape[0]):
        raise ValueError("Slice index is outside the volume.")

    # Extract the same axial position from all three volumes.
    image = vol[z]

    colors = {
        1: "lime",
        2: "red",
        3: "cyan",
    }

    # Three panels share the same underlying CT slice.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    titles = ["CT image", "Ground truth", "Prediction"]
    masks = [None, y_true[z], y_pred[z]]

    for ax, title, mask in zip(axes, titles, masks):

        # Use a fixed grayscale display window for CT visualization.
        # This does not modify the model inputs or Dice calculations.
        ax.imshow(image, cmap="gray", vmin=-200, vmax=300)

        if mask is not None:
            for label, color in colors.items():

                # Hide pixels that do not belong to this class.
                # Only pixels matching the class are colored.
                class_mask = np.ma.masked_where(mask != label, mask)

                ax.imshow(
                    class_mask,
                    cmap=plt.matplotlib.colors.ListedColormap([color]),
                    alpha=0.4,
                    interpolation="nearest",
                    vmin=label - 0.5,
                    vmax=label + 0.5,
                )

        ax.set_title(f"{title} (slice {z})")
        ax.axis("off")

    # Save the completed figure and release its plotting resources.
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def evaluate_scan(
        model, image_path, mask_path, save_path=None,
        dimension=True, min_clip=-54, max_clip=242, normalize=True,
        *, batch_size=DEFAULT_BATCH_SIZE
):
    """
    Evaluate one complete patient CT scan.

    Loads the original image and segmentation, reconstructs the model's 3D prediction, and calculates patient-level Dice scores.

    If save_path is provided, saves a representative axial overlay.
    Tumor-containing slices are preferred for visualization.

    Parameters
    ----------
    model : tf.keras.Model
        Trained segmentation model.
    image_path, mask_path : str or Path
        Paths to the CT volume and corresponding ground-truth mask.
    save_path : str or Path or None
        Optional destination for the overlay PNG.
    dimension : bool
        True for 2.5D; False for 2D.
    min_clip, max_clip : float
        CT preprocessing bounds used during training.
    normalize : bool
        Whether the training inputs were normalized.
    batch_size : int
        Inference batch size.

    Returns
    -------
    tuple
        (scores, kits_scores), containing dictionaries of
        per-class and combined-region Dice scores.
    """

    image_path = Path(image_path)
    mask_path = Path(mask_path)

    # Load the CT and ground-truth volumes.
    # Memory mapping avoids an unnecessary full-volume copy when supported by the underlying NIfTI file.
    vol = np.asanyarray(nib.load(str(image_path), mmap=True).dataobj)
    y_true = np.asanyarray(nib.load(str(mask_path), mmap=True).dataobj)

    # Predict every axial slice and reconstruct the full 3D mask.
    print(f"\nScan: {image_path.stem}")

    y_pred = predict_volume(
        model,
        vol,
        dimension=dimension,
        min_clip=min_clip,
        max_clip=max_clip,
        normalize=normalize,
        batch_size=batch_size,
    )

    # Calculate individual class scores and combined region scores.
    scores = dice_per_class(y_true, y_pred)
    kits_scores = dice_kits23(y_true, y_pred, tumor_dice=scores["tumor"])

    # Display per-patient results in the terminal.
    print("\nPer-class Dice:")
    for name, score in scores.items():
        print(f"{name}: {score:.4f}")

    print("\nKiTS23 region Dice:")
    for name, score in kits_scores.items():
        print(f"{name}: {score:.4f}")

    if save_path is not None:

        # Prefer a representative tumor-containing slice.
        # Selection is based on the ground truth, not the prediction.
        tumor_slices = np.flatnonzero(np.any(y_true == 2, axis=(1, 2)))

        if len(tumor_slices) > 0:
            z = int(tumor_slices[len(tumor_slices) // 2])

        else:

            # If no tumor is present, choose a foreground slice.
            # If the scan has no foreground, choose its center slice.
            foreground_slices = np.flatnonzero(np.any(y_true > 0, axis=(1, 2)))

            z = (
                int(foreground_slices[len(foreground_slices) // 2])
                if len(foreground_slices) > 0
                else vol.shape[0] // 2
            )

        # Visualization uses one slice, but the Dice scores above were calculated from the entire 3D prediction.
        plot_overlay(vol, y_true, y_pred, z, save_path=save_path)

    return scores, kits_scores

def main():
    """
    Parse evaluation settings and evaluate the requested patient split.

    Loads the experiment configuration, recorded patient splits, and best model checkpoint.
    Validates their consistency before processing patients and writing Dice metrics and overlay PNGs.
    """

    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    )

    # Location of original CT images and segmentation masks.
    parser.add_argument(
        "--data", type=Path, default=DATA_DIR,
        help=f"directory containing images/ and segmentations/ (default {DATA_DIR})",
    )

    # Directory containing the trained model and experiment metadata.
    parser.add_argument(
        "--dir", type=Path, default=MODEL_DIR,
        help=f"experiment directory containing run_config.json and best_model.keras (default {MODEL_DIR})",
    )

    # Validation is the default.
    # Test is the held-out evaluation split.
    parser.add_argument(
        "--split", choices=("val", "test"), default="val",
        help="patient split to evaluate (default: val)",
    )

    # Prevent accidental overwriting of existing evaluation results.
    parser.add_argument(
        "--overwrite-evaluation", action="store_true",
        help="allow replacing existing metrics and overlay figures for the selected split",
    )

    # Control the number of slices processed in an inference batch.
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help=f"inference batch size (default: {DEFAULT_BATCH_SIZE})",
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    # Resolve relative paths and expand a leading '~', if present.
    args.data = args.data.expanduser().resolve()
    args.dir = args.dir.expanduser().resolve()

    # Locate the experiment's saved configuration, patient splits, and best-validation-loss model checkpoint.
    config_path = args.dir / "run_config.json"
    splits_path = args.dir / "splits.json"
    model_path = args.dir / "best_model.keras"

    # Keep validation and test outputs separate.
    is_test = args.split == "test"
    split_label = "Test" if is_test else "Validation"
    prefix = "test_" if is_test else ""

    metrics_path = args.dir / f"{prefix}metrics.csv"
    figures_dir = args.dir / f"{prefix}figures"

    # Verify that the required experiment files exist.
    for path in (config_path, splits_path, model_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required experiment file is missing: {path}"
            )

    if not args.data.is_dir():
        raise FileNotFoundError(
            f"Data directory does not exist: {args.data}"
        )

    # Recover the settings recorded when the model was trained.
    with config_path.open() as f:
        config = json.load(f)

    # Use the original training input dimensionality.
    dimension_name = config.get("dimension")

    if dimension_name not in ("2D", "2.5D"):
        raise ValueError(
            f"Unknown training dimension in {config_path}: {dimension_name!r}"
        )

    dimension = dimension_name == "2.5D"
    channels = 3 if dimension else 1

    # Confirm that the recorded number of input channels agrees with the 2D or 2.5D setting.
    if config.get("input_channels") != channels:
        raise ValueError(
            "run_config.json has inconsistent input dimensions"
        )

    # These preprocessing settings must be read from the experiment rather than assuming the current function defaults match.
    for name in ("min_clip", "max_clip", "normalize", "val_ids"):
        if name not in config:
            raise ValueError(
                f"Missing '{name}' in {config_path}"
            )

    # Validate the recorded validation patients.
    val_ids = config["val_ids"]

    if not isinstance(val_ids, list) or not val_ids:
        raise ValueError(
            "run_config.json must contain at least one validation patient"
        )

    if len(val_ids) != len(set(val_ids)):
        raise ValueError(
            "Duplicate validation patient IDs in run_config.json"
        )

    train_ids = set(config.get("train_ids", []))

    # No patient should be used for both training and validation.
    if train_ids & set(val_ids):
        raise ValueError(
            "Training and validation patients overlap in run_config.json"
        )

    # Load the saved train/validation/test assignments.
    with splits_path.open() as f:
        splits = json.load(f)

    split_train_ids = set(splits["train"])
    split_val_ids = set(splits["val"])
    test_ids = splits["test"]

    # Ensure the test split is usable before evaluating it.
    if is_test and (
        not isinstance(test_ids, list)
        or not test_ids
        or len(set(test_ids)) != len(test_ids)
    ):
        raise ValueError(
            "Test split must contain a nonempty list of unique patient IDs"
        )

    # Recorded validation patients must still belong to the validation cohort saved for this experiment.
    # A run may have used only a subset of those patients.
    if not set(val_ids).issubset(split_val_ids):
        raise ValueError(
            "Recorded validation patients no longer match splits.json"
        )

    if set(val_ids) & (split_train_ids | set(test_ids)):
        raise ValueError(
            "A validation patient appears in training/test splits"
        )

    # By default evaluate the validation patients actually recorded in the training configuration.
    patient_ids = val_ids

    if is_test:

        # For held-out testing, confirm that the recorded training patients belong to the saved training cohort.
        if not train_ids or not train_ids.issubset(split_train_ids):
            raise ValueError(
                "Recorded training patients are missing or no longer match splits.json"
            )

        # Protect the held-out test cohort from patient-level overlap.
        if set(test_ids) & (split_train_ids | split_val_ids):
            raise ValueError(
                "A test patient appears in training/validation splits"
            )

        patient_ids = test_ids

    # Check for existing metrics and overlays before running potentially lengthy full-volume inference.
    existing = [
        p for p in [metrics_path] + [
            figures_dir / f"{case_id}_overlay.png"
            for case_id in patient_ids
        ]
        if p.exists()
    ]

    if existing and not args.overwrite_evaluation:
        raise FileExistsError(
            "Evaluation outputs already exist: "
            + ", ".join(str(p) for p in existing)
            + ". Pass --overwrite-evaluation to replace them."
        )

    # Load the checkpoint selected by validation loss, rather than the latest checkpoint used for resuming training.
    # Compilation is unnecessary because we only perform inference.
    model = tf.keras.models.load_model(
        model_path, compile=False
    )

    # Check that the model expects the recorded input channels and produces probabilities for all four segmentation classes.
    if model.input_shape[-1] != channels or model.output_shape[-1] != 4:
        raise ValueError(
            f"Model shape mismatch: input={model.input_shape}, "
            f"output={model.output_shape}; expected {channels} input and 4 output channels"
        )

    # Prepare uncompressed, validated NIfTI image/mask pairs only for patients in the selected evaluation split.
    pairs = prepare_files(
        args.data,
        args.data / "nii_cache",
        patient_ids=patient_ids
    )

    # Associate the patient ID with the cached image and mask paths.
    selected_pairs = [
        (image.stem, image, mask)
        for image, mask, _ in pairs
    ]

    print(f"{split_label} cases:", patient_ids)

    figures_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    # Evaluate one patient at a time, reconstructing its complete 3D prediction and calculating per-patient Dice scores.
    for case_id, image_path, mask_path in selected_pairs:
        scores, kits_scores = evaluate_scan(
            model,
            image_path,
            mask_path,
            save_path=figures_dir / f"{case_id}_overlay.png",
            dimension=dimension,
            min_clip=config["min_clip"],
            max_clip=config["max_clip"],
            normalize=config["normalize"],
            batch_size=args.batch_size,
        )

        # Store the class scores and KiTS23 region scores in one row.
        # Prefix region scores to distinguish them from class scores.
        row = {"case": case_id, **scores}
        row.update({
            f"kits_{name}": score
            for name, score in kits_scores.items()
        })

        rows.append(row)

    # Save one CSV row per evaluated patient.
    with metrics_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved evaluation metrics to {metrics_path}")
    print(f"Saved overlay figures to {figures_dir}")


# Run evaluation only when this script is executed directly.
if __name__ == "__main__":
    main()
