"""Evaluate a trained 2D/2.5D multiclass KiTS23 model on validation or test patients.

Loads the best checkpoint and training configuration from the experiment directory,
reconstructs full-volume predictions, and saves per-patient Dice and overlays.

Written with help from AI tools.
"""

# Reduce TensorFlow warnings (2 = show errors, not warnings).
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "unet_results"
DEFAULT_BATCH_SIZE = 8


def predict_volume(model, vol, dimension=True, min_clip=-54, max_clip=242,
                   normalize=True, *, batch_size=DEFAULT_BATCH_SIZE):
    """Predict integer labels for each axial slice and reconstruct a 3D volume.

    Uses the same 2D/2.5D input and CT normalization settings as training.
    Input volume and output predictions both have shape (Z, H, W).
    """
    depth, height, width = vol.shape
    prediction = np.zeros((depth, height, width), dtype=np.uint8)
    prepared = np.empty((depth, *SIZE), dtype=np.float32)

    for z in range(depth):
        prepared[z] = preprocess_slice(
            vol, z, dimension=False, min_clip=min_clip,
            max_clip=max_clip, normalize=normalize,
        )[..., 0]

    for start in range(0, depth, batch_size):
        end = min(start + batch_size, depth)
        if dimension:
            centers = np.arange(start, end)
            images = np.stack((
                prepared[np.maximum(centers - 1, 0)],
                prepared[start:end],
                prepared[np.minimum(centers + 1, depth - 1)],
            ), axis=-1)
        else:
            images = prepared[start:end, ..., None]

        probabilities, = tf.nest.flatten(model([images], training=False))
        probabilities = tf.image.resize(
            probabilities, (height, width), method="bilinear"
        )
        labels = tf.argmax(probabilities, axis=-1, output_type=tf.int32)
        prediction[start:end] = tf.cast(labels, tf.uint8).numpy()

    return prediction


def dice_per_class(y_true, y_pred):
    """Calculate hard 3D Dice for kidney, tumor, and cyst.

    Returns NaN when a class is absent from both ground truth and prediction.
    """
    if y_true.shape != y_pred.shape:
        raise ValueError("Ground truth and prediction shapes must match.")

    scores = {}
    class_names = {1: "kidney", 2: "tumor", 3: "cyst"}

    for label, name in class_names.items():
        true_mask = (y_true == label)
        pred_mask = (y_pred == label)
        n_true = np.count_nonzero(true_mask)
        n_pred = np.count_nonzero(pred_mask)

        if n_true + n_pred == 0:
            scores[name] = np.nan
        else:
            intersection = np.count_nonzero(true_mask & pred_mask)
            scores[name] = 2 * intersection / (n_true + n_pred)

    valid_scores = [score for score in scores.values() if not np.isnan(score)]
    scores["mean_foreground"] = (
        float(np.mean(valid_scores)) if valid_scores else np.nan
    )
    return scores


def dice_kits23(y_true, y_pred):
    """Calculate hard 3D Dice for the three overlapping KiTS23 regions.

    Returns NaN when a region is absent from both volumes.
    """
    if y_true.shape != y_pred.shape:
        raise ValueError("Ground truth and prediction shapes must match.")

    regions = {
        "kidney_and_masses": [1, 2, 3],
        "kidney_mass": [2, 3],
        "tumor": [2],
    }
    scores = {}

    for name, labels in regions.items():
        true_mask = np.isin(y_true, labels)
        pred_mask = np.isin(y_pred, labels)
        n_true = np.count_nonzero(true_mask)
        n_pred = np.count_nonzero(pred_mask)

        if n_true + n_pred == 0:
            scores[name] = np.nan
        else:
            intersection = np.count_nonzero(true_mask & pred_mask)
            scores[name] = 2 * intersection / (n_true + n_pred)

    return scores


def plot_overlay(vol, y_true, y_pred, z, save_path=None):
    """Display a CT slice alongside ground-truth and prediction overlays."""
    if not (0 <= z < vol.shape[0]):
        raise ValueError("Slice index is outside the volume.")

    image = vol[z]
    colors = {1: "lime", 2: "red", 3: "cyan"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    titles = ["CT image", "Ground truth", "Prediction"]
    masks = [None, y_true[z], y_pred[z]]

    for ax, title, mask in zip(axes, titles, masks):
        ax.imshow(image, cmap="gray", vmin=-200, vmax=300)

        if mask is not None:
            for label, color in colors.items():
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

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_scan(model, image_path, mask_path, plot=True, save_path=None,
                  dimension=True, min_clip=-54, max_clip=242, normalize=True,
                  *, batch_size=DEFAULT_BATCH_SIZE):
    """Predict a full scan and calculate patient-level Dice metrics."""
    image_path = Path(image_path)
    mask_path = Path(mask_path)

    vol = np.asanyarray(nib.load(str(image_path), mmap=True).dataobj)
    y_true = np.asanyarray(nib.load(str(mask_path), mmap=True).dataobj)

    y_pred = predict_volume(
        model, vol, dimension=dimension, min_clip=min_clip,
        max_clip=max_clip, normalize=normalize, batch_size=batch_size,
    )

    for name, lab in {"kidney": 1, "tumor": 2, "cyst": 3}.items():
        print(
            f"{name}: GT voxels {np.count_nonzero(y_true == lab)}, "
            f"pred voxels {np.count_nonzero(y_pred == lab)}"
        )

    scores = dice_per_class(y_true, y_pred)
    kits_scores = dice_kits23(y_true, y_pred)

    print(f"\nScan: {image_path.stem}")
    print("\nPer-class Dice:")
    for name, score in scores.items():
        print(f"{name}: {score:.4f}")

    print("\nKiTS23 region Dice:")
    for name, score in kits_scores.items():
        print(f"{name}: {score:.4f}")

    if plot:
        # Prefer a tumor slice for the overlay; otherwise use any foreground.
        tumor_slices = np.flatnonzero(np.any(y_true == 2, axis=(1, 2)))
        if len(tumor_slices) > 0:
            z = int(tumor_slices[len(tumor_slices) // 2])
        else:
            foreground_slices = np.flatnonzero(
                np.any(y_true > 0, axis=(1, 2))
            )
            z = (
                int(foreground_slices[len(foreground_slices) // 2])
                if len(foreground_slices) > 0
                else vol.shape[0] // 2
            )
        plot_overlay(vol, y_true, y_pred, z, save_path=save_path)

    return scores, kits_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, default=DATA_DIR,
        help=f"directory containing images/ and segmentations/ (default {DATA_DIR})",
    )
    parser.add_argument(
        "--dir", type=Path, default=MODEL_DIR,
        help=f"experiment directory containing run_config.json and best_model.keras (default {MODEL_DIR})",
    )
    parser.add_argument(
        "--split", choices=("val", "test"), default="val",
        help="patient split to evaluate (default: val)",
    )
    parser.add_argument(
        "--overwrite-evaluation", action="store_true",
        help="allow replacing existing metrics and overlay figures for the selected split",
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help=f"inference batch size (default: {DEFAULT_BATCH_SIZE})",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    args.data = args.data.expanduser().resolve()
    args.dir = args.dir.expanduser().resolve()
    config_path = args.dir / "run_config.json"
    splits_path = args.dir / "splits.json"
    model_path = args.dir / "best_model.keras"
    is_test = args.split == "test"
    split_label = "Test" if is_test else "Validation"
    prefix = "test_" if is_test else ""
    metrics_path = args.dir / f"{prefix}metrics.csv"
    figures_dir = args.dir / f"{prefix}figures"

    # These three files identify the exact trained experiment to evaluate.
    for path in (config_path, splits_path, model_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required experiment file is missing: {path}")
    if not args.data.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {args.data}")

    with config_path.open() as f:
        config = json.load(f)

    # Read preprocessing parameters from the training run, rather than
    # relying on defaults which might change or differ between experiments.
    dimension_name = config.get("dimension")
    if dimension_name not in ("2D", "2.5D"):
        raise ValueError(f"Unknown training dimension in {config_path}: {dimension_name!r}")
    dimension = dimension_name == "2.5D"
    channels = 3 if dimension else 1
    if config.get("input_channels") != channels:
        raise ValueError("run_config.json has inconsistent input dimensions")
    for name in ("min_clip", "max_clip", "normalize", "val_ids"):
        if name not in config:
            raise ValueError(f"Missing '{name}' in {config_path}")

    val_ids = config["val_ids"]
    if not isinstance(val_ids, list) or not val_ids:
        raise ValueError("run_config.json must contain at least one validation patient")
    if len(val_ids) != len(set(val_ids)):
        raise ValueError("Duplicate validation patient IDs in run_config.json")
    train_ids = set(config.get("train_ids", []))
    if train_ids & set(val_ids):
        raise ValueError("Training and validation patients overlap in run_config.json")

    with splits_path.open() as f:
        splits = json.load(f)
    split_train_ids = set(splits["train"])
    split_val_ids = set(splits["val"])
    test_ids = splits["test"]
    if is_test and (not isinstance(test_ids, list) or not test_ids
                    or len(set(test_ids)) != len(test_ids)):
        raise ValueError("Test split must contain a nonempty list of unique patient IDs")
    # A subset may use fewer patients than the master split, but every
    # selected validation patient must still belong to the validation split.
    if not set(val_ids).issubset(split_val_ids):
        raise ValueError("Recorded validation patients no longer match splits.json")
    if set(val_ids) & (split_train_ids | set(test_ids)):
        raise ValueError("A validation patient appears in training/test splits")

    patient_ids = val_ids
    if is_test:
        if not train_ids or not train_ids.issubset(split_train_ids):
            raise ValueError("Recorded training patients are missing or no longer match splits.json")
        if set(test_ids) & (split_train_ids | split_val_ids):
            raise ValueError("A test patient appears in training/validation splits")
        patient_ids = test_ids

    # Check for existing outputs BEFORE running potentially lengthy inference.
    existing = [p for p in [metrics_path] + [
        figures_dir / f"{case_id}_overlay.png" for case_id in patient_ids
    ] if p.exists()]
    if existing and not args.overwrite_evaluation:
        raise FileExistsError(
            "Evaluation outputs already exist: "
            + ", ".join(str(p) for p in existing)
            + ". Pass --overwrite-evaluation to replace them."
        )

    pairs = prepare_files(args.data, args.data / "nii_cache")
    pairs_by_id = {image_path.stem: (image_path, mask_path)
                   for image_path, mask_path, _ in pairs}
    missing = sorted(set(patient_ids) - set(pairs_by_id))
    if missing:
        raise FileNotFoundError(
            f"Missing downloaded {split_label.lower()} patients: " + ", ".join(missing)
        )
    selected_pairs = [(case_id, *pairs_by_id[case_id]) for case_id in patient_ids]
    print(f"{split_label} cases:", patient_ids)

    # Best validation-loss checkpoint for scoring, not latest resume checkpoint.
    model = tf.keras.models.load_model(model_path, compile=False)
    if model.input_shape[-1] != channels or model.output_shape[-1] != 4:
        raise ValueError(
            f"Model shape mismatch: input={model.input_shape}, "
            f"output={model.output_shape}; expected {channels} input and 4 output channels"
        )

    figures_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case_id, image_path, mask_path in selected_pairs:
        scores, kits_scores = evaluate_scan(
            model, image_path, mask_path,
            plot=True,
            save_path=figures_dir / f"{case_id}_overlay.png",
            dimension=dimension,
            min_clip=config["min_clip"],
            max_clip=config["max_clip"],
            normalize=config["normalize"],
            batch_size=args.batch_size,
        )
        row = {"case": case_id, **scores}
        row.update({f"kits_{name}": score for name, score in kits_scores.items()})
        rows.append(row)

    # Write results alongside the trained model and its history/configuration.
    with metrics_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved evaluation metrics to {metrics_path}")
    print(f"Saved overlay figures to {figures_dir}")


if __name__ == "__main__":
    main()
