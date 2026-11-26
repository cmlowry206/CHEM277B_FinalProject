"""Evaluate a trained 2D/2.5D multiclass KiTS23 model on its validation or held-out test patients.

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

from data_prep import SIZE, make_dataset, prepare_training_cache

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "unet_results"
DEFAULT_BATCH_SIZE = 16


def make_predict_batch(model):
    channels = model.input_shape[-1]

    @tf.function(input_signature=[
        tf.TensorSpec((None, *SIZE, channels), tf.float32),
        tf.TensorSpec((2,), tf.int32),
    ])
    def predict_batch(images, native_size):
        probabilities, = tf.nest.flatten(model([images], training=False))
        probabilities = tf.image.resize(probabilities, native_size, method="bilinear")
        return tf.cast(tf.argmax(probabilities, axis=-1), tf.uint8)

    return predict_batch


def predict_volume(predict_batch, case, native_shape, *, dimension, batch_size):
    if len(case) != native_shape[0]:
        raise ValueError("Cached and native volumes have different slice counts")
    dataset, _ = make_dataset([case], dimension=dimension, batch_size=batch_size)
    prediction = np.empty(native_shape, dtype=np.uint8)
    native_size = tf.constant(native_shape[1:], dtype=tf.int32)
    start = 0
    for images, _ in dataset:
        labels = predict_batch(images, native_size).numpy()
        end = start + len(labels)
        prediction[start:end] = labels
        start = end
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


def evaluate_scan(predict_batch, case, image_path, mask_path, *,
                  dimension, batch_size, save_path):
    y_true = np.ascontiguousarray(nib.load(mask_path).dataobj, dtype=np.uint8)
    y_pred = predict_volume(
        predict_batch, case, y_true.shape, dimension=dimension, batch_size=batch_size,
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

    tumor_slices = np.flatnonzero(np.any(y_true == 2, axis=(1, 2)))
    foreground_slices = tumor_slices if len(tumor_slices) else np.flatnonzero(
        np.any(y_true > 0, axis=(1, 2))
    )
    z = (int(foreground_slices[len(foreground_slices) // 2])
         if len(foreground_slices) else y_true.shape[0] // 2)
    plot_overlay(nib.load(image_path).dataobj, y_true, y_pred, z, save_path=save_path)

    return scores, kits_scores


def select_patient_ids(config, splits, split):
    for name in ("train", "val", "test"):
        ids = splits.get(name)
        if not isinstance(ids, list):
            raise ValueError(f"splits.json must contain a '{name}' list")
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate patient IDs in '{name}' split")

    val_ids = config.get("val_ids")
    if not isinstance(val_ids, list) or not val_ids:
        raise ValueError("run_config.json must contain at least one validation patient")
    val_set = set(val_ids)
    if len(val_ids) != len(val_set):
        raise ValueError("Duplicate validation patient IDs in run_config.json")
    train_ids = config.get("train_ids", [])
    if not isinstance(train_ids, list):
        raise ValueError("run_config.json must contain a 'train_ids' list")
    train_set = set(train_ids)
    if train_set & val_set:
        raise ValueError("Training and validation patients overlap in run_config.json")

    if not val_set.issubset(splits["val"]):
        raise ValueError("Recorded validation patients no longer match splits.json")
    if val_set.intersection(splits["train"]) or val_set.intersection(splits["test"]):
        raise ValueError("A validation patient appears in training/test splits")
    if split == "val":
        return val_ids

    if not train_set or not train_set.issubset(splits["train"]):
        raise ValueError("Recorded training patients are missing or no longer match splits.json")
    test_ids = splits["test"]
    if not test_ids:
        raise ValueError("splits.json must contain at least one test patient")
    if set(test_ids) & (train_set | set(splits["train"]) | set(splits["val"])):
        raise ValueError("A test patient appears in training/validation splits")
    return test_ids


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
        "--split", "--splits", choices=("val", "test"), default="val",
        help="patient split to evaluate (default: val)",
    )
    parser.add_argument(
        "--overwrite-evaluation", action="store_true",
        help="allow replacing metrics and overlay figures for the selected split",
    )
    parser.add_argument(
        "--slice-cache", type=Path,
        help="preprocessed slice cache directory (default: slice_cache under --data)",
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
    output_prefix = "test_" if args.split == "test" else ""
    metrics_path = args.dir / f"{output_prefix}metrics.csv"
    figures_dir = args.dir / f"{output_prefix}figures"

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
    for name in ("min_clip", "max_clip", "normalize"):
        if name not in config:
            raise ValueError(f"Missing '{name}' in {config_path}")

    with splits_path.open() as f:
        splits = json.load(f)
    patient_ids = select_patient_ids(config, splits, args.split)
    patient_paths = [
        (case_id, args.data / "images" / f"{case_id}.nii.gz",
         args.data / "segmentations" / f"{case_id}.nii.gz")
        for case_id in patient_ids
    ]
    missing = [case_id for case_id, image_path, mask_path in patient_paths
               if not image_path.is_file() or not mask_path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing images or masks for {args.split} patients: {', '.join(missing)}")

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

    cache_dir = (args.slice_cache or args.data / "slice_cache").expanduser().resolve()
    ordered_ids = sorted(patient_ids)
    cases = prepare_training_cache(
        args.data, ordered_ids, cache_dir,
        min_clip=config["min_clip"], max_clip=config["max_clip"],
        normalize=config["normalize"],
    )
    cases_by_id = dict(zip(ordered_ids, cases, strict=True))
    print(f"Evaluation split: {args.split}; cases: {patient_ids}")
    print(f"Inference batch size: {args.batch_size}")

    # Best validation-loss checkpoint for scoring, not latest resume checkpoint.
    model = tf.keras.models.load_model(model_path, compile=False)
    if model.input_shape[-1] != channels or model.output_shape[-1] != 4:
        raise ValueError(
            f"Model shape mismatch: input={model.input_shape}, "
            f"output={model.output_shape}; expected {channels} input and 4 output channels"
        )

    predict_batch = make_predict_batch(model)
    figures_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case_id, image_path, mask_path in patient_paths:
        cached_image = args.data / "nii_cache" / "images" / f"{case_id}.nii"
        if cached_image.is_file() and cached_image.stat().st_mtime_ns >= image_path.stat().st_mtime_ns:
            image_path = cached_image
        scores, kits_scores = evaluate_scan(
            predict_batch, cases_by_id[case_id], image_path, mask_path,
            dimension=dimension, batch_size=args.batch_size,
            save_path=figures_dir / f"{case_id}_overlay.png",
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