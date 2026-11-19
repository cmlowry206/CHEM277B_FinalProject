"""
Functionality for predicting full 3D segmentation volumes, computing per-patient Dice metrics, and plotting overlays.

Written with help from AI tools.
"""

import argparse
import re
from pathlib import Path
import json
import csv

import numpy as np
import nibabel as nib

import tensorflow as tf
import matplotlib.pyplot as plt

from tools_edits_v1 import preprocess_slice


def predict_volume(model, vol):
    """
    Predict segmentation for every axial slice in a CT volume.

    Takes a trained four-class segmentation model and a CT volume with shape (Z, H, W).

    Returns predicted integer labels with shape (Z, H, W) as an array.
    """
    depth, height, width = vol.shape

    # Allocate output volume with original dimensions
    prediction = np.zeros((depth, height, width), dtype=np.uint8)

    for z in range(depth):
        # Same preprocessing used during training
        x = preprocess_slice(vol, z)

        # Add batch dimension: (1, 256, 256, 3)
        x = x[None, ...]

        # Predict four probabilities per pixel
        probabilities = model(x, training=False)[0]

        # Resize probabilities to original image dimensions
        probabilities = tf.image.resize(
            probabilities,
            (height, width),
            method="bilinear"
        )

        # Convert probabilities into class labels
        prediction[z] = tf.argmax(
            probabilities, axis=-1
        ).numpy().astype(np.uint8)

    return prediction


def dice_per_class(y_true, y_pred):
    """
    Calculate 3D Dice for each foreground class: kidney, tumor, and cyst.

    Returns NaN if a class is absent from both volumes.
    """
    if y_true.shape != y_pred.shape:
        raise ValueError("Ground truth and prediction shapes must match.")

    scores = {}

    class_names = {
        1: "kidney",
        2: "tumor",
        3: "cyst"
    }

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

    valid_scores = [
        score for score in scores.values()
        if not np.isnan(score)
    ]

    scores["mean_foreground"] = (
        float(np.mean(valid_scores)) if valid_scores else np.nan
    )

    return scores


def dice_kits23(y_true, y_pred):
    """
    Calculate 3D Dice for the three overlapping KiTS23 regions.

    Returns NaN if a region is absent from both volumes.
    """
    if y_true.shape != y_pred.shape:
        raise ValueError("Ground truth and prediction shapes must match.")

    regions = {
        "kidney_and_masses": [1, 2, 3],
        "kidney_mass": [2, 3],
        "tumor": [2]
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
    """
    Display an axial CT slice alongside its ground-truth and predicted segmentation overlays.
    """
    if not (0 <= z < vol.shape[0]):
        raise ValueError("Slice index is outside the volume.")

    image = vol[z]

    # Consistent class colors
    colors = {
        1: "lime",
        2: "red",
        3: "cyan"
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    titles = ["CT image", "Ground truth", "Prediction"]
    masks = [None, y_true[z], y_pred[z]]

    for ax, title, mask in zip(axes, titles, masks):
        ax.imshow(image, cmap="gray", vmin=-200, vmax=300)

        if mask is not None:
            for label, color in colors.items():
                class_mask = np.ma.masked_where(
                    mask != label,
                    mask
                )

                ax.imshow(
                    class_mask,
                    cmap=plt.matplotlib.colors.ListedColormap([color]),
                    alpha=0.4,
                    interpolation="nearest",
                    vmin=label - 0.5,
                    vmax=label + 0.5
                )

        ax.set_title(f"{title} (slice {z})")
        ax.axis("off")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.close(fig)


def evaluate_scan(model, image_path, mask_path, plot=True, save_path=None):
    """
    Predict a full CT volume, calculate per-class Dice, and optionally visualize one foreground-containing slice.
    """
    image_path = Path(image_path)
    mask_path = Path(mask_path)

    # Load original CT and segmentation volumes
    vol = np.asanyarray(nib.load(str(image_path), mmap=True).dataobj)
    y_true = np.asanyarray(nib.load(str(mask_path), mmap=True).dataobj)

    # Predict complete 3D segmentation
    y_pred = predict_volume(model, vol)

    # Compare ground-truth and predicted voxel counts for each foreground class
    for name, lab in {"kidney": 1, "tumor": 2, "cyst": 3}.items():
        print(f"{name}: GT voxels {np.count_nonzero(y_true == lab)}, pred voxels {np.count_nonzero(y_pred == lab)}")

    # Calculate per-class Dice scores
    scores = dice_per_class(y_true, y_pred)

    # Calculate KiTS23 region-based Dice scores
    kits_scores = dice_kits23(y_true, y_pred)

    print(f"\nScan: {image_path.stem}")

    print("\nPer-class Dice:")
    for name, score in scores.items():
        print(f"{name}: {score:.4f}")

    print("\nKiTS23 region Dice:")
    for name, score in kits_scores.items():
        print(f"{name}: {score:.4f}")

    if plot:
        # Prefer a slice containing tumor, otherwise any foreground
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


if __name__ == "__main__":
    from tools_edits_v1 import prepare_files

    parser = argparse.ArgumentParser(description="Evaluate baseline U-Net on validation patients")
    parser.add_argument(
        "--run-name",
        required=True,
        help="Name of the completed training run to evaluate",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional: verify that the selected patients match this manifest",
    )
    parser.add_argument(
        "--overwrite-evaluation",
        action="store_true",
        help="Replace metrics and overlay figures from an earlier evaluation of this run",
    )
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        parser.error("--run-name must contain only letters, numbers, underscores, and hyphens")

    # Reuse the checkpoint and patient IDs recorded by this training run.
    run_dir = Path("results/unet") / args.run_name
    config_path = run_dir / "run_config.json"
    checkpoint_path = run_dir / "best_model.keras"

    if not config_path.is_file():
        raise FileNotFoundError(f"Missing training configuration: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing model checkpoint: {checkpoint_path}")

    with open(config_path, "r") as f:
        run_config = json.load(f)

    train_ids = set(run_config["train"])
    val_ids = set(run_config["val"])
    if not val_ids or train_ids & val_ids:
        raise ValueError("Invalid train/validation IDs in run configuration")

    # Optional safeguard when a manifest path is given at evaluation time.
    if args.manifest is not None:
        with open(args.manifest, "r") as f:
            manifest = json.load(f)
        if set(manifest["train"]) != train_ids or set(manifest["val"]) != val_ids:
            raise ValueError("Manifest does not match the patients used in this training run")

    # Check that patients still belong to the fixed master splits.
    with open("splits.json", "r") as f:
        splits = json.load(f)
    if not train_ids <= set(splits["train"]) or not val_ids <= set(splits["val"]):
        raise ValueError("Run configuration does not match splits.json")

    metrics_path = run_dir / "metrics.csv"
    figures_dir = run_dir / "figures"
    existing_figures = figures_dir.is_dir() and any(figures_dir.glob("*_overlay.png"))
    if not args.overwrite_evaluation and (metrics_path.exists() or existing_figures):
        raise FileExistsError(
            f"Evaluation output already exists in {run_dir}. "
            "Use --overwrite-evaluation only if you intend to replace it."
        )

    # Decompress available cases for memory-mapped access.
    # prepare_files currently processes all downloaded cases, even if not selected.
    pairs = prepare_files(Path("data"), Path("data/nii_cache"))
    val_pairs = [pair for pair in pairs if pair[0].stem in val_ids]

    available_ids = {pair[0].stem for pair in pairs}
    missing_val = sorted(val_ids - available_ids)
    if missing_val:
        raise FileNotFoundError(f"Missing selected validation patients: {missing_val}")

    print("Validation cases:", [p[0].stem for p in val_pairs])
    print(f"Loading model: {checkpoint_path}")
    model = tf.keras.models.load_model(checkpoint_path, compile=False)

    figures_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for image_path, mask_path, _ in val_pairs:
        scores, kits_scores = evaluate_scan(
            model,
            image_path,
            mask_path,
            plot=True,
            save_path=figures_dir / f"{image_path.stem}_overlay.png",
        )

        row = {"case": image_path.stem}
        row.update(scores)
        row.update({
            f"kits_{name}": value
            for name, value in kits_scores.items()
        })
        rows.append(row)

    # Save patient-level metrics under the matching training run.
    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved evaluation metrics to {metrics_path}")