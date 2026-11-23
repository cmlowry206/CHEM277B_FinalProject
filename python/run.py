"""Train or resume a 2D/2.5D multiclass U-Net or Fractal U-Net on KiTS23.

Each experiment has its own results directory containing splits.json, model
checkpoints, training history, and a record of the training configuration.
Optionally restrict training/validation to the patient IDs in a subset manifest.

Written with help from AI tools.
"""

# Reduce TensorFlow warnings (2 = show errors, not warnings).
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import csv
import json
import math
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger, ModelCheckpoint
from tensorflow.keras.optimizers import Adamax

from common_tools import combined_loss, dice_coef, iou_coef
from data_prep import make_dataset, prepare_files
from fractal import fractal_unet
from unet import unet

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "unet_results"

# Keep these settings consistent across architecture comparisons.
SEED = 42
BATCH_SIZE = 1
LEARNING_RATE = 0.001
MIN_CLIP = -54
MAX_CLIP = 242
NEG_PER_POS = 0.25
TUMOR_REPEAT = 2


def read_training_history(path):
    """Find the completed epoch count and best validation loss from history.csv."""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows or "epoch" not in rows[0] or "val_loss" not in rows[0]:
        raise ValueError(f"Missing or invalid training history: {path}")

    # Reject older histories that reset epoch numbering between sessions.
    epochs = [int(row["epoch"]) for row in rows]
    if epochs != list(range(len(rows))):
        raise ValueError(
            f"Nonconsecutive epoch numbers in {path}; cannot safely resume."
        )

    losses = [float(row["val_loss"]) for row in rows]
    valid_losses = [loss for loss in losses if math.isfinite(loss)]
    if not valid_losses:
        raise ValueError(f"No finite validation losses found in {path}")

    return len(rows), min(valid_losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, default=DATA_DIR,
        help=f"directory containing images/ and segmentations/ (default {DATA_DIR})",
    )
    parser.add_argument(
        "--manifest", type=Path, default=None,
        help="optional JSON manifest selecting exact train and validation patients",
    )
    parser.add_argument(
        "--epochs", type=int, default=1,
        help="number of ADDITIONAL epochs to train (default 1)",
    )
    parser.add_argument(
        "--dir", type=Path, default=MODEL_DIR,
        help=f"existing experiment directory containing splits.json (default {MODEL_DIR})",
    )
    parser.add_argument(
        "--run-fractal", action="store_true",
        help="use Fractal U-Net instead of standard U-Net",
    )
    parser.add_argument(
        "--dim", action="store_true",
        help="use 2.5D (three-slice) input; default is 2D (one slice)",
    )
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    args.data = args.data.expanduser().resolve()
    args.dir = args.dir.expanduser().resolve()
    if args.manifest is not None:
        args.manifest = args.manifest.expanduser().resolve()

    splits_path = args.dir / "splits.json"
    latest_path = args.dir / "latest_model.keras"  # Resume from the latest epoch.
    best_path = args.dir / "best_model.keras"      # Evaluate the lowest-val-loss epoch.
    history_path = args.dir / "history.csv"
    config_path = args.dir / "run_config.json"
    legacy_path = args.dir / "unet.keras"

    if not args.dir.is_dir() or not splits_path.is_file():
        raise FileNotFoundError(
            f"Create {args.dir} and put splits.json inside it before training."
        )
    if not args.data.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {args.data}")

    # Load the split assignments used by this experiment.
    with splits_path.open() as f:
        splits = json.load(f)

    for name in ("train", "val", "test"):
        if name not in splits or not isinstance(splits[name], list):
            raise ValueError(f"splits.json must contain a '{name}' list")
        if len(splits[name]) != len(set(splits[name])):
            raise ValueError(f"Duplicate patient IDs in '{name}' split")

    train_ids = set(splits["train"])
    val_ids = set(splits["val"])
    test_ids = set(splits["test"])
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("Train, validation, and test splits must not overlap")

    # A manifest selects an exact subset of the fixed master splits. Other
    # downloaded patients must not enter this training/validation run.
    manifest_seed = None
    if args.manifest is not None:
        with args.manifest.open() as f:
            manifest = json.load(f)
        for key in ("train", "val"):
            if key not in manifest or not isinstance(manifest[key], list):
                raise ValueError(f"Manifest must contain a '{key}' list")
            if any(not isinstance(case_id, str) for case_id in manifest[key]):
                raise ValueError(f"Manifest '{key}' IDs must be strings")
            if len(manifest[key]) != len(set(manifest[key])):
                raise ValueError(f"Duplicate patient IDs in manifest '{key}'")
        selected_train = set(manifest["train"])
        selected_val = set(manifest["val"])
        if not selected_train or not selected_val:
            raise ValueError("Manifest must select training and validation patients")
        if selected_train & selected_val:
            raise ValueError("Training and validation patients overlap in manifest")
        if not selected_train <= train_ids or not selected_val <= val_ids:
            raise ValueError("Manifest IDs must belong to their master split groups")
        train_ids, val_ids = selected_train, selected_val
        manifest_seed = manifest.get("seed")
        print(f"Using selected patient subset from {args.manifest}")

    # Cache compressed NIfTI files for memory-mapped training access.
    # prepare_files currently caches all downloaded patients, even though
    # the model uses only the patients requested by the manifest.
    pairs = prepare_files(args.data, args.data / "nii_cache")
    train_pairs = [p for p in pairs if p[0].stem in train_ids]
    val_pairs = [p for p in pairs if p[0].stem in val_ids]

    if args.manifest is not None:
        # Never silently train on fewer patients than the manifest requested.
        available_ids = {p[0].stem for p in pairs}
        missing_train = sorted(train_ids - available_ids)
        missing_val = sorted(val_ids - available_ids)
        if missing_train or missing_val:
            raise FileNotFoundError(
                f"Missing selected patients: train={missing_train}, val={missing_val}"
            )
    if not train_pairs or not val_pairs:
        raise ValueError("At least one downloaded training and validation case is required")

    selected_train_ids = sorted(p[0].stem for p in train_pairs)
    selected_val_ids = sorted(p[0].stem for p in val_pairs)
    print("Training cases:", selected_train_ids)
    print("Validation cases:", selected_val_ids)

    # Record exactly what this model was trained on. If more files are downloaded
    # later, don't silently change the patient cohort when resuming this run.
    channels = 3 if args.dim else 1
    settings = {
        "architecture": "fractal_unet" if args.run_fractal else "unet",
        "dimension": "2.5D" if args.dim else "2D",
        "input_channels": channels,
        "train_ids": selected_train_ids,
        "val_ids": selected_val_ids,
        "manifest": str(args.manifest) if args.manifest else None,
        "manifest_seed": manifest_seed,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "optimizer": "Adamax",
        "learning_rate": LEARNING_RATE,
        "min_clip": MIN_CLIP,
        "max_clip": MAX_CLIP,
        "normalize": True,
        "neg_per_pos": NEG_PER_POS,
        "tumor_repeat": TUMOR_REPEAT,
    }

    # Don't accidentally treat an old single-checkpoint run as a fresh run.
    # Legacy unet.keras cannot be safely interpreted as our latest/best pair.
    if legacy_path.exists():
        raise ValueError(
            f"Legacy checkpoint found at {legacy_path}. Use a fresh --dir, "
            "or migrate this experiment separately."
        )

    if latest_path.exists():
        # A resumable experiment must have a matching configuration, a history,
        # and its best checkpoint. Never silently restart with new weights.
        for path in (config_path, history_path, best_path):
            if not path.is_file():
                raise FileNotFoundError(f"Cannot resume: required file is missing: {path}")

        with config_path.open() as f:
            saved_settings = json.load(f)
        # A manifest can be copied to another machine or directory; the
        # filename need not match, but selection mode and patient IDs must.
        if bool(saved_settings.get("manifest")) != bool(settings["manifest"]):
            raise ValueError("Cannot resume: manifest selection mode has changed")
        for key, value in settings.items():
            if key == "manifest":
                continue  # Absolute manifest paths may differ across machines.
            if saved_settings.get(key) != value:
                raise ValueError(
                    f"Cannot resume: '{key}' differs from run_config.json. "
                    "Choose another --dir for a different experiment."
                )

        completed_epochs, previous_best = read_training_history(history_path)
        print(f"Resuming after {completed_epochs} epochs; best val_loss={previous_best:.6f}")
    else:
        # Incomplete/stale experiment files should not be overwritten by a new run.
        existing = [p for p in (config_path, history_path, best_path) if p.exists()]
        if existing:
            raise ValueError(
                "No latest_model.keras found, but experiment files exist: "
                + ", ".join(str(p) for p in existing)
                + ". Use a fresh --dir or recover the previous checkpoint."
            )
        completed_epochs, previous_best = 0, None

    # Seed model initialization and the independently seeded data sampler.
    tf.keras.utils.set_random_seed(SEED)
    train_ds, n_train = make_dataset(
        train_pairs, dimension=args.dim, training=True,
        batch_size=BATCH_SIZE, min_clip=MIN_CLIP, max_clip=MAX_CLIP,
        normalize=True, neg_per_pos=NEG_PER_POS,
        tumor_repeat=TUMOR_REPEAT, seed=SEED,
    )
    val_ds, n_val = make_dataset(
        val_pairs, dimension=args.dim, training=False,
        batch_size=BATCH_SIZE, min_clip=MIN_CLIP, max_clip=MAX_CLIP,
        normalize=True, seed=SEED,
    )
    print(
        f"Train: {len(train_pairs)} scans / {n_train} slices; "
        f"validation: {len(val_pairs)} scans / {n_val} slices"
    )

    if latest_path.exists():
        # Load the FULL saved model, including Adamax optimizer state.
        # Recompiling here would reset optimizer momentum/accumulators.
        model = tf.keras.models.load_model(
            latest_path,
            custom_objects={
                "combined_loss": combined_loss,
                "dice_coef": dice_coef,
                "iou_coef": iou_coef,
            },
            compile=True,
        )
        if model.optimizer is None:
            raise ValueError("Saved model has no optimizer; cannot safely resume")
    else:
        input_size = (256, 256, channels)
        model = (fractal_unet(input_size=input_size)
                 if args.run_fractal else unet(input_size=input_size))
        model.compile(
            optimizer=Adamax(learning_rate=LEARNING_RATE),
            loss=combined_loss,
            metrics=[iou_coef, dice_coef],
        )
        model.summary()

        # Create metadata for this new run. Evaluation will read it to recover
        # the correct input dimensionality and validation patient selection.
        with config_path.open("w") as f:
            json.dump({**settings, "data_dir_at_creation": str(args.data)}, f, indent=2)

    # Check dimensions even for a resumed model, before starting an expensive fit.
    if model.input_shape[-1] != channels or model.output_shape[-1] != 4:
        raise ValueError(
            f"Model shape mismatch: input={model.input_shape}, "
            f"output={model.output_shape}, expected {channels} input / 4 output channels"
        )

    callbacks = [
        # Preserve the best validation loss across sessions. Without the
        # threshold, Keras would overwrite the previous best on a resumed fit.
        ModelCheckpoint(
            best_path, monitor="val_loss", mode="min", verbose=1,
            save_best_only=True, initial_value_threshold=previous_best,
        ),
        # Always save the final epoch for accurate optimizer-state resumption.
        ModelCheckpoint(latest_path, save_best_only=False, verbose=0),
        # Append results, with continuously numbered epochs between sessions.
        CSVLogger(history_path, append=completed_epochs > 0),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=completed_epochs,
        epochs=completed_epochs + args.epochs,
        callbacks=callbacks,
    )

    print(f"Best checkpoint for evaluation: {best_path}")
    print(f"Latest checkpoint for resuming: {latest_path}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()