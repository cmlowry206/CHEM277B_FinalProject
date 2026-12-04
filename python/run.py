"""Train or resume a 2D/2.5D multiclass U-Net or Fractal U-Net on KiTS23.

Each experiment has its own results directory containing splits.json, model
checkpoints, training history, and a record of the training configuration.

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
from tensorflow.keras.callbacks import CSVLogger, LambdaCallback, ModelCheckpoint
from tensorflow.keras.optimizers import Adamax

from common_tools import combined_loss, create_splits, dice_coef, iou_coef
from data_prep import make_dataset, prepare_files
from fractal import fractal_unet
from unet import unet

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "unet_results"

# Keep these settings consistent across architecture comparisons.
SEED = 42
DEFAULT_BATCH_SIZE = 1
LEARNING_RATE = 0.001
PREPROCESSING = {"min_clip": -54, "max_clip": 242, "normalize": True}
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

    latest = rows[-1]
    for name in ("loss", "val_loss"):
        if name in latest and not math.isfinite(float(latest[name])):
            raise ValueError(f"Cannot resume with non-finite {name} in the latest epoch of {path}.")

    losses = (float(row["val_loss"]) for row in rows)
    return len(rows), min(loss for loss in losses if math.isfinite(loss))


def require_patient_files(data_dir, patient_ids):
    paths = (
        Path(folder) / f"{case_id}.nii.gz"
        for case_id in sorted(patient_ids)
        for folder in ("images", "segmentations")
    )
    missing = [str(path) for path in paths if not (data_dir / path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing dataset files in {data_dir}: " + ", ".join(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, default=DATA_DIR,
        help=f"directory containing images/ and segmentations/ (default {DATA_DIR})",
    )
    parser.add_argument(
        "--epochs", type=int, default=1,
        help="number of ADDITIONAL epochs to train (default 1)",
    )
    parser.add_argument(
        "--dir", type=Path, default=MODEL_DIR,
        help=f"directory to save or load experiment results (default {MODEL_DIR})",
    )
    parser.add_argument(
        "--run-fractal", action="store_true",
        help="use Fractal U-Net instead of standard U-Net",
    )
    parser.add_argument(
        "--dim", action="store_true",
        help="use 2.5D (three-slice) input; default is 2D (one slice)",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--precision", choices=("float32", "mixed_float16"), default="float32")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    args.data = args.data.expanduser().resolve()
    args.dir = args.dir.expanduser().resolve()

    splits_path = args.dir / "splits.json"
    latest_path = args.dir / "latest_model.keras"  # Resume from the latest epoch.
    best_path = args.dir / "best_model.keras"      # Evaluate the lowest-val-loss epoch.
    history_path = args.dir / "history.csv"
    config_path = args.dir / "run_config.json"

    if not args.data.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {args.data}")

    if not args.dir.is_dir():
        with (PROJECT_ROOT / "reference" / "all_splits.json").open() as f:
            reference_splits = json.load(f)
        patient_ids = [case_id for split in reference_splits.values() for case_id in split]
        require_patient_files(args.data, patient_ids)
        args.dir.mkdir(parents=True)
        create_splits(patient_ids, splits_path)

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
    if not train_ids or not val_ids:
        raise ValueError("splits.json must contain at least one training and one validation patient")
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("Train, validation, and test splits must not overlap")
    selected_ids = train_ids | val_ids
    require_patient_files(args.data, selected_ids)

    channels = 3 if args.dim else 1
    settings = {
        "architecture": "fractal_unet" if args.run_fractal else "unet",
        "dimension": "2.5D" if args.dim else "2D",
        "input_channels": channels,
        "train_ids": sorted(train_ids),
        "val_ids": sorted(val_ids),
        "batch_size": args.batch_size,
        "precision": args.precision,
        "seed": SEED,
        "optimizer": "Adamax",
        "learning_rate": LEARNING_RATE,
        **PREPROCESSING,
        "neg_per_pos": NEG_PER_POS,
        "tumor_repeat": TUMOR_REPEAT,
    }

    resuming = latest_path.exists()
    if resuming:
        # A resumable experiment must have a matching configuration, a history,
        # and its best checkpoint. Never silently restart with new weights.
        for path in (config_path, history_path, best_path):
            if not path.is_file():
                raise FileNotFoundError(f"Cannot resume: required file is missing: {path}")

        with config_path.open() as f:
            saved_settings = json.load(f)

        saved_settings.setdefault("precision", "float32")
        # Validate configuration
        for key, value in settings.items():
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
        completed_epochs, previous_best = 0, math.inf

    # Seed model initialization and the independently seeded data sampler.
    tf.keras.utils.set_random_seed(SEED)
    tf.keras.mixed_precision.set_global_policy(args.precision)

    if resuming:
        # Load the FULL saved model, including Adamax optimizer state.
        # Recompiling here would reset optimizer momentum/accumulators.
        model = tf.keras.models.load_model(latest_path, compile=True)
        if model.optimizer is None:
            raise ValueError("Saved model has no optimizer; cannot safely resume")
    else:
        input_size = (256, 256, channels)
        model = (fractal_unet(input_size=input_size)
                 if args.run_fractal else unet(input_size=input_size))
        optimizer = Adamax(learning_rate=LEARNING_RATE)
        if args.precision == "mixed_float16":
            optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
        model.compile(
            optimizer=optimizer,
            loss=combined_loss,
            metrics=[iou_coef, dice_coef],
        )
        model.summary()

    if model.input_shape[-1] != channels or model.output_shape[-1] != 4:
        raise ValueError(
            f"Model shape mismatch: input={model.input_shape}, "
            f"output={model.output_shape}, expected {channels} input / 4 output channels"
        )

    pairs = prepare_files(args.data, args.data / "nii_cache", patient_ids=sorted(selected_ids))
    train_pairs = [p for p in pairs if p[0].stem in train_ids]
    val_pairs = [p for p in pairs if p[0].stem in val_ids]

    sampling_epoch = completed_epochs

    def set_sampling_epoch(epoch, _logs):
        nonlocal sampling_epoch
        sampling_epoch = epoch

    image_dtype = "float16" if args.precision == "mixed_float16" else "float32"
    train_ds, n_train = make_dataset(
        train_pairs, dimension=args.dim, training=True, batch_size=args.batch_size,
        neg_per_pos=NEG_PER_POS, tumor_repeat=TUMOR_REPEAT,
        seed=SEED, get_epoch=lambda: sampling_epoch, image_dtype=image_dtype, **PREPROCESSING,
    )
    val_ds, n_val = make_dataset(
        val_pairs, dimension=args.dim, training=False, batch_size=args.batch_size,
        seed=SEED, image_dtype=image_dtype, **PREPROCESSING,
    )
    print(
        f"Train: {len(train_pairs)} scans / {n_train} slices; "
        f"validation: {len(val_pairs)} scans / {n_val} slices"
    )

    if not resuming:
        with config_path.open("w") as f:
            json.dump({**settings, "data_dir_at_creation": str(args.data)}, f, indent=2)

    def check_epoch_losses(epoch, logs):
        for name in ("loss", "val_loss"):
            if not math.isfinite(logs[name]):
                raise FloatingPointError(f"Non-finite {name} at epoch {epoch + 1}. Saving aborted.")

    callbacks = [
        LambdaCallback(on_epoch_begin=set_sampling_epoch, on_epoch_end=check_epoch_losses),
        # Preserve the best validation loss across sessions. Without the
        # threshold, Keras would overwrite the previous best on a resumed fit.
        ModelCheckpoint(
            best_path, monitor="val_loss", mode="min", verbose=1,
            save_best_only=True, initial_value_threshold=previous_best,
        ),
        # Always save the final epoch for accurate optimizer-state resumption.
        ModelCheckpoint(latest_path),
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

    if not best_path.is_file():
        raise RuntimeError(f"No best checkpoint was saved. Check validation loss in {history_path}.")

    print(f"Best checkpoint for evaluation: {best_path}")
    print(f"Latest checkpoint for resuming: {latest_path}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()