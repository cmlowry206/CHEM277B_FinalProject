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
from tensorflow.keras.callbacks import CSVLogger, ModelCheckpoint
from tensorflow.keras.optimizers import Adamax

from common_tools import *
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
        "--num-cases", type=int, default=None,
        help=f"optional number of cases to run from dataset (default all cases in {DATA_DIR})",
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
    legacy_path = args.dir / "unet.keras"

    if not args.data.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {args.data}")

    # not results directory, this is a new run, create directory
    if not args.dir.is_dir():
        args.dir.mkdir()
        create_splits(args.data, splits_path, args.num_cases)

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

    # Cache compressed NIfTI files for memory-mapped training access.
    # prepare_files currently caches all downloaded patients, even though
    # the model uses only the patients requested by the args
    pairs = prepare_files(args.data, args.data / "nii_cache")
    train_pairs = [p for p in pairs if p[0].stem in train_ids]
    val_pairs = [p for p in pairs if p[0].stem in val_ids]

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
        "batch_size": args.batch_size,
        "precision": args.precision,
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
        completed_epochs, previous_best = 0, None

    # Seed model initialization and the independently seeded data sampler.
    tf.keras.utils.set_random_seed(SEED)
    tf.keras.mixed_precision.set_global_policy(args.precision)
    train_ds, n_train = make_dataset(
        train_pairs, dimension=args.dim, training=True,
        batch_size=args.batch_size, min_clip=MIN_CLIP, max_clip=MAX_CLIP,
        normalize=True, neg_per_pos=NEG_PER_POS,
        tumor_repeat=TUMOR_REPEAT, seed=SEED,
    )
    val_ds, n_val = make_dataset(
        val_pairs, dimension=args.dim, training=False,
        batch_size=args.batch_size, min_clip=MIN_CLIP, max_clip=MAX_CLIP,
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
        optimizer = Adamax(learning_rate=LEARNING_RATE)
        if args.precision == "mixed_float16":
            optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
        model.compile(
            optimizer=optimizer,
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