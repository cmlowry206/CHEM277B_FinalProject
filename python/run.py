"""Train or resume a 2D/2.5D multiclass U-Net or Fractal U-Net on KiTS23.

This script coordinates the training pipeline:
1. Create or load patient-level train/validation/test splits.
2. Record and validate the experiment configuration.
3. Initialize a new model or restore a previous checkpoint.
4. Prepare the CT images and segmentation masks.
5. Construct TensorFlow training and validation datasets.
6. Train the model while saving checkpoints and training history.

Each experiment has its own results directory containing:
- splits.json: patient-level cohort assignments.
- run_config.json: model, preprocessing, and training settings.
- history.csv: per-epoch training and validation metrics.
- best_model.keras: checkpoint with the lowest validation loss.
- latest_model.keras: most recent checkpoint for resuming training.

The --epochs argument specifies how many additional epochs to train.
A resumed run starts from the latest completed checkpoint.

This script was written with assistance from AI tools.
Please see comments which aim to demonstrate our understanding.
"""

# Suppress TensorFlow informational messages and warnings.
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

# Default directories relative to the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "unet_results"

# Shared experiment settings for reproducible comparisons.
SEED = 42
DEFAULT_BATCH_SIZE = 1
LEARNING_RATE = 0.001

# CT intensity window and normalization settings.
PREPROCESSING = {"min_clip": -54, "max_clip": 242, "normalize": True}

# Foreground-aware training sampling settings.
# Sample approximately one background-only slice per four foreground-containing slices, and include each tumor slice twice.
NEG_PER_POS = 0.25
TUMOR_REPEAT = 2

def read_training_history(path):
    """
    Recover completed epochs and the best recorded validation loss.

    The CSV history is used to continue epoch numbering and preserve the previous best validation-loss threshold after resuming.

    Parameters
    ----------
    path : Path
        Path to the experiment's history.csv file.

    Returns
    -------
    tuple
        (completed_epochs, previous_best), where completed_epochs is the number of recorded epochs and previous_best is the lowest finite validation loss in the history.

    Raises
    ------
    ValueError
        If the history is empty, lacks required columns, has nonconsecutive epoch numbers, or has invalid latest losses.
    """

    # Read all recorded training epochs as dictionaries.
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    # Require a nonempty history with epoch and validation-loss data.
    if not rows or "epoch" not in rows[0] or "val_loss" not in rows[0]:
        raise ValueError(f"Missing or invalid training history: {path}")

    # Keras records epochs using zero-based indexing.
    # Require continuous numbering from 0 through the latest epoch.
    # This detects older histories that restarted numbering on resume.
    epochs = [int(row["epoch"]) for row in rows]

    if epochs != list(range(len(rows))):
        raise ValueError(f"Nonconsecutive epoch numbers in {path}; cannot safely resume.")

    # Reject NaN or infinite losses in the most recently recorded epoch before attempting to resume training.
    latest = rows[-1]

    for name in ("loss", "val_loss"):
        if name in latest and not math.isfinite(float(latest[name])):
            raise ValueError(
                f"Cannot resume with non-finite {name} "
                f"in the latest epoch of {path}."
            )

    # Recover the best finite validation loss achieved so far.
    # This prevents a resumed training session from replacing the previous best checkpoint with a worse model.
    losses = (float(row["val_loss"]) for row in rows)

    return len(rows), min(loss for loss in losses if math.isfinite(loss))

def require_patient_files(data_dir, patient_ids):
    """
    Verify that selected patients have both images and masks.

    Each patient must have an image and segmentation file stored under the expected subdirectories.

    Parameters
    ----------
    data_dir : Path
        Directory containing images/ and segmentations/.
    patient_ids : iterable of str
        Patient IDs whose files must be present.

    Raises
    ------
    FileNotFoundError
        If any expected CT image or segmentation is missing.
    """

    # Construct both required file paths for each patient.
    paths = (
        Path(folder) / f"{case_id}.nii.gz"
        for case_id in sorted(patient_ids)
        for folder in ("images", "segmentations")
    )

    # Collect missing files so the error identifies all missing paths.
    missing = [
        str(path)
        for path in paths
        if not (data_dir / path).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing dataset files in {data_dir}: "+ ", ".join(missing))

def main():
    """
    Configure, initialize or resume, and train a segmentation model.

    Uses command-line arguments to choose the model architecture, input dimensionality, batch size, precision, number of additional epochs, dataset directory, and experiment directory.

    If --dir does not exist, the script creates it and generates splits.json from the full dataset.
    A directory containing only a prewritten splits.json can also start a fresh run.
    Resuming requires compatible settings, saved checkpoints, and training history.
    """

    # ------------------------------------------------------------
    # 1. Parse command-line arguments.
    # ------------------------------------------------------------

    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    )

    # Location of the original compressed CT images and masks.
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR,
        help=(
            "directory containing images/ and segmentations/ "
            f"(default {DATA_DIR})"
        ),
    )

    # Number of epochs to add to the existing training history.
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="number of ADDITIONAL epochs to train (default 1)",
    )

    # Each experiment stores its results in a separate directory.
    parser.add_argument(
        "--dir",
        type=Path,
        default=MODEL_DIR,
        help=(
            "directory to save or load experiment results "
            f"(default {MODEL_DIR})"
        ),
    )

    # Architecture selection: Fractal U-Net versus standard U-Net.
    parser.add_argument(
        "--run-fractal",
        action="store_true",
        help="use Fractal U-Net instead of standard U-Net",
    )

    # Input dimensionality: 2D uses one axial slice, while 2.5D stacks the previous, center, and next slices.
    parser.add_argument(
        "--dim",
        action="store_true",
        help="use 2.5D (three-slice) input; default is 2D (one slice)",
    )

    # Number of samples per optimization step.
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    # Floating-point policy for model computations.
    parser.add_argument(
        "--precision",
        choices=("float32", "mixed_float16"),
        default="float32",
    )

    args = parser.parse_args()

    # Reject invalid batch sizes and epoch counts.
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    # Expand '~' and convert paths to absolute paths.
    args.data = args.data.expanduser().resolve()
    args.dir = args.dir.expanduser().resolve()

    # ------------------------------------------------------------
    # 2. Define experiment output files.
    # ------------------------------------------------------------

    splits_path = args.dir / "splits.json"

    # Latest checkpoint is used to continue training.
    latest_path = args.dir / "latest_model.keras"

    # Best validation-loss checkpoint is used for evaluation.
    best_path = args.dir / "best_model.keras"

    # CSV training metrics and experiment settings.
    history_path = args.dir / "history.csv"
    config_path = args.dir / "run_config.json"

    if not args.data.is_dir():
        raise FileNotFoundError(
            f"Data directory does not exist: {args.data}"
        )

    # ------------------------------------------------------------
    # 3. Create patient splits for a new experiment.
    # ------------------------------------------------------------

    if not args.dir.is_dir():

        # Use the reference file to get the full list of patient IDs.
        # Sorting the IDs and shuffling with seed 42 recreates the canonical split.
        with (PROJECT_ROOT / "reference" / "all_splits.json").open() as f:
            reference_splits = json.load(f)

        patient_ids = [
            case_id
            for split in reference_splits.values()
            for case_id in split
        ]

        # Require every referenced patient to have both files before creating a new experiment.
        require_patient_files(args.data, patient_ids)

        # Create the experiment directory and generate new deterministic patient splits using seed 42.
        args.dir.mkdir(parents=True)
        create_splits(patient_ids, splits_path)

    # ------------------------------------------------------------
    # 4. Load and validate the experiment's patient splits.
    # ------------------------------------------------------------

    # Use the assignments already saved for this experiment.
    # This also prevents resuming with a newly generated split.
    with splits_path.open() as f:
        splits = json.load(f)

    # Require train, validation, and test lists with unique IDs.
    for name in ("train", "val", "test"):
        if name not in splits or not isinstance(splits[name], list):
            raise ValueError(
                f"splits.json must contain a '{name}' list"
            )

        if len(splits[name]) != len(set(splits[name])):
            raise ValueError(
                f"Duplicate patient IDs in '{name}' split"
            )

    # Sets allow efficient checks for overlapping patient IDs.
    train_ids = set(splits["train"])
    val_ids = set(splits["val"])
    test_ids = set(splits["test"])

    if not train_ids or not val_ids:
        raise ValueError(
            "splits.json must contain at least one training "
            "and one validation patient"
        )

    # Patient-level separation prevents slices from the same patient appearing in different cohorts.
    if (
        train_ids & val_ids
        or train_ids & test_ids
        or val_ids & test_ids
    ):
        raise ValueError(
            "Train, validation, and test splits must not overlap"
        )

    # Training only uses training and validation patients.
    # Test patients remain held out for final evaluation.
    selected_ids = train_ids | val_ids

    require_patient_files(args.data, selected_ids)

    # ------------------------------------------------------------
    # 5. Record settings needed to reproduce the experiment.
    # ------------------------------------------------------------

    # 2D uses one image channel.
    # 2.5D uses three adjacent slices.
    channels = 3 if args.dim else 1

    settings = {
        "architecture": (
            "fractal_unet" if args.run_fractal else "unet"
        ),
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

    # ------------------------------------------------------------
    # 6. Determine whether training is new or resumed.
    # ------------------------------------------------------------

    # A latest checkpoint signals an existing resumable experiment.
    resuming = latest_path.exists()

    if resuming:

        # All required experiment records must accompany the checkpoint.
        # Never silently initialize new weights for an existing run.
        for path in (config_path, history_path, best_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Cannot resume: required file is missing: {path}"
                )

        # Load the settings from the original training session.
        with config_path.open() as f:
            saved_settings = json.load(f)

        # Support older float32 configurations that did not explicitly record the precision setting.
        saved_settings.setdefault("precision", "float32")

        # Require the requested settings to match the original run.
        # For example, changing architecture, dimension, or batch size requires a separate experiment directory.
        for key, value in settings.items():
            if saved_settings.get(key) != value:
                raise ValueError(
                    f"Cannot resume: '{key}' differs from "
                    "run_config.json. Choose another --dir "
                    "for a different experiment."
                )

        # Recover epoch numbering and the best validation loss.
        completed_epochs, previous_best = read_training_history(
            history_path
        )

        print(
            f"Resuming after {completed_epochs} epochs; "
            f"best val_loss={previous_best:.6f}"
        )

    else:

        # A directory containing configuration, history, or best checkpoint files without a latest checkpoint might represent an interrupted or incomplete experiment.
        # Refuse to overwrite these files with a fresh model.
        existing = [
            p for p in (config_path, history_path, best_path)
            if p.exists()
        ]

        if existing:
            raise ValueError(
                "No latest_model.keras found, but experiment files exist: "
                + ", ".join(str(p) for p in existing)
                + ". Use a fresh --dir or recover the previous checkpoint."
            )

        # A new experiment starts with zero completed epochs.
        # Infinity ensures the first finite validation loss improves upon the initial best-checkpoint threshold.
        completed_epochs, previous_best = 0, math.inf

    # ------------------------------------------------------------
    # 7. Initialize reproducibility and numerical precision.
    # ------------------------------------------------------------

    # Seed supported Python, NumPy, and TensorFlow randomness.
    tf.keras.utils.set_random_seed(SEED)

    # Configure the floating-point policy before building or restoring the model.
    tf.keras.mixed_precision.set_global_policy(args.precision)

    # ------------------------------------------------------------
    # 8. Restore or construct the neural network.
    # ------------------------------------------------------------

    if resuming:

        # Restore the complete latest model, including its compilation and Adamax optimizer state.
        # Recompiling would reset optimizer accumulators.
        model = tf.keras.models.load_model(
            latest_path, compile=True
        )

        if model.optimizer is None:
            raise ValueError(
                "Saved model has no optimizer; cannot safely resume"
            )

    else:

        # Construct the spatial dimensions and input channel count.
        input_size = (256, 256, channels)

        # Architecture and dimensionality are independent: either U-Net variant can use 2D or 2.5D inputs.
        model = (
            fractal_unet(input_size=input_size)
            if args.run_fractal
            else unet(input_size=input_size)
        )

        # Adamax is the selected optimizer for all experiments.
        optimizer = Adamax(learning_rate=LEARNING_RATE)

        # Mixed float16 training uses loss scaling to reduce numerical underflow in low-precision gradients.
        if args.precision == "mixed_float16":
            optimizer = tf.keras.mixed_precision.LossScaleOptimizer(
                optimizer
            )

        # Use the shared multiclass loss and soft overlap metrics.
        model.compile(
            optimizer=optimizer,
            loss=combined_loss,
            metrics=[iou_coef, dice_coef],
        )

        # Display the architecture of a newly initialized model.
        model.summary()

    # Verify that the model accepts the requested number of image channels and predicts four class probabilities.
    if (
        model.input_shape[-1] != channels
        or model.output_shape[-1] != 4
    ):
        raise ValueError(
            f"Model shape mismatch: input={model.input_shape}, "
            f"output={model.output_shape}, "
            f"expected {channels} input / 4 output channels"
        )

    # ------------------------------------------------------------
    # 9. Prepare training and validation data.
    # ------------------------------------------------------------

    # Cache uncompressed NIfTI files for selected patients.
    # Only train and validation patients are prepared here.
    pairs = prepare_files(
        args.data,
        args.data / "nii_cache",
        patient_ids=sorted(selected_ids)
    )

    # Separate cached pairs using the saved patient assignments.
    train_pairs = [p for p in pairs if p[0].stem in train_ids]
    val_pairs = [p for p in pairs if p[0].stem in val_ids]

    # ------------------------------------------------------------
    # 10. Coordinate epoch-specific sampling.
    # ------------------------------------------------------------

    # Start sampling from the next appropriate epoch index.
    sampling_epoch = completed_epochs

    def set_sampling_epoch(epoch, _logs):
        """
        Update the epoch number used for deterministic sampling.
        """

        nonlocal sampling_epoch
        sampling_epoch = epoch

    # Store preprocessed CT slices as float16 when using mixed precision, reducing their memory requirements.
    # make_dataset() casts yielded inputs to float32.
    image_dtype = ("float16" if args.precision == "mixed_float16" else "float32")

    # Training samples include foreground slices, repeated tumor slices, and a random subset of background-only slices.
    # The current epoch number controls the seeded selection.
    train_ds, n_train = make_dataset(
        train_pairs,
        dimension=args.dim,
        training=True,
        batch_size=args.batch_size,
        neg_per_pos=NEG_PER_POS,
        tumor_repeat=TUMOR_REPEAT,
        seed=SEED,
        get_epoch=lambda: sampling_epoch,
        image_dtype=image_dtype,
        **PREPROCESSING,
    )

    # Validation uses every slice once, without sampling or shuffling.
    val_ds, n_val = make_dataset(
        val_pairs,
        dimension=args.dim,
        training=False,
        batch_size=args.batch_size,
        seed=SEED,
        image_dtype=image_dtype,
        **PREPROCESSING,
    )

    # Display patient and sample counts for this experiment.
    print(
        f"Train: {len(train_pairs)} scans / {n_train} slices; "
        f"validation: {len(val_pairs)} scans / {n_val} slices"
    )

    # ------------------------------------------------------------
    # 11. Save the configuration for a new experiment.
    # ------------------------------------------------------------

    if not resuming:

        # Persist settings so future sessions can verify that resumed training uses the same experimental conditions.
        # The data directory is recorded as provenance metadata but is not one of the settings compared on resume.
        with config_path.open("w") as f:
            json.dump(
                {
                    **settings,
                    "data_dir_at_creation": str(args.data),
                },
                f,
                indent=2
            )

    # ------------------------------------------------------------
    # 12. Set up training callbacks.
    # ------------------------------------------------------------

    def check_epoch_losses(epoch, logs):
        """
        Reject non-finite losses before saving an epoch checkpoint.
        """
        for name in ("loss", "val_loss"):
            if not math.isfinite(logs[name]):
                raise FloatingPointError(
                    f"Non-finite {name} at epoch {epoch + 1}. "
                    "Saving aborted."
                )

    callbacks = [

        # Update the sampling epoch at the start of each epoch.
        # Reject non-finite losses at the end of each epoch.
        LambdaCallback(
            on_epoch_begin=set_sampling_epoch,
            on_epoch_end=check_epoch_losses
        ),

        # Save a new best checkpoint only if validation loss improves beyond the best value from earlier sessions.
        ModelCheckpoint(
            best_path,
            monitor="val_loss",
            mode="min",
            verbose=1,
            save_best_only=True,
            initial_value_threshold=previous_best,
        ),

        # Save the latest complete model for future resumption, including the current optimizer state.
        ModelCheckpoint(latest_path),

        # Append per-epoch metrics when resuming rather than replacing the previous training history.
        CSVLogger(
            history_path,
            append=completed_epochs > 0
        ),
    ]

    # ------------------------------------------------------------
    # 13. Train or continue training.
    # ------------------------------------------------------------

    # initial_epoch retains continuous epoch numbering.
    # The total stopping epoch includes the requested ADDITIONAL epochs rather than treating --epochs as an absolute target.
    model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=completed_epochs,
        epochs=completed_epochs + args.epochs,
        callbacks=callbacks,
    )

    # ------------------------------------------------------------
    # 14. Confirm and report saved experiment artifacts.
    # ------------------------------------------------------------

    # A completed training run should have at least one valid best-validation-loss checkpoint.
    if not best_path.is_file():
        raise RuntimeError(
            f"No best checkpoint was saved. "
            f"Check validation loss in {history_path}."
        )

    print(f"Best checkpoint for evaluation: {best_path}")
    print(f"Latest checkpoint for resuming: {latest_path}")
    print(f"Training history: {history_path}")

# Only run training when the script is executed directly.
if __name__ == "__main__":
    main()
