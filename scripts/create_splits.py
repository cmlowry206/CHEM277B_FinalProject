"""
Randomly split 489 available cases into train/validation/test sets.
Useful for comparing architectures.
Seeded for reproducibility.
Cases 8 and 1 are included in validation set since they guided decisions during model development.

Written with help from AI tools.
"""

import json
import numpy as np
from pathlib import Path
import argparse

SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT = PROJECT_ROOT / "splits.json"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "--data",
    type=Path,
    default=DATA_DIR,
    help=f"full path to data directory (default {DATA_DIR})",
)
parser.add_argument(
    "--out",
    type=Path,
    default=OUTPUT,
    help=f"full path to splits.json file (default {OUTPUT})",
)

args = parser.parse_args()

# look in subfolder images
args.data = args.data / "images"

# make sure data directory exists
if not args.data.is_dir():
    raise FileNotFoundError(f"{DATA_DIR} does not exist")

images = [f.name.removesuffix('.nii.gz') for f in args.data.iterdir() if f.is_file()]

rng = np.random.default_rng(SEED)
rng.shuffle(images)

i = int(len(images) * 0.8)
j = i + int((len(images) - i) * 0.5)

# 80% training, 10% validation, 10% testing
train_ids = images[:i]
val_ids = images[i:j]
test_ids = images[j:]

# Sort IDs for readability
splits = {
    "train": sorted(train_ids),
    "val": sorted(val_ids),
    "test": sorted(test_ids)
}

# Verify the split
print(f"total {len(images)}")
assert len(set(train_ids + val_ids + test_ids)) == len(images)

# Save to JSON
with open(args.out, "w") as f:
    json.dump(splits, f, indent=4)

print(f"Saved splits to {args.out}")
print(f"Training patients: {len(train_ids)}")
print(f"Validation patients: {len(val_ids)}")
print(f"Testing patients: {len(test_ids)}")