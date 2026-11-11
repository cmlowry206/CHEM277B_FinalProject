"""
Script to randomly split 489 available cases into train/validation/test sets.
Useful for comparing architectures.
Seeded for reproducibility.
Cases 8 and 1 are included in validation set since they guided decisions during model development.

Written with help from AI.
"""

import json
import numpy as np
from pathlib import Path

SEED = 42

# KiTS23 has 489 labeled cases; cases 300-399 are excluded
case_ids = [
    f"case_{i:05d}"
    for i in list(range(300)) + list(range(400, 589))
]

# Keep previously evaluated patients in validation
fixed_val = ["case_00001", "case_00008"]

# Randomize the remaining patients reproducibly
remaining = [case for case in case_ids if case not in fixed_val]

rng = np.random.default_rng(SEED)
rng.shuffle(remaining)

# 80% training, 10% validation, 10% testing
train_ids = remaining[:391]
val_ids = fixed_val + remaining[391:438]
test_ids = remaining[438:]

# Sort IDs for readability
splits = {
    "train": sorted(train_ids),
    "val": sorted(val_ids),
    "test": sorted(test_ids)
}

# Verify the split
assert len(splits["train"]) == 391
assert len(splits["val"]) == 49
assert len(splits["test"]) == 49

assert len(set(train_ids + val_ids + test_ids)) == 489

# Save to JSON
output_path = Path("splits.json")

with open(output_path, "w") as f:
    json.dump(splits, f, indent=4)

print(f"Saved splits to {output_path}")
print(f"Training patients: {len(train_ids)}")
print(f"Validation patients: {len(val_ids)}")
print(f"Testing patients: {len(test_ids)}")