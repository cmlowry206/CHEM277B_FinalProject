"""Download KiTS23 CT images and segmentations from Hugging Face.

Supports the first N consecutive cases or a reproducible random selection
from the fixed train/validation splits. Random selections are saved as JSON
manifests in <repo root>/subsets/ so experiments can reuse the same patients.

Files are downloaded to <repo root>/data/images/ and data/segmentations/.
Hugging Face Hub reuses files that are already downloaded.

Usage (from anywhere):
    python scripts/download_kits_subset.py
    python scripts/download_kits_subset.py --num-cases 20
    python scripts/download_kits_subset.py --num-train 80 --num-val 15

Written with assistance from AI tools.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "neheller/KiTS-Challenge-Imaging"
# Pinned so everyone gets identical files even if the dataset is updated later
REPO_REVISION = "65f1f295873a326230153c7e1de0c7dba10f0b29"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SUBSETS_DIR = PROJECT_ROOT / "subsets"

DEFAULT_NUM_CASES = 10
SEED = 123  # Separate from the seed used to generate splits.json


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--num-cases",
        type=int,
        default=None,
        help=f"number of consecutive cases starting at case_00000 (default {DEFAULT_NUM_CASES})",
    )
    parser.add_argument(
        "--num-train",
        type=int,
        default=None,
        help="number of randomly selected training patients",
    )
    parser.add_argument(
        "--num-val",
        type=int,
        default=None,
        help="number of randomly selected validation patients",
    )
    args = parser.parse_args()

    manifest_path = None
    manifest = None

    if args.num_train is not None or args.num_val is not None:
        if args.num_cases is not None:
            parser.error("Cannot combine --num-cases with --num-train/--num-val")
        if args.num_train is None or args.num_val is None:
            parser.error("Specify both --num-train and --num-val")

        # Select from fixed patient-level splits, never from held-out test IDs.
        with open(PROJECT_ROOT / "splits.json", "r") as f:
            splits = json.load(f)

        train_ids = sorted(splits["train"])
        val_ids = sorted(splits["val"])

        if not (0 <= args.num_train <= len(train_ids)):
            parser.error(f"--num-train must be between 0 and {len(train_ids)}")
        if not (0 <= args.num_val <= len(val_ids)):
            parser.error(f"--num-val must be between 0 and {len(val_ids)}")

        # Fixed seed and sorted inputs produce the same subsets on every run.
        rng = np.random.default_rng(SEED)
        rng.shuffle(train_ids)
        rng.shuffle(val_ids)

        selected_train = sorted(train_ids[:args.num_train])
        selected_val = sorted(val_ids[:args.num_val])
        case_ids = selected_train + selected_val

        manifest = {
            "seed": SEED,
            "train": selected_train,
            "val": selected_val,
        }
        manifest_path = SUBSETS_DIR / (
            f"subset_{args.num_train}train_{args.num_val}val_seed{SEED}.json"
        )
    else:
        # Preserve original first-N download behavior.
        num_cases = DEFAULT_NUM_CASES if args.num_cases is None else args.num_cases
        if num_cases < 1:
            parser.error("--num-cases must be positive")
        case_ids = [f"case_{i:05d}" for i in range(num_cases)]

    if not case_ids:
        parser.error("At least one patient must be selected")

    # Validate all requested files before downloading anything.
    available = set(
        HfApi().list_repo_files(REPO_ID, repo_type="dataset", revision=REPO_REVISION)
    )
    files = []
    for case_id in case_ids:
        name = f"{case_id}.nii.gz"
        for path in (f"images/{name}", f"segmentations/{name}"):
            if path not in available:
                raise SystemExit(f"Not found in Hugging Face repo: {path}")
            files.append(path)

    # Record the exact patients selected; never silently replace an existing
    # manifest with different IDs (for example, after changing splits.json).
    if manifest_path is not None:
        SUBSETS_DIR.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists():
            with open(manifest_path, "r") as f:
                if json.load(f) != manifest:
                    raise SystemExit(f"Existing manifest has different contents: {manifest_path}")
        else:
            with open(manifest_path, "w") as f:
                json.dump(manifest, f, indent=4)
                f.write("\n")
        print(f"Selection manifest: {manifest_path}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] {path}")
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=REPO_REVISION,
            filename=path,
            local_dir=DATA_DIR,
        )

    print(f"\nDone. {len(case_ids)} cases downloaded to {DATA_DIR}")


if __name__ == "__main__":
    main()