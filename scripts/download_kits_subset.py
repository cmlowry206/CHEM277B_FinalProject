"""Download KiTS23 CT images and masks from the pinned Hugging Face dataset.

Choose the first N available cases (or all), or sample a reproducible subset
of the fixed training and validation splits. In the latter case, record the
exact patient IDs in subsets/subset_<N>train_<M>val_seed123.json.

Examples (from the repository root):
    python scripts/download_kits_subset.py --num-cases 10
    python scripts/download_kits_subset.py --num-cases all --dir my_data
    python scripts/download_kits_subset.py --num-train 80 --num-val 15 --dir my_data

Written with assistance from AI tools.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "neheller/KiTS-Challenge-Imaging"
REPO_REVISION = "65f1f295873a326230153c7e1de0c7dba10f0b29"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SUBSETS_DIR = PROJECT_ROOT / "subsets"
SPLITS_PATH = PROJECT_ROOT / "splits.json"
DEFAULT_NUM_CASES = 10
SEED = 123  # Separate from master split-generation and model-training seeds.


def parse_num_cases(value):
    """Accept a positive integer or the word 'all'."""
    if value.lower() == "all":
        return "all"
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Must be a positive integer or 'all'") from exc
    if count < 1:
        raise argparse.ArgumentTypeError("--num-cases must be positive")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--num-cases", type=parse_num_cases, default=None,
        help=f"download the first N available patients, or 'all' (default {DEFAULT_NUM_CASES})",
    )
    parser.add_argument(
        "--num-train", type=int, default=None,
        help="number of seeded random patients from the fixed training split",
    )
    parser.add_argument(
        "--num-val", type=int, default=None,
        help="number of seeded random patients from the fixed validation split",
    )
    parser.add_argument(
        "--dir", type=Path, default=DATA_DIR,
        help=f"data download directory (default {DATA_DIR})",
    )
    parser.add_argument(
        "--splits", type=Path, default=SPLITS_PATH,
        help=f"fixed master splits for random sampling (default {SPLITS_PATH})",
    )
    args = parser.parse_args()

    random_subset = args.num_train is not None or args.num_val is not None
    if random_subset:
        if args.num_cases is not None:
            parser.error("Cannot combine --num-cases with --num-train/--num-val")
        if args.num_train is None or args.num_val is None:
            parser.error("Specify both --num-train and --num-val")

    # Read the complete available patient IDs from the pinned dataset. KiTS23
    # skips case_00300..case_00399, so numeric range(589) is not 589 patients.
    available_files = set(
        HfApi().list_repo_files(REPO_ID, repo_type="dataset", revision=REPO_REVISION)
    )
    image_ids = {
        path.removeprefix("images/").removesuffix(".nii.gz")
        for path in available_files
        if re.fullmatch(r"images/case_\d{5}\.nii\.gz", path)
    }
    mask_ids = {
        path.removeprefix("segmentations/").removesuffix(".nii.gz")
        for path in available_files
        if re.fullmatch(r"segmentations/case_\d{5}\.nii\.gz", path)
    }
    if not image_ids:
        raise RuntimeError("No original KiTS23 CT images found in the pinned repository")

    manifest = None
    manifest_path = None
    if random_subset:
        with args.splits.open() as f:
            splits = json.load(f)
        train_ids = sorted(splits["train"])
        val_ids = sorted(splits["val"])
        if len(train_ids) != len(set(train_ids)) or len(val_ids) != len(set(val_ids)):
            raise ValueError("Duplicate patient IDs in master splits.json")
        if set(train_ids) & set(val_ids) or set(train_ids + val_ids) & set(splits["test"]):
            raise ValueError("Train, validation, and test splits overlap")
        if not 0 <= args.num_train <= len(train_ids):
            parser.error(f"--num-train must be between 0 and {len(train_ids)}")
        if not 0 <= args.num_val <= len(val_ids):
            parser.error(f"--num-val must be between 0 and {len(val_ids)}")
        if args.num_train == 0 or args.num_val == 0:
            parser.error("Select at least one training and one validation patient")

        # Sorting first makes seeded samples reproducible on other computers.
        # Repeating the command with larger counts gives nested subsets.
        rng = np.random.default_rng(SEED)
        rng.shuffle(train_ids)
        rng.shuffle(val_ids)
        selected_train = sorted(train_ids[:args.num_train])
        selected_val = sorted(val_ids[:args.num_val])
        case_ids = selected_train + selected_val
        manifest = {"seed": SEED, "train": selected_train, "val": selected_val}
        manifest_path = SUBSETS_DIR / (
            f"subset_{args.num_train}train_{args.num_val}val_seed{SEED}.json"
        )
    else:
        # This mode is retained for quick tests and for downloading every case.
        # Choose the first N *actual* patients, not just numeric IDs that may
        # include the unused case_00300..case_00399 gap.
        count = DEFAULT_NUM_CASES if args.num_cases is None else args.num_cases
        all_ids = sorted(image_ids)
        if count != "all" and count > len(all_ids):
            parser.error(f"--num-cases must be <= {len(all_ids)} or 'all'")
        case_ids = all_ids if count == "all" else all_ids[:count]

    # Never download a partial patient (CT without mask or vice versa).
    for case_id in case_ids:
        if case_id not in image_ids or case_id not in mask_ids:
            raise FileNotFoundError(
                f"Missing CT image or segmentation in Hugging Face for {case_id}"
            )
    files = [
        f"{subdir}/{case_id}.nii.gz"
        for case_id in case_ids
        for subdir in ("images", "segmentations")
    ]

    # Refuse to overwrite a manifest with a different patient selection.
    if manifest_path is not None:
        SUBSETS_DIR.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists():
            with manifest_path.open() as f:
                if json.load(f) != manifest:
                    raise ValueError(
                        f"Existing manifest has different contents: {manifest_path}"
                    )
        else:
            with manifest_path.open("x") as f:
                json.dump(manifest, f, indent=4)
                f.write("\n")
        print(f"Selection manifest: {manifest_path}")

    args.dir.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] {path}")
        hf_hub_download(
            repo_id=REPO_ID, repo_type="dataset", revision=REPO_REVISION,
            filename=path, local_dir=args.dir,
        )
    print(f"\nDone. {len(case_ids)} cases downloaded to {args.dir}")


if __name__ == "__main__":
    main()