"""Download KiTS23 CT volumes and segmentation masks from Hugging Face.

Uses the patient IDs recorded in reference/all_splits.json to determine which cases to download.
Each patient has one CT image and one segmentation mask, both stored as compressed NIfTI files (.nii.gz).

The Hugging Face dataset revision is pinned for reproducibility.
Downloads are saved to the project's data/ directory by default, but an alternative destination can be specified using --dir.

This script was written with assistance from AI tools.
"""

import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

# Hugging Face dataset and the exact revision to download.
# Pinning the revision prevents upstream dataset changes from changing the local files between users.
REPO_ID = "neheller/KiTS-Challenge-Imaging"
REPO_REVISION = "65f1f295873a326230153c7e1de0c7dba10f0b29"

# Locate the project root.
# Set the default location for downloaded images and segmentation masks.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

def main():
    """
    Download the CT images and masks for all patients in the split file.

    Reads the train, validation, and test patient IDs from reference/all_splits.json.
    Checks that their corresponding files exist in the pinned Hugging Face dataset.
    Downloads them into the selected local directory.

    Command-line arguments
    ----------------------
    --dir : Path, optional
        Destination directory for downloaded files.
        Defaults to the project's data/ directory.

    Returns
    -------
    None
        Downloaded files are written to disk.
    """

    # Parse command-line arguments, including an optional custom download directory.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dir",
        type=Path,
        default=DATA_DIR,
        help=f"directory for downloads (default {DATA_DIR})",
    )

    # Number of cases to download, default -1 (all)
    parser.add_argument(
        "--num-cases",
        type=int,
        default=-1,
        help="Optional number of cases to download, default all cases."\
             "Note that rounding might offset split (80/10/10)",
    )
    args = parser.parse_args()

    # Load the patient IDs from the master split file.
    with (PROJECT_ROOT / "reference" / "all_splits.json").open() as file:
        splits = json.load(file)

    # User asked for a subset, reduce the number of cases while maintaining split proportions.
    if args.num_cases != -1:
        # count total number of cases
        total = sum(len(cases) for cases in splits.values())

        # number of cases can't be larger than total
        n = min(args.num_cases, total)

        # calculate new numbers in validation and test set, all remainder go to train
        n_val = round(len(splits["val"]) / total * n)
        n_test = round(len(splits["test"]) / total * n)
        n_train = n - n_val - n_test

        # grab first n from each set for new split
        splits["train"] = splits["train"][:n_train]
        splits["val"] = splits["val"][:n_val]
        splits["test"] = splits["test"][:n_test]

    # Combine all the patients from the split file into one sorted list.
    case_ids = sorted(
        case_id for split in ("train", "val", "test") for case_id in splits[split]
    )

    # Construct the CT image and segmentation mask paths.
    # Each patient requires one CT image volume and a corresponding segmentation mask.
    files = [
        f"{folder}/{case_id}.nii.gz"
        for case_id in case_ids
        for folder in ("images", "segmentations")
    ]

    # Retrieve the filenames from the pinned revision.
    available = set(
        HfApi().list_repo_files(REPO_ID, repo_type="dataset", revision=REPO_REVISION)
    )

    # Check if the files requested for download are available in the remote dataset.
    # Stop before downloading if any files are unavailable.
    missing = sorted(set(files) - available)
    if missing:
        parser.error("Missing files in pinned dataset: " + ", ".join(missing))

    # Create the local download directory, including mising parent directories.
    args.dir.mkdir(parents=True, exist_ok=True)

    # Download each CT image and segmentation mask to the selected directory.
    # The original images/ and segmentations/ subdirectories are preserved by hf_hub_download.
    for i, path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] {path}")
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=REPO_REVISION,
            filename=path,
            local_dir=args.dir,
        )

    # Confirm the number of patient IDs downloaded.
    print(f"\nDone. {len(case_ids)} cases available in {args.dir}")

# When this file is run as a script, execute main().
if __name__ == "__main__":
    main()
