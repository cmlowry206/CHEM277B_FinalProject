"""Download KiTS23 CT images and masks from the pinned Hugging Face dataset.

Choose the first N available cases (or all).

Examples (from the repository root):
    python scripts/download_kits_subset.py --num-cases 10
    python scripts/download_kits_subset.py --num-cases all --dir my_data

Written with assistance from AI tools.
"""

import argparse
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "neheller/KiTS-Challenge-Imaging"
REPO_REVISION = "65f1f295873a326230153c7e1de0c7dba10f0b29"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_NUM_CASES = 10
ALL_CASES = 589  # Upper bound of patient IDs, not the number of available patients

# Validate input (prevent accidental large downloads by selecting 0 or negative number of cases)
def parse_num_cases(value):
    if value.lower() == "all":
        return "all"

    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Must be a positive integer or 'all'"
        ) from exc

    if count < 1:
        raise argparse.ArgumentTypeError(
            "--num-cases must be positive"
        )

    return count

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--num-cases",
        type=parse_num_cases,
        default=DEFAULT_NUM_CASES,
        help=f"number of cases to download, starting at case_00000 (default {DEFAULT_NUM_CASES})",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=DATA_DIR,
        help=f"full path to directory for downloads (default {DATA_DIR})",
    )
    args = parser.parse_args()

    # Check every file exists in the repo before downloading anything
    # This counts files, not complete patients
    # However the pinned dataset is expected to contain complete pairs, so this shouldn't affect ordinary downloads
    available = set(
        HfApi().list_repo_files(REPO_ID, repo_type="dataset", revision=REPO_REVISION)
    )
    files = []
    for case_id in range(ALL_CASES):
        name = f"case_{case_id:05d}.nii.gz"
        for path in (f"images/{name}", f"segmentations/{name}"):
            if path not in available:
                print(f"WARNING: Not found in Hugging Face repo: {path}")
            else:
                files.append(path)

        if args.num_cases != "all" and len(files) == args.num_cases * 2:
            break

    # Verify that the requested number of cases was found
    if args.num_cases != "all" and len(files) != args.num_cases * 2:
        parser.error(
            f"Requested {args.num_cases} cases, but only "
            f"{len(files) // 2} were found."
        )

    Path(args.dir).mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] {path}")
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=REPO_REVISION,
            filename=path,
            local_dir=args.dir,
        )

    print(f"\nDone. {len(files) // 2} cases downloaded to {args.dir}")

if __name__ == "__main__":
    main()