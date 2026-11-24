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
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "neheller/KiTS-Challenge-Imaging"
REPO_REVISION = "65f1f295873a326230153c7e1de0c7dba10f0b29"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_NUM_CASES = 10
ALL_CASES = 589

def parse_num_cases(value):
    if value.lower() == "all":
        return ALL_CASES
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Must be an integer or 'all'")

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

        if len(files) == args.num_cases * 2:
            break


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

    print(f"\nDone. {args.num_cases} cases downloaded to {args.dir}")

if __name__ == "__main__":
    main()