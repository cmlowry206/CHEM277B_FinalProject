"""Download the first N KiTS23 cases (CT image + segmentation) from Hugging Face.

Files land in <repo root>/data/images/ and <repo root>/data/segmentations/,
which are gitignored. Safe to rerun: finished files are skipped.

Usage (from anywhere):
    python scripts/download_kits_subset.py              # first 10 cases
    python scripts/download_kits_subset.py --num-cases 20

Written with assistance from AI tools.
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "neheller/KiTS-Challenge-Imaging"
# Pinned so everyone gets identical files even if the dataset is updated later
REPO_REVISION = "65f1f295873a326230153c7e1de0c7dba10f0b29"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_NUM_CASES = 10


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--num-cases",
        type=int,
        default=DEFAULT_NUM_CASES,
        help=f"number of cases to download, starting at case_00000 (default {DEFAULT_NUM_CASES})",
    )
    args = parser.parse_args()

    # Check every file exists in the repo before downloading anything
    available = set(
        HfApi().list_repo_files(REPO_ID, repo_type="dataset", revision=REPO_REVISION)
    )
    files = []
    for case_id in range(args.num_cases):
        name = f"case_{case_id:05d}.nii.gz"
        for path in (f"images/{name}", f"segmentations/{name}"):
            if path not in available:
                raise SystemExit(f"Not found in Hugging Face repo: {path}")
            files.append(path)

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

    print(f"\nDone. {args.num_cases} cases downloaded to {DATA_DIR}")


if __name__ == "__main__":
    main()