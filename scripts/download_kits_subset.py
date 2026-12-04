"""Download all KiTS23 CT images and masks from the pinned Hugging Face dataset.

Written with assistance from AI tools.
"""

import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "neheller/KiTS-Challenge-Imaging"
REPO_REVISION = "65f1f295873a326230153c7e1de0c7dba10f0b29"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dir",
        type=Path,
        default=DATA_DIR,
        help=f"directory for downloads (default {DATA_DIR})",
    )
    args = parser.parse_args()

    with (PROJECT_ROOT / "reference" / "all_splits.json").open() as file:
        splits = json.load(file)
    case_ids = sorted(
        case_id for split in ("train", "val", "test") for case_id in splits[split]
    )
    files = [
        f"{folder}/{case_id}.nii.gz"
        for case_id in case_ids
        for folder in ("images", "segmentations")
    ]
    available = set(
        HfApi().list_repo_files(REPO_ID, repo_type="dataset", revision=REPO_REVISION)
    )
    missing = sorted(set(files) - available)
    if missing:
        parser.error("Missing files in pinned dataset: " + ", ".join(missing))

    args.dir.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] {path}")
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=REPO_REVISION,
            filename=path,
            local_dir=args.dir,
        )

    print(f"\nDone. {len(case_ids)} cases available in {args.dir}")

if __name__ == "__main__":
    main()
