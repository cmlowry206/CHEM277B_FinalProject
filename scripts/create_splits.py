"""Create experiment splits from downloaded KiTS23 cases using fixed master assignments.

The repository-root splits.json defines the permanent train/validation/test groups.
This script selects the downloaded patients belonging to each group, without
reshuffling or reassigning patients when the downloaded dataset changes.

Examples (from the repository root):
    python scripts/create_splits.py
    python scripts/create_splits.py --data my_data --out my_results/splits.json

Written with help from AI tools.
"""

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MASTER_SPLITS = PROJECT_ROOT / "splits.json"
OUTPUT = PROJECT_ROOT / "unet_results" / "splits.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, default=DATA_DIR,
        help=f"directory containing images/ and segmentations/ (default {DATA_DIR})",
    )
    parser.add_argument(
        "--out", type=Path, default=OUTPUT,
        help=f"experiment splits.json output path (default {OUTPUT})",
    )
    parser.add_argument(
        "--master", type=Path, default=MASTER_SPLITS,
        help=f"fixed master split file (default {MASTER_SPLITS})",
    )
    args = parser.parse_args()

    # Never overwrite the master file with a downloaded-only subset.
    if args.out.resolve() == args.master.resolve():
        parser.error("--out must differ from the master splits file")

    images_dir = args.data / "images"
    masks_dir = args.data / "segmentations"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {images_dir}")
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Segmentation directory does not exist: {masks_dir}")

    # Consider only the NIfTI cases, in a deterministic order.
    images = sorted(images_dir.glob("*.nii.gz"))
    if not images:
        raise FileNotFoundError(f"No .nii.gz images in {images_dir}")
    missing_masks = [p.name for p in images if not (masks_dir / p.name).is_file()]
    if missing_masks:
        raise FileNotFoundError(f"Missing matching segmentations: {missing_masks}")
    downloaded_ids = {p.name.removesuffix(".nii.gz") for p in images}

    # Preserve the existing master assignments rather than splitting anew.
    with open(args.master, "r") as f:
        master = json.load(f)

    groups = ("train", "val", "test")
    master_ids = [case for group in groups for case in master[group]]
    if len(master_ids) != len(set(master_ids)):
        raise ValueError("Master split has duplicate or overlapping patient IDs")
    unknown = sorted(downloaded_ids - set(master_ids))
    if unknown:
        raise ValueError(f"Downloaded patients not in the master split: {unknown}")

    splits = {
        group: sorted(downloaded_ids & set(master[group]))
        for group in groups
    }

    # Do not silently change the patient assignments of an existing experiment.
    if args.out.exists():
        with open(args.out, "r") as f:
            existing = json.load(f)
        if existing != splits:
            raise FileExistsError(
                f"Existing experiment split differs: {args.out}. "
                "Use a new output path instead of overwriting it."
            )
        print(f"Experiment splits already match: {args.out}")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(splits, f, indent=4)
            f.write("\n")
        print(f"Saved experiment splits to {args.out}")

    print(f"Total downloaded patients: {len(downloaded_ids)}")
    for group in groups:
        print(f"{group.capitalize()} patients: {len(splits[group])}")
    if not splits["train"] or not splits["val"]:
        print("Note: training requires at least one train and one validation patient.")


if __name__ == "__main__":
    main()