#!/usr/bin/env bash

# Downloads ten short KiTS23 scans and their masks (about 165 MiB).
# Copies the same canonical assignments from `reference/demo_splits.json` into each experiment, with six training, two validation, and two test patients.
# Trains all four model configurations for one epoch using batch size 2 and `float32`, evaluates each best checkpoint on the two test patients, and generates the comparison plots.
# This script was written with assistance from AI tools.

set -eu

cd "$(dirname "$0")/.."
demo_dir=${DEMO_DIR:-data/demo}
splits=reference/demo_splits.json
experiments="$demo_dir/experiments"

if [ -e "$experiments" ]; then
    echo 'Choose a fresh DEMO_DIR.' >&2
    exit 1
fi

python - "$splits" "$demo_dir" <<'PY'
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from scripts.download_kits_subset import REPO_ID, REPO_REVISION

for cases in json.loads(Path(sys.argv[1]).read_text()).values():
    for case_id in cases:
        for folder in ("images", "segmentations"):
            hf_hub_download(
                REPO_ID, f"{folder}/{case_id}.nii.gz", repo_type="dataset",
                revision=REPO_REVISION, local_dir=sys.argv[2],
            )
PY

mkdir -- "$experiments"

unet_2d="$experiments/2d_unet"
unet_25d="$experiments/2_5d_unet"
fractal_2d="$experiments/2d_fractal"
fractal_25d="$experiments/2_5d_fractal"
for experiment in "$unet_2d" "$unet_25d" "$fractal_2d" "$fractal_25d"; do
    mkdir -- "$experiment"
    cp "$splits" "$experiment/splits.json"
done

python python/run.py --data "$demo_dir" --dir "$unet_2d" \
    --epochs 1 --batch-size 2 --precision float32
python python/run.py --data "$demo_dir" --dir "$unet_25d" \
    --epochs 1 --batch-size 2 --precision float32 --dim
python python/run.py --data "$demo_dir" --dir "$fractal_2d" \
    --epochs 1 --batch-size 2 --precision float32 --run-fractal
python python/run.py --data "$demo_dir" --dir "$fractal_25d" \
    --epochs 1 --batch-size 2 --precision float32 --run-fractal --dim

python python/evaluate.py --data "$demo_dir" --dir "$unet_2d" --split test --batch-size 2
python python/evaluate.py --data "$demo_dir" --dir "$unet_25d" --split test --batch-size 2
python python/evaluate.py --data "$demo_dir" --dir "$fractal_2d" --split test --batch-size 2
python python/evaluate.py --data "$demo_dir" --dir "$fractal_25d" --split test --batch-size 2

python python/plot.py --save-to "$demo_dir/plots" \
    "$unet_2d" "$unet_25d" "$fractal_2d" "$fractal_25d"
