#!/bin/bash

# exit on download error
set -e

# optional parameters to modify if desired
BATCH_SIZE=2
PRECISION="mixed_float16"
EPOCHS=10
PLOT_DIR="test_plots"
DATA_DIR="test_data"
NUM_CASES=10

# download 10 cases
python scripts/download_kits_subset.py --num-cases ${NUM_CASES} --dir ${DATA_DIR}

_2_5D_fractal="2-5D_fractal_test"
_2D_fractal="2D_fractal_test"
_2_5D_unet="2-5D_unet_test"
_2D_unet="2D_unet_test"

# run all 4 models and save into separate directories
python python/run.py --dir ${_2_5D_fractal} --run-fractal --epochs ${EPOCHS} --precision ${PRECISION} --batch-size ${BATCH_SIZE} --dim --data ${DATA_DIR}
python python/run.py --dir ${_2D_fractal} --run-fractal --epochs ${EPOCHS} --precision ${PRECISION} --batch-size ${BATCH_SIZE} --data ${DATA_DIR}
python python/run.py --dir ${_2_5D_unet} --epochs ${EPOCHS} --precision ${PRECISION} --batch-size ${BATCH_SIZE} --dim --data ${DATA_DIR}
python python/run.py --dir ${_2D_unet} --epochs ${EPOCHS} --precision ${PRECISION} --batch-size ${BATCH_SIZE} --data ${DATA_DIR}

# evaluate test cases on each architecture
python python/evaluate.py --dir ${_2_5D_fractal} --split test --data ${DATA_DIR} --batch-size ${BATCH_SIZE} --overwrite-evaluation
python python/evaluate.py --dir ${_2D_fractal} --split test --data ${DATA_DIR} --batch-size ${BATCH_SIZE} --overwrite-evaluation
python python/evaluate.py --dir ${_2_5D_unet} --split test --data ${DATA_DIR} --batch-size ${BATCH_SIZE} --overwrite-evaluation
python python/evaluate.py --dir ${_2D_unet} --split test --data ${DATA_DIR} --batch-size ${BATCH_SIZE} --overwrite-evaluation

# evaluate validation cases on each architecture (optional)
# python python/evaluate.py --dir ${_2_5D_fractal} --split val --data ${DATA_DIR} --batch-size ${BATCH_SIZE} --overwrite-evalation
# python python/evaluate.py --dir ${_2D_fractal} --split val --data ${DATA_DIR} --batch-size ${BATCH_SIZE} --overwrite-evalation
# python python/evaluate.py --dir ${_2_5D_unet} --split val --data ${DATA_DIR} --batch-size ${BATCH_SIZE} --overwrite-evalation
# python python/evaluate.py --dir ${_2D_unet} --split val --data ${DATA_DIR} --batch-size ${BATCH_SIZE} --overwrite-evalation

# run plotting routines
python python/plot.py --save-to ${PLOT_DIR} ${_2_5D_fractal} ${_2D_fractal} ${_2_5D_unet} ${_2D_unet}