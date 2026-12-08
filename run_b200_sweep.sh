#!/usr/bin/env bash
set -euo pipefail

# Single-command NVIDIA B200 10-seed benchmark, profiling, and export runner for Padong
PRECISION="${PRECISION:-bf16}"
DEVICE="${DEVICE:-cuda:0}"
RESULTS_DIR="${RESULTS_DIR:-results_padong}"
DATA_ARCHIVE="${DATA_ARCHIVE:-data/dawin_external_data.tar.gz}"
LAP_WEIGHT="${LAP_WEIGHT:-1e-4}"

echo "=== [1/6] Running Padong Theoretical & Benchmark Harness Verification ==="
if [ -f "verify_padong_theory.py" ]; then
    python3 verify_padong_theory.py
fi
python3 verify_padong_harness.py

echo "=== [2/6] Checking Bundled External Datasets ==="
if [ -f "${DATA_ARCHIVE}" ] && [ ! -d "data/physionet2012" ]; then
    echo "Extracting ${DATA_ARCHIVE}..."
    tar -xzf "${DATA_ARCHIVE}"
fi

echo "=== [3/6] Running Synthetic & Live MuJoCo Tasks (6 Tasks, 10 Seeds) ==="
python3 run_padong_benchmarks.py \
    --tasks damped_oscillator dt_irrelevant long_horizon_wave_recall HalfCheetah-v5 Hopper-v5 Reacher-v5 Walker2d-v5 \
    --precision "${PRECISION}" \
    --laplacian-weight "${LAP_WEIGHT}" \
    --strict-real-data \
    --results-dir "${RESULTS_DIR}" \
    --device "${DEVICE}"

echo "=== [4/6] Running PhysioNet Challenge 2012 Tasks (3 Tasks, 10 Seeds) ==="
python3 run_padong_benchmarks.py \
    --tasks PhysioNet2012-mortality PhysioNet2012-imputation PhysioNet2012-dense \
    --data-root data/physionet2012 \
    --precision "${PRECISION}" \
    --laplacian-weight "${LAP_WEIGHT}" \
    --strict-real-data \
    --results-dir "${RESULTS_DIR}" \
    --device "${DEVICE}"

echo "=== [5/6] Running ETH/UCY + JAAD Trajectory Tasks (2 Tasks, 10 Seeds) ==="
python3 run_padong_benchmarks.py \
    --tasks ETH_UCY_JAAD-position ETH_UCY_JAAD-motion \
    --data-root data/eth_ucy_jaad.npz \
    --precision "${PRECISION}" \
    --laplacian-weight "${LAP_WEIGHT}" \
    --strict-real-data \
    --results-dir "${RESULTS_DIR}" \
    --device "${DEVICE}"

echo "=== [6/6] Running RQ4 GPU Scaling Profile & Exporting Tables/Figures ==="
python3 run_padong_benchmarks.py \
    --profile-only \
    --precision "${PRECISION}" \
    --results-dir "${RESULTS_DIR}" \
    --device "${DEVICE}"

python3 export_padong_tables.py \
    --results-dir "${RESULTS_DIR}" \
    --precision "${PRECISION}"

python3 plot_padong_figures.py \
    --results-dir "${RESULTS_DIR}" \
    --precision "${PRECISION}" \
    --formats pdf png

echo "=== Padong B200 Benchmark Sweep Complete -> ${RESULTS_DIR}/ ==="

