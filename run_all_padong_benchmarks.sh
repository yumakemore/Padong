#!/usr/bin/env bash
PYTHON_BIN="$(command -v python || command -v python3)"
set -euo pipefail

mkdir -p logs results_padong

NUM_GPUS=$(${PYTHON_BIN} -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
if [ "$NUM_GPUS" -le 1 ]; then
    DEV=$([ "$NUM_GPUS" -eq 1 ] && echo "cuda:0" || echo "cpu")
    echo "Running full 12-task suite + RQ4 profiling sequentially on ${DEV}..."
    ${PYTHON_BIN} run_padong_benchmarks.py --tasks damped_oscillator dt_irrelevant long_horizon_wave_recall HalfCheetah-v5 Hopper-v5 Reacher-v5 Walker2d-v5 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device "${DEV}"
    ${PYTHON_BIN} run_padong_benchmarks.py --tasks PhysioNet2012-mortality PhysioNet2012-imputation PhysioNet2012-dense --data-root data/physionet2012 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device "${DEV}"
    ${PYTHON_BIN} run_padong_benchmarks.py --tasks ETH_UCY_JAAD-position ETH_UCY_JAAD-motion --data-root data/eth_ucy_jaad.npz --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device "${DEV}"
    ${PYTHON_BIN} run_padong_benchmarks.py --profile-only --precision bf16 --device "${DEV}"
    exit 0
fi

echo "Distributing 12 tasks + RQ4 profiling across ${NUM_GPUS} CUDA device(s)..."
JOBS=(
    "--tasks long_horizon_wave_recall --precision bf16 --laplacian-weight 1e-4 --strict-real-data"
    "--tasks damped_oscillator dt_irrelevant HalfCheetah-v5 --precision bf16 --laplacian-weight 1e-4 --strict-real-data"
    "--tasks Hopper-v5 Reacher-v5 --precision bf16 --laplacian-weight 1e-4 --strict-real-data"
    "--tasks Walker2d-v5 --precision bf16 --laplacian-weight 1e-4 --strict-real-data"
    "--tasks PhysioNet2012-mortality --data-root data/physionet2012 --precision bf16 --laplacian-weight 1e-4 --strict-real-data"
    "--tasks PhysioNet2012-imputation --data-root data/physionet2012 --precision bf16 --laplacian-weight 1e-4 --strict-real-data"
    "--tasks PhysioNet2012-dense --data-root data/physionet2012 --precision bf16 --laplacian-weight 1e-4 --strict-real-data"
    "--tasks ETH_UCY_JAAD-position ETH_UCY_JAAD-motion --data-root data/eth_ucy_jaad.npz --precision bf16 --laplacian-weight 1e-4 --strict-real-data"
    "--profile-only --precision bf16"
)

for gpu in $(seq 0 $((NUM_GPUS - 1))); do
    (
        for idx in "${!JOBS[@]}"; do
            if [ $((idx % NUM_GPUS)) -eq "$gpu" ]; then
                ${PYTHON_BIN} run_padong_benchmarks.py ${JOBS[$idx]} --device "cuda:${gpu}"
            fi
        done
    ) > "logs/gpu${gpu}.log" 2>&1 &
done
wait

${PYTHON_BIN} -c '
import glob, json
from pathlib import Path
summary = {}
for p in sorted(glob.glob("results_padong/*_bf16_results.json")):
    d = json.loads(Path(p).read_text())
    summary[d["task"]] = d
Path("results_padong/master_benchmark_summary_bf16.json").write_text(json.dumps(summary, indent=2))
print(f"Merged {len(summary)}/12 tasks into master_benchmark_summary_bf16.json")
'
${PYTHON_BIN} export_padong_tables.py --results-dir results_padong --precision bf16
${PYTHON_BIN} plot_padong_figures.py --results-dir results_padong --precision bf16 --formats pdf png
