# Padong

**Padong: Continuous-Time Sequence Modeling via Damped Wave Interference and Associative Integration**

[![PyPI version](https://img.shields.io/pypi/v/padong.svg)](https://pypi.org/project/padong/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.38462-b31b1b.svg)](https://arxiv.org/abs/2612.38462)
[![Preprint DOI](https://img.shields.io/badge/Preprint-10.5281%2Fzenodo.25516008-blue.svg)](https://doi.org/10.5281/zenodo.25516008)
[![Software DOI](https://img.shields.io/badge/Software_DOI-10.5281%2Fzenodo.24968225-blue.svg)](https://doi.org/10.5281/zenodo.24968225)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Verification CI](https://github.com/yumakemore/Padong/actions/workflows/ci.yml/badge.svg)](https://github.com/yumakemore/Padong/actions/workflows/ci.yml)
[![Quickstart in Colab](https://img.shields.io/badge/Colab-Quickstart_%2830s%29-F9AB00)](https://colab.research.google.com/github/yumakemore/Padong/blob/main/Padong_Quickstart.ipynb)
[![10-Seed Benchmarks in Colab](https://img.shields.io/badge/Colab-10--Seed_Benchmarks-F9AB00)](https://colab.research.google.com/github/yumakemore/Padong/blob/main/Padong_10seed.ipynb)

**Padong** (pronounced *pah-dohng*) is a continuous-time sequence architecture built on [DAWIN](https://github.com/yumakemore/DAWIN) (`arXiv:2611.30025`). Each **Padong** layer fuses two closed-form continuous-time operators inside a Pre-Norm residual block:

1. **Non-Local Damped Wave Interference (`PadongInterference`):** Projects events into complex wave states via `DAWINLinear`, computes pairwise phase-resonant interference modulated by the damper evolution operator **D<sub>h</sub>(Δτ<sub>ij</sub>) = exp(−(γ<sub>h</sub> + iω<sub>h</sub>)Δτ<sub>ij</sub>)** across elapsed timestamps **τ<sub>i</sub> − τ<sub>j</sub>**, and transports attended values forward in closed form without ODE solvers.
2. **Local Associative Wave Integration (`DAWINLinear`):** Propagates high-frequency quadrature states across irregular intervals **Δt<sub>i</sub>** in ***O*(log *L*)** parallel depth with bounded wave-state stability (**γ<sub>m</sub> > 0**, **Δt<sub>i</sub> ≥ Δt<sub>min</sub> > 0**).

## Installation & Quickstart

Install the core PyTorch & Triton primitive directly from PyPI:

```bash
pip install --upgrade padong
```

```python
import torch
from padong import PadongModel

device = "cuda" if torch.cuda.is_available() else "cpu"
B, L, D = 4, 32, 16                                # batch size, sequence length, input features
x = torch.randn(B, L, D, device=device)            # irregular observation sequence [B, L, D]
dt = torch.rand(B, L, device=device) * 0.5 + 0.05  # positive elapsed physical intervals Δt_i
dt[:, 0] = 0.0                                     # zero-interval boundary at sequence start

# Fuse non-local damped wave interference + local O(log L) associative integration
model = PadongModel(
    in_features=D,
    out_features=4,
    d_model=64,
    num_layers=2,
    num_heads=4,
    # linear_scan=True,  # optional O(L) associative wave-field scan (Padong-Linear)
).to(device)

y = model(x, dt)                                   # continuous-time forward pass -> [B, L, 4]
reg_loss = model.laplacian_penalty()               # closed-form spatiotemporal curvature penalty
loss = y.pow(2).mean() + 1e-4 * reg_loss           # task objective + curvature regularization
loss.backward()                                    # backpropagate through wave & damper states

print(f"Device: {device} | Output shape: {tuple(y.shape)}")
print(f"Task loss: {loss.item():.6f} | Laplacian penalty: {reg_loss.item():.6f}")
```

### Drop-In Replacement for Transformers When Inputs Carry Irregular Intervals

`PadongModel` (or `PadongLayer`) serves as a direct, solver-free drop-in replacement for causal Transformer architectures whenever input sequences carry irregular physical intervals $\Delta t$:

```python
import torch
import torch.nn as nn
from padong import PadongModel

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(8, 128, 16, device=device)      # [B, L, d_in]
dt = torch.rand(8, 128, device=device) * 0.5    # irregular elapsed intervals
dt[:, 0] = 0.0

# --- Standard Discrete Transformer (assumes uniform clock; ignores irregular dt) ---
# baseline = nn.Sequential(
#     nn.Linear(16, 64),
#     nn.TransformerEncoder(nn.TransformerEncoderLayer(64, 4, batch_first=True), num_layers=2),
#     nn.Linear(64, 4),
# ).to(device)
# y_discrete = baseline(x)                      # [8, 128, 4] (blind to irregular dt)

# --- Drop-In Continuous-Time Replacement (with PadongModel) ---
# Fuses non-local damped wave interference + O(log L) associative wave integration (linear_scan=False or True)
model = PadongModel(
    in_features=16,
    out_features=4,
    d_model=64,
    num_layers=2,
    num_heads=4,
    linear_scan=False,  # set True for O(L) associative wave-field scaling on long streams
).to(device)
y = model(x, dt)                                # [8, 128, 4]
reg_loss = model.laplacian_penalty()            # closed-form spatiotemporal curvature penalty
```

## Interactive Execution (Google Colab)

For interactive, cell-by-cell execution on cloud GPUs (`B200`, `B100`, `G4`, `A100`, `L4`, or `T4`), open [`Padong_Quickstart.ipynb`](https://colab.research.google.com/github/yumakemore/Padong/blob/main/Padong_Quickstart.ipynb) directly in Google Colab (`pip install padong`) to verify $\Delta t$-shuffling causality and plot out-of-range horizon extrapolation, or launch [`Padong_10seed.ipynb`](https://colab.research.google.com/github/yumakemore/Padong/blob/main/Padong_10seed.ipynb) for the full 12-task, 10-seed reproducibility suite with automatic Google Drive checkpointing.

## Reproducing Benchmarks, Tables & Figures

### Hardware & GPU Platform Requirements

The 12-task benchmark suite and RQ4 scaling profiler allocate dense all-pairs $[B, H, L, L]$ interference and continuous-time kernel tensors up to $L = 512$ during training and $L = 16{,}384$ during profiling:

| GPU Class | VRAM | Native `bf16` | Supported Scope | Recommended Precision Flag |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA B200 / H100 / A100 (40GB, 80GB) / L40S** | 40–180 GB | Yes | **Full 12-task 10-seed sweep + RQ4 scaling ($L \le 16{,}384$)** | `--precision bf16` |
| **NVIDIA L4 / RTX 4090 / RTX 3090** | 24 GB | Yes | All 12 training tasks (run RQ4 with reduced batch size at $L=16{,}384$) | `--precision bf16` |
| **NVIDIA T4 / V100** | 16 GB | **No** | Short-horizon tasks ($L \le 32$: oscillators, MuJoCo, PhysioNet-12, ETH/UCY+JAAD); **will OOM on `long_horizon_wave_recall` ($L=512$) and large-batch RQ4** | `--precision fp32` (or `fp16`) |

* **Recommended Cloud Setup:** A single **NVIDIA L40S (48 GB)** or **NVIDIA A100 (40 GB / 80 GB)** (available on Google Colab Pro/Pay-As-You-Go, Runpod, or Lambda) or **NVIDIA B200 (180 GB)** runs the entire 12-task benchmark suite and RQ4 scaling profile out of the box with `--precision bf16`.
* **16 GB GPUs (T4):** T4 GPUs lack native hardware `bf16` and exceed their 15.6 GB VRAM limit when materializing full-batch all-pairs attention/interference graphs on `long_horizon_wave_recall` ($L=512$). If running on a T4, omit `long_horizon_wave_recall` and pass `--precision fp32` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

### 1. Source Setup & Verification

Clone the repository, install benchmark dependencies (including `gymnasium[mujoco]`), and unpack the bundled external datasets:

```bash
git clone https://github.com/yumakemore/Padong.git
cd Padong
pip install -r requirements.txt
tar -xzf data/dawin_external_data.tar.gz
```

Run both verification suites to validate continuous-time causality, **Theorem 1** (Exact RoPE Equivalence at $\gamma_h \to 0^+$ on $\tau_i = i$), **Theorem 3** (Bounded Wave-State and Value-Transport Stability under ‖<b>x</b><sub><i>i</i></sub>‖<sub>2</sub> = 10<sup>6</sup> and Δ<i>t<sub>i</sub></i> ≥ Δ<i>t</i><sub>min</sub> > 0), parameter parity ($\le 3\%$), and BF16 autocast stability:

```bash
python verify_padong_theory.py
python verify_padong_harness.py
```

Following our NVIDIA B200 experimental protocol, mixed-precision runs default to `--precision bf16` with matrix-multiplication TF32 disabled (`torch.backends.cuda.matmul.allow_tf32 = False`), cuDNN TF32 enabled (`torch.backends.cudnn.allow_tf32 = True`), and FP32 accumulation retained inside the associative scan recurrence and `PadongInterference` phase-evolution kernels.

### 2. Full 12-Task 10-Seed Benchmark Sweep

All benchmark, profiling, and export commands save outputs to `./results_padong` by default (override with `--results-dir <PATH>`):

```bash
python run_padong_benchmarks.py --tasks damped_oscillator dt_irrelevant long_horizon_wave_recall HalfCheetah-v5 Hopper-v5 Reacher-v5 Walker2d-v5 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:0
python run_padong_benchmarks.py --tasks PhysioNet2012-mortality PhysioNet2012-imputation PhysioNet2012-dense --data-root data/physionet2012 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:0
python run_padong_benchmarks.py --tasks ETH_UCY_JAAD-position ETH_UCY_JAAD-motion --data-root data/eth_ucy_jaad.npz --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:0
```

#### Parallel Execution Across Multiple CUDA Devices (Optional)

On multi-GPU nodes (e.g., 4× or 8× NVIDIA B200/A100/H100), distribute independent task groups across separate `--device` workers in parallel and wait for all workers to finish before exporting tables and figures.

**4-GPU Example (`cuda:0`–`cuda:3`):**
```bash
mkdir -p logs
python run_padong_benchmarks.py --tasks damped_oscillator dt_irrelevant long_horizon_wave_recall HalfCheetah-v5 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:0 > logs/gpu0.log 2>&1 &
python run_padong_benchmarks.py --tasks Hopper-v5 Reacher-v5 Walker2d-v5 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:1 > logs/gpu1.log 2>&1 &
python run_padong_benchmarks.py --tasks PhysioNet2012-mortality PhysioNet2012-imputation PhysioNet2012-dense --data-root data/physionet2012 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:2 > logs/gpu2.log 2>&1 &
python run_padong_benchmarks.py --tasks ETH_UCY_JAAD-position ETH_UCY_JAAD-motion --data-root data/eth_ucy_jaad.npz --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:3 > logs/gpu3.log 2>&1 &
wait
```

**8-GPU Example (`cuda:0`–`cuda:7`):**
```bash
mkdir -p logs
python run_padong_benchmarks.py --tasks long_horizon_wave_recall --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:0 > logs/gpu0.log 2>&1 &
python run_padong_benchmarks.py --tasks damped_oscillator dt_irrelevant HalfCheetah-v5 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:1 > logs/gpu1.log 2>&1 &
python run_padong_benchmarks.py --tasks Hopper-v5 Reacher-v5 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:2 > logs/gpu2.log 2>&1 &
python run_padong_benchmarks.py --tasks Walker2d-v5 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:3 > logs/gpu3.log 2>&1 &
python run_padong_benchmarks.py --tasks PhysioNet2012-mortality --data-root data/physionet2012 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:4 > logs/gpu4.log 2>&1 &
python run_padong_benchmarks.py --tasks PhysioNet2012-imputation --data-root data/physionet2012 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:5 > logs/gpu5.log 2>&1 &
python run_padong_benchmarks.py --tasks PhysioNet2012-dense --data-root data/physionet2012 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:6 > logs/gpu6.log 2>&1 &
python run_padong_benchmarks.py --tasks ETH_UCY_JAAD-position ETH_UCY_JAAD-motion --data-root data/eth_ucy_jaad.npz --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:7 > logs/gpu7.log 2>&1 &
wait
```

### 3. Standalone RQ4 GPU Profiling & Manual Table/Figure Export

```bash
python run_padong_benchmarks.py --profile-only --precision bf16 --device cuda:0
python export_padong_tables.py --results-dir results_padong --precision bf16
python plot_padong_figures.py --results-dir results_padong --precision bf16 --formats pdf png
```

### Generated Output Artifacts

Running the benchmark and export scripts populates `./results_padong` with:

* `master_benchmark_summary_<precision>.json`: Aggregated 10-seed Mean ± SD, paired differences, 95% bootstrap CIs, two-sided bootstrap $p$-values, seed win counts, and RQ3 $\Delta t$-intervention results.
* `rq4_scaling_<precision>.json`: GPU latency (`ms`), transition throughput (`10^6 transitions/s`), and peak VRAM (`MiB`) across sequence lengths and batch sizes.
* `padong_tables_<precision>.tex`: Ready-to-include LaTeX `booktabs` tables (`\begin{table*}`).
* `figures/fig_padong_rq*.{pdf,png}`: Publication-ready accuracy comparison, timing-intervention, and GPU scaling figures.

### Benchmark Artifacts & Reproducibility

To support transparent verification without re-running multi-hour GPU sweeps, all 10-seed benchmark summaries, temporal interval-sensitivity diagnostics, hardware scaling logs, and compiled LaTeX tables reported in the manuscript are committed under [`results_padong/`](results_padong/):

* **Aggregated Benchmark & RQ3 Summaries**: [`results_padong/master_benchmark_summary_bf16.json`](results_padong/master_benchmark_summary_bf16.json) and per-task result files (`results_padong/*_bf16_results.json`) across all 12 benchmarks and 10 parameter-matched architectures.
* **GPU Latency & Memory Scaling (RQ4)**: [`results_padong/rq4_scaling_bf16.json`](results_padong/rq4_scaling_bf16.json).
* **Compiled LaTeX Tables & Figures**: [`results_padong/padong_tables_bf16.tex`](results_padong/padong_tables_bf16.tex) and vector/raster plots in [`results_padong/figures/`](results_padong/figures/).

To regenerate the LaTeX tables directly from the committed JSON summaries:

```bash
python3 export_padong_tables.py --results-dir results_padong --precision bf16
```

## Repository Structure

### Core Architecture & PyPI Package (`padong/`)

* `padong/` (`__init__.py`, `interference.py`, `layer.py`, `models.py`): Installable PyPI package (`pip install padong`) exposing `PadongInterference`, `PadongLayer`, and `PadongModel` alongside `DAWINLinear` integration and closed-form spatiotemporal Laplacian regularization (`laplacian_penalty()`).
* `padong_interference.py`: Non-local damped wave interference operator (`PadongInterference`) with learnable wave–particle duality gate, query-tile exact evaluation ($L > 1024$), and $\mathcal{O}(L)$ associative wave-field scan (`linear_scan=True`, used by `Padong-Linear`).
* `padong_layer.py`: Pre-Norm residual `PadongLayer` fusing non-local `PadongInterference` with local $O(\log L)$ associative wave integration (`DAWINLinear`) across irregular intervals $\Delta t_i$.
* `padong_models.py`: Full sequence modeling backbone (`PadongModel`) stacking `PadongLayer` blocks with task-specific input/readout projections and aggregate Laplacian curvature penalties.

### Benchmark Datasets, Comparators & Runners

* `padong_bench_data.py`: Standardized data loaders, training-only normalization pipelines, and task metrics for synthetic & long-horizon controls (`damped_oscillator`, `dt_irrelevant`, `long_horizon_wave_recall` at L=512), irregularly subsampled MuJoCo dynamics (`HalfCheetah-v5`, `Hopper-v5`, `Reacher-v5`, `Walker2d-v5`), patient-disjoint `PhysioNet2012` clinical tasks, and agent-disjoint `ETH_UCY_JAAD` pedestrian trajectories (`--strict-real-data` provenance checks).
* `padong_bench_models.py`: Parameter-matched 10-model comparator & ablation suite (`Padong`, `Padong-Linear`, `Padong-Undamped`, `DAWIN-Transformer`, `Time-Transformer`, `RoPE-Transformer`, `ContiFormer`, `GRU-D`, `Mamba`, `S5`) and automatic width matching ($\le 3\%$ parameter parity).
* `run_padong_benchmarks.py`: Main 10-seed (`101`–`110`) parameter-matched benchmark runner with `--precision bf16`, automatic incremental resume (`--force` to overwrite), RQ3 $\Delta t$-intervention diagnostics, and standalone RQ4 GPU profiling (`--profile-only`).
* `export_padong_tables.py`: Compiles `master_benchmark_summary_<precision>.json` and `rq4_scaling_<precision>.json` into publication-ready LaTeX `booktabs` tables (`padong_tables_<precision>.tex`) with paired differences, 95% bootstrap CIs, and two-sided bootstrap $p$-values.
* `plot_padong_figures.py`: Generates vector (`.pdf`) and raster (`.png`) publication figures (`figures/fig_padong_rq*.{pdf,png}`) for cross-model accuracy, RQ3 causal $\Delta t$-interventions, and RQ4 GPU scaling.

### Verification Suites & Interactive Notebooks

* `verify_padong_theory.py`: Validates strict continuous-time causality, **Theorem 1** (Exact RoPE Equivalence at $\gamma_h \to 0^+$ on $\tau_i = i$), and **Theorem 3** (Bounded Wave-State and Value-Transport Stability under ‖<b>x</b><sub><i>i</i></sub>‖<sub>2</sub> = 10<sup>6</sup> and Δ<i>t<sub>i</sub></i> ≥ Δ<i>t</i><sub>min</sub> > 0).
* `verify_padong_harness.py`: Validates parameter parity ($\le 3\%$), BF16 autocast stability across comparators, gradient flow, and the end-to-end benchmark/export pipeline.
* [`Padong_Quickstart.ipynb`](https://colab.research.google.com/github/yumakemore/Padong/blob/main/Padong_Quickstart.ipynb): Lightweight 30-second Google Colab quickstart demo (`pip install padong`) verifying $\Delta t$-shuffling causality and out-of-range horizon extrapolation.
* [`Padong_10seed.ipynb`](https://colab.research.google.com/github/yumakemore/Padong/blob/main/Padong_10seed.ipynb): End-to-end Google Colab notebook reproducing all 12-task, 10-seed (`101`–`110`) benchmarks, RQ3 $\Delta t$-interventions, RQ4 GPU scaling, and LaTeX/figure exports with Google Drive checkpointing.

## Citation

If you find Padong useful in your research, please cite the software archive and PyPI distribution:

```bibtex
@misc{yu2026padong,
  author       = {Yu, Byunggu and Kim, Justin},
  title        = {Padong: Continuous-Time Wave Sequence Architecture for Asynchronous Trajectories and Oscillatory Systems},
  year         = {2026},
  eprint       = {2612.38462},
  archivePrefix= {arXiv},
  primaryClass = {cs.LG},
  doi          = {10.48550/arXiv.2612.38462},
  url          = {https://arxiv.org/abs/2612.38462},
  note         = {Zenodo Preprint Concept DOI: \url{https://doi.org/10.5281/zenodo.25516008}}
}

@software{yu2026padong_code,
  author    = {Yu, Byunggu},
  title     = {Padong: Continuous-Time Sequence Modeling via Damped Wave Interference and Associative Integration},
  year      = {2026},
  version   = {0.2.7},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24968225},
  url       = {https://doi.org/10.5281/zenodo.24968225}
}

@software{yu2026padong_pypi,
  author    = {Yu, Byunggu},
  title     = {padong: PyPI Distribution of Continuous-Time Sequence Modeling via Damped Wave Interference},
  year      = {2026},
  publisher = {Python Package Index (PyPI)},
  version   = {0.2.7},
  url       = {https://pypi.org/project/padong/}
}
```

## License

This project is released under the [MIT License](https://github.com/yumakemore/Padong/blob/main/LICENSE).

