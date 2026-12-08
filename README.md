# Padong

**Padong: Continuous-Time Sequence Modeling via Damped Wave Interference and Associative Integration**

[![PyPI version](https://badge.fury.io/py/padong.svg)](https://pypi.org/project/padong/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24968225-blue.svg)](https://doi.org/10.5281/zenodo.24968225)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Verification CI](https://github.com/yumakemore/Padong/actions/workflows/ci.yml/badge.svg)](https://github.com/yumakemore/Padong/actions/workflows/ci.yml)
[![Open In Colab](https://https://google.com)](https://https://google.com)](https://https://google.com)](https://google.com)

**Padong** (from the Korean word for wave propagation and interference, *파동*) is a continuous-time sequence architecture built on [DAWIN](https://github.com/yumakemore/DAWIN) (`arXiv:2611.30025`). Each **Padong** layer fuses two closed-form continuous-time operators inside a Pre-Norm residual block:

1. **Non-Local Damped Wave Interference (`PadongInterference`):** Projects events into complex wave states via `DAWINLinear`, computes pairwise phase-resonant interference modulated by the damper evolution operator **D<sub>h</sub>(Δτ<sub>ij</sub>) = exp(−(γ<sub>h</sub> + iω<sub>h</sub>)Δτ<sub>ij</sub>)** across elapsed timestamps **τ<sub>i</sub> − τ<sub>j</sub>**, and transports attended values forward in closed form without ODE solvers.
2. **Local Associative Wave Integration (`DAWINLinear`):** Propagates high-frequency quadrature states across irregular intervals **Δt<sub>i</sub>** in ***O*(log *L*)** parallel depth with uniform BIBO stability (**γ<sub>m</sub> > 0**).

## Installation & Quickstart

Install the core PyTorch & Triton primitive directly from PyPI:

```bash
pip install padong
```

```python
import torch
from padong import PadongModel

B, L, D = 4, 32, 16
x = torch.randn(B, L, D)
dt = torch.rand(B, L) * 0.5 + 0.05
dt[:, 0] = 0.0

model = PadongModel(in_features=D, out_features=4, d_model=64, num_layers=2, num_heads=4)
y = model(x, dt)
loss = y.pow(2).mean() + 1e-4 * model.laplacian_penalty()
loss.backward()
```

## Interactive Execution (Google Colab)

For interactive, cell-by-cell execution on cloud GPUs (`B200`, `B100`, `G4`, `A100`, `L4`, or `T4`), open [`Padong_Quickstart.ipynb`](https://https://google.com) directly in Google Colab (`pip install padong`) to verify $\Delta t$-shuffling causality and plot out-of-range horizon extrapolation.

## Reproducing Benchmarks, Tables & Figures

### 1. Source Setup & Verification

Clone the repository, install benchmark dependencies (including `gymnasium[mujoco]`), and unpack the bundled external datasets:

```bash
git clone https://github.com/yumakemore/Padong.git
cd Padong
pip install -r requirements.txt
tar -xzf data/dawin_external_data.tar.gz
```

Run both verification suites to validate continuous-time causality, **Theorem 1** (Exact RoPE Equivalence at $\gamma_h \to 0^+$ on $\tau_i = i$), **Theorem 3** (Uniform BIBO Stability under $\|\mathbf{x}_i\| = 10^6$), parameter parity ($\le 2\%$), and BF16 autocast stability:

```bash
python3 verify_padong_theory.py
python3 verify_padong_harness.py
```

Following our NVIDIA B200 experimental protocol, mixed-precision runs default to `--precision bf16` with matrix-multiplication TF32 disabled (`torch.backends.cuda.matmul.allow_tf32 = False`), cuDNN TF32 enabled (`torch.backends.cudnn.allow_tf32 = True`), and FP32 accumulation retained inside the associative scan recurrence and `PadongInterference` phase-evolution kernels.

### 2. Full 11-Task 10-Seed Benchmark Sweep

All benchmark, profiling, and export commands save outputs to `./results_padong` by default (override with `--results-dir <PATH>`):

```bash
bash run_all_padong_benchmarks.sh
```

Or invoke individual dataset groups directly:

```bash
python3 run_padong_benchmarks.py --tasks damped_oscillator dt_irrelevant HalfCheetah-v5 Hopper-v5 Reacher-v5 Walker2d-v5 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:0
python3 run_padong_benchmarks.py --tasks PhysioNet2012-mortality PhysioNet2012-imputation PhysioNet2012-dense --data-root data/physionet2012 --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:0
python3 run_padong_benchmarks.py --tasks ETH_UCY_JAAD-position ETH_UCY_JAAD-motion --data-root data/eth_ucy_jaad.npz --precision bf16 --laplacian-weight 1e-4 --strict-real-data --device cuda:0
```

### 3. Standalone RQ4 GPU Profiling & Manual Table/Figure Export

```bash
python3 run_padong_benchmarks.py --profile-only --precision bf16 --device cuda:0
python3 export_padong_tables.py --results-dir results_padong --precision bf16
python3 plot_padong_figures.py --results-dir results_padong --precision bf16 --formats pdf png
```

### Generated Output Artifacts

Running the benchmark and export scripts populates `./results_padong` with:

* `master_benchmark_summary_<precision>.json`: Aggregated 10-seed Mean ± SD, paired differences, 95% bootstrap CIs, two-sided bootstrap $p$-values, seed win counts, and RQ3 $\Delta t$-intervention results.
* `rq4_scaling_<precision>.json`: GPU latency (`ms`), transition throughput (`10^6 transitions/s`), and peak VRAM (`MiB`) across sequence lengths and batch sizes.
* `padong_tables_<precision>.tex`: Ready-to-include LaTeX `booktabs` tables (`\begin{table*}`).
* `figures/fig_padong_rq*.{pdf,png}`: Publication-ready accuracy comparison, timing-intervention, and GPU scaling figures.

## Citation

If you find Padong useful in your research, please cite the software archive and PyPI distribution:

```bibtex
@software{yu2026padong_code,
  author    = {Yu, Byunggu},
  title     = {Padong: Continuous-Time Sequence Modeling via Damped Wave Interference and Associative Integration},
  year      = {2026},
  version   = {0.1.1},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24968225},
  url       = {https://doi.org/10.5281/zenodo.24968225}
}

@software{yu2026padong_pypi,
  author    = {Yu, Byunggu},
  title     = {padong: PyPI Distribution of Continuous-Time Sequence Modeling via Damped Wave Interference},
  year      = {2026},
  publisher = {Python Package Index (PyPI)},
  version   = {0.1.1},
  url       = {https://pypi.org/project/padong/}
}
```

## License

This project is released under the [MIT License](https://github.com/yumakemore/Padong/blob/main/LICENSE).
