# Padong

**Padong: Continuous-Time Sequence Modeling via Damped Wave Interference and Associative Integration**

[![PyPI version](https://img.shields.io/pypi/v/padong.svg)](https://pypi.org/project/padong/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24968225.svg)](https://doi.org/10.5281/zenodo.24968225)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Padong** (from the Korean word for wave propagation and interference, *파동*) is a continuous-time sequence architecture built on [DAWIN](https://github.com/yumakemore/DAWIN) (`arXiv:2611.30025`). Each **Padong** layer fuses two closed-form continuous-time operators inside a Pre-Norm residual block:

1. **Non-Local Damped Wave Interference (`PadongInterference`):** Projects events into complex wave states via `DAWINLinear`, computes pairwise phase-resonant interference modulated by the damper evolution operator **D<sub>h</sub>(Δτ<sub>ij</sub>) = exp(−(γ<sub>h</sub> + iω<sub>h</sub>)Δτ<sub>ij</sub>)** across elapsed timestamps **τ<sub>i</sub> − τ<sub>j</sub>**, and transports attended values forward in closed form without ODE solvers.
2. **Local Associative Wave Integration (`DAWINLinear`):** Propagates high-frequency quadrature states across irregular intervals **Δt<sub>i</sub>** in ***O*(log *L*)** parallel depth with uniform BIBO stability (**γ<sub>m</sub> > 0**).

## Quickstart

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

## Theoretical Verification

```bash
python3 verify_padong_theory.py
```

Verifies strict continuous-time causality, **Theorem 1** (Exact RoPE Equivalence at $`\gamma_h \to 0^+`$ on a uniform grid $`\tau_i = i`$), and **Theorem 3** (Uniform BIBO Stability under $`\|\mathbf{x}_i\| = 10^6`$).
