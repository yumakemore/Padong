# Padong

**Padong: Continuous-Time Sequence Modeling via Damped Wave Interference and Associative Integration**

[![PyPI version](https://shields.io)](https://pypi.org)
[![License: MIT](https://shields.io)](LICENSE)

**Padong** (from the Korean word for wave propagation and interference, *파동*) is a continuous-time sequence architecture built on [DAWIN](https://github.com/yumakemore/DAWIN) (`arXiv:2611.30025`). Each **Padong** layer fuses two closed-form continuous-time operators inside a Pre-Norm residual block:

1. **Non-Local Damped Wave Interference (`PadongInterference`):** Projects events into complex wave states via `DAWINLinear`, computes pairwise phase-resonant interference \(\operatorname{Re}\langle \boldsymbol{\psi}_i^{(Q)}, \mathcal{D}_h(\tau_i - \tau_j)\boldsymbol{\psi}_j^{(K)}\rangle\) modulated by the damper operator \(\mathcal{D}_h(\Delta\tau_{ij}) = \exp(-(\gamma_h + i\omega_h)\Delta\tau_{ij})\), and transports attended values forward across \(\tau_i - \tau_j\) in closed form without ODE solvers.
2. **Local Associative Wave Integration (`DAWINLinear`):** Propagates high-frequency quadrature states across irregular intervals \(\Delta t_i\) in \(O(\log L)\) parallel depth with uniform BIBO stability (\(\gamma_m > 0\)).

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

Verifies:
* **Strict Continuous-Time Causality** across arbitrary future timestamp/input perturbations.
* **Theorem 1 (Exact RoPE Equivalence):** At $\gamma_h \to 0^+$ on a uniform grid ($\tau_i = i$), Padong wave interference reduces identically to Rotary Position Embeddings (RoPE).
* **Theorem 3 (Uniform BIBO Stability):** Guaranteed bounded outputs and finite gradients under extreme spatial outliers ($\|\mathbf{x}_i\| = 10^6$).
