# AUTO-GENERATED from root module by sync_package.py — do not edit directly.
import math
import torch
import torch.nn as nn
from dawin import DAWINLinear
from .interference import PadongInterference


class PadongLayer(nn.Module):
    """Pre-Norm continuous-time Padong block layer."""

    def __init__(self, d_model: int, num_heads: int = 4, wave_expansion: int = 2,
                 gamma_min: float = 1e-4, omega_init_max: float = 2.0 * math.pi,
                 dropout: float = 0.0, causal: bool = True,
                 use_parallel_scan: bool = True, linear_scan: bool = False,
                 chunk_size: int = 1024):
        super().__init__()
        self.wave_units = d_model * wave_expansion
        self.norm1 = nn.LayerNorm(d_model)
        self.interference = PadongInterference(
            d_model=d_model, num_heads=num_heads, gamma_min=gamma_min,
            omega_init_max=omega_init_max, dropout=dropout, causal=causal,
            use_parallel_scan=use_parallel_scan, linear_scan=linear_scan,
            chunk_size=chunk_size,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.wave_scan = DAWINLinear(
            in_features=d_model, out_features=self.wave_units, mode="quad",
            gamma_min=gamma_min, omega_init_max=omega_init_max,
            use_parallel_scan=use_parallel_scan,
        )
        self.wave_out = nn.Linear(2 * self.wave_units, d_model)
        self.dropout = nn.Dropout(dropout)

    def laplacian_penalty(self) -> torch.Tensor:
        return self.interference.laplacian_penalty() + self.wave_scan.laplacian_penalty()

    def forward(self, x: torch.Tensor, dt: torch.Tensor, tau: torch.Tensor | None = None, reset_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = x + self.dropout(self.interference(self.norm1(x), dt, tau=tau, reset_mask=reset_mask))
        w = self.wave_scan(self.norm2(h), dt, reset_mask=reset_mask)
        return h + self.dropout(self.wave_out(w))
