# AUTO-GENERATED from root module by sync_package.py — do not edit directly.
import math
import torch
import torch.nn as nn
from .layer import PadongLayer


class PadongModel(nn.Module):
    """Multi-layer Padong continuous-time sequence architecture."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        d_model: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        wave_expansion: int = 2,
        gamma_min: float = 1e-4,
        omega_init_max: float = 2.0 * math.pi,
        dropout: float = 0.0,
        causal: bool = True,
        pool: str = "none",
        use_parallel_scan: bool = True, linear_scan: bool = False, chunk_size: int = 1024,
    ):
        super().__init__()
        self.pool = pool
        self.in_proj = nn.Linear(in_features, d_model)
        self.layers = nn.ModuleList(
            [
                PadongLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    wave_expansion=wave_expansion,
                    gamma_min=gamma_min,
                    omega_init_max=omega_init_max,
                    dropout=dropout,
                    causal=causal,
                    use_parallel_scan=use_parallel_scan, linear_scan=linear_scan, chunk_size=chunk_size,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_features)

    def laplacian_penalty(self) -> torch.Tensor:
        return sum(layer.laplacian_penalty() for layer in self.layers) / len(self.layers)

    def forward(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        tau: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.in_proj(x)
        for layer in self.layers:
            h = layer(h, dt, tau=tau, reset_mask=reset_mask)
        h = self.norm_out(h)
        if self.pool == "last":
            h = h[:, -1, :]
        elif self.pool == "mean":
            h = h.mean(dim=1)
        return self.head(h)
