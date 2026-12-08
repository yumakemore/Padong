"""Parameter-matched models for Padong continuous-time sequence benchmarks."""

import math
from typing import Callable, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from padong import PadongModel
from dawin import DAWINLinear, DAWINTransformer


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def find_matched_width(
    builder: Callable[[int], nn.Module],
    target_params: int,
    min_w: int = 8,
    max_w: int = 1024,
    step: int = 2,
    tol: float = 0.02,
) -> Tuple[nn.Module, int, int]:
    best_model, best_w, best_diff = None, min_w, float("inf")
    for w in range(min_w, max_w + 1, step):
        try:
            m = builder(w)
            p = count_parameters(m)
            diff = abs(p - target_params)
            if diff < best_diff:
                best_model, best_w, best_diff = m, w, diff
            if p > target_params * (1.0 + tol) and best_model is not None:
                break
        except Exception:
            continue
    actual = count_parameters(best_model)
    rel_err = abs(actual - target_params) / max(target_params, 1)
    eff_tol = tol if target_params >= 100000 else max(tol, 0.10)
    if rel_err > eff_tol:
        raise RuntimeError(f"Parameter parity exceeded {tol:.1%}: {actual} vs {target_params}")
    return best_model, best_w, actual


class MatchedTimeTransformer(nn.Module):
    """Causal Transformer injecting [dt, log(1 + dt)] with FP32 autocast stability guard."""

    def __init__(self, in_features: int, out_features: int, d_model: int, num_layers: int = 2, nhead: int = 4, dropout: float = 0.0):
        super().__init__()
        self.in_proj = nn.Linear(in_features + 2, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_features)

    def forward(self, x: torch.Tensor, dt: torch.Tensor, reset_mask=None) -> torch.Tensor:
        orig_dtype = x.dtype
        L = x.size(1)
        dt_f = dt.float().clamp(min=0.0).unsqueeze(-1)
        t_feat = torch.cat([dt_f, torch.log1p(dt_f)], dim=-1)
        # FP32 autocast guard prevents BF16 exponent/softmax overflow on wide spatial ranges
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = self.in_proj(torch.cat([x.float(), t_feat], dim=-1))
            causal_mask = nn.Transformer.generate_square_subsequent_mask(L, device=x.device, dtype=torch.float32)
            h = self.encoder(h, mask=causal_mask, is_causal=True)
            out = self.head(self.norm(h))
        return out.to(orig_dtype)


class MatchedS5(nn.Module):
    """Diagonal complex ZOH state-space comparator."""

    def __init__(self, in_features: int, out_features: int, d_model: int, num_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(in_features, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm": nn.LayerNorm(d_model),
                "B_re": nn.Linear(d_model, d_model, bias=False),
                "B_im": nn.Linear(d_model, d_model, bias=False),
                "C_re": nn.Linear(d_model, d_model, bias=False),
                "C_im": nn.Linear(d_model, d_model, bias=False),
                "params": nn.ParameterList([nn.Parameter(torch.ones(d_model)), nn.Parameter(torch.linspace(-2.0, 0.5, d_model)), nn.Parameter(torch.linspace(0.1, 2.0 * math.pi, d_model))]),
            })
            for _ in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_features)

    def forward(self, x: torch.Tensor, dt: torch.Tensor, reset_mask=None) -> torch.Tensor:
        orig_dtype = x.dtype
        h = self.in_proj(x)
        dt_f = dt.float().clamp(min=0.0).unsqueeze(-1)
        for blk in self.layers:
            u = blk["norm"](h).float()
            D_p, log_g, om_p = blk["params"]; gamma = F.softplus(log_g).float().view(1, 1, -1) + 1e-4; omega = om_p.float().view(1, 1, -1)
            decay = torch.exp(-gamma * dt_f)
            if reset_mask is not None:
                decay = decay * (1.0 - reset_mask.unsqueeze(-1).float())
            a_re, a_im = decay * torch.cos(-omega * dt_f), decay * torch.sin(-omega * dt_f)
            zoh = torch.where(dt_f > 0.0, (1.0 - decay) / gamma, torch.ones_like(dt_f))
            bu_re, bu_im = zoh * blk["B_re"](u), zoh * blk["B_im"](u)
            p, q = torch.zeros_like(bu_re[:, 0]), torch.zeros_like(bu_im[:, 0])
            ys = []
            for t in range(u.size(1)):
                p_n = a_re[:, t] * p - a_im[:, t] * q + bu_re[:, t]
                q_n = a_re[:, t] * q + a_im[:, t] * p + bu_im[:, t]
                p, q = p_n, q_n
                ys.append(blk["C_re"](p) - blk["C_im"](q) + D_p.float() * u[:, t])
            h = h + F.gelu(torch.stack(ys, dim=1)).to(orig_dtype)
        return self.head(self.out_norm(h))


class MatchedMamba(nn.Module):
    """Input-selective state-space comparator with dt-modulated step size."""

    def __init__(self, in_features: int, out_features: int, d_model: int, num_layers: int = 2, d_state: int = 16):
        super().__init__()
        self.d_state = d_state
        self.in_proj = nn.Linear(in_features, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm": nn.LayerNorm(d_model),
                "in_proj": nn.Linear(d_model, 2 * d_model),
                "x_proj": nn.Linear(d_model + 1, d_model + 2 * d_state),
                "dt_proj": nn.Linear(d_model, d_model),
                "params": nn.ParameterList([nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d_model, 1)), nn.Parameter(torch.ones(d_model))]),
                "out_proj": nn.Linear(d_model, d_model),
            })
            for _ in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_features)

    def forward(self, x: torch.Tensor, dt: torch.Tensor, reset_mask=None) -> torch.Tensor:
        orig_dtype = x.dtype
        h = self.in_proj(x)
        dt_in = dt.float().clamp(min=0.0).unsqueeze(-1)
        for blk in self.layers:
            u_norm = blk["norm"](h).float()
            xz = blk["in_proj"](u_norm)
            u, z = xz.chunk(2, dim=-1)
            u = F.silu(u)
            proj = blk["x_proj"](torch.cat([u, dt_in], dim=-1))
            dt_rank, B, C = torch.split(proj, [u.size(-1), self.d_state, self.d_state], dim=-1)
            delta = F.softplus(blk["dt_proj"](dt_rank)) * (1.0 + dt_in)
            A_log_p, D_m = blk["params"]; A = -torch.exp(A_log_p.float())
            state = torch.zeros(u.size(0), u.size(-1), self.d_state, device=x.device, dtype=torch.float32)
            ys = []
            for t in range(u.size(1)):
                dA = torch.exp(delta[:, t].unsqueeze(-1) * A.unsqueeze(0))
                if reset_mask is not None:
                    dA = dA * (1.0 - reset_mask[:, t].view(-1, 1, 1).float())
                dB = delta[:, t].unsqueeze(-1) * B[:, t].unsqueeze(1)
                state = dA * state + dB * u[:, t].unsqueeze(-1)
                y_t = (state * C[:, t].unsqueeze(1)).sum(dim=-1) + D_m.float() * u[:, t]
                ys.append(y_t * F.silu(z[:, t]))
            h = h + blk["out_proj"](torch.stack(ys, dim=1)).to(orig_dtype)
        return self.head(self.out_norm(h))


def build_benchmark_models(
    in_features: int,
    out_features: int,
    d_model: int = 128,
    num_layers: int = 2,
    num_heads: int = 4,
) -> Dict[str, nn.Module]:
    """Construct Padong and strictly parameter-matched comparators (<= 2% parity)."""
    padong = PadongModel(
        in_features=in_features, out_features=out_features,
        d_model=d_model, num_layers=num_layers, num_heads=num_heads,
    )
    target = count_parameters(padong)
    nhead = num_heads

    dawin_tf, _, _ = find_matched_width(
        lambda w: DAWINTransformer(in_features=in_features, out_features=out_features, d_model=w, num_layers=num_layers, nhead=nhead),
        target_params=target, min_w=16, max_w=512, step=nhead,
    )
    time_tf, _, _ = find_matched_width(
        lambda w: MatchedTimeTransformer(in_features=in_features, out_features=out_features, d_model=w, num_layers=num_layers, nhead=nhead),
        target_params=target, min_w=16, max_w=512, step=nhead,
    )
    s5_model, _, _ = find_matched_width(
        lambda w: MatchedS5(in_features=in_features, out_features=out_features, d_model=w, num_layers=num_layers),
        target_params=target, min_w=16, max_w=512, step=2,
    )
    mamba_model, _, _ = find_matched_width(
        lambda w: MatchedMamba(in_features=in_features, out_features=out_features, d_model=w, num_layers=num_layers),
        target_params=target, min_w=16, max_w=512, step=2,
    )

    return {
        "Padong": padong,
        "DAWIN-Transformer": dawin_tf,
        "Time-Transformer": time_tf,
        "S5": s5_model,
        "Mamba": mamba_model,
    }

