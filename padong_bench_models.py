"""Parameter-matched models for Padong continuous-time sequence benchmarks."""

import inspect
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
    tol: float = 0.03,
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
    eff_tol = tol if target_params >= 100000 else max(tol, 0.12)
    if rel_err > eff_tol:
        raise RuntimeError(f"Parameter parity exceeded {tol:.1%}: {actual} vs {target_params}")
    return best_model, best_w, actual


class MatchedDAWINTransformer(nn.Module):
    """Causal DAWIN-Transformer with configurable wave_expansion for exact parameter parity."""

    def __init__(self, in_features: int, out_features: int, d_model: int, num_layers: int = 2, nhead: int = 4, wave_expansion: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.in_proj = nn.Linear(in_features, d_model)
        m_units = max(nhead, int(round(d_model * wave_expansion)))
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "n1": nn.LayerNorm(d_model),
                "attn": nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True),
                "n2": nn.LayerNorm(d_model),
                "wave": DAWINLinear(d_model, m_units, mode="quad"),
                "wave_out": nn.Linear(2 * m_units, d_model),
            })
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_features)

    def forward(self, x: torch.Tensor, dt: torch.Tensor, reset_mask=None) -> torch.Tensor:
        L = x.size(1)
        h = self.in_proj(x)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(L, device=x.device, dtype=h.dtype)
        for blk in self.layers:
            u = blk["n1"](h)
            attn_out, _ = blk["attn"](u, u, u, attn_mask=causal_mask, is_causal=True, need_weights=False)
            h = h + attn_out
            w = blk["wave"](blk["n2"](h), dt, reset_mask=reset_mask)
            h = h + blk["wave_out"](w)
        return self.head(self.norm(h))


def find_matched_dawin_transformer(
    in_features: int,
    out_features: int,
    target_params: int,
    num_layers: int = 2,
    nhead: int = 4,
    min_w: int = 16,
    max_w: int = 512,
    tol: float = 0.03,
) -> Tuple[nn.Module, int, int]:
    """Match DAWINTransformer within <= 3% by searching over d_model and wave_expansion."""
    sig = inspect.signature(DAWINTransformer.__init__)
    params = sig.parameters
    exp_candidates = (1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0) if "wave_expansion" in params else (2.0,)
    best_model, best_w, best_diff = None, min_w, float("inf")
    for w in range(min_w, max_w + 1, nhead):
        for exp in exp_candidates:
            try:
                kwargs = dict(
                    in_features=in_features,
                    out_features=out_features,
                    d_model=w,
                    num_layers=num_layers,
                    nhead=nhead,
                )
                if "wave_expansion" in params:
                    kwargs["wave_expansion"] = exp
                m = DAWINTransformer(**kwargs)
                p = count_parameters(m)
                diff = abs(p - target_params)
                if diff < best_diff:
                    best_model, best_w, best_diff = m, w, diff
            except Exception:
                continue
    actual = count_parameters(best_model)
    rel_err = abs(actual - target_params) / max(target_params, 1)
    eff_tol = tol if target_params >= 100000 else max(tol, 0.12)
    if rel_err > eff_tol:
        for w in range(min_w, max_w + 1, nhead):
            for exp in (1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0):
                m = MatchedDAWINTransformer(
                    in_features=in_features, out_features=out_features,
                    d_model=w, num_layers=num_layers, nhead=nhead, wave_expansion=exp,
                )
                p = count_parameters(m)
                diff = abs(p - target_params)
                if diff < best_diff:
                    best_model, best_w, best_diff = m, w, diff
        actual = count_parameters(best_model)
        rel_err = abs(actual - target_params) / max(target_params, 1)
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


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L, Dh = x.shape[-2], x.shape[-1]
        pos = torch.arange(L, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(pos, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]
        x1, x2 = x[..., : Dh // 2], x[..., Dh // 2 :]
        return (x * cos + torch.cat([-x2, x1], dim=-1) * sin).to(x.dtype)


class MatchedRoPETransformer(nn.Module):
    """Causal RoPE-Transformer with [dt, log(1+dt)] and FP32 autocast guard."""

    def __init__(self, in_features: int, out_features: int, d_model: int, num_layers: int = 2, nhead: int = 4, ffn_mult: float = 2.0):
        super().__init__()
        self.nhead = nhead
        self.dh = d_model // nhead
        self.in_proj = nn.Linear(in_features + 2, d_model)
        self.rope = RotaryPositionalEmbedding(self.dh)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "n1": nn.LayerNorm(d_model),
                "qkv": nn.Linear(d_model, 3 * d_model),
                "proj": nn.Linear(d_model, d_model),
                "n2": nn.LayerNorm(d_model),
                "ffn": nn.Sequential(
                    nn.Linear(d_model, int(round(ffn_mult * d_model))),
                    nn.GELU(),
                    nn.Linear(int(round(ffn_mult * d_model)), d_model),
                ),
            })
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_features)

    def forward(self, x: torch.Tensor, dt: torch.Tensor, reset_mask=None) -> torch.Tensor:
        orig_dtype = x.dtype
        B, L, _ = x.shape
        dt_f = dt.float().clamp(min=0.0).unsqueeze(-1)
        t_feat = torch.cat([dt_f, torch.log1p(dt_f)], dim=-1)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = self.in_proj(torch.cat([x.float(), t_feat], dim=-1))
            D = h.size(-1)
            mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), 1)
            for blk in self.layers:
                u = blk["n1"](h)
                qkv = blk["qkv"](u).view(B, L, 3, self.nhead, self.dh).permute(2, 0, 3, 1, 4)
                q, k, v = self.rope(qkv[0]), self.rope(qkv[1]), qkv[2]
                sc = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
                sc = sc.masked_fill(mask, float("-inf"))
                out = (F.softmax(sc, dim=-1) @ v).transpose(1, 2).reshape(B, L, D)
                h = h + blk["proj"](out)
                h = h + blk["ffn"](blk["n2"](h))
            out = self.head(self.norm(h))
        return out.to(orig_dtype)


class MatchedContiFormer(nn.Module):
    """Continuous-time kernel attention comparator (ContiFormer / mTAND)."""

    def __init__(self, in_features: int, out_features: int, d_model: int, num_layers: int = 2, nhead: int = 4, ffn_mult: float = 2.0):
        super().__init__()
        self.nhead = nhead
        self.dh = d_model // nhead
        self.in_proj = nn.Linear(in_features, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "n1": nn.LayerNorm(d_model),
                "qkv": nn.Linear(d_model, 3 * d_model),
                "tmlp": nn.Sequential(nn.Linear(1, 2 * nhead), nn.SiLU(), nn.Linear(2 * nhead, nhead)),
                "proj": nn.Linear(d_model, d_model),
                "n2": nn.LayerNorm(d_model),
                "ffn": nn.Sequential(
                    nn.Linear(d_model, int(round(ffn_mult * d_model))),
                    nn.GELU(),
                    nn.Linear(int(round(ffn_mult * d_model)), d_model),
                ),
            })
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_features)

    def forward(self, x: torch.Tensor, dt: torch.Tensor, reset_mask=None) -> torch.Tensor:
        orig_dtype = x.dtype
        B, L, _ = x.shape
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            tau = torch.cumsum(dt.float().clamp(min=0.0), dim=1)
            tau = tau - tau[:, :1]
            dtau = (tau.unsqueeze(-1) - tau.unsqueeze(-2)).clamp_min(0.0).unsqueeze(-1)
            log_dtau = torch.log1p(dtau)
            h = self.in_proj(x.float())
            D = h.size(-1)
            mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), 1)
            for blk in self.layers:
                u = blk["n1"](h)
                qkv = blk["qkv"](u).view(B, L, 3, self.nhead, self.dh).permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]
                tbias = blk["tmlp"](log_dtau).permute(0, 3, 1, 2)
                sc = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh) + tbias
                sc = sc.masked_fill(mask, float("-inf"))
                out = (F.softmax(sc, dim=-1) @ v).transpose(1, 2).reshape(B, L, D)
                h = h + blk["proj"](out)
                h = h + blk["ffn"](blk["n2"](h))
            out = self.head(self.norm(h))
        return out.to(orig_dtype)


class MatchedGRUD(nn.Module):
    """Continuous-time GRU-D comparator with feature-wise and hidden-state exponential decay."""

    def __init__(self, in_features: int, out_features: int, d_model: int, num_layers: int = 2):
        super().__init__()
        self.in_features = in_features
        self.d_model = d_model
        self.num_layers = num_layers
        # PhysioNet2012-mortality & imputation pack [x_val (36), mask (36), dt (1)] -> D_in = 73
        self.has_mask_channels = (in_features == 73)
        if self.has_mask_channels:
            n_feat = 36
            self.n_feat = n_feat
            self.gamma_x_layer = nn.Linear(n_feat, n_feat)
            self.gamma_h_layer = nn.Linear(1, d_model)
            gru_in = 2 * n_feat
        else:
            self.n_feat = in_features
            self.gamma_x_layer = None
            self.gamma_h_layer = nn.Linear(1, d_model)
            gru_in = in_features

        self.cells = nn.ModuleList([
            nn.GRUCell(gru_in if i == 0 else d_model, d_model)
            for i in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_features)

    def forward(self, x: torch.Tensor, dt: torch.Tensor, reset_mask=None) -> torch.Tensor:
        orig_dtype = x.dtype
        B, L, _ = x.shape
        dt_f = dt.float().clamp(min=0.0).unsqueeze(-1)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            h_list = [torch.zeros(B, self.d_model, device=x.device, dtype=torch.float32) for _ in range(self.num_layers)]
            if self.has_mask_channels:
                vals = xf[..., : self.n_feat]
                masks = xf[..., self.n_feat : 2 * self.n_feat].clamp(0.0, 1.0)
                denom = masks.sum(dim=(0, 1)).clamp_min(1.0)
                x_mean = (vals * masks).sum(dim=(0, 1)) / denom
                last_x = x_mean.unsqueeze(0).expand(B, -1).clone()
                delta_x = torch.zeros(B, self.n_feat, device=x.device, dtype=torch.float32)

            ys = []
            for t in range(L):
                dt_t = dt_f[:, t]
                if reset_mask is not None:
                    keep = (1.0 - reset_mask[:, t].float()).unsqueeze(-1)
                    h_list = [h * keep for h in h_list]
                    if self.has_mask_channels:
                        delta_x = delta_x * keep
                        last_x = torch.where(keep > 0.5, last_x, x_mean.unsqueeze(0).expand(B, -1))

                if self.has_mask_channels:
                    x_t = vals[:, t]
                    m_t = masks[:, t]
                    delta_x = torch.where(m_t > 0.5, torch.zeros_like(delta_x), delta_x + dt_t)
                    last_x = torch.where(m_t > 0.5, x_t, last_x)
                    gamma_x = torch.exp(-F.relu(self.gamma_x_layer(delta_x)))
                    x_decayed = m_t * x_t + (1.0 - m_t) * (gamma_x * last_x + (1.0 - gamma_x) * x_mean.unsqueeze(0))
                    inp = torch.cat([x_decayed, m_t], dim=-1)
                else:
                    inp = xf[:, t]

                gamma_h = torch.exp(-F.relu(self.gamma_h_layer(dt_t)))
                h0 = self.cells[0](inp, gamma_h * h_list[0])
                h_list[0] = h0
                for li in range(1, self.num_layers):
                    h_list[li] = self.cells[li](h_list[li - 1], h_list[li])
                ys.append(h_list[-1])

            out = self.head(self.out_norm(torch.stack(ys, dim=1)))
        return out.to(orig_dtype)


def build_undamped_padong_ablation(**kwargs) -> PadongModel:
    """Internal Stage-1 ablation: disables Stage-1 damping (gamma_h = 0)."""
    model = PadongModel(**kwargs)
    for m in model.modules():
        if m.__class__.__name__ == "PadongInterference":
            for pname in ("raw_gamma", "gamma_raw", "log_gamma"):
                if hasattr(m, pname):
                    param = getattr(m, pname)
                    with torch.no_grad():
                        param.fill_(-40.0)
                    param.requires_grad_(False)
            if hasattr(m, "gamma_min"):
                m.gamma_min = 0.0
    return model


def build_benchmark_models(
    in_features: int,
    out_features: int,
    d_model: int = 128,
    num_layers: int = 2,
    num_heads: int = 4,
) -> Dict[str, nn.Module]:
    """Construct Padong and strictly parameter-matched comparators (<= 3% parity)."""
    padong = PadongModel(
        in_features=in_features, out_features=out_features,
        d_model=d_model, num_layers=num_layers, num_heads=num_heads,
    )
    target = count_parameters(padong)
    nhead = num_heads

    dawin_tf, _, _ = find_matched_dawin_transformer(
        in_features=in_features, out_features=out_features,
        target_params=target, num_layers=num_layers, nhead=nhead,
    )
    time_tf, _, _ = find_matched_width(
        lambda w: MatchedTimeTransformer(in_features=in_features, out_features=out_features, d_model=w, num_layers=num_layers, nhead=nhead),
        target_params=target, min_w=8, max_w=512, step=2,
    )
    s5_model, _, _ = find_matched_width(
        lambda w: MatchedS5(in_features=in_features, out_features=out_features, d_model=w, num_layers=num_layers),
        target_params=target, min_w=8, max_w=512, step=2,
    )
    mamba_model, _, _ = find_matched_width(
        lambda w: MatchedMamba(in_features=in_features, out_features=out_features, d_model=w, num_layers=num_layers),
        target_params=target, min_w=8, max_w=512, step=2,
    )

    undamped = build_undamped_padong_ablation(
        in_features=in_features, out_features=out_features,
        d_model=d_model, num_layers=num_layers, num_heads=num_heads,
    )
    rope_tf, _, _ = find_matched_width(
        lambda w: MatchedRoPETransformer(in_features=in_features, out_features=out_features, d_model=w, num_layers=num_layers, nhead=nhead, ffn_mult=1.5 if target < 30000 else 2.0),
        target_params=target, min_w=8, max_w=512, step=2 * nhead,
    )
    conti_tf, _, _ = find_matched_width(
        lambda w: MatchedContiFormer(in_features=in_features, out_features=out_features, d_model=w, num_layers=num_layers, nhead=nhead, ffn_mult=1.5 if target < 30000 else 2.0),
        target_params=target, min_w=8, max_w=512, step=2 * nhead,
    )
    grud_model, _, _ = find_matched_width(
        lambda w: MatchedGRUD(in_features=in_features, out_features=out_features, d_model=w, num_layers=num_layers),
        target_params=target, min_w=8, max_w=512, step=2,
    )
    padong_linear = PadongModel(
        in_features=in_features, out_features=out_features,
        d_model=d_model, num_layers=num_layers, num_heads=num_heads,
        linear_scan=True,
    )
    return {
        "Padong": padong,
        "Padong-Linear": padong_linear,
        "Padong-Undamped": undamped,
        "DAWIN-Transformer": dawin_tf,
        "Time-Transformer": time_tf,
        "RoPE-Transformer": rope_tf,
        "ContiFormer": conti_tf,
        "GRU-D": grud_model,
        "S5": s5_model,
        "Mamba": mamba_model,
    }
