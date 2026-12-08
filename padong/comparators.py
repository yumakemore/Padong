import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from padong_models import PadongModel


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, L, Dh]
        L, Dh = x.shape[-2], x.shape[-1]
        t = torch.arange(L, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]
        x1, x2 = x[..., : Dh // 2], x[..., Dh // 2 :]
        rot = torch.cat([-x2, x1], dim=-1)
        return (x * cos + rot * sin).to(x.dtype)


class RoPEAttentionBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1, ffn_mult: float = 4.0):
        super().__init__()
        self.h = num_heads
        self.dh = d_model // num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.rope = RotaryPositionalEmbedding(self.dh)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, int(round(ffn_mult * d_model))),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(round(ffn_mult * d_model)), d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = self.rope(qkv[0]), self.rope(qkv[1]), qkv[2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        if causal:
            mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), 1)
            scores = scores.masked_fill(mask, float("-inf"))
        out = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, L, D)
        x = x + self.drop(self.proj(out))
        return x + self.ffn(self.norm2(x))


class MatchedRoPETransformer(nn.Module):
    """Discrete RoPE-Transformer with concatenated delta-t (Theorem 1 baseline)."""
    def __init__(self, in_features: int, out_features: int, d_model: int = 64,
                 num_layers: int = 2, num_heads: int = 4, dropout: float = 0.1,
                 pool: str = "none", causal: bool = True, ffn_mult: float = 4.0):
        super().__init__()
        self.pool, self.causal = pool, causal
        self.in_proj = nn.Linear(in_features + 1, d_model)
        self.blocks = nn.ModuleList(
            [RoPEAttentionBlock(d_model, num_heads, dropout, ffn_mult=ffn_mult) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_features)

    def forward(self, x: torch.Tensor, dt: torch.Tensor, reset_mask=None) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h = self.in_proj(torch.cat([x.float(), dt.float().unsqueeze(-1)], dim=-1))
            for blk in self.blocks:
                h = blk(h, causal=self.causal)
            h = self.norm(h)
            if self.pool == "last":
                h = h[:, -1]
            elif self.pool == "mean":
                h = h.mean(dim=1)
            return self.head(h)


class ContinuousTimeAttentionBlock(nn.Module):
    """Continuous-time kernel attention baseline (ContiFormer / mTAND style)."""
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1, ffn_mult: float = 4.0):
        super().__init__()
        self.h = num_heads
        self.dh = d_model // num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, num_heads * 2),
            nn.SiLU(),
            nn.Linear(num_heads * 2, num_heads),
        )
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, int(round(ffn_mult * d_model))),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(round(ffn_mult * d_model)), d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, tau: torch.Tensor, causal: bool = True) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dtau = (tau.unsqueeze(-1) - tau.unsqueeze(-2)).clamp_min(0.0).unsqueeze(-1)
        tbias = self.time_mlp(torch.log1p(dtau)).permute(0, 3, 1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh) + tbias
        if causal:
            mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), 1)
            scores = scores.masked_fill(mask, float("-inf"))
        out = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, L, D)
        x = x + self.drop(self.proj(out))
        return x + self.ffn(self.norm2(x))


class MatchedContiFormer(nn.Module):
    """Continuous-time attention comparator (ContiFormer / mTAND)."""
    def __init__(self, in_features: int, out_features: int, d_model: int = 64,
                 num_layers: int = 2, num_heads: int = 4, dropout: float = 0.1,
                 pool: str = "none", causal: bool = True, ffn_mult: float = 4.0):
        super().__init__()
        self.pool, self.causal = pool, causal
        self.in_proj = nn.Linear(in_features, d_model)
        self.blocks = nn.ModuleList(
            [ContinuousTimeAttentionBlock(d_model, num_heads, dropout, ffn_mult=ffn_mult) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_features)

    def forward(self, x: torch.Tensor, dt: torch.Tensor, reset_mask=None) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            tau = torch.cumsum(dt.float(), dim=1) - dt.float()[:, :1]
            h = self.in_proj(x.float())
            for blk in self.blocks:
                h = blk(h, tau, causal=self.causal)
            h = self.norm(h)
            if self.pool == "last":
                h = h[:, -1]
            elif self.pool == "mean":
                h = h.mean(dim=1)
            return self.head(h)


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


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def find_matched_width(builder_fn, target_params: int, num_heads: int = 4,
                       min_d: int = 16, max_d: int = 512):
    best_cfg, best_err = (min_d, 4.0), float("inf")
    for d in range(min_d, max_d + 1, 2 * num_heads):
        for mult in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
            try:
                m = builder_fn(d, mult)
            except TypeError:
                m = builder_fn(d)
            err = abs(count_params(m) - target_params)
            if err < best_err:
                best_cfg, best_err = (d, mult), err
    return best_cfg
