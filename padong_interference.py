import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dawin import DAWINLinear


class PadongInterference(nn.Module):
    """Non-local continuous-time damped wave interference and value transport."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        gamma_min: float = 1e-4,
        omega_init_max: float = 2.0 * math.pi,
        dropout: float = 0.0,
        causal: bool = True,
        use_parallel_scan: bool = True,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must divide num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.gamma_min = gamma_min
        self.causal = causal

        kw = dict(gamma_min=gamma_min, omega_init_max=omega_init_max, use_parallel_scan=use_parallel_scan)
        self.q_wave = DAWINLinear(d_model, d_model, mode="quad", **kw)
        self.k_wave = DAWINLinear(d_model, d_model, mode="quad", **kw)
        self.v_wave = DAWINLinear(d_model, d_model, mode="quad", **kw)

        self.raw_gamma = nn.Parameter(torch.linspace(-6.0, 0.5, num_heads))
        self.omega = nn.Parameter(torch.linspace(0.1, omega_init_max, num_heads))
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def laplacian_penalty(self) -> torch.Tensor:
        gamma = (F.softplus(self.raw_gamma) + self.gamma_min).float()
        head_pen = (self.omega.float().pow(2) + gamma.pow(2)).pow(2).mean()
        return (
            head_pen
            + self.q_wave.laplacian_penalty()
            + self.k_wave.laplacian_penalty()
            + self.v_wave.laplacian_penalty()
        )

    @staticmethod
    def _dt_to_tau(dt: torch.Tensor) -> torch.Tensor:
        if dt.dim() == 3:
            dt = dt.squeeze(-1)
        dt_clean = dt.float().clamp(min=0.0)
        return torch.cumsum(dt_clean, dim=1) - dt_clean[:, :1]

    def _split_heads(self, quad: torch.Tensor):
        B, L, _ = quad.shape
        H, d_h = self.num_heads, self.head_dim
        re = quad[..., : self.d_model].view(B, L, H, d_h).permute(0, 2, 1, 3)
        im = quad[..., self.d_model :].view(B, L, H, d_h).permute(0, 2, 1, 3)
        return re, im

    def forward(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        tau: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        orig_dtype = x.dtype
        H, d_h = self.num_heads, self.head_dim

        q_re, q_im = self._split_heads(self.q_wave(x, dt, reset_mask=reset_mask).float())
        k_re, k_im = self._split_heads(self.k_wave(x, dt, reset_mask=reset_mask).float())
        v_re, v_im = self._split_heads(self.v_wave(x, dt, reset_mask=reset_mask).float())

        tau_f = self._dt_to_tau(dt) if tau is None else tau.float()
        delta_tau = tau_f.unsqueeze(2) - tau_f.unsqueeze(1)
        gap = (delta_tau.clamp(min=0.0) if self.causal else delta_tau.abs()).unsqueeze(1)

        gamma = (F.softplus(self.raw_gamma) + self.gamma_min).float().view(1, H, 1, 1)
        omega = self.omega.float().view(1, H, 1, 1)

        decay = torch.exp(-gamma * gap)
        phase = -omega * gap
        d_re = decay * torch.cos(phase)
        d_im = decay * torch.sin(phase)

        dot_rr = torch.matmul(q_re, k_re.transpose(-1, -2))
        dot_ii = torch.matmul(q_im, k_im.transpose(-1, -2))
        dot_ri = torch.matmul(q_re, k_im.transpose(-1, -2))
        dot_ir = torch.matmul(q_im, k_re.transpose(-1, -2))
        logits = (d_re * (dot_rr + dot_ii) + d_im * (dot_ir - dot_ri)) / math.sqrt(d_h)

        if self.causal:
            cmask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
            logits = logits.masked_fill(cmask.view(1, 1, L, L), float("-inf"))

        if reset_mask is not None:
            seg = torch.cumsum(reset_mask.long(), dim=1)
            same_seg = seg.unsqueeze(2) == seg.unsqueeze(1)
            logits = logits.masked_fill(~same_seg.unsqueeze(1), float("-inf"))

        w = self.attn_dropout(F.softmax(logits, dim=-1))
        out_re = torch.matmul(w * d_re, v_re) - torch.matmul(w * d_im, v_im)
        out = out_re.permute(0, 2, 1, 3).contiguous().view(B, L, D)
        return self.out_proj(out).to(orig_dtype)
