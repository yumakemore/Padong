# AUTO-GENERATED from root module by sync_package.py — do not edit directly.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dawin import DAWINLinear

try:
    from torch._higher_order_ops import associative_scan
    HAS_ASSOC_SCAN = True
except ImportError:
    HAS_ASSOC_SCAN = False


def _wave_field_op(el, er):
    decl, drl, dil, srl, sil, zrl, zil = el
    decr, drr, dir_, srr, sir, zrr, zir = er
    dec = decr * decl
    dr = drr * drl - dir_ * dil
    di = drr * dil + dir_ * drl
    sr = (drr[..., None, None] * srl - dir_[..., None, None] * sil) + srr
    si = (drr[..., None, None] * sil + dir_[..., None, None] * srl) + sir
    zr = decr[..., None] * zrl + zrr
    zi = decr[..., None] * zil + zir
    return (dec, dr, di, sr, si, zr, zi)


class PadongInterference(nn.Module):
    """Non-local damped wave interference with wave-particle duality."""

    def __init__(self, d_model: int, num_heads: int = 4, gamma_min: float = 1e-4,
                 omega_init_max: float = 2.0 * math.pi, dropout: float = 0.0,
                 causal: bool = True, use_parallel_scan: bool = True,
                 linear_scan: bool = False, chunk_size: int = 1024,
                 particle_init_logit: float = 2.0):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must divide num_heads ({num_heads})")
        self.d_model, self.num_heads, self.head_dim = d_model, num_heads, d_model // num_heads
        self.gamma_min, self.causal = gamma_min, causal
        self.use_parallel_scan = use_parallel_scan and HAS_ASSOC_SCAN
        self.linear_scan, self.chunk_size = linear_scan, chunk_size

        kw = dict(gamma_min=gamma_min, omega_init_max=omega_init_max, use_parallel_scan=use_parallel_scan)
        self.q_wave = DAWINLinear(d_model, d_model, mode="quad", **kw)
        self.k_wave = DAWINLinear(d_model, d_model, mode="quad", **kw)
        self.v_wave = DAWINLinear(d_model, d_model, mode="quad", **kw)
        self.particle_proj = nn.Linear(d_model, d_model)
        self.wp_gate_logit = nn.Parameter(torch.full((num_heads,), float(particle_init_logit)))
        self.raw_gamma = nn.Parameter(torch.linspace(-6.0, 0.5, num_heads))
        self.omega = nn.Parameter(torch.linspace(0.1, omega_init_max, num_heads))
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def laplacian_penalty(self) -> torch.Tensor:
        gamma = (F.softplus(self.raw_gamma) + self.gamma_min).float()
        head_pen = (self.omega.float().pow(2) + gamma.pow(2)).pow(2).mean()
        return head_pen + self.q_wave.laplacian_penalty() + self.k_wave.laplacian_penalty() + self.v_wave.laplacian_penalty()

    @staticmethod
    def _dt_to_tau(dt: torch.Tensor) -> torch.Tensor:
        dt_c = (dt.squeeze(-1) if dt.dim() == 3 else dt).float().clamp(min=0.0)
        return torch.cumsum(dt_c, dim=1) - dt_c[:, :1]

    def _split_heads(self, quad: torch.Tensor):
        B, L, _ = quad.shape
        H, d_h = self.num_heads, self.head_dim
        return (quad[..., :self.d_model].view(B, L, H, d_h).permute(0, 2, 1, 3),
                quad[..., self.d_model:].view(B, L, H, d_h).permute(0, 2, 1, 3))

    def _forward_linear(self, qr, qi, kr, ki, vr, vi, dt, reset_mask):
        B, H, L, d_h = qr.shape
        dtb = (dt.squeeze(-1) if dt.dim() == 3 else dt).float().clamp(min=0.0).unsqueeze(1).expand(B, H, L).clone()
        dtb[:, :, 0] = 0.0
        g = (F.softplus(self.raw_gamma) + self.gamma_min).float().view(1, H, 1)
        w = self.omega.float().view(1, H, 1)
        dec = torch.exp(-g * dtb) * (1.0 - reset_mask.float().unsqueeze(1) if reset_mask is not None else 1.0)
        dr, di = dec * torch.cos(-w * dtb), dec * torch.sin(-w * dtb)
        pqr, pqi, pkr, pki = F.elu(qr) + 1.0, F.elu(qi) + 1.0, F.elu(kr) + 1.0, F.elu(ki) + 1.0
        sr_in = torch.einsum("bhld,bhlv->bhldv", pkr, vr) + torch.einsum("bhld,bhlv->bhldv", pki, vi)
        si_in = torch.einsum("bhld,bhlv->bhldv", pkr, vi) - torch.einsum("bhld,bhlv->bhldv", pki, vr)
        if self.use_parallel_scan and L > 1:
            _, _, _, sr, si, zr, zi = associative_scan(_wave_field_op, (dec, dr, di, sr_in, si_in, pkr, pki), dim=2, combine_mode="generic")
        else:
            srl, sil, zrl, zil = [], [], [], []
            spr = torch.zeros(B, H, d_h, d_h, device=qr.device)
            spi, zpr, zpi = torch.zeros_like(spr), torch.zeros(B, H, d_h, device=qr.device), torch.zeros(B, H, d_h, device=qr.device)
            for t in range(L):
                drm, dim_ = dr[:, :, t, None, None], di[:, :, t, None, None]
                spr, spi = (drm * spr - dim_ * spi) + sr_in[:, :, t], (drm * spi + dim_ * spr) + si_in[:, :, t]
                dcv = dec[:, :, t, None]
                zpr, zpi = dcv * zpr + pkr[:, :, t], dcv * zpi + pki[:, :, t]
                srl.append(spr); sil.append(spi); zrl.append(zpr); zil.append(zpi)
            sr, si, zr, zi = torch.stack(srl, 2), torch.stack(sil, 2), torch.stack(zrl, 2), torch.stack(zil, 2)
        num = torch.einsum("bhld,bhldv->bhlv", pqr, sr) - torch.einsum("bhld,bhldv->bhlv", pqi, si)
        den = (torch.einsum("bhld,bhld->bhl", pqr, zr) + torch.einsum("bhld,bhld->bhl", pqi, zi)).clamp(min=1e-6).unsqueeze(-1)
        return num / den

    def _forward_tiled(self, qr, qi, kr, ki, vr, vi, tauf, reset_mask):
        B, H, L, d_h = qr.shape
        g = (F.softplus(self.raw_gamma) + self.gamma_min).float().view(1, H, 1, 1)
        w = self.omega.float().view(1, H, 1, 1)
        seg = torch.cumsum(reset_mask.long(), dim=1) if reset_mask is not None else None
        krt, kit = kr.transpose(-1, -2), ki.transpose(-1, -2)
        chunks, step = [], (L if L <= self.chunk_size else self.chunk_size)
        for i0 in range(0, L, step):
            i1 = min(i0 + step, L)
            dtau = tauf[:, i0:i1].unsqueeze(2) - tauf.unsqueeze(1)
            gap = (dtau.clamp(min=0.0) if self.causal else dtau.abs()).unsqueeze(1)
            dec = torch.exp(-g * gap)
            dre, dim_ = dec * torch.cos(-w * gap), dec * torch.sin(-w * gap)
            qrc, qic = qr[:, :, i0:i1], qi[:, :, i0:i1]
            logits = (dre * (qrc @ krt + qic @ kit) + dim_ * (qic @ krt - qrc @ kit)) / math.sqrt(d_h)
            if self.causal:
                cm = torch.arange(L, device=qr.device).unsqueeze(0) > torch.arange(i0, i1, device=qr.device).unsqueeze(1)
                logits = logits.masked_fill(cm.view(1, 1, i1 - i0, L), float("-inf"))
            if seg is not None:
                logits = logits.masked_fill(~(seg[:, i0:i1].unsqueeze(2) == seg.unsqueeze(1)).unsqueeze(1), float("-inf"))
            wt = self.attn_dropout(F.softmax(logits, dim=-1))
            chunks.append(torch.matmul(wt * dre, vr) - torch.matmul(wt * dim_, vi))
        return torch.cat(chunks, dim=2)

    def forward(self, x: torch.Tensor, dt: torch.Tensor, tau: torch.Tensor | None = None, reset_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        orig_dtype = x.dtype
        qr, qi = self._split_heads(self.q_wave(x, dt, reset_mask=reset_mask).float())
        kr, ki = self._split_heads(self.k_wave(x, dt, reset_mask=reset_mask).float())
        vr, vi = self._split_heads(self.v_wave(x, dt, reset_mask=reset_mask).float())
        if self.linear_scan and self.causal and tau is None:
            w_out = self._forward_linear(qr, qi, kr, ki, vr, vi, dt, reset_mask)
        else:
            tauf = self._dt_to_tau(dt) if tau is None else tau.float()
            w_out = self._forward_tiled(qr, qi, kr, ki, vr, vi, tauf, reset_mask)
        gate = torch.sigmoid(self.wp_gate_logit).float().view(1, self.num_heads, 1, 1)
        p_out = self.particle_proj(x).float().view(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        out = (gate * w_out + (1.0 - gate) * p_out).permute(0, 2, 1, 3).contiguous().view(B, L, D)
        return self.out_proj(out).to(orig_dtype)
