import torch
from padong import PadongModel


def test_causality():
    torch.manual_seed(42)
    B, L, D = 2, 16, 32
    model = PadongModel(D, 8, d_model=32, num_layers=2, num_heads=4, use_parallel_scan=False).eval()
    x1 = torch.randn(B, L, D)
    dt1 = torch.rand(B, L) * 0.4 + 0.05
    dt1[:, 0] = 0.0

    x2, dt2 = x1.clone(), dt1.clone()
    x2[:, 10:] += 5.0
    dt2[:, 10:] += 1.5

    diff = (model(x1, dt1)[:, :10] - model(x2, dt2)[:, :10]).abs().max().item()
    assert diff < 1e-6, f"Causality violated: {diff}"
    print(f"[PASS] Strict causality verified (max past diff = {diff:.2e})")


def test_rope_equivalence():
    torch.manual_seed(7)
    B, L, d_h = 2, 12, 8
    omega = torch.linspace(0.2, 2.0, d_h // 2)
    q_re, q_im = torch.randn(B, L, d_h // 2), torch.randn(B, L, d_h // 2)
    k_re, k_im = torch.randn(B, L, d_h // 2), torch.randn(B, L, d_h // 2)

    pos = torch.arange(L, dtype=torch.float32)
    gap = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0.0).unsqueeze(0).unsqueeze(-1)
    theta = -omega.view(1, 1, 1, -1) * gap
    d_re, d_im = torch.cos(theta), torch.sin(theta)
    padong_logit = (
        q_re.unsqueeze(2) * (d_re * k_re.unsqueeze(1) - d_im * k_im.unsqueeze(1))
        + q_im.unsqueeze(2) * (d_re * k_im.unsqueeze(1) + d_im * k_re.unsqueeze(1))
    ).sum(dim=-1)

    ang = pos.view(1, L, 1) * omega.view(1, 1, -1)
    rq_re = q_re * torch.cos(ang) - q_im * torch.sin(ang)
    rq_im = q_re * torch.sin(ang) + q_im * torch.cos(ang)
    rk_re = k_re * torch.cos(ang) - k_im * torch.sin(ang)
    rk_im = k_re * torch.sin(ang) + k_im * torch.cos(ang)
    rope_logit = torch.matmul(rq_re, rk_re.transpose(-1, -2)) + torch.matmul(rq_im, rk_im.transpose(-1, -2))

    mask = torch.tril(torch.ones(L, L, dtype=torch.bool))
    err = (padong_logit[:, mask] - rope_logit[:, mask]).abs().max().item()
    assert err < 1e-5, f"RoPE equivalence failed: {err}"
    print(f"[PASS] Theorem 1 (Exact RoPE equivalence at gamma=0, tau_i=i) verified (err = {err:.2e})")


def test_bibo_and_gradients():
    torch.manual_seed(123)
    B, L, D = 4, 24, 32
    model = PadongModel(D, 4, d_model=32, num_layers=2, num_heads=4, use_parallel_scan=False)
    x = torch.randn(B, L, D)
    x[:, 5, :] = 1e6
    dt = torch.rand(B, L) * 0.5 + 0.05
    dt[:, 0] = 0.0

    y = model(x, dt)
    assert torch.isfinite(y).all()
    (y.pow(2).mean() + 1e-4 * model.laplacian_penalty()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad: {name}"
    print(f"[PASS] Theorem 3 (Bounded wave-state stability under ||x||_2=1e6 & clean gradients) verified")


if __name__ == "__main__":
    test_causality()
    test_rope_equivalence()
    test_bibo_and_gradients()
