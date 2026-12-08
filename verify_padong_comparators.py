import torch
from padong_models import PadongModel
from padong_comparators import (
    MatchedRoPETransformer,
    MatchedContiFormer,
    build_undamped_padong_ablation,
    count_params,
    find_matched_width,
)


def make_long_horizon_wave_recall(batch_size: int = 16, seq_len: int = 512, seed: int = 101):
    """12th Task: Long-horizon (L=512) irregular phase-interference recall."""
    g = torch.Generator().manual_seed(seed)
    dt = torch.rand(batch_size, seq_len, generator=g) * 0.4 + 0.05
    dt[:, 0] = 0.0
    tau = torch.cumsum(dt, dim=1)
    x = torch.randn(batch_size, seq_len, 4, generator=g) * 0.1
    # Inject a cue wave packet early in sequence (t in)
    cue_idx = torch.randint(8, 32, (batch_size,), generator=g)
    phi = torch.rand(batch_size, generator=g) * 2.0 * 3.14159265
    for b in range(batch_size):
        idx = int(cue_idx[b].item())
        x[b, idx, 0] = torch.cos(phi[b])
        x[b, idx, 1] = torch.sin(phi[b])
        x[b, idx, 2] = 1.0
    # Target at final step L-1: damped interference with cue across elapsed tau
    dtau = tau[:, -1] - tau[torch.arange(batch_size), cue_idx]
    y = torch.exp(-0.02 * dtau) * torch.cos(1.5 * dtau + phi)
    return x, dt, y.unsqueeze(-1)


def main():
    B, L, Din, Dout = 4, 512, 4, 1
    ref = PadongModel(in_features=Din, out_features=Dout, d_model=64, num_layers=2, num_heads=4, pool="last")
    target = count_params(ref)

    d_rope, m_rope = find_matched_width(
        lambda d, mult=4.0: MatchedRoPETransformer(Din, Dout, d_model=d, num_layers=2, num_heads=4, pool="last", ffn_mult=mult),
        target,
    )
    d_conti, m_conti = find_matched_width(
        lambda d, mult=4.0: MatchedContiFormer(Din, Dout, d_model=d, num_layers=2, num_heads=4, pool="last", ffn_mult=mult),
        target,
    )
    rope = MatchedRoPETransformer(Din, Dout, d_model=d_rope, num_layers=2, num_heads=4, pool="last", ffn_mult=m_rope)
    conti = MatchedContiFormer(Din, Dout, d_model=d_conti, num_layers=2, num_heads=4, pool="last", ffn_mult=m_conti)
    undamped = build_undamped_padong_ablation(
        in_features=Din, out_features=Dout, d_model=64, num_layers=2, num_heads=4, pool="last"
    )

    x, dt, y = make_long_horizon_wave_recall(batch_size=B, seq_len=L)
    for name, m in [("Padong", ref), ("Padong-Undamped", undamped), ("RoPE-Trans", rope), ("ContiFormer", conti)]:
        p_cnt = count_params(m)
        rel_err = abs(p_cnt - target) / target
        assert rel_err <= 0.03, f"{name} param mismatch: {p_cnt} vs {target}"
        out = m(x, dt)
        assert out.shape == y.shape, f"{name} bad shape {out.shape}"
        loss = (out - y).pow(2).mean()
        loss.backward()
        print(f"[PASS] {name:16s} | params={p_cnt:6d} (diff={rel_err*100:.2f}%) | L=512 out={tuple(out.shape)}")


if __name__ == "__main__":
    main()
