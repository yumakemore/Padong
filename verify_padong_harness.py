"""End-to-end verification suite for the Padong benchmark and export harness."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path
import torch

from padong_bench_models import build_benchmark_models, count_parameters
from padong_bench_data import evaluate_dt_interventions, get_benchmark_bundle


def verify_parameter_parity() -> None:
    models = build_benchmark_models(in_features=12, out_features=6, d_model=128, num_layers=2, num_heads=4)
    target = count_parameters(models["Padong"])
    for name, m in models.items():
        p = count_parameters(m)
        rel_err = abs(p - target) / target
        assert rel_err <= 0.03, f"Parity failed for {name}: {p} vs {target} ({rel_err:.2%})"
    print(f"[PASS] Parameter parity verified within <=3.0% (target={target:,})")


def verify_causality_and_bibo() -> None:
    torch.manual_seed(0)
    models = build_benchmark_models(in_features=8, out_features=4, d_model=64, num_layers=2, num_heads=4)
    padong = models["Padong"].eval()

    x1 = torch.randn(2, 16, 8)
    dt = torch.rand(2, 16) * 0.4 + 0.05
    dt[:, 0] = 0.0
    x2 = x1.clone()
    x2[:, 10:, :] += 50.0  # future perturbation must not affect t < 10

    with torch.no_grad():
        y1 = padong(x1, dt)
        y2 = padong(x2, dt)
        max_future_leak = (y1[:, :10] - y2[:, :10]).abs().max().item()
        assert max_future_leak < 1e-6, f"Causality violation: {max_future_leak}"

        x_spike = x1.clone()
        x_spike[:, 5, :] = 1e6
        y_spike = padong(x_spike, dt)
        assert torch.isfinite(y_spike).all(), "Non-finite output under ||x|| ~ 1e6 outlier"
    print(f"[PASS] Continuous-time causality (leak={max_future_leak:.2e}) & bounded wave-state outlier stability")


def verify_bf16_wide_range() -> None:
    models = build_benchmark_models(in_features=2, out_features=2, d_model=64, num_layers=2, num_heads=4)
    x = torch.randn(4, 12, 2) * 500.0  # wide-range spatial coordinates (e.g., ETH/UCY+JAAD)
    dt = torch.rand(4, 12) * 0.5 + 0.1
    dt[:, 0] = 0.0
    for name, m in models.items():
        m.eval()
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out = m(x, dt)
        assert torch.isfinite(out).all(), f"Non-finite BF16 output in {name}"
    print("[PASS] BF16 autocast stability across all 10 models & comparators on wide-range inputs")


def verify_end_to_end_pipeline() -> None:
    bundle = get_benchmark_bundle("damped_oscillator", batch_size=32)
    models = build_benchmark_models(bundle.in_features, bundle.out_features, d_model=32, num_layers=1, num_heads=4)
    rq3 = evaluate_dt_interventions(models["Padong"], bundle, torch.device("cpu"))
    assert "rel_shift_perm_pct" in rq3

    with tempfile.TemporaryDirectory() as tmp:
        res_dir = Path(tmp) / "results_test"
        res_dir.mkdir()
        summary = {
            "damped_oscillator": {
                "task": "damped_oscillator",
                "metric": "NRMSE",
                "higher_is_better": False,
                "meta": {"data_source": "analytic_oscillator"},
                "models": {
                    m: {
                        "params": count_parameters(models[m]),
                        "val_mean": 0.25, "val_std": 0.01,
                        "test_mean": 0.70 if m == "Padong" else 0.85,
                        "test_std": 0.03,
                        **({} if m == "Padong" else {"paired": {"mean_diff": 0.15, "ci_lo": 0.12, "ci_hi": 0.18, "p_val": 0.001, "wins": 10}}),
                    }
                    for m in models
                },
                "rq3": rq3,
            }
        }
        (res_dir / "master_benchmark_summary_bf16.json").write_text(json.dumps(summary))
        subprocess.run([sys.executable, "export_padong_tables.py", "--results-dir", str(res_dir), "--precision", "bf16"], check=True)
        subprocess.run([sys.executable, "plot_padong_figures.py", "--results-dir", str(res_dir), "--precision", "bf16", "--formats", "png"], check=True)
        assert (res_dir / "padong_tables_bf16.tex").exists()
        assert (res_dir / "figures" / "fig_padong_rq1_rq2.png").exists()
        assert (res_dir / "figures" / "fig_padong_rq3.png").exists()
    print("[PASS] End-to-end JSON -> LaTeX booktabs & PNG figures export pipeline")


if __name__ == "__main__":
    verify_parameter_parity()
    verify_causality_and_bibo()
    verify_bf16_wide_range()
    verify_end_to_end_pipeline()
    print("\nAll Padong benchmark harness checks PASSED.")

