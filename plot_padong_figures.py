"""Render publication-ready PDF/PNG figures for Padong RQ1-RQ4 benchmark results."""

import argparse
import json
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_ORDER = ["Padong", "Padong-Linear", "Padong-Undamped", "DAWIN-Transformer", "Time-Transformer", "RoPE-Transformer", "ContiFormer", "GRU-D", "S5", "Mamba"]
MODEL_COLORS = {
    "Padong": "#B22222",
    "Padong-Linear": "#D55E00",
    "DAWIN-Transformer": "#CC79A7",
    "Time-Transformer": "#1B2A4A",
    "S5": "#0072B2",
    "Mamba": "#009E73",
    "Padong-Undamped": "#E69F00",
    "RoPE-Transformer": "#56B4E9",
    "ContiFormer": "#7F3C8D",
    "GRU-D": "#666666",
}
MODEL_MARKERS = {
    "Padong": "o",
    "Padong-Linear": "*",
    "DAWIN-Transformer": "D",
    "Time-Transformer": "^",
    "S5": "s",
    "Mamba": "P",
    "Padong-Undamped": "v",
    "RoPE-Transformer": "<",
    "ContiFormer": ">",
    "GRU-D": "X",
}
TASK_LABELS = {
    "damped_oscillator": "Damped Oscillator",
    "dt_irrelevant": "$\\Delta t$-Irrelevant Ctrl",
    "long_horizon_wave_recall": "Wave Recall (L=512)",
    "HalfCheetah-v5": "HalfCheetah-v5",
    "Hopper-v5": "Hopper-v5 (L=4)",
    "Reacher-v5": "Reacher-v5",
    "Walker2d-v5": "Walker2d-v5",
    "PhysioNet2012-mortality": "PhysioNet-12 (Mort.)",
    "PhysioNet2012-imputation": "PhysioNet-12 (Imp.)",
    "PhysioNet2012-dense": "PhysioNet-12 (Dense)",
    "ETH_UCY_JAAD-position": "ETH/UCY+JAAD (Pos)",
    "ETH_UCY_JAAD-motion": "ETH/UCY+JAAD (Mot)",
}


def plot_rq1_rq2(master: Dict[str, dict], fig_dir: Path, formats: List[str]) -> None:
    tasks = list(master.keys())
    ncols = 3
    nrows = int(np.ceil(len(tasks) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 2.7 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, task in enumerate(tasks):
        ax = axes_flat[idx]
        payload = master[task]
        models = payload["models"]
        present = [m for m in MODEL_ORDER if m in models]
        y_pos = np.arange(len(present))[::-1]
        for yi, m in zip(y_pos, present):
            rec = models[m]
            ax.errorbar(
                rec["test_mean"], yi, xerr=rec["test_std"],
                fmt=MODEL_MARKERS[m], color=MODEL_COLORS[m],
                markersize=6, capsize=2.5, elinewidth=1.2,
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(present, fontsize=7.5)
        direction = "higher" if payload["higher_is_better"] else "lower"
        ax.set_xlabel(f"{payload['metric']} ({direction} is better)", fontsize=7.5)
        ax.set_title(TASK_LABELS.get(task, task), fontsize=8.5, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    for j in range(len(tasks), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.tight_layout()
    for fmt in formats:
        fig.savefig(fig_dir / f"fig_padong_rq1_rq2.{fmt}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_rq3(master: Dict[str, dict], fig_dir: Path, formats: List[str]) -> None:
    items = [(t, p["rq3"]) for t, p in master.items() if p.get("rq3")]
    if not items:
        return
    labels = [TASK_LABELS.get(t, t) for t, _ in items]
    perm_vals = [r["rel_shift_perm_pct"] for _, r in items]
    const_vals = [r["rel_shift_const_pct"] for _, r in items]
    y = np.arange(len(items))[::-1]

    fig, ax = plt.subplots(figsize=(6.8, max(3.0, 0.38 * len(items))))
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.scatter(perm_vals, y + 0.12, color="#B22222", marker="o", s=45, label="Shuffled intervals ($\\Delta t_{\\mathrm{perm}}$)", zorder=3)
    ax.scatter(const_vals, y - 0.12, color="#0072B2", marker="s", s=40, label="Constant mean ($\\Delta t_{\\mathrm{const}}$)", zorder=3)
    for yi, pv in zip(y, perm_vals):
        ax.text(pv + (1.5 if pv >= 0 else -1.5), yi + 0.12, f"{pv:+.1f}%", va="center", ha="left" if pv >= 0 else "right", fontsize=7.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Relative test error degradation under $\\Delta t$ intervention (%)", fontsize=8.5)
    ax.set_title("RQ3: Temporal Interval Sensitivity Under Controlled Interventions", fontsize=9.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    for fmt in formats:
        fig.savefig(fig_dir / f"fig_padong_rq3.{fmt}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_rq4(records: List[dict], fig_dir: Path, formats: List[str], target_seq_len: int = 512) -> None:
    sub = [r for r in records if r["seq_len"] == target_seq_len]
    if not sub:
        return
    batches = sorted({r["batch_size"] for r in sub})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.2))

    for m in MODEL_ORDER:
        m_rows = {r["batch_size"]: r for r in sub if r["model"] == m}
        if not m_rows:
            continue
        xs = [b for b in batches if b in m_rows]
        lat = [m_rows[b]["latency_ms"] for b in xs]
        mem = [m_rows[b]["peak_vram_mib"] for b in xs]
        kw = dict(marker=MODEL_MARKERS[m], color=MODEL_COLORS[m], linewidth=1.6, markersize=5, label=m)
        ax1.plot(xs, lat, **kw)
        ax2.plot(xs, mem, **kw)

    for ax, ylabel, title in [
        (ax1, "Per-batch latency (ms)", f"(a) Inference Latency at L = {target_seq_len}"),
        (ax2, "Peak allocated VRAM (MiB)", f"(b) Peak GPU Memory at L = {target_seq_len}"),
    ]:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=10)
        ax.set_xticks(batches)
        ax.set_xticklabels([str(b) for b in batches])
        ax.set_xlabel("Batch size (B)", fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.grid(True, which="major", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    ax1.legend(fontsize=7.2, loc="upper left")
    fig.tight_layout()
    for fmt in formats:
        fig.savefig(fig_dir / f"fig_padong_rq4.{fmt}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Padong benchmark figures (PDF/PNG)")
    parser.add_argument("--results-dir", type=str, default="results_padong")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"])
    parser.add_argument("--seq-len", type=int, default=512)
    args = parser.parse_args()

    out_dir = Path(args.results_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    master_path = out_dir / f"master_benchmark_summary_{args.precision}.json"
    rq4_path = out_dir / f"rq4_scaling_{args.precision}.json"

    if master_path.exists():
        master = json.loads(master_path.read_text())
        plot_rq1_rq2(master, fig_dir, args.formats)
        plot_rq3(master, fig_dir, args.formats)
    if rq4_path.exists():
        rq4 = json.loads(rq4_path.read_text())
        plot_rq4(rq4, fig_dir, args.formats, target_seq_len=args.seq_len)

    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
