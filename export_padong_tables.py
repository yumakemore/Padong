"""Compile Padong JSON benchmark summaries into venue-agnostic LaTeX booktabs tables."""

import argparse
import json
from pathlib import Path
from typing import Dict, List

MODEL_ORDER = ["Padong", "Padong-Linear", "Padong-Undamped", "DAWIN-Transformer", "Time-Transformer", "RoPE-Transformer", "ContiFormer", "GRU-D", "S5", "Mamba"]

TASK_LABELS = {
    "damped_oscillator": "Damped Oscillator",
    "dt_irrelevant": "$\\Delta t$-Irrelevant Control",
    "long_horizon_wave_recall": "Long-Horizon Wave Recall ($L=512$)",
    "HalfCheetah-v5": "HalfCheetah-v5",
    "Hopper-v5": "Hopper-v5",
    "Reacher-v5": "Reacher-v5",
    "Walker2d-v5": "Walker2d-v5",
    "PhysioNet2012-mortality": "PhysioNet-12 (Mortality)",
    "PhysioNet2012-imputation": "PhysioNet-12 (Imputation)",
    "PhysioNet2012-dense": "PhysioNet-12 (Dense)",
    "ETH_UCY_JAAD-position": "ETH/UCY+JAAD (Pos-Only)",
    "ETH_UCY_JAAD-motion": "ETH/UCY+JAAD (Motion)",
}


def build_main_table(master: Dict[str, dict]) -> str:
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Parameter-matched 10-seed benchmark comparison (Mean $\\pm$ SD).}",
        "\\label{tab:padong_main}",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Task & Model & Params & Val. Metric & Test Metric & Paired $\\Delta$ (95\\% CI) & $p$ / Wins \\\\",
        "\\midrule",
    ]
    for task, payload in master.items():
        hib = payload["higher_is_better"]
        models = payload["models"]
        means = {m: models[m]["test_mean"] for m in MODEL_ORDER if m in models}
        best_val = max(means.values()) if hib else min(means.values())
        tlabel = TASK_LABELS.get(task, task.replace("_", "\\_"))
        first = True
        for m in MODEL_ORDER:
            if m not in models:
                continue
            rec = models[m]
            is_best = abs(rec["test_mean"] - best_val) < 1e-12
            m_str = f"\\textbf{{{m}}}" if m == "Padong" else m
            test_str = f"{rec['test_mean']:.4f} $\\pm$ {rec['test_std']:.4f}"
            if is_best:
                test_str = f"\\textbf{{{test_str}}}"
            if m == "Padong":
                diff_str, p_str = "\\textit{Reference}", "--"
            else:
                pinfo = rec["paired"]
                diff_str = f"{pinfo['mean_diff']:+.4f} [{pinfo['ci_lo']:+.4f}, {pinfo['ci_hi']:+.4f}]"
                star = "$^*$" if pinfo["p_val"] < 0.05 else ""
                p_str = f"{pinfo['p_val']:.3f}{star} ({pinfo['wins']}/10)"
            prefix = f"\\multirow{{{len(means)}}}{{*}}{{{tlabel}}}" if first else ""
            first = False
            lines.append(
                f"{prefix} & {m_str} & {rec['params']:,} & "
                f"{rec['val_mean']:.4f} $\\pm$ {rec['val_std']:.4f} & "
                f"{test_str} & {diff_str} & {p_str} \\\\"
            )
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines[-1] = "\\bottomrule"
    lines.extend(["\\end{tabular}", "\\end{table*}"])
    return "\n".join(lines)

def build_rq3_table(master: Dict[str, dict]) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{RQ3 temporal interval-sensitivity diagnostics on trained Padong models (10-seed mean metrics; Rel.\\ Shift reports the mean paired per-seed relative change across seeds).}",
        "\\label{tab:padong_rq3}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Benchmark Task & True Metric & $\\Delta t_{\\mathrm{perm}}$ & Rel. Shift (\\%) & $\\Delta t_{\\mathrm{const}}$ Shift (\\%) \\\\",
        "\\midrule",
    ]
    for task, payload in master.items():
        rq3 = payload.get("rq3") or {}
        if not rq3:
            continue
        tlabel = TASK_LABELS.get(task, task.replace("_", "\\_"))
        lines.append(
            f"{tlabel} & {rq3['true']:.4f} & {rq3['dt_perm']:.4f} & "
            f"{rq3['rel_shift_perm_pct']:+.2f}\\% & {rq3['rel_shift_const_pct']:+.2f}\\% \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def build_rq4_table(records: List[dict]) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{RQ4 GPU inference latency, throughput, and peak VRAM scaling.}",
        "\\label{tab:padong_rq4}",
        "\\begin{tabular}{rrlrrr}",
        "\\toprule",
        "Seq. $L$ & Batch $B$ & Model & Latency (ms) & Throughput ($10^6$/s) & Peak VRAM (MiB) \\\\",
        "\\midrule",
    ]
    for rec in records:
        m = f"\\textbf{{{rec['model']}}}" if rec["model"] == "Padong" else rec["model"]
        lines.append(
            f"{rec['seq_len']} & {rec['batch_size']} & {m} & "
            f"{rec['latency_ms']:.3f} & {rec['throughput_mtrans']:.2f} & {rec['peak_vram_mib']:.2f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Padong benchmark JSONs to LaTeX booktabs tables")
    parser.add_argument("--results-dir", type=str, default="results_padong")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    args = parser.parse_args()

    out_dir = Path(args.results_dir)
    master_path = out_dir / f"master_benchmark_summary_{args.precision}.json"
    rq4_path = out_dir / f"rq4_scaling_{args.precision}.json"

    sections = ["% Auto-generated by export_padong_tables.py (requires booktabs & multirow)"]
    if master_path.exists():
        master = json.loads(master_path.read_text())
        sections.extend([build_main_table(master), "", build_rq3_table(master)])
    if rq4_path.exists():
        rq4 = json.loads(rq4_path.read_text())
        sections.extend(["", build_rq4_table(rq4)])

    tex_path = out_dir / f"padong_tables_{args.precision}.tex"
    tex_path.write_text("\n".join(sections) + "\n")
    print(f"Wrote LaTeX tables to {tex_path}")


if __name__ == "__main__":
    main()


