"""10-seed BF16 benchmark runner and RQ4 GPU scaling profiler for Padong."""

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn.functional as F

from padong_bench_models import build_benchmark_models, count_parameters
from padong_bench_data import (
    DatasetBundle,
    compute_task_metric,
    evaluate_dt_interventions,
    get_benchmark_bundle,
)

ALL_TASKS = [
    "damped_oscillator", "dt_irrelevant", "long_horizon_wave_recall",
    "HalfCheetah-v5", "Hopper-v5", "Reacher-v5", "Walker2d-v5",
    "PhysioNet2012-mortality", "PhysioNet2012-imputation", "PhysioNet2012-dense",
    "ETH_UCY_JAAD-position", "ETH_UCY_JAAD-motion",
]
SEEDS = list(range(101, 111))


def configure_runtime(precision: str, device: torch.device) -> Optional[torch.dtype]:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def _compute_loss(bundle: DatasetBundle, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p, y = pred.float(), target.float()
    if bundle.task_type == "binary":
        return F.binary_cross_entropy_with_logits(p[:, -1, 0], y[:, 0])
    if bundle.metric_name == "Masked_MSE":
        m = mask.float()
        return ((p - y).pow(2) * m).sum() / m.sum().clamp(min=1.0)
    return F.mse_loss(p, y)


def train_one_seed(
    model_name: str,
    model: torch.nn.Module,
    bundle: DatasetBundle,
    seed: int,
    epochs: int,
    lr: float,
    lap_weight: float,
    amp_dtype: Optional[torch.dtype],
    device: torch.device,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_amp = (amp_dtype is not None) and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and device.type == "cuda"))

    best_val = -float("inf") if bundle.higher_is_better else float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for x, dt, y, mask in bundle.train_loader:
            x, dt, y, mask = x.to(device), dt.to(device), y.to(device), mask.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred = model(x, dt)
                loss = _compute_loss(bundle, pred, y, mask)
                if lap_weight > 0.0 and hasattr(model, "laplacian_penalty"):
                    loss = loss + lap_weight * model.laplacian_penalty()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss on {bundle.name} ({model_name}, seed={seed})")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        model.eval()
        with torch.no_grad():
            vx, vdt, vy = bundle.val_tensors["x"].to(device), bundle.val_tensors["dt"].to(device), bundle.val_tensors["y"].to(device)
            vmask = bundle.val_tensors.get("mask")
            if vmask is not None:
                vmask = vmask.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                vpred = model(vx, vdt)
            val_score = compute_task_metric(bundle, vpred, vy, vmask)
            improved = (val_score > best_val) if bundle.higher_is_better else (val_score < best_val)
            if improved:
                best_val = val_score
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tx, tdt, ty = bundle.test_tensors["x"].to(device), bundle.test_tensors["dt"].to(device), bundle.test_tensors["y"].to(device)
        tmask = bundle.test_tensors.get("mask")
        if tmask is not None:
            tmask = tmask.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            tpred = model(tx, tdt)
        test_score = compute_task_metric(bundle, tpred, ty, tmask)

    res = {"val": float(best_val), "test": float(test_score), "params": count_parameters(model)}
    if model_name == "Padong" and bundle.task_type != "binary":
        res["rq3"] = evaluate_dt_interventions(model, bundle, device)
    return res
def paired_bootstrap_summary(
    padong_vals: List[float], comp_vals: List[float], higher_is_better: bool, n_boot: int = 20000
) -> Dict[str, float]:
    p_arr, c_arr = np.asarray(padong_vals, dtype=np.float64), np.asarray(comp_vals, dtype=np.float64)
    diffs = (p_arr - c_arr) if higher_is_better else (c_arr - p_arr)
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    p_val = float(2.0 * min((boot_means <= 0.0).mean(), (boot_means >= 0.0).mean()))
    wins = int((diffs > 0.0).sum())
    return {"mean_diff": float(diffs.mean()), "ci_lo": float(ci_lo), "ci_hi": float(ci_hi), "p_val": min(p_val, 1.0), "wins": wins}


def profile_gpu_scaling(amp_dtype: Optional[torch.dtype], device: torch.device) -> List[Dict[str, float]]:
    if device.type != "cuda":
        return []
    use_amp = amp_dtype is not None
    records = []
    for L, B in [(32, 1), (32, 256), (512, 1), (512, 16), (512, 256), (4096, 16)]:
        models = build_benchmark_models(in_features=16, out_features=16, d_model=128, num_layers=2, num_heads=4)
        x = torch.randn(B, L, 16, device=device)
        dt = torch.rand(B, L, device=device) * 0.2 + 0.01
        dt[:, 0] = 0.0
        for mname, model in models.items():
            model = model.to(device).eval()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                for _ in range(15):
                    _ = model(x, dt)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(100):
                    _ = model(x, dt)
                torch.cuda.synchronize(device)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
            peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            records.append({
                "seq_len": L, "batch_size": B, "model": mname,
                "latency_ms": float(elapsed_ms),
                "throughput_mtrans": float((B * L) / (elapsed_ms * 1e3)),
                "peak_vram_mib": float(peak_mib),
            })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Padong 10-seed continuous-time benchmark runner")
    parser.add_argument("--tasks", nargs="+", default=ALL_TASKS)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--laplacian-weight", type=float, default=1e-4)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--strict-real-data", action="store_true")
    parser.add_argument("--results-dir", type=str, default="results_padong")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    amp_dtype = configure_runtime(args.precision, device)
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.profile_only:
        prof = profile_gpu_scaling(amp_dtype, device)
        (out_dir / f"rq4_scaling_{args.precision}.json").write_text(json.dumps(prof, indent=2))
        print(f"Saved RQ4 scaling profile ({len(prof)} records) to {out_dir}")
        return

    master_path = out_dir / f"master_benchmark_summary_{args.precision}.json"
    master: Dict[str, dict] = json.loads(master_path.read_text()) if master_path.exists() else {}

    for task in args.tasks:
        task_file = out_dir / f"{task}_{args.precision}_results.json"
        if task_file.exists() and not args.force:
            print(f"[Resume] Skipping completed task {task} (use --force to rerun)")
            master[task] = json.loads(task_file.read_text())
            master_path.write_text(json.dumps(master, indent=2))
            continue

        bundle = get_benchmark_bundle(task, data_root=args.data_root, strict_real_data=args.strict_real_data)
        per_model: Dict[str, List[Dict[str, float]]] = {m: [] for m in ["Padong", "Padong-Linear", "Padong-Undamped", "DAWIN-Transformer", "Time-Transformer", "RoPE-Transformer", "ContiFormer", "GRU-D", "S5", "Mamba"]}
        for seed in SEEDS:
            torch.manual_seed(seed)
            models = build_benchmark_models(bundle.in_features, bundle.out_features)
            for mname, model in models.items():
                rec = train_one_seed(mname, model, bundle, seed, args.epochs, args.lr, args.laplacian_weight, amp_dtype, device)
                per_model[mname].append(rec)

        padong_tests = [r["test"] for r in per_model["Padong"]]
        summary_models = {}
        for mname, recs in per_model.items():
            tests = [r["test"] for r in recs]
            vals = [r["val"] for r in recs]
            entry = {
                "params": recs[0]["params"],
                "val_mean": float(np.mean(vals)), "val_std": float(np.std(vals)),
                "test_mean": float(np.mean(tests)), "test_std": float(np.std(tests)),
            }
            if mname != "Padong":
                entry["paired"] = paired_bootstrap_summary(padong_tests, tests, bundle.higher_is_better)
            summary_models[mname] = entry

        rq3_list = [r["rq3"] for r in per_model["Padong"] if "rq3" in r]
        rq3_agg = {k: float(np.mean([d[k] for d in rq3_list])) for k in rq3_list[0]} if rq3_list else {}
        task_payload = {
            "task": task, "metric": bundle.metric_name, "higher_is_better": bundle.higher_is_better,
            "meta": bundle.meta, "models": summary_models, "rq3": rq3_agg,
        }
        task_file.write_text(json.dumps(task_payload, indent=2))
        master[task] = task_payload
        master_path.write_text(json.dumps(master, indent=2))
        print(f"[Done] {task}: Padong {bundle.metric_name} = {summary_models['Padong']['test_mean']:.4f} +/- {summary_models['Padong']['test_std']:.4f}")


if __name__ == "__main__":
    main()

