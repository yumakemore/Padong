import math
"""Hybrid dataset loaders, provenance tracking, and RQ3 dt-interventions for Padong."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

try:
    import gymnasium as gym
    HAS_GYM = True
except ImportError:
    HAS_GYM = False


@dataclass
class DatasetBundle:
    name: str
    task_type: str  # "regression" | "binary" | "trajectory"
    metric_name: str  # "NRMSE" | "AUROC" | "Masked_MSE" | "ADE"
    higher_is_better: bool
    in_features: int
    out_features: int
    train_loader: DataLoader
    val_tensors: Dict[str, torch.Tensor]
    test_tensors: Dict[str, torch.Tensor]
    meta: Dict[str, str] = field(default_factory=dict)


def _zscore_splits(
    x_tr: np.ndarray, y_tr: np.ndarray,
    x_va: np.ndarray, y_va: np.ndarray,
    x_te: np.ndarray, y_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_mu = x_tr.mean(axis=(0, 1), keepdims=True)
    x_sd = np.maximum(x_tr.std(axis=(0, 1), keepdims=True), 1e-6)
    y_mu = y_tr.mean(axis=(0, 1), keepdims=True)
    y_sd = np.maximum(y_tr.std(axis=(0, 1), keepdims=True), 1e-6)
    return (
        (x_tr - x_mu) / x_sd, (y_tr - y_mu) / y_sd,
        (x_va - x_mu) / x_sd, (y_va - y_mu) / y_sd,
        (x_te - x_mu) / x_sd, (y_te - y_mu) / y_sd,
    )


def _pack_bundle(
    name: str, task_type: str, metric_name: str, higher_is_better: bool,
    splits: Dict[str, Dict[str, np.ndarray]], batch_size: int, meta: Dict[str, str],
) -> DatasetBundle:
    tr = {k: torch.from_numpy(v).float() for k, v in splits["train"].items()}
    va = {k: torch.from_numpy(v).float() for k, v in splits["val"].items()}
    te = {k: torch.from_numpy(v).float() for k, v in splits["test"].items()}
    ds = TensorDataset(tr["x"], tr["dt"], tr["y"], tr.get("mask", torch.ones_like(tr["y"])))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    return DatasetBundle(
        name=name, task_type=task_type, metric_name=metric_name,
        higher_is_better=higher_is_better,
        in_features=tr["x"].shape[-1], out_features=tr["y"].shape[-1],
        train_loader=loader, val_tensors=va, test_tensors=te, meta=meta,
    )


def _load_damped_oscillator(irrelevant: bool = False, batch_size: int = 64) -> DatasetBundle:
    rng = np.random.default_rng(42)
    N, L, D = 1200, 32, 4
    freqs = np.array([1.2, 2.5, 4.1, 6.0], dtype=np.float32)
    gammas = np.array([0.15, 0.30, 0.45, 0.60], dtype=np.float32)
    splits = {}
    for split, n_s, dt_hi in [("train", 800, 0.50), ("val", 200, 0.50), ("test", 200, 1.25)]:
        dt = rng.uniform(0.05, dt_hi, size=(n_s, L)).astype(np.float32)
        dt[:, 0] = 0.0
        t = np.cumsum(dt, axis=1)[..., None]
        phase = rng.uniform(0, 2 * np.pi, size=(n_s, 1, D)).astype(np.float32)
        amp = rng.uniform(0.6, 1.4, size=(n_s, 1, D)).astype(np.float32)
        if irrelevant:
            idx = np.arange(L, dtype=np.float32)[None, :, None] * 0.15
            x = amp * np.cos(freqs * idx + phase)
            y = amp * np.sin(freqs * (idx + 0.15) + phase)
        else:
            x = amp * np.exp(-gammas * t) * np.cos(freqs * t + phase)
            t_next = t + rng.uniform(0.05, 0.25, size=(n_s, L, 1)).astype(np.float32)
            y = amp * np.exp(-gammas * t_next) * np.cos(freqs * t_next + phase)
        splits[split] = {"x": x, "dt": dt, "y": y}
    name = "dt_irrelevant" if irrelevant else "damped_oscillator"
    return _pack_bundle(name, "regression", "NRMSE", False, splits, batch_size, {"data_source": "analytic_oscillator"})


def _load_mujoco_task(env_name: str, strict_real_data: bool, batch_size: int = 64) -> DatasetBundle:
    seq_len = 4 if env_name == "Hopper-v5" else 24
    if not HAS_GYM:
        if strict_real_data:
            raise RuntimeError(f"--strict-real-data set, but gymnasium[mujoco] unavailable for {env_name}")
        rng = np.random.default_rng(100)
        splits = {}
        for sp, n_s in [("train", 1200), ("val", 250), ("test", 250)]:
            dt = rng.uniform(0.02, 0.20, size=(n_s, seq_len)).astype(np.float32)
            dt[:, 0] = 0.0
            x = rng.standard_normal((n_s, seq_len, 12)).astype(np.float32)
            y = np.tanh(x * np.exp(-0.5 * dt[..., None]))
            splits[sp] = {"x": x, "dt": dt, "y": y}
        return _pack_bundle(env_name, "regression", "NRMSE", False, splits, batch_size, {"data_source": "analytic_surrogate"})

    env = gym.make(env_name)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    base_dt = float(getattr(env.unwrapped, "dt", 0.02))
    rng = np.random.default_rng(7)
    raw = {}
    for sp, n_ep in [("train", 180), ("val", 40), ("test", 40)]:
        xs, dts, ys = [], [], []
        for _ in range(n_ep):
            obs, _ = env.reset(seed=int(rng.integers(0, 100000)))
            traj_x, traj_dt, traj_y = [], [], []
            for _ in range(seq_len):
                skip = int(rng.integers(1, 6))
                act = env.action_space.sample()
                cur_in = np.concatenate([obs, act], axis=-1)
                for _ in range(skip):
                    obs, _, term, trunc, _ = env.step(act)
                    if term or trunc:
                        obs, _ = env.reset()
                traj_x.append(cur_in)
                traj_dt.append(skip * base_dt)
                traj_y.append(obs.copy())
            traj_dt[0] = 0.0
            xs.append(traj_x); dts.append(traj_dt); ys.append(traj_y)
        raw[sp] = {"x": np.asarray(xs, np.float32), "dt": np.asarray(dts, np.float32), "y": np.asarray(ys, np.float32)}
    env.close()
    xtr, ytr, xva, yva, xte, yte = _zscore_splits(
        raw["train"]["x"], raw["train"]["y"], raw["val"]["x"], raw["val"]["y"], raw["test"]["x"], raw["test"]["y"]
    )
    splits = {
        "train": {"x": xtr, "dt": raw["train"]["dt"], "y": ytr},
        "val": {"x": xva, "dt": raw["val"]["dt"], "y": yva},
        "test": {"x": xte, "dt": raw["test"]["dt"], "y": yte},
    }
    return _pack_bundle(
        env_name, "regression", "NRMSE", False, splits, batch_size,
        {"data_source": "mujoco_sim", "obs_dim": str(obs_dim), "act_dim": str(act_dim)},
    )


def _load_external_npz(task_name: str, data_root: Optional[str], strict_real_data: bool, batch_size: int = 64) -> DatasetBundle:
    root = Path(data_root) if data_root else Path("data")
    is_physio = task_name.startswith("PhysioNet2012")
    npz_path = root / ("physionet2012_bundle.npz" if is_physio else "eth_ucy_jaad.npz")
    if root.is_file():
        npz_path = root

    if npz_path.exists():
        data = np.load(npz_path, allow_pickle=False)
        splits = {}
        for sp in ["train", "val", "test"]:
            x = data[f"{sp}_x"].astype(np.float32)
            dt = data[f"{sp}_dt"].astype(np.float32)
            if task_name == "PhysioNet2012-mortality":
                y = data[f"{sp}_y_mort"].astype(np.float32)
            elif task_name == "PhysioNet2012-imputation":
                y = data[f"{sp}_y_imp"].astype(np.float32)
            elif task_name == "PhysioNet2012-dense":
                y = data[f"{sp}_y_dense"].astype(np.float32)
            elif task_name == "ETH_UCY_JAAD-position":
                x = x[..., :2]
                y = data[f"{sp}_y"][..., :2].astype(np.float32)
            else:
                y = data[f"{sp}_y"][..., :2].astype(np.float32)
            entry = {"x": x, "dt": dt, "y": y}
            if f"{sp}_mask" in data:
                entry["mask"] = data[f"{sp}_mask"].astype(np.float32)
            splits[sp] = entry
        src = "external_physionet2012" if is_physio else "external_eth_ucy_jaad"
    else:
        if strict_real_data:
            raise FileNotFoundError(f"--strict-real-data set, but archive not found at {npz_path}")
        rng = np.random.default_rng(123)
        L = 48 if is_physio else 8
        D_in = 37 if is_physio else (2 if "position" in task_name else 6)
        D_out = 1 if "mortality" in task_name else (10 if "dense" in task_name else (D_in if "imputation" in task_name else 2))
        splits = {}
        for sp, n_s in [("train", 800), ("val", 200), ("test", 200)]:
            dt = rng.exponential(0.5, size=(n_s, L)).astype(np.float32)
            dt[:, 0] = 0.0
            x = rng.standard_normal((n_s, L, D_in)).astype(np.float32)
            y = np.zeros((n_s, 1), np.float32) if "mortality" in task_name else rng.standard_normal((n_s, L, D_out)).astype(np.float32)
            if "mortality" in task_name:
                y[:, 0] = (x[:, -1, 0] > 0).astype(np.float32)
            splits[sp] = {"x": x, "dt": dt, "y": y}
        src = "synthetic_physionet_fallback" if is_physio else "synthetic_pedestrian_fallback"

    if "mortality" in task_name:
        ttype, mname, hib = "binary", "AUROC", True
    elif "imputation" in task_name:
        ttype, mname, hib = "regression", "Masked_MSE", False
    elif "ETH_UCY" in task_name:
        ttype, mname, hib = "trajectory", "ADE", False
    else:
        ttype, mname, hib = "regression", "NRMSE", False

    bundle = _pack_bundle(task_name, ttype, mname, hib, splits, batch_size, {"data_source": src, "path": str(npz_path)})
    print(f"[Data Provenance] task={task_name} | source={src} | path={npz_path}")
    return bundle



def _build_long_horizon_wave_recall(batch_size: int = 32, seq_len: int = 512) -> DatasetBundle:
    """12th Benchmark Task: Long-horizon (L=512) irregular phase-interference recall."""
    g = torch.Generator().manual_seed(20260512)
    N = 1200
    dt = torch.rand(N, seq_len, generator=g) * 0.08 + 0.02
    dt[:, 0] = 0.0
    tau = torch.cumsum(dt, dim=1)
    x = torch.randn(N, seq_len, 4, generator=g) * 0.01
    cue = torch.randint(8, 32, (N,), generator=g)
    phi = torch.rand(N, generator=g) * 2.0 * math.pi
    for i in range(N):
        c = int(cue[i].item())
        for k in range(4):
            phase_k = phi[i] + 1.5 * (tau[i, c + k] - tau[i, c])
            x[i, c + k, 0] = torch.cos(phase_k)
            x[i, c + k, 1] = torch.sin(phase_k)
            x[i, c + k, 2] = 1.0
    dtau = (tau - tau[torch.arange(N), cue].unsqueeze(1)).clamp_min(0.0)
    y = (torch.exp(-0.002 * dtau) * torch.cos(1.5 * dtau + phi.unsqueeze(1))).unsqueeze(-1)
    mask = torch.zeros_like(y)
    mask[:, -32:, :] = 1.0
    tr_ds = TensorDataset(x[:800], dt[:800], y[:800], mask[:800])
    return DatasetBundle(
        name="long_horizon_wave_recall",
        in_features=4,
        out_features=1,
        task_type="regression",
        metric_name="NRMSE",
        higher_is_better=False,
        train_loader=DataLoader(tr_ds, batch_size=batch_size, shuffle=True),
        val_tensors={"x": x[800:1000], "dt": dt[800:1000], "y": y[800:1000], "mask": mask[800:1000]},
        test_tensors={"x": x[1000:], "dt": dt[1000:], "y": y[1000:], "mask": mask[1000:]},
        meta={"data_source": "analytic_long_horizon_wave_recall_L512", "seq_len": str(seq_len)},
    )


def get_benchmark_bundle(
    task_name: str, data_root: Optional[str] = None, strict_real_data: bool = False, batch_size: int = 64
) -> DatasetBundle:
    if task_name == "long_horizon_wave_recall":
        return _build_long_horizon_wave_recall(batch_size=batch_size)
    if task_name == "damped_oscillator":
        return _load_damped_oscillator(irrelevant=False, batch_size=batch_size)
    if task_name == "dt_irrelevant":
        return _load_damped_oscillator(irrelevant=True, batch_size=batch_size)
    if task_name in {"HalfCheetah-v5", "Hopper-v5", "Reacher-v5", "Walker2d-v5"}:
        return _load_mujoco_task(task_name, strict_real_data=strict_real_data, batch_size=batch_size)
    return _load_external_npz(task_name, data_root=data_root, strict_real_data=strict_real_data, batch_size=batch_size)


@torch.no_grad()
def compute_task_metric(bundle: DatasetBundle, pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
    p, y = pred.float(), target.float()
    if bundle.metric_name == "AUROC":
        scores = torch.sigmoid(p[:, -1, 0]).cpu().numpy()
        labels = y[:, 0].cpu().numpy() > 0.5
        pos, neg = scores[labels], scores[~labels]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    if bundle.metric_name == "Masked_MSE" and mask is not None:
        m = mask.float()
        return float(((p - y).pow(2) * m).sum().item() / max(m.sum().item(), 1.0))
    if bundle.metric_name == "ADE":
        return float(torch.linalg.norm(p - y, dim=-1).mean().item())
    if mask is not None and (mask > 0.5).any():
        valid = mask > 0.5
        rmse = torch.sqrt((p[valid] - y[valid]).pow(2).mean()).item()
        std = max(y[valid].std().item(), 1e-6)
        return float(rmse / std)
    rmse = torch.sqrt((p - y).pow(2).mean()).item()
    std = max(y.std().item(), 1e-6)
    return float(rmse / std)


@torch.no_grad()
def evaluate_dt_interventions(model: torch.nn.Module, bundle: DatasetBundle, device: torch.device) -> Dict[str, float]:
    """RQ3 causal timing-intervention diagnostics: true, dt_perm, dt_const, dt_zero."""
    model.eval()
    x = bundle.test_tensors["x"].to(device)
    dt = bundle.test_tensors["dt"].to(device)
    y = bundle.test_tensors["y"].to(device)
    mask = bundle.test_tensors.get("mask")
    if mask is not None:
        mask = mask.to(device)

    gen = torch.Generator(device=device).manual_seed(2026)
    dt_perm = dt[torch.randperm(x.size(0), generator=gen, device=device)]
    dt_const = dt.mean(dim=0, keepdim=True).expand_as(dt).clone()
    dt_const[:, 0] = 0.0
    dt_zero = torch.zeros_like(dt)

    results = {}
    for tag, dt_in in [("true", dt), ("dt_perm", dt_perm), ("dt_const", dt_const), ("dt_zero", dt_zero)]:
        results[tag] = compute_task_metric(bundle, model(x, dt_in), y, mask)
    base = max(abs(results["true"]), 1e-8)
    sign = -1.0 if bundle.higher_is_better else 1.0
    results["rel_shift_perm_pct"] = 100.0 * sign * (results["dt_perm"] - results["true"]) / base
    results["rel_shift_const_pct"] = 100.0 * sign * (results["dt_const"] - results["true"]) / base
    return results

