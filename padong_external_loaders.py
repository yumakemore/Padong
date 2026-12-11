from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

P10 = ["HR", "NISysABP", "NIDiasABP", "NIMAP", "RespRate", "Temp", "SpO2", "GCS", "Urine", "Lactate"]
P35 = [
    "Albumin", "ALP", "ALT", "AST", "Bilirubin", "BUN", "Cholesterol", "Creatinine", "DiasABP",
    "FiO2", "GCS", "Glucose", "HCO3", "HCT", "HR", "K", "Lactate", "Mg", "MAP", "MechVent",
    "Na", "NIDiasABP", "NIMAP", "NISysABP", "PaCO2", "PaO2", "pH", "Platelets", "RespRate",
    "SaO2", "SysABP", "Temp", "TroponinI", "TroponinT", "Urine",
]

def _parse_p12(raw_dir: Path, channels: List[str]):
    outcomes = {}
    op = raw_dir / "Outcomes-a.txt"
    if op.exists():
        for line in op.read_text().splitlines()[1:]:
            p = line.split(",")
            if len(p) >= 6:
                outcomes[p[0].strip()] = int(p[5].strip())
    ch_idx = {c: i for i, c in enumerate(channels)}
    files = sorted((raw_dir / "set-a").glob("*.txt")) or sorted(raw_dir.glob("*.txt"))
    recs, labels = [], []
    for fp in files:
        if fp.name.startswith("Outcomes"):
            continue
        ev: Dict[float, Dict[int, float]] = {}
        for line in fp.read_text().splitlines()[1:]:
            p = line.split(",")
            if len(p) == 3 and p[1] in ch_idx:
                try:
                    hh, mm = map(int, p[0].split(":"))
                    v = float(p[2])
                    if not np.isnan(v):
                        ev.setdefault(float(hh * 3600 + mm * 60), {})[ch_idx[p[1]]] = v
                except ValueError:
                    pass
        ts = sorted(ev)
        if len(ts) < 4:
            continue
        vals = np.full((len(ts), len(channels)), np.nan, np.float32)
        mask = np.zeros_like(vals)
        for ti, t in enumerate(ts):
            for ci, v in ev[t].items():
                vals[ti, ci], mask[ti, ci] = v, 1.0
        dt = np.zeros(len(ts), np.float32)
        dt[1:] = np.maximum(np.diff(np.asarray(ts, np.float32)), 0.0)
        recs.append({"vals": vals, "mask": mask, "dt": dt})
        labels.append(outcomes.get(fp.stem, 0))
    return recs, np.asarray(labels, np.float32)

def load_physionet(task: str, data_root: Optional[str], strict: bool, batch_size: int, pack_fn):
    raw_dir = Path(data_root) if data_root else Path("data/physionet2012")
    is_dense = task == "PhysioNet2012-dense"
    ch = P10 if is_dense else P35
    if not raw_dir.exists() or not (any((raw_dir / "set-a").glob("*.txt")) or any(raw_dir.glob("*.txt"))):
        raise FileNotFoundError(f"--strict-real-data set, but PhysioNet-12 set-a not found at {raw_dir}")
    recs, labels = _parse_p12(raw_dir, ch)
    perm = np.random.default_rng(42).permutation(len(recs))
    n_tr, n_va = int(0.70 * len(recs)), int(0.15 * len(recs))
    tr_i, va_i, te_i = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    med = np.nanmedian(np.concatenate([recs[i]["vals"] for i in tr_i]), axis=0).astype(np.float32)
    med = np.where(np.isnan(med), 0.0, med)

    def ffill(vals, mask, dt):
        f, d = np.zeros_like(vals), np.zeros_like(vals)
        lv, el = med.copy(), np.zeros(vals.shape[1], np.float32)
        for t in range(vals.shape[0]):
            if t > 0:
                el += dt[t]
            oc = mask[t] > 0.5
            lv, el = np.where(oc, vals[t], lv), np.where(oc, 0.0, el)
            f[t], d[t] = lv, el
        return f, d

    tr_all = np.concatenate([ffill(recs[i]["vals"], recs[i]["mask"], recs[i]["dt"])[0] for i in tr_i])
    mu, sd = tr_all.mean(0), np.where(tr_all.std(0) < 1e-6, 1.0, tr_all.std(0))

    if is_dense:
        def dense(idxs, stride):
            xs, dts, ys = [], [], []
            for i in idxs:
                fn = (ffill(recs[i]["vals"], recs[i]["mask"], recs[i]["dt"])[0] - mu) / sd
                if fn.shape[0] <= 32:
                    continue
                x_s, dt_s, y_s = fn[:-1], recs[i]["dt"][1:] / 3600.0, fn[1:] - fn[:-1]
                for s in range(0, len(x_s) - 31, stride):
                    xs.append(x_s[s:s+32]); dts.append(dt_s[s:s+32]); ys.append(y_s[s:s+32])
            return np.asarray(xs, np.float32), np.asarray(dts, np.float32), np.asarray(ys, np.float32)
        xtr, dtr, ytr = dense(tr_i, 16); xva, dva, yva = dense(va_i, 32); xte, dte, yte = dense(te_i, 32)
        ym, ys = ytr.mean((0, 1), keepdims=True), np.maximum(ytr.std((0, 1), keepdims=True), 1e-6)
        sp = {"train": {"x": xtr, "dt": dtr, "y": (ytr - ym)/ys}, "val": {"x": xva, "dt": dva, "y": (yva - ym)/ys}, "test": {"x": xte, "dt": dte, "y": (yte - ym)/ys}}
        print(f"[Data Provenance] task={task} | source=external_physionet2012 | path={raw_dir}")
        return pack_fn(task, "regression", "NRMSE", False, sp, batch_size, {"data_source": "external_physionet2012", "path": str(raw_dir)})

    is_imp = task == "PhysioNet2012-imputation"
    def mask_sp(idxs, hp):
        xs, dts, ys, ms = [], [], [], []
        sr = np.random.default_rng(42 + len(idxs))
        for i in idxs:
            v, m, dth = recs[i]["vals"].copy(), recs[i]["mask"].copy(), recs[i]["dt"] / 3600.0
            tm = m.copy()
            if hp > 0:
                drop = (sr.random(m.shape) < hp) & (m > 0.5)
                tm, m, v = drop.astype(np.float32), np.where(drop, 0.0, m), np.where(drop, np.nan, v)
            fl, do = ffill(v, m, dth)
            ft = np.concatenate([(fl - mu)/sd, m, np.log1p(do)], -1)
            tn = (np.where(np.isnan(recs[i]["vals"]), fl, recs[i]["vals"]) - mu) / sd
            pad = max(0, 48 - len(ft))
            xs.append(np.pad(ft[:48], ((0, pad), (0, 0))))
            dts.append(np.pad(dth[:48], (0, pad)))
            ms.append(np.pad(tm[:48], ((0, pad), (0, 0))))
            ys.append(np.pad(tn[:48], ((0, pad), (0, 0))) if is_imp else np.array([labels[i]], np.float32))
        return {"x": np.asarray(xs, np.float32), "dt": np.asarray(dts, np.float32), "y": np.asarray(ys, np.float32), "mask": np.asarray(ms, np.float32)}

    hp = 0.20 if is_imp else 0.0
    sp = {"train": mask_sp(tr_i, hp), "val": mask_sp(va_i, hp), "test": mask_sp(te_i, hp)}
    tt, mn, hib = ("regression", "Masked_MSE", False) if is_imp else ("binary", "AUROC", True)
    print(f"[Data Provenance] task={task} | source=external_physionet2012 | path={raw_dir}")
    return pack_fn(task, tt, mn, hib, sp, batch_size, {"data_source": "external_physionet2012", "path": str(raw_dir)})

def load_eth_ucy_jaad(task: str, data_root: Optional[str], batch_size: int, pack_fn):
    root = Path(data_root) if data_root else Path("data/eth_ucy_jaad.npz")
    npz_path = root if root.is_file() else (root / "eth_ucy_jaad.npz")
    if not npz_path.exists():
        raise FileNotFoundError(f"--strict-real-data set, but archive not found at {npz_path}")
    trajs = list(np.load(npz_path, allow_pickle=True)["trajectories"])
    keys = sorted({(t["source"], t["agent_id"]) for t in trajs})
    perm = np.random.default_rng(42).permutation(len(keys))
    n_tr, n_va = int(0.70 * len(keys)), int(0.15 * len(keys))
    tr_k, va_k, te_k = {keys[i] for i in perm[:n_tr]}, {keys[i] for i in perm[n_tr:n_tr+n_va]}, {keys[i] for i in perm[n_tr+n_va:]}
    fk = "pos" if task == "ETH_UCY_JAAD-position" else "motion"

    def ext(ks):
        xs, dts, ys = [], [], []
        for t in trajs:
            if (t["source"], t["agent_id"]) in ks and len(t[fk]) >= 20:
                f, p, d = t[fk], t["pos"], t["dt"]
                for s in range(len(f) - 19):
                    xs.append(f[s:s+8]); dts.append(d[s:s+8]); ys.append(p[s+8:s+20])
        return np.asarray(xs, np.float32), np.asarray(dts, np.float32), np.asarray(ys, np.float32)

    xtr, dtr, ytr = ext(tr_k); xva, dva, yva = ext(va_k); xte, dte, yte = ext(te_k)
    flat = xtr.reshape(-1, xtr.shape[-1])
    xm = np.nanmean(flat, 0, keepdims=True)[None].astype(np.float32)
    xs = np.where(np.nanstd(flat, 0, keepdims=True) < 1e-6, 1.0, np.nanstd(flat, 0, keepdims=True))[None].astype(np.float32)
    dm, ds = float(dtr.mean()), max(float(dtr.std()), 1e-6)

    def prep(x, dt, ya):
        anc = x[:, -1:, :2]
        yr = (ya - anc).reshape(len(x), 1, 24).repeat(8, axis=1)
        return {"x": (x - xm)/xs, "dt": np.maximum((dt - dm)/ds + 1.0, 0.0), "y": yr}

    sp = {"train": prep(xtr, dtr, ytr), "val": prep(xva, dva, yva), "test": prep(xte, dte, yte)}
    print(f"[Data Provenance] task={task} | source=external_eth_ucy_jaad | path={npz_path}")
    return pack_fn(task, "trajectory", "ADE", False, sp, batch_size, {"data_source": "external_eth_ucy_jaad", "path": str(npz_path)})
