"""D2: SMD (ServerMachineDataset) as a second domain without named settings.

Historical retrospective protocol: each 100-point window is scored using all
its observations but paired with its start-point label. Consequently its score
uses later observations relative to that label and is not available at the
window-start timestamp. See docs/REPRODUCIBILITY_NOTES.md and
scripts/temporal_guard_smd.py for a point-aligned exploratory evaluation.

Generic context discovery: KMeans(6) on the first 3 PCs of train-window means.
Conditional residual = sensor minus healthy-train per-regime mean; bank 500, k 5.
Adapter unit tests gate every number. Design fixed in docs/AUDIT2_PREREG.md.

    python scripts/audit2_smd.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audit2_stats import auroc_rank  # noqa: E402

DATA = ROOT / "data" / "raw" / "omni" / "ServerMachineDataset"
WIN, STRIDE, BANK, K = 100, 50, 500, 5


def windows(x, stride):
    idx = list(range(0, len(x) - WIN + 1, stride))
    return (np.stack([x[i:i + WIN].reshape(-1) for i in idx]).astype(np.float32)
            if idx else np.empty((0, WIN * x.shape[1]), np.float32))


def wmean(w, d):
    return w.reshape(len(w), WIN, d).mean(1)


def knn_score(bank, x, k=K):
    b = bank.astype(np.float64)
    b2 = (b * b).sum(1)
    out = []
    for i in range(0, len(x), 512):
        c = x[i:i + 512].astype(np.float64)
        d = b2[None] - 2.0 * c @ b.T
        d += (c * c).sum(1)[:, None]
        np.maximum(d, 0, out=d)
        d.sort(axis=1)
        out.append(np.sqrt(d[:, :k]).mean(1) if False else np.sqrt(d[:, :k]).mean(1))
    return np.concatenate(out) if out else np.empty(0)


def main():
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(0)
    machines = sorted(p.stem for p in (DATA / "train").glob("*.txt"))
    per = {}
    ys, ss_res, ss_raw, ss_edmd = [], [], [], []
    for m in machines:
        tr = np.loadtxt(DATA / "train" / f"{m}.txt", delimiter=",")
        te = np.loadtxt(DATA / "test" / f"{m}.txt", delimiter=",")
        lab_row = np.loadtxt(DATA / "test_label" / f"{m}.txt", delimiter=",")
        wtr, wte = windows(tr, STRIDE), windows(te, STRIDE)
        yte = lab_row[[i for i in range(0, len(te) - WIN + 1, STRIDE)]].astype(int)
        pca = PCA(3, random_state=0).fit(wmean(wtr, tr.shape[1]))
        km = KMeans(6, random_state=0, n_init=10).fit(pca.transform(wmean(wtr, tr.shape[1])))
        reg_tr = km.predict(pca.transform(wmean(wtr, tr.shape[1])))
        reg_te = km.predict(pca.transform(wmean(wte, te.shape[1])))
        mu = {r: wtr[reg_tr == r].mean(0) for r in range(6)}
        res_tr = wtr - np.stack([mu[r] for r in reg_tr])
        res_te = wte - np.stack([mu[r] for r in reg_te])
        bank_idx = rng.choice(len(res_tr), min(BANK, len(res_tr)), replace=False)
        s_res = knn_score(res_tr[bank_idx], res_te)
        bank_raw = rng.choice(len(wtr), min(BANK, len(wtr)), replace=False)
        s_raw = knn_score(wtr[bank_raw], wte)
        # Historical same-row linear transform, not a one-step-ahead forecast.
        X = tr[1:].copy()
        Xp = tr[:-1].copy()
        A = np.linalg.solve(Xp.T @ Xp + 1.0 * np.eye(tr.shape[1]), Xp.T @ X)
        pred = te @ A.T
        err = ((te - pred) ** 2).sum(1)
        s_edmd = np.array([err[i:i + WIN].mean()
                           for i in range(0, len(te) - WIN + 1, STRIDE)])
        per[m] = {"auroc_res": auroc_rank(yte, s_res), "auroc_raw": auroc_rank(yte, s_raw),
                  "auroc_edmd": auroc_rank(yte, s_edmd), "n_anom": int(yte.sum())}
        ys.append(yte)
        ss_res.append(s_res)
        ss_raw.append(s_raw)
        ss_edmd.append(s_edmd)

    y = np.concatenate(ys)
    out = {"pooled": {"residual": auroc_rank(y, np.concatenate(ss_res)),
                      "raw": auroc_rank(y, np.concatenate(ss_raw)),
                      "edmd": auroc_rank(y, np.concatenate(ss_edmd))},
           "per_machine": per}
    print("pooled:", json.dumps(out["pooled"]), flush=True)
    print("per-machine mean:", {k: float(np.mean([v[k] for v in per.values()]))
                                for k in ("auroc_res", "auroc_raw", "auroc_edmd")})

    # adapter unit tests on one machine
    m = machines[0]
    tr = np.loadtxt(DATA / "train" / f"{m}.txt", delimiter=",")
    wtr = windows(tr, STRIDE).astype(np.float64)
    pca = PCA(3, random_state=0).fit(wmean(wtr, tr.shape[1]))
    km = KMeans(6, random_state=0, n_init=10).fit(pca.transform(wmean(wtr, tr.shape[1])))
    reg = km.predict(pca.transform(wmean(wtr, tr.shape[1])))
    mu = {r: wtr[reg == r].mean(0) for r in range(6)}
    res_tr = wtr - np.stack([mu[r] for r in reg])
    hold = tr[-4000:]
    scale = tr.std(0)
    t = np.arange(0, len(hold) - WIN + 1, STRIDE)
    inj = np.stack([(hold[i:i + WIN] + (max(0, (i - 2000)) / 10.0) * 3 * scale).reshape(-1)
                    for i in t]).astype(np.float64)
    reg_i = km.predict(pca.transform(wmean(inj, tr.shape[1])))
    res_i = inj - np.stack([mu[r] for r in reg_i])
    s_i = knn_score(res_tr[:BANK], res_i)
    y_i = (t > 2000).astype(int)
    tests = {"injected_flagged": auroc_rank(y_i, s_i),
             "trivial_norm_sanity": auroc_rank(
                 np.concatenate(ys), np.concatenate([np.linalg.norm(s, axis=1) if s.ndim > 1
                                                    else s for s in ss_raw])),
             "shuffled_res": auroc_rank(rng.permutation(y), np.concatenate(ss_res))}
    # label alignment: interpretation intervals should cover most labeled points
    m0 = machines[0]
    te0 = np.loadtxt(DATA / "test" / f"{m0}.txt", delimiter=",")
    lab0 = np.loadtxt(DATA / "test_label" / f"{m0}.txt", delimiter=",").astype(int)
    inter = (DATA / "interpretation_label" / f"{m0}.txt").read_text().split()
    covered = np.zeros(len(lab0), bool)
    for line in inter:
        rng_s = line.split(":")[0]
        a, _, b = rng_s.partition("-")
        covered[int(a) - 1:int(b) if b else int(a)] = True
    tests["label_alignment"] = float((lab0.astype(bool) & covered).sum() /
                                     max(lab0.sum(), 1))
    out["adapter_tests"] = tests
    print("adapter:", json.dumps(tests), flush=True)
    ok = tests["injected_flagged"] > 0.8 and tests["trivial_norm_sanity"] > 0.5 and \
        tests["label_alignment"] > 0.9 and abs(tests["shuffled_res"] - 0.5) < 0.05
    out["adapter_pass"] = bool(ok)
    print("ADAPTER", "PASSED" if ok else "FAILED", flush=True)
    p = ROOT / "data" / "processed" / "audit2"
    p.mkdir(parents=True, exist_ok=True)
    (p / "smd.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
