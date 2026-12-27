"""MOMENT control on C-MAPSS FD002/FD004 (V9 Task 1).

Are the ~0.5 MOMENT scores on the external sets a model failure or an adapter
artifact? Control where the answer is known. Same MOMENT pipeline as
scripts/moment_external.py (embedding task, no mask argument, per-channel
z-scoring, tile+replicate-pad to a multiple of 8), identical bank x k grid,
validation-only selection, bank = healthy (y==0) train windows. The existing
train/val/test npz are engine-disjoint by construction, so this is the
project's own C-MAPSS split protocol (one split, not 5 folds - the frozen fold
files no longer exist on disk).

Run in the MOMENT venv:
    .venv_moment\\Scripts\\python scripts\\v9_moment_cmapss.py fd002
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gauntlet as G  # noqa: E402

from momentfm import MOMENTPipeline  # noqa: E402

torch.set_num_threads(os.cpu_count() or 1)


def embed(pipe, ctx, chunk=512, tag=""):
    outs = []
    t0 = time.time()
    for i in range(0, len(ctx), chunk):
        t = torch.as_tensor(ctx[i:i + chunk].transpose(0, 2, 1), dtype=torch.float32)
        t = (t - t.mean(-1, keepdim=True)) / (t.std(-1, keepdim=True) + 1e-8)
        L = t.shape[-1]
        if L < 8:
            t = t.repeat(1, 1, int(np.ceil(8 / L)))[:, :, :8]
        pad = (-t.shape[-1]) % 8
        if pad:
            t = torch.nn.functional.pad(t, (0, pad), mode="replicate")
        with torch.inference_mode():
            out = pipe(x_enc=t, input_mask=torch.ones(t.shape[0], t.shape[-1]))
        outs.append(out.embeddings.detach().numpy())
        print(f"{tag} {min(i + chunk, len(ctx))}/{len(ctx)} windows "
              f"{time.time() - t0:.0f}s", flush=True)
    return np.concatenate(outs)


def main(ds: str) -> dict:
    parts = {}
    for p in ("train", "val", "test"):
        d = np.load(ROOT / "data" / f"processed_{ds}" / f"{p}.npz", allow_pickle=True)
        parts[p] = {k: d[k] for k in d.files}
    pipe = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-base",
                                         model_kwargs={"task_name": "embedding"})
    pipe.init()
    healthy = parts["train"]["y"] == 0
    # CPU-adapter budget: 7 channels (PCA-7 fit on train windows) and the bank
    # capped at 2000 healthy windows (the grid tops out at 2000 anyway)
    n_ch = min(7, parts["train"]["ctx"].shape[2])
    flat = parts["train"]["ctx"].reshape(-1, parts["train"]["ctx"].shape[2])
    mu, sd = flat.mean(0), flat.std(0) + 1e-8
    evals, evecs = np.linalg.eigh(np.cov(((flat - mu) / sd), rowvar=False))
    V = evecs[:, np.argsort(evals)[::-1][:n_ch]]
    for p in parts:
        c = parts[p]["ctx"]
        parts[p]["ctx"] = (((c.reshape(-1, c.shape[2]) - mu) / sd) @ V).reshape(len(c), c.shape[1], n_ch)
    rng = np.random.default_rng(0)
    hidx = np.flatnonzero(healthy)
    cap = hidx[rng.choice(len(hidx), min(2000, len(hidx)), replace=False)]
    emb = {"train": embed(pipe, parts["train"]["ctx"][cap], tag="bank"),
           "val": embed(pipe, parts["val"]["ctx"], tag="val"),
           "test": embed(pipe, parts["test"]["ctx"], tag="test")}
    healthy = np.ones(len(cap), dtype=bool)
    print("embedded", {p: emb[p].shape for p in emb}, flush=True)

    bank = emb["train"][healthy]
    val, val_y = emb["val"], parts["val"]["y"]
    _, (b, k) = G.grid_select(bank, val, val_y)
    test, test_y = emb["test"], parts["test"]["y"]
    s = G.knn_scores(bank[:b], test, k)
    out = {"dataset": ds, "method": "moment",
           "auroc": float(roc_auc_score(test_y, s)),
           "auroc_val": float(roc_auc_score(val_y, G.knn_scores(bank[:b], val, k))),
           "config": {"bank": int(b), "k": int(k), "n_bank": int(len(bank)),
                      "n_val": int(len(val)), "n_test": int(len(test))},
           "adapter": {"channels": int(n_ch), "channel_reduction": "PCA fit on train windows",
                       "bank_cap": 2000},
           "note": "single engine-disjoint train/val/test split as stored in the npz; "
                   "same MOMENT pipeline as moment_external.py (CPU budget: PCA-7, bank cap 2000)"}
    dst = ROOT / "data" / "external" / f"cmapss_{ds}_moment.json"
    json.dump(out, open(dst, "w"), indent=1)
    print(ds, out)
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fd002")
