"""MOMENT foundation-model embeddings + kNN on an external dataset (V8 Stage 4b).

Blocked on installation: `pip install momentfm` currently tries to rebuild
numpy on this machine (Python 3.13). Once it installs cleanly:
    python scripts/moment_external.py data/external/bearings_xjtu.npz

Same bank/k grid and folds as scripts/gauntlet.py; embeddings from
AutonLab/MOMENT-1-base (HF id verified to exist; licence [unverified]).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gauntlet as G  # noqa: E402

try:
    from momentfm import MOMENTPipeline
except Exception as e:  # noqa: BLE001
    raise SystemExit(
        f"momentfm not installed ({str(e)[:120]}). Run: pip install momentfm "
        "(see docs/internal/QUEUE.md) - it needs a numpy-compatible environment.")


def embed(pipe, ctx):
    t = torch.as_tensor(ctx.transpose(0, 2, 1), dtype=torch.float32)
    t = (t - t.mean(-1, keepdim=True)) / (t.std(-1, keepdim=True) + 1e-8)
    L = t.shape[-1]
    if L < 8:
        t = t.repeat(1, 1, int(np.ceil(8 / L)))[:, :, :8]
    pad = (-t.shape[-1]) % 8
    if pad:
        t = torch.nn.functional.pad(t, (0, pad), mode="replicate")
    out = pipe(x_enc=t, input_mask=torch.ones(t.shape[0], t.shape[-1]))
    return out.embeddings.detach().numpy()


def main():
    path = Path(sys.argv[1])
    d = dict(np.load(path, allow_pickle=True))
    if "x" not in d:
        d["x"] = d["feat"]
    if "w" not in d:
        d["w"] = d["cond"][:, None].astype(float)
    if "f" not in d:
        f = np.zeros(len(d["unit"]))
        for u in np.unique(d["unit"]):
            m = d["unit"] == u
            tt = d["t"][m].astype(float)
            f[m] = (tt - tt.min()) / (tt.max() - tt.min() + 1e-12)
        d["f"] = f
    uids = sorted(set(d["unit"].tolist()))
    min_len = min((d["unit"] == u).sum() for u in uids)
    ctx_len = max(4, min(G.CTX, min_len - 1))
    pipe = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-base",
                                         model_kwargs={"task_name": "embedding"})
    pipe.init()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(uids))
    chunk = int(np.ceil(len(uids) / G.N_FOLDS))
    scores, ys = [], []
    for fo in range(G.N_FOLDS):
        test_u = [uids[i] for i in perm[fo * chunk:(fo + 1) * chunk]]
        if not test_u:
            continue
        rest = [u for u in uids if u not in test_u]
        win_tr, win_va, win_te = (G.windows_of(d, us, ctx_len) for us in (rest[1:], [rest[0]], test_u))
        healthy = np.array([w["f"] < 0.3 for w in win_tr])
        bank = embed(pipe, np.stack([w["ctx"] for w in win_tr]))[healthy]
        val = embed(pipe, np.stack([w["ctx"] for w in win_va]))
        val_y = (np.array([w["f"] for w in win_va]) > 0.5).astype(int)
        _, (b, k) = G.grid_select(bank, val, val_y)
        s = G.knn_scores(bank[:b], embed(pipe, np.stack([w["ctx"] for w in win_te])), k)
        scores.append(s)
        ys.append((np.array([w["f"] for w in win_te]) > 0.5).astype(int))
    y, s = np.concatenate(ys), np.concatenate(scores)
    out = {"auroc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None, "method": "moment"}
    dst = ROOT / "data" / "external" / (path.stem + "_moment.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(path.stem, out)


if __name__ == "__main__":
    main()
