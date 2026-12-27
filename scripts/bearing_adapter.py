"""Bearing run-to-failure adapter (FEMTO/PRONOSTIA, XJTU-SY).

Per-snapshot condition indicators (documented feature set, frozen before any
model is evaluated): for each vibration channel
  rms, std, kurtosis, skewness, peak (max abs), p2p, crest (peak/rms)
The sequence of these features per bearing is the time series every method sees.

Output: data/external/bearings_<dataset>.npz
  feat (n, c*7), unit (n,), snapshot index t (n,), cond (n,) speed/load condition id.

Usage: python scripts/bearing_adapter.py pronostia|xitu [--file-stride N]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATS = ("rms", "std", "kurt", "skew", "peak", "p2p", "crest")


def snap_feats(a: np.ndarray) -> np.ndarray:
    a = a - a.mean(0, keepdims=True)
    sd = a.std(0) + 1e-12
    rms = np.sqrt((a ** 2).mean(0))
    peak = np.abs(a).max(0)
    m4 = (a ** 4).mean(0)
    kurt = m4 / (sd ** 4) - 3.0
    skew = (a ** 3).mean(0) / sd ** 3
    p2p = a.max(0) - a.min(0)
    return np.stack([rms, sd, kurt, skew, peak, p2p, peak / (rms + 1e-12)], 1)


def read_snap(path: Path) -> np.ndarray:
    with open(path) as fh:
        head = fh.readline()
    sep = ";" if ";" in head else ","
    header = 0 if head and head[0].isalpha() else None
    d = pd.read_csv(path, sep=sep, header=header)
    d = d.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    return d.to_numpy(np.float64)[:, -2:]


read_xjtu_csv = read_snap
read_pronostia_csv = read_snap


def main() -> None:
    ds = sys.argv[1]
    stride = 1
    if "--file-stride" in sys.argv:
        stride = int(sys.argv[sys.argv.index("--file-stride") + 1])
    feats, units, times, conds = [], [], [], []
    if ds in ("xjtu", "xjtu10"):
        base = ROOT / "data" / "external" / "xjtu" if ds == "xjtu" else ROOT / "data" / "external" / "xjtu_z" / "ext"
        cond_dirs = sorted(d for d in base.iterdir() if d.is_dir())
        for ci, cd in enumerate(cond_dirs):
            for bd in sorted(d for d in cd.iterdir() if d.is_dir()):
                files = sorted((f for f in bd.iterdir() if f.suffix == ".csv"),
                               key=lambda f: int(f.stem))
                for t, f in enumerate(files[::stride]):
                    x = read_xjtu_csv(f)
                    feats.append(snap_feats(x).ravel())
                    units.append(bd.name)
                    times.append(t)
                    conds.append(ci)
    elif ds == "pronostia":
        base = ROOT / "data" / "external" / "pronostia" / "Pronostia Femto Dataset"
        for bd in sorted(d for d in base.iterdir() if d.is_dir()):
            files = sorted(bd.glob("acc_*.csv"))
            cond = int(bd.name.split("_")[0].replace("Bearing", ""))
            for t, f in enumerate(files[::stride]):
                x = read_pronostia_csv(f)
                feats.append(snap_feats(x).ravel())
                units.append(bd.name)
                times.append(t)
                conds.append(cond - 1)
    elif ds == "pronostia_full":
        base = ROOT / "data" / "external" / "pronostia_full" / "ieee-phm-2012-data-challenge-dataset-master"
        dirs = []
        for sub in ("Learning_set", "Full_Test_Set"):
            dirs += sorted((base / sub).iterdir())
        for bd in dirs:
            files = sorted(bd.glob("acc_*.csv"))
            cond = int(bd.name.split("_")[0].replace("Bearing", ""))
            for t, f in enumerate(files[::stride]):
                x = read_snap(f)
                feats.append(snap_feats(x).ravel())
                units.append(bd.name)
                times.append(t)
                conds.append(cond - 1)
    else:
        raise SystemExit("dataset must be pronostia, pronostia_full or xjtu")
    uids = sorted(set(units))
    unit = np.array([uids.index(u) for u in units], int)
    out = ROOT / "data" / "external" / f"bearings_{ds}.npz"
    np.savez_compressed(out, feat=np.array(feats), unit=unit, t=np.array(times),
                        cond=np.array(conds), unit_names=np.array(uids),
                        feat_names=np.array([f"{ch}_{f}" for ch in ("h", "v") for f in FEATS]))
    print("saved", out, np.array(feats).shape, "units", len(uids),
          "conds", np.bincount(np.array(conds)))


if __name__ == "__main__":
    main()
