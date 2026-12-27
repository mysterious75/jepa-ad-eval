"""Adapters for the auxiliary scout datasets: NASA battery, NASA milling.

Battery (patrickfleith/nasa-battery-dataset, cleaned_dataset):
  unit = battery_id, one row per discharge cycle (ordered by start_time),
  features = [Cycle_Capacity (metadata), max temperature, mean voltage,
  discharge duration], context = ambient_temperature (4 levels).
  Label = life fraction f = cycle_order / (cycles of that battery); anomaly f > 0.5.
Milling (NASA milling, mill.mat):
  unit = case, one row per cut, features = summary stats of the six signals,
  context = [DOC, feed, material], label from VB (tool wear): anomaly = VB > 0.5 max
  per unit; also life fraction = cut order / cuts per unit.

Output: data/external/<name>_aux.npz with x, w, unit, t, y (f>0.5), f (life frac).
Usage: python scripts/aux_adapters.py battery|milling
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def battery() -> None:
    base = ROOT / "data" / "external" / "battery" / "cleaned_dataset"
    meta = pd.read_csv(base / "metadata.csv")
    dis = meta[meta["type"] == "discharge"].copy()
    rows = []
    for _, r in dis.iterrows():
        f = base / "data" / r["filename"]
        if not f.exists():
            continue
        d = pd.read_csv(f)
        dur = float(d["Time"].max() - d["Time"].min()) if len(d) > 1 else 0.0
        rows.append({"unit": r["battery_id"], "t": r["start_time"], "temp": r["ambient_temperature"],
                     "cap": r["Capacity"], "tmax": d["Temperature_measured"].max(),
                     "vmean": d["Voltage_measured"].mean(), "dur": dur})
    df = pd.DataFrame(rows).sort_values(["unit", "t"]).reset_index(drop=True)
    df["cycle"] = df.groupby("unit").cumcount()
    df["cycles"] = df.groupby("unit")["cycle"].transform("max") + 1
    df = df[df["cycles"] >= 20].reset_index(drop=True)
    for c in ("cap", "tmax", "vmean", "dur", "temp"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["cap", "tmax", "vmean", "dur", "temp"]).reset_index(drop=True)
    df["f"] = df["cycle"] / (df["cycles"] - 1)
    uids = sorted(df["unit"].unique())
    np.savez_compressed(ROOT / "data" / "external" / "battery_aux.npz",
                        x=df[["cap", "tmax", "vmean", "dur"]].to_numpy(np.float64),
                        w=df[["temp"]].to_numpy(np.float64),
                        unit=df["unit"].map({u: i for i, u in enumerate(uids)}).to_numpy(int),
                        t=df["cycle"].to_numpy(float), f=df["f"].to_numpy(float),
                        y=(df["f"] > 0.5).to_numpy(int), unit_names=np.array(uids))
    print("battery", len(df), "cycles", len(uids), "cells", df["temp"].value_counts().to_dict())


def milling() -> None:
    import scipy.io as sio
    m = sio.loadmat(ROOT / "data" / "external" / "milling" / "mill" / "mill.mat", squeeze_me=True)["mill"]
    sigs = ("smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle")
    xs, ws, units, ts, vbs = [], [], [], [], []
    for i, rec in enumerate(m):
        feats = []
        for s in sigs:
            a = np.abs(np.asarray(rec[s], np.float64))
            feats += [np.log1p(v) for v in (a.mean(), a.std(), a.max())]
        xs.append(feats)
        ws.append([rec["DOC"], rec["feed"], rec["material"]])
        units.append(str(rec["case"]))
        ts.append(rec["time"])
        vbs.append(rec["VB"])
    uids = sorted(set(units))
    unit = np.array([uids.index(u) for u in units], int)
    df = pd.DataFrame({"unit": unit, "t": ts, "vb": vbs})
    df["order"] = df.groupby("unit").cumcount()
    df["n"] = df.groupby("unit")["order"].transform("max") + 1
    df["f"] = df["order"] / (df["n"] - 1)
    vmax = df.groupby("unit")["vb"].transform("max")
    np.savez_compressed(ROOT / "data" / "external" / "milling_aux.npz",
                        x=np.array(xs), w=np.array(ws, np.float64), unit=unit,
                        t=np.array(ts, np.float64), f=df["f"].to_numpy(float),
                        y=(df["vb"] > 0.5 * vmax).to_numpy(int),
                        vb=np.array(vbs, np.float64), unit_names=np.array(uids))
    print("milling", len(m), "cuts", len(uids), "tools", "conditions",
          len(set(map(tuple, np.round(np.array(ws, np.float64), 3)))))


if __name__ == "__main__":
    {"battery": battery, "milling": milling}[sys.argv[1]]()
