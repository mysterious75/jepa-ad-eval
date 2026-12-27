"""Data pipeline for C-MAPSS FD001 -> 1D-JEPA windows.

Produces engine-level splits (no leakage), train-only normalization statistics,
healthy-only pretraining windows, and anomaly labels (RUL < 60).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SENSOR_COLUMNS = [f"s{i}" for i in range(1, 22)]
OPERATIONAL_COLUMNS = ["op1", "op2", "op3"]
COLUMNS = ["unit", "cycle"] + OPERATIONAL_COLUMNS + SENSOR_COLUMNS
SPLITS = ("train", "val", "test")

# Ambiguous zone between clearly healthy and clearly anomalous windows.
CLEAR_HEALTHY_RUL = 125


def load_cmapss(path: str | Path) -> pd.DataFrame:
    """Load one C-MAPSS trajectory file (train_FD001.txt or test_FD001.txt)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    df = df.dropna(axis=1, how="all")
    return df.sort_values(["unit", "cycle"]).reset_index(drop=True)


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Remaining useful life per row (last observed cycle of a unit = 0)."""
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = (max_cycle - df["cycle"]).astype(np.int64)
    return df


def assign_engine_splits(
    units: list[int] | np.ndarray,
    n_train: int = 70,
    n_val: int = 15,
    n_test: int = 15,
    seed: int = 42,
) -> dict[int, str]:
    units = np.array(sorted(int(u) for u in units))
    if n_train + n_val + n_test != len(units):
        raise ValueError(
            f"split sizes {n_train}+{n_val}+{n_test} != {len(units)} engines"
        )
    rng = np.random.default_rng(seed)
    shuffled = units.copy()
    rng.shuffle(shuffled)
    mapping: dict[int, str] = {}
    for i, unit in enumerate(shuffled):
        if i < n_train:
            mapping[int(unit)] = "train"
        elif i < n_train + n_val:
            mapping[int(unit)] = "val"
        else:
            mapping[int(unit)] = "test"
    return mapping


def select_features(
    df: pd.DataFrame, std_threshold: float = 0.01
) -> tuple[list[str], list[str]]:
    """Drop near-constant sensor columns; operational settings are kept separately."""
    stds = df[SENSOR_COLUMNS].std()
    kept = [c for c in SENSOR_COLUMNS if stds[c] >= std_threshold]
    dropped = [c for c in SENSOR_COLUMNS if c not in kept]
    return kept, dropped


def assign_condition_clusters(
    conditions: np.ndarray, centers: np.ndarray
) -> np.ndarray:
    """Assign rows to the nearest operating-condition center."""
    conditions = np.asarray(conditions, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    if centers.ndim == 1:
        centers = centers.reshape(1, -1)
    distances = ((conditions[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
    return distances.argmin(axis=1)


def fit_condition_stats(
    df: pd.DataFrame,
    kept: list[str],
    max_conditions: int = 6,
    min_samples: int = 30,
) -> dict[str, Any]:
    """Fit per-operating-condition sensor statistics on training rows only."""
    ops = df[OPERATIONAL_COLUMNS].to_numpy(dtype=np.float64)
    rounded = np.round(ops, 3)
    unique, counts = np.unique(rounded, axis=0, return_counts=True)
    order = np.argsort(-counts)[:max_conditions]
    centers = unique[order]
    assigned = assign_condition_clusters(ops, centers)
    values = df[kept].to_numpy(dtype=np.float64)
    global_mean = values.mean(axis=0)
    global_std = values.std(axis=0)
    global_std = np.where(global_std < 1e-8, 1.0, global_std)
    means, stds, cluster_counts = [], [], []
    for k in range(len(centers)):
        mask = assigned == k
        cluster_counts.append(int(mask.sum()))
        if mask.sum() >= min_samples:
            mean_k = values[mask].mean(axis=0)
            std_k = values[mask].std(axis=0)
        else:
            mean_k, std_k = global_mean, global_std
        std_k = np.where(std_k < 1e-8, 1.0, std_k)
        means.append(mean_k)
        stds.append(std_k)
    return {
        "centers": centers.tolist(),
        "mean": np.stack(means).tolist(),
        "std": np.stack(stds).tolist(),
        "counts": cluster_counts,
    }


def make_windows(
    features: np.ndarray,
    rul: np.ndarray,
    context_len: int,
    future_len: int,
    stride: int,
) -> np.ndarray:
    """Start indices of valid [context | future] windows for one trajectory."""
    n = features.shape[0]
    starts = np.arange(context_len, n - future_len + 1, stride, dtype=np.int64)
    return starts


def build_windows_for_split(
    df: pd.DataFrame,
    units: list[int],
    kept: list[str],
    context_len: int,
    future_len: int,
    stride: int,
    anomaly_rul: int,
    mean: np.ndarray,
    std: np.ndarray,
    condition_stats: dict[str, Any] | None = None,
    condition_mean: np.ndarray | None = None,
    condition_std: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    ctx_list, fut_list, y_list, rul_list, eng_list, cyc_list, cond_list = (
        [], [], [], [], [], [], []
    )
    centers = (
        np.asarray(condition_stats["centers"], dtype=np.float64)
        if condition_stats
        else None
    )
    cluster_mean = (
        np.asarray(condition_stats["mean"], dtype=np.float32)
        if condition_stats
        else None
    )
    cluster_std = (
        np.asarray(condition_stats["std"], dtype=np.float32)
        if condition_stats
        else None
    )
    for unit in units:
        sub = df[df["unit"] == unit].sort_values("cycle")
        raw_sensors = sub[kept].to_numpy(dtype=np.float32)
        if centers is not None and len(centers) > 0:
            assigned = assign_condition_clusters(
                sub[OPERATIONAL_COLUMNS].to_numpy(dtype=np.float64), centers
            )
            x = (raw_sensors - cluster_mean[assigned]) / cluster_std[assigned]
        else:
            x = (raw_sensors - mean) / std
        x = x.astype(np.float32)
        conditions = sub[OPERATIONAL_COLUMNS].to_numpy(dtype=np.float32)
        if condition_mean is not None and condition_std is not None:
            conditions = (conditions - condition_mean) / condition_std
        rul = sub["RUL"].to_numpy(dtype=np.int64)
        cycle = sub["cycle"].to_numpy(dtype=np.int64)
        for t in make_windows(x, rul, context_len, future_len, stride):
            end = t + future_len - 1
            ctx_list.append(x[t - context_len : t])
            fut_list.append(x[t : t + future_len])
            rul_list.append(rul[end])
            y_list.append(int(rul[end] < anomaly_rul))
            eng_list.append(unit)
            cyc_list.append(cycle[end])
            cond_list.append(conditions[end])
    return {
        "ctx": np.stack(ctx_list).astype(np.float32) if ctx_list else np.zeros((0, context_len, len(kept)), np.float32),
        "fut": np.stack(fut_list).astype(np.float32) if fut_list else np.zeros((0, future_len, len(kept)), np.float32),
        "conditions": np.stack(cond_list).astype(np.float32) if cond_list else np.zeros((0, len(OPERATIONAL_COLUMNS)), np.float32),
        "y": np.asarray(y_list, dtype=np.int8),
        "rul": np.asarray(rul_list, dtype=np.int32),
        "engine": np.asarray(eng_list, dtype=np.int16),
        "end_cycle": np.asarray(cyc_list, dtype=np.int16),
    }


def add_clear_mask(split: dict[str, np.ndarray], healthy_rul: int, anomaly_rul: int) -> None:
    rul = split["rul"]
    split["clear"] = ((rul > healthy_rul) | (rul < anomaly_rul)).astype(np.int8)


def build_dataset(config: dict[str, Any]) -> dict[str, Any]:
    cfg = config["data"]
    raw = Path(cfg["raw_dir"]) / f"train_{cfg['subset']}.txt"
    if not raw.exists():
        raise FileNotFoundError(
            f"{raw} not found. Download C-MAPSS (see docs/internal/research/09-datasets-cmapss-mimii.md)."
        )
    out_dir = Path(cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = add_rul(load_cmapss(raw))
    split_file = cfg.get("split_file")
    if split_file and Path(split_file).exists():
        with Path(split_file).open("r", encoding="utf-8") as fh:
            locked = json.load(fh)
        splits = {
            int(unit): name
            for name in SPLITS
            for unit in locked.get(name, [])
        }
        missing = set(int(u) for u in df["unit"].unique()) - set(splits)
        if missing:
            raise ValueError(f"fixed split is missing engines: {sorted(missing)}")
    else:
        splits = assign_engine_splits(
            df["unit"].unique(),
            cfg["train_engines"],
            cfg["val_engines"],
            cfg["test_engines"],
            cfg["split_seed"],
        )
    df["split"] = df["unit"].map(splits)

    train_df = df[df["split"] == "train"]
    kept, dropped = select_features(train_df, cfg["constant_std"])
    mean = train_df[kept].mean().to_numpy(dtype=np.float64).astype(np.float32)
    std = train_df[kept].std().to_numpy(dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    per_regime = bool(cfg.get("per_regime_normalization", True))
    condition_stats = fit_condition_stats(train_df, kept) if per_regime else None
    condition_mean = train_df[OPERATIONAL_COLUMNS].mean().to_numpy(dtype=np.float32)
    condition_std = train_df[OPERATIONAL_COLUMNS].std().to_numpy(dtype=np.float32)
    condition_std = np.where(condition_std < 1e-8, 1.0, condition_std).astype(np.float32)

    counts: dict[str, dict[str, int]] = {}
    for split_name in SPLITS:
        units = sorted(int(u) for u in df.loc[df["split"] == split_name, "unit"].unique())
        out = build_windows_for_split(
            df, units, kept,
            cfg["context_len"], cfg["future_len"], cfg["stride"],
            cfg["anomaly_rul"], mean, std,
            condition_stats=condition_stats,
            condition_mean=condition_mean,
            condition_std=condition_std,
        )
        add_clear_mask(out, cfg["healthy_rul"], cfg["anomaly_rul"])
        np.savez_compressed(out_dir / f"{split_name}.npz", **out)
        counts[split_name] = {
            "engines": len(units),
            "windows": int(len(out["y"])),
            "anomalous": int(out["y"].sum()),
            "healthy": int((out["rul"] > cfg["healthy_rul"]).sum()),
        }

    meta = {
        "subset": cfg["subset"],
        "features": kept,
        "dropped_features": dropped,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "condition_features": OPERATIONAL_COLUMNS,
        "condition_mean": condition_mean.tolist(),
        "condition_std": condition_std.tolist(),
        "condition_stats": condition_stats,
        "per_regime_normalization": per_regime,
        "context_len": cfg["context_len"],
        "future_len": cfg["future_len"],
        "stride": cfg["stride"],
        "healthy_rul": cfg["healthy_rul"],
        "anomaly_rul": cfg["anomaly_rul"],
        "split_engines": {k: sorted(u for u, s in splits.items() if s == k) for k in SPLITS},
        "counts": counts,
    }
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def load_split(split: str, processed_dir: str | Path = "data/processed") -> dict[str, np.ndarray]:
    with np.load(Path(processed_dir) / f"{split}.npz") as data:
        return {k: data[k] for k in data.files}


def load_metadata(processed_dir: str | Path = "data/processed") -> dict[str, Any]:
    with (Path(processed_dir) / "metadata.json").open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build C-MAPSS FD001 windows for 1D-JEPA")
    parser.add_argument("--config", default="configs/jepa_fd001.yaml")
    args = parser.parse_args()
    from src.config import load_config

    meta = build_dataset(load_config(args.config))
    print(json.dumps(meta["counts"], indent=2))


if __name__ == "__main__":
    main()
