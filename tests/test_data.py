import numpy as np

from src.data_pipeline import (
    OPERATIONAL_COLUMNS,
    add_clear_mask,
    add_rul,
    assign_engine_splits,
    build_windows_for_split,
    fit_condition_stats,
    make_windows,
    select_features,
)
import pandas as pd
from src.data_pipeline import COLUMNS


def synthetic_df(n_engines: int = 4, n_cycles: int = 50, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, n_engines + 1):
        for cycle in range(1, n_cycles + 1):
            row = {"unit": unit, "cycle": cycle, "op1": 0.0, "op2": 0.0, "op3": 100.0}
            for j in range(1, 22):
                row[f"s{j}"] = float(rng.normal()) + (0.1 * cycle if j == 2 else 0.0)
            rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def test_add_rul_counts_down_to_zero():
    df = add_rul(synthetic_df(n_engines=1, n_cycles=5))
    assert df["RUL"].tolist() == [4, 3, 2, 1, 0]


def test_engine_splits_are_disjoint_and_deterministic():
    units = list(range(1, 11))
    a = assign_engine_splits(units, 5, 2, 3, seed=7)
    b = assign_engine_splits(units, 5, 2, 3, seed=7)
    assert a == b
    groups = {s: {u for u, v in a.items() if v == s} for s in ("train", "val", "test")}
    assert len(groups["train"]) == 5 and len(groups["val"]) == 2 and len(groups["test"]) == 3
    assert not (groups["train"] & groups["val"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["val"] & groups["test"])


def test_select_features_drops_constants():
    df = synthetic_df()
    df["s1"] = 1.0
    kept, dropped = select_features(df, std_threshold=0.01)
    assert "s1" in dropped
    assert "s2" in kept
    assert all(op not in kept for op in OPERATIONAL_COLUMNS)


def test_condition_stats_are_fitted_separately():
    df = synthetic_df(n_engines=4, n_cycles=50)
    df.loc[df["unit"] > 2, "op3"] = 200.0
    stats = fit_condition_stats(df, kept=["s2", "s3"], max_conditions=6, min_samples=2)
    assert len(stats["centers"]) == 2
    assert len(stats["mean"]) == len(stats["std"]) == 2
    assert sum(stats["counts"]) == len(df)


def test_make_windows_count():
    starts = make_windows(np.zeros((50, 3)), np.zeros(50), context_len=10, future_len=5, stride=5)
    assert starts.tolist() == [10, 15, 20, 25, 30, 35, 40, 45]


def test_build_windows_shapes_labels_and_normalization():
    df = add_rul(synthetic_df(n_engines=2, n_cycles=50))
    kept = ["s2", "s3"]
    mean = df[kept].mean().to_numpy()
    std = df[kept].std().to_numpy()
    out = build_windows_for_split(
        df, units=[1, 2], kept=kept, context_len=10, future_len=5, stride=5,
        anomaly_rul=60, mean=mean, std=std,
    )
    assert out["ctx"].shape[1:] == (10, 2)
    assert out["fut"].shape[1:] == (5, 2)
    assert out["ctx"].shape[0] == out["fut"].shape[0] == out["y"].shape[0]
    assert out["conditions"].shape == (out["y"].shape[0], 3)
    assert np.array_equal(out["y"].astype(bool), (out["rul"] < 60))
    normalized = out["ctx"].reshape(-1, 2)
    assert abs(float(normalized.mean())) < 0.2
    assert abs(float(normalized.std()) - 1.0) < 0.2


def test_build_windows_uses_per_regime_normalization():
    df = add_rul(synthetic_df(n_engines=2, n_cycles=50))
    shifted = df["unit"] == 2
    df.loc[shifted, "op3"] = 200.0
    df.loc[shifted, "s2"] = df.loc[shifted, "s2"] * 10.0 + 50.0
    kept = ["s2", "s3"]
    stats = fit_condition_stats(df, kept, max_conditions=6, min_samples=5)
    assert len(stats["centers"]) == 2
    mean = df[kept].mean().to_numpy()
    std = df[kept].std().to_numpy()
    common = dict(
        kept=kept, context_len=10, future_len=5, stride=5, anomaly_rul=60,
        mean=mean, std=std,
    )
    with_regimes = build_windows_for_split(df, units=[1, 2], condition_stats=stats, **common)
    without = build_windows_for_split(df, units=[1, 2], **common)
    unit2 = with_regimes["engine"] == 2
    with_mean = float(with_regimes["ctx"][unit2][:, :, 0].mean())
    without_mean = float(without["ctx"][unit2][:, :, 0].mean())
    assert abs(with_mean) < 0.6
    assert abs(without_mean) > abs(with_mean) + 0.5


def test_clear_mask():
    split = {"rul": np.array([200, 100, 30], dtype=np.int32)}
    add_clear_mask(split, healthy_rul=125, anomaly_rul=60)
    assert split["clear"].tolist() == [1, 0, 1]


def test_real_processed_data_has_no_leakage():
    from pathlib import Path
    if not Path("data/processed/metadata.json").exists():
        return
    from src.data_pipeline import load_metadata
    meta = load_metadata()
    sets = {k: set(v) for k, v in meta["split_engines"].items()}
    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])
    assert meta["counts"]["train"]["engines"] == 70
    assert meta["counts"]["val"]["engines"] == 15
    assert meta["counts"]["test"]["engines"] == 15
