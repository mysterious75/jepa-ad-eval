"""Guards for the generated README/site benchmark tables."""
from __future__ import annotations

from scripts.generate_readme_table import comparison_rows, format_comparison, legacy_rows

BASELINE_COLUMNS = (
    "random_encoder",
    "healthy_mean_or_selfn",
    "isolation_forest",
    "lstm_ae",
)


def _comparison_for(dataset: str, comps: list[dict]) -> dict:
    for row in comps:
        if row["dataset"] == dataset:
            return row
        if dataset == "SMD" and row["dataset"].startswith("SMD"):
            return row
    raise AssertionError(f"no comparison row for {dataset}")


def test_best_cheap_is_at_least_every_comparison_baseline() -> None:
    """Fail if comparison_rows contains a stronger baseline than listed best-cheap."""
    comps = comparison_rows()
    for row in legacy_rows():
        comp = _comparison_for(row["dataset"], comps)
        for key in BASELINE_COLUMNS:
            value = comp.get(key)
            if value is None:
                continue
            if abs(value - row["winner_auroc"]) <= 1e-12:
                # This column is the reported winner (e.g. isolation forest on PRONOSTIA-full).
                continue
            assert row["best_cheap_auroc"] + 1e-12 >= value, (
                f"{row['dataset']}: comparison_rows {key}={value} is stronger than "
                f"best_cheap={row['best_cheap_auroc']} ({row['best_cheap_label']})"
            )


def test_cmapss_best_cheap_is_posthoc_healthy_mean() -> None:
    rows = {r["dataset"]: r for r in legacy_rows()}
    comps = {r["dataset"]: r for r in comparison_rows()}
    for dataset in ("C-MAPSS FD002", "C-MAPSS FD004"):
        row = rows[dataset]
        assert row["best_cheap"] == "healthy_mean_last_row"
        assert "POST-HOC" in row["best_cheap_label"]
        assert "UNVERIFIED" in row["best_cheap_label"]
        assert abs(row["best_cheap_auroc"] - comps[dataset]["healthy_mean_or_selfn"]) <= 1e-12
    assert rows["C-MAPSS FD002"]["margin"] < 0
    assert rows["C-MAPSS FD004"]["margin"] > 0
    assert rows["C-MAPSS FD002"]["margin_ci"][0] <= 0 <= rows["C-MAPSS FD002"]["margin_ci"][1]
    assert rows["C-MAPSS FD004"]["margin_ci"][0] > 0


def test_historical_healthy_means_are_not_presented_as_verified_winners() -> None:
    table = format_comparison(comparison_rows())
    fd002 = next(line for line in table.splitlines() if "C-MAPSS FD002" in line)
    fd004 = next(line for line in table.splitlines() if "C-MAPSS FD004" in line)
    assert "0.9266†" in fd002 and "**0.9266**" not in fd002
    assert "0.9566†" in fd004
