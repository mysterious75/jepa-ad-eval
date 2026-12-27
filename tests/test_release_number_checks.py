from scripts.check_headline_numbers import run_checks
from pathlib import Path
import json


def test_explicit_headline_sources_are_paper_consistent():
    rows = run_checks()
    assert len(rows) >= 10
    assert any(row[0] == "Non-C-MAPSS deployable margin" and row[2].endswith("review_recompute.json") for row in rows)
    assert any(row[0] == "FD004 plain random AUROC" and row[2].endswith("infofair_pooled.json") for row in rows)
    assert any(row[0] == "FD004 healthy-mean last-row baseline" and row[1] == "0.9566" for row in rows)


def test_fd004_ordering_is_not_reversed_in_manuscript():
    root = Path(__file__).resolve().parents[1]
    plain = json.loads((root / "data/processed_fd002/audit2/infofair_pooled.json").read_text())["fd004"]["methods"]
    assert plain["rndenc__plain"]["auroc"] > plain["jepa__plain"]["auroc"]
    tex = (root / "paper_icphm/main.tex").read_text(encoding="utf-8")
    assert "On FD004 random exceeds JEPA" in tex
    assert "0.8021 $>$ random encoder" not in tex
