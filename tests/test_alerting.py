import numpy as np
import torch

from src.alerting.alert_manager import AlertConfig, AlertManager


def make_config(tmp_path, **overrides) -> AlertConfig:
    base = dict(
        alert_threshold=0.8,
        clear_threshold=0.5,
        consecutive_hits=3,
        consecutive_clears=2,
        cooldown_seconds=0.0,
        output_jsonl=str(tmp_path / "alerts.jsonl"),
    )
    base.update(overrides)
    return AlertConfig(**base)


def test_debounce_fires_exactly_one_alert(tmp_path):
    received = []
    mgr = AlertManager(make_config(tmp_path), channels=[received.append])
    events = []
    for score in [0.1, 0.9, 0.85, 0.9, 0.95, 0.99, 0.97]:
        events += mgr.process("E1", score)
    alerts = [e for e in events if e["event"] == "alert"]
    assert len(alerts) == 1
    assert len(received) == 1


def test_hysteresis_clear(tmp_path):
    mgr = AlertManager(make_config(tmp_path))
    events = []
    for score in [0.9, 0.9, 0.9, 0.6, 0.6, 0.4, 0.3]:
        events += mgr.process("E1", score)
    kinds = [e["event"] for e in events]
    assert kinds == ["alert", "clear"]


def test_no_alert_below_consecutive_hits(tmp_path):
    mgr = AlertManager(make_config(tmp_path))
    events = []
    for score in [0.9, 0.9, 0.1, 0.9, 0.9]:
        events += mgr.process("E1", score)
    assert events == []


def test_cooldown_blocks_realert(tmp_path):
    now = [0.0]
    mgr = AlertManager(
        make_config(tmp_path, consecutive_hits=1, consecutive_clears=1, cooldown_seconds=3600),
        clock=lambda: now[0],
    )
    assert len(mgr.process("E1", 0.9)) == 1
    assert mgr.process("E1", 0.9) == []
    assert len(mgr.process("E1", 0.1)) == 1
    assert mgr.process("E1", 0.9) == []
    now[0] = 4000.0
    assert len(mgr.process("E1", 0.9)) == 1


def test_event_written_to_jsonl(tmp_path):
    path = tmp_path / "alerts.jsonl"
    mgr = AlertManager(make_config(tmp_path, consecutive_hits=1))
    mgr.process("E7", 0.99)
    content = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(content) == 1 and "E7" in content[0]


def test_invalid_thresholds_rejected():
    try:
        AlertConfig(alert_threshold=0.5, clear_threshold=0.8)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
