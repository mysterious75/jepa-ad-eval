"""Tests for the MSL/SMAP windowing adapter (scripts/night2_prepare_extra.py)."""
from __future__ import annotations

import numpy as np

from scripts.night2_prepare_extra import CONTEXT, FUTURE, _point_labels, _windows


def test_point_labels_inclusive_interval_and_clipping():
    lab = _point_labels(10, [(2, 4), (8, 20)])
    assert lab.tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 1, 1]


def test_windows_labels_and_clear_mask():
    n = CONTEXT + FUTURE + 40
    arr = np.arange(n, dtype=np.float32)[:, None]
    labels = np.zeros(n, dtype=np.int8)
    start_anom = CONTEXT + 5
    labels[start_anom:start_anom + 3] = 1
    w = _windows(arr, labels, stride=10)
    assert w["ctx"].shape[1:] == (CONTEXT, 1)
    assert w["fut"].shape[1:] == (FUTURE, 1)
    for i, s in enumerate(w["start"]):
        fspan = labels[s + CONTEXT:s + CONTEXT + FUTURE]
        cspan = labels[s:s + CONTEXT]
        assert w["y"][i] == int(fspan.any())
        assert w["clear"][i] == int(not cspan.any())
    assert w["y"].sum() > 0
    assert (w["ctx"][0, :, 0] == arr[:CONTEXT, 0]).all()


def test_windows_context_anomaly_marks_unclear():
    n = CONTEXT + FUTURE + 20
    arr = np.zeros((n, 2), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int8)
    labels[CONTEXT - 2] = 1
    w = _windows(arr, labels, stride=5)
    for i, s in enumerate(w["start"]):
        expected = int(s > CONTEXT - 2)
        assert w["clear"][i] == expected, (s, w["clear"][i])
