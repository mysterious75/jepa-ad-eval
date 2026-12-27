# Model card: distance-to-healthy detector

Artifact: `src/detectors/distance.py` (`DistanceDetector`), demo `scripts/night5_detector_demo.py`,
saved example `data/exports/distance_detector_fd002.npz(.meta.json)`.

## What it is
A numpy-only kNN detector: standardize windows, keep a curated healthy bank (default
500 windows), score by mean distance to the k nearest healthy references (optional
distance weighting, optional per-regime banks). No training, no GPU, deterministic.

## Intended use
Window-level anomaly scoring and engine-level alerting for degradation monitoring
(C-MAPSS-style multi-sensor trajectories; the interface is generic tabular windows).
Use as a baseline or a cheap first-line detector, or as the alerting layer in front
of a heavier model.

## Measured performance (this repo's locked protocol, test engines)
- FD002 windows: AUROC 0.841 (raw future-window kNN, bank 500, k5); JEPA-based
  variant at the same setting 0.893 (night4_confirm.json).
- FD004: raw 0.811; JEPA bank500 0.920.
- FD001 holdout: raw 0.957.
- Latency: 44 +- 4 ms per 1000 windows against a 500-window bank (single CPU core;
  10 clean runs: 39.7-52.4 ms; earlier runs ranged 27-58 ms),
  bank memory 1.5 MB at 1600 features. Fit < 1 s.

## Limits (honest)
- C-MAPSS data is simulated; absolute AUROCs do not transfer to real fleets.
- With the 99.5th-percentile val threshold the alerter is conservative: on FD002 it
  detected 3/40 test engines (raw) and 1/40 (with trend+debounce), 0 false alarms per
  engine, median delay 59 cycles after onset. Lower thresholds trade false alarms
  for earlier detection.
- Window AUROC is not detection quality: per-engine delay/false alarms are reported
  separately and are the numbers to trust for alerting.
- The bank must come from healthy windows only (`rul > 125` here); contamination by
  near-failure windows silently degrades the score.
- Regime-aware banks help only if conditions are available at scoring time.

## Alerting layer
`src/alerting/verify.py`: persistence (N consecutive hits), hysteresis (clear
threshold), and an optional monotone-trend gate. Evaluated against the raw
window-level alert; treated as exploratory.

## Variant: conditional-residual detector (Night 8)

Artifact: `src/detectors/residual.py` (`ResidualDetector`), benchmark JSON
`data/processed_fd002/physics/residual_detector_bench.json`.

What it is: fit on healthy windows only - sensor standardization, per-regime sensor
means as a function of the operating settings (nearest of 6 regime centers), and a
healthy residual bank (default 100, k 20). Score = mean euclidean distance to the k
nearest bank residuals. Inference is numpy-only; sklearn is used only at fit time.

Measured performance (fresh folds, pooled): FD002 AUROC 0.9235 over 5 folds,
FD004 0.9695 over 2 folds - above JEPA (0.847 / 0.861), random encoder (0.760 / 0.866)
and raw kNN (0.746 / 0.784) with paired engine-bootstrap CIs excluding zero
(docs/PHYSICS_REPORT.md). Latency: 35.0 +- 3.1 ms for 4209 windows (10 clean runs,
29.5-39.7 ms), peak memory 10.9 MB.

API: fit(sensors, settings), predict_score(sensors, settings), residual(...),
context_warning(settings) -> {"out_of_hull_fraction", "warn", "radius"} (flags
operating settings outside the fitted envelope), save(dir)/load(dir).

Limits (honest): needs the operating settings at scoring time and is brittle to
their misspecification (1% noise already costs ~0.14 AUROC, a missing channel
collapses it to chance - docs/AUDIT2_REPORT.md); C-MAPSS is simulated
and per-regime means assume regimes are represented in the healthy fit data; the
bank/k defaults came from fold-level val selection (100-500 and k 20 varied), not a
universal optimum; no real-world validation.

## Scope after the scout run (2026-12-23)

Context conditioning is a C-MAPSS-scoped advantage. On N-CMAPSS (corrected bank) the
residual detector is 0.941 vs raw 0.945 and random encoder 0.958; on XJTU-SY, PRONOSTIA,
NASA battery and NASA milling no context-conditioned variant beat the best cheap
baseline (self-baseline on bearings, random encoder on battery, MiniRocket on milling).
Do not deploy the context-conditioned residual where operating context may be
misspecified - the held-out-regime probe drops to 0.59. See docs/SCOUT_REPORT.md.
