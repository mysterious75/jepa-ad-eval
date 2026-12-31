# SKAB guarded recalibration: exploratory comparison protocol

This protocol was written before scoring the SKAB `valve1`/`valve2` runs in
this experiment. It is an internally documented exploratory plan, not an
external preregistration or pristine, independent validation. SKAB has already
been inspected in this project, all its runs use one laboratory testbed, and
the preceding schema audit inspected label and timestamp summaries.

## Boundaries established by the audit

The local revision is `b2c0d46c2971dcbfe71e26087b6d231998bb91c2`; see
`docs/SKAB_CONTEXT_AUDIT.md`. The separate 9,405-row normal-mode file contains
no anomaly labels, so its source description is an assumption rather than an
independent verification of every point. `other/5.csv` shares 572 identical
rows with that reference and is excluded. No `other/` data are used in this
comparison. SKAB does not contain a verified separate label for harmless
operating-condition changes in the inspected local files.

Use the chronologically later 16 `valve1` runs for exploratory development
reporting and the four still-later `valve2` runs as a within-testbed held-out
**intervention group**. The source describes inlet and outlet valve experiments
respectively. Do not use the four `valve2` labels to tune any parameter. This is
not a holdout of unseen physical machines: all runs use one rig, and four
held-out events are too few for a strong generalization claim. Verify every
run starts after the reference ends; verify `valve1` ends before `valve2`
starts. Abort rather than silently include a chronology violation.

## Inputs and fixed choices

- Fit the existing `TemporalGuard` on the first 70% of the normal-mode file;
  use the remaining 30% for calibration. Its forecast-error component at `t`
  uses the current and immediately preceding observations, not later data.
- Use the same last 1,000 available calibration **forecast-error scores** for
  all policies. A fixed upper threshold is their 99.5th percentile (`higher`
  convention). All nominal thresholds target 0.5%, but the actual false-alert
  rate under shift is not guaranteed to be 0.5%.
- Compare exactly three policies, with parameters fixed before the run:
  1. **Fixed:** alert when the forecast score exceeds the fixed threshold.
  2. **W1 wrapper:** the pinned IBM `AdaptiveWeightedConformalScoreWrapper`
     from commit `4033eaee2c5548016bdb7b19f4ab60e4e0971532`, fitted on those
     1,000 scores and applied sequentially to the same scalar forecast errors.
     Use `false_alarm=0.005`, rolling window 1,000, `stride=1`,
     `n_batch_update=10`, `epochs=1`, learning rate 0.001 and proximity prior;
     alert for `p < 0.005`. The key is explicitly **`epochs`**, not
     `n_epochs`. This is the official scoring component with our scalar scores,
     not a reproduction of IBM's foundation forecaster or full W1-ACAS pipeline.
  3. **Guarded rolling quantile:** start from the same 1,000 scores/threshold.
     Treat a current observation as eligible for a threshold update only if its
     context is reference-supported and its score is not already an alert.
     Decide using the previous threshold, then append the score and update the
     rolling 1,000-score 99.5th percentile. A non-finite score, missing sensor or
     unsupported context returns `unknown` and does not update the buffer.
     This is a simple experimental comparator, not a novel or proven-safe
     adaptation rule: an undetected fault may still enter the buffer, and
     censoring updates can bias the threshold.
- For the guarded policy only, use measured `Current` and `Voltage` as a
  **heuristic reference-support check**, not ground-truth operating modes.
  Standardize them using reference-only robust statistics. Fit a five-neighbour
  reference bank of 512 reference rows using seed 0; the support cutoff is the
  99.5th percentile of the mean five-neighbour distances on the same 1,000
  calibration timestamps. A fault can alter these sensors and be called
  unknown; unknown is not a diagnosis or an automatic normal result.
- No model or threshold is fitted using `valve1` or `valve2` anomaly labels.
  Each test run starts with a fresh copy of the calibration state. The audit
  found three gaps over two seconds in `valve1` and one in `valve2`. At the
  first recorded observation after such a gap, mark the score `unknown` and
  make no updates; at later available points resume in observed order. The
  W1 wrapper retains its previous state but does not receive the unavailable
  score; there is no synthetic data inserted for missing time. All delay and
  alert-rate metrics are in recorded observations, not guaranteed seconds.

## Metrics and decision rule

For each run and category, report: label-zero alert points per 1,000 label-zero
observations; labelled-anomaly-point recall over **all** anomaly points;
events with at least one alert, detection delay on alerted events; and unknown
point/event counts. Report which labelled anomalies were admitted into the
guarded update buffer **retrospectively**, solely using evaluation labels; the
policy itself never receives labels. An `unknown` during a labelled anomaly is
not an alert or a correct detection. Report `alert-or-unknown` as a separate
triage measure if useful, never as alert recall.

`anomaly=0` means not labelled anomalous in this benchmark; it does not prove
that an observation is a benign operating shift. These results cannot establish
the ability to distinguish harmless unseen regimes from real faults. Do not
optimize a model or reporting choice on the `valve2` results; any later change
is a new exploratory experiment and needs new holdout data. No point-adjusted
F1, test-best threshold, or claim of production/early-warning performance.

The subsequent exploratory execution and its limitations are reported in
[SKAB_GUARDED_RESULTS.md](SKAB_GUARDED_RESULTS.md).
