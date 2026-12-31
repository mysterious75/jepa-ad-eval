# SKAB guarded recalibration: exploratory results

Date: 2026-12-31. The locally documented [protocol](SKAB_GUARDED_PROTOCOL.md)
was written before these runs were scored. This is a single exploratory
within-testbed comparison, not an external preregistration, independent
reproduction of IBM's full pipeline, or evidence of production readiness.

## Main result

**None of the three policies establishes a satisfactory operating point.** The
fixed forecast-error policy alerts on almost every labelled-normal observation.
The guarded policy reports fewer labelled-normal alerts partly by returning
`unknown`, and makes **zero** calibration updates in either group. The IBM
scalar-score wrapper has far fewer labelled-normal alerts but flags only about
2–3% of labelled anomaly points. Event coverage alone conceals these tradeoffs.

All rates below pool points within each group; they are not averages of per-run
rates. `Normal` means `anomaly=0` in SKAB, not a verified benign regime change.
Unknown observations remain in both the normal and anomaly denominators.

| Group | Policy | Label-zero alerts / 1,000 label-zero points | Anomaly-point recall | Events with an alert | Median delay on alerted events, observations | Unknown, all points |
|---|---|---:|---:|---:|---:|---:|
| valve1, development | Fixed | 998.57 | 99.97% | 16 / 16 | 0 | 19 / 18,160 (0.10%) |
| valve1, development | IBM W1 wrapper | 37.13 | 2.62% | 15 / 16 | 39 | 19 / 18,160 (0.10%) |
| valve1, development | Guarded | 619.95 | 61.59% | 16 / 16 | 0 | 6,927 / 18,160 (38.14%) |
| valve2, intervention holdout | Fixed | 998.57 | 99.93% | 4 / 4 | 0 | 5 / 4,312 (0.12%) |
| valve2, intervention holdout | IBM W1 wrapper | 41.86 | 2.11% | 4 / 4 | 19.5 | 5 / 4,312 (0.12%) |
| valve2, intervention holdout | Guarded | 608.94 | 62.56% | 4 / 4 | 2 | 1,661 / 4,312 (38.52%) |

The guarded policy labelled **2,423 of 6,309** `valve1` anomaly points and
**568 of 1,517** `valve2` anomaly points as unknown. Unknown occurred during all
16 and all four events, respectively, though no event was entirely unknown.
No guarded update occurred at all, so the zero labelled-fault updates do **not**
demonstrate selective safe adaptation. In this run all of its scored points
were alerts. The reduction versus the fixed policy is therefore attributable to
abstaining on observations, not successful recalibration.

The fixed policy's apparent perfect event coverage and near-zero delays are
uninformative about useful failure warning when it was already alerting almost
continuously on label-zero points. W1's 15/16 and 4/4 event counts mean only that
at least one point in each counted interval was alerted; they do not imply
sustained fault detection. The W1 comparator updates on subsequent available
scores without anomaly labels. This experiment does not isolate the causes of
its difference from the fixed policy or establish a general property of W1-ACAS.

## What was compared

- The 9,405-row anomaly-free reference was split chronologically: 6,583 fit
  rows and 2,822 calibration rows. Every policy started from the same last
  1,000 available calibration forecast-error scores.
- Fixed and guarded policies started at the same 99.5th-percentile threshold;
  W1 used `false_alarm=0.005` and `p < 0.005`. These are matching nominal
  settings, not a guarantee of identical achieved false-alarm rates.
- The pinned IBM `AdaptiveWeightedConformalScoreWrapper` received the same
  scalar TemporalGuard one-step forecast errors, with `epochs=1` and `stride=1`.
  Prefix-invariance and batch-versus-pointwise checks passed on a finite probe.
  This does not reproduce IBM's forecasting model or complete pipeline, and
  does not prove causality for every possible input.
- The guarded policy uses the mean distance to five nearest reference points
  in standardized measured `Current`/`Voltage` space. These are heuristic
  features, not verified operating-mode labels. Supported non-alert scores
  would be appended only after scoring; no such updates happened here.
- Each test run starts with fresh calibration state. The first point in a run
  and the first point after a timestamp gap over two seconds are `unknown` and
  cause no update. Gaps are not filled, and delays count recorded observations,
  not guaranteed seconds. Missing test sensors likewise make the affected
  point and the following forecast point unknown; this release's inspected
  valve runs contained no missing sensor values. `other/` was excluded; see the
  [data audit](SKAB_CONTEXT_AUDIT.md) for its reference overlap.

The 16 `valve1` runs and four later `valve2` runs all come from one rig. The
four-event `valve2` intervention group is not a holdout of an unseen physical
machine; the dataset and its label/timestamp summaries were already inspected.
There is no verified harmless-shift label in the inspected data. Neither high
event counts nor these point estimates establish generalization or distinguish
harmless unseen operating conditions from faults.

The local run used Python 3.13.5, CPU PyTorch 2.11.0, NumPy 2.4.4, pandas 3.0.3
and scikit-learn 1.8.0. The IBM checkout declares a scikit-learn constraint
below 1.8, so this was **not** a clean environment matching its dependency
specification. Reported scoring time in the local artifact was about 48 seconds
after module import; it is not a production latency benchmark.

## Reproduction

Requires clean tracked checkouts of SKAB revision
`b2c0d46c2971dcbfe71e26087b6d231998bb91c2` and IBM `granite-tsfm` revision
`4033eaee2c5548016bdb7b19f4ab60e4e0971532`, plus their needed dependencies.
The input and output paths can be changed; the evaluator refuses to overwrite
an existing output. Check dataset and dependency terms separately before
redistributing data or results.

```bash
python -m pytest tests/test_guarded_recalibration.py tests/test_skab_context_audit.py -q
python scripts/evaluate_guarded_skab.py --skab /path/to/SKAB --ibm-checkout /path/to/granite-tsfm --output reports/local/skab_guarded/new_result.json
```

The actual local aggregate and per-run counts are in the git-ignored
`reports/local/skab_guarded/frozen_comparison.json`; raw observations and
per-point scores are not included in that artifact.
After correcting missing-sensor handling, a repeat on the same data and
environment produced the same group-level metrics; its local output is
`reports/local/skab_guarded/frozen_comparison_repeat.json`. This is a
repeatability check, not an independent replication.

## Follow-up: diagnosis and run-local commissioning

Date: 2026-12-31 (same day, after the comparison above). This follow-up was
motivated by diagnosing *why* the fixed policy alerted on nearly every
label-zero point.

**Diagnosis.** The anomaly-free reference and the valve runs are in different
operating regimes. Label-zero medians in `valve1` differ from the reference-fit
medians by about −40 IQRs (Accelerometer1RMS), −34 IQRs (Accelerometer2RMS),
−21 IQRs (Temperature) and −35 IQRs (Volume Flow RateRMS); Current and
Thermocouple shift by roughly −3 IQRs, while Pressure and Voltage barely move.
A reference-calibrated threshold therefore cannot transfer. Within a run,
however, the global fusion score still ranks labelled anomaly points above
label-zero points (mean within-run AUROC 0.873 on `valve1`): the ranking
signal exists, the threshold location does not transfer across regimes.

**Trailing-baseline centring (negative result).** `AdaptiveTemporalGuard`
(`src/detectors/adaptive_guard.py`) centres each sensor by the median of its
own recent past (window 512). On `valve1` this removed false alerts
(0.59 label-zero alerts per 1,000) but also removed the faults (anomaly-point
recall 1.9%, 3/16 events): SKAB faults are sustained deviations from the
run's starting regime, which a trailing median absorbs. It is retained as a
tested negative result, not used for the headline below.

**Run-local commissioning.** `CommissionedGuard`
(`src/detectors/commissioned_guard.py`) keeps the global TemporalGuard
scores but commissions the threshold from the run itself: the first 200
available points are assumed normal, reported `unknown`, and their fusion
99.5th percentile (`higher`) becomes the threshold. No labels are used.
Parameters were frozen after the `valve1` diagnostic; `valve2` was then
evaluated once with the same settings. Reproduce with
`python scripts/evaluate_commissioned_skab.py` (aggregate/per-run counts in
git-ignored `reports/local/skab_commissioned/results.json`), or score your
own CSVs with `scripts/temporal_guard_csv.py --commission-points 200`.

| Group | Label-zero alerts / 1,000 | Anomaly-point recall | Events with an alert | Median delay, observations | Unknown |
|---|---:|---:|---:|---:|---:|
| valve1, development | 7.85 | 52.6% | 16 / 16 | 30 | 3,219 / 18,160 (17.7%) |
| valve2, evaluated once after freezing | 5.37 | 43.7% | 4 / 4 | 24.5 | 805 / 4,312 (18.7%) |

Almost all unknowns are the 200-point commissioning warm-up per run; only
2 (`valve1`) and 1 (`valve2`) labelled anomaly points were unknown. The
assumption matters: labelled normal prefixes in these runs are at least
560 points, so commissioning never touched a fault here. A run that starts
inside a fault would commission a contaminated threshold. Point recall of
roughly one half and median delays of about 25–30 recorded observations
remain modest, all runs share one lab testbed, `valve2` has four events,
and SKAB still provides no verified harmless-shift label. This is a usable
operating point on this benchmark, not evidence of general regime-shift
competence or production readiness.
