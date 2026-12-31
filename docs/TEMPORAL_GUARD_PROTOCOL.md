# TemporalGuard: exploratory protocol

This is an internally specified exploratory comparison, not a preregistration,
an industrial deployment, or a claim of a novel research algorithm. The aim is
to determine whether a small, CPU-friendly combination of sensor-level and
one-step predictive residuals adds value over its constituent baselines, while
making unavailable sensor readings explicit.

## Question and hypotheses

At time `t`, can a detector using observations no later than `t` identify
labelled anomalies, or flag a normal point before an anomaly starts? We compare
four fixed score families: robust sensor level, a persistence forecast, a
ridge one-step forecast, and an equally available maximum of normalized level
and ridge-prediction scores. The combination may help both gradual level
changes and sudden breaks in sensor relationships; it may also increase false
alerts. No superiority or novelty is assumed.

## Data and model fitting

- Use the existing local SMD train, test, and point-level test labels, one model
  per machine. The original release describes 28 server machines. Each machine
  is trained on its own official train prefix and evaluated on its own test
  sequence; this is **not** unseen-machine generalization.
- For each machine, the first 70% of the official train sequence fits the
  normalization and ridge model; the remaining 30% calibrates scores and
  thresholds. Training is assumed to be predominantly normal; the dataset does
  not provide train labels to verify this assumption. Test labels are used only
  to calculate evaluation metrics.
- Fixed choices: ridge strength `0.1`, top 20% of sensor residuals aggregated
  per point, 95th calibration percentile for each component's normalization,
  and the 99.5th calibration percentile for each method's alert threshold.
  These are empirical calibration choices, not a statistical guarantee on test
  false-alarm rates. There is no label-based model or threshold selection.
  Before evaluating SMD test labels, a synthetic relationship-break regression
  check showed that ridge `1.0` substantially shrank the one-step relationship;
  `0.1` was fixed for this exploratory run.
- A score at `t` uses only `x[t]`, `x[t-1]`, and the fitted training state. The
  first sample in each independent sequence is unavailable. A missing or
  non-finite sensor causes `unknown` for that point and for the next point,
  which needs it as the previous observation; it is not silently imputed.

## Evaluation

- **Current anomaly detection:** point-wise AUROC and average precision without
  point adjustment; normal-point alert rate at the frozen calibration
  threshold; event recall and detection delay in observations.
- **Exploratory early warning:** on points that are currently labelled normal,
  rank whether any anomaly appears in the *next 50 observations*. Scores use
  only data through the current point; future labels are used exclusively for
  retrospective evaluation. Ignore points without a complete future horizon.
  Report lead-warning event recall at the same frozen threshold. This is not
  proof that the model anticipates physical failure.
- Aggregate per-machine metrics equally across machines for which the metric
  is defined, and report how many machines and events contribute. Do not pool
  individual timestamps as if they were independent machines.
- Stress test missing inputs with a fixed random seed: select 1% of test rows,
  set one randomly chosen feature in each selected row to missing, and report
  availability plus retained-point performance. No missing data are treated as
  a correct normal prediction.

## Comparison and limitations

All score families use the same chronological split and test timestamps. The
comparison is exploratory: the dataset was already known to the project, SMD
labels mark server anomalies rather than verified physical machine failures,
and close time points and events are dependent. A useful result requires both
discrimination and tolerable false alerts, not a single AUROC. No comparisons
to previously reported SMD numbers or SC-JEPA paper scores are valid unless
  their timestamps, label definitions, and information budgets match.

## Additional exploratory checks after the SMD run

- A past-pair kNN comparator was added **after** seeing the initial SMD result.
  It uses the same first-70%/last-30% train split, the same two observations,
  512 train reference pairs, `k=5`, and a 99.5th-percentile calibration-only
  threshold. This is a post-hoc baseline, not a preregistered arm.
- An additional cross-domain run uses the local SMAP/MSL Telemanom release,
  scoring only the first telemetry feature of every available labelled channel,
  with the same fixed model and chronological fitting/calibration procedure.
  Label intervals are interpreted as inclusive start/end indices and checked
  against each test array. Channel `P-2` has duplicate conflicting label rows
  in the local CSV and is excluded rather than merged; any test array without a
  metadata record is listed as unlabelled. The public Telemanom documentation states that the
  released telemetry values were scaled using test-set minima/maxima; thus,
  although the detector's computations use no later points, **the supplied
  dataset preprocessing can contain future information**. This run is not an
  end-to-end causal validation, and channels from the same spacecraft need not
  be independent.
- A further post-hoc alert-layer check uses the existing
  `src.alerting.verify.run_engine` implementation with the same calibrated
  fusion threshold with strict `>` comparison, no trend check and one clear at
  or below the threshold. Compare one hit to three
  consecutive hits. Count new false alert episodes at normal timestamps and
  count events receiving a new notification during, or before, the event. This
  is not a comparison of continuously active alert states; an alert already
  active at onset will not generate a second notification. The three-hit
  choice is fixed before running this sensitivity check, not optimized on test
  labels. The NASA test-scaling caveat still applies.
- A later post-hoc assessment additionally reconstructs the active alert state
  from those same notifications and scores. A finite value at or below the
  threshold clears the alert; an unknown point does not clear the latch but is
  itself marked unavailable. Report active-at-onset and active-at-any-point
  event coverage alongside normal time spent in the active state. This uses no
  new threshold or test-label tuning; a continuously active alert can trivially
  cover many events, so normal active time is essential context.
