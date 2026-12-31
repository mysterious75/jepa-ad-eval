# TemporalGuard: research and exploratory results

Date: 2026-12-31. This report describes an exploratory CPU-friendly prototype,
not a JEPA replacement, a novel-algorithm claim, or a production detector. The
complete per-machine/per-channel outputs were generated locally under ignored
`reports/local/`; they are not required for the synthetic demo and do not
redistribute raw datasets or per-window scores.

## What was built

`src/detectors/temporal_guard.py` fits robust per-sensor reference statistics
and a ridge-regularized one-step sensor predictor, then calibrates on a separate
later reference sequence. At time `t`, it combines a current sensor-level score
with prediction error based on `x[t-1]` and the newly observed `x[t]`. Scores
are normalized using calibration data, and the fusion is their maximum. A
calibration-only 99.5th percentile supplies the alert threshold.

The result includes `normal`, `alert`, or `unknown`: any missing or non-finite
sensor causes `unknown` for the affected point and the following point. The
returned largest-residual sensor index is an explanation aid, **not** a proven
root cause. The model does not estimate reliable probabilistic uncertainty for
unseen regimes; `unknown` currently refers to missing input. A prediction error
at `t` is only available after observing `x[t]`, so it is a current anomaly
score, not itself a forecast of a later event.

```bash
python scripts/temporal_guard_demo.py
```

The demo uses synthetic data. A deliberately injected sensor spike is flagged;
a missing sensor returns `unknown`. A separate synthetic regression test also
checks a broken lagged sensor relationship. These are functional checks, not
evidence of field performance. The fixed experimental setup and limitations are
in [TEMPORAL_GUARD_PROTOCOL.md](TEMPORAL_GUARD_PROTOCOL.md).

To score your own numeric data, prepare chronologically ordered reference,
calibration and input CSVs with the same sensor columns. With matching headers:

```bash
python scripts/temporal_guard_csv.py --reference reference.csv --calibration calibration.csv --input readings.csv --output scored.csv --header
```

The output preserves row order and includes status, score and largest-residual
sensor name. Existing output files are not overwritten. An alert or sensor
attribution is not a diagnosis, and poor reference data can yield poor scores.

## SMD: current-point detection and future-event probe

We evaluated all 28 locally available Server Machine Dataset streams. Each
machine's own train sequence was split chronologically 70/30 for fitting and
unlabelled calibration; its official test labels were used for evaluation only.
All methods score the same timestamps and are trained separately per machine.
The table gives equal-weight means over 28 machines, not percentages of all
timestamps pooled. **AUROC is a ranking measure, not accuracy.**

| Method | Point AUROC | Point average precision | Normal alerts / 1,000 observations | Next-50 AUROC |
|---|---:|---:|---:|---:|
| Sensor-level baseline | 0.7865 | 0.3666 | 75.48 | 0.5198 |
| Persistence/change baseline | 0.7442 | 0.2984 | 8.55 | 0.5262 |
| One-step ridge predictor | 0.8147 | 0.4098 | 75.00 | 0.5520 |
| **TemporalGuard fusion** | 0.8195 | 0.4081 | 76.01 | 0.5377 |
| Past-pair kNN, added post-hoc | 0.8143 | 0.4222 | 72.27 | 0.5384 |

The kNN comparator was added after the first four-arm result; its fixed
512-reference-pair bank and `k=5` were not selected with test labels. It sees
the same previous/current pair and uses the same train/calibration/test split.
All thresholds use only calibration data. Neither the threshold nor model
choice was tuned against test labels.

- Fusion minus ridge predictor in mean point AUROC was +0.0048, with a paired
  2,000-resample **machine** bootstrap 95% interval [-0.0158, +0.0303]. Fusion
  minus kNN was +0.0052 [-0.0034, +0.0143]. These intervals include zero, so the
  experiment does **not** establish a fusion advantage. kNN's point average
  precision was higher than fusion's in this run.
- The mean normal-point alert rate for fusion was 76.01 per 1,000; the median
  machine had 8.70 per 1,000, revealing large heterogeneity. A 99.5th-percentile
  calibration threshold did not deliver a 0.5% false-alert rate on the shifted
  test streams. Both average precision and false alarms matter here.
- The recorded labels contain 327 contiguous anomaly events; fusion alerted
  during 257 and within the preceding 50 observations for 100. High false
  alerts can inflate such event counts; the same warning can precede multiple
  nearby events, and events within a machine are dependent.
  This is not evidence of dependable advance warning.
- For the next-50 probe, evaluation considers only currently normal points with
  a complete future horizon. Fusion's mean AUROC was 0.5377 and mean average
  precision 0.0358, versus a mean future-positive prevalence of 0.0252 across
  machines. The signal is weak; no claim of useful early prediction is made.
- Setting one sensor missing on 1% of test rows reduced available scoring to
  694,308 of 708,420 timestamps (98.01%); each missing point also makes the next
  point unavailable. Reported stress metrics are conditional on remaining
  available points and must not be read as successful handling of all missing
  data.

The dataset's provided labels are server-anomaly labels, not verified physical
machine-failure onset. This per-machine fit also does not establish
generalization to unseen machines. The historical SMD score in the README uses
different window/label alignment and is **not** directly comparable. No JEPA or
SC-JEPA model was evaluated under this exact point-aligned protocol.

## Post-hoc false-notification tradeoff

We also reused the repository's existing alert verifier and compared one
threshold hit with three consecutive hits, holding the fitted fusion score and
calibration threshold fixed. This reports **new notification episodes**, not
the fraction of normal points spent in an active alert; it cannot be compared
directly with the normal-point alert-rate column above.

| Dataset | Hits required | Mean normal notifications / 1,000 points | Events with a new notification during event | Events with a notification in preceding 50 points |
|---|---:|---:|---:|---:|
| SMD | 1 | 7.55 | 224 / 327 | 86 / 327 |
| SMD | 3 | 1.14 | 117 / 327 | 16 / 327 |
| SMAP | 1 | 1.70 | 42 / 67 | 4 / 67 |
| SMAP | 3 | 0.04 | 18 / 67 | 1 / 67 |
| MSL | 1 | 7.14 | 29 / 36 | 6 / 36 |
| MSL | 3 | 3.19 | 15 / 36 | 1 / 36 |

On SMD, requiring three hits reduced the mean normal-notification rate by about
85%, but the number of events receiving a new notification during the event
also fell sharply. An alert already active at onset does not fire again, so this
is **not** the same as active-alert coverage or a count of all missed events.
This post-hoc sensitivity check used no test labels for threshold selection;
the NASA source-preprocessing caveat below still applies. It demonstrates the
false-notification/coverage tradeoff, not a validated deployment setting.
An initial local version used `>=` while TemporalGuard itself uses `>`; a
regression test exposed that difference, and the table reports the strict-`>`
rerun. The superseded initial output remains in the ignored local reports.

### Active alert coverage, including already-running alerts

We subsequently reconstructed whether the alert was actually active, using the
same thresholds and scores. Unlike the notification count above, this includes
alerts that were already active when an event began. Unknown points are not
counted as covered or normal; an unknown point does not clear a previously
latched alert.

| Dataset | Hits required | Mean normal points active / 1,000 | Active at event onset | Active at any point during event |
|---|---:|---:|---:|---:|
| SMD | 1 | 76.01 | 144 / 327 | 257 / 327 |
| SMD | 3 | 66.39 | 34 / 327 | 136 / 327 |
| SMAP | 1 | 99.24 | 6 / 67 | 47 / 67 |
| SMAP | 3 | 97.46 | 6 / 67 | 23 / 67 |
| MSL | 1 | 173.05 | 6 / 36 | 32 / 36 |
| MSL | 3 | 162.29 | 4 / 36 | 18 / 36 |

On SMD, three hits reduced **new normal notifications** sharply, but mean normal
time spent active fell only from 76.01 to 66.39 points per 1,000, while events
with an active alert at some point fell from 257 to 136 out of 327. An alert
already active at onset may itself have started as a false alarm, and a long
event has more opportunities for coverage. These are exploratory measurements
on previously examined streams, not independent validation or proof of a safe
operating policy. NASA preprocessing and per-spacecraft dependence caveats
still apply.

## Additional spacecraft telemetry check

Using the same fixed detector and train/calibration split on the first telemetry
feature per channel, 53 SMAP and 27 MSL channels were evaluated. Two channels
were not evaluated: `P-2` has conflicting duplicate label rows, and `T-10` has a
test array but no metadata row. Labels use inclusive anomaly-interval endpoints.
The [OmniAnomaly preprocessing](https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/data_preprocess.py)
also excludes `P-2` and uses inclusive endpoints.

| Dataset | Fusion point AUROC | Ridge point AUROC | Fusion next-50 AUROC | Fusion normal alerts / 1,000 |
|---|---:|---:|---:|---:|
| SMAP (53 channels) | 0.6368 | 0.6225 | 0.4898 | 99.24 |
| MSL (27 channels) | 0.6606 | 0.6545 | 0.5136 | 173.05 |

Values are means across channels, and channels can share a spacecraft; they are
not independent spacecraft samples. The provider's [Telemanom README](https://github.com/khundman/telemanom#raw-experiment-data)
states that telemetry was pre-scaled using test-set minima/maxima. Thus the
released preprocessing can use future test information even though this
prototype's scoring itself uses no later observations. These results do not
validate an end-to-end online pipeline. Commands/context features in the files
were not used; other models may exploit them.

## Reproduce locally

Requires the existing local data, `numpy`, `scikit-learn`, `scipy`, and
`threadpoolctl`. Output paths are deliberately new; the scripts refuse to
overwrite an existing result file.

```bash
python -m pytest tests/test_temporal_guard.py tests/test_temporal_guard_knn.py tests/test_temporal_guard_telemetry.py tests/test_temporal_guard_alerts.py tests/test_temporal_guard_csv.py -q
python scripts/temporal_guard_demo.py
python scripts/temporal_guard_smd.py --output reports/local/temporal_guard_smd/new_run.json
python scripts/temporal_guard_knn.py --prior reports/local/temporal_guard_smd/new_run.json --output reports/local/temporal_guard_smd/new_knn.json
python scripts/temporal_guard_telemetry.py --output reports/local/temporal_guard_telemetry/new_run.json
python scripts/temporal_guard_alerts.py --output reports/local/temporal_guard_alerts/new_run.json
```

SMD: `data/raw/omni/ServerMachineDataset/{train,test,test_label}`. Telemetry:
`data/raw/msl_smap/data/data/{train,test}` and
`data/raw/msl_smap/labeled_anomalies.csv`. Local availability and source terms
must be checked before sharing derived outputs.

## Research sources and what they imply

1. [SC-JEPA paper](https://arxiv.org/abs/2602.04643) and [author repository](https://github.com/Echoo113/SC-JEPA):
   codebooks and multi-resolution JEPA are existing ideas. Its anomaly prediction
   task and supervised downstream protocol differ from this point-level test.
2. [V-JEPA 2](https://arxiv.org/abs/2506.09985): self-supervised predictive
   representations can support video understanding and robot planning; this
   is not evidence that a small sensor model matches it.
3. [TSB-AD paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html)
   and [benchmark code](https://github.com/TheDatumOrg/TSB-AD): dataset quality,
   metrics and simple baselines matter; the prototype was **not** evaluated on
   the full TSB-AD benchmark.
4. [Kim et al., rigorous evaluation](https://arxiv.org/abs/2109.05257): point
   adjustment can overestimate performance. This report uses raw point labels
   without that adjustment.
5. [Forecasting: Principles and Practice](https://otexts.com/fpp3/toolbox.html):
   simple forecasts, residual diagnostics and time-respecting evaluation are
   essential comparisons. Ridge, persistence, quantiles and fusion are existing
   methods, not claimed inventions.
6. [Telemanom paper](https://arxiv.org/abs/1802.04431), [source and data notes](https://github.com/khundman/telemanom):
   real telemetry, thresholding challenges and the test-scaling caveat.
7. [MOMENT model card](https://huggingface.co/AutonLab/MOMENT-1-small): an open
   time-series foundation model was reviewed, **not run** in this experiment;
   previous project MOMENT adapter results are inconclusive.
8. [GitLab classical/deep comparison](https://gitlab.com/Zhu-Zhen-Yi/is-it-worth-it-benchmark):
   existing reproduction code comparing classical and deep approaches; no code
   was copied into this prototype.

## Next research question

The immediate issue is **distribution shift and false-alarm calibration**: the
fixed threshold creates widely varying alert rates, and the 50-step warning
signal is weak. A next experiment should evaluate frozen or explicitly
past-only recalibration against strong baselines, reporting missed events,
false alerts, lead time and coverage together. It needs genuinely independent
datasets with preprocessing that can be reconstructed without test-future
statistics before any deployment or first-discovery claim. A one-machine local
check with IBM's official adaptive wrapper produced fewer normal alerts and
flagged fewer anomaly points; its calibration windows and threshold levels
differed, so the cause is unresolved. See `docs/PRIOR_ART_CONTEXT_DRIFT.md`.

A focused search of existing work, code, licenses, and comparison pitfalls is
documented in [PRIOR_ART_CONTEXT_DRIFT.md](PRIOR_ART_CONTEXT_DRIFT.md). Adaptive
thresholds and selective adaptation are already established research areas.
