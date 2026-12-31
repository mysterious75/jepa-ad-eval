# Research-first check: operating changes versus real anomalies

Date checked: 2026-12-31. This note is a focused literature and public-code
search, not an exhaustive novelty, patent or commercial-clearance search.
External results below are the authors' reports; **we have not independently
reproduced their reported benchmark performance**. A subsequent local test
ran one official scoring component, as described below, but not a full IBM
model pipeline. No external model, dataset or code was downloaded into this
repository in the original research pass.

## The specific question

When a machine's normal operation changes, can an anomaly detector avoid
staying in alarm while still detecting real faults, without assuming that an
unseen condition is automatically safe? Measure normal-time alert duration,
fault-event coverage, detection delay, and unavailable/unknown coverage
together. An alert that was already active at a fault onset may be a prior
false alarm; it is not necessarily a useful early warning.

This is an **existing research area**. Neither condition-aware residuals,
adaptive thresholds, selective adaptation, nor an `unknown` state is claimed as
our invention. A possible specific contribution would need an actual new,
well-defined method or evidence and a broader prior-art search.

## Closest prior work

| Source | What already exists | Relevance and limits |
|---|---|---|
| [CANDI, AAAI 2026](https://arxiv.org/abs/2604.01845); [pinned code](https://github.com/kimanki/CANDI/tree/28c9679e503832f59e351208cde63657fcb51cad) | Uses normal validation examples to mine likely false positives and selectively adapts a lightweight component during test time. Its authors report experiments on distribution-shifted multivariate streams, including SMD. | Very close to the proposed selective-adaptation idea; not a new concept for this repo. The inspected code offers a `best_f1` option using test labels and a validation-quantile `ratio` option; the default CANDI adapter also receives test labels for statistics. A fair online reproduction needs an end-to-end audit and validation-only threshold selection. Its [actual license](https://github.com/kimanki/CANDI/blob/28c9679e503832f59e351208cde63657fcb51cad/LICENSE) is **modified MIT with non-commercial restriction**; written permission is required for commercial use. |
| [W1-ACAS, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f54c9fc57aa6e1c72400cc127917fcf8-Abstract-Conference.html); [pinned IBM code](https://github.com/ibm-granite/granite-tsfm/tree/4033eaee2c5548016bdb7b19f4ab60e4e0971532/notebooks/hfdemo/adaptive_conformal_tsad) | An adaptive weighted conformal anomaly score built from forecast errors; it adjusts weights using prior observations. The paper reports synthetic, real univariate and additional multivariate experiments. | Closely overlaps adaptive recalibration of forecasting residuals. Its theoretical non-exchangeable bound includes a distribution-shift discrepancy term; do **not** interpret it as an unconditional fixed false-alarm guarantee under arbitrary shift. In the [paper, Section 6](https://arxiv.org/html/2604.20122v1), reported threshold-dependent PA-F1/Affiliation-F1 results use oracle threshold selection, so those values and associated FPRs are not directly comparable with a fixed validation-only operational threshold. The IBM repo root is Apache-2.0; model/data/dependency terms are separate. |
| [COMET, NeurIPS 2026](https://arxiv.org/abs/2602.01635); [pinned code](https://github.com/JINU6497/COMET/tree/9ea8be3fcbac8be1eb3f2a4635a7bdbe729b2bb0) | Uses multi-scale encodings, a codebook of normal patterns, density-aware scores and test-time adaptation. The repo describes scoring each batch before adapting. | Prototype memory plus selective online updates is also prior art. Its documented reproduction uses Python 3.10, CUDA and GPU FAISS; local machine is CPU-only, so an unchanged full reproduction is not established. Repo code is [MIT](https://github.com/JINU6497/COMET/blob/9ea8be3fcbac8be1eb3f2a4635a7bdbe729b2bb0/LICENSE); datasets have their own terms. Batch-level scoring must be aligned to the time at which the entire batch is available. |
| [Yang et al., bearing RUL, 2026](https://arxiv.org/abs/2607.08273); [pinned author README](https://github.com/nbbllxx0/Empirical-Calibration-and-Conditional-Reliability-Diagnostics/tree/26abed173165f62857af58408e05fa3d8d963639) | Studies operating-regime-held-out bearings, context-aware prediction and conditional reliability. The preprint's regime-conditioned residual result is post-hoc. | Related but predicts remaining useful life/intervals, not the same online anomaly-alert task. The authors' later repository README corrects the original preprint's stated vibration sampling rates and says its results depend on that preprocessing. Treat original numerical claims with that correction, not as independently validated performance. |
| [SC-JEPA, 2026](https://arxiv.org/abs/2602.04643) | Uses a soft codebook and multi-resolution predictive representations for anomaly prediction. | Multi-scale JEPA/codebook ideas already exist. Its supervised downstream head and window-based future-label protocol differ from this project's current-point scoring; headline numbers are not directly comparable. |
| [Telemanom, 2018](https://arxiv.org/abs/1802.04431); [code and data notes](https://github.com/khundman/telemanom) | Forecast-error detection plus nonparametric dynamic thresholding for spacecraft telemetry. | Dynamic thresholds and forecasting-based anomaly detection are longstanding ideas. Its published data notes say telemetry was scaled using test-set min/max, so that released preprocessing alone is not a strict online evaluation. |
| [RevIN official implementation](https://github.com/ts-kim/RevIN) | Reversible instance normalization addresses changing time-series statistics for forecasting. | This is **forecasting** prior art, not proof that normalization safely detects faults. An anomaly-detection evaluation must check whether a persistent fault is normalized away. |

## Datasets and evaluation sources

- [MIMII DUE](https://arxiv.org/abs/2105.02702) and its
  [Zenodo record](https://zenodo.org/records/4740355) contain industrial
  **machine sounds** with normal and abnormal examples in differing operating
  or environmental conditions. This is useful for separating domain shift
  from faults, but it is an audio task, not a drop-in multivariate sensor
  stream. The dataset record states **CC BY-NC-SA 4.0**.
- The local [SKAB repository](https://github.com/waico/SKAB) includes
  multi-sensor lab experiments and anomaly/changepoint labels; an anomaly-free
  file and fault experiments are present locally. The repo does not, by itself,
  establish a complete set of explicitly labelled harmless operating shifts, so
  its scenarios and data terms must be checked before using it for that claim.
- [TSB-AD](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html)
  provides a broad benchmark and warns about dataset/evaluation problems; its
  [repository](https://github.com/TheDatumOrg/TSB-AD) says individual dataset
  terms must be checked separately from code licensing.
- [NAB](https://arxiv.org/abs/1510.03336) is an existing streaming benchmark
  emphasizing early detection and false alarms. It is not automatically a
  controlled industrial-regime benchmark.
- [Kim et al.](https://arxiv.org/abs/2109.05257) show that point-adjusted F1 can
  inflate time-series anomaly results; report pointwise and event metrics
  without using test-label-selected thresholds as the operational result.

### Follow-up dataset-source check after SKAB

This is a documentation check only; no additional benchmark data were
downloaded or evaluated.

- **[MIMII DUE](https://zenodo.org/records/4740355):** the authors describe
  source and shifted target conditions independently of the normal/anomaly
  label. Their [paper](https://arxiv.org/abs/2105.02702) reports at least 1,000
  normal source training clips and three normal target training clips per
  section, with normal and faulty source/target test clips in the development
  sections. Most sections roughly correspond to one product, but the paper
  identifies exceptions; section IDs alone do not prove physical independence.
  The publisher's dataset license is **CC BY-NC-SA 4.0**. A single development
  valve archive is approximately 1.07 GB compressed.
- **[DCASE 2022 Task 2 development data](https://zenodo.org/records/6355122):**
  its [task description](https://dcase.community/challenge2022/task-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)
  describes normal/anomaly and source/target labels plus condition attributes
  for development clips. Per section, it lists 990 normal source and ten normal
  target training clips, and 100 normal plus 100 anomaly test clips. The source
  describes deliberately induced faults and mixed environmental noise. A section
  represents a shift scenario; it should not automatically be treated as an
  independent physical machine. The separate official evaluation test set is
  described as not supplying normal/anomaly or domain labels.
  **License discrepancy:** the Zenodo record's structured license field says
  `CC-BY-4.0`, while its description states `CC BY-NC-SA 4.0`. Treat use and
  redistribution rights as unresolved until clarified with the publisher; do
  not silently choose the permissive field. The development bearing archive is
  approximately 772 MB compressed.

Both candidates are **10-second audio clips**, not a continuous multivariate
sensor stream. They can test static false-alert and detection rates by labelled
domain, but their documented clip names alone do not establish chronology for
online adaptation, event delay, or a physical-machine-held-out claim. If either
is used, first audit split/recording provenance and noise mixing, keep test
labels out of scoring, and document whether the few target-domain training
clips are used. A source-only experiment would be a separate protocol, not
automatically comparable to the authors' reported baseline.

## What this changes for our project

- Our existing `src/detectors/residual.py` already conditions on operating
  settings and has a nearest-center context warning. Its warning is not a
  calibrated guarantee or proof of a fault. `TemporalGuard` does not currently
  take operating settings; its `unknown` status handles missing values, not a
  validated unseen-regime classifier.
- The SMD comparison in `docs/TEMPORAL_GUARD_REPORT.md` showed that moving
  from one to three hits reduced new notifications, but mean normal points
  active only went from 76.01 to 66.39 per 1,000 and event active coverage from
  257/327 to 136/327. These are post-hoc results on previously examined server
  streams; they do not prove that distribution shift was the cause or that a
  particular adaptive method will fix it.
- Environment checked: the default interpreter is Python 3.13.5 with CPU-only
  PyTorch 2.11 and no CUDA. The pinned IBM source was cloned outside the repo
  and its W1-ACAS wrapper imported successfully through `PYTHONPATH`, without
  installing `tsfm_public`; this used the numerical/model libraries already
  present and is not a clean-room dependency verification. IBM's [TTM-R2 model card](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2)
  describes compact pretrained models and laptop use, but that is not a local
  performance measurement.

## Local feasibility check (one SMD machine)

We ran the pinned official `AdaptiveWeightedConformalScoreWrapper` on the
TemporalGuard one-step forecast-error component for `machine-1-1` (28,479 test
points; local ignored output `reports/local/temporal_guard_w1acas/machine-1-1_full_w1000.json`).
This is **not** an IBM foundation-model result and not the official notebook
pipeline: TemporalGuard errors were first aggregated into one scalar per
timestamp, the wrapper used the last 1,000 calibration scores and a rolling
window of 1,000, and no test labels were used for fitting. The fixed detector
used all available calibration scores and a 99.5th-percentile threshold; the
adaptive detector used `p < 0.01`. Thus calibration-window sizes and nominal
threshold levels differ, and this is not a controlled, matched-operating-point
comparison. It took about 84 seconds on CPU.

The exploratory wrapper call supplied `n_epochs=1` in `weighting_params`, but
the pinned wrapper reads the key `epochs` and defaults to two. Therefore the
run's effective optimization-epoch setting was two, not one. The experiment
script is in the local temporary work area, not the public repository, and the
reported outcome has not yet been independently reproduced from a clean setup.

| Same timestamps | Ranking AUROC | Ranking average precision | Normal alerts / 1,000 | Anomalous-point recall |
|---|---:|---:|---:|---:|
| Fixed 99.5th-percentile forecast threshold | 0.8647 | 0.5186 | 113.60 | 0.5995 |
| Official W1 wrapper, `p < 0.01` | 0.6049* | 0.1369* | 9.19 | 0.0275 |

\*Ranking uses `1 - p` so higher means more anomalous. Both approaches alerted
at least once during each of this machine's eight long labelled events, so event
recall and anomalous-point recall must not be conflated. In this scalar,
one-machine setup the adaptive wrapper produced fewer normal alerts and flagged
far fewer anomalous points. Whether online adaptation, the different threshold
and calibration window, or another factor caused that gap remains untested.
This is **not** evidence that the published W1-ACAS fails generally; the
official forecast pipeline and multivariate aggregation were not reproduced.

A subsequent matched-calibration SKAB comparison, still using only IBM's
scalar-score component, is reported in [SKAB_GUARDED_RESULTS.md](SKAB_GUARDED_RESULTS.md).
The guarded prototype made no updates and returned many unknowns; W1 had low
anomalous-point recall. The experiment does not establish a general conclusion
about the published methods or harmless operating shifts.

## Recommended next research sequence

1. **Reproduce an existing method first.** Compare fixed-threshold TemporalGuard
   with an official adaptive baseline such as W1-ACAS on one manageable
   dataset and check its assumptions, version, license and data flow. CANDI is
   a close research comparator but its default adapter contains CUDA calls and
   its code has a non-commercial restriction. Do not present either paper's
   reported scores as results from our system.
2. **Use different data for final evaluation.** The SMD/SMAP/MSL streams used
   in our prototype have already been examined; use them for development, not
   as a pristine final holdout. Audit a dataset with both labelled benign
   operating changes and faults, and separate machines/regimes and time. SKAB
   and MIMII DUE are candidates with the limitations above.
3. **Only then formulate a candidate.** An abstention or guarded-update rule
   under unseen regimes and missing sensors is a *hypothesis*, not an original
   invention: CANDI and COMET already use selective adaptation. In evaluation,
   count unknown intervals and their events explicitly; do not make false
   alarms appear low by excluding all difficult points.
4. **Freeze the comparison first.** Use matching inputs and timestamps, a
   calibration-only threshold, no test-label tuning, and report normal alert
   duration, new false notifications, event coverage/delay, unknown coverage,
   model/runtime cost and per-condition results. Report if a method trades
   missed faults for fewer alerts.

## Research-first rule for future work

For each proposed change: identify the precise problem; search papers,
benchmarks and implementations; inspect original claims, correction history,
license and resource needs; then define a falsifiable comparison. Any novelty
claim remains provisional until broader literature and relevant IP review.
