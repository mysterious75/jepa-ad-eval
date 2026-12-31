# Time-series anomaly detection: comparing 1D-JEPA and simple baselines

This repository is an **honest negative / methodological benchmark** for time-series anomaly detection, plus a small CPU-trainable context-conditioned residual detector. The core evaluation protocol is **pre-specified (internally dated, not third-party registered)**; the healthy-mean last-row and future-window-mean simple baselines were added **post-hoc / exploratory** after the review and are labeled as such. This is **not a new state-of-the-art model or product**, and it is **not validated on real factory data**.

**AI-use disclosure:** AI tools were used for code, experiments, analysis and drafting.

In the stored C-MAPSS comparison, the operating-condition residual outperforms the evaluated 1D-JEPA checkpoint. An independent raw-input rescore reproduced those two scores, but reused the historical JEPA checkpoint rather than retraining it. The separate post-hoc healthy-mean last-row figures have **not** been independently reproduced: their original implementation and per-window scores have not been found. Their stored numbers are retained as historical aggregates, not established wins or matches. See [reproducibility notes](docs/REPRODUCIBILITY_NOTES.md).

## Honest status and scope

- **Framing:** information-matched baselines, leakage/selection controls, and a negative result. This is not a model-superiority pitch.
- **Pre-specified vs post-hoc:** the core protocol and per-method settings (bank, k, N, epoch, score mode, threshold) are pre-specified/validation-selected. The healthy-mean last-row and future-window-mean simple baselines were added **post-hoc / exploratory** and are not covered by the original pre-specified protocol. Reported winner and best-cheap rows are **descriptive and picked/compared on test AUROC**, not validation-selected model choices.
- **C-MAPSS result:** the residual and historical-checkpoint JEPA scores were independently rescored from local raw inputs under the existing splits. The historical healthy-mean last-row scores and their intervals remain **unverified**; the stored aggregate alone does not establish their comparison with JEPA or the residual. None of these figures validates a deployable industrial detector.
- **External result:** deployable `selfN` is competitive on XJTU-SY and PRONOSTIA-7/battery; isolation forest wins PRONOSTIA-full on the stored table; random encoder wins N-CMAPSS and milling deployable rows. Oracle `self` is excluded from winners and cheap baselines; see the label caveat below.
- **External labels are proxies:** the default gauntlet labels use life fraction `f > 0.5` (the latter half of each unit's life), **not physical fault onset**. `scripts/aux_adapters.py` defines battery `y=(f>0.5)` and milling `y=(VB > 0.5*max VB)`, but historical gauntlet numbers use the default life-fraction mode. `scripts/gauntlet.py --label-mode stored` runs the explicit stored-label ablation where the input has a stored `y` array (battery/milling/synthetic; not bearings). Treat external AUROCs as late-life drift/proxy detection, not fault-onset performance.
- **C-MAPSS label standard:** the README headline and table generator use the **strict clear mask**: anomaly `RUL < 60`, healthy `RUL > 125`, ambiguous 60–125 excluded. Relaxed labels (`RUL < 40` anomaly, `RUL >= 80` healthy) remain as a secondary sensitivity in `fair_summary*.json`; they are not mixed into the README headline table. See `docs/PROTOCOL.md`.
- **N-CMAPSS source of truth:** `data/audit2/ncmapss_ds02_006.json` only. The stale duplicate `ncmapss_ds02_006_trainbank.json` was quarantined outside the repository; do not use it.
- **Oracle `self`:** uses each test unit's earliest 10% of life (`scripts/gauntlet.py`), which requires full-life information. `selfN` uses only the first N windows and is the deployable variant. Oracle `self` is excluded from winners and cheap baselines.
- **Nesting:** PRONOSTIA-7 is nested inside PRONOSTIA-full; XJTU-SY-8 is nested inside XJTU-SY-10; nested pairs are not independent meta-analysis rows.
- **Synthetic study:** the synthetic generator is a caution about temporal artifacts/generator bias, not proof of a real-world effect. The self-baseline won even the no-degradation null.
- **MOMENT:** inconclusive because of adapter collapse; not evidence that the underlying model fails.
- **Repository status:** the public repo carries code and minimal aggregate result JSONs; raw datasets, per-window score arrays, weights, and the private manuscript are not committed. No release zip is included.

### Exploratory prototype: TemporalGuard

`src/detectors/temporal_guard.py` combines sensor-level and one-step prediction residuals, calibrates on held-out reference data, and marks missing sensor input as `unknown`. It is a lightweight research prototype, not a JEPA model or a production early-warning system. Run `python scripts/temporal_guard_demo.py` for a synthetic example; [the research report](docs/TEMPORAL_GUARD_REPORT.md) describes real-data comparisons, false alarms and limitations.

An exploratory [SKAB comparison](docs/SKAB_GUARDED_RESULTS.md) also tests fixed, IBM W1 scalar-score, and guarded thresholds. The guarded policy made no updates and frequently returned `unknown`; none of the three established a satisfactory alert/detection tradeoff. A diagnosed follow-up commissioned the threshold from each run's first 200 available points (assuming they are normal) via `--commission-points` in the CSV tool, reaching 5–8 label-zero alerts per 1,000 points with 44–53% anomaly-point recall on the same single-testbed runs; see the results document for limits.

For your own numeric sensor CSVs, supply three chronologically ordered files with the same sensor columns: an earlier reference, a later calibration period, and the new data to score. Use `--header` when all three contain the same sensor-name header. The output path must be new.

```bash
python scripts/temporal_guard_csv.py --reference reference.csv --calibration calibration.csv --input readings.csv --output scored.csv --header
```

## Side-by-side AUROC comparison

The table and all generated blocks below are produced by `scripts/generate_readme_table.py` from committed aggregate artifacts. Do not hand-edit between the generated markers.

**† Unverified historical baseline:** C-MAPSS healthy-mean last-row figures and their associated confidence intervals have not been independently reproduced. Bold selects the largest displayed value *excluding* that unverified baseline; it does not establish statistical significance.

<!-- BEGIN GENERATED RESULTS TABLE -->
| Dataset | JEPA | Operating-condition (per-regime) residual | Random encoder | Healthy-mean / selfN | Isolation Forest | LSTM-AE |
|---|---:|---:|---:|---:|---:|---:|
| C-MAPSS FD002 | 0.8469 | **0.9235** | 0.7601 | 0.9266† | 0.5138 | 0.4938 |
| C-MAPSS FD004 | 0.8021 | **0.9636** | 0.8354 | 0.9566† | 0.5115 | 0.4760 |
| N-CMAPSS DS02-006 | n/a | 0.9411 | **0.9580** | n/a | n/a | n/a |
| XJTU-SY | 0.7004 | 0.6975 | 0.7688 | **0.8677** | 0.7018 | 0.6339 |
| XJTU-SY-10 | n/a | 0.7009 | 0.7197 | **0.7275** | 0.5939 | 0.7200 |
| PRONOSTIA-7 | 0.7960 | 0.7608 | 0.7718 | **0.8462** | 0.8012 | 0.7528 |
| PRONOSTIA-full | 0.6401 | 0.7297 | 0.7219 | 0.7065 | **0.7753** | 0.6944 |
| Battery | 0.5253 | 0.5727 | 0.7078 | **0.7250** | 0.5239 | 0.4137 |
| Milling | 0.6752 | 0.5897 | **0.7778** | 0.6111 | 0.4487 | 0.7094 |
| SMD (raw/EDMD detail) | n/a | **0.7193** | n/a | n/a | n/a | n/a |
<!-- END GENERATED RESULTS TABLE -->

Table rules:

- **C-MAPSS rows:** strict clear-mask labels; JEPA is the `infofair` fold-artifact value, not the separate 5-seed fair run (the 5-seed values are in the key-stats block below); healthy-mean is the **post-hoc / unverified** historical last-row k-NN baseline; LSTM-AE is the 100-epoch fair baseline. The C-MAPSS random encoder column is the **plain** (`rndenc__plain`) variant, matching the paper; external random encoder is the gauntlet `rnd` variant.
- **External rows:** life-fraction proxy labels; JEPA is a one-seed, five-epoch adapter run (`data/external/*_jepa.json`), while the other columns are gauntlet methods; LSTM-AE is the lightweight 15-epoch gauntlet autoencoder; `n/a` means no stored value, not a zero. Healthy-mean/selfN is the deployable first-N reference (`selfN`) on external rows and the post-hoc healthy-mean last-row baseline on C-MAPSS.
- **N-CMAPSS/SMD:** no JEPA, Isolation Forest, or LSTM-AE result is stored for these protocols. SMD additionally has raw AUROC and EDMD in `data/processed/audit2/smd.json` (see below).
- **Bold:** highest displayed stored value other than the unverified C-MAPSS healthy-mean cells; not a statistical significance claim.

## Deployable-winner summary (descriptive; picked on test AUROC)

The historical C-MAPSS cheap set includes the **post-hoc, unverified** healthy-mean last-row baseline, along with plain raw-future mean and plain random encoder. The reported winner and best-cheap rows are descriptive and selected/compared on test AUROC; per-method settings (bank, k, N, epoch, score mode, threshold) are validation-selected. C-MAPSS margins against healthy-mean and their CIs are historical aggregates, not independently reproduced evidence; external margins are point differences. IF, autoencoders, the operating-condition residual, and oracle `self` are not counted as cheap (IF-in-cheap sensitivity is noted below).

<!-- BEGIN GENERATED WINNER TABLE -->
| Dataset | Winner (deployable; descriptive, picked on test AUROC) | AUROC [uncertainty] | Best cheap baseline (AUROC) | Winner - cheap baseline [CI where stored] |
|---|---|---|---|---|
| C-MAPSS FD002 | residual 1b_regmean | 0.9235 [fold mean 0.9357+/-0.0044, n=5] | healthy-mean last-row (POST-HOC / UNVERIFIED) (0.9266) | -0.0031 [CI -0.0109 to +0.0044] |
| C-MAPSS FD004 | residual 1b_regmean | 0.9636 [fold mean 0.9646+/-0.0076, n=5] | healthy-mean last-row (POST-HOC / UNVERIFIED) (0.9566) | +0.0070 [CI +0.0026 to +0.0116] |
| N-CMAPSS DS02-006 | random encoder | 0.9580 [no absolute test CI stored] | random encoder (0.9580) | +0.0000 |
| XJTU-SY | first-N self-reference | 0.8677 [95% CI 0.7923 to 0.9591] | first-N self-reference (0.8677) | +0.0000 |
| XJTU-SY-10 | first-N self-reference | 0.7275 [95% CI 0.6300 to 0.8558] | first-N self-reference (0.7275) | +0.0000 |
| PRONOSTIA-7 | first-N self-reference | 0.8462 [95% CI 0.7680 to 0.9356] | first-N self-reference (0.8462) | +0.0000 |
| PRONOSTIA-full | isolation forest | 0.7753 [95% CI 0.6550 to 0.8721] | PCA (0.7296) | +0.0457 |
| Battery | first-N self-reference | 0.7250 [95% CI 0.6644 to 0.7895] | first-N self-reference (0.7250) | +0.0000 |
| Milling | random encoder | 0.7778 [95% CI 0.5476 to 0.9444] | random encoder (0.7778) | +0.0000 |
| SMD | raw sensor window | 0.7255 [machine mean 0.8421+/-0.1132, n=28] | raw sensor window (0.7255) | +0.0000 |
<!-- END GENERATED WINNER TABLE -->

Uncertainty sources: C-MAPSS winner fold mean/std from `data/external/cmapss_fold_aucs.json`; C-MAPSS margin CI from `data/external/review_recompute.json`; external 95% unit-bootstrap CIs (B=1000, seed=0) from `data/external/readme_uncertainty.json` (derived from local score arrays not redistributed); SMD machine mean/std from `data/processed/audit2/smd.json`; N-CMAPSS has no absolute test CI stored.

## Key paired comparisons and seed robustness

Numbers below are regenerated from committed aggregate JSONs (`physics_pooled.json`, `review_recompute.json`, `ncmapss_ds02_006.json`, `v8_jepa_vs_rnd.json`, `fair_summary*.json`). For residual minus JEPA the **point difference** (difference of pooled AUROCs) is shown first; the **mean of paired bootstrap differences** and its CI are labeled separately. External direct paired JEPA-vs-operating-condition-residual CIs are not stored, so none are claimed.

<!-- BEGIN GENERATED KEY STATS -->
- N-CMAPSS residual minus raw: -0.0036 (95% CI -0.0042 to -0.0031).
- N-CMAPSS residual minus random encoder: -0.0173 (95% CI -0.0250 to -0.0108).
- C-MAPSS FD002 operating-condition (per-regime) residual minus JEPA: point +0.0766; mean of paired bootstrap differences +0.0776 (95% CI +0.0297 to +0.1292).
- C-MAPSS FD004 operating-condition (per-regime) residual minus JEPA: point +0.1615; mean of paired bootstrap differences +0.1606 (95% CI +0.1115 to +0.2125).
- C-MAPSS FD002 residual minus healthy-mean last-row (POST-HOC / UNVERIFIED; historical paired bootstrap mean): -0.0031 (95% CI -0.0109 to 0.0044).
- C-MAPSS FD004 residual minus healthy-mean last-row (POST-HOC / UNVERIFIED; historical paired bootstrap mean): 0.0070 (95% CI 0.0026 to 0.0116).
- External JEPA minus random encoder: XJTU-SY -0.0683 [-0.1569, -0.0246]; battery -0.1825 [-0.2667, -0.0890]; PRONOSTIA-7 0.0242 [-0.0130, 0.0633]; milling -0.1026 [-0.2750, 0.0714].
- C-MAPSS 5-seed JEPA strict AUROC (best validation-selected mode): FD002 0.7821 +/- 0.0354; FD004 target-kNN5 0.7886 +/- 0.0816. LSTM-AE: FD002 0.4938 +/- 0.0322; FD004 0.4760 +/- 0.0038. Paired t-test p: FD002 0.0002; FD004 0.0010.
- The table is AUROC only. AUPRC/raw F1/false-alarm/delay details exist for C-MAPSS in `data/processed_fd002/audit2/metrics_extended.json`; external gauntlets store AUROC and pairwise CIs only.
- IF-in-cheap sensitivity: PRONOSTIA-full isolation forest = 0.7753 vs PCA = 0.7296; if IF is counted as a cheap baseline, the PRONOSTIA-full winner is itself cheap and the winner-minus-cheap margin becomes zero.
<!-- END GENERATED KEY STATS -->

## Cost, parameter counts, and time caveats

<!-- BEGIN GENERATED COST NOTES -->
- **JEPA parameters:** FD001 12,144,131 total (7,390,467 trainable, 14 features); FD002/FD004 config 12,156,419 total (7,396,611 trainable, 20 features). Computed from committed `src/models/jepa_1d.py` + configs; no inference-latency artifact exists for JEPA.
- **LSTM-AE parameters:** fair decoder 127,348 (20 features); gauntlet lightweight LSTM-AE 4,462/4,786/4,948 for 14/18/20 features. The operating-condition (per-regime) residual has no learned weights (train reference statistics/bank only).
- **Training time (FD002, 5 seeds, 100 epochs):** JEPA 18.14 +/- 0.39 min/seed vs LSTM-AE 3.54 +/- 0.24 min/seed. FD004 training-time aggregate is not stored in `fair_summary_fd004.json`; do not infer it from wall-clock runs.
- **Residual detector benchmark:** `residual_detector_bench.json` reports 10 runs over 4209 windows, latency 35.01 +/- 3.07 ms, peak 10.88 MB. `distance_detector_demo.json` reports 52.45 ms/1k windows and 1562.5 KB bank memory, but it is a raw-window distance detector, not the context-conditioned residual and not JEPA. These number locations are CPU-only and not a production latency claim.
- **Caveat:** no same-machine JEPA vs residual inference-latency benchmark is stored; parameter counts do not measure throughput or memory.
<!-- END GENERATED COST NOTES -->

## Corrected meta-summary

Regenerated from `data/external/review_recompute.json` for deployable non-nested comparisons. Earlier draft headlines using oracle/test-selected baselines are superseded; the best-cheap choice inside the meta-analysis is itself test-selected and this caveat is documented in `docs/REVIEW_CROSSCHECK.md`.

<!-- BEGIN GENERATED META SUMMARY -->
- Non-C-MAPSS, deployable, non-nested, `selfN` excluded: -0.0467 (95% CI -0.0858 to -0.0077; k=5, I2=78.4%).
- Non-C-MAPSS, deployable, non-nested, `selfN` included: -0.0767 (95% CI -0.1327 to -0.0207; k=5, I2=90.6%).
- All non-nested deployable datasets, `selfN` excluded: 0.0008 (95% CI -0.0671 to 0.0686; k=7, I2=97.0%).
- All non-nested deployable datasets, `selfN` included: -0.0143 (95% CI -0.0858 to 0.0572; k=7, I2=97.4%).

PRONOSTIA-7 is nested inside PRONOSTIA-full, and XJTU-SY-8 is nested inside XJTU-SY-10; nested pairs are not treated as independent meta-analysis rows.
<!-- END GENERATED META SUMMARY -->

## Dataset coverage, splits, labels, and leakage controls

- **C-MAPSS FD001–FD004:** engine-level splits; FD001/FD003 70/15/15 engines, FD002 180/40/40, FD004 174/37/38; window counts and split files are in `data/processed_*/metadata.json` / `docs/SPLIT_CHECKSUMS.md`. Context/future window = 80/20 rows, stride 1; windows overlap within a unit/split but splits are engine-disjoint. Train-only feature/condition normalization; validation-only per-method threshold and score-mode selection (`src/data_pipeline.py`, `src/evaluation/eval_ad.py`). Strict clear-mask labels are the canonical headline; relaxed labels are a secondary sensitivity.
- **N-CMAPSS DS02-006:** 9 units, 3 engine-disjoint folds (test 3 units, validation 1, train remainder), context/future/stride 80/20/200; per-fold RUL thresholds and KMeans/per-regime normalization fit on train units only (`scripts/ncmapss_eval.py`). Single main source: `data/audit2/ncmapss_ds02_006.json`.
- **External gauntlets:** XJTU-SY-8 (8 units), XJTU-SY-10 (10), PRONOSTIA-7 (7), PRONOSTIA-full (17), battery (34 cells), milling (16 tools); 4–5 unit-disjoint folds; train-only KMeans/PCA/regime statistics and kNN bank (`scripts/gauntlet.py`, `data/external/bank_audit.json`). Labels are the life-fraction proxy described above; the milling adapter's stored `VB` labels are not used by default. Oracle `self` uses full-life early-window selection and is not deployable.
- **SMD:** 28 machines; per-machine train/test files; 100-cycle windows, stride 50; train-only PCA/KMeans/reference statistics; labels from the provided `test_label`/interpretation files (`scripts/audit2_smd.py`, `data/processed/audit2/smd.json`). That historical script associates a window with its **start** label while scoring all points in the window, including later points; its scores are not a no-look-ahead result at the label timestamp. No validation threshold or CI; adapter/sanity tests stored in the JSON.
- **Additional local-only artifacts:** TSB-AD-M and MSL/SMAP metadata exist in the private worktree but are not in the README headline table; synthetic experiments cover 93 configs x 3 seeds (279 runs) and are a generator-bias caution. Raw/processed data and per-window score arrays are intentionally not committed.
- **Leakage controls checked:** train-only normalization/banks, engine/unit-disjoint folds, validation-only per-method thresholds/selections, and stored controls (`data/processed_fd002/audit2/controls_fd002_fold0.json`). Reported winner and best-cheap labels are descriptive, picked on test AUROC; they are not validation-selected configurations. Historical leakage controls are documented in `docs/INTEGRITY_AUDIT.md`; the main N-CMAPSS source is the corrected train-bank run.

## Repository layout

| Path | Purpose |
|---|---|
| `src/` | Detector, data pipeline, evaluation, serving, training, alerting, and `src/models/` architecture code |
| `scripts/` | Gauntlet, audits, README generator, aggregate builder, fresh-clone check |
| `tests/` | Pytest suite (local-data tests skip cleanly when private artifacts are absent) |
| `docs/` | Protocol, split checksums, final reports/audits, figures, and claim/legal audits |
| `docs/internal/` | Internal/private logs and historical notes; not public-facing |
| `data/external/MANIFEST.md` | Dataset sources, provenance, and hashes |
| `data/external/readme_results.json` | Generated side-by-side/legacy/meta/cost aggregate for README verification |
| `data/external/*_gauntlet.json`, `*_jepa.json` | Licence-safe aggregate AUROC/CI artifacts used by the README check |
| `data/processed_fd00*/...` | Only selected small aggregate result JSONs (fold AUROCs, fairness summaries, pooled metrics, reference baselines) are committed; raw/processed arrays are ignored |
| `paper_icphm/` | Private manuscript sources/PDFs; ignored and optional; paper-dependent scripts warn/skip when absent |

## Data, licences, and download instructions

Do not assume code licensing covers data. The source-by-source audit is `docs/DATA_TERMS_AUDIT.md`; provenance is `data/external/MANIFEST.md`.

| Data | Checked source statement | Redistribution status |
|---|---|---|
| C-MAPSS FD002/FD004 | NASA Open Data Portal: licence not specified; a NASA-attributed Zenodo record says CC BY 4.0 | Preserve attribution/source distinction; no blanket redistribution claim |
| N-CMAPSS DS02-006 | Data descriptor: CC0 1.0; article: CC BY 4.0 | CC0 for the described dataset; derived raw arrays still not committed |
| XJTU-SY | Provider page permits public validation use and asks citation; no explicit redistribution licence found | Do not redistribute raw/derived files without owner review |
| PRONOSTIA/FEMTO | Challenge material public and citation requested; no explicit redistribution licence found | Do not redistribute without owner review |
| NASA battery | PCoE asks donor/repository acknowledgement; no dataset-specific licence found | Do not redistribute without owner review |
| NASA milling | PCoE identifies UC Berkeley BEST Lab; no explicit redistribution grant found | Do not redistribute without owner review |
| CWRU bearing | Not used in the paper; licence not verified | Excluded |

The MIT code licence does not override data terms. Download original datasets only from provider/source links in `data/external/MANIFEST.md`; do not copy restricted raw or per-window artifacts into the repo.

## Reproduce and validate

**Pinned environment:** Python 3.13.5 was used for `requirements-lock.txt`; ranges are in `requirements.txt`.

### A. Fresh-clone tests + table check (aggregates only)

After installing dependencies:

```bash
python scripts/fresh_clone_check.py
```

This clones the repo and runs `pytest` plus `scripts/generate_readme_table.py --check`. It verifies tests and that the README tables match committed aggregate JSONs; **it does not reproduce results from raw data and does not train models.** The individual commands are:

```bash
python -m pytest tests -q
python scripts/generate_readme_table.py --check
```

`scripts/check_headline_numbers.py` and `scripts/release_number_trace.py` gracefully warn/skip paper checks when `paper_icphm/` is absent. `scripts/verify_all.py` and `scripts/audit_numbers.py` are **private-worktree checks** that additionally require local ignored artifacts/raw data; they are not fresh-clone requirements.

### B. Full from-scratch training (requires raw datasets)

This is **not** a one-command fresh-clone workflow. Download the original datasets and follow the commands in `scripts/reproduce.ps1` / the training scripts; the reproduced pipeline needs raw data under `data/raw/` and will write ignored processed/checkpoint/result files. Aggregate table rebuilding from a full private worktree requires `scripts/build_readme_aggregates.py` and `scripts/generate_readme_table.py --write`. Split checksums are in `docs/SPLIT_CHECKSUMS.md`; protocol in `docs/PROTOCOL.md`; corrected claim review in `docs/REVIEW_CROSSCHECK.md`.

## Scope, caveats, and owner TODOs

- Research/evaluation code only; not a certified maintenance or safety-critical system.
- External labels are life-fraction proxies, external sample sizes are small, and confidence intervals can be wide; do not generalize these numbers to physical fault onset or factory deployment.
- The historical healthy-mean last-row baseline is post-hoc and unverified; its original scoring implementation and per-window outputs are missing. Do not cite its reported ranking or CI as independently reproduced.
- The MOMENT adapter is inconclusive; synthetic results carry a generator-bias caveat.
- No credentials are present; credential-like files are ignored/quarantined outside the repo. Rotate any previously exposed API key.
- [ ] Owner: fill author/contact/affiliation/ORCID fields.
- [ ] Owner: confirm funding, conflict-of-interest, AI-use, and venue disclosure requirements.
- [ ] Owner: choose code/paper/figure licence; do not infer from data terms.
- [ ] Owner: confirm no restricted raw or derived arrays are uploaded/archived.

See `docs/RELEASE_REPORT.md`, `docs/V9_REPORT.md`, `docs/CLAIMS_REGISTER.md`, and `docs/REVIEW_CROSSCHECK.md` for the detailed audit trail.
