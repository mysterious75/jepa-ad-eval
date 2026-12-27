# V8 report (2026-12-23, second overnight session)

Pre-registration: docs/V8_PREREG.md (Stage 1), docs/V8_RULE_PREREG.md (rule from
the synthetic discovery half). Log: docs/V8_LOG.md. Timings: docs/TIMELOG.md.
Queue of unfinished items: docs/QUEUE.md.

## Stage 1 - bias fixes on existing data

Rerun discipline: scripts/gauntlet.py was extended additively (stored val AUROCs,
life fraction, IF/AE scores, deployable selfN variants, unit-centered controls,
optional --stratify). On milling the rerun reproduced every stored AUROC exactly
(0.5556 / 0.5897 / 0.4872 / 0.5385 / 0.7778 / 0.7436 / 0.8205 / 0.4487 / 0.7094 /
0.7179), so the extension is not a bug.

Results (data/external/v8_bias_fixes.json):

- 1a winner's curse: val-selected vs oracle-on-test best cheap baseline
  (mean margin over folds): PRONOSTIA-full -0.021 vs -0.208 (diff 0.19,
  val picks PCA every fold); PRONOSTIA 0.000 vs -0.148 (1 scorable fold,
  val picks raw); battery -0.165 vs -0.244 (self); XJTU-SY and milling
  identical (-0.117, -0.125). The val-selected baseline is not the test-best
  one on 3 of 5 datasets, so margins are noisy in both directions.
- 1b meta-analysis redo (margins res - best cheap, SE from the paired CI):
  non-C-MAPSS 6 datasets (N-CMAPSS, XJTU, PRONOSTIA, PRONOSTIA-full, battery,
  milling): pooled -0.105 [-0.175, -0.0346], PI [-0.264, +0.055], I2 82%;
  all 8 incl. FD002/FD004: -0.037 [-0.115, +0.041], PI [-0.255, +0.181],
  I2 96.7%; C-MAPSS only: +0.141 [+0.107, +0.175]. Leave-one-out changes no
  conclusion. FD002/FD004 are dependent (same fleet) - flagged.
- 1c metric artifact: per-unit AUROC / rank-within-unit pooled / mean Spearman,
  stored per dataset. XJTU-SY raw 0.922 vs self 0.949 per-unit (pooled 0.692
  vs 0.814); PRONOSTIA raw 0.817 vs self 0.923; milling raw 0.667 vs self 1.0;
  battery random 0.712 vs self 0.692. The winner is unchanged per-unit, but
  the raw-kNN deficit is largely a unit-offset artifact of the pooled metric.
- 1d deployability: selfN (first-N windows, N val-selected) is 0.868 XJTU-8,
  0.846 PRONOSTIA, 0.725 battery (dataset best), 0.707 PRONOSTIA-full, 0.611
  milling, 0.728 XJTU-10. Unit-centered raw kNN (cx) and unit-centered random
  encoder (cr) are 0.658/0.722 XJTU, 0.756/0.846 PRONOSTIA, 0.588/0.494
  battery, 0.586/0.577 milling - simple centering does not reproduce the
  self-baseline's advantage. Contaminated start: the earlier audit showed the
  life-fraction self-baseline still at 0.814/0.937 (XJTU/PRONOSTIA) when the
  reference starts inside the 10-20% band.
- 1e label sensitivity: winners at last 10/20/30/40/50% of life: battery
  random at every level; PRONOSTIA self at every level; milling self at 20-50%
  (10% band not computable); XJTU-SY MiniRocket 0.826 at 10% (self 0.819) but
  self at 20-50%. So the 50% winner is label-robust for 3 of 4 datasets only.
- 1f applicability matrix (stored per dataset): contexts are constant on
  PRONOSTIA cond 1 (K=1 -> context methods N/A, removed from the failure
  count); PRONOSTIA-full K=3 but context explains only 0.6% of sensor-summary
  variance; XJTU K=2 (r2 0.08), battery K=5 (r2 0.20), milling K=8 (r2 0.03).
- 1g power: MDE at 80% power = 2.8 x SE; > 0.1 for most pairs on all external
  datasets -> most external comparisons are underpowered (fig15).
- 1h number audit: audit_numbers.py extended to PAPER_DRAFT, FINAL_REPORT and
  V8_REPORT and wired into verify_all.py; all numbers now trace to artifacts.
  Fixed: PAPER_DRAFT mixed plain and ops-residualized C-MAPSS variants
  (0.782/0.812/0.816 were residualized; plain is 0.760/0.802/0.814);
  CLAIMS_REGISTER rebuilt (stale N-CMAPSS and milling rows); SCOUT_REPORT
  updated for the log1p milling fix and the extended variants.

## Stage 2 - controlled synthetic study

scripts/synth_degradation.py: 20 units x 200 steps, 6 sensors, K in {1,3,6}
regimes, context R^2 in {0.1,0.5,0.9}, linear/nonlinear mapping, unit offset
0.5/2.0, onset 40-70% of life, degradation type drift / dynamics-only / variance
/ regime-dependent / none, regime coverage seen/unseen, context noise 0/0.2.
93 configs x 3 seeds = 279 runs, 6 cheap methods (raw, residual, z-score, PCA,
random encoder, self-baseline), reduced bank/k grid [100, 500, all] x [1, 5]
applied to every method. Cuts: JEPA / LSTM-AE / IForest on synthetic (queued via
`python scripts/gauntlet.py data/external/synth/<cfg>.npz`), 3 seeds only,
20-unit scale.

Results (data/external/synth_analysis.json):
- The self-baseline won ALL 279 runs. Mean margin over the next-best cheap
  method by degradation type: drift +0.136, dynamics +0.199, variance +0.170,
  regime-dependent +0.156, NONE +0.193. The no-degradation null shows the
  self-baseline scores 0.699 AUROC with no anomaly at all - its win is partly a
  within-unit temporal-drift artifact (the early reference is regime-mismatched
  and the score grows with time). Its margin on real degradation is NOT larger
  than on the null.
- The context residual never won: mean margin -0.154 (drift) to -0.206
  (variance), and -0.185 on the null. Unseen test regimes changed the residual
  margin little (-0.172 vs -0.177 seen) because KMeans assigns the unseen
  regime to the nearest cluster and the residual stays large and monotone.
- The random encoder never won (mean margin -0.178 to -0.228).
- Rule induction (discovery half only, docs/V8_RULE_PREREG.md): the margin
  trees are dominated by context R^2 for the residual, but every leaf is
  negative for res/random and positive for self. Validation-half winner hit
  rate 132/132 - uninformative, because the majority-class predictor (always
  self) scores the same.
- 2d answers: (i) no synthetic setting where a learned/random encoder beats all
  cheap baselines - JEPA was not run here (cut); (ii) the self-baseline breaks
  only in the sense that its advantage persists with no degradation at all -
  it is inflated, not fragile; (iii) context conditioning breaks with unseen
  regimes and context noise in the sense that it never wins to begin with;
  (iv) the synthetic rule does NOT agree with the real C-MAPSS result (where
  the residual wins) - the generator does not model the C-MAPSS regime structure
  where per-condition centering is decisive.

## Stage 3 - fresh real data

- PRONOSTIA-full (17 bearings, 3 conditions, local): predictions written
  BEFORE the run in docs/V8_PREDICTIONS.md (predicted winner: self-baseline).
  RESULT: self 0.813 (prediction HIT), raw 0.729, residual 0.730, random 0.722,
  IForest 0.775, selfN 0.707; residual vs random +0.008 [-0.059, 0.069],
  residual vs self -0.084 [-0.178, -0.001].
- XJTU-SY 10 bearings (Zenodo rars, conditions 1-2 complete): self 0.776 best,
  selfN 0.728, random 0.720, residual 0.701; residual vs self -0.076
  [-0.203, +0.047] (now includes zero - the self advantage over residual is
  not CI-backed on the fuller set).
- XJTU-SY full: the two Zenodo rars (35Hz12kN + 37.5Hz11kN, 1.05 GB) were
  downloaded in the background this run; extraction and the 10-bearing gauntlet
  is queued if it did not finish.
- Kaggle compute path: kaggle/xjtu_features kernel folder + scripts/kaggle_pipeline.py
  are ready (username vedkumr); the push was not attempted this run (queued:
  `python scripts/kaggle_pipeline.py kaggle/xjtu_features`).
- Paderborn KAt, Tennessee Eastman, wind SCADA, SKAB, CALCE: not obtained
  (queued).

## Stage 4 - learned models on external datasets

JEPA (scripts/jepa_external.py; frozen-style recipe: 5 epochs, val kNN5 epoch
rule, same window/encoder knobs for JEPA; 1 seed - cut: 3-5 seeds):

| dataset | JEPA | random encoder | self | best cheap |
|---|---|---|---|---|
| XJTU-SY | 0.700 | 0.769 | 0.814 | 0.814 (self) |
| PRONOSTIA (cond 1) | 0.796 | 0.772 | 0.908 | 0.908 (self) |
| battery | 0.525 | 0.708 | 0.620 | 0.708 (random) |
| milling | 0.675 | 0.778 | 0.821 | 0.821 (self) |

PRONOSTIA-full: JEPA 0.640 vs random 0.722. Paired unit-bootstrap JEPA - random:
XJTU -0.068 [-0.157, -0.025]; battery -0.182 [-0.267, -0.089]; PRONOSTIA +0.024
[-0.013, 0.063]; milling -0.103 [-0.275, 0.071]. JEPA beats the random encoder
nowhere with a CI and is significantly worse on two datasets; it never beats
the best cheap baseline.

Foundation model (MOMENT-1-base, zero-shot embeddings + the same kNN grid;
scripts/moment_external.py, .venv_moment with Python 3.11 and numpy 1.25.2):
battery 0.477, XJTU-SY 0.494, PRONOSTIA 0.507, PRONOSTIA-full 0.525, milling
0.453 - at or below chance on every dataset, never beating the best cheap
baseline. Answer to "do foundation models win anywhere?": no (one model,
zero-shot). Chronos/TimesFM remain queued. Answer to "does JEPA win anywhere?": not on
any external dataset tested. Foundation models: MOMENT could not be installed
(momentfm forces a numpy rebuild on Python 3.13); scripts/moment_external.py is
ready and queued. Context-residualized embedding variants were not run (cut).

## Stage 5 - literature and claims

Verified this run (web-searched): TSB-AD (NeurIPS 2024 D&B, arXiv 2406.17876),
XJTU-SY (Wang et al., IEEE TR 69(1), 2020), N-CMAPSS (Arias Chao et al., Data
6(1):5, 2021, CC BY 4.0). Not re-verified this run: MiniRocket, Saxena 2008,
Nectoux 2012, Paderborn, Chen 2026 - the paper tags them as in earlier runs and
no longer cites Chen 2026 for "random encoders are competitive".
The claims register rebuild is queued (CLAIMS_REGISTER rows 23 and 27 still
carry stale numbers from before the bank fix and the milling log1p fix).

## Stage 6 - paper and release

PAPER_DRAFT rewritten with the V8 evidence and figures fig12-fig15 added
(winner heatmap, forest with C-MAPSS, synthetic win-map, MDE plot). Release
folder and latency benchmark: queued (scripts listed in docs/QUEUE.md).

## Claim | Before | After | Status

| claim | before | after | status |
|---|---|---|---|
| Context residual margin outside C-MAPSS | -0.129 [-0.197, -0.062] (5 datasets, C-MAPSS excluded) | -0.105 [-0.175, -0.035] (6 datasets incl. N-CMAPSS); all 8: -0.037 [-0.115, 0.041] | supported (negative outside C-MAPSS), not distinguishable from zero overall |
| Context family wins on PRONOSTIA-full | untested (cond 1 only) | residual 0.730 vs self 0.813 | refuted on the full set |
| Self-baseline deployable | open (life fraction ORACLE) | selfN best on XJTU-SY-8 and battery | supported on 2 datasets, not on milling/PRONOSTIA-full |
| Self-baseline advantage is real detection | supported | per-unit winner holds, but synthetic null gives self 0.699 with no anomaly | downgraded to "partly artifact" |
| JEPA helps on external data | untested | -0.068/-0.182 with CIs, +0.024/-0.103 without | refuted |
| Winner's-curse size | unknown | up to 0.19 margin; 3/5 datasets pick a non-oracle baseline | new, supported |
| XJTU-SY 10 bearings | 8-bearing mirror | 10 bearings, cond 1-2 | self still best, margin over residual not CI-backed |
