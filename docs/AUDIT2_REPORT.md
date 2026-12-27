# AUDIT2 report - independent audit of the physics conditional-residual result

Pre-registration: docs/AUDIT2_PREREG.md (written before the blocks, incl. the SMD
addendum). Chronology, bugs and tags: docs/AUDIT2_LOG.md. Unattended, CPU-only
(8 cores, no GPU), ~2.5 h of actual compute in this session plus the Night-8
background folds that landed at the start.

## Verdict in one paragraph

The physics conditional-residual result SURVIVES the audit on C-MAPSS: the
numbers recompute exactly from the raw score artifacts, an independent
from-scratch reimplementation reproduces them to float precision, the leakage
guards and controls hold, and the gap survives giving every baseline explicit
operating-settings access (the B3 rule passes for all three families on both
datasets). What does NOT survive: robustness to operating-context
misspecification (a first-class limitation), transfer of the advantage to a
second domain with generic context (SMD: a tie with raw kNN), and the earlier
"JEPA beats raw kNN on both multi-regime datasets" line (FD004 5-fold pool
refutes it). The exact f spec is not what carries the gain: any single operating
setting suffices to define the regimes.

## Block A - number integrity and leakage

A1 (scripts/audit2_recompute.py, src/audit2_stats.py): all stored per-window
AUROCs and all pooled AUROCs recomputed with an independent rank-based AUROC ->
0 mismatches; the 8 documented numbers cross-checked in README,
PHYSICS_REPORT, CLAIMS_REGISTER and PAPER_DRAFT all match to 3 decimals; an
independent engine-level paired bootstrap (5 x 400) reproduces the stored CIs
within 0.002 on both datasets. One finding: the pooled AUROC is the
window-concatenated AUROC, which is lower than the mean of fold AUROCs (FD002
0.9235 vs 0.9357) - correct as documented but easy to misread.
Bootstrap unit tests (tests/test_audit2_stats.py): matches sklearn AUROC/AP with
ties; recovers a known effect; null CI contains 0 in >= 90/100 seeds; and on
engine-clustered data the engine-level CI is > 2x the window-level one, i.e. it
resamples ENGINES. PASS.

A2 (tests/test_audit2_guards.py): source guards (fit uses healthy TRAIN only,
bank healthy-train only, selection grid val-only), engine-disjointness of the
real fold splits, shuffled-label range on every stored fold/method, and a
synthetic regime-change control that asserts the residual absorbs the regime
while the raw control is regime-shifted. PASS.

A3 (scripts/audit2_controls.py, FD002 fold 0): shuffled labels are near chance
everywhere (0.485-0.516, guarded in A2); a deliberate healthy-bank leak does not
inflate (0.9374 vs honest 0.9395); test-based selection picks the same config as
val (0.0 inflation); an injection along the empirical degradation direction into
a held-out engine is flagged (Spearman 0.92, delay 58 windows at the 99.5%
threshold). PASS (the injection delay is long because the threshold is
conservative - see Block E).

A4 (scripts/audit2_independent.py): from-scratch sklearn/numpy reimplementation
(project code only for data loading). FD002 fold 0: physics 0.9404190901123416
vs project 0.9404190901123417, raw 0.8363659127901021 vs 0.8363659127901022.
FD004 fold 0: physics 0.9726956357342184 both, raw 0.8133003623053136 both.
PASS. The random-encoder baseline was not independently reproduced (its
architecture is project code and no random checkpoint exists) - logged cut.

## Block B - information fairness (the key question)

Setup note: in the baseline protocol the JEPA encoder and the random encoder
ALREADY receive the operating settings as input (`pooled(model, fut,
conditions)`), so the "physics got the settings and they did not" suspicion is
false before any new variant. B1 additionally gave each representation three
forms of explicit access - settings concatenated at scoring, per-regime
residualization of the embedding, per-regime banks - with the same 30-cell
val-only grid.

Pooled AUROC over all 5 folds (best variant per family in bold):

| family | FD002 | FD004 |
|---|---|---|
| physics 1b_regmean | **0.9235** | **0.9636** |
| JEPA plain / +ops / residual | 0.8469 / **0.8471** / 0.7889 | 0.8021 / 0.8016 / **0.8119** |
| random enc plain / +ops / residual | 0.7601 / 0.7600 / **0.7822** | 0.8354 / **0.8354** / 0.8230 |
| raw kNN plain / +ops / residual | 0.7464 / 0.7456 / **0.7472** | 0.8138 / 0.8130 / **0.8158** |

Physics vs the BEST information-matched variant of each family (paired engine
bootstrap, own implementation):

| family | FD002 | FD004 | B3 |
|---|---|---|---|
| JEPA | +0.0776 [+0.0280,+0.1287] | +0.1520 [+0.1081,+0.2000] | PASS |
| random enc | +0.1428 [+0.1033,+0.1825] | +0.1282 [+0.1041,+0.1539] | PASS |
| raw kNN | +0.1748 [+0.1175,+0.2313] | +0.1475 [+0.1183,+0.1832] | PASS |

B3 verdict: the claim "conditioning on operating context beats learned and
random representations" STANDS under the pre-registered rule. The gain is the
conditioning form (healthy-only conditional mean + kNN on residuals), not extra
information. Count-aware caveat: 3 matched variants x 3 families x 2 datasets
in this block on top of the Night-8 22 evaluations; the smallest margin
(FD002 vs JEPA, lower bound +0.028) would not survive a Bonferroni 99.75% bar;
the vs-random and vs-raw margins do.

B2 ablation of f (5-fold means; ablations, not a new primary):

| variant | FD002 | FD004 |
|---|---|---|
| primary (all settings) | 0.9235 | 0.9636 |
| no TRA | 0.8983 | 0.9365 |
| altitude only | 0.9358 | 0.9655 |
| Mach only | 0.9362 | 0.9652 |
| residual + raw | 0.9364 | 0.9655 |
| val-chosen 5 sensors | 0.9309 | 0.9594 |

Reading: the regime variable only needs one operating setting; TRA is not
needed; raw-back and sensor subsetting do not help. The per-regime conditional
mean is the robust idea; the exact 3-setting spec is not.

Knob budget (all methods): JEPA = 30 bank/k cells x 3-4 epoch grid on val, frozen
config; random enc / raw / PCA = the same 30 cells; physics methods = the same 30
cells, one fixed config each, no epochs; B1 matched variants = 3 variants x 30
cells per family. Selection effort is equal across methods; the physics family
tried more method variants in total (10 + 6 ablations), which is why the
count-aware caveat applies to the single best variant, not the family.

## Block C - completing the cuts

C1 DONE: FD004 replication and physics both at 5 folds now (fold 2 replicated
and screened in this session; wall-clock ~10 min for the screen). 5-fold
replication: JEPA 0.8021, random enc 0.8352, raw 0.8138, PCA 0.6624 -
JEPA vs random -0.0325 [-0.0894,+0.0199], vs raw -0.0109 [-0.0717,+0.0471]:
neither excludes zero. The earlier "JEPA > raw on both fresh splits" line is
refuted; the "dataset-dependent vs random encoder" line is confirmed.
C2 CUT (5 seeds/fold, epoch grid, MiniRocket, LSTM-AE: ~25 trainings x 1.5-2 h on
CPU, no GPU). C3 CUT for JEPA (training); the training-free 5-fold x 5-seed part
was not run - the time went to D3/E1 instead. C4 CUT (training interventions and
the shuffled-target bank control need new trainings).
C5 DONE (extended metrics from stored scores):
FD002 - physics 0.9235 (AUPRC 0.9845, relaxed 0.9679, Spearman 0.822, median
delay 9 cycles, 0.1 FA/engine) vs JEPA 0.8469 (0.9712, 0.9049, 0.733, 19, 0.1)
vs random 0.7602 vs raw 0.7464.
FD004 - physics 0.9636 (0.9754, 0.9897, 0.799, 21, 0.2) vs random 0.8352 vs raw
0.8138 vs JEPA 0.8021 (0.8532, 0.8387, 0.682, 5.5, 0.1).
PA-F1 is reported but labeled INFLATED (physics 1.000) and must not be quoted as
detection quality.

## Block D - generalization

D1 N-CMAPSS: SKIPPED, NASA distribution requires the data-use agreement form
(no credentials offline) - NOT EVALUATED, no negative claim.
D2 SMD (downloaded; design pre-registered before the run; adapter tests PASSED:
injected 1.0, trivial 0.726, shuffled 0.516, label alignment 0.990): residual
0.719 pooled vs raw 0.725; per-machine 0.840 vs 0.842; EDMD 0.609. With a
GENERIC context variable the conditional residual gives no advantage - the
C-MAPSS advantage does not transfer as-is. PSM/SWaT/WADI/KPI not attempted
(time). MSL/SMAP/SKAB from Night 8 stand (SKAB: EDMD 0.812 > raw 0.779).
D3 robustness (FD002 fold 0, frozen config): 1% settings noise -0.14 AUROC, 5%
-0.34, 5% drift -0.20, missing Mach -0.46 (to chance), unseen regime -0.37, 10%
mislabeled regimes -0.06. The method is brittle: accurate operating channels are
a hard requirement. (JEPA's degradation under the same perturbation was not run
- cores were busy - logged cut.)

## Block E - engine-level and calibration layer

E1 (FD002 all folds, thresholds from val only): empirical 99.5% threshold ->
realized healthy-window false-alarm rate 0.7-2.3% (nominal 0.5%), median
detection delay 4-16 cycles; POT/EVT threshold 0.0-1.9% FA, delay 6-16; CUSUM and
Page-Hinkley 4-15 cycles at 7.5-27% FA. The score supports a usable conservative
alerter; the EVT threshold is better calibrated than the empirical one.
E2 survival/entropy view CUT (2 h each, lowest remaining value) - logged.

## Block F - literature and claims

Primary sources opened (arXiv abstract pages fetched this session): CF-JEPA
2606.07031 [verified], SC-JEPA 2602.04643 [verified], HEPA 2605.11130 [verified].
CORRECTION: arXiv 2604.08460 is NOT the N-CMAPSS dataset paper; it is "A Machine
Learning Framework for Turbofan Health Estimation via Inverse Problem
Formulation" (Leyli-Abadi et al.) [verified]. H-CDE 2509.00639 [verified, Night
8]; NASA corrected-parameter practice [verified at NASA/TM-2013-217821 level,
Night 8]; the s1..s21 station mapping is the community mapping [secondary].
Conditional/OC-normalized residuals and HI construction are standard PHM
practice; random encoders being competitive with learned ones is consistent
with our own results. Novelty is at most the pre-registered, information-matched
evaluation - not the residual idea.

## Block G - product artifact

ResidualDetector: `context_warning()` added (flags query settings outside the
fitted envelope; radius persisted), tests for the warning and for torch-free
inference (subprocess: torch never imported at predict) - 6/6 detector tests
pass. Night-8 benchmark stands: 35.0 +- 3.1 ms per 4209 windows (10 runs), peak
10.9 MB. Release: no LICENSE file (owner decides; not invented), requirements,
checksums and commands in docs/release/README.md, reproduce.ps1 extended. The
"smoke run" is the test suite (a training smoke run would be hours).

## Final table

| claim | before | after audit | status |
|---|---|---|---|
| Operating-condition (per-regime) residual beats random encoder / raw kNN on multi-regime C-MAPSS | supported (Night 8) | recomputed exactly, independently reimplemented, matched-baseline B3 pass | SUPPORTED |
| Operating-condition (per-regime) residual vs JEPA | supported (Night 8) | B3 pass vs best matched JEPA variant on both datasets; smallest margin not Bonferroni-safe | SUPPORTED (family) / fragile margin |
| The exact f(alt, Mach, TRA) spec matters | implied | one setting suffices; TRA not needed | NOT SUPPORTED as a specific claim |
| Physics method is robust to context misspecification | untested | -0.14 at 1% noise, -0.46 missing Mach | REFUTED (new limitation) |
| Timing/scores are leakage-free | assumed | guards + controls + independent repro pass | SUPPORTED |
| JEPA > random encoder generally | refuted Night 7 | confirmed at 5 folds FD004 (-0.033 [-0.089,+0.020]) | REFUTED |
| JEPA > raw kNN on both fresh splits | exploratory claim | FD004 5-fold: -0.011 [-0.072,+0.047] | REFUTED |
| Generalizes to other domains | open | SKAB mixed, MSL weak, SMAP/SMD no advantage, N-CMAPSS NOT EVALUATED | NOT ESTABLISHED |
| TSB-AD gate | not evaluated | not evaluated | NOT EVALUATED |
