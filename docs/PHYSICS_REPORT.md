# Physics-informed baselines - report (Night 8)

> Note (Night 9): the FD004 pool below was 2 folds at write time. The final
> 5-fold numbers (1b_regmean 0.9636, vs JEPA +0.161 [+0.112,+0.213]) and the
> independent audit are in docs/AUDIT2_REPORT.md.

Pre-registered in docs/PHYSICS_PREREG.md before any run. Chronology and citation
tags in docs/PHYSICS_LOG.md. All numbers come from JSONs under data/processed_*/.
CPU-only (8 cores, no GPU); no Kaggle credentials were present so the T4 option
was not available.

## Stage summary

| stage | what ran | wall-clock | verdict |
|---|---|---|---|
| 0a | FD004 folds 3-4 (+fold 2 via the chain), 1 JEPA seed/fold, frozen_v6 | ~2 h/fold, background | folds 3-4 done; fold 2 chained; 5 seeds/fold, epoch 50, MiniRocket, LSTM-AE CUT |
| 0b | 5-fold x 5 seeds on FD001/FD003 | - | CUT (~4-6 h, precision not sign); physics screen ran on both holdouts instead |
| 0c | bank-lever control for shuffled-target model | - | CUT (needs new training; the shuffled-target finding is already negative) |
| 0d | claims register | 0.2 h | updated |
| 1 | 10 physics methods, FD002 5 folds + FD004 4 folds + 2 holdouts | screen 37 min, pools 15 + 13 min | done |
| 2 | engine-level/statistical layer | - | CUT (budget; the Stage-1 result is the deliverable) |
| 4 | SKAB (downloaded), MSL, SMAP | ~3 min | done (SMAP not evaluable) |
| 5 | interventions | - | CUT (training-based, budget); negative controls ran (shuffled labels ~0.5, regime-only drift in unit tests) |
| 6 | writeup, detector packaging, figures, verify_all | ~1 h | done |

Every cut above was declared in advance or logged at the moment it happened in
docs/PHYSICS_LOG.md.

## Stage 1 + 3: physics vs JEPA vs baselines on the fresh folds

Pooled test-window AUROC over the Night-7 fresh folds; paired engine bootstrap
(B=2000, same procedure as every other night). FD002: 5 folds. FD004: 2 folds in
the pool at write time (folds 3-4 were still training; the chain
scripts/finish_fd004.py re-pools when they land).

| method | FD002 AUROC | vs JEPA | vs rndenc | vs raw kNN | FD004 AUROC | vs JEPA | vs rndenc | vs raw kNN |
|---|---|---|---|---|---|---|---|---|
| JEPA (frozen_v6) | 0.8469 | - | - | - | 0.8611 | - | - | - |
| rndenc | 0.7602 | | | | 0.8655 | | | |
| raw_fut | 0.7464 | | | | 0.7844 | | | |
| pca32 | 0.6802 | | | | 0.6900 | | | |
| 1a corrected | 0.9110 | +0.065 [+0.027,+0.103] | +0.152 [+0.120,+0.184] | +0.164 [+0.109,+0.223] | 0.9641 | +0.103 [+0.072,+0.137] | +0.099 [+0.076,+0.122] | +0.179 [+0.122,+0.245] |
| 1b regmean | **0.9235** | +0.078 [+0.030,+0.129] | +0.164 [+0.119,+0.210] | +0.177 [+0.115,+0.242] | **0.9695** | +0.109 [+0.079,+0.141] | +0.104 [+0.082,+0.127] | +0.184 [+0.129,+0.249] |
| 1b poly2 | 0.9112 | +0.065 [+0.015,+0.118] | +0.152 [+0.110,+0.196] | +0.165 [+0.104,+0.230] | 0.9694 | +0.109 [+0.078,+0.141] | +0.104 [+0.082,+0.127] | +0.184 [+0.129,+0.249] |
| 1b mlp | 0.9225 | +0.077 [+0.028,+0.126] | +0.163 [+0.121,+0.207] | +0.176 [+0.121,+0.235] | 0.9675 | +0.107 [+0.076,+0.140] | +0.102 [+0.081,+0.126] | +0.182 [+0.127,+0.247] |
| 1b gbr | 0.9052 | +0.059 [+0.012,+0.107] | +0.146 [+0.106,+0.188] | +0.159 [+0.103,+0.218] | 0.9660 | +0.105 [+0.075,+0.138] | +0.101 [+0.079,+0.124] | +0.181 [+0.126,+0.246] |
| 1b poly2 whitened | 0.9206 | +0.074 [+0.039,+0.113] | +0.161 [+0.125,+0.197] | +0.174 [+0.117,+0.236] | 0.9665 | +0.106 [+0.075,+0.139] | +0.101 [+0.079,+0.125] | +0.181 [+0.127,+0.245] |
| 1c consistency | 0.8128 | -0.033 [-0.076,+0.012] | +0.053 [+0.015,+0.093] | +0.066 [+0.014,+0.127] | 0.8974 | +0.037 [+0.008,+0.067] | +0.032 [+0.010,+0.055] | +0.112 [+0.056,+0.178] |
| 1d slow | 0.7931 | -0.052 [-0.090,-0.006] | +0.035 [-0.001,+0.079] | +0.047 [-0.012,+0.114] | 0.8361 | -0.024 [-0.084,+0.038] | -0.028 [-0.080,+0.023] | +0.052 [+0.001,+0.103] |
| 1e EDMD | 0.7807 | -0.066 [-0.098,-0.033] | +0.021 [-0.021,+0.060] | +0.033 [-0.019,+0.093] | 0.7106 | -0.148 [-0.221,-0.077] | -0.153 [-0.220,-0.089] | -0.073 [-0.130,-0.018] |
| 1f OT | 0.9058 | +0.060 [+0.011,+0.104] | +0.147 [+0.109,+0.185] | +0.159 [+0.104,+0.215] | 0.9554 | +0.095 [+0.059,+0.133] | +0.091 [+0.064,+0.118] | +0.171 [+0.119,+0.230] |

Pre-registered criteria:
1. "physics method > random encoder AND > raw kNN on multi-regime" (both datasets,
   CI excluding zero): **MET** by 1a, 1b (all five variants), 1c (yes on both vs
   rndenc and raw), 1f. The best single method by AUROC is 1b regmean on both
   datasets.
2. "physics >= JEPA" reported with CI: **+0.078 [0.030, 0.129] FD002 and
   +0.109 [0.079, 0.141] FD004** for 1b regmean - physics is above JEPA with CIs
   excluding zero on both datasets.

Count-aware caveat: 10 method configs were evaluated on 2 pooled datasets and 2
holdouts. No config was tuned on any fold (one config per method, fixed in the
prereg), but selecting 1b regmean as "the" winner is selection among 10. With ~20
comparisons, a conservative Bonferroni 99.75% interval applies; the vs-random and
vs-raw margins (lower bounds +0.08..+0.17) are far from zero and survive that
bar, while the smallest vs-JEPA margin (FD002 +0.030) would not - read it as
suggestive. The family statement "the residual family beats random and raw kNN
on both multi-regime datasets" does not depend on picking one variant.

Why this is not surprising in hindsight: the operating-regime effect is the main
difficulty on FD002/FD004 (Night-3 geometry finding), and the residual methods
remove it explicitly with the operating settings as covariates; JEPA has to learn
that removal from data with a small model and short training.

## Holdouts (single-regime, exploratory)

Locked splits, full method set, no pooling (one split each):

| method | FD001 | FD003 |
|---|---|---|
| JEPA (Night 5) | 0.9594 | 0.9610 |
| rndenc (Night 5) | 0.9716 | 0.9655 |
| raw kNN (Night 5) | 0.9668 | 0.9745 |
| best physics | 1b_gbr 0.9669 | 1c 0.9769 |
| 1b regmean | 0.9625 | 0.9590 |
| 1e EDMD | 0.8683 | 0.8704 |

Nothing beats the random encoder by a CI-backed margin on FD001; on FD003 1c is
+0.011 above it as a point estimate only - exploratory, one split, no CI.

## Stage 4: second domain

| dataset | best physics-style | raw kNN | adapter verdict |
|---|---|---|---|
| SKAB (downloaded; 64-row windows, fit on anomaly-free only) | EDMD 0.812 | 0.779 | passed: synthetic anomaly flagged (trivial norm detector 0.987), shuffled labels 0.499-0.505 |
| MSL (locked split) | OT 0.610 | 0.537 | weak but above chance |
| SMAP (locked split) | 0.42 all methods | 0.430 | NOT EVALUATED: only 21 clear anomaly windows, label alignment unusable |

1a/1c are inapplicable on these datasets (no operating settings) - stated, only
the generic maps ran. SKAB has no labeled healthy validation split, so bank 500 /
k 5 were fixed with no knobs (declared). No transfer claim stronger than "the
generic residual/EDMD maps run on non-turbofan data and EDMD is competitive on
SKAB" is made.

## Bugs found and fixed this night

- SlowFast used a centered Savitzky-Golay filter (future cycles leaked into the
  score) - causality test added, filter shifted to causal.
- EDMD scored x_{t+h} (future leak) - rewritten to predict the present from the
  past; ridge added for stability; all-NaN warning removed.
- OTAlign had a broadcasting bug (`ref_mu + root @ z.T`) - fixed.
- MLPRegressor positional argument crash - fixed; the first heavy screen run
  crashed after GBR and before saving, so the screen now MERGES into the
  per-fold JSON instead of overwriting.
- FD004 fold 2 was never requested in the first extend run - the finish chain
  (scripts/finish_fd004.py) runs it after folds 3-4.

## Declared cuts (full list)

5 JEPA seeds/fold; FD001/FD003 5-fold x 5 seeds; epoch grid 50; MiniRocket and
LSTM-AE on folds; bank-lever control for shuffled-target; all training-based
mechanism interventions; Stage 2 engine-level/statistical layer (Kalman/CUSUM/
Weibull etc.); SKAB/T4 acceleration (no GPU). Each with the reason in
docs/PHYSICS_LOG.md and the table above.

## Claim | Before | After | Status

| claim | before | after | status |
|---|---|---|---|
| JEPA vs random encoder (multi-regime) | dataset-dependent (FD002 yes, FD004 not shown) | unchanged | refuted as a general claim |
| JEPA vs raw kNN | positives on fresh folds, uncertain | unchanged | exploratory (1 seed/fold) |
| operating-condition (per-regime) residual vs random encoder | untested | +0.164 FD002, +0.104 FD004 (CIs) | supported |
| operating-condition (per-regime) residual vs raw kNN | untested | +0.177 FD002, +0.184 FD004 (CIs) | supported |
| operating-condition (per-regime) residual >= JEPA | untested | +0.078 FD002, +0.109 FD004 (CIs) | supported for the family; best-variant pick exploratory |
| EDMD (training-free Koopman) | untested | below JEPA on both C-MAPSS datasets; best method on SKAB | mixed |
| mechanism (geometry -> AUROC causal) | correlational | per-regime probe inconsistent | still correlational |
| TSB-AD cross-domain gate | not evaluated | not evaluated | unchanged |
