# Physics summary (Night 8)

Does a physics-informed/training-free method beat random encoder, raw kNN and JEPA on
multi-regime C-MAPSS? YES on the fresh folds: conditional sensor residuals f(altitude, Mach,
TRA) + kNN scored 0.9235 FD002 (5 folds) and 0.9695 FD004 (2 folds pooled at write time),
with paired CIs excluding zero against rndenc, raw kNN and JEPA on both datasets. The cheapest
fitter (per-regime mean) was as good as GBR/MLP, so the gain is operating-condition removal,
not model capacity. Corrected parameters and OT alignment also beat the baselines; EDMD and
slow-fast smoothing did not.
Did the JEPA-vs-random result settle? It stayed dataset-dependent (FD002 yes, FD004 not
shown); the physics baselines now beat JEPA on both multi-regime datasets.
Second domain? SKAB downloaded and passed adapter checks: EDMD 0.812 > raw 0.779; MSL weak
(OT 0.610); SMAP not evaluated (label alignment). No strong transfer claim.
Top 5 next steps: (1) re-pool FD004 at 5 folds when the background chain lands; (2) 5 JEPA
seeds/fold for the headline CIs; (3) causal mechanism probes with training interventions;
(4) engine-level alert metrics for the residual detector (delay, false alarms, RUL Spearman);
(5) second SEED domain with real operating settings (e.g. N-CMAPSS) for the operating-condition (per-regime) residual.
