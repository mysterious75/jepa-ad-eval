# AUDIT2 summary (Night 9)

Does the conditional residual survive an independent audit? YES on C-MAPSS: every quoted number recomputes exactly from the
raw score artifacts, a from-scratch reimplementation reproduces it to float precision (0.9404190901123416 vs ...17),
leakage guards and controls hold, and the pre-registered B3 rule passes: physics 0.9235/0.9636 still beats the best
information-matched JEPA (+0.078/+0.152), random encoder (+0.143/+0.128) and raw kNN (+0.175/+0.148) with CIs excluding
zero on BOTH datasets - the JEPA/random encoders already receive the operating settings as input, so it is not an
information advantage. What did NOT survive: robustness to context misspecification (-0.14 AUROC at 1% settings noise,
-0.46 with a missing Mach channel, -0.37 in an unseen regime), and the exact f spec (altitude or Mach alone does as well;
TRA is not needed). FD004 is now 5/5 folds (physics 0.9636; replication JEPA 0.8021 vs random 0.8352, raw 0.8138).
Single-regime: no CI-backed physics advantage (FD001 0.967 vs random 0.972); JEPA-vs-random is settled as
dataset-dependent (FD004 refuted at 5 folds). Second domain: SMD residual 0.719 vs raw 0.725 - no transfer advantage with
generic context; N-CMAPSS NOT EVALUATED (NASA form); TSB-AD NOT EVALUATED.
Top 5 next steps: (1) 5 JEPA seeds/fold + training-based interventions (cut for CPU time); (2) a context-robust residual
(regime posterior weighting instead of hard assignment); (3) engine-level EVT-calibrated alerter + RUL Spearman evaluation;
(4) N-CMAPSS or another dataset with true operating variables to test transfer; (5) a cheap PHM baseline citation
pass, since the residual idea itself is standard practice.
