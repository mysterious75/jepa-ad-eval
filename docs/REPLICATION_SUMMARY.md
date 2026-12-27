# Replication summary (Night 7)

Fresh 3-way engine splits (5 folds, seed 42+fold), frozen config `configs/frozen_v6.yaml`.
Every method got the same bank/k grid, selected on val only. Full detail: REPLICATION_REPORT.md.

- FD002 (5 folds): JEPA 0.847 vs random encoder 0.760 (+0.0867 [0.0550, 0.1176]), raw kNN
  0.746 (+0.1002 [0.0410, 0.1565]), PCA kNN 0.680 (+0.1668 [0.1039, 0.2259]).
- FD004 (2 of 5 folds - budget cut): JEPA 0.861 vs random encoder 0.865 (-0.0043
  [-0.0291, 0.0175] - NOT an advantage), raw kNN 0.784 (+0.0748 [0.0058, 0.1540]), PCA 0.690.
- Pre-registered rule "JEPA > random encoder on multi-regime" required both CIs to exclude
  zero: NOT met (FD004 includes zero). "JEPA > raw kNN" met on both fresh splits, which
  contradicts the unresolved FD002 result on the original split.
- Bank selection was unstable across folds (size2000/500/stride4/regimebal all selected).
- Mechanism: per-regime banks at k20 helped FD002 (+0.010) and hurt FD004 (-0.012) - the
  causal silhouette hypothesis is NOT supported; the mechanism stays correlational.
- JEPA beats PCA-kNN on both fresh splits. FD001/FD003 were not re-run (single-regime; no
  JEPA advantage in Night 5 stands). TSB-AD gate remains NOT EVALUATED.
- Overall: PARTIAL replication - the advantage over random encoders is dataset-dependent
  (FD002 yes, FD004 not shown), not a general multi-regime effect.
