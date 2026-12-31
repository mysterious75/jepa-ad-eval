# Reproducibility notes: C-MAPSS and historical SMD

## C-MAPSS post-hoc healthy-mean last-row baseline

The stored `data/external/review_recompute.json` aggregate reports 0.9266
(FD002) and 0.9566 (FD004) for the post-hoc healthy-mean last-row baseline,
along with paired bootstrap intervals. The original full scoring implementation,
configuration and per-window output for that baseline were not located in this
workspace or the inspected git history. **The values and their paired intervals
remain unverified**, not disproved; they should not support claims that the
baseline matches or beats another method until the original procedure or
per-window scores are recovered.

One independently documented interpretation—processed last row, healthy-train
KMeans regime means, and validation-selected bank/k—produced 0.7124 and 0.7718.
It is a different, explicitly specified interpretation and is **not** a
replacement for the missing original method. The private local audit is at
`reports/local/cmapss_raw_reproduction/REPORT.md`; it and its derived
per-window arrays are intentionally not redistributed.

The same local audit rebuilt the FD002/FD004 future windows, labels, operating
settings and engine identifiers for five historical random splits from the raw
files, reproducing the operating-condition residual and saved-checkpoint JEPA
scores within floating-point tolerance. It did not independently retrain JEPA
or rebuild its context windows. The five test splits overlap in engine identity,
so they are not five mutually disjoint cross-validation folds.

The post-hoc processed future-window mean AUROCs were reproduced, but the
historical bootstrap confidence intervals were not. In the historical
`docs/REVIEW_CROSSCHECK.md` row 2, the listed FD002 fold values
0.8053/0.6627/0.8135/0.8126/0.8161 average 0.78204, not 0.8962. The local
rebuild of the future-mean baseline instead produced fold AUROCs approximately
0.8984/0.8822/0.8923/0.8981/0.9099, mean 0.8962, pooled 0.8652. The original
CI generation code is still needed to resolve that discrepancy.

## Historical SMD timestamp alignment

`scripts/audit2_smd.py` constructs each feature window from observations
`[start, start + 100)` but assigns it the label at `start`. Its score therefore
uses observations after that label timestamp. This can be a valid description
of a retrospective window-based calculation, but it is not a no-look-ahead
score available at the start timestamp. Do not directly compare those historical
SMD figures with the point-aligned TemporalGuard experiment in
`docs/TEMPORAL_GUARD_REPORT.md`.
