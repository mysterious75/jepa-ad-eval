# Replication report (Night 7)

Pre-registered in docs/REPLICATION_PREREG.md before any fold ran. Frozen configuration:
configs/frozen_v6.yaml (sha256 pinned in scripts/frozen_config.py): JEPA bank 250, k 20,
euclidean, mean pooling, EMA target; epoch rule = val strict AUROC of target-knn5.

## Design actually run

- 5 seeded 3-way engine splits per dataset (70/15/15, seed 42+fold) in fresh directories.
- Each method (JEPA 1 training seed per fold, random-init encoder, raw future window, PCA32)
  was scored over the same bank/k grid {100,250,500,1000,2000,all} x {1,3,5,10,20} x
  {stride-4, regime-balanced}, selected on val per fold.
- Pooled AUROC over all fold test windows with a paired engine bootstrap (B=2000).
- FD002: 5 folds. FD004: 2 folds (budget cut, logged). FD001/FD003: not re-run (cut).
- Cuts (declared): 1 JEPA seed per fold (directive asked 5); epoch grid {5,10,20} FD002 /
  {5,10,20,30} FD004 (50 cut); MiniRocket and LSTM-AE not run on folds; mechanism
  interventions needing new training cut.

## Results

| dataset | folds | JEPA | rndenc | raw_fut | pca32 |
|---|---|---|---|---|---|
| FD002 | 5 | 0.8469 | 0.7602 | 0.7464 | 0.6802 |
| FD004 | 2 | 0.8611 | 0.8655 | 0.7844 | 0.6900 |

Paired bootstrap (JEPA minus baseline, 95% CI):

| comparison | FD002 | FD004 |
|---|---|---|
| vs random encoder | +0.0867 [0.0550, 0.1176] | -0.0043 [-0.0291, 0.0175] |
| vs raw kNN | +0.1002 [0.0410, 0.1565] | +0.0748 [0.0058, 0.1540] |
| vs PCA32 kNN | +0.1668 [0.1039, 0.2259] | +0.1714 [0.1068, 0.2411] |

Per-fold JEPA/rndenc test AUROC (FD002): 0.8855/0.8005, 0.8881/0.7840, 0.8206/0.7598,
0.8810/0.7994, 0.8709/0.8049. FD004: 0.9293/0.8805, 0.8516/0.8568.

The per-fold bank/k selected for JEPA varied (size2000_k20 twice, size500_k20 twice,
stride4_k20 once on FD002) - no stable bank size emerged.

## Against the pre-registered criteria

1. "JEPA > random encoder on multi-regime": required pooled CIs excluding zero on BOTH
   FD002 and FD004. **NOT met** - FD004's CI includes zero (and FD004 has 2/5 folds).
   The original-split FD004 result (+0.0411 CI-backed) did not reproduce on fresh folds.
2. "JEPA > raw kNN": **met on both fresh splits** (both CIs exclude zero). This is
   stronger than the original split, where FD002-vs-raw was unresolved - so treat the
   improvement as uncertain, not established: 1 seed per fold and FD004 2 folds.
3. "JEPA > PCA32 kNN": met on both fresh splits.
4. "Bank size is a lever": not re-tested (cut).
5. Mechanism causal: per-regime banks helped FD002 (+0.010) but hurt FD004 (-0.012) ->
   not supported; mechanism remains correlational.
6. TSB-AD gate: still NOT EVALUATED (adapter invalid, no raw archive).

## Honest bottom line

On fresh engine splits the JEPA advantage over a random-init encoder is dataset-dependent:
strong on FD002, not shown on FD004. The advantage over raw-window kNN and PCA-kNN
replicates on both fresh splits. This does not establish a general multi-regime benefit;
the claim in the claims register is downgraded accordingly.
