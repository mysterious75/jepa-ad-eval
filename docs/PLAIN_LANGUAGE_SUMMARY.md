# Plain-language summary

Industrial machines degrade over time, and detecting that degradation early is
important for maintenance. Many research papers test learned representations
on one simulated engine dataset (C-MAPSS) and report large gains over older
methods. We asked whether those gains hold when the comparison is made fair:
the same train/validation/test units for every method, the same search budget,
and confidence intervals computed by resampling whole units.

We tested ten method families on six public degradation families (nine
settings): simulated turbofan engines (C-MAPSS FD002/FD004, N-CMAPSS), real
bearing run-to-failure tests (XJTU-SY, PRONOSTIA), NASA batteries and NASA
milling tools. A detector that subtracts the expected behaviour for each
operating regime (a context-conditioned residual) works very well on C-MAPSS
(0.9235/0.9636 AUROC), but it is never the best method on any other dataset.
Outside C-MAPSS, its pooled margin against deployable cheap baselines (oracle
`self` excluded; `selfN` excluded) is negative (-0.0467 [-0.0858, -0.0077]).
The winner depends on the data family: a within-unit self-baseline on bearings and
milling, a random encoder on N-CMAPSS, and the conditional residual only on C-MAPSS.
The healthy-mean last-row and future-window-mean simple baselines were added
post-hoc / exploratory after the review, not pre-specified; reported winner and
best-cheap rows are descriptive, picked on test AUROC, while per-method settings
are validation-selected. External gauntlet AUROCs use a life-fraction proxy
(`f > 0.5`), not physical fault onset; see `README.md` and
`data/external/MANIFEST.md` for the label/author caveats.
The historical healthy-mean last-row numbers and intervals are unverified: the
original baseline generator and per-window scores have not been located.

A JEPA encoder trained with the same settings never beats a randomly
initialised encoder with a confidence interval outside FD002, and a LeJEPA/SIGReg
objective does not repair the gap. A zero-shot foundation model (MOMENT) was
also inconclusive because its adapter collapsed the signal before scoring.
Finally, in a controlled synthetic study (279 runs), the self-baseline won even
when no degradation was injected, showing that part of its advantage is a
within-unit temporal artifact rather than detection skill.

Takeaway: there is no universally best detector for industrial degradation,
and single-dataset wins should not be generalised without information-matched,
unit-disjoint comparisons. All protocol definitions, pre-specified documents
with timestamps, and verification scripts are in the repository.
