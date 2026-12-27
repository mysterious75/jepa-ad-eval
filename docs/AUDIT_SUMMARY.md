# AUDIT SUMMARY (Night 6)

1. Verdict: the multi-regime JEPA-vs-random-encoder result SURVIVES the audit as "supported
   on the original split, pending fresh-split replication"; the JEPA-vs-raw-kNN claim holds
   on FD004 only; FD002 stays unresolved.
2. No arithmetic errors: every documented number reproduces from its artifact (fresh
   rank-based script), with deltas only from bank-sampling noise (FD002 JEPA 0.886 vs
   documented 0.904 is inside the 20-draw distribution 0.895 +- 0.005).
3. Bank-sampling variance: JEPA's worst draw (0.883 / 0.915) still beats every baseline's
   best draw (0.833 / 0.903) - the claim is not a lucky sample.
4. Corrected statement: "baselines gain ~0-0.01" was wrong - every method gains from the
   bank/k lever; JEPA gains most in absolute terms and stays best in absolute AUROC.
5. The 0.872-vs-0.896 random-encoder suspicion is resolved: both numbers are correct
   (before/after the lever), no inconsistency.
6. Independent sklearn scorer reproduces raw kNN exactly (0.8316 / 0.8107); shuffled
   labels give ~0.5; a deliberate bank leak inflates to 0.998, far from the real numbers.
7. Mechanism claim is downgraded to CORRELATIONAL: the silhouette/AUROC co-movement is
   real in the traces but the causal intervention was not run.
8. The bank indices were never persisted - exact bit-for-bit reproduction of the fairness
   numbers is impossible; fix: persist indices (recommended).
9. TSB-AD: gate NOT EVALUATED (all methods below chance; only 2/15 series evaluable;
   raw archive unavailable offline to rebuild the adapter).
10. Citations: only jepa-od (exists) and the local SC-JEPA repo verified tonight; all other
    external numbers remain [secondary]/unverified and are barred from factual use.
11. Latency claim improved on re-measurement (27 ms vs 58 ms per 1k windows; AUROC and
    bank size identical); model card updated to a range.
12. Tests: 89 passing (6 new audit guards: bootstrap properties, val-only selection statics,
    bank-from-train-only, alert causality).
13. Remaining unresolved: fresh-split retraining replication (out of budget), causal
    mechanism intervention, TSB-AD adapter repair.
14. Next steps: (1) persist banks and rerun 5-fold retraining replication on a GPU;
    (2) repair the TSB-AD adapter from the raw archive; (3) run the silhouette intervention;
    (4) verify the external citations against primary sources; (5) per-engine calibration
    for the deployed detector.
15. Bottom line: no pipelined bug or leak was found; the headline multi-regime result
    stands with the caveats above; the strongest skeptic's hypothesis (that the +0.15 FD004
    jump is luck) is not supported - the bank variance is 0.005 while the jump is 0.15.
