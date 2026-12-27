# 150-word abstract variant (for repositories / Zenodo record)

Distance-based degradation detection is usually evaluated on C-MAPSS alone,
where operating regimes are explicitly available. We report a pre-specified,
information-matched comparison of learned (1D-JEPA), random-encoder, raw,
classical, autoencoder, per-unit self-baseline and context-conditioned
detectors across six public degradation families (nine settings), with
unit-disjoint folds, validation-only selection, and paired unit-level
bootstrap intervals. Context-conditioned residuals reach 0.9235/0.9636 AUROC
on C-MAPSS FD002/FD004 but are never best elsewhere; the non-C-MAPSS pooled
margin is -0.105 [-0.175,-0.035]. The winner depends on the data class. A
JEPA trained under the same protocol never beats a random encoder with a
confidence interval outside FD002, and a SIGReg objective does not close the
gap; a zero-shot MOMENT control is inconclusive because its adapter collapsed
the signal. A controlled synthetic study (279 runs) shows the self-baseline's
edge partly reflects within-unit temporal drift rather than detection. The
result is a protocol-level caution against generalising single-dataset wins.
