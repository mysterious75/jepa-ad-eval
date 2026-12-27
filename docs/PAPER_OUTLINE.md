# Paper outline

Title (adjusted to what the gate supports): **Operating-context conditioning beats
learned and random embeddings on multi-regime turbofan data - but not beyond it:
a pre-registered multi-dataset evaluation**

(The original working title claimed multi-dataset superiority; the N-CMAPSS
transfer result does not support that, so the title says where the advantage lives.)

## Sections

1. Introduction
   - distance-based AD on smooth degradation ramps; why C-MAPSS cannot separate
     representation learning from distance; the audit-first framing.
2. Related work (docs/RELATED_WORK_DRAFT.md)
   - operating-condition normalization in PHM; regime-conditioned residuals;
     random-feature baselines (ROCKET/MiniRocket, RandomAD); JEPA-AD lineage;
     predictive-representation theory (Chen 2026).
3. Protocol
   - locked splits, val-only selection, identical grids for every method,
     pre-registration, engine-level paired bootstrap.
4. Methods
   - JEPA (FiLM conditioning, EMA target, multi-horizon heads);
     baselines: random encoder, raw kNN, PCA, MiniRocket;
     physics: per-regime healthy mean + residual + kNN, corrected parameters,
     EDMD, slow-fast smoothing; information-matched variants.
5. Results
   - JEPA vs baselines on C-MAPSS (mixed, dataset-dependent);
   - physics conditional residual: FD002 0.924 / FD004 0.964 over 5 folds,
     beating every information-matched baseline (fig9, fig10);
   - audit: recompute, independent reimplementation, leakage guards, controls;
   - ablations: one operating setting suffices; TRA not needed;
   - robustness: brittle to context misspecification (noise, missing channel,
     unseen regime);
   - second domains: SKAB (EDMD best), MSL weak, SMAP/SMD no advantage,
     N-CMAPSS no advantage (random encoder best); TSB-AD NOT EVALUATED.
6. Discussion
   - what survives (C-MAPSS, information-matched) and what does not (transfer);
   - the reversal test (0/3) as an honest note on predictive-representation theory;
   - limitations: simulator-only, context requirements, single-regime datasets.
7. Conclusion
   - conditional residuals are a strong, cheap C-MAPSS baseline; no general
     multi-regime advantage beyond it.

## Figures (existing)

- fig1 pipeline architecture, fig2 score distributions, fig3 score vs RUL,
  fig4 baseline leaderboard, fig5_per_engine, fig6_tsb_gate, fig7 bootstrap forest,
  fig8 physics forest, fig9 audit2 information-matched families,
  fig10 audit2 ablation of f.

## Tables

- locked-protocol results (README), fresh-fold replication, physics pool per
  dataset, N-CMAPSS transfer table, audit table (DOMAIN_TRANSFER_REPORT),
  claims register extract.

## Scout additions (2026-12-23)

- Multi-dataset section: N-CMAPSS (no transfer, corrected bank), bearings
  (XJTU-SY, PRONOSTIA - self-baseline wins), battery, milling (MiniRocket wins).
- Negative result paragraph: context conditioning helps only on C-MAPSS; the
  per-unit self-baseline is the cheap baseline to beat on run-to-failure data.
- Full tables: docs/SCOUT_REPORT.md; one-paragraph summary: docs/SCOUT_SUMMARY.md.

## Claims allowed by the evidence

- "On multi-regime C-MAPSS, a healthy conditional-mean residual scored by kNN
  outperforms JEPA, random-encoder and raw-window kNN under matched information
  and identical selection effort (pre-registered, audited)."
- "The advantage does not transfer to N-CMAPSS, SKAB, MSL, SMAP or SMD."
- No "state of the art", no "solved", no generality claim.
