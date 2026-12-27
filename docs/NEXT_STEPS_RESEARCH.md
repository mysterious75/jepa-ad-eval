# Next-steps research: what would make the 1D-JEPA result "complete"

Date: 2026-12-20. Method: read our own research notes (`research/08-anomaly-detection.md`,
`research/part2/analysis/{SOLUTIONS_FOR_OUR_PROBLEMS,GAPS_VS_OURS,IMPROVEMENT_ROADMAP,ts_jepa}.md`,
`research/part3/DEEP_DIVE_RESEARCH_2026-12-20.md`) plus short web searches on TSB-AD, SC-JEPA /
MTS-JEPA, C-MAPSS AD literature and SSL transfer. Tags: [verified] = primary source read,
[secondary] = README/abstract/table excerpt via search, [workspace] = our own research folder.

## 1. Why the current result is complete but not positive

- On C-MAPSS the AD task is a smooth degradation ramp with RUL-derived labels, so any
  distance-to-healthy score works: our own runs give raw future-window kNN 0.83 (FD002) /
  0.81 (FD004), random encoder 0.81 / 0.87, JEPA 0.80 / 0.79. External C-MAPSS AD
  literature agrees that simple methods are strong: TCN-AE 0.957 AUROC and Isolation
  Forest 0.952 on 100 engines out-of-fold, while a pretrained foundation model (MOMENT)
  reaches only 0.731 [secondary: arXiv 2608.22968 tables].
- Conclusion: C-MAPSS cannot separate "representation learning helps" from "distance
  helps". More splits, seeds or capacity will not fix that. The next experiment must
  change the data and/or the method class.

## 2. Data to try (ranked)

Tier 1 - would actually decide the question:
1. **MSL / SMAP** spacecraft telemetry (Telemanom repo). Standard in JEPA AD papers, and a
   large SSL-transfer study reports the random frozen encoder at MSL PA-F1 15.6 vs ~57 for
   JEPA/LeJEPA - i.e. the learned representation matters there, unlike C-MAPSS
   [secondary: arXiv 2605.19462].
2. **TSB-AD** (1070 series, 40 datasets, VUS-PR primary; github thedatumorg/TSB-AD). The
   modern benchmark: KNN itself scores only 0.35 (U) / 0.18 (M), pretrained entries lead
   (CHARM kNN 0.68 / 0.54) and the paper itself concludes simple methods often beat deep
   ones [secondary: leaderboard + abstract]. A great honest testbed: run first on the
   multivariate eval split (180 series).
3. **SWaT / PSM / SMD** - the benchmark set of SC-JEPA/MTS-JEPA [secondary: 2602.04643].
   SWaT needs an access request; PSM ships with Merlion; SMD is on GitHub.

Tier 2 - breadth / different modality:
4. **MIMII** pump/valve/fan/slider (public, DCASE/Zenodo). Audio; OCSVM baseline 0.694
   AUROC on pumps [secondary: 2608.22968].
5. **FD003** and an onset-prediction label within C-MAPSS (2 fault modes, 1 regime) - more
   C-MAPSS but a different label structure.
6. **UCR Anomaly Archive / SKAB / Exathlon** for univariate/controlled breadth.

Not recommended: more FD002/FD004 splits - we already have three FD002 splits and the
ordering is stable.

## 3. Methods to try (ranked by evidence)

1. **Soft codebook bottleneck (SC-JEPA).** Their ablation is the strongest evidence in the
   ecosystem: removing the codebook drops SWaT F1 from 72.9 to 11.5 and MSL from 33.6 to
   21.8 [secondary: arXiv 2602.04643 table]. Our analysis: `research/part2/analysis/sc_jepa.md`.
2. **Anomaly-prediction framing** (window t predicts whether t+1 is anomalous; event-wise
   metrics) instead of point classification - the SC-JEPA protocol; C-MAPSS event-prediction
   numbers already exist (HEPA 0.57-0.84 AUROC on C-MAPSS subsets vs MTS-JEPA 0.53-0.78)
   [secondary: arXiv 2605.11130 appendix].
3. **Overlap-aware consistency loss** (from 360-JEPA) - ranked #1 transferable idea in our
   own deep-dive: sliding windows overlap, so the same cycle appears as context and target;
   tie those representations [workspace].
4. **Multi-resolution prediction + token-level scoring.** We mean-pool tokens; top-k or max
   token surprise may rank anomalies better. SC-JEPA's multi-resolution objective is the
   reference [secondary].
5. **Regime-routed specialists (MoE).** The 6 FD002/FD004 regimes are natural expert slots;
   Neuro-JEPA shows JEPA+sparse MoE beats dense baselines by 4-8 AUROC [secondary/workspace].
6. **TTT of the predictor at deployment** (JEPA-TTT, AdaJEPA) - attacks the val-test gap,
   not the kNN gap; keep gated and encoder frozen [workspace, secondary 2610.00722].
7. **Frozen score ensemble**: knn5 + target_surprise (surprise was 0.857 vs knn 0.789 on
   FD004). Must be frozen a priori to stay honest.

## 4. Repos to mine

- `Echoo113/SC-JEPA` - codebook + multi-resolution reference implementation (highest value).
- `thedatumorg/TSB-AD` - benchmark harness and leaderboard.
- `WDSLab/CF-JEPA` - kNN/Gaussian scoring protocol on frozen embeddings.
- `facebookresearch/lejepa`, `eb_jepa`, `INTACT-JEPA`, `SADL` - anti-collapse references.
- `dtaianomaly` - baseline zoo (KNN, PCA, LOF, matrix profile...).
- `jepa-od` (PyPI) - an independent JEPA AD study where untrained features are competitive.
- `Telemanom` (MSL/SMAP loaders), `Merlion` (PSM/SMD).

## 5. Papers and books

- SC-JEPA 2602.04643 (SDM 2026) - codebook, multi-resolution.
- CF-JEPA 2606.07031 - EMA-target routing, kNN scoring.
- HEPA 2605.11130 - horizon-conditioned event prediction with SIGReg.
- "When Does SSL Transfer to Time-Series Tasks?" 2605.19462 - where representations matter.
- TSB-AD, NeurIPS 2024 (and its 2026 leaderboard).
- JEPA-TTT 2610.00722; 360-JEPA 2612.22573.
- Books (background only): World Models Handbook ch. 29-30; JEPA and World Models (Leanpub)
  [secondary].

## 6. Concrete plan I would run next (with gates)

1. **MSL/SMAP adapter** for the existing pipeline (same npz format), then the frozen
   `target_knn5` vs raw kNN vs random encoder on it. Gate: if JEPA beats raw kNN by
   >= 0.05 AUROC there, the representation claim survives on harder data; if not, shrink
   the claim permanently.
2. If the gate passes: add the **soft codebook** to our JEPA and rerun on MSL/SMAP + TSB-AD-M.
3. Add the **overlap-consistency loss** - the one genuinely novel idea we own.
4. Ablate **token-level scoring** (top-k token surprise vs mean pooling).
5. Only after 1-4: regime-routed predictor (MoE) and TTT.

Definition of "complete": a result where JEPA wins *because of its representation*, not
because of distance - demonstrated on data where a random encoder is not enough.
