# Claim text audit (Stage 1d)

Every "best / never / always / all" and pre-registration statement in `paper_icphm/main.tex`
checked against `tab:ext`, `tab:cmapss`, `tab:data` and the artifact JSONs.

| # | original sentence (short) | status | corrected sentence / evidence |
|---|---|---|---|
| 1 | "six public degradation families (nine settings)" (abstract) | PASS | Matches Table I: C-MAPSS FD002/FD004, N-CMAPSS DS02-006, XJTU-SY (8/10), PRONOSTIA (7/full), battery, milling = 6 families / 9 evaluated settings. |
| 2 | "pre-registered" in title, abstract, intro, contributions, metric paragraph | FIX (context 3) | Replace with "pre-specified"; add transparency paragraph stating dated internal docs + repo history, no third-party registration, optional Zenodo snapshot DOI. |
| 3 | "self-baseline family is the strongest pooled-AUROC method on all five bearing/milling datasets and on battery" | PASS with FIX wording | True as a family (oracle `self` or deployable `selfN`): XJTU-8 0.868 selfN, XJTU-10 0.776 self, PRON-7 0.908 self, PRON-full 0.813 self, milling 0.821 self, battery 0.725 selfN. Reword to name variants explicitly; fix Table III bold on battery from 0.708 (rnd) to 0.725 (selfN). |
| 4 | "deployable first-N variant best on XJTU-8 and battery" | PASS | XJTU-8 selfN 0.868 > self 0.814; battery selfN 0.725 > rnd 0.708. |
| 5 | "random encoder wins N-CMAPSS / milling / XJTU" (reviewer note) | FIX (misread) | Table III: rnd wins N-CMAPSS only (0.958). On milling rnd 0.778 < self 0.821; on XJTU-8 rnd 0.769 < selfN 0.868; on XJTU-10 rnd 0.720 < self 0.776. On battery rnd 0.708 is best cheap baseline but below selfN 0.725. |
| 6 | "context-conditioned residuals ... never best elsewhere" | PASS | Residual column is never row-max outside FD002/FD004 (N-CMAPSS 0.941 < rnd 0.958; XJTU-10 0.701 < self 0.776; PRONOSTIA-full 0.730 < self 0.813; etc.). PRONOSTIA constant context marked N/A in text. |
| 7 | "JEPA never beats random-initialised encoder with a CI on any external dataset (and is significantly worse on two)" | PASS | `v8_jepa_vs_rnd.json`: XJTU -0.068 [-0.157,-0.025], battery -0.182 [-0.267,-0.089], PRONOSTIA +0.024 [-0.013,0.063], milling -0.103 [-0.275,0.071]; PRON-full -0.082 point only. |
| 8 | "LSTM-AE never beats its untrained control" | PASS | `ae-ae0` point ~0.0 across gauntlet JSONs (XJTU 0.0, battery -0.000065, milling -0.0085, XJTU-10 +0.0006); CIs include 0. Soften "never" to "does not beat ... on any evaluated dataset" (within CI noise). |
| 9 | "residual's advantage on C-MAPSS ... CI-backed" | FIXED | Main text now says residual beats matched JEPA/random/raw arms only and adds post-hoc simple baselines: future-mean kNN 0.8652/0.8585; healthy-mean last-row 0.9266/0.9566; healthy-zscore last-row 0.9160/0.9444. CIs in `data/processed_fd002/audit2/infofair_pooled.json`; baselines in `data/external/review_recompute.json`. |
| 10 | "pooled AUROC inflates per-unit-normalising methods ... deflates residual on milling" | PASS | `v8_bias_fixes.json`: raw kNN XJTU-SY 0.692 pooled vs 0.922 per-unit; residual milling 0.590 pooled vs 0.833 per-unit. |
| 11 | "self-baseline won all 279 runs" (synthetic) | PASS with FIX caveat | `synth_results.json` 93 configs x 3 seeds; generator may be biased toward within-unit drift. Already softened in text (caution, not proof). |
| 12 | "Chen 2026 predicts reversal" | FIX (context 5) | Unverifiable placeholder; remove citation and keep neutral statement "a pre-specified reversal probe found 0 reversals in 3 encoder pairs on FD002". |
| 13 | "An independent negative result (Soma ...)" repeated twice | FIX (context 6) | Cite artifact neutrally once with commit hash; remove characterisation of individuals' public claims and the duplicate paragraph. |
| 14 | "the synthetic study is the paper's most distinctive finding" | FIX (context 8) | Not present in main.tex; PAPER_DRAFT reviewed for equivalent superlatives; replaced with "a caution, not proof" + generator-bias caveat. |
| 15 | "MOMENT ... at or below chance and far below cheap baselines" | PASS with FIX nuance | Kept, immediately qualified: MOMENT is inconclusive (adapter collapse) not a model verdict; diagnostic inter-window var 0.00123, embed std 0.0085-0.1137. |
| 16 | "SIGReg ... genuine refutation" | PASS | erank 23.8-26.8, min var 0.044-0.151, sanity gate passed 5/5 folds; lost to rnd on FD002 0.5219 vs 0.7602 (-0.2376 [-0.3014,-0.1734]) and XJTU -0.0729 [-0.1749,-0.0009]. |
| 17 | "six families and ten method families" (contributions) | PASS | 10 method families listed in Sections Methods/Results (JEPA, rnd, raw, PCA, MiniRocket, IF, AE, self/selfN, z, residual). |
| 18 | "time ..." duration quotes | PASS | No TIMELOG durations quoted in paper. |

| 19 | "self-baseline family is strongest ... oracle self" and "life-fraction score" description | FIXED | Methods corrected: `self` oracle is z-distance from earliest 10% windows reference (requires full-life count), `selfN` deployable; no method uses life fraction as score. Code `scripts/gauntlet.py:185-196`; f-score AUROC 1.0. |
| 20 | "non-C-MAPSS pooled margin -0.105 ..." | FIXED | Replaced in abstract/body by deployable non-nested meta: -0.047 [-0.086,-0.008] (excluding selfN; -0.077 [-0.133,-0.021] including selfN); all-dataset 0.001 [-0.067,0.069]. Evidence `data/external/review_recompute.json`; old oracle/test-selected -0.105 retained only as historical. |
| 21 | "winner depends on data class ... supported/establishes" | FIXED | Softened to "suggested"; nested pairs XJTU-8?XJTU-10, PRON-7?PRON-full disclosed; PRON-7 removed from primary meta; singleton families caveat added. |
| 22 | MOMENT supplementary wording | FIXED | Supplement now says below chance with adapter collapse (inconclusive, not a model verdict); main already labels adapter. |
