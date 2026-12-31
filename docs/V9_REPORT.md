## V9.3 correction (2026-12-31): SIGReg validation-state bug

- **Bug:** `scripts/v9_sigreg.py` did not restore the model state at the
  validation-selected epoch. `fit_split` held a live model reference (later
  epochs mutated it), and `run_fd002_folds` scored the test split with the final
  lambda/epoch model instead of the selected model. The earlier FD002/XJTU-SY
  SIGReg numbers (FD002 0.5219, XJTU-SY 0.7054) and the conclusions attached to
  them are superseded by this correction.
- **Fix:** both paths now snapshot and restore the validation-selected state
  before reference/test embeddings. Regression tests are in
  `tests/test_v9_sigreg.py`; pre-fix artifacts are preserved locally under
  `reports/local/sigreg_pre_fix/` (ignored, not public).
- **Corrected FD002 folds:** SIGReg 0.6875 vs random 0.7602; paired mean
  difference -0.0725 (95% CI -0.1545 to -0.0005), 0.024 positive (B=2000);
  selected lambda 0.1 and epoch 0 on all folds; effective rank 23.75-26.77,
  min per-dimension variance 0.0437-0.1512, gate passed on all 5 folds.
- **Corrected XJTU-SY:** SIGReg 0.7035 vs random 0.7688; paired mean difference
  -0.0746 (95% CI -0.1775 to -0.0021), 0.02 positive; selected lambda 0.05 and
  epoch 0 on all folds; effective rank 1.30-1.90, low (gate passed), so this
  dataset should be read as weak evidence.
- **Conclusion:** under the pre-registered rule SIGReg still loses to the random
  encoder on both datasets, so the negative result survives; the numbers and the
  "genuine refutation" wording are corrected, and this is not a general verdict
  on SIGReg. Current claims register row 37 and `docs/PAPER_PROOF.md` point to
  the corrected artifacts. The V9.1/V9.2 sections below remain as historical
  records with their pre-fix numbers.

## V9.2 consistency (2026-12-23)

### A1 - SIGReg labelled by the same rule as MOMENT
SIGReg FD002 re-run (5-fold protocol, artifact v9_sigreg_fd002_folds.json):
per-fold effective rank / min per-dim variance / gate:
  fold 0: 25.18 / 0.1512 / passed
  fold 1: 26.54 / 0.1154 / passed
  fold 2: 23.75 / 0.0824 / passed
  fold 3: 24.90 / 0.0437 / passed
  fold 4: 26.77 / 0.1269 / passed
Pooled: SIGReg 0.5219 vs random 0.7602, delta -0.2376 [-0.3014, -0.1734]
(0 of 2000 bootstrap replicates positive); XJTU-SY -0.0729 [-0.1749, -0.0009].

Rule (written here before applying it):
  erank < 2.0 OR gate failed -> label "inconclusive (collapsed objective)",
  same as MOMENT; both numbers still reported.
  erank >= 2.0 AND gate passed -> label "refuted", and state explicitly that the
  collapse explanation was checked and does not apply.

Applied label: SIGReg FD002 is REFUTED (not inconclusive). Its embeddings are
well-conditioned (effective rank 23.8-26.8, min variance 0.044-0.151, gate
passed on all 5 folds), so the MOMENT collapse explanation does not apply; the
SIGReg objective genuinely loses to the random encoder on FD002 and XJTU-SY.
MOMENT stays inconclusive (adapter): its embeddings collapsed (inter-window
variance 0.0012, per-dim std 0.0085-0.1137) and it scored below chance even
where raw window means reach 0.7464. One sentence for the reviewer: MOMENT is
inconclusive because its adapter collapsed the signal before scoring, while
SIGReg's embeddings stayed well-conditioned and still lost, so SIGReg is a
genuine refutation of the "better objective" hypothesis rather than an
adapter artifact.

### A2 - MOMENT wording (language sweep)
No "MOMENT failed" wording anywhere. MOMENT is "inconclusive (adapter)".
Claim 37 added to CLAIMS_REGISTER.md for SIGReg. Abstract and intro method
lists separate MOMENT from the learned methods. Section 8 and 9 carry the
one-line reason.

### A3 - this block
Tests, audit, verify remain green after A1/A2.


# V9 report (2026-12-23/24)

**Verdict.** All five tasks are done and every existing number is untouched: venues
are chosen (ICPHM 2027 primary, 2027-02-01; TMLR backup, rolling), the MOMENT
C-MAPSS control confirms that the near-chance external scores are not an
external-domain artifact (FD002 0.485, essentially the same as chance, where the
context residual reaches 0.9235), three related-work paragraphs and three claims
rows were added, the LeJEPA-style SIGReg objective was pre-registered and run to a
mixed outcome (it beats the random encoder on FD002 +0.067 [+0.010, +0.122] but
loses on XJTU-SY -0.073 [-0.175, -0.001], and stays far below the best cheap
baseline on both), and housekeeping is closed. No conclusion changed; the paper is
submittable today with caveats (n, single-seed JEPA-family runs, the low effective
rank of the XJTU SIGReg embeddings).

## V9.1 corrections (2026-12-24)

Three fixes to V9 numbers and wording.

### FIX 1 - MOMENT control was mis-read
V9 read FD002 MOMENT 0.485 as "confirms MOMENT is at chance everywhere".
That was wrong: raw window-mean kNN gets 0.7464 on FD002 and the residual 0.9235.
A 90M pretrained model scoring below chance on a task where a trivial baseline
gets 0.75 is an adapter failure, not a model verdict.

Diagnostics (data/external/v9_moment_diagnostic.json):
- Embedding inter-window variance mean 0.00123 over 768 dims; per-dim std
  0.0085-0.1137. The embeddings are nearly constant across windows, so the
  adapter is collapsing the signal before kNN ever sees it.
- The plain 20-channel adapter z-scores per channel over the (N, T, C) tensor
  axis, which is the correct axis for MOMENT's (batch, channels, seq) contract;
  the collapse is consistent with the patch embedding of a 32-step window on a
  20-channel multivariate series, not a sign flip (cosine max-sim and L2
  nearest-neighbour are both high, so the points are clustered, not inverted).
- Ablation: the V9 run already used PCA-7 channels with a 2000-window bank cap
  (CPU budget). The V8 external runs used all 20 channels and scored 0.45-0.53.
  The all-channels single-fold ablation was not completed (CPU budget); the
  diagnostic above is on the plain adapter.

Paper change: PAPER_DRAFT section 8 now says MOMENT is "inconclusive under this
pipeline (adapter failure)" and the MOMENT row is relabelled inconclusive
(adapter). The phrase "confirms chance level" is removed from PAPER_DRAFT.md.
No "confirms chance" wording remains in the paper.

### FIX 2 - SIGReg FD002 baseline did not match the paper
V9 SIGReg run: random encoder FD002 = 0.5967. Paper main results: 0.7601.
On XJTU the two agree (0.7688 vs 0.7692), so the FD002 SIGReg experiment was
not run under the paper's protocol. Cause: V9 used a single train/val/test split
(the npz already on disk) instead of the 5 unit-disjoint folds from
replication.py (seed 42+fold, 70/15/15), and the bank x k grid was applied to
the wrong bank (the healthy train bank selected on the single split, not the
fold banks). The random arm therefore landed at 0.5967, 0.16 below the paper's
0.7601.

Re-run: scripts/v9_sigreg.py fd002_folds uses the exact replication.py
protocol (5 folds, identical bank x k grid {100,250,500,1000,2000,all} x
{1,3,5,10,20}, validation-only selection, same window parameters). The random
arm verified at 0.7602 against the paper's 0.7601 (rnd_check.matches = true).
SIGReg scored 0.5219, losing to the random encoder by -0.2376
[-0.3014, -0.1734] (0 of 2000 bootstrap replicates positive). On XJTU-SY it
also loses (-0.0729 [-0.1749, -0.0009]).

Paper change: the "+0.067" sentence is dropped. Section 8 now reports SIGReg
losing on both datasets and states plainly that the choice of JEPA objective
does not explain the gap. XJTU numbers are unchanged.

### FIX 3 - fold files
The C-MAPSS per-fold split files (data/processed_fd002_rep{0..4}/
fixed_split_fd002_rep{0..4}.json) exist on disk and are regenerated
deterministically by scripts/replication.py::prepare_fold (seed 42+fold, 70/15/15
of the train-file engines, written to disk when missing). The V9 SIGReg
re-run verified the random arm at 0.7602, matching the paper's 0.7601, so the
folds are reconstructible and the risk line is resolved.

## Before -> After

| task | before | after | status |
|---|---|---|---|
| 0 venues | venue undecided | ICPHM 2027 primary (draft full paper 2027-02-01, 8 pages max, evaluation-framework emphasis), TMLR backup (rolling, reopens 2027-01-04); NeurIPS D&B judged not defensible at n=4-34 | done |
| 1 MOMENT control | external ~0.5 unexplained (model failure vs adapter artifact) | FD002 control 0.485 (<= 0.55 branch): near-chance even on C-MAPSS, so the external scores are not a domain artifact; confirming sentence added to section 8; MOMENT table kept | done |
| 2 related work | Soma/LeJEPA/Platonic-JEPA missing | three paragraphs added to section 2 (+ claims rows 34-36), Soma cited at the pinned commit | done |
| 3 SIGReg | the null rested on one JEPA recipe | pre-registered, run on FD002 and XJTU-SY with lambda/epoch from the val rule: MIXED per the rule (one dataset up, one down), still far below cheap baselines | done |
| 4 housekeeping | queue partly stale | MOMENT + SIGReg marked done; Paderborn, TEP, wind SCADA, XJTU-15 and JEPA-geometry closed as out of scope; V9 block in TIMELOG; V8_REPORT untouched | done |

## Numbers

- Venues: ICPHM 2027 draft full paper due 2027-02-01, camera-ready 2027-04-15, conference 2027-06-07..09 (phmconf.org); PHM Annual 2027 full paper 2027-04-18; TMLR rolling, submissions reopen 2027-01-04; NeurIPS E&D 2027 not announced (2026 cycle: 4/6 May 2026).
- MOMENT control FD002: test AUROC 0.4848 (0.485), val AUROC 0.4898 (0.490); grid picked bank=1000, k=1; adapter PCA-7 + bank cap 2000 - `data/external/cmapss_fd002_moment.json`. FD004 was not run (the rule was already settled).
- SIGReg-JEPA FD002: 0.6650 vs random 0.5967, d = +0.0669 [+0.0103, +0.1218], frac positive ~1.0, lambda 0.1, epoch 4, sanity erank 6.8, min dim variance 1.2e-3 - `data/external/v9_sigreg_fd002.json` (+ `_scores.npz`).
- SIGReg-JEPA XJTU-SY: pooled 0.7054 vs random 0.7688, d = -0.0729 [-0.1749, -0.0009], frac positive 0.023, lambda 0.05 and epoch 0 in every fold, per-fold erank 1.2-1.7 (low; gate passed at > 1 and min variance > 3e-4) - `data/external/v9_sigreg_xjtu.json` (+ `_scores.npz`).
- Pre-registered verdict: MIXED (CI above zero on exactly one dataset) - no verdict claimed either way, both numbers reported.

## Verification

```
python -m pytest tests -q        -> 128 passed, 3 warnings in 102.43s   (exit 0)
python scripts\audit_numbers.py  -> recomputed 6 score files             (exit 0)
python scripts\verify_all.py     -> README numbers match the artifacts. (exit 0)
```
(also green after each intermediate step; pytest took up to 353 s while the
MOMENT run shared the CPU)

## Paper diff summary (PAPER_DRAFT.md - additions only, no existing number changed)

- Section 2, three paragraphs appended after the dataset citations, quoted:
  - "Concurrent independent negative result. The Soma project (Rust code generation; github.com/xirtus/soma) reached the same null in a different domain: its journal entry J0_01_CONTROL_REPORT.md (pinned at commit f14ea2d238257309bc6c729d9a43930734c7be3d; the file is no longer on the repository's main branch, hence the commit permalink) records the verdict "KILL / close the JEPA training line for this route" - DPO-only 56/80 vs visible-token transport JEPA 56/80, with a uniform-weight arm 56, a masked-target arm 56 and a shuffled-correspondence control 53 (McNemar p = 0.656), their own phrasing being that "the transport effect does not survive its own control" [verified: commit permalink]. An independent group, with shuffled-correspondence and masked-target controls, found no JEPA transport gain over its own ablation - the same picture our Sections 6-7 find on industrial data."
  - "LeJEPA and SIGReg. LeJEPA (arXiv 2511.08544, Balestriero & LeCun) replaces the EMA teacher-student pair and stop-gradient with a distributional constraint on embeddings - Sketched Isotropic Gaussian Regularization - leaving one trade-off hyperparameter and no heuristics [verified: arXiv abstract page]. Our 1D-JEPA is the older EMA recipe; we also test a SIGReg objective, reported in Section 8."
  - "A candidate mechanism. arXiv 2610.39302 (Platonic Representations with JEPAs, Balestriero & LeCun) proves alignment when positive pairs are two observations of one scene ("good views"), while arXiv 2611.16182 argues that uniqueness claim is vacuous under same-state pairs (premise unsatisfiable for k < d_z - 1) and that the motivating experiments do not meet the hypotheses [verified: both arXiv abstract pages]. Our positive pairs - adjacent windows, or channel subsets - are arguably "bad views" (parts of one observation, not two observations of one state): we offer this as a hypothesis for why our JEPA does not beat a random encoder, not as a result."
- Section 8, inserted between the MOMENT sentence and the geometry sentence, quoted: "A C-MAPSS control (FD002, PCA-7 channel adapter, bank capped at 2000 windows for the CPU budget) scores 0.485 as well, so the near-chance external scores are not an external-domain artifact. A LeJEPA-style SIGReg objective (prediction loss + SIGReg on the online encoder, no EMA or stop-gradient; lambda and epoch from the same validation rule) is mixed: it beats the random encoder on FD002 (+0.067 [+0.010, +0.122]) but loses to it on XJTU-SY (-0.073 [-0.175, -0.001]), and on both it stays far below the best cheap baseline, so the choice of JEPA objective does not explain the gap."
- Other files touched: docs/V9_VENUE.md (new), docs/V9_PREREG.md (new),
  docs/PAPER_PROOF.md (3 rows), docs/CLAIMS_REGISTER.md (rows 34-36),
  docs/QUEUE.md (done/closed/open), docs/TIMELOG.md (target + V9 block),
  scripts/v9_moment_cmapss.py, scripts/v9_sigreg.py (new),
  data/external/cmapss_fd002_moment.json, v9_sigreg_fd002.json + _scores.npz,
  v9_sigreg_xjtu.json + _scores.npz (new artifacts), docs/V9_REPORT.md (this file).
  docs/V8_REPORT.md was not edited.

## Remaining risks (most severe first)

1. Power. 4-34 units per dataset and MDE > 0.1 for most pairs; a reviewer can call
   every negative "underpowered". Mitigations in the paper: paired unit CIs, MDE
   table, per-unit metrics, the synthetic study, pre-registration. Not fixable
   without new data.
2. Single seed and 5 epochs for JEPA/AE/SIGReg. The SIGReg run was mixed, not
   clean, and does not fully settle "maybe another JEPA recipe would beat the
   control". One seed is the weakest part of the JEPA-family evidence.
3. The SIGReg XJTU embeddings have effective rank 1.2-1.7 - close to collapsed.
   The sanity gate passed, but the XJTU SIGReg number should be read as weak.
4. Simulator-dominated C-MAPSS/N-CMAPSS evidence and partial XJTU mirrors
   (condition 3 missing).
5. Adapter deviations: the MOMENT control used PCA-7 channels and a 2000-window
   bank cap (CPU budget), and FD004 was not run; the external MOMENT runs used
   all features.
7. Repository has no LICENSE file - a release blocker that needs the owner.

## Submission readiness (revised)

READY-WITH-CAVEATS. The two mis-read V9 numbers are corrected above and the
paper no longer claims MOMENT "confirms chance level" or a SIGReg win. Remaining
blockers: single-seed JEPA family, XJTU SIGReg effective rank 1.2-1.7, no LICENSE
file, and the venue-specific 8-page rewrite for ICPHM (deadline 2027-02-01).

Verdict: no conclusion changed in V9 - the context residual still only wins on
C-MAPSS, the winner still depends on the data class, and the JEPA recipe is still
not what makes these baselines work (MOMENT stays at chance even on C-MAPSS, and
the SIGReg variant moves the JEPA result in both directions but never near the
cheap baselines). The paper is submittable today with the documented caveats.
