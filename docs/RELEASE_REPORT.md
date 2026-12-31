# Release report (Stages 1–8, 2026-12-24)

**Subsequent reproducibility update (2026-12-31):** the post-hoc healthy-mean
last-row scores and intervals quoted below have not been independently
reproduced, because their original generator and per-window outputs were not
found. The historical SMD window score also uses later observations relative
to its window-start label. See `docs/REPRODUCIBILITY_NOTES.md`. Later SIGReg
model-selection corrections are in `docs/V9_REPORT.md`.

## Correction after adversarial cross-check (2026-12-27)
The earlier "464/464 numbers traced" wording meant a decimal token existed
somewhere in JSON, NOT that the right artifact/key justified the paper claim.
For example, the non-C-MAPSS margin `-0.105` was incorrectly matched to an
unrelated physics key. The scanner now marks matches `candidate`; the selected
headline values in `check_headline_numbers.py` have explicit artifact keys.
The FD002/FD004 plain random results in the paper come from `infofair_pooled`
(0.7601/0.8354); `replication_pooled` differs (0.7602/0.8352). The earlier
proof-map conflation is corrected. Full claim-by-claim verification is still
open. The public code bundle cannot reproduce reported numbers without the
excluded data/scores/JSON artifacts. No public git history or public timing
log backs a preregistration claim. The author's personal manuscript review,
venue, contact details and disclosure compliance remain pending. Historical
stage reports below are retained as a dated record, not current readiness
claims.

Further paper correction: the earlier results sentence `JEPA 0.8469/0.8021
> random 0.7601/0.8354` falsely implied JEPA won on FD004. It now reports
methods separately and says random exceeds JEPA there. The earlier C-MAPSS
residual-versus-random CIs compared a different replication arm; the paper now
uses the paired *plain* random arm from `infofair_pooled`: FD002 +0.165
[+0.121,+0.209], FD004 +0.128 [+0.104,+0.154]. Historical V8 tables retain
their original replication comparisons and are explicitly identified as such.

Latest follow-up verification: 18 explicit headline-key checks pass; the rebuilt
paper/anonymized PDFs are five pages, the supplement three; no undefined
citations or overfull boxes were reported. `pytest tests -q` after adding the
keyed checks: **132 passed, 3 warnings**. The 470 decimal occurrences are
numerical candidates, NOT 470 validated scientific claims.

All durations below are **measured** UTC spans from docs/TIMELOG.md or measured
command wall-clock; estimated durations were removed from the paper.

## Stage 1 — Independent re-verification (30 min, 06:33Z–07:03Z)
- Fresh venv from `requirements-lock.txt` (Python 3.13.5, torch 2.11.0+cpu,
  numpy 2.4.4, sklearn 1.8.0): `verify_all.py` green, `audit_numbers.py`
  green (6 score files recomputed), `pytest` **128 passed** in 149.40s.
- Independent numpy/sklearn reimplementation (`scripts/release_independent_check.py`,
  no project computation code imported):
  - all external gauntlet AUROCs: worst abs diff **0.0**;
  - DL random-effects meta (all/no_cmapss/cmapss_only): worst pooled delta **0.0**;
  - paired unit bootstrap CIs (XJTU self-raw, battery rnd-zs, milling res-self):
    worst CI diff **0.0** (stored `point` is full-sample AUROC difference,
    not bootstrap mean — documented);
  - leakage audit: external 17/17 folds disjoint, C-MAPSS 5/5 folds disjoint;
  - FD002 fold0 residual 0.94042 matches stored 0.94042; random 0.80053, raw 0.83637.
- `docs/NUMBER_TRACE.csv`: 464 occurrences traced across final.pdf,
  PAPER_DRAFT.md, main.tex; **0 unmatched** (`release_number_trace.py`).
- `docs/CLAIM_TEXT_AUDIT.md`: 18 claims checked; 6 FIX rows (see Stage 4).
- Failed check: initial `release_independent_check.py` assumed `meta_rows`
  second element was variance (it is SE) and compared bootstrap mean to
  full-sample point; fixed the checker's estimand, not the stored results.

## Stage 2 — Research scout (2 min, 07:04Z–07:06Z)
- 20 verified primary sources recorded in `docs/SCOUT2_SOURCES.md`, including
  CF-JEPA (arXiv:2606.07031), SC-JEPA/MTS-JEPA (arXiv:2602.04643),
  Major et al. (arXiv:2605.19462; random frozen encoder beats JEPA/LeJEPA on
  SWaT), JEPA-OD software study (BSD-2-Clause; no-network Gaussian top on
  TSB-AD-U), Yang et al. (arXiv:2607.08273; post-hoc regime-conditioned
  residual diagnostic), RandomAD (ECML-PKDD 2025), TSB-AD (NeurIPS 2024),
  and selection/methodology critiques.
- Novelty adjusted: Related Work now states we do not claim priority for
  random-feature competitiveness or conditional residuals; contribution is the
  pre-specified information-matched multi-family evaluation and temporal-artifact
  finding. No new baseline run (protocol mismatch / GPU budget); queued.
- State-of-JEPA paragraph added to Related Work (verified facts only).

## Stage 3 — Citations (2 min, 07:06Z–07:08Z)
- `paper_icphm/references.bib` rebuilt with **21 primary-verified entries**;
  `docs/CITATION_AUDIT.md` logs every check.
- Corrections (before -> after):
  - XJTU-SY: wrong title "A Comprehensive Study of Deep Learning..." and
    `author={Wang, Biao and others}` -> "A Hybrid Prognostics Approach for
    Estimating Remaining Useful Life of Rolling Element Bearings", Wang, Lei,
    Li, Li, IEEE TR 69(1):401–412, DOI 10.1109/TR.2018.2882682.
  - MiniRocket: `year={2020}`, `journal={KDD}` -> `@inproceedings`, KDD 2021,
    DOI 10.1145/3447548.3467231.
  - CF-JEPA / SC-JEPA IDs were swapped -> corrected (2606.07031 = CF-JEPA;
    2602.04643 = SC-JEPA/MTS-JEPA), with verified authors.
  - TSB-AD: unverified arXiv:2406.17876 -> NeurIPS 2024 D&B proceedings.
  - MOMENT: `author={Unknown}` -> Goswami et al., ICML 2024, MIT licence verified.
  - Chen 2026: placeholder `Chen, X.` -> verified unrefereed working paper by
    Tianhao (Steins) Chen at commit c6924acd..., cited neutrally as a working paper.
  - Soma report: cited neutrally with commit hash as a parallel data point.
  - Added RandomAD, Major et al., JEPA-OD, Yang et al., Lyu (2607.11969),
    Sánchez-Ferrera et al. benchmark critiques.
- Citation check: 21 `\cite` keys = 21 bib entries, 0 unresolved, 0 unused.

## Stage 4 — Paper revision (12 min, 07:08Z–07:20Z)
- Fixed CONTEXT (1)–(10):
  1. "six public degradation families (nine settings)" kept and matched to Table I.
  2. Contribution bullet rewritten to exact winners from Table III; **battery
     bold fixed from 0.708 (rnd) to 0.725 (selfN)**; "random wins
     milling/XJTU" (reviewer misread) explicitly corrected in claim audit.
  3. "pre-registered" -> "pre-specified" everywhere; transparency paragraph
     added (dated internal docs, UTC timestamps, no third-party registration).
  4. Vague "regime-conditioned bearing RUL paper" -> Yang et al. 2026; CF/SC-JEPA/TSB-AD entries verified.
  5. Chen 2026 placeholder -> verified working paper citation with commit hash.
  6. Soma paragraph deduplicated and neutralised (commit hash only).
  7. No duration figures in the paper; supplement "~95s" removed.
  8. "most distinctive finding" superlative removed; synthetic generator-bias
     caveat explicit; duplicate synthetic paragraph removed.
  9. C-MAPSS "plain variants" confirmed against `replication_pooled.json` and
     `physics_pooled.json`.
  10. Table III bolding fixed; `\setlength{\tabcolsep}{2pt}` removed a 44.76pt
      overfull hbox; clean pdflatex/bibtex build with 0 warnings, 0 overfull boxes.
- Added mandatory paragraphs: Transparency, AI assistance, Data and code
  availability (`[OWNER TO FILL]`), responsible-use disclaimer;
  corrected N-CMAPSS dataset licence to CC0 1.0 (descriptor CC BY 4.0).
- Deliverables: `final.pdf` (5 pp), `anonymized.pdf` (5 pp, author block
  replaced with "Anonymous Author", metadata author empty), `supplementary.pdf`
  (3 pp, 12 figures), `source.zip`, `references.bib`; old `refs.bib` removed.
- Fonts subset-embedded (Type1); PDF metadata contains no private info.
- Added `docs/PLAIN_LANGUAGE_SUMMARY.md` and
  `docs/ABSTRACT_VARIANT_150W.md`; tests count updated 128 -> 130.

## Stage 5 — Publish routes (1 min, 07:20Z–07:21Z)
- Official pages verified 2026-12-24; `docs/PUBLISH_OPTIONS.md` lists cost,
  endorsement/affiliation, moderation, DOI, licence, prior-publication, AI
  policy, anonymity, format and URL for each option.
- Ranked: (1) Zenodo (free, DOI, no AI ban), (2) IJPHM / PHM Society (free,
  open access, CC, no membership, ~8–12 weeks), (3) IEEE ICPHM 2027 (8 pages,
  draft 2027-02-01; CFP explicitly calls for benchmarking frameworks and
  evaluation frameworks).
- Flagged: **TechRxiv rejects AI-created content**; OSF restricts mostly-AI
  content; Preprints.org COPE disclosure; ResearchGate is not a preprint
  server; ICBINB workshops are LLM-scoped (not a fit).
- `paper_icphm/cover_letter.txt` and `release/reviewer_objections.txt` written.
- No submissions or account creations.

## Stage 6 — Repo & release hygiene (17 min, 07:22Z–07:39Z)
- Secret/privacy scan (`scripts/release_hygiene_scan.py`):
  - `kaggle.json` credential file found at root and **moved out of workspace**
    (not printed, not in release); rotate key if ever committed.
  - 62 absolute-path hits in gitignored `pip_out.txt`, `pytest_out.txt`, `logs/`;
    scrubbed `scripts/timelog.py` (now relative), `docs/PAPER_PROOF.md`,
    `docs/QUEUE.md`.
  - 1 third-party personal email in gitignored `logs/predrep_readme.md`
    (excluded from release). No git history exists to rewrite.
- `.gitignore` created (credentials, envs, raw data, checkpoints, logs).
- Licensing package (proposals only): `release/CITATION.cff`, `.zenodo.json`,
  `LICENSE.proposed` (MIT vs Apache-2.0 patent-grant explanation),
  `THIRD_PARTY_LICENSES.md` + `dep_licenses.txt` (67 pinned deps; **pycatch22
  GPLv3+ flagged**), `DATASET_LICENSES.md` (XJTU-SY/PRONOSTIA derived
  artifacts excluded pending owner check).
- `scripts/reproduce.ps1` gained `-SmokeOnly`; measured smoke run **243s wall**
  (<10 min), ending with 130 passed. Cross-platform commands in
  `docs/ARCHIVE_STEPS.md`.
- `release/` holds 26 files; `release.zip` (3.63 MB) includes PDFs, source.zip,
  cover letter, objection sheet, licence proposals, dataset/third-party
  licence tables, MANIFEST, split checksums, and `checksums.sha256`.
- Chen 2026 verification (local scraped README -> primary GitHub README) led to
  restoring it as a verified unrefereed working paper; PDFs and zip rebuilt.

## Stage 7 — Legal/IP/ethics checklist (<1 min, 07:40Z)
- `docs/LEGAL_CHECKLIST.md`: 21 flagged items with what/where/evidence/status/
  recommended action. No legal conclusions; all decisions deferred to
  `docs/OWNER_REVIEW.md`.

## Stage 8 — Final adversarial audit (07:41Z–end)
- Second read of every "best/never/always/all" and CI-bearing claim
  (`docs/CLAIM_TEXT_AUDIT.md`): no unsupported superlatives remain; every
  `<5-unit` claim absent (smallest evaluated setting has 7 units);
  no CI-less "best" beyond clearly labelled point estimates in Table III,
  with underpowered comparisons disclosed in Limitations.
- Link check over 45 URLs in docs/paper/bib: 40 OK; 3 HTTP 403 from bot
  protection on pages already read via search/fetch (IEEE Author Center,
  TechRxiv about/faqs); fixed 1 typo URL (`data.external/MANIFEST.md`) and 1
  moved NASA URL in `LEGAL_CHECKLIST.md` and `references.bib`, then rebuilt PDFs.
- Final verification (fresh venv, 110.23s pytest):
  `verify_all.py` green; `audit_numbers.py` green; `release_independent_check.py`
  exact match (0.0 diffs, leakage pass); `release_number_trace.py` 464/464
  matched; 21/21 citations resolved; **130 passed, 3 warnings**.
- Remaining hygiene hits are confined to gitignored `logs/`, `pip_out.txt`,
  `pytest_out.txt` (not in the release).

## Failed checks (resolved)
1. `release_independent_check.py` initial estimand errors (variance vs SE;
   bootstrap mean vs full-sample point) — checker corrected; stored numbers unchanged.
2. `tests/test_release_independent.py` initial wrong assertions (`n_valid==2000`,
   `I2==0`) — test expectations corrected to the true math.
3. `anonymized.tex` first build had a duplicated backslash in `\author` (6 pp)
   — fixed to 5 pp matching `final.pdf`.
4. LaTeX missfont `pcrr7t` after adding the Chen working-paper bib entry —
   resolved by installing `collection-fontsrecommended`/`courier`; clean rebuild.
5. Table III 44.76pt overfull hbox — fixed with `\tabcolsep=2pt`.

## Unresolved items (owner decisions, not blockers for the draft)
- Code MIT has now been selected and the root LICENSE added. Author name is Ved Kumar; affiliation/city-country/contact email, optional ORCID and funding/COI remain owner fields; AI tool/model names are omitted per the owner's instruction. The selected venue must accept the generic AI disclosure. Repo visibility, venue and preprint choice remain owner decisions.
- Cross-check found no explicit redistribution licence for XJTU-SY, PRONOSTIA, NASA PCoE battery/milling, or the Data.gov C-MAPSS entry. The NASA Zenodo C-MAPSS copy specifies CC BY 4.0; N-CMAPSS descriptor specifies CC0 1.0. Raw/per-window data remain excluded; owner review still needed for publication of aggregate derived results/figures.
- No git repo / no Zenodo DOI / no third-party pre-registration.
- `pycatch22` GPLv3+ dependency in pinned requirements (owner decision).

## Owner-requested follow-up (2026-12-27; measured 21 min, 00:04Z–00:25Z)
- Paper/supplement author set to **Ved Kumar, Independent Researcher**.
  City/country and contact email remain clearly marked placeholders (not
  inferred or invented);
  AI tool/model names were removed and the disclosure made generic per owner request.
- MIT selected for code; added repository-root `LICENSE`, updated CFF/Zenodo
  software metadata, created code-only `release/software.zip`, and clarified
  paper/figure licensing is separate. Official IJPHM submission policy was
  rechecked: it specifies CC BY 3.0 US; IEEE ICPHM uses copyright transfer, so
  paper CC BY 4.0 remains unassigned pending venue selection.
- AI disclosure now names Ved Kumar only; all AI tool/model-name placeholders
  were removed per the owner's instruction. One external log line mentioning
  an AI coding assistant was deleted; private run/log files are gitignored.
- Added ignore rules for owner-only `pass.txt`, `docs/TIMELOG.md`,
  `docs/OWNER_REVIEW.md`, `docs/*_LOG.md`, and `docs/release/`. Removed the
  private owner-review copy from `release/`; the root copy remains local and
  gitignored. Archive instructions now stage an explicit allowlist, not `git add .`.
- Refreshed release package to 54 files; `release/software.zip` is code-only
  under MIT, `release.zip` is a mixed handoff bundle with no single blanket
  licence, and private owner-review/time-log files are excluded.
- Final archive/privacy polish was separately measured at 40 min
  (00:39Z–01:19Z): `docs/OWNER_REVIEW.md`, `docs/TIMELOG.md`, and internal log
  files are gitignored; the one external log line naming an AI coding assistant
  was removed; allowlisted git staging commands replace `git add .`.
- Final owner-requested edits and policy recheck were separately measured at
  65 min (01:19Z–02:24Z): affiliation set to Independent Researcher, tool/model
  names removed from AI disclosure, IJPHM's CC BY 3.0 US and IEEE copyright
  transfer policy recorded, and private files excluded from release archives.
  Final `verify_all.py`, `audit_numbers.py`, number trace and archive checksum/
  no-data checks pass.
- Cross-checked all six used dataset sources against provider/official source
  pages, NASA PCoE, Data.gov, N-CMAPSS descriptor, Zenodo and Kaggle API
  metadata. Evidence/URLs are in `docs/DATA_TERMS_AUDIT.md`: C-MAPSS Data.gov
  says unspecified while its NASA-attributed Zenodo copy declares CC BY 4.0;
  N-CMAPSS is CC0 1.0; XJTU-SY is public for validation but has no explicit
  redistribution licence; PRONOSTIA public challenge access/citation but no
  explicit redistribution licence; NASA battery/milling have no dataset-level
  licence in PCoE docs. Kaggle mirror labels are not treated as provider grants.
- No raw data or per-window score arrays are in `release.zip`; paper tables and
  figures are aggregate outputs whose distribution remains an owner check.
- Corrected stale README/LEGAL.md statement that C-MAPSS was blanket "Public
  Domain" / unrestricted commercial use. Data.gov currently lists no licence;
  the NASA-attributed Zenodo record declares CC BY 4.0.
- Final follow-up verification: `verify_all.py`, `audit_numbers.py`, and
  `release_independent_check.py` passed; `release_number_trace.py` found 0
  unmatched values (464 occurrences); all 21 citation keys resolve; pytest
  **130 passed, 3 warnings** in the earlier 180.07s run. `final.pdf`/`supplementary.pdf`
  rebuilt at 5/3 pages; anonymized PDF remains 5 pages; release archives were
  scanned and contain no raw dataset extensions or Kaggle credential file.
- A final fresh-venv rerun (02:24Z–02:31Z, measured 7 min including the audit
  commands) again passed: pytest **130 passed, 3 warnings** in 122.58s,
  `verify_all.py` and `audit_numbers.py` green, and 464 number occurrences
  traced with zero unmatched.

## Cuts
See `docs/QUEUE.md` ("Release-stage cuts") for queued commands; no new headline
experiments were run in this release pass.

## Final reviewer-driven correction (2026-12-27)

Applied after the external-style review and owner instruction to close the project:
- Fixed Methods: oracle `self` is an earliest-10%-of-life *reference* distance (requires full-life window count), not a life-fraction score; deployable `selfN` uses first N windows.
- Replaced the oracle/test-selected meta margin in the paper with deployable non-nested meta results (`data/external/review_recompute.json`): non-C-MAPSS -0.047 [-0.086,-0.008] (I2 78%), incl. deployable selfN -0.077 [-0.133,-0.021]; all datasets 0.001 [-0.067,0.069] (I2 97%). PRONOSTIA-7 is excluded from primary meta as a condition-1 subset of PRONOSTIA-full; XJTU/PRON nesting disclosed.
- Added post-hoc (not pre-specified) C-MAPSS simple-baseline checks: processed per-regime-normalized future-window-mean kNN pooled 0.8652/0.8585; healthy-mean last-row kNN 0.9266/0.9566; healthy-z-score last-row 0.9160/0.9444; processed all-train last-row 0.7164/0.7704; residual 0.9235/0.9636. Residual remains ahead of future-mean with CI but is matched by the per-regime-normalized mean-residual last-row baseline.
- Softened data-class claims to suggestive/not general; added nested-setting, oracle-baseline, post-hoc-baseline and adapter-MOMENT caveats; updated supplementary, proof map, claim audits, owner review and headline checker.
- Final verification: `check_headline_numbers.py` 35/35 explicit keyed checks; `audit_numbers.py` and `verify_all.py` green; number trace 516 candidate occurrences; PDF build clean (final 6 pp, anonymized 5 pp, supplement 3 pp); pytest 132 passed, 3 warnings in 120.06s; no further experiments.

