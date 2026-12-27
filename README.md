# Context-Conditioned Residual Detection and an Honest Multi-Dataset Evaluation Harness

This repository is a **pre-specified (internally dated, not third-party registered) evaluation harness** for time-series anomaly detection, together with a small CPU-trainable context-conditioned residual detector. It is **not a new state-of-the-art model or product, and it has not been validated on real factory data**.

The main result is a negative/deflationary one: simple healthy-reference baselines are strong, and more elaborate JEPA/residual methods do not show a consistent measurable advantage on these artifacts. No single method wins every dataset. Read the generated table below and the linked audits before citing any number.

## Honest status

- The harness evaluates information-matched baselines under a pre-specified protocol; it is not a claim that a new architecture is uniformly better.
- The strongest C-MAPSS result is a context-conditioned residual detector that is close to a healthy per-regime baseline; it is not evidence of a deployable industrial detector.
- Simple healthy-reference plus kNN is competitive across the bearing/battery/milling artifacts. The table explicitly reports the best cheap baseline even when that baseline is also the winner.
- Oracle `self` is not a deployable winner: it selects the earliest life-fraction point of each test unit, whereas `selfN` uses only the first N windows. Oracle `self` is excluded from winners and cheap baselines.
- The synthetic study is a caution about generator bias, not proof of a real-world effect.
- MOMENT is inconclusive because of adapter collapse; that is not evidence that the underlying model fails.
- PRONOSTIA-7 is nested inside PRONOSTIA-full, and XJTU-SY-8 is nested inside XJTU-SY-10; nested pairs are not independent meta-analysis rows.
- No public release, push, upload, or new release archive is authorized by this README. Owner-only placeholders for authorship/contact, funding, conflicts, and final licensing remain unresolved.

## Generated results table

The table and the meta summary below are generated from stored artifact JSONs and score arrays by `scripts/generate_readme_table.py`. Do not hand-edit the generated blocks; update the artifacts or generator and rerun it.

<!-- BEGIN GENERATED RESULTS TABLE -->
| Dataset | Winner (deployable) | AUROC [uncertainty] | Best cheap baseline (AUROC) | Winner - cheap baseline |
|---|---|---|---|---|
| C-MAPSS FD002 | residual 1b_regmean | 0.9235 [fold mean 0.9357+/-0.0044, n=5] | random encoder (plain) (0.7601) | +0.1634 |
| C-MAPSS FD004 | residual 1b_regmean | 0.9636 [fold mean 0.9646+/-0.0076, n=5] | random encoder (ops concat) (0.8354) | +0.1282 |
| N-CMAPSS DS02-006 | random encoder | 0.9580 [no test CI stored] | random encoder (0.9580) | +0.0000 |
| XJTU-SY | first-N self-reference | 0.8677 [95% CI 0.7923 to 0.9591] | first-N self-reference (0.8677) | +0.0000 |
| XJTU-SY-10 | first-N self-reference | 0.7275 [95% CI 0.6300 to 0.8558] | first-N self-reference (0.7275) | +0.0000 |
| PRONOSTIA-7 | first-N self-reference | 0.8462 [95% CI 0.7680 to 0.9356] | first-N self-reference (0.8462) | +0.0000 |
| PRONOSTIA-full | isolation forest | 0.7753 [95% CI 0.6550 to 0.8721] | PCA (0.7296) | +0.0457 |
| Battery | first-N self-reference | 0.7250 [95% CI 0.6644 to 0.7895] | first-N self-reference (0.7250) | +0.0000 |
| Milling | random encoder | 0.7778 [95% CI 0.5476 to 0.9444] | random encoder (0.7778) | +0.0000 |
| SMD | raw sensor window | 0.7255 [machine mean 0.8421+/-0.1132, n=28] | raw sensor window (0.7255) | +0.0000 |
<!-- END GENERATED RESULTS TABLE -->

Notes on the table:

- **Winner**: highest pooled AUROC among deployable methods. The winner can be a cheap baseline; in that case the margin against the best cheap baseline is zero by construction.
- **Cheap baseline**: C-MAPSS uses plain raw-future mean or plain random encoder (including ops-concat variants); N-CMAPSS uses raw, random encoder, or MiniRocket; external gauntlets use raw, z-score, PCA, random encoder, MiniRocket, or deployable `selfN`; SMD uses raw or EDMD. Isolation forest, autoencoders, residual/context methods, and oracle `self` are not counted as cheap.
- **Uncertainty**: C-MAPSS reports mean and sample standard deviation across five fold test AUROCs; external gauntlets report a deterministic 95% unit-bootstrap CI from stored score arrays; SMD reports mean and standard deviation across machines; N-CMAPSS has no stored test CI.
- `random encoder` is a cheap random-feature baseline, not a trained JEPA encoder. `first-N self-reference` is the deployable per-unit early-window baseline (`selfN`).
- The external rows use the stored gauntlet artifacts; the underlying raw datasets are not redistributed here.

## Corrected meta-summary

These values are regenerated from `data/external/review_recompute.json` for deployable non-nested comparisons. Earlier draft headlines that used oracle or test-selected baselines are superseded; see `docs/REVIEW_CROSSCHECK.md`.

<!-- BEGIN GENERATED META SUMMARY -->
- Non-C-MAPSS, deployable, non-nested, `selfN` excluded: -0.0467 (95% CI -0.0858 to -0.0077; k=5, I2=78.4%).
- Non-C-MAPSS, deployable, non-nested, `selfN` included: -0.0767 (95% CI -0.1327 to -0.0207; k=5, I2=90.6%).
- All non-nested deployable datasets, `selfN` excluded: 0.0008 (95% CI -0.0671 to 0.0686; k=7, I2=97.0%).
- All non-nested deployable datasets, `selfN` included: -0.0143 (95% CI -0.0858 to 0.0572; k=7, I2=97.4%).

PRONOSTIA-7 is nested inside PRONOSTIA-full, and XJTU-SY-8 is nested inside XJTU-SY-10; nested pairs are not treated as independent meta-analysis rows.
<!-- END GENERATED META SUMMARY -->

## Repository layout (local workspace)

| Path | Purpose |
|---|---|
| `src/` | Detector, data pipeline, evaluation, serving, training, and alerting code |
| `scripts/` | Evaluation harness, artifacts audits, generators, and reproducibility checks |
| `tests/` | Pytest suite |
| `docs/` | Final reports, audits, protocol, split checksums, figures, and model notes |
| `docs/internal/` | Internal/private logs, historical drafts, preregistration notes, and internal planning notes; not for public-facing distribution |
| `data/external/MANIFEST.md` | External dataset sources, local provenance, and derived-artifact hashes |
| `docs/DATA_TERMS_AUDIT.md` | Source terms and licence-status audit |
| `requirements.txt`, `requirements-lock.txt` | Dependency ranges and pinned versions |
| `data/` | Local raw, processed, and derived artifacts needed for verification; excluded from public redistribution by `.gitignore` and the terms audit |
| `paper_icphm/` | Manuscript sources and final PDFs kept locally for owner review; do not publish without the owner/licence decision |

The local workspace may contain derived arrays and results for verification, while the public surface should contain code, manifests, figures, reports, and requirement files only. No raw dataset or restricted per-window artifact should be uploaded or redistributed until its terms are resolved.

## Data, licences, and download instructions

Do not assume that code licensing covers data. The full source-by-source audit is in `docs/DATA_TERMS_AUDIT.md`; provenance and hashes are in `data/external/MANIFEST.md`.

| Data | What the checked source says | Redistribution status |
|---|---|---|
| C-MAPSS FD002/FD004 | NASA Open Data Portal: licence not specified; a separately deposited NASA-attributed Zenodo record says CC BY 4.0 | Preserve attribution/source distinction; no blanket redistribution claim |
| N-CMAPSS DS02-006 | Described by its Data descriptor as CC0 1.0; the article is CC BY 4.0 | CC0 applies to the described dataset; derived results still need care |
| XJTU-SY | Provider page describes public use for prognostics validation and asks for citation; no explicit redistribution licence found | Do not redistribute raw or derived files without owner review |
| PRONOSTIA/FEMTO | Challenge material was made public and asks for citation; no explicit redistribution licence found | Do not redistribute raw or derived files without owner review |
| NASA battery | PCoE repository asks for donor/repository acknowledgement; no dataset-specific licence found | Do not redistribute without owner review |
| NASA milling | PCoE identifies UC Berkeley BEST Lab/BEST donor; no explicit redistribution grant found | Do not redistribute without owner review |
| CWRU bearing | Not used in the paper; licence not verified; excluded from paper/release | Do not redistribute |

Download original datasets only from the provider/source links recorded in `data/external/MANIFEST.md`, and obtain the required acknowledgement/citation guidance. The `MIT` code licence does not relabel or override these data terms. No release zip is present or authorized in this local workspace.

## Reproduce and validate locally

Install the pinned verification environment (Python 3.13.5 was used for the lock file; Python 3.10+ range requirements are in `requirements.txt`):

```bash
python -m venv .venv_release
# Windows: .venv_release\Scripts\activate
# Linux/macOS: source .venv_release/bin/activate
pip install -r requirements-lock.txt
```

Then run the checks that validate this README against the stored artifacts:

```bash
python scripts/generate_readme_table.py --check
python -m pytest tests -q
python scripts/check_headline_numbers.py
python scripts/verify_all.py
python scripts/audit_numbers.py
```

A fresh end-to-end table reproduction also needs the original datasets downloaded and the interim processed/score artifacts rebuilt with the scripts under `scripts/`; do not mistake the validation commands for a complete from-scratch dataset download. Split definitions/checksums are in `docs/SPLIT_CHECKSUMS.md`; the protocol is in `docs/PROTOCOL.md`; the corrected claim review is in `docs/REVIEW_CROSSCHECK.md`.

## Scope and caveats

- This is a research/evaluation codebase, not a certified maintenance or safety-critical system.
- The datasets are limited and heterogeneous; external gauntlet sample sizes vary, so confidence intervals can be wide and some benchmark differences are not meaningful.
- The C-MAPSS residual result should not be presented as beating every information-matched baseline; the healthy per-regime mean baseline is close, and processed-window feature baselines remain informative.
- The MOMENT comparison is inconclusive under its adapter, and the synthetic generator study carries a generator-bias caveat.
- The repository contains no credentials; credential-like files are ignored, quarantined outside the repo, and must not be restored. Rotate any previously exposed API key.

## Owner-only TODOs before any publication

- [ ] Fill author/contact/affiliation placeholders and ORCID metadata.
- [ ] Confirm funding, conflict-of-interest, AI-use, and venue disclosure requirements.
- [ ] Choose and record the code and paper/figure licence; do not infer it from dataset terms.
- [ ] Confirm that no restricted raw data or derived arrays will be uploaded or archived.
- [ ] Decide whether any public release is desired; this workspace has not uploaded or created one.

See `docs/RELEASE_REPORT.md`, `docs/V9_REPORT.md`, `docs/CLAIMS_REGISTER.md`, and `docs/REVIEW_CROSSCHECK.md` for the detailed audit trail.
