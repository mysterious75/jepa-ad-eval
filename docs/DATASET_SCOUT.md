# Dataset scout (Stage 0, 2026-12-23)

Sources searched: Kaggle API (25 terms), Hugging Face Hub API (21 terms), GitHub
REST (rate-limited after one query, no token), GitLab REST (nothing new),
existing verified notes from earlier nights. Raw outputs: logs/scout_*.txt.
Licences are [verified] only where I read the dataset card/metadata; otherwise
[secondary] (the distributing platform's page states it).

| # | candidate | source / size | licence | units (run-to-failure) | context variables | labels | used? |
|---|---|---|---|---|---|---|---|
| 1 | XJTU-SY bearings | Kaggle groltalt/xjtu-sy-mirror, 925 MB | research use, cite Wang 2020 [secondary] | 8 bearings in the mirror (of 15), 2 of 3 conditions | speed/load (2 in mirror) | run-to-failure | YES - bearings_xjtu |
| 2 | FEMTO/PRONOSTIA | Kaggle arham826, 295 MB | research use, cite IEEE PHM2012 [secondary] | 7 bearings (condition 1 only in mirror) | speed/load (constant in mirror) | run-to-failure | YES - bearings_pronostia |
| 3 | NASA Li-ion battery | Kaggle patrickfleith, 239 MB | NASA open data [secondary] | 34 cells | ambient temperature (5 levels), discharge modes | capacity fade | YES - battery_aux |
| 4 | NASA milling | Kaggle vinayak123tyagi, 15 MB | NASA open data [secondary] | 16 tools, 167 cuts | material, depth, feed, speed (8 combos) | tool wear VB | YES - milling_aux |
| 5 | Paderborn time-varying | HF hunglam015 (152 GB), Zenodo 10805042 | CC-BY-4.0 [secondary] | 32 bearings | dynamic load/speed profiles | run-to-failure | NO - 152 GB, per-bearing zips 1-2.8 GB; needs a subset plan |
| 6 | CWRU bearing | Kaggle brjapon, 42 MB | open research [secondary] | - (fault classes) | load (4) | class labels | Downloaded, not evaluated (not run-to-failure) |
| 7 | Hydraulic test rig | local (95 MB), UCI | CC-BY-4.0 [verified earlier] | 17 cycles x 6 components | cooler/valve/pump/accumulator settings | per-component stable/transient | Backup - context entangled with the label |
| 8 | N-CMAPSS other subsets | HF NovaBenya (only DS02-006 present) | NASA open | - | - | - | NO - the mirror hosts only DS02-006 |
| 9 | IMS bearings | Kaggle mirrors | open [secondary] | 4 tests | none (single condition) | run-to-failure | NO - no context |
| 10 | Tennessee Eastman | Harvard Dataverse 10.7910/DVN/6C3JR1 | research [secondary] | - | operating mode | fault labels | Not attempted (form/dataverse size) |
| 11 | SWaT/WADI | request forms | - | - | - | - | NO - form-gated, skipped per rules |
| 12 | Wind SCADA (Kelmarsh, Penmanshiel) | Zenodo | usually open with registration [secondary] | - | ambient/wind/power | fault labels sparse | Not attempted this run |

Selection reasoning: a dataset can separate "context conditioning" from
"random/distance baselines" only if (i) the context actually varies across
units/folds, (ii) the label is a degradation trace, (iii) the download is
usable. Bearings (1, 2) and the aux sets (3, 4) were downloadable now; the
strongest remaining candidates (Paderborn time-varying, wind SCADA) are large
or registration-gated and go to the next run.
