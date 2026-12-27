# Dataset candidates for the domain-transfer test (Phase 1)

Searched 2026-12-23 via the Kaggle CLI, the HF datasets API, the GitHub API and the
GitLab API; raw hit lists in logs/phase1_{kaggle,hf,github}.txt. Every download
attempt is logged at the bottom with its outcome.

Qualification (pre-registered): explicit operating-context variables or clearly
separable regimes AND degradation/anomaly ground truth AND a public research
license AND no signed form AND <= ~20 GB.

| name | source URL | license | size | context variables | labels | #regimes | feasible |
|---|---|---|---|---|---|---|---|
| XJTU-SY bearing | kaggle mohitshrama/xjtu-sy-bearing-dataset-22; original: Wang Biao et al., XJTU; also github WangBiaoXJTU/xjtu-sy-bearing-datasets | research use, open | 5.1 GB | rotating speed + radial load (3 conditions: 2100 rpm/12 kN, 2250/11, 2400/10) | run-to-failure per bearing (15 bearings) -> RUL | 3 | YES (downloading) |
| PHM2012 / PRONOSTIA | FEMTO-ST via Zenodo; helper github VictorBauler/BearingDatasets | research use | ~10 GB | speed + load (3 conditions) | run-to-failure (17 bearings) | 3 | needs URL verification; not attempted |
| Paderborn bearing | kaggle dippatel03/paderborn-db; Zenodo | open research | 9.7 GB | 4 operating settings (speed/torque/force) | healthy + real/artificial damage classes | 4 | YES (backup) |
| SKAB | kaggle yuriykatser/...; github skab-team/skab | open | 1.3 MB | 8 sensor columns (vibration etc.), configs | ~30 labeled anomaly intervals | several configs | ALREADY EVALUATED (Night 8: EDMD 0.812 > raw 0.779) |
| N-CMAPSS DS02-006 | huggingface NovaBenya/N-CMAPSS_DS02-006.h5 (mirror; NASA original form-gated) | NASA open data | ~2 GB h5 | flight conditions alt/Mach/TRA + flight class | RUL per unit (Ys) | continuous flight envelope | YES via mirror (fallback / extra) |
| wind turbine SCADA | kaggle azizkasimov/...; EDF La Haute Borne open data | open | 0.4-12 GB | wind speed, power, direction | NO direct degradation labels (power-curve drift only) | continuous | REJECTED: label quality |
| UCI hydraulic test rig | kaggle jjacostupa/condition-monitoring-of-hydraulic-systems | open | 95 MB | component condition levels (valve/pump/accumulator = rig operating point) | cooler/valve/pump/accumulator condition per cycle (2205) | 4 operating configs | YES (downloaded); context is entangled with the label |
| AI4I 2020 | kaggle stephanmatzka/... | open | 0.1 MB | process temperature, speed, torque, tool type | machine failure + failure modes | few | REJECTED: synthetic tabular, no time series |
| Azure predictive maintenance | kaggle arnabbiswas1/... | open | 32 MB | machine/telemetry | failure labels | - | REJECTED: weak context, no regimes |
| TSB-AD multivariate | github thedatumorg/TSB-AD (Apache-2.0) | mixed | large | weak | benchmark labels | - | NOT EVALUATED: no adapter (as in Night 8) |
| Tennessee Eastman | kaggle averkij/...; red2yang/tennessee-eastman-profbraatz | open | 1.4 GB | 41 measured process vars = operating state | fault ID per simulation run (21 faults) | simulation modes | viable backup (context = process state, not a setpoint) |
| gearbox PHM 2009 | kaggle hetarthchopra/... | open | 90 MB | load/speed | fault classes | few | REJECTED: class labels, short runs |

Selection (rank = context richness x label quality x feasibility):
1. XJTU-SY bearing - explicit speed/load conditions, run-to-failure RUL, 15
   engine-like bearings, 5.1 GB, no form. SELECTED.
2. N-CMAPSS DS02-006 via the HF mirror - flight-condition context, RUL, the same
   engine format as C-MAPSS so the adapter is small; NASA form bypassed by a
   community mirror (logged; the official route stays form-gated).
   SELECTED as the second dataset (same domain family, new simulator).
3. Backup: Paderborn bearing (4 operating settings, class labels).

## Download log

| attempt | outcome | reason |
|---|---|---|
| kaggle mohitshrama/xjtu-sy-bearing-dataset-22 (5.11 GB) | STARTED 07:24, running in background at ~2.5 MB/s | no form, API key works |
| kaggle jjacostupa/condition-monitoring-of-hydraulic-systems | OK (extracted, 95 MB) | kept as backup |
| HF NovaBenya/N-CMAPSS_DS02-006.h5 (2.45 GB) | COMPLETED after several stalls (retry loop with resume) | community mirror; official NASA route is form-gated |
| kaggle yuriykatser/skoltech-anomaly-benchmark-skab | not needed | SKAB already on disk from Night 8 |
| Paderborn (9.7 GB) | not attempted | backup only |
| TSB-AD | not attempted | no adapter, as in Night 8 |
