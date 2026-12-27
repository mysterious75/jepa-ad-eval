# Stage 3 citation audit (checked 2026-12-24 at primary sources)

| bib key | status | source opened | correction |
|---|---|---|---|
| saxena2008cmapss | VERIFIED | IEEE Xplore 4711414 / NASA C3 / NASA data.gov | added 4 authors (Saxena, Goebel, Simon, Eklund) + DOI 10.1109/PHM.2008.4711414 |
| ariaschao2021ncmapss | VERIFIED | MDPI Data 6(1):5, DOI 10.3390/data6010005 | added DOI; dataset licence CC0 1.0 (article CC BY 4.0); paper previously said CC BY 4.0 for dataset |
| wang2020xjtu | VERIFIED (corrected) | XJTU scholar / IEEE 8576668 / Semantic Scholar | **fixed wrong title and author list**: "A Hybrid Prognostics Approach for Estimating Remaining Useful Life of Rolling Element Bearings", Wang, Lei, Li, Li, IEEE TR 69(1):401–412, DOI 10.1109/TR.2018.2882682 |
| nectoux2012pronostia | VERIFIED | HAL hal-00719503 / FEMTO-ST / NASA PCoE | corrected booktitle (IEEE PHM12), full author list, pages 1–8 |
| nasapcoe | VERIFIED | nasa.gov/content/prognostics-center-of-excellence-data-set-repository | repository citation for NASA battery + FEMTO/milling descriptions; no author invented |
| dempster2021minirocket | VERIFIED (corrected) | ACM DL DOI 10.1145/3447548.3467231 / KDD 2021 / author repo | **fixed year 2020 -> 2021**, added pages and DOI |
| dempster2020rocket | VERIFIED | DMKD 34(5):1454–1495 (2020), cited in primary literature | kept without unverified DOI |
| assran2023ijepa | VERIFIED | CVPR 2023 Open Access / IEEE DOI 10.1109/CVPR52729.2023.01499 | full author list + DOI |
| balestriero2025lejepa | VERIFIED | arXiv:2511.08544 | authors + eprint |
| goswami2024moment | VERIFIED | PMLR v235 / arXiv:2402.03885 / HF AutonLab/MOMENT-1-base | ICML 2024, pages 16115–16152; **MIT licence verified** for code and MOMENT-1-base checkpoint |
| lee2026cfjepa | VERIFIED | arXiv:2606.07031 / WDSLab/CF-JEPA | authors J. Lee & S. Sim; **corrected previous swapped id** (old file put 2606.07031 under SC-JEPA) |
| he2026scjepa | VERIFIED | arXiv:2602.04643 / SDM 2026 / Forecast@ICML26 / author page | authors Y. He, Y. Wen, X. Wang, T. Ma; v1 titled MTS-JEPA, v2 titled SC-JEPA |
| liu2024tsbad | VERIFIED | NeurIPS 2024 D&B proceedings / project page | **replaced unverified arXiv:2406.17876** with verified NeurIPS proceedings entry (Liu & Paparrizos) |
| xi2025randomad | VERIFIED | Springer DOI 10.1007/978-3-032-05962-8_10 / ECML-PKDD 2025 accepted list | authors W. Xi, J. Lin, pp. 159–175 |
| yang2026regime | VERIFIED | arXiv:2607.08273 abs + HTML | close prior art on regime-conditioned residual (post-hoc RUL calibration); replaces vague "regime-conditioned bearing RUL paper" |
| major2026ssl | VERIFIED | arXiv:2605.19462 abs + HTML | random frozen encoder beats JEPA/LeJEPA on SWaT; supports our finding |
| gupta2026jepaod | VERIFIED | PyPI jepa-od 0.11.0 + GitHub study branch README | BSD-2-Clause software artifact; no-network Gaussian competitive |
| lyu2026selection | VERIFIED | arXiv:2607.11969 abs (v3) | single author Zongye Lyu; best-of-N selection inflates ROC metrics |
| sanchezferrera2026method | VERIFIED | Springer Machine Learning DOI 10.1007/s10994-026-07183-y | methodological review (leakage, modified data, unclear baselines) |
| soma2026 | VERIFIED (artifact only) | pinned commit permalink recorded in docs/CLAIMS_REGISTER.md | cited neutrally with commit hash as parallel data point; no personal claims characterized |

## Removed / replaced
- `chen2026` (old placeholder: "Predictive Representations, Chen, X.") — placeholder **replaced** with verified working paper `chen2026working`: Tianhao (Steins) Chen, "What Does a Predictive Objective Select? Why JEPA Alone May Not Be Enough for General-Purpose World Models", 2026, GitHub `jsmy-CTH/predictive-representations` at commit c6924acd92cea509a070635bd7b02580abca08a6; opened at primary README; explicitly labelled an unrefereed working paper. No personal email or affiliation from the source is reproduced.
- `cfjepa2026`, `scjepa2026`, `tsbad2024`, `moment2024`, `regimebearing2026` — placeholder entries with `author={Unknown}`; **replaced** with verified entries above.
- No entry with an unverified author, title, venue, DOI, or arXiv ID remains.
- Soma report and JEPA-OD are software artifacts (not peer-reviewed papers) and are described as such.
