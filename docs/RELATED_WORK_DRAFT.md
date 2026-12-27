# Related work draft (with BibTeX)

Tags: [verified] = the primary record (paper/DOI/abstract page) was read this night;
[secondary] = known through a README, abstract excerpt or the dataset's own documentation.

## 1. Conditional residuals / operating-condition normalization in PHM

Normalizing a condition indicator by the operating condition before judging health is
standard practice, not a new idea:
- normalized RMS using operation-condition data (piecewise-linear healthy model, ratio
  indicator) [verified: Springer chapter abstract, 2026];
- RMS/spectral indicators normalized by active power in variable-speed bearing
  monitoring [verified: Mechanics & Industry 2016 abstract];
- dynamic degraded-feature normalization for HI construction (Measurement 2025)
  [verified: abstract];
- regression-based HI without OC data (RHI, MSSP 2025) [verified: abstract];
- regime-conditioned residual diagnostics for bearing RUL under operating-regime shift
  [verified: arXiv 2607.08273 abstract] - the closest prior art: it also pools residuals
  per load-speed regime; our contribution is the pre-registered, information-matched,
  multi-dataset evaluation, not the residual idea.

## 2. Random-feature baselines

ROCKET / MiniRocket random convolutional kernels are strong, cheap baselines for time
series [secondary: Dempster et al. 2020, arXiv 1910.13051]; RandomAD extends random
kernels to semi-supervised anomaly detection with kernel selection [verified: ECML-PKDD
2025 proceedings entry, pages 159-175, DOI 10.1007/978-3-032-05962-8_10].

## 3. JEPA / predictive-representation lineage for AD

CF-JEPA [verified: arXiv 2606.07031 abstract], SC-JEPA [verified: 2602.04643], HEPA
[verified: 2605.11130], H-CDE [verified: 2509.00639]. Theory of what a predictive
objective selects, including the reversal phenomenon tested in
scripts/reversal_test.py: Chen 2026 working paper [verified: repo README, Paper I].

## 4. Benchmarks

TSB-AD [verified: repo, Apache-2.0; leaderboard numbers secondary]. C-MAPSS FD001-4
[Saxena et al. 2008, secondary]. N-CMAPSS DS02-006 [Arias Chao et al. 2021, Data,
secondary; mirror file verified by download]. XJTU-SY [Wang et al. 2020, secondary;
the bearing-datasets tool documents 15 bearings, 3 conditions]. FEMTO/PHM2012
[Nectoux et al. 2012, secondary]. Hydraulic rig [Helwig et al. 2015, verified: the
dataset's own description cites doi 10.1109/I2MTC.2015.7151267].

## BibTeX

```bibtex
@article{ariaschao2021ncmapss,
  title   = {Aircraft Engine Run-to-Failure Dataset under Real Flight Conditions for Prognostics and Diagnostics},
  author  = {Arias Chao, Manuel and Kulkarni, Chetan and Goebel, Kai and Fink, Olga},
  journal = {Data}, volume = {6}, number = {1}, pages = {5}, year = {2021},
  doi     = {10.3390/data6010005}
}
@article{wang2020xjtu,
  title   = {A Hybrid Prognostics Approach for Estimating Remaining Useful Life of Rolling Element Bearings},
  author  = {Wang, Biao and Lei, Yaguo and Li, Naipeng and Li, Ningbo},
  journal = {IEEE Transactions on Reliability}, volume = {69}, number = {1}, pages = {401--412}, year = {2020},
  doi     = {10.1109/TR.2018.2882682}
}
@article{saxena2008cmapss,
  title   = {Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation},
  author  = {Saxena, Abhinav and Goebel, Kai and Simon, Don and Kamath, Neil},
  journal = {IEEE PHM 2008}, pages = {1--9}, year = {2008}, doi = {10.1109/PHM.2008.4711414}
}
@inproceedings{nectoux2012femto,
  title     = {{PRONOSTIA}: An Experimental Platform for Bearings Accelerated Degradation Testing},
  author    = {Nectoux, Patrick and Gouriveau, Rafael and Medjaher, Kamal and others},
  booktitle = {IEEE International Conference on Prognostics and Health Management},
  year      = {2012}, doi = {10.1109/PHM.2012.6229529}
}
@inproceedings{helwig2015hydraulic,
  title     = {Condition Monitoring of a Complex Hydraulic System Using Multivariate Statistics},
  author    = {Helwig, Nikolai and Pignanelli, Eliseo and Sch{\"u}tze, Andreas},
  booktitle = {IEEE I2MTC}, year = {2015}, doi = {10.1109/I2MTC.2015.7151267}
}
@inproceedings{xi2025randomad,
  title     = {{RandomAD}: A Random Kernel-Based Anomaly Detector for Time Series},
  author    = {Xi, Wenjie and Lin, Jessica},
  booktitle = {ECML PKDD 2025}, pages = {159--175}, year = {2025},
  doi       = {10.1007/978-3-032-05962-8_10}
}
@misc{dempster2020rocket,
  title  = {{ROCKET}: Exceptionally Fast and Accurate Time Series Classification Using Random Convolutional Kernels},
  author = {Dempster, Angus and Petitjean, Fran{\c{c}}ois and Webb, Geoffrey I.},
  year   = {2020}, note = {arXiv:1910.13051}
}
@misc{chen2026predictive,
  title  = {Learning by Prediction: What Does a Predictive Objective Select?},
  author = {Chen, Tianhao},
  year   = {2026}, note = {Working paper, Paper I, github jsmy-CTH/predictive-representations}
}
@misc{cfjepa2026, title = {{CF-JEPA}}, year = {2026}, note = {arXiv:2606.07031}}
@misc{scjepa2026, title = {{SC-JEPA}}, year = {2026}, note = {arXiv:2602.04643}}
@misc{hepa2026, title = {{HEPA}}, year = {2026}, note = {arXiv:2605.11130}}
@misc{hcde2025, title = {{H-CDE}}, year = {2025}, note = {arXiv:2509.00639}}
@misc{thedatum2025tsbad, title = {{TSB-AD}: Time-Series Anomaly Detection Benchmark}, year = {2025}, note = {github thedatumorg/TSB-AD, Apache-2.0}}
```

## Position paragraph (draft)

Operating-condition normalization of condition indicators is standard PHM practice, and
regime-conditioned residual diagnostics for bearings under regime shift have been
published. Our claim is narrower and empirical: in a pre-registered protocol where every
method gets the same operating-context access, per-regime healthy means plus kNN on the
residual beats learned (JEPA), random and raw representations on multi-regime C-MAPSS, and
this advantage is dataset-dependent outside the turbofan simulator (SKAB mixed, MSL weak,
SMAP/SMD no advantage, N-CMAPSS evaluated this night - see DOMAIN_TRANSFER_REPORT.md).
