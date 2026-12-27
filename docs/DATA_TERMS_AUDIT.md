# Dataset terms cross-check (checked 2026-12-27)

This records what the source pages actually say. Public access or a Kaggle
mirror's metadata is not treated as proof that the underlying data may be
redistributed. This is a source/terms audit, not a legal conclusion.

| data used | original/source page checked | what it says | mirror/source-copy cross-check | status for publishing data-derived artifacts |
|---|---|---|---|---|
| C-MAPSS FD002/FD004 | NASA Open Data Portal: https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data | portal's License field: "License not specified"; cites Saxena, Goebel, Simon & Eklund PHM08 | NASA-attributed Zenodo record API https://zenodo.org/api/records/15346912 lists NASA as creator and CC BY 4.0; PCoE page https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/ says repository data are donated and asks acknowledgement | Zenodo copy is CC BY 4.0; the data.gov catalogue itself has no licence value. No raw/derived arrays shipped; owner should preserve attribution and verify exact local source before redistribution |
| N-CMAPSS DS02-006 | Arias Chao et al., Data 6(1):5, 2021: https://www.mdpi.com/2306-5729/6/1/5 | descriptor's Data Set License is CC0 1.0; article itself is CC BY 4.0 | local source is a community mirror of NASA's release; mirror terms may differ | CC0 applies to the described dataset; source-level status is clear, but derived results remain excluded from `release.zip` |
| XJTU-SY | original dataset author page: https://biaowang.tech/xjtu-sy-bearing-datasets/ | says datasets are publicly available and anyone may use them to validate bearing prognostics algorithms; asks users to cite Wang et al. (2020). No explicit redistribution licence found on page | Kaggle API metadata https://www.kaggle.com/api/v1/datasets/view/groltalt/xjtu-sy-mirror says MIT and links back to author downloads. This is mirror-uploader metadata, not a verified grant from dataset providers | research-validation use is expressly described; redistribution rights for raw or derived files are not established. No XJTU-derived artifacts included in release |
| PRONOSTIA/FEMTO | NASA PCoE listing: https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/ ; PHM12/FEMTO-ST challenge material | PCoE identifies FEMTO-ST as provider and gives Nectoux et al. (2012) citation; challenge material says datasets were made publicly available and requests citation. No explicit redistribution licence found | Kaggle API metadata https://www.kaggle.com/api/v1/datasets/view/arham826/pronostia-femto-dataset reports "Unknown" | no raw or derived PRONOSTIA artifacts included in release; original-source redistribution rights remain unestablished |
| NASA PCoE battery | PCoE repository: https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/ | describes Li-ion battery set and credits Saha & Goebel; repository is a collection of donated datasets, asks repository/donor acknowledgement; no dataset-specific licence found | Kaggle API metadata https://www.kaggle.com/api/v1/datasets/view/patrickfleith/nasa-battery-dataset says "Data files © Original Authors" | no explicit redistribution grant found; no raw/derived battery arrays included in release |
| NASA PCoE milling | PCoE repository: https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/ | says milling data were provided by UC Berkeley BEST Lab; citation requested; no dataset-specific licence found | Kaggle API metadata https://www.kaggle.com/api/v1/datasets/view/vinayak123tyagi/milling-data-set-prognostic-data labels it "U.S. Government Works", while the PCoE source identifies BEST Lab/UC Berkeley as provider. Mirror metadata alone cannot settle the source-rights question | no explicit source-level redistribution grant established; no raw/derived milling arrays included in release |

## Cross-cutting checks
- NASA Open Data Portal C-MAPSS catalogue currently says the licence is not
  specified; the separately deposited NASA-attributed Zenodo copy specifies
  CC BY 4.0. These statements are recorded separately rather than generalized.
- NASA media/image usage guidance is not used to infer rights in PCoE data.
- All tested source/mirror pages request or support citation; exact dataset
  citations are in `paper_icphm/references.bib`.
- `release.zip` contains no raw datasets and no per-window score/JSON artifacts
  from XJTU-SY, PRONOSTIA, battery, milling, or C-MAPSS. It contains paper
  summaries/figures only; publishing the paper itself is a separate owner
  decision under the target venue and applicable source terms.
- The MIT code licence does not license these datasets or override their terms.
