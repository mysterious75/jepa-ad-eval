# External data manifest (sources cross-checked 2026-12-27)

## Sources and licences

| dataset | source | licence |
|---|---|---|
| XJTU-SY | Original provider page: Biao Wang / XJTU; local copy from Kaggle groltalt/xjtu-sy-mirror | provider says public use for prognostics validation and requests citation; no explicit redistribution licence found. Kaggle mirror labels MIT, but this is mirror-uploader metadata, not a verified provider grant. |
| PRONOSTIA/FEMTO | PHM12/FEMTO-ST + NASA PCoE; local copy from Kaggle arham826/pronostia-femto-dataset | public challenge data and citation requested; no explicit redistribution licence found. Kaggle mirror says Unknown. |
| NASA battery | NASA PCoE (Saha & Goebel); local copy from Kaggle patrickfleith/nasa-battery-dataset | PCoE page requests citation and doesn't state a dataset-specific licence; Kaggle metadata says "Data files © Original Authors". |
| NASA milling | NASA PCoE / BEST Lab, UC Berkeley; local copy from Kaggle vinayak123tyagi/milling-data-set-prognostic-data | PCoE identifies a non-NASA donor and requests citation; Kaggle label "U.S. Government Works" is mirror-uploader metadata and not treated as authoritative provider permission. |
| CWRU bearing | Kaggle brjapon/cwru-bearing-datasets | not used in paper; licence not verified; excluded from paper/release. |
| N-CMAPSS DS02-006 | NASA PCoE, described in Arias Chao et al. Data 6(1):5; local community mirror HF NovaBenya | dataset descriptor lists CC0 1.0; article itself is CC BY 4.0. |

## Local raw directories (not included in public release; hashes of derived artifacts below)

xjtu: 1967 MB, 1555 files
pronostia: 1146 MB, 16690 files
battery: 559 MB, 7575 files
milling: 69 MB, 3 files
cwru: 120 MB, 12 files

## sha256 of derived artifacts

~~~
data/external/battery_aux.npz 72545 C6AD104D30E7AA5AF7B26E5F441550CE625BDC1E4F38EF575BEEB286CFBC0814
data/external/bearings_pronostia.npz 654780 CF63D54300808BED26BD2B7EF5047F628F047E61F1539D45D1A11C572B04E29D
data/external/bearings_xjtu.npz 148593 90EBF9C8313C4DF2C4021F75647959D62A1C46945AD74A43D8EF1ADB7CBC4EFE
data/external/milling_aux.npz 19540 DBD6994BF56963D0DB824120311AF3A0679631542E7C55AB71200322ED455112
data/external/battery_aux_gauntlet.json 4827 DEB27B4DB756659A4534AD641E5731664FC0056D42FC9EE46F5C2A77D1A6A183
data/external/bearings_pronostia_gauntlet.json 4454 3E8E0BAD91498D4CFB88FE4464E6E3B0F46E701D4BB22656928BF21A1C378890
data/external/bearings_xjtu_gauntlet.json 4467 75740C0BFD8FC7EE54DFC2FF6A3EAEDB61C15E26FA4C57C92A618D2CCF4FF30B
data/external/milling_aux_gauntlet.json 4321 18AC637010AAFD045AC6B6FFEDF321D2FE638E906F937BF2918029AAAAA86C25
data/audit2/ncmapss_diag.json 4895 184462B5123C27EF14CFFBEA0ACEC63E3120BCED5476A47999679B5488D06397
data/audit2/ncmapss_ds02_006.json 1598 9FEA63B1F2A17D0659BE4793B2A25E609A775C0350D1D0BEF688023EDB8D849E
data/audit2/ncmapss_ds02_006_trainbank.json 1595 D74865D075B1FDF0DA5A7E87A83DDF50396CEF33547378142F660E9DA442BA2D
~~~
