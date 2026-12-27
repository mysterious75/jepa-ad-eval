# Integrity audit (Stage 0a)

Dataset-level audit (bank source and split disjointness): PASS

- bearings_xjtu: 4/4 folds clean (8 units)
- bearings_pronostia: 4/4 folds clean (7 units)
- battery_aux: 5/5 folds clean (34 units)
- milling_aux: 4/4 folds clean (16 units)

Code-path checks (bank/fit from train split):
- `src/evaluation/eval_ad.py`: pattern `train\[.ctx.\]\[healthy\]` found 2 time(s)
- `scripts/ncmapss_eval.py`: pattern `src = pack\[bank_src\]` found 1 time(s)
- `scripts/audit2_smd.py`: pattern `train|fit` found 9 time(s)

Stored-run audit: the only run whose bank came from non-train windows
was data/audit2/ncmapss_ds02_006.json (validation bank); it was fixed in
scripts/ncmapss_eval.py and rerun (docs/SCOUT_REPORT.md Stage 1). All other
stored runs build the bank from train healthy windows.
