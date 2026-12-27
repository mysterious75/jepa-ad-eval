# Private-worktree checks; requires data and result artifacts absent from the
# public code-only archive. Not a complete from-scratch table reproduction.
# Run from repo root. Training commands below need separately obtained data.
param(
    [switch]$VerifyOnly,
    [switch]$SmokeOnly
)

if ($SmokeOnly) {
    python scripts/check_headline_numbers.py
    if (-not $?) { exit 1 }
    python scripts/verify_all.py
    if (-not $?) { exit 1 }
    python scripts/audit_numbers.py
    if (-not $?) { exit 1 }
    python scripts/release_independent_check.py
    if (-not $?) { exit 1 }
    python scripts/release_number_trace.py # numerical candidates, not verified claims
    if (-not $?) { exit 1 }
    python -m pytest tests -q
    exit $LASTEXITCODE
}

# 1. README <-> artifacts consistency (fails on drift)
python scripts/verify_all.py
if (-not $?) { exit 1 }
if ($VerifyOnly) { exit 0 }

# 2. Night-3 pre-registered epoch sweep (FD002/FD004, 5 seeds, ~30h CPU)
# python scripts/night3_sweep.py --datasets fd002 fd004 --tag _full
# python scripts/night3_analyze.py fd002 fd004

# 3. Night-4 fairness screen + confirmation (FD002/FD004)
# python scripts/night4_screen.py fd002 fd004
# python scripts/night4_confirm.py fd002 fd004

# 4. Night-5 fairness closure (same bank/k grid for every method, ~1h)
# python scripts/night5_fairness.py fd002 fd004 fd001

# 5. Mechanism trace (FD004 20 epochs ~1.5-2.5h; EMA variant on FD002)
# python scripts/night5_trace.py --dataset fd004 --epochs 20 --every 2 --tag base
# python scripts/night5_trace.py --dataset fd002 --epochs 15 --every 3 --ema 0.9 --tag ema09

# 6. TSB-AD second domain (train + fairness-style eval)
# python scripts/night3_sweep.py --datasets tsbad --seeds 42 --grid 5 10 20 30 --tag _night5b

# 7. Figures and the packaged detector demo
python scripts/night5_figures.py
python scripts/night5_detector_demo.py

# 8. Tests
python -m pytest tests -q

# Night 7: replication on fresh folds (frozen config; FD002 5 folds ~5h, FD004 2 folds ~4h)
python scripts/replication.py fd002 5
python scripts/replication.py fd004 2

# Night 8: physics-informed baselines (training-free) on the fresh folds
python scripts/physics_run_all.py
python scripts/physics_pool.py fd002
python scripts/physics_pool.py fd004
python scripts/second_domain.py skab msl smap
