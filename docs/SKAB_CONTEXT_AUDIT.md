# SKAB context and label audit

Audit date: 2026-12-31. Scope: the local SKAB copy at revision
`b2c0d46c2971dcbfe71e26087b6d231998bb91c2`; this is a data/schema audit, not a
new anomaly-detection result. Source descriptions are in the [dataset README](https://github.com/waico/SKAB/blob/b2c0d46c2971dcbfe71e26087b6d231998bb91c2/data/README.md)
and [project README](https://github.com/waico/SKAB/blob/b2c0d46c2971dcbfe71e26087b6d231998bb91c2/README.md).

## What is available locally

| Group | Files | Label evidence |
|---|---:|---|
| `anomaly-free` | 1 | 9,405 rows; source describes a normal-mode run, but the file itself has no `anomaly` or `changepoint` labels. |
| `valve1` | 16 | Every run has binary `anomaly` and `changepoint` columns; each has one contiguous labelled anomaly interval. The source describes inlet-valve experiments. |
| `valve2` | 4 | Every run has both binary label columns and one contiguous labelled anomaly interval. The source describes outlet-valve experiments. |
| `other` | 14 | Every run has both binary label columns and one contiguous labelled anomaly interval; the source describes various testbed interventions. |

All inspected files have the eight sensor columns listed in the audit output.
The local scan found no non-finite sensor values, invalid timestamps or
backward timestamps in these 34 labelled runs. The separate normal-mode file
also had no non-finite sensor values or invalid/backward timestamps.
There are three timestamp gaps over two seconds across `valve1` and one across
`valve2`; the comparison must account for them instead of treating each pair
as equally spaced. The reference ends before every valve run, and the `valve1`
group ends before `valve2` begins.

**Reference/test overlap:** `other/5.csv` begins before the normal-reference
file ends. A timestamp-and-sensor comparison found **572 shared timestamps with
identical sensor rows**; none of those overlapping rows has an `anomaly=1`
label in that run. Even so, using the complete reference to fit or calibrate a
detector and then treating that entire run as an independent future test would
leak repeated data and use observations from within its test period. Do not
use that run under such a protocol. The local aggregate audit is recorded in
`reports/local/skab_context_audit/overlap.json`.

The data README lists valve filenames starting at `1`, while this local copy
uses `0` through `15` for `valve1` and `0` through `3` for `valve2`. Treat
individual file-number descriptions cautiously; do not silently map them onto
a different numbering convention.

## Does it label harmless operating-condition changes?

**Not established from the inspected files and documentation.** The files
contain `anomaly` and `changepoint`, but no explicit `mode`, `regime`,
`operating_condition`, `load_setting`, or `speed_setting` column was found by
the audit. Current, voltage, pressure and flow are measured sensor channels,
not independently verified normal-mode labels. A label-zero period or a
separate normal-mode file should not automatically be called a verified
harmless regime change. This is not proof that such information does not exist
elsewhere; it was not found in the inspected local release.

All runs come from the same lab testbed. Splitting files or intervention
groups may test within-testbed transfer, **not** generalization to unseen
physical machines. The project repository supplies a GPLv3 license; the
dataset's separate use and redistribution terms must be verified at the exact
source before sharing raw or derived data.

## Decision

- **Usable for a limited exploratory comparison:** different fixed/online
  scoring policies can be assessed on its labelled fault intervals, with
  reference/calibration chosen before test scoring, no test-label tuning, and
  `other/5.csv` excluded when using the full normal-mode reference.
- **Not established as a decisive test of harmless shift versus fault:** there
  is no validated paired harmless-condition-change label in the inspected
  release. Do not claim the central problem is solved based on SKAB alone.
- Labelled test intervals may be used for evaluation only. Any `unknown` output
  during a labelled fault must be reported, not discarded as a correct
  detection or used to artificially reduce the false-alert denominator.

## Reproduce the audit

```bash
python -m pytest tests/test_skab_context_audit.py -q
python scripts/audit_skab_context.py --output reports/local/skab_context_audit/new_audit.json
```

The audit only writes a local summary; it refuses to overwrite an existing
output. It does not export raw observations. The available local audit output
is `reports/local/skab_context_audit/overlap.json` and is intentionally ignored
by git.
