"""Append a stage timing line to docs/internal/TIMELOG.md (UTC start/end, stage, note)."""
import io
import sys
from datetime import datetime, timezone

from pathlib import Path

path = str(Path(__file__).resolve().parents[1] / "docs" / "internal" / "TIMELOG.md")
args = sys.argv[1:]
if len(args) >= 3:
    start, end, stage = args[0], args[1], args[2]
    note = " ".join(args[3:])
    line = f"{start} -> {end} UTC | {stage} | {note}\n"
elif len(args) == 1:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    line = f"MARK {now} | {args[0]}\n"
else:
    raise SystemExit("usage: timelog.py <start> <end> <stage> <note> | timelog.py <mark>")
io.open(path, "a", encoding="utf-8").write(line)
print(line, end="")
