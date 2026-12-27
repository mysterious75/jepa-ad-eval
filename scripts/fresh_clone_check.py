"""One-command fresh-clone verification.

Clones the committed repository into a temporary directory, then runs:
  1. python -m pytest tests -q
  2. python scripts/generate_readme_table.py --check

Ignored raw data, weights, local score arrays, and paper_icphm/ are absent.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], cwd: Path, label: str) -> None:
    print(f"\n=== {label} ===", flush=True)
    print(" ".join(command), flush=True)
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n")
    if result.returncode != 0:
        raise SystemExit(f"{label} failed with exit code {result.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=str(ROOT))
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    with tempfile.TemporaryDirectory(prefix="jepa_fresh_clone_") as tmp_name:
        tmp = Path(tmp_name) / "repo"
        run(["git", "clone", "--quiet", str(repo), str(tmp)], cwd=repo, label="clone")
        run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=tmp, label="fresh-clone pytest")
        run([sys.executable, "scripts/generate_readme_table.py", "--check"], cwd=tmp,
            label="fresh-clone README generator check")
    print("\nFRESH CLONE CHECK PASSED")


if __name__ == "__main__":
    main()
