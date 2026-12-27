"""Regex secret/privacy/path scan of the working tree (redacted output).

No git history exists in this workspace; if one is later created, run the same
patterns over `git log -p`. Never print matched secret values.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv_release", ".venv_moment", ".pytest_cache", "TinyTeX", "__pycache__",
             "data", "research", "kaggle", ".git"}
EXT_OK = {".py", ".ps1", ".md", ".tex", ".bib", ".txt", ".json", ".cff", ".yaml", ".yml",
          ".gitignore", ".csv", ".sh", ".toml", ".cfg", ".ini"}
PATTERNS = {
    "kaggle_creds": re.compile(r'"username"\s*:\s*"[^"]+"|"key"\s*:\s*"[0-9a-f]{16,}"'),
    "api_key": re.compile(r'(?:sk-|ghp_|gho_|hf_|AKIA)[A-Za-z0-9_\-]{12,}'),
    "bearer": re.compile(r'Bearer\s+[A-Za-z0-9._\-]{20,}'),
    "email": re.compile(r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}'),
    "abs_path": re.compile(r'[A-Za-z]:\\jepa|\\Users\\admin|C:\\Users\\'),
    "token_assign": re.compile(r'(?i)(api[_-]?key|token|secret|password)\s*=\s*["\'][^"\']{8,}["\']'),
}


def main() -> None:
    findings = {}
    for p in ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts):
            continue
        if not p.is_file() or p.suffix.lower() not in EXT_OK:
            continue
        if p.name == "kaggle.json":
            findings.setdefault("kaggle.json (credential file present)", []).append(
                p.relative_to(ROOT).as_posix())
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:
            continue
        for name, pat in PATTERNS.items():
            for i, line in enumerate(text.splitlines(), 1):
                if pat.search(line):
                    findings.setdefault(name, []).append(f"{p.relative_to(ROOT).as_posix()}:{i}")
    for k, v in findings.items():
        print(k, len(v), "sample:", v[:4])
    if not findings:
        print("no findings")


if __name__ == "__main__":
    main()
