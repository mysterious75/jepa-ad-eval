"""Load configs/frozen_v6.yaml and verify its sha256 against the pinned value."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FROZEN_PATH = ROOT / "configs" / "frozen_v6.yaml"
# Pinned checksum of the canonical JSON of the "frozen" block (set after the file was written).
PINNED_SHA256 = "817a3513b0b2c9a4d8a5c2a93064f188e5bc0aaceaa06a42a4fabe211243ceb3"


def canonical_sha256(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def load_frozen() -> dict:
    cfg = yaml.safe_load(FROZEN_PATH.read_text(encoding="utf-8"))["frozen"]
    digest = canonical_sha256(cfg)
    if PINNED_SHA256 != "PLACEHOLDER" and digest != PINNED_SHA256:
        raise SystemExit(f"frozen config changed: {digest} != {PINNED_SHA256}")
    return cfg


if __name__ == "__main__":
    print(canonical_sha256(load_frozen()))
