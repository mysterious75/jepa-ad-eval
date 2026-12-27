"""Run the full physics screen on every fold that has processed data."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.physics_screen import run  # noqa: E402
from src.physics_features import METHODS  # noqa: E402

for ds in ("fd002", "fd004"):
    for f in range(5):
        if (ROOT / "data" / f"processed_{ds}_rep{f}" / "test.npz").exists():
            run(ds, f, list(METHODS))
        else:
            print(f"[{ds} f{f}] no processed data yet - skipped", flush=True)
