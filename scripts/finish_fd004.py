"""Wait for a running replication job, then finish FD004 folds and re-pool.

Runs after `replication_extend.py fd004 3 4` exits:
 1. replication_extend.py fd004 2    (fold 2 was never run; 5-fold pool)
 2. physics_screen.py fd004 4        (fold 4 data now exists)
 3. physics_pool.py fd004            (physics vs JEPA over all folds)
Usage: python scripts/finish_fd004.py <pid-to-wait-for>
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True)
    return str(pid) in out.stdout


def main(pid: int) -> None:
    log = ROOT / "logs" / "finish_fd004.out"
    with open(log, "a", encoding="utf-8") as fh:
        while alive(pid):
            time.sleep(120)
        fh.write("parent replication job exited; running fold 2\n")
        fh.flush()
        subprocess.run([sys.executable, "scripts/replication_extend.py", "fd004", "2"],
                       cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        fh.write("fold 2 done; physics screen fold 4\n")
        fh.flush()
        subprocess.run([sys.executable, "scripts/physics_screen.py", "fd004", "4"],
                       cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        fh.write("screen done; re-pooling physics\n")
        fh.flush()
        subprocess.run([sys.executable, "scripts/physics_pool.py", "fd004"],
                       cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        fh.write("all done\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
