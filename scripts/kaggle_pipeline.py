"""Push a Kaggle kernel, poll it, download its output (V8 Stage 3b).

Usage: python scripts/kaggle_pipeline.py kaggle/xjtu_features [--wait 600]
Requires: kaggle CLI configured (~/.kaggle/kaggle.json); the account must have
accepted the kernel rules on kaggle.com once.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args, timeout=120):
    p = subprocess.run(list(args), cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    print("$", " ".join(args))
    print((p.stdout or "").strip()[-2000:])
    if p.returncode != 0:
        print((p.stderr or "").strip()[-2000:])
    return p.returncode


def main():
    folder = Path(sys.argv[1])
    wait = int(sys.argv[sys.argv.index("--wait") + 1]) if "--wait" in sys.argv else 600
    if run("kaggle", "kernels", "push", "-p", str(folder)) != 0:
        raise SystemExit("push failed (see output)")
    kern = f"{__import__('json').load(open(folder / 'kernel-metadata.json'))['id']}"
    t0 = time.time()
    while time.time() - t0 < wait:
        p = subprocess.run(["kaggle", "kernels", "status", kern], capture_output=True, text=True)
        st = (p.stdout or "").strip()
        print(st[-300:])
        if "complete" in st.lower():
            break
        if "error" in st.lower() or "failed" in st.lower():
            raise SystemExit("kernel failed")
        time.sleep(60)
    run("kaggle", "kernels", "output", kern, "-p", str(ROOT / "data" / "external" / "kaggle_out"))


if __name__ == "__main__":
    main()
