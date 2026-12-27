"""Run audit2_infofair on all folds: fd002 1-4, fd004 0-4 (fd002 0 already done)."""
import subprocess
import sys

for ds, folds in (("fd002", [1, 2, 3, 4]), ("fd004", [0, 1, 2, 3, 4])):
    for f in folds:
        subprocess.run([sys.executable, "scripts/audit2_infofair.py", ds, str(f)],
                       cwd=r"D:/jepa", check=True)
