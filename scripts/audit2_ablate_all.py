"""Run audit2_ablate on the remaining folds."""
import subprocess
import sys

for ds, folds in (("fd002", [1, 2, 3, 4]), ("fd004", [0, 1, 2, 3, 4])):
    for f in folds:
        subprocess.run([sys.executable, "scripts/audit2_ablate.py", ds, str(f)],
                       cwd=r"D:/jepa", check=True)
