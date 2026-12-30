"""Run matched time horizons. Only validated windows are committed."""
import csv
import subprocess
import sys
from pathlib import Path
from delcey_watch import tags, rows, root


def completed(folder):
    n = len(rows(folder/"validation.csv"))
    if n and not (folder/f"w{n-1:03}.pt").exists():
        raise FileNotFoundError(folder)
    return n


def recover(folder, n):
    for name in ("history.csv", "steps.csv", "validation.csv"):
        path = folder/name
        if not path.exists():
            continue
        records = rows(path)
        if not n or not records:
            continue
        keep = [r for r in records if int(r["window"]) < n]
        if int(keep[-1]["window"]) != n-1:
            raise ValueError(path)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(keep[0]))
            writer.writeheader()
            writer.writerows(keep)
        tmp.replace(path)


if __name__ == "__main__":
    for tag in tags:
        recover(root/tag,completed(root/tag))
    for target in range(10,101,10):
        for tag in tags:
            n = completed(root/tag)
            if n >= target:
                continue
            init,p,d = tag.split("_")
            mode = {"p0d0":"velocity","p1d0":"pressure","p0d1":"div","p1d1":"both"}[p+d]
            subprocess.run([sys.executable,"delcey_windows.py","--root",str(root),
                            "--init",init,"--mode",mode,"--resume",str(n),
                            "--windows",str(target)],check=True,cwd=root.parent)
            if completed(root/tag) != target:
                raise RuntimeError(tag)

