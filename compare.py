"""Finish the current 30-window round, then complete one case at a time."""
import csv
import subprocess
import sys
from pathlib import Path
from delcey_watch import tags, rows, root

STOP_FILE = root / ".stop_requested"
STOP_EXIT = 75
LAST_WINDOWS = 88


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
        if not records:
            continue
        keep = [r for r in records if int(r["window"]) < n]
        if n == 0:
            keep = []
        elif not keep or int(keep[-1]["window"]) != n-1:
            raise ValueError(path)
        if len(keep) == len(records):
            continue
        tmp = path.with_suffix(".tmp")
        with tmp.open("w",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(keep)
        tmp.replace(path)


if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--wait":
        import psutil
        worker=psutil.Process(int(sys.argv[2]))
        if "delcey_windows.py" not in worker.cmdline():
            raise ValueError("Expected trainer")
        worker.wait()
    for tag in tags:
        recover(root/tag,completed(root/tag))
    if STOP_FILE.exists():
        print("[stop] requested before starting; sleeping at checkpoint", flush=True)
        sys.exit(0)
    # The 30-window milestone is skipped automatically on later resumes.
    for target in (30, LAST_WINDOWS):
        print(f"[schedule] target={target} depth_first={target == LAST_WINDOWS}", flush=True)
        for tag in tags:
            if STOP_FILE.exists():
                print(f"[stop] requested; paused before {tag} target={target}", flush=True)
                sys.exit(0)
            n = completed(root/tag)
            if n >= target:
                continue
            init,p,d = tag.split("_")
            mode = {"p0d0":"velocity","p1d0":"pressure","p0d1":"div","p1d1":"both"}[p+d]
            proc = subprocess.run([sys.executable,"delcey_windows.py","--root",str(root),
                                   "--init",init,"--mode",mode,"--resume",str(n),
                                   "--windows",str(target)],cwd=root.parent)
            if STOP_FILE.exists() and proc.returncode in (0, STOP_EXIT):
                print(f"[stop] paused after {tag} at window {completed(root/tag)}", flush=True)
                sys.exit(0)
            if proc.returncode != 0:
                raise subprocess.CalledProcessError(proc.returncode, proc.args)
            if completed(root/tag) != target:
                raise RuntimeError(tag)
    print("[done] all groups complete", flush=True)
