"""Live monitor plus start/stop/resume controls for the Delcey window trainer.

Progress lives on disk: each group saves wNNN.pt atomically after its fixed
validation and appends one validation.csv row. This process only supervises
compare.py; it never touches the GPU itself.
"""
import csv
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import psutil

for _stream in (sys.stdout, sys.stderr):
    try:
        if _stream is not None:
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

base = Path(__file__).resolve().parent
root = base / "DelceyFormal100"
tags = [f"{i}_p{p}_d{d}" for i in ("warm","scratch","noisy","lastlayer")
        for d in range(2) for p in range(2)]
WINDOWS = 88
TOTAL = len(tags) * WINDOWS
STOP_FILE = root / ".stop_requested"
STOP_EXIT = 75

lock = threading.RLock()
job = None
start = time.time()
initial = 0


def rows(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(line for line in f if line.endswith("\n")))


def completed_total():
    return sum(len(rows(root / name / "validation.csv")) for name in tags)


def running():
    """Return the live trainer process (compare.py), or None."""
    with lock:
        if job is None:
            return None
        try:
            if job.is_running() and job.status() != psutil.STATUS_ZOMBIE:
                return job
        except psutil.Error:
            pass
        return None


def find_running():
    """Find a compare.py already running for this directory (e.g. after a watcher restart)."""
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmd = proc.info.get("cmdline") or []
            if not any(Path(c).name.lower() == "compare.py" for c in cmd):
                continue
            if Path(proc.info.get("name") or "").stem.lower() not in ("python", "pythonw"):
                continue
            try:
                if Path(proc.cwd()).resolve() != base:
                    continue
            except (psutil.Error, OSError):
                continue
            return proc
        except (psutil.Error, OSError):
            continue
    return None


def trim_partials():
    """Drop rows of unfinished windows so CSVs match the last committed checkpoint."""
    import compare
    for name in tags:
        folder = root / name
        compare.recover(folder, compare.completed(folder))


def validation_rows(folder):
    val = rows(folder/"validation.csv")
    pressure = {r["window"]:r["p_ic"] for r in rows(folder/"pressure.csv")}
    for r in val:
        p = pressure.get(r["window"])
        r["p_ic"] = float(p) if p else None
        if p or "_p0_" in folder.name or r["window"]=="0":
            r["total"] = (float(r["pde"])+float(r["bc"])+10*float(r["uv_ic"])
                          + (10*float(p or 0) if "_p1_" in folder.name else 0)
                          + (float(r["hidden"]) if folder.name.endswith("d1") else 0))
    return val


def snapshot(tag):
    cases = {}
    active = None
    count = 0
    for name in tags:
        folder = root / name
        val = validation_rows(folder)
        steps = rows(folder / "steps.csv")
        latest = steps[-1] if steps else {}
        cases[name] = dict(n=len(val), last=latest, metrics=val[-1] if val else {})
        count += len(val)
        if steps and len(val) < WINDOWS and (active is None or (folder / "steps.csv").stat().st_mtime > (root / active / "steps.csv").stat().st_mtime):
            active = name
            count += int(latest["step"]) / 10000 if int(latest["window"]) == len(val) else 0
    tag = tag if tag in tags else active or next((t for t in reversed(tags) if cases[t]["n"]), tags[0])
    folder = root / tag
    steps = rows(folder / "steps.csv")
    for r in steps:
        r["total"] = float(r["pde"])+float(r["bc"])+10*float(r["ic"])+(float(r["hidden"]) if tag.endswith("d1") else 0)
    age = time.time() - (root / active / "steps.csv").stat().st_mtime if active else 0
    with lock:
        proc = running()
        pid = proc.pid if proc else None
        elapsed = time.time() - start if proc else 0.0
        init = initial
    completed = sum(case["n"] for case in cases.values())
    stop_requested = STOP_FILE.exists()
    if proc is not None:
        if stop_requested:
            status = "正在停止 · 当前窗口保存后停止"
        elif age > 120:
            status = "更新超时"
        else:
            status = "训练中"
    elif completed >= TOTAL:
        status = "已完成"
    elif stop_requested:
        status = "已停止"
    elif (root / "train.log").exists():
        status = "异常退出"
    else:
        status = "未运行"
    error = (root / "train.log").read_text(errors="replace")[-650:] if status == "异常退出" else ""
    return dict(initial=init, cases=cases, active=active, tag=tag, count=count, elapsed=elapsed,
                status=status, pid=pid, age=age, validation=validation_rows(folder),
                trace=[s for s in steps if s["window"] == steps[-1]["window"]] if steps else [],
                error=error, running=proc is not None, stop_requested=stop_requested,
                completed=completed, total=TOTAL, windows_per_group=WINDOWS)


def launch():
    """Start (or resume) compare.py. Existing trailing partial rows are trimmed first."""
    global job, start, initial
    with lock:
        if running() is not None:
            return False, "计算正在运行，无需重复启动"
        trim_partials()
        STOP_FILE.unlink(missing_ok=True)
        initial = completed_total()
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        with (root / "train.log").open("ab") as log:
            proc = psutil.Popen([sys.executable, "compare.py"], cwd=base,
                                stdout=log, stderr=subprocess.STDOUT, **kwargs)
        job = proc
        start = proc.create_time()
        return True, f"已启动计算（PID {proc.pid}），将跳过已保存的完整窗口"


def request_stop(force=False):
    global job
    with lock:
        proc = running()
        if proc is None:
            proc = find_running()
            if proc is not None:
                job = proc
        if proc is None:
            return False, "当前没有正在运行的计算"
        STOP_FILE.touch()
        if not force:
            return True, "已请求停止：当前窗口训练并保存完成后停止，不会丢失该窗进度"
        # Freeze the supervisor first so it cannot spawn another worker.
        try:
            proc.suspend()
        except psutil.Error:
            pass
        procs = {}
        try:
            for child in proc.children(recursive=True):
                procs[child.pid] = child
        except psutil.Error:
            pass
        for other in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmd = other.info.get("cmdline") or []
                if any(Path(c).name.lower() == "delcey_windows.py" for c in cmd) and Path(other.cwd()).resolve() == base:
                    procs[other.pid] = other
            except (psutil.Error, OSError):
                continue
        workers = [p for p in procs.values() if p.pid != proc.pid]
        for child in workers:
            try:
                child.terminate()
            except psutil.Error:
                pass
        _, alive = psutil.wait_procs(workers, timeout=10)
        for child in alive:
            try:
                child.kill()
            except psutil.Error:
                pass
        if alive:
            psutil.wait_procs(alive, timeout=5)
        try:
            proc.terminate()
        except psutil.Error:
            pass
        _, alive = psutil.wait_procs([proc], timeout=10)
        for child in alive:
            try:
                child.kill()
            except psutil.Error:
                pass
        if alive:
            psutil.wait_procs(alive, timeout=5)
        try:
            trim_partials()
        except Exception as exc:  # keep the stop itself successful; resume retries recovery
            print(f"[watch] trim after force stop failed: {exc}", flush=True)
        job = None
        return True, "已立即停止：当前未完成窗口已丢弃，续算时从最后完整检查点重算该窗"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, data, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json")

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/":
            data = (base / "delcey_watch.html").read_bytes()
            self._send(200, data, "text/html")
        elif url.path == "/state":
            query = parse_qs(url.query).get("tag", [url.query or "auto"])[0]
            self._json(snapshot(query))
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlsplit(self.path)
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc not in ("127.0.0.1:18769", "localhost:18769"):
            return self._json({"ok": False, "message": "拒绝跨站请求"}, 403)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(min(length, 4096))
            if url.path == "/api/start":
                with lock:
                    if running() is not None:
                        ok, msg = False, "计算正在运行"
                    elif completed_total() > 0:
                        ok, msg = False, "已有保存的进度，请使用「断点续算」"
                    else:
                        ok, msg = launch()
            elif url.path == "/api/resume":
                with lock:
                    if running() is not None:
                        ok, msg = False, "计算正在运行"
                    elif completed_total() == 0:
                        ok, msg = False, "没有可续算的检查点，请使用「启动计算」"
                    else:
                        ok, msg = launch()
            elif url.path == "/api/stop":
                ok, msg = request_stop(False)
            elif url.path == "/api/force_stop":
                ok, msg = request_stop(True)
            else:
                return self.send_error(404)
            self._json({"ok": ok, "message": msg}, 200 if ok else 409)
        except Exception as exc:
            self._json({"ok": False, "message": f"{type(exc).__name__}: {exc}"}, 500)


def attach_or_start():
    global job, start, initial
    with lock:
        proc = find_running()
        if proc is not None:
            job = proc
            start = proc.create_time()
            initial = completed_total()
            print(f"[watch] attached pid={proc.pid} completed={initial}/{TOTAL}", flush=True)
            return
        initial = completed_total()
        if STOP_FILE.exists() or initial >= TOTAL:
            job = None
            print(f"[watch] idle completed={initial}/{TOTAL} stop_requested={STOP_FILE.exists()}", flush=True)
            return
        ok, msg = launch()
        print(f"[watch] {msg}", flush=True)


if __name__ == "__main__":
    root.mkdir(exist_ok=True)
    ThreadingHTTPServer.allow_reuse_address = False
    server = ThreadingHTTPServer(("127.0.0.1", 18769), Handler)
    attach_or_start()
    server.serve_forever()
