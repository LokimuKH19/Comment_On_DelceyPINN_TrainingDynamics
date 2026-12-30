import csv
import json
import subprocess
import sys
import time
import psutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

base = Path(__file__).resolve().parent
root = base / "DelceyFormal100"
tags = [f"{i}_p{p}_d{d}" for i in ("warm","scratch","noisy","lastlayer")
        for d in range(2) for p in range(2)]


def rows(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(line for line in f if line.endswith("\n")))


def snapshot(tag):
    cases = {}
    active = None
    count = 0
    for name in tags:
        folder = root / name
        val = rows(folder / "validation.csv")
        steps = rows(folder / "steps.csv")
        latest = steps[-1] if steps else {}
        cases[name] = dict(n=len(val), last=latest, metrics=val[-1] if val else {})
        count += len(val)
        if steps and len(val) < 100 and (active is None or (folder/"steps.csv").stat().st_mtime > (root/active/"steps.csv").stat().st_mtime):
            active = name
            count += int(latest["step"])/10000 if int(latest["window"]) == len(val) else 0
    tag = tag if tag in tags else active or next((t for t in reversed(tags) if cases[t]["n"]),tags[0])
    folder = root / tag
    steps = rows(folder / "steps.csv")
    age = time.time() - (root / active / "steps.csv").stat().st_mtime if active else 0
    code = None if job.is_running() else int(count != 1600)
    status = "已完成" if code == 0 and count == 1600 else "异常退出" if code is not None else "更新超时" if age > 120 else "训练中"
    return dict(initial=initial,cases=cases,active=active,tag=tag,count=count,elapsed=time.time()-start,
                status=status,pid=job.pid,age=age,validation=rows(folder / "validation.csv"),
                trace=[s for s in steps if s["window"]==steps[-1]["window"]],
                error=(root/"train.log").read_text(errors="replace")[-650:] if code else "")


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        if self.path == "/":
            data = (base/"delcey_watch.html").read_bytes()
            mime = "text/html"
        elif self.path.startswith("/state?"):
            data = json.dumps(snapshot(self.path.partition("?")[2])).encode()
            mime = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer.allow_reuse_address = False
    server = ThreadingHTTPServer(("127.0.0.1",18769),Handler)
    root.mkdir(exist_ok=True)
    initial = sum(len(rows(root/t/"validation.csv")) for t in tags)
    if len(sys.argv) == 2:
        job = psutil.Process(int(sys.argv[1]))
        if not {"delcey_windows.py","compare.py"}.intersection(job.cmdline()):
            raise ValueError("Expected Delcey trainer")
    else:
        with (root/"train.log").open("ab") as log:
            job = psutil.Popen([sys.executable,"compare.py"],
                               cwd=base,stdout=log,stderr=subprocess.STDOUT)
    start = job.create_time()
    server.serve_forever()
