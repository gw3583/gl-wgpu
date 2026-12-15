#!/usr/bin/env python3
"""Compare WebRender frame timings in Firefox on gl-wgpu and on native GL.

Each run starts Firefox with a fresh profile, loads one page, scrolls it down
and back up by a fixed amount per frame, and collects the per-frame counters
WebRender writes when WR_PROFILER_LOG is set.

    firefox_bench.py run --firefox <objdir>/dist/bin/firefox --label base
    firefox_bench.py report runs/firefox/base
"""

import argparse
import csv
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "firefox"

PAGES = {
    "wikipedia": "https://en.wikipedia.org/wiki/Firefox",
    "github": "https://github.com/gfx-rs/wgpu",
    "news": "https://www.bbc.com/news",
    "animation": "https://webkit.org/blog-files/3d-transforms/poster-circle.html",
}

BACKENDS = {
    "native": {"gfx.webrender.gl-wgpu.enabled": False},
    "gl-wgpu": {"gfx.webrender.gl-wgpu.enabled": True},
}

COMMON_PREFS = {
    "widget.dmabuf.enabled": False,
    "gfx.webrender.compositor": False,
    "gfx.webrender.layer-compositor": False,
    "gfx.webrender.debug.gpu-time-queries": True,
    "browser.shell.checkDefaultBrowser": False,
    "browser.aboutwelcome.enabled": False,
    "browser.startup.homepage_override.mstone": "ignore",
    "datareporting.policy.dataSubmissionEnabled": False,
    "general.smoothScroll": False,
}

SCROLL = """
const [step, frames, resolve] = [arguments[0], arguments[1], arguments[2]];
let n = 0;
function tick() {
  const dir = n < frames ? 1 : -1;
  window.scrollBy(0, dir * step);
  n += 1;
  if (n < 2 * frames) {
    requestAnimationFrame(tick);
  } else {
    resolve(document.documentElement.scrollHeight);
  }
}
requestAnimationFrame(tick);
"""

IDLE = """
const [frames, resolve] = [arguments[0], arguments[1]];
let n = 0;
function tick() {
  n += 1;
  if (n < frames) {
    requestAnimationFrame(tick);
  } else {
    resolve(n);
  }
}
requestAnimationFrame(tick);
"""

COLUMNS = [
    ("Renderer ms", "renderer"),
    ("GPU ms", "gpu"),
    ("Frame building ms", "frame build"),
    ("Frame CPU total ms", "cpu total"),
    ("Draw calls ", "draw calls"),
]


SWAP_COLUMNS = ["render wall", "render cpu", "swap wall", "swap cpu"]


class Marionette:
    def __init__(self, port):
        deadline = time.time() + 60
        while True:
            try:
                self.sock = socket.create_connection(("127.0.0.1", port))
                break
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(0.1)
        self.id = 0
        self.read()

    def read(self):
        buf = b""
        while b":" not in buf:
            buf += self.sock.recv(1)
        size, rest = buf.split(b":", 1)
        size = int(size)
        while len(rest) < size:
            rest += self.sock.recv(size - len(rest))
        return json.loads(rest)

    def cmd(self, name, params=None):
        self.id += 1
        data = json.dumps([0, self.id, name, params or {}]).encode()
        self.sock.sendall(str(len(data)).encode() + b":" + data)
        reply = self.read()
        if reply[2]:
            raise RuntimeError(f"{name}: {reply[2]}")
        return reply[3]


def pref_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return json.dumps(value)


def frame_logs(out, prefix="wr"):
    return sorted(out.glob(f"{prefix}.*.csv"), key=lambda p: p.stat().st_size, reverse=True)


def process_cpu_ms(pid):
    fields = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) * 1000.0 / os.sysconf("SC_CLK_TCK")


def data_rows(path):
    with open(path, newline="") as f:
        return max(0, sum(1 for _ in f) - 1)


def run_one(args, backend, page, out):
    out.mkdir(parents=True, exist_ok=True)
    profile = out / "profile"
    profile.mkdir()
    prefs = dict(COMMON_PREFS)
    prefs.update(BACKENDS[backend])
    prefs["marionette.port"] = args.port
    if args.no_gpu_queries:
        prefs["gfx.webrender.debug.gpu-time-queries"] = False
    with open(profile / "user.js", "w") as f:
        for name, value in prefs.items():
            f.write(f'user_pref("{name}", {pref_value(value)});\n')

    env = dict(os.environ)
    env.update(
        MOZ_CRASHREPORTER_DISABLE="1",
        MOZ_LOG="RenderThread:5",
        GL_WGPU_LOG_ERRORS="1",
        WR_PROFILER_LOG=str(out / "wr"),
        MOZ_WR_SWAP_LOG=str(out / "swap"),
    )
    if args.present_mode:
        env["GL_WGPU_PRESENT_MODE"] = args.present_mode

    marks = {}
    with open(out / "firefox.log", "w") as log:
        start = time.time()
        proc = subprocess.Popen(
            [args.firefox, "-no-remote", "-marionette", "-profile", str(profile)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        try:
            while not any(data_rows(p) for p in frame_logs(out)):
                if time.time() - start > 60:
                    raise RuntimeError("no frame was rendered in 60 s")
                time.sleep(0.005)
            marks["first_frame_s"] = time.time() - start

            m = Marionette(args.port)
            m.cmd("WebDriver:NewSession", {"capabilities": {}})
            m.cmd("WebDriver:SetTimeouts", {"script": 120000, "pageLoad": 60000})
            m.cmd("WebDriver:SetWindowRect", {"width": args.width, "height": args.height})
            try:
                m.cmd("WebDriver:Navigate", {"url": PAGES[page]})
            except RuntimeError as e:
                marks["navigate_error"] = str(e)
            time.sleep(args.settle)

            log_path = frame_logs(out)[0]
            marks["log"] = log_path.name
            swap_path = frame_logs(out, "swap")[0]
            marks["swap_log"] = swap_path.name
            marks["scroll_begin"] = data_rows(log_path)
            marks["swap_begin"] = data_rows(swap_path)
            cpu_begin = process_cpu_ms(proc.pid)
            if page == "animation":
                m.cmd("WebDriver:ExecuteAsyncScript", {"script": IDLE, "args": [2 * args.frames]})
            else:
                marks["scroll_height"] = m.cmd(
                    "WebDriver:ExecuteAsyncScript",
                    {"script": SCROLL, "args": [args.step, args.frames]},
                )["value"]
            marks["scroll_end"] = data_rows(log_path)
            marks["swap_end"] = data_rows(swap_path)
            marks["process_cpu_ms"] = process_cpu_ms(proc.pid) - cpu_begin
            m.cmd("Marionette:Quit", {"flags": ["eAttemptQuit"]})
            marks["exit_status"] = proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    with open(out / "marks.json", "w") as f:
        json.dump(marks, f, indent=1)
    subprocess.run(["rm", "-rf", str(profile)], check=False)
    return marks


def cmd_run(args):
    base = RUNS / args.label
    if base.exists():
        sys.exit(f"{base} exists; choose another label")
    for rep in range(args.repeat):
        for page in args.pages:
            for backend in args.backends:
                out = base / f"{page}.{backend}.{rep}"
                try:
                    marks = run_one(args, backend, page, out)
                    frames = marks["scroll_end"] - marks["scroll_begin"]
                    print(f"{out.name}: {frames} frames, first frame {marks['first_frame_s']:.2f} s", flush=True)
                except Exception as e:
                    print(f"{out.name}: FAILED {e}", flush=True)
    cmd_report(argparse.Namespace(dir=str(base)))


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def load(out):
    marks = json.load(open(out / "marks.json"))
    with open(out / marks["log"], newline="") as f:
        rows = list(csv.reader(f))
    header, rows = rows[0], rows[1:]
    rows = rows[marks["scroll_begin"] : marks["scroll_end"]]
    series = {}
    for name, short in COLUMNS:
        idx = header.index(name)
        series[short] = [float(r[idx]) for r in rows if idx < len(r) and r[idx]]
    idx = header.index("Time ms")
    times = [float(r[idx]) for r in rows]
    series["interval"] = [b - a for a, b in zip(times, times[1:])]
    with open(out / marks["swap_log"], newline="") as f:
        rows = list(csv.reader(f))[1:][marks["swap_begin"] : marks["swap_end"]]
    for idx, short in enumerate(SWAP_COLUMNS):
        series[short] = [float(r[idx]) for r in rows if len(r) == len(SWAP_COLUMNS)]
    return marks, series


def cmd_report(args):
    base = Path(args.dir)
    groups = {}
    for out in sorted(base.iterdir()):
        if not (out / "marks.json").exists():
            continue
        page, backend, _ = out.name.split(".")
        marks, series = load(out)
        g = groups.setdefault((page, backend), {"first": [], "frames": [], "cpu": [], "series": {}})
        g["cpu"].append(marks["process_cpu_ms"] / max(1, marks["scroll_end"] - marks["scroll_begin"]))
        g["first"].append(marks["first_frame_s"])
        g["frames"].append(marks["scroll_end"] - marks["scroll_begin"])
        for key, values in series.items():
            g["series"].setdefault(key, []).extend(values)
    keys = [short for _, short in COLUMNS] + ["interval"] + SWAP_COLUMNS
    print("page\tbackend\truns\tframes\tfirst frame s\tprocess cpu ms/frame\t" + "\t".join(f"{k} p50\t{k} p95" for k in keys))
    for (page, backend), g in sorted(groups.items()):
        cells = [page, backend, str(len(g["first"])), str(sum(g["frames"])), f"{statistics.median(g['first']):.2f}", f"{statistics.median(g['cpu']):.2f}"]
        for key in keys:
            values = g["series"].get(key, [])
            if values:
                cells += [f"{statistics.median(values):.2f}", f"{percentile(values, 0.95):.2f}"]
            else:
                cells += ["-", "-"]
        print("\t".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--firefox", required=True)
    run.add_argument("--label", required=True)
    run.add_argument("--pages", nargs="+", default=list(PAGES), choices=list(PAGES))
    run.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=list(BACKENDS))
    run.add_argument("--repeat", type=int, default=3)
    run.add_argument("--frames", type=int, default=300)
    run.add_argument("--step", type=int, default=20)
    run.add_argument("--settle", type=float, default=6.0)
    run.add_argument("--width", type=int, default=1600)
    run.add_argument("--height", type=int, default=1000)
    run.add_argument("--port", type=int, default=2829)
    run.add_argument("--present-mode", choices=["fifo", "mailbox", "immediate"])
    run.add_argument("--no-gpu-queries", action="store_true")
    run.set_defaults(func=cmd_run)
    report = sub.add_parser("report")
    report.add_argument("dir")
    report.set_defaults(func=cmd_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
