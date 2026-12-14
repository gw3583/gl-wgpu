#!/usr/bin/env python3
"""Runs wrench reftests through gl-wgpu, one wrench process per directory.

A directory whose process aborts (a WebRender assertion or a gl-wgpu panic)
is re-run one test at a time, so one crash costs one test. Results go to
runs/wrench/<label>/ (summary.txt, results.tsv, logs/).

  scripts/wrench_reftest.py build --firefox PATH
  scripts/wrench_reftest.py run --firefox PATH --label NAME [--adapter cpu|gpu] [--native-es3] [PREFIX...]
  scripts/wrench_reftest.py compare RUN_A RUN_B

PATH is a Firefox checkout (or set GL_WGPU_FIREFOX). `build` applies
patches/wrench-gl-wgpu.patch to its gfx/wr/wrench, pointing the new
dependency at this repository, updates a few entries of gfx/wr/Cargo.lock
that are older than wgpu accepts, and builds wrench into target/wrench here.
Wrench is run like the CI headless configuration (`--no-scissor --headless`,
1920x1080, scale 1.0).
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "wrench"
TARGET = ROOT / "target" / "wrench"
DEFAULT_BIN = TARGET / "release" / "wrench"
PATCH = ROOT / "patches" / "wrench-gl-wgpu.patch"
PATCH_DEP_PATH = "../../gl-wgpu/gleam"
LOCK_UPDATES = ["cfg_aliases", "scopeguard", "wasm-bindgen", "wasm-bindgen-futures", "js-sys", "web-sys"]
WRENCH_DIR = None


def set_firefox(path):
    global WRENCH_DIR
    path = path or os.environ.get("GL_WGPU_FIREFOX")
    if not path:
        sys.exit("give --firefox PATH or set GL_WGPU_FIREFOX to a Firefox checkout")
    WRENCH_DIR = Path(path).resolve() / "gfx/wr/wrench"
    if not (WRENCH_DIR / "Cargo.toml").exists():
        sys.exit(f"{WRENCH_DIR} is not a wrench source directory")


def cmd_build(args):
    firefox = WRENCH_DIR.parents[2]
    patch = PATCH.read_text()
    assert PATCH_DEP_PATH in patch
    patch = patch.replace(PATCH_DEP_PATH, str(ROOT / "gleam"))

    def apply(*flags):
        return subprocess.run(["git", "apply", *flags, "-"], cwd=firefox, input=patch, text=True,
                              stderr=subprocess.DEVNULL).returncode == 0

    if "gl-wgpu-gleam" in (WRENCH_DIR / "Cargo.toml").read_text():
        print("wrench already has the gl-wgpu hook")
    elif apply("--check"):
        apply()
        print(f"applied {PATCH.name} to {firefox}")
        # gfx/wr/Cargo.lock pins older versions of these than wgpu accepts.
        subprocess.run(["cargo", "update", *(f"-p{p}" for p in LOCK_UPDATES)], cwd=WRENCH_DIR)
    else:
        sys.exit(f"{PATCH.name} does not apply to {firefox}")
    env = dict(os.environ, CARGO_TARGET_DIR=str(TARGET))
    sys.exit(subprocess.run(["cargo", "build", "--release", "--features", "gl-wgpu"],
                            cwd=WRENCH_DIR, env=env).returncode)

TEST_PREFIX = "REFTEST reftests/"
FAIL_PREFIX = "REFTEST TEST-UNEXPECTED-FAIL | "


def list_dirs(prefixes):
    """Directories included by reftests/reftest.list, in order."""
    dirs = []
    for line in open(WRENCH_DIR / "reftests/reftest.list"):
        toks = line.split("#")[0].split()
        if len(toks) == 2 and toks[0] == "include":
            d = "reftests/" + str(Path(toks[1]).parent)
            if not prefixes or any(d.startswith(p) or p.startswith(d) for p in prefixes):
                dirs.append(d)
    return dirs


def crashed(code):
    return code == "timeout" or code < 0


def run_wrench(binary, env, prefix, log_path, timeout):
    if env.get("WRENCH_NATIVE_ES3"):
        cmd = [str(binary), "--no-scissor", "--renderer", "es3", "reftest", prefix]
    else:
        cmd = [str(binary), "--no-scissor", "--headless", "--gl-wgpu", "reftest", prefix]
    start = time.time()
    with open(log_path, "w") as log:
        try:
            p = subprocess.run(cmd, cwd=WRENCH_DIR, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            code = p.returncode
            if code < 0:
                with open(log_path, errors="replace") as f:
                    if any(l.startswith("REFTEST INFO |") for l in f):
                        code = 0
        except subprocess.TimeoutExpired:
            code = "timeout"
    return code, time.time() - start


def parse_log(log_path, crashed_run):
    """{test: (status, detail)} for the tests a wrench log started.

    Wrench prints `REFTEST <test> == <ref>` when a test starts and only
    reports failures; the last started test of a crashed run crashed.
    """
    started, failed = [], {}
    with open(log_path, errors="replace") as f:
        for line in f:
            if line.startswith(FAIL_PREFIX):
                parts = line[len(FAIL_PREFIX):].rstrip("\n").split(" | ")
                failed[parts[0].strip()] = " | ".join(parts[1:]).strip()
            elif line.startswith(TEST_PREFIX):
                started.append(line[len("REFTEST "):].strip())
    results = {}
    for i, t in enumerate(started):
        if t in failed:
            results[t] = ("FAIL", failed[t])
        elif crashed_run and i == len(started) - 1:
            results[t] = ("CRASH", "")
        else:
            results[t] = ("PASS", "")
    return results


def crash_reason(log_path):
    with open(log_path, errors="replace") as f:
        lines = [l.strip() for l in f if "panicked" in l or l.startswith("bug:") or "gl-wgpu-gleam: internal" in l]
    with open(log_path, errors="replace") as f:
        text = f.read()
    m = re.search(r"panicked at ([^\n]*)\n([^\n]*)", text)
    if m:
        return (m.group(1) + " " + m.group(2)).strip()
    return lines[-1] if lines else "no panic message"


def cmd_run(args):
    binary = Path(args.binary)
    env = dict(os.environ)
    env["GL_WGPU_GLEAM_LOG"] = "1"
    env["GL_WGPU_ADAPTER"] = args.adapter
    env.setdefault("RUST_BACKTRACE", "0")
    if args.native_es3:
        env["WRENCH_NATIVE_ES3"] = "1"
        env.pop("WAYLAND_DISPLAY", None)
        env["WINIT_X11_SCALE_FACTOR"] = "1"
        env["XMODIFIERS"] = "@im=none"
    out = RUNS / args.label
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    results = {}
    crashes = {}
    errors = {}
    t0 = time.time()
    for d in list_dirs(args.prefixes):
        log = logs / (d.replace("/", "_") + ".log")
        code, secs = run_wrench(binary, env, d, log, args.timeout)
        res = parse_log(log, crashed(code))
        if crashed(code):
            res = {k: v for k, v in res.items() if v[0] != "CRASH"}
        results.update(res)
        collect_errors(log, errors)
        print(f"{d}: exit {code}, {len(res)} results, {secs:.0f}s", flush=True)
        if not crashed(code):
            continue
        for t in list_dir_tests(d):
            if any(k.startswith(t + " ") or k.startswith(t + "(") for k in list(results) + list(crashes)):
                continue
            tlog = logs / (t.replace("/", "_") + ".log")
            for _ in range(5):
                code, secs = run_wrench(binary, env, t, tlog, args.timeout)
                if not (crashed(code) and "XError" in crash_reason(tlog)):
                    break
            res = parse_log(tlog, crashed(code))
            reason = f"exit {code}: {crash_reason(tlog) if code != 'timeout' else 'timeout'}"
            for k, v in res.items():
                if v[0] == "CRASH":
                    crashes[k] = reason
                else:
                    results[k] = v
            collect_errors(tlog, errors)
            if crashed(code):
                if not any(v[0] == "CRASH" for v in res.values()):
                    crashes[t] = reason
                print(f"  {t}: CRASH {reason}", flush=True)
    write_summary(out, results, crashes, errors, time.time() - t0, args)


def list_dir_tests(d):
    """yaml test files named in a directory's reftest.list, in order (one level, no includes)."""
    names = []
    list_path = WRENCH_DIR / d / "reftest.list"
    for line in open(list_path):
        line = line.split("#")[0].strip()
        toks = line.split()
        for i, tok in enumerate(toks):
            if tok in ("==", "!=") and i + 1 < len(toks):
                name = f"{d}/{toks[i + 1]}"
                if name not in names:
                    names.append(name)
            elif tok == "include" and i + 1 < len(toks):
                for sub in list_dir_tests(f"{d}/{Path(toks[i + 1]).parent}".rstrip("/.")):
                    if sub not in names:
                        names.append(sub)
    return names


def collect_errors(log, errors):
    with open(log, errors="replace") as f:
        for line in f:
            if line.startswith("gl-wgpu-gleam:") and "adapter" not in line:
                key = line.strip()[:200]
                errors[key] = errors.get(key, 0) + 1


def write_summary(out, results, crashes, errors, secs, args):
    passed = sorted(k for k, v in results.items() if v[0] == "PASS")
    failed = sorted(k for k, v in results.items() if v[0] == "FAIL")
    with open(out / "results.tsv", "w") as f:
        for k in sorted(results):
            f.write(f"{results[k][0]}\t{k}\t{results[k][1]}\n")
        for t in sorted(crashes):
            f.write(f"CRASH\t{t}\t{crashes[t]}\n")
    with open(out / "summary.txt", "w") as f:
        adapter = "native-gles" if args.native_es3 else args.adapter
        f.write(f"label {args.label} adapter {adapter} binary {args.binary} {secs:.0f}s\n")
        f.write(f"{len(passed)} pass, {len(failed)} fail, {len(crashes)} crash\n\n")
        for k in failed:
            f.write(f"FAIL {k} | {results[k][1]}\n")
        for t in sorted(crashes):
            f.write(f"CRASH {t} | {crashes[t]}\n")
        f.write("\nGL/wgpu errors logged (count):\n")
        for k, n in sorted(errors.items(), key=lambda kv: -kv[1]):
            f.write(f"{n:6} {k}\n")
    print(f"{len(passed)} pass, {len(failed)} fail, {len(crashes)} crash ({secs:.0f}s) -> {out}")


def load(label):
    res = {}
    for line in open(RUNS / label / "results.tsv"):
        status, name, *_ = line.rstrip("\n").split("\t")
        res[name] = status
    return res


def cmd_compare(args):
    a, b = load(args.a), load(args.b)
    for name in sorted(set(a) | set(b)):
        if a.get(name) != b.get(name):
            print(f"{a.get(name, '-'):6} -> {b.get(name, '-'):6} {name}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--firefox")
    r = sub.add_parser("run")
    r.add_argument("--firefox")
    r.add_argument("--label", required=True)
    r.add_argument("--adapter", default="cpu", help="GL_WGPU_ADAPTER: cpu (lavapipe) or gpu")
    r.add_argument("--binary", default=str(DEFAULT_BIN))
    r.add_argument("--timeout", type=int, default=3600)
    r.add_argument("--native-es3", action="store_true",
                   help="baseline: the host GL driver's ES 3 context in a window (X11, scale 1)")
    r.add_argument("prefixes", nargs="*")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = p.parse_args()
    if args.cmd == "build":
        set_firefox(args.firefox)
        cmd_build(args)
    elif args.cmd == "run":
        set_firefox(args.firefox)
        cmd_run(args)
    else:
        cmd_compare(args)


if __name__ == "__main__":
    main()
