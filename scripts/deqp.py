#!/usr/bin/env python3
"""Build VK-GL-CTS's dEQP-GLES2/GLES3 against gl-wgpu-egl and run case groups.

  scripts/deqp.py fetch             clone VK-GL-CTS and fetch its external sources
  scripts/deqp.py build             build libgl_wgpu_egl.so, deqp-gles2 and deqp-gles3
  scripts/deqp.py run <pattern>...  run matching cases in a new run directory
  scripts/deqp.py compare <a> <b>   diff two runs' results

See README.md ("dEQP") for details.
"""

import argparse
import fnmatch
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEQP = ROOT / ".deqp"
CTS = DEQP / "VK-GL-CTS"
BUILD = DEQP / "build"
LIBDIR = DEQP / "lib"
KHRONOS = DEQP / "khronos"
RUNS = ROOT / "runs" / "deqp"
TARGET = Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target")
# Runtime copy of the library links, per target dir, so concurrent users of
# different target dirs do not load each other's build.
RUNLIB = TARGET / "deqp-lib"

CTS_TAG = "opengl-es-cts-3.2.14.1"
EGL_REGISTRY = "aa39a34729e6d20b0b982e279c351976a5c91075"
GL_REGISTRY = "6af574a14089ccfee87efe230ebcdd8742859813"
HEADERS = {
    EGL_REGISTRY: ("EGL-Registry", ["EGL/egl.h", "EGL/eglext.h", "EGL/eglplatform.h", "KHR/khrplatform.h"]),
    GL_REGISTRY: ("OpenGL-Registry", ["GLES2/gl2.h", "GLES2/gl2ext.h", "GLES2/gl2platform.h",
                                      "GLES3/gl3.h", "GLES3/gl3platform.h"]),
}

MODULES = {"es2": "gles2", "es3": "gles3"}

DEFAULT_ARGS = [
    "--deqp-surface-type=pbuffer",
    "--deqp-gl-config-name=rgba8888d24s8ms0",
    "--deqp-surface-width=256",
    "--deqp-surface-height=256",
    "--deqp-watchdog=disable",
    "--deqp-log-images=disable",
]


def sh(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def fetch(_args):
    if not CTS.exists():
        sh(["git", "clone", "--depth", "1", "--branch", CTS_TAG,
            "https://github.com/KhronosGroup/VK-GL-CTS", CTS])
    sh([sys.executable, "external/fetch_sources.py"], cwd=CTS)
    for sha, (repo, files) in HEADERS.items():
        for f in files:
            dst = KHRONOS / "include" / f
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            sh(["curl", "-sSfL", "-o", dst,
                f"https://raw.githubusercontent.com/KhronosGroup/{repo}/{sha}/api/{f}"])


def build_library(release=True):
    env = dict(os.environ, CARGO_TARGET_DIR=str(TARGET))
    cmd = ["cargo", "build", "-p", "gl-wgpu-egl"] + (["--release"] if release else [])
    sh(cmd, cwd=ROOT, env=env)
    lib = TARGET / ("release" if release else "debug") / "libgl_wgpu_egl.so"
    for d in (LIBDIR, RUNLIB):
        d.mkdir(parents=True, exist_ok=True)
        for name in ["libEGL.so", "libEGL.so.1", "libGLESv2.so", "libGLESv2.so.2"]:
            link = d / name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(lib)
    return lib


def build(args):
    build_library(not args.debug)
    pc = DEQP / "pkgconfig"
    pc.mkdir(exist_ok=True)
    (pc / "egl.pc").write_text(
        f"Name: egl\nDescription: gl-wgpu EGL\nVersion: 1.4\n"
        f"Libs: -L{LIBDIR} -lEGL\nCflags: -I{KHRONOS / 'include'}\n")
    BUILD.mkdir(exist_ok=True)
    env = dict(os.environ, PKG_CONFIG_PATH=str(pc))
    inc = KHRONOS / "include"
    if not (BUILD / "CMakeCache.txt").exists() or args.reconfigure:
        sh(["cmake", CTS, "-DDEQP_TARGET=surfaceless", "-DCMAKE_BUILD_TYPE=Release",
            f"-DGLES2_INCLUDE_PATH={inc}", f"-DGLES3_INCLUDE_PATH={inc}",
            f"-DGLES2_LIBRARIES={LIBDIR / 'libGLESv2.so'}",
            f"-DCMAKE_EXE_LINKER_FLAGS=-L{LIBDIR}",
            f"-DCMAKE_CXX_FLAGS=-I{inc}", f"-DCMAKE_C_FLAGS=-I{inc}"],
           cwd=BUILD, env=env)
    targets = [f"deqp-{MODULES[a]}" for a in args.api]
    sh(["cmake", "--build", ".", "--target", *targets, "--", f"-j{args.jobs}"], cwd=BUILD, env=env)


def deqp_dir(api):
    return BUILD / "modules" / MODULES[api]


def deqp_cmd(api):
    d = deqp_dir(api)
    return [str(d / f"deqp-{MODULES[api]}"), *DEFAULT_ARGS, f"--deqp-archive-dir={d}"]


def prefix(api):
    return f"dEQP-{MODULES[api].upper()}."


class QpaReader:
    """Follows a growing .qpa log, parsing only what was appended."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.tail = ""
        self.name = None
        self.results = {}

    def poll(self):
        if self.path.exists():
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read()
            self.offset += len(data)
            lines = (self.tail + data.decode(errors="replace")).split("\n")
            self.tail = lines.pop()
            for line in lines:
                self.line(line)
        return self.name

    def line(self, line):
        if line.startswith("#beginTestCaseResult "):
            self.name = line.split(" ", 1)[1].strip()
        elif line.startswith("#terminateTestCaseResult"):
            if self.name:
                code = line.split(" ", 1)[1].strip() if " " in line else "Crash"
                self.results[self.name] = (code, "")
            self.name = None
        elif self.name and "<Result StatusCode=" in line:
            m = re.search(r'StatusCode="(\w+)"[^>]*>(.*?)</Result>', line)
            if m:
                self.results[self.name] = (m.group(1), m.group(2))
        elif line.startswith("#endTestCaseResult"):
            self.name = None


def snapshot_library(out):
    """Copies the current library into the run directory, so a rebuild during
    a long run cannot mix two builds in one set of results."""
    lib = out / "lib"
    lib.mkdir()
    so = lib / "libgl_wgpu_egl.so"
    shutil.copy2((RUNLIB / "libGLESv2.so").resolve(), so)
    for name in ["libEGL.so", "libEGL.so.1", "libGLESv2.so", "libGLESv2.so.2"]:
        (lib / name).symlink_to(so.name)
    return lib


def run_deqp(api, cases, part, timeout, extra, libdir):
    """Runs `cases` in one dEQP process, writing `part`.qpa/.cases/.stdout.
    Returns (results, in_progress_case, reason) where results maps finished
    cases to (status, detail)."""
    qpa, caselist = part.with_suffix(".qpa"), part.with_suffix(".cases")
    caselist.write_text("\n".join(cases) + "\n")
    env = dict(os.environ, LD_LIBRARY_PATH=f"{libdir}:" + os.environ.get("LD_LIBRARY_PATH", ""),
               MESA_SHADER_CACHE_DISABLE=os.environ.get("MESA_SHADER_CACHE_DISABLE", "false"))
    keys = {a.split("=", 1)[0] for a in extra}
    base = deqp_cmd(api)
    defaults = [a for a in base[1:] if a.split("=", 1)[0] not in keys]
    cmd = [base[0], *defaults, *extra,
           f"--deqp-caselist-file={caselist}", f"--deqp-log-filename={qpa}"]
    reader = QpaReader(qpa)
    with open(part.with_suffix(".stdout"), "w") as stdout:
        proc = subprocess.Popen(cmd, cwd=deqp_dir(api), env=env, stdout=stdout, stderr=subprocess.STDOUT)
        current, since = None, time.monotonic()
        reason = None
        while proc.poll() is None:
            time.sleep(0.2)
            started = reader.poll()
            if started != current:
                current, since = started, time.monotonic()
            elif current and time.monotonic() - since > timeout:
                proc.kill()
                proc.wait()
                reason = "Timeout"
                break
    started = reader.poll()
    if reason is None and started:
        reason = "Crash"
    return reader.results, started, reason


def case_list(api):
    out = DEQP / "caselist"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LD_LIBRARY_PATH=str(RUNLIB))
    r = subprocess.run([*deqp_cmd(api), "--deqp-runmode=txt-caselist"], cwd=out, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if r.returncode != 0:
        fatal = [l for l in r.stdout.splitlines() if "FATAL" in l or "rror" in l]
        sys.exit(f"listing {prefix(api)[:-1]} cases failed (exit {r.returncode}): "
                 + ("; ".join(fatal) or r.stdout[-500:]))
    text = (out / f"{prefix(api)[:-1]}-cases.txt").read_text()
    return [l[len("TEST: "):].strip() for l in text.splitlines() if l.startswith("TEST: ")]


def run(args):
    if not args.no_build:
        build_library(not args.debug)
    api = args.api
    if api is None:
        named = {a for a in MODULES for p in args.patterns if p.startswith(prefix(a))}
        if len(named) > 1:
            sys.exit("patterns name both dEQP-GLES2 and dEQP-GLES3; run them separately")
        api = named.pop() if named else "es2"
    all_cases = case_list(api)
    patterns = [p if p.startswith("dEQP-") else prefix(api) + p for p in args.patterns]
    cases = [c for c in all_cases if any(fnmatch.fnmatchcase(c, p) for p in patterns)]
    if not cases:
        sys.exit(f"no cases match {patterns}")
    label = args.label or re.sub(r"[^A-Za-z0-9_.-]+", "_", args.patterns[0]).strip("_.")
    if not label.startswith(api):
        label = f"{api}-{label.removeprefix(prefix(api))}"
    out = RUNS / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    print(f"{len(cases)} cases; output in {out}", flush=True)
    results = {}
    pending = list(cases)
    sessions = 0
    start = time.monotonic()
    libdir = snapshot_library(out)
    batch = len(pending)
    while pending:
        part = out / "session"
        sessions += 1
        todo = pending[:batch]
        got, stuck, reason = run_deqp(api, todo, part, args.timeout, args.deqp_arg or [], libdir)
        results.update(got)
        if stuck:
            results[stuck] = (reason, "process ended in this case")
        done = sum(1 for c in todo if c in results)
        if done == 0:
            for c in todo:
                results[c] = ("Crash", "dEQP produced no result")
        pending = [c for c in pending if c not in results]
        merge(part, out)
        if done < len(todo) and not stuck:
            # dEQP ended the session early: size the next list to what got
            # through, so a session per case does not rewrite every name.
            batch = max(64, 4 * done)
        else:
            batch = min(len(pending), 2 * batch) or 1
        if pending:
            if stuck:
                print(f"restarting after {stuck} ({reason}); {len(pending)} left", flush=True)
            elif sessions == 1 or sessions % 500 == 0:
                print(f"dEQP ended session {sessions} early (see stdout.txt); restarting, {len(pending)} left",
                      flush=True)
    shutil.rmtree(libdir)
    summarize(cases, results, out, args.depth, time.monotonic() - start, sessions)


def merge(part, out):
    """Appends one session's log and output to the run's files and deletes them."""
    for suffix, name in ((".qpa", "log.qpa"), (".stdout", "stdout.txt")):
        p = part.with_suffix(suffix)
        if p.exists():
            with open(out / name, "ab") as f, open(p, "rb") as src:
                shutil.copyfileobj(src, f)
    for suffix in (".qpa", ".stdout", ".cases"):
        part.with_suffix(suffix).unlink(missing_ok=True)


def summarize(cases, results, out, depth, elapsed, sessions):
    groups = defaultdict(Counter)
    total = Counter()
    for c in cases:
        status = results.get(c, ("Missing", ""))[0]
        g = ".".join(c.split(".")[:depth])
        groups[g][status] += 1
        total[status] += 1
    statuses = sorted(total, key=lambda s: (s != "Pass", s))
    width = max(len(g) for g in groups) + 1
    lines = [f"{'group':<{width}} {'total':>6} " + " ".join(f"{s:>14}" for s in statuses)]
    for g in sorted(groups):
        c = groups[g]
        lines.append(f"{g:<{width}} {sum(c.values()):>6} " + " ".join(f"{c[s]:>14}" for s in statuses))
    lines.append(f"{'total':<{width}} {sum(total.values()):>6} " + " ".join(f"{total[s]:>14}" for s in statuses))
    lines.append(f"{len(cases)} cases in {elapsed:.1f}s, {sessions} dEQP session(s)")
    text = "\n".join(lines) + "\n"
    print(text)
    (out / "summary.txt").write_text(text)
    with open(out / "results.tsv", "w") as f:
        for c in cases:
            status, detail = results.get(c, ("Missing", ""))
            f.write(f"{c}\t{status}\t{detail}\n")
    print(f"summary: {out / 'summary.txt'}")
    print(f"results: {out / 'results.tsv'}")
    print(f"log:     {out / 'log.qpa'}")


def load_results(arg):
    p = Path(arg)
    if not p.exists():
        if "/" in arg:
            sys.exit(f"{arg} does not exist")
        runs = sorted(RUNS.glob(f"{arg}-2*"))
        if not runs:
            sys.exit(f"no run directory or file {arg}")
        p = runs[-1]
    if p.is_dir():
        p = p / "results.tsv"
    out = {}
    for line in p.read_text(errors="replace").splitlines():
        f = line.split("\t")
        if len(f) >= 2:
            out[f[0]] = (f[1], f[2] if len(f) > 2 else "")
    return p, out


def compare(args):
    pa, a = load_results(args.old)
    pb, b = load_results(args.new)
    print(f"old: {pa}\nnew: {pb}")
    kinds = ("fixed", "regressed", "changed", "added", "removed")
    groups = defaultdict(Counter)
    lists = defaultdict(list)
    for c in sorted(set(a) | set(b)):
        sa, sb = a.get(c, (None, ""))[0], b.get(c, (None, ""))[0]
        if sa == sb:
            continue
        if sa is None:
            kind = "added"
        elif sb is None:
            kind = "removed"
        elif sb == "Pass":
            kind = "fixed"
        elif sa == "Pass":
            kind = "regressed"
        else:
            kind = "changed"
        groups[".".join(c.split(".")[:args.depth])][kind] += 1
        lists[kind].append(f"{c}: {sa} -> {sb}" + (f" ({b[c][1]})" if sb and b[c][1] else ""))
    total = Counter({k: len(v) for k, v in lists.items()})
    if not groups:
        print("no differences")
        return
    width = max(len(g) for g in groups) + 1
    print(f"{'group':<{width}} " + " ".join(f"{k:>10}" for k in kinds))
    for g in sorted(groups):
        print(f"{g:<{width}} " + " ".join(f"{groups[g][k]:>10}" for k in kinds))
    print(f"{'total':<{width}} " + " ".join(f"{total[k]:>10}" for k in kinds))
    for k in kinds:
        if lists[k] and (k in ("regressed", "changed") or args.all):
            shown = lists[k] if args.max <= 0 else lists[k][:args.max]
            print(f"\n{k}:")
            for line in shown:
                print(f"  {line}")
            if len(shown) < len(lists[k]):
                print(f"  ... {len(lists[k]) - len(shown)} more")
    if args.fail_on_regression and total["regressed"]:
        sys.exit(1)


def table(args):
    latest = {}
    for d in sorted(RUNS.iterdir()):
        m = re.fullmatch(r"(.+)-(\d{8}-\d{6})", d.name)
        if m and m.group(1).startswith(args.prefix) and (d / "results.tsv").exists():
            latest[m.group(1)] = d
    rows = []
    for label, d in sorted(latest.items()):
        c = Counter(status for status, _ in load_results(str(d))[1].values())
        other = sum(v for k, v in c.items() if k not in ("Pass", "Fail", "NotSupported"))
        rows.append((label, sum(c.values()), c["Pass"], c["Fail"], c["NotSupported"], other, d.name))
    if args.markdown:
        print("| Group | Total | Pass | Fail | Not supported | Other | Run directory |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            print("| " + " | ".join(str(x) for x in r) + " |")
    else:
        print(f"{'label':<36} {'total':>6} {'pass':>6} {'fail':>6} {'notsup':>6} {'other':>6}  run")
        for r in rows:
            print(f"{r[0]:<36} {r[1]:>6} {r[2]:>6} {r[3]:>6} {r[4]:>6} {r[5]:>6}  {r[6]}")
    t = [sum(r[i] for r in rows) for i in range(1, 6)]
    print(f"{'total':<36} " + " ".join(f"{x:>6}" for x in t))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").set_defaults(func=fetch)
    b = sub.add_parser("build")
    b.add_argument("--debug", action="store_true", help="debug build of the library")
    b.add_argument("--reconfigure", action="store_true")
    b.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    b.add_argument("--api", choices=list(MODULES), action="append",
                   help="dEQP module to build (repeatable; default both)")
    b.set_defaults(func=build)
    r = sub.add_parser("run")
    r.add_argument("patterns", nargs="+", help="case globs, e.g. 'info.*' or 'functional.color_clear.*'")
    r.add_argument("--timeout", type=float, default=60, help="seconds per case")
    r.add_argument("--depth", type=int, default=3, help="name components per summary group")
    r.add_argument("--label", help="artifact name (default from the first pattern)")
    r.add_argument("--debug", action="store_true", help="use the debug library")
    r.add_argument("--no-build", action="store_true", help="do not rebuild the library first")
    r.add_argument("--deqp-arg", action="append", help="extra dEQP argument (overrides a default)")
    r.add_argument("--api", choices=list(MODULES),
                   help="es2 (dEQP-GLES2) or es3 (dEQP-GLES3); default from a dEQP-GLESn. prefix, else es2")
    r.set_defaults(func=run)
    c = sub.add_parser("compare", help="diff two runs (run directories, results.tsv files, or labels)")
    c.add_argument("old")
    c.add_argument("new")
    c.add_argument("--depth", type=int, default=3, help="name components per group")
    c.add_argument("--max", type=int, default=50, help="cases listed per kind (0 = all)")
    c.add_argument("--all", action="store_true", help="also list fixed, added and removed cases")
    c.add_argument("--fail-on-regression", action="store_true", help="exit 1 if any case regressed")
    c.set_defaults(func=compare)
    t = sub.add_parser("table", help="newest run per label: pass/fail/not supported counts")
    t.add_argument("prefix", nargs="?", default="", help="only labels starting with this, e.g. es3-")
    t.add_argument("--markdown", action="store_true")
    t.set_defaults(func=table)
    args = p.parse_args()
    if args.cmd == "build" and not args.api:
        args.api = list(MODULES)
    args.func(args)


main()
