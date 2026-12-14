use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use shader_cases::gpu::{self, LazyGpu};
use shader_cases::run::{self, Outcome, ResultClass};
use shader_cases::{
    collect_test_files, default_corpus, file_label, instances, name_matches, parse_file, CaseKind,
    InstanceRef, Summary, TestFile, DUPLICATE_FILES,
};

const USAGE: &str = "\
usage:
  shader-cases run [options] [<file-or-dir>...]   execute cases
  shader-cases dump [options] <name> [<file-or-dir>...]
                                                  print sources, info logs, reflection
                                                  and result of matching instances
  shader-cases count [<file-or-dir>...]           parse and count cases
  shader-cases adapters                           list wgpu adapters

With no paths, the gles2 and gles3 shader-library directories of the WebGL
conformance checkout are used. conversions.test and swizzles.test are skipped
when found in a directory (they duplicate the split files) unless --all-files.

Case names look like gles2.constants.<group>.<case>_vertex.

run options:
  -f, --filter <pat>    only names matching <pat> (repeatable; any may match).
                        A pattern with * or ? is a glob over the whole name,
                        otherwise a substring.
  -x, --exclude <pat>   skip names matching <pat> (repeatable)
  --no-gpu              compile/link checks and naga validation only; built
                        pass cases are reported as `built`
  -o, --results <path>  write `name<TAB>class<TAB>reason` per instance
  --compare <path>      compare with an earlier results file
  -j, --jobs <n>        worker processes (default: half the CPUs, max 16)
  --timeout <secs>      per-instance timeout in a worker (default 30)
  --in-process          no worker processes (no timeouts, a crash ends the run)
  --adapter <name>      adapter name substring, or `cpu` / `gpu`
  --failures            list every instance that is not pass/built
  --brief               per-file table and totals only (no per-group table)
  --all-files           include conversions.test and swizzles.test
  --spec <es|webgl>     rules where ES and WebGL differ (default webgl: the
                        in-tree corpus is the WebGL port; use es for the
                        VK-GL-CTS copies)

dump options: --no-gpu, --adapter <name>, --all-files, --max <n> (default 5)

Classes: pass, built, mismatch (compile/link status differs from the
expectation), rejected (naga/wgpu rejected a module or pipeline),
wrong_values (drew, but not white), crash (panic, abort, timeout).
";

#[derive(Default)]
struct Options {
    filters: Vec<String>,
    excludes: Vec<String>,
    no_gpu: bool,
    results: Option<PathBuf>,
    compare: Option<PathBuf>,
    jobs: Option<usize>,
    timeout: u64,
    in_process: bool,
    adapter: Option<String>,
    failures: bool,
    brief: bool,
    all_files: bool,
    max: usize,
    paths: Vec<PathBuf>,
}

fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        timeout: 30,
        max: 5,
        ..Default::default()
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match a.as_str() {
            "-f" | "--filter" => o.filters.push(value(a)?),
            "-x" | "--exclude" => o.excludes.push(value(a)?),
            "--no-gpu" => o.no_gpu = true,
            "-o" | "--results" => o.results = Some(value(a)?.into()),
            "--compare" => o.compare = Some(value(a)?.into()),
            "-j" | "--jobs" => o.jobs = Some(value(a)?.parse().map_err(|_| "bad --jobs")?),
            "--timeout" => o.timeout = value(a)?.parse().map_err(|_| "bad --timeout")?,
            "--in-process" => o.in_process = true,
            "--adapter" => o.adapter = Some(value(a)?),
            "--failures" => o.failures = true,
            "--brief" => o.brief = true,
            "--all-files" => o.all_files = true,
            "--spec" => {
                let v = value(a)?;
                if v != "es" && v != "webgl" {
                    return Err("--spec needs es or webgl".into());
                }
                // Read by `run::spec_mode`, also in worker processes.
                std::env::set_var(shader_cases::run::SPEC_ENV, v);
            }
            "--max" => o.max = value(a)?.parse().map_err(|_| "bad --max")?,
            s if s.starts_with('-') => return Err(format!("unknown option {s}")),
            s => o.paths.push(s.into()),
        }
    }
    Ok(o)
}

struct Corpus {
    files: Vec<(PathBuf, String, TestFile)>,
    items: Vec<(usize, InstanceRef)>,
}

fn load(paths: &[PathBuf], all_files: bool) -> Result<Corpus, String> {
    let paths = if paths.is_empty() {
        default_corpus()
    } else {
        paths.to_vec()
    };
    let mut files = Vec::new();
    for p in &paths {
        let found = collect_test_files(std::slice::from_ref(p))
            .map_err(|e| format!("{}: {e}", p.display()))?;
        for f in found {
            let duplicate = p.is_dir()
                && f.file_name()
                    .is_some_and(|n| DUPLICATE_FILES.iter().any(|d| n == *d));
            if duplicate && !all_files {
                continue;
            }
            let parsed = parse_file(&f).map_err(|e| e.to_string())?;
            let label = file_label(&f);
            files.push((f, label, parsed));
        }
    }
    let mut items = Vec::new();
    for (i, (_, label, file)) in files.iter().enumerate() {
        for inst in instances(label, file) {
            items.push((i, inst));
        }
    }
    Ok(Corpus { files, items })
}

fn kind_code(k: CaseKind) -> &'static str {
    match k {
        CaseKind::Complete => "C",
        CaseKind::VertexOnly => "V",
        CaseKind::FragmentOnly => "F",
    }
}

fn kind_from_code(s: &str) -> Option<CaseKind> {
    Some(match s {
        "C" => CaseKind::Complete,
        "V" => CaseKind::VertexOnly,
        "F" => CaseKind::FragmentOnly,
        _ => return None,
    })
}

const TAG: &str = "@@shader-cases";

/// Reads `id<TAB>path<TAB>case_index<TAB>kind` lines from stdin, runs each
/// and prints tagged start/result lines on stdout.
fn worker(args: &[String]) -> ExitCode {
    let opts = match parse_options(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("worker: {e}");
            return ExitCode::from(2);
        }
    };
    run::install_quiet_panic_hook();
    let lazy = (!opts.no_gpu).then(|| LazyGpu::new(opts.adapter.clone()));
    let mut files: HashMap<String, TestFile> = HashMap::new();
    let mut announced = false;
    let stdout = std::io::stdout();
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 4 {
            continue;
        }
        let (id, path, index, kind) = (parts[0], parts[1], parts[2], parts[3]);
        if !files.contains_key(path) {
            match parse_file(Path::new(path)) {
                Ok(f) => {
                    files.insert(path.to_string(), f);
                }
                Err(e) => {
                    let _ = writeln!(stdout.lock(), "{TAG}\tresult\t{id}\tcrash\t{e}");
                    continue;
                }
            }
        }
        let file = &files[path];
        let cases = file.cases();
        let (Some((_, case)), Some(kind)) = (
            index.parse::<usize>().ok().and_then(|i| cases.get(i)),
            kind_from_code(kind),
        ) else {
            continue;
        };
        {
            let mut out = stdout.lock();
            let _ = writeln!(out, "{TAG}\tstart\t{id}");
            let _ = out.flush();
        }
        inject_fault(case, kind);
        let outcome = run::run_instance(case, kind, lazy.as_ref(), None);
        let mut out = stdout.lock();
        if !announced {
            if let Some(Ok(g)) = lazy.as_ref().and_then(|l| l.initialized()) {
                let _ = writeln!(out, "{TAG}\tadapter\t{}", gpu::describe(&g.info));
                announced = true;
            }
        }
        let _ = writeln!(
            out,
            "{TAG}\tresult\t{id}\t{}\t{}",
            outcome.class.name(),
            outcome.reason
        );
        let _ = out.flush();
        if let Some(Ok(g)) = lazy.as_ref().and_then(|l| l.initialized()) {
            if g.is_lost() {
                return ExitCode::from(3);
            }
        }
    }
    ExitCode::SUCCESS
}

/// `SHADER_CASES_FAULT=abort|hang|panic:<case name substring>` makes the
/// worker misbehave on matching cases, to test the isolation.
fn inject_fault(case: &shader_cases::Case, kind: CaseKind) {
    let Ok(spec) = std::env::var("SHADER_CASES_FAULT") else {
        return;
    };
    let Some((what, pattern)) = spec.split_once(':') else {
        return;
    };
    if !case.instances().iter().any(|(n, k)| *k == kind && n.contains(pattern)) {
        return;
    }
    match what {
        "abort" => std::process::abort(),
        "hang" => loop {
            std::thread::sleep(Duration::from_secs(1));
        },
        _ => panic!("injected fault"),
    }
}

enum Msg {
    Start(usize),
    Result(usize, Outcome),
    Adapter(String),
    Eof,
}

struct Worker {
    child: Child,
    stdin: ChildStdin,
    rx: mpsc::Receiver<Msg>,
    stderr: Arc<Mutex<VecDeque<String>>>,
}

fn spawn_worker(opts: &Options) -> std::io::Result<Worker> {
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.arg("__worker");
    if opts.no_gpu {
        cmd.arg("--no-gpu");
    }
    if let Some(a) = &opts.adapter {
        cmd.arg("--adapter").arg(a);
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let stderr_pipe = child.stderr.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            let Some(rest) = line.strip_prefix(TAG).and_then(|r| r.strip_prefix('\t')) else {
                continue;
            };
            let parts: Vec<&str> = rest.splitn(4, '\t').collect();
            let msg = match parts.as_slice() {
                ["start", id] => id.parse().ok().map(Msg::Start),
                ["adapter", name] => Some(Msg::Adapter(name.to_string())),
                ["result", id, class, reason] => {
                    id.parse().ok().zip(ResultClass::from_name(class)).map(|(id, class)| {
                        Msg::Result(
                            id,
                            Outcome {
                                class,
                                reason: reason.to_string(),
                            },
                        )
                    })
                }
                _ => None,
            };
            if let Some(m) = msg {
                if tx.send(m).is_err() {
                    return;
                }
            }
        }
        let _ = tx.send(Msg::Eof);
    });
    let stderr = Arc::new(Mutex::new(VecDeque::new()));
    let sink = stderr.clone();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr_pipe).lines() {
            let Ok(line) = line else { break };
            let mut s = sink.lock().unwrap();
            s.push_back(line);
            if s.len() > 20 {
                s.pop_front();
            }
        }
    });
    Ok(Worker {
        child,
        stdin,
        rx,
        stderr,
    })
}

struct Shared {
    queue: Mutex<VecDeque<usize>>,
    results: Mutex<Vec<Option<Outcome>>>,
    adapter: Mutex<Option<String>>,
    done: std::sync::atomic::AtomicUsize,
}

fn send(w: &mut Worker, ids: &VecDeque<usize>, lines: &[String]) -> bool {
    for id in ids {
        if writeln!(w.stdin, "{}", lines[*id]).is_err() {
            return false;
        }
    }
    w.stdin.flush().is_ok()
}

fn manage(shared: &Shared, lines: &[String], opts: &Options) -> Result<(), String> {
    let timeout = Duration::from_secs(opts.timeout);
    let mut worker: Option<Worker> = None;
    let mut pending: VecDeque<usize> = VecDeque::new();
    let mut started: Option<usize> = None;
    let mut deaths = 0;
    loop {
        if pending.is_empty() {
            let mut q = shared.queue.lock().unwrap();
            for _ in 0..8 {
                match q.pop_front() {
                    Some(id) => pending.push_back(id),
                    None => break,
                }
            }
            drop(q);
            if pending.is_empty() {
                if let Some(mut w) = worker.take() {
                    drop(w.stdin);
                    let _ = w.child.wait();
                }
                return Ok(());
            }
            if let Some(w) = worker.as_mut() {
                if !send(w, &pending, lines) {
                    let mut w = worker.take().unwrap();
                    let _ = w.child.kill();
                    let _ = w.child.wait();
                }
            }
        }
        if worker.is_none() {
            let mut w = spawn_worker(opts).map_err(|e| format!("cannot start worker: {e}"))?;
            if !send(&mut w, &pending, lines) {
                return Err("cannot write to a new worker".into());
            }
            worker = Some(w);
            started = None;
        }
        let w = worker.as_mut().unwrap();
        match w.rx.recv_timeout(timeout) {
            Ok(Msg::Start(id)) => started = Some(id),
            Ok(Msg::Adapter(name)) => {
                shared.adapter.lock().unwrap().get_or_insert(name);
            }
            Ok(Msg::Result(id, outcome)) => {
                deaths = 0;
                if let Some(pos) = pending.iter().position(|p| *p == id) {
                    pending.remove(pos);
                }
                started = None;
                if outcome.class == ResultClass::Crash && outcome.reason.starts_with("no GPU") {
                    shared.results.lock().unwrap()[id] = Some(outcome.clone());
                    return Err(outcome.reason);
                }
                shared.results.lock().unwrap()[id] = Some(outcome);
                shared.done.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            Ok(Msg::Eof) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                let mut w = worker.take().unwrap();
                let status = w.child.wait().ok();
                deaths += 1;
                if started.is_none() && deaths > 3 {
                    started = pending.front().copied();
                }
                if let Some(id) = started.take() {
                    deaths = 0;
                    let tail: Vec<String> = w.stderr.lock().unwrap().iter().cloned().collect();
                    let tail = tail
                        .iter()
                        .rev()
                        .find(|l| !l.trim().is_empty())
                        .cloned()
                        .unwrap_or_default();
                    let status = status.map(|s| describe_status(&s)).unwrap_or_default();
                    pending.retain(|p| *p != id);
                    shared.results.lock().unwrap()[id] = Some(Outcome {
                        class: ResultClass::Crash,
                        reason: format!("worker died ({status}): {tail}"),
                    });
                    shared.done.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let mut w = worker.take().unwrap();
                let _ = w.child.kill();
                let _ = w.child.wait();
                if let Some(id) = started.take().or_else(|| pending.front().copied()) {
                    pending.retain(|p| *p != id);
                    shared.results.lock().unwrap()[id] = Some(Outcome {
                        class: ResultClass::Crash,
                        reason: format!("timeout after {}s", opts.timeout),
                    });
                    shared.done.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
            }
        }
    }
}

fn describe_status(s: &std::process::ExitStatus) -> String {
    use std::os::unix::process::ExitStatusExt;
    match (s.code(), s.signal()) {
        (Some(c), _) => format!("exit code {c}"),
        (None, Some(sig)) => format!("signal {sig}"),
        _ => "unknown status".into(),
    }
}

fn selected(corpus: &Corpus, opts: &Options) -> Vec<usize> {
    corpus
        .items
        .iter()
        .enumerate()
        .filter(|(_, (_, inst))| {
            (opts.filters.is_empty() || opts.filters.iter().any(|f| name_matches(f, &inst.name)))
                && !opts.excludes.iter().any(|f| name_matches(f, &inst.name))
        })
        .map(|(i, _)| i)
        .collect()
}

fn cmd_run(args: &[String]) -> ExitCode {
    let opts = match parse_options(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let corpus = match load(&opts.paths, opts.all_files) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let chosen = selected(&corpus, &opts);
    if chosen.is_empty() {
        eprintln!("no instances match");
        return ExitCode::FAILURE;
    }
    let lines: Vec<String> = corpus
        .items
        .iter()
        .enumerate()
        .map(|(id, (f, inst))| {
            format!(
                "{id}\t{}\t{}\t{}",
                corpus.files[*f].0.display(),
                inst.case_index,
                kind_code(inst.kind)
            )
        })
        .collect();

    let start = Instant::now();
    let mut results: Vec<Option<Outcome>> = vec![None; corpus.items.len()];
    let mut adapter = None;
    let mut fatal = None;
    if opts.in_process {
        run::install_quiet_panic_hook();
        let lazy = (!opts.no_gpu).then(|| LazyGpu::new(opts.adapter.clone()));
        for &id in &chosen {
            let (f, inst) = &corpus.items[id];
            let case = corpus.files[*f].2.cases()[inst.case_index].1;
            let o = run::run_instance(case, inst.kind, lazy.as_ref(), None);
            if o.class == ResultClass::Crash && o.reason.starts_with("no GPU") {
                fatal = Some(o.reason.clone());
                break;
            }
            results[id] = Some(o);
        }
        if let Some(Some(Ok(g))) = lazy.as_ref().map(|l| l.initialized()) {
            adapter = Some(gpu::describe(&g.info));
        }
    } else {
        let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
        let jobs = opts.jobs.unwrap_or((cpus / 2).clamp(1, 16)).min(chosen.len()).max(1);
        let shared = Arc::new(Shared {
            queue: Mutex::new(chosen.iter().copied().collect()),
            results: Mutex::new(results.clone()),
            adapter: Mutex::new(None),
            done: Default::default(),
        });
        let total = chosen.len();
        let lines = Arc::new(lines);
        let opts_ref = &opts;
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..jobs)
                .map(|_| {
                    let shared = shared.clone();
                    let lines = lines.clone();
                    s.spawn(move || manage(&shared, &lines, opts_ref))
                })
                .collect();
            let mut last = 0;
            while handles.iter().any(|h| !h.is_finished()) {
                std::thread::sleep(Duration::from_millis(200));
                let done = shared.done.load(std::sync::atomic::Ordering::SeqCst);
                if done >= last + 500 {
                    eprintln!("[{done}/{total}] {:.0}s", start.elapsed().as_secs_f64());
                    last = done;
                }
            }
            for h in handles {
                if let Err(e) = h.join().unwrap() {
                    fatal.get_or_insert(e);
                }
            }
        });
        results = shared.results.lock().unwrap().clone();
        adapter = shared.adapter.lock().unwrap().clone();
    }
    if let Some(e) = fatal {
        eprintln!("error: {e}\nUse --no-gpu to run compile/link checks only.");
        return ExitCode::FAILURE;
    }

    let rows: Vec<(&InstanceRef, &Outcome)> = chosen
        .iter()
        .filter_map(|&id| results[id].as_ref().map(|o| (&corpus.items[id].1, o)))
        .collect();
    report(&rows, &opts, adapter.as_deref(), start.elapsed());

    if let Some(path) = &opts.results {
        let mut text = String::new();
        for (inst, o) in &rows {
            text += &format!("{}\t{}\t{}\n", inst.name, o.class.name(), o.reason);
        }
        if let Err(e) = std::fs::write(path, text) {
            eprintln!("error: {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
        println!("results written to {}", path.display());
    }
    if let Some(path) = &opts.compare {
        compare(path, &rows);
    }
    ExitCode::SUCCESS
}

type Counts = [usize; ResultClass::ALL.len()];

fn class_index(c: ResultClass) -> usize {
    ResultClass::ALL.iter().position(|x| *x == c).unwrap()
}

fn print_table(title: &str, table: &BTreeMap<String, Counts>, show_built: bool) {
    let classes: Vec<ResultClass> = ResultClass::ALL
        .into_iter()
        .filter(|c| show_built || *c != ResultClass::Built)
        .collect();
    let width = table.keys().map(|k| k.len()).max().unwrap_or(5).max(title.len());
    let mut header = format!("{title:<width$} {:>6}", "total");
    for c in &classes {
        header += &format!(" {:>12}", c.name());
    }
    println!("{header}");
    for (name, counts) in table {
        let total: usize = counts.iter().sum();
        let mut line = format!("{name:<width$} {total:>6}");
        for c in &classes {
            line += &format!(" {:>12}", counts[class_index(*c)]);
        }
        println!("{line}");
    }
    println!();
}

fn report(rows: &[(&InstanceRef, &Outcome)], opts: &Options, adapter: Option<&str>, elapsed: Duration) {
    let mut by_file: BTreeMap<String, Counts> = BTreeMap::new();
    let mut by_group: BTreeMap<String, Counts> = BTreeMap::new();
    let mut by_dir: BTreeMap<String, Counts> = BTreeMap::new();
    for (inst, o) in rows {
        let i = class_index(o.class);
        by_file.entry(inst.file.clone()).or_default()[i] += 1;
        by_group.entry(inst.group.clone()).or_default()[i] += 1;
        let dir = inst.file.split('.').next().unwrap_or("").to_string();
        by_dir.entry(dir).or_default()[i] += 1;
    }
    let show_built = rows.iter().any(|(_, o)| o.class == ResultClass::Built);
    if opts.failures {
        for (inst, o) in rows.iter().filter(|(_, o)| !o.class.is_ok()) {
            println!("{}\t{}\t{}", inst.name, o.class.name(), o.reason);
        }
        println!();
    }
    if !opts.brief {
        print_table("group", &by_group, show_built);
    }
    print_table("file", &by_file, show_built);
    let mut total = Counts::default();
    for c in by_dir.values() {
        for (a, b) in total.iter_mut().zip(c) {
            *a += b;
        }
    }
    by_dir.insert("total".into(), total);
    print_table("directory", &by_dir, show_built);
    match adapter {
        Some(a) => println!("adapter: {a}"),
        None if opts.no_gpu => println!("adapter: none (--no-gpu)"),
        None => println!("adapter: none used (no case reached drawing)"),
    }
    println!("{} instances in {:.1}s", rows.len(), elapsed.as_secs_f64());
}

fn compare(path: &Path, rows: &[(&InstanceRef, &Outcome)]) {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {}: {e}", path.display());
            return;
        }
    };
    let old: HashMap<&str, &str> = text
        .lines()
        .filter_map(|l| {
            let mut p = l.split('\t');
            Some((p.next()?, p.next()?))
        })
        .collect();
    let (mut fixed, mut regressed, mut changed, mut new) = (Vec::new(), Vec::new(), Vec::new(), 0);
    for (inst, o) in rows {
        let Some(&before) = old.get(inst.name.as_str()) else {
            new += 1;
            continue;
        };
        if before == o.class.name() {
            continue;
        }
        let was_ok = ResultClass::from_name(before).is_some_and(|c| c.is_ok());
        let line = format!("{}: {before} -> {} ({})", inst.name, o.class.name(), o.reason);
        match (was_ok, o.class.is_ok()) {
            (false, true) => fixed.push(line),
            (true, false) => regressed.push(line),
            _ => changed.push(line),
        }
    }
    println!(
        "compared with {}: {} fixed, {} regressed, {} changed class, {} not in old results",
        path.display(),
        fixed.len(),
        regressed.len(),
        changed.len(),
        new
    );
    for (title, list) in [("regressed", &regressed), ("changed", &changed), ("fixed", &fixed)] {
        if list.is_empty() {
            continue;
        }
        println!("{title}:");
        for l in list.iter().take(200) {
            println!("  {l}");
        }
        if list.len() > 200 {
            println!("  ... {} more", list.len() - 200);
        }
    }
}

fn cmd_dump(args: &[String]) -> ExitCode {
    let mut opts = match parse_options(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if opts.paths.is_empty() {
        eprintln!("usage: shader-cases dump [options] <name> [<file-or-dir>...]");
        return ExitCode::from(2);
    }
    let pattern = opts.paths.remove(0).to_string_lossy().into_owned();
    let corpus = match load(&opts.paths, opts.all_files) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let exact: Vec<usize> = (0..corpus.items.len())
        .filter(|&i| corpus.items[i].1.name == pattern)
        .collect();
    let matches = if exact.is_empty() {
        (0..corpus.items.len())
            .filter(|&i| name_matches(&pattern, &corpus.items[i].1.name))
            .collect()
    } else {
        exact
    };
    if matches.is_empty() {
        eprintln!("no instance matches {pattern:?}");
        return ExitCode::FAILURE;
    }
    if matches.len() > opts.max {
        eprintln!(
            "{} instances match {pattern:?}; showing the first {} (use --max)",
            matches.len(),
            opts.max
        );
    }
    let lazy = (!opts.no_gpu).then(|| LazyGpu::new(opts.adapter.clone()));
    run::install_quiet_panic_hook();
    for &id in matches.iter().take(opts.max) {
        let (f, inst) = &corpus.items[id];
        let (path, _, file) = &corpus.files[*f];
        let case = file.cases()[inst.case_index].1;
        println!("##### {} ({}:{}, expect {})", inst.name, path.display(), case.line, case.expectation.keyword());
        let mut trace = String::new();
        let o = run::run_instance(case, inst.kind, lazy.as_ref(), Some(&mut trace));
        print!("{trace}");
        println!("=== result: {} — {}\n", o.class.name(), o.reason);
    }
    if let Some(Some(Ok(g))) = lazy.as_ref().map(|l| l.initialized()) {
        println!("adapter: {}", gpu::describe(&g.info));
    }
    ExitCode::SUCCESS
}

fn cmd_count(paths: &[String]) -> ExitCode {
    let paths: Vec<PathBuf> = if paths.is_empty() {
        default_corpus()
    } else {
        paths.iter().map(PathBuf::from).collect()
    };
    let files = match collect_test_files(&paths) {
        Ok(files) => files,
        Err(e) => {
            eprintln!("error: {}", e);
            return ExitCode::FAILURE;
        }
    };
    let mut total = Summary::default();
    let mut errors = 0;
    for path in &files {
        match parse_file(path) {
            Ok(file) => {
                let s = Summary::of(&file);
                println!("{}: {}", path.display(), s);
                total.add(&s);
            }
            Err(e) => {
                eprintln!("error: {}", e);
                errors += 1;
            }
        }
    }
    println!("total: {} files: {}", files.len(), total);
    if errors > 0 {
        eprintln!("{} file(s) failed to parse", errors);
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn cmd_adapters() -> ExitCode {
    let list = gpu::adapters();
    if list.is_empty() {
        println!("no adapters");
    }
    for info in &list {
        println!("{}", gpu::describe(info));
    }
    match gpu::Gpu::new(None) {
        Ok(g) => println!("default choice: {}", gpu::describe(&g.info)),
        Err(e) => println!("default choice: none ({e})"),
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("run") => cmd_run(&args[1..]),
        Some("dump") => cmd_dump(&args[1..]),
        Some("count") => cmd_count(&args[1..]),
        Some("adapters") => cmd_adapters(),
        Some("__worker") => worker(&args[1..]),
        Some("-h") | Some("--help") | Some("help") | None => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some(_) => cmd_count(&args),
    }
}
