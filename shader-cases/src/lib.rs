//! dEQP shader-library `.test` files: data model, parser and template
//! expansion. The grammar and expansion follow the WebGL port in
//! `deqp/modules/shared/glsShaderLibrary*.js` in the WebGL conformance suite.

use std::fs;
use std::path::{Path, PathBuf};

pub mod gpu;
pub mod model;
mod parser;
pub mod run;
pub mod specialize;

pub use model::*;
pub use parser::{parse, ParseError};

/// Files that duplicate the split `conversions_*` and `swizzles_*` files.
pub const DUPLICATE_FILES: [&str; 2] = ["conversions.test", "swizzles.test"];

/// The shader-library directories under `shader-cases/data`, copied from the
/// WebGL conformance suite.
pub fn default_corpus() -> Vec<PathBuf> {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
    ["gles2", "gles3"]
        .iter()
        .map(|api| data.join(api).join("shaders"))
        .collect()
}

/// Name prefix for the cases of one file: `gles2.constants` for
/// `.../gles2/shaders/constants.test`, else the file stem.
pub fn file_label(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let parent = path.parent();
    let api = parent
        .filter(|p| p.file_name().is_some_and(|n| n == "shaders"))
        .and_then(|p| p.parent())
        .and_then(|p| p.file_name());
    match api {
        Some(api) => format!("{}.{}", api.to_string_lossy(), stem),
        None => stem.into_owned(),
    }
}

/// Shell-style glob over the whole string: `*` matches any run of
/// characters (dots included), `?` one character.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some((pi, ti));
            pi += 1;
        } else if let Some((sp, st)) = star {
            pi = sp + 1;
            ti = st + 1;
            star = Some((sp, st + 1));
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|c| *c == '*')
}

/// A case filter: a pattern with `*` or `?` is a glob over the full name;
/// one without is a substring.
pub fn name_matches(pattern: &str, name: &str) -> bool {
    if pattern.contains(['*', '?']) {
        glob_match(pattern, name)
    } else {
        name.contains(pattern)
    }
}

/// One runnable instance of a case in a parsed file.
#[derive(Clone, Debug)]
pub struct InstanceRef {
    /// `gles2.constants.group.case_vertex`.
    pub name: String,
    /// `gles2.constants`.
    pub file: String,
    /// `gles2.constants.group` (first-level group, or the file for top-level cases).
    pub group: String,
    pub case_index: usize,
    pub kind: CaseKind,
}

pub fn instances(label: &str, file: &TestFile) -> Vec<InstanceRef> {
    let mut out = Vec::new();
    for (case_index, (path, case)) in file.cases().into_iter().enumerate() {
        let mut prefix = label.to_string();
        for g in &path {
            prefix += ".";
            prefix += g;
        }
        let group = match path.first() {
            Some(g) => format!("{label}.{g}"),
            None => label.to_string(),
        };
        for (name, kind) in case.instances() {
            out.push(InstanceRef {
                name: format!("{prefix}.{name}"),
                file: label.to_string(),
                group: group.clone(),
                case_index,
                kind,
            });
        }
    }
    out
}

#[cfg(test)]
mod name_tests {
    use super::*;

    #[test]
    fn globs() {
        assert!(glob_match("gles2.*", "gles2.constants.a"));
        assert!(glob_match("*float*_vertex", "gles2.x.float_input_vertex"));
        assert!(!glob_match("*_vertex", "gles2.x.float_input_fragment"));
        assert!(glob_match("a?c", "abc"));
        assert!(name_matches("constants", "gles2.constants.a"));
        assert_eq!(
            file_label(Path::new("/x/gles3/shaders/swizzles_vec2.test")),
            "gles3.swizzles_vec2"
        );
    }
}

#[derive(Debug)]
pub enum FileError {
    Io(PathBuf, std::io::Error),
    Parse(PathBuf, ParseError),
}

impl std::fmt::Display for FileError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            FileError::Io(path, e) => write!(f, "{}: {}", path.display(), e),
            FileError::Parse(path, e) => write!(f, "{}:{}: {}", path.display(), e.line, e.message),
        }
    }
}

impl std::error::Error for FileError {}

pub fn parse_file(path: &Path) -> Result<TestFile, FileError> {
    let text = fs::read_to_string(path).map_err(|e| FileError::Io(path.to_owned(), e))?;
    parse(&text).map_err(|e| FileError::Parse(path.to_owned(), e))
}

/// Expands each path: files are kept, directories contribute their `.test`
/// files recursively. The result is sorted within each directory.
pub fn collect_test_files(paths: &[PathBuf]) -> std::io::Result<Vec<PathBuf>> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
        let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
            .map(|e| e.map(|e| e.path()))
            .collect::<Result<_, _>>()?;
        entries.sort();
        for path in entries {
            if path.is_dir() {
                walk(&path, out)?;
            } else if path.extension().is_some_and(|e| e == "test") {
                out.push(path);
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    for path in paths {
        if path.is_dir() {
            walk(path, &mut out)?;
        } else {
            out.push(path.clone());
        }
    }
    Ok(out)
}

/// Case counts for one or more files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Summary {
    pub groups: usize,
    /// `case ... end` blocks.
    pub cases: usize,
    /// Runnable instances: a `both` case counts twice.
    pub instances: usize,
    /// Case blocks per expectation, indexed like `Expectation::ALL`.
    pub by_expectation: [usize; 5],
}

impl Summary {
    pub fn of(file: &TestFile) -> Summary {
        let mut s = Summary {
            groups: file.group_count(),
            ..Summary::default()
        };
        for (_, case) in file.cases() {
            s.cases += 1;
            s.instances += case.instances().len();
            let i = Expectation::ALL
                .iter()
                .position(|e| *e == case.expectation)
                .unwrap();
            s.by_expectation[i] += 1;
        }
        s
    }

    pub fn add(&mut self, other: &Summary) {
        self.groups += other.groups;
        self.cases += other.cases;
        self.instances += other.instances;
        for (a, b) in self.by_expectation.iter_mut().zip(other.by_expectation) {
            *a += b;
        }
    }

    pub fn expectation_count(&self, e: Expectation) -> usize {
        self.by_expectation[Expectation::ALL.iter().position(|x| *x == e).unwrap()]
    }
}

impl std::fmt::Display for Summary {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "{} groups, {} cases ({} instances)",
            self.groups, self.cases, self.instances
        )?;
        let parts: Vec<String> = Expectation::ALL
            .iter()
            .zip(self.by_expectation)
            .filter(|(_, n)| *n > 0)
            .map(|(e, n)| format!("{} {}", e.keyword(), n))
            .collect();
        write!(f, " [{}]", parts.join(", "))
    }
}
