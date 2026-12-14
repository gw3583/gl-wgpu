use std::fmt;

/// A compile or link error at a source line (0 when there is no line).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diag {
    pub line: u32,
    pub message: String,
}

impl Diag {
    pub fn new(line: u32, message: impl Into<String>) -> Diag {
        Diag {
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for Diag {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "ERROR: 0:{}: {}", self.line, self.message)
    }
}

pub type DResult<T> = Result<T, Diag>;

pub fn err<T>(line: u32, message: impl Into<String>) -> DResult<T> {
    Err(Diag::new(line, message))
}

pub fn warning(line: u32, message: &str) -> String {
    format!("WARNING: 0:{line}: {message}\n")
}
