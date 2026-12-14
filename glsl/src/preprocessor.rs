//! GLSL ES preprocessor: `#version`, `#extension`, macros, conditionals,
//! `#line`, `#pragma`, producing a token stream with source locations.

use std::collections::HashMap;

use crate::diag::{err, warning, DResult, Diag};
use crate::{CompileOptions, Extension, ExtensionSet, ShaderVersion, Stage};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Punct {
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Dot,
    Comma,
    Semicolon,
    Colon,
    Question,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Lt,
    Gt,
    Le,
    Ge,
    EqEq,
    Ne,
    Assign,
    Bang,
    Tilde,
    Amp,
    Pipe,
    Caret,
    AndAnd,
    OrOr,
    XorXor,
    Shl,
    Shr,
    Inc,
    Dec,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
    ModAssign,
    ShlAssign,
    ShrAssign,
    AndAssign,
    OrAssign,
    XorAssign,
    Hash,
    HashHash,
}

const PUNCTS: &[(&str, Punct)] = &[
    ("<<=", Punct::ShlAssign),
    (">>=", Punct::ShrAssign),
    ("++", Punct::Inc),
    ("--", Punct::Dec),
    ("<<", Punct::Shl),
    (">>", Punct::Shr),
    ("<=", Punct::Le),
    (">=", Punct::Ge),
    ("==", Punct::EqEq),
    ("!=", Punct::Ne),
    ("&&", Punct::AndAnd),
    ("||", Punct::OrOr),
    ("^^", Punct::XorXor),
    ("+=", Punct::AddAssign),
    ("-=", Punct::SubAssign),
    ("*=", Punct::MulAssign),
    ("/=", Punct::DivAssign),
    ("%=", Punct::ModAssign),
    ("&=", Punct::AndAssign),
    ("|=", Punct::OrAssign),
    ("^=", Punct::XorAssign),
    ("##", Punct::HashHash),
    ("(", Punct::LParen),
    (")", Punct::RParen),
    ("[", Punct::LBracket),
    ("]", Punct::RBracket),
    ("{", Punct::LBrace),
    ("}", Punct::RBrace),
    (".", Punct::Dot),
    (",", Punct::Comma),
    (";", Punct::Semicolon),
    (":", Punct::Colon),
    ("?", Punct::Question),
    ("+", Punct::Plus),
    ("-", Punct::Minus),
    ("*", Punct::Star),
    ("/", Punct::Slash),
    ("%", Punct::Percent),
    ("<", Punct::Lt),
    (">", Punct::Gt),
    ("=", Punct::Assign),
    ("!", Punct::Bang),
    ("~", Punct::Tilde),
    ("&", Punct::Amp),
    ("|", Punct::Pipe),
    ("^", Punct::Caret),
    ("#", Punct::Hash),
];

impl Punct {
    pub fn as_str(self) -> &'static str {
        PUNCTS.iter().find(|(_, p)| *p == self).map(|(s, _)| *s).unwrap_or("?")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    Ident(String),
    /// A preprocessing number, validated by the parser.
    Number(String),
    Punct(Punct),
    Invalid(char),
}

impl TokenKind {
    pub fn text(&self) -> String {
        match self {
            TokenKind::Ident(s) | TokenKind::Number(s) => s.clone(),
            TokenKind::Punct(p) => p.as_str().to_string(),
            TokenKind::Invalid(c) => c.to_string(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub line: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Behavior {
    Require,
    Enable,
    Warn,
    Disable,
}

#[derive(Clone, Debug)]
pub struct Preprocessed {
    pub tokens: Vec<Token>,
    pub version: ShaderVersion,
    /// Extensions enabled (`require`, `enable` or `warn`) at any point.
    pub enabled: ExtensionSet,
    pub invariant_all: bool,
    pub warnings: String,
}

const MAX_TOKENS: usize = 1 << 20;

#[derive(Clone, Debug)]
struct PpTok {
    kind: TokenKind,
    line: u32,
    space: bool,
    no_expand: bool,
}

impl PpTok {
    fn is_punct(&self, p: Punct) -> bool {
        self.kind == TokenKind::Punct(p)
    }

    fn ident(&self) -> Option<&str> {
        match &self.kind {
            TokenKind::Ident(s) => Some(s),
            _ => None,
        }
    }
}

struct LexLine {
    tokens: Vec<PpTok>,
    end_line: u32,
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Guesses the version before lexing, which only decides whether backslash
/// line continuation is enabled (ESSL 3.00).
fn sniff_version_300(src: &str) -> bool {
    let mut s = src;
    loop {
        s = s.trim_start_matches([' ', '\t', '\r', '\n', '\x0b', '\x0c']);
        if let Some(rest) = s.strip_prefix("//") {
            s = rest.find('\n').map_or("", |i| &rest[i..]);
        } else if let Some(rest) = s.strip_prefix("/*") {
            s = rest.find("*/").map_or("", |i| &rest[i + 2..]);
        } else {
            break;
        }
    }
    let Some(rest) = s.strip_prefix('#') else {
        return false;
    };
    let rest = rest.trim_start_matches([' ', '\t']);
    let Some(rest) = rest.strip_prefix("version") else {
        return false;
    };
    let rest = rest.trim_start_matches([' ', '\t']);
    rest.starts_with("300")
}

fn lex(src: &str, continuation: bool) -> DResult<Vec<LexLine>> {
    let mut chars: Vec<char> = Vec::with_capacity(src.len());
    let mut lines: Vec<u32> = Vec::with_capacity(src.len());
    {
        let raw: Vec<char> = src.chars().collect();
        let mut line = 1u32;
        let mut i = 0;
        while i < raw.len() {
            let c = raw[i];
            let nl_len = |j: usize| -> usize {
                match raw.get(j) {
                    Some('\n') => 1,
                    Some('\r') => {
                        if raw.get(j + 1) == Some(&'\n') {
                            2
                        } else {
                            1
                        }
                    }
                    _ => 0,
                }
            };
            if continuation && c == '\\' && nl_len(i + 1) > 0 {
                i += 1 + nl_len(i + 1);
                line += 1;
                continue;
            }
            let n = nl_len(i);
            if n > 0 {
                chars.push('\n');
                lines.push(line);
                line += 1;
                i += n;
                continue;
            }
            chars.push(c);
            lines.push(line);
            i += 1;
        }
        chars.push('\n');
        lines.push(line);
    }

    let mut out = Vec::new();
    let mut cur: Vec<PpTok> = Vec::new();
    let mut space = false;
    let mut i = 0;
    let n = chars.len();
    while i < n {
        let c = chars[i];
        let line = lines[i];
        if c == '\n' {
            out.push(LexLine {
                tokens: std::mem::take(&mut cur),
                end_line: line,
            });
            space = false;
            i += 1;
            continue;
        }
        if matches!(c, ' ' | '\t' | '\x0b' | '\x0c') {
            space = true;
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < n && chars[i + 1] == '/' {
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            space = true;
            continue;
        }
        if c == '/' && i + 1 < n && chars[i + 1] == '*' {
            let start_line = line;
            i += 2;
            loop {
                if i + 1 >= n {
                    return err(start_line, "unterminated comment");
                }
                if chars[i] == '*' && chars[i + 1] == '/' {
                    i += 2;
                    break;
                }
                i += 1;
            }
            space = true;
            continue;
        }
        let kind = if c.is_ascii_digit() || (c == '.' && i + 1 < n && chars[i + 1].is_ascii_digit())
        {
            let start = i;
            i += 1;
            while i < n {
                let d = chars[i];
                if (d == '+' || d == '-') && matches!(chars[i - 1], 'e' | 'E') {
                    i += 1;
                } else if is_ident_char(d) || d == '.' {
                    i += 1;
                } else {
                    break;
                }
            }
            TokenKind::Number(chars[start..i].iter().collect())
        } else if is_ident_start(c) {
            let start = i;
            while i < n && is_ident_char(chars[i]) {
                i += 1;
            }
            TokenKind::Ident(chars[start..i].iter().collect())
        } else {
            let mut found = None;
            for (s, p) in PUNCTS {
                let len = s.len();
                if i + len <= n && s.chars().zip(&chars[i..i + len]).all(|(a, b)| a == *b) {
                    found = Some((len, *p));
                    break;
                }
            }
            match found {
                Some((len, p)) => {
                    i += len;
                    TokenKind::Punct(p)
                }
                None => {
                    i += 1;
                    TokenKind::Invalid(c)
                }
            }
        };
        cur.push(PpTok {
            kind,
            line,
            space,
            no_expand: false,
        });
        space = false;
    }
    if !cur.is_empty() {
        out.push(LexLine {
            tokens: cur,
            end_line: *lines.last().unwrap_or(&1),
        });
    }
    Ok(out)
}

/// Parses an integer literal as the preprocessor sees it.
pub fn parse_int_literal(text: &str) -> Option<Result<u32, ()>> {
    let (digits, radix) = if let Some(h) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        (h, 16)
    } else if text.len() > 1 && text.starts_with('0') {
        (&text[1..], 8)
    } else {
        (text, 10)
    };
    if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
        return None;
    }
    Some(u32::from_str_radix(digits, radix).map_err(|_| ()))
}

#[derive(Clone, Debug)]
struct Macro {
    params: Option<Vec<String>>,
    body: Vec<PpTok>,
    predefined: bool,
}

struct Cond {
    parent_active: bool,
    active: bool,
    taken: bool,
    seen_else: bool,
}

struct Ctx {
    toks: Vec<PpTok>,
    pos: usize,
    macro_name: Option<String>,
}

struct Pp<'a> {
    opts: &'a CompileOptions,
    version: ShaderVersion,
    macros: HashMap<String, Macro>,
    cond: Vec<Cond>,
    line_offset: i64,
    file: i64,
    in_if: bool,
    out: Vec<Token>,
    pending: Vec<PpTok>,
    seen_anything: bool,
    seen_text: bool,
    enabled: ExtensionSet,
    invariant_all: bool,
    warnings: String,
}

fn extension_available(ext: Extension, version: ShaderVersion) -> bool {
    match ext {
        Extension::OesStandardDerivatives
        | Extension::ExtShaderTextureLod
        | Extension::ExtFragDepth
        | Extension::ExtDrawBuffers
        | Extension::OesEglImageExternal => version == ShaderVersion::Es100,
        Extension::OesEglImageExternalEssl3 => version == ShaderVersion::Es300,
        Extension::ExtBlendFuncExtended => true,
    }
}

impl<'a> Pp<'a> {
    fn active(&self) -> bool {
        self.cond.last().is_none_or(|c| c.active)
    }

    fn logical(&self, physical: u32) -> u32 {
        (physical as i64 + self.line_offset).clamp(0, u32::MAX as i64) as u32
    }

    fn define_builtin(&mut self, name: &str, value: &str) {
        self.macros.insert(
            name.to_string(),
            Macro {
                params: None,
                body: vec![PpTok {
                    kind: TokenKind::Number(value.to_string()),
                    line: 0,
                    space: false,
                    no_expand: false,
                }],
                predefined: true,
            },
        );
    }

    fn flush(&mut self) -> DResult<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let toks = std::mem::take(&mut self.pending);
        let expanded = self.expand(toks)?;
        for t in expanded {
            if let TokenKind::Invalid(c) = t.kind {
                return err(t.line, format!("invalid character '{}'", c.escape_default()));
            }
            self.out.push(Token {
                kind: t.kind,
                line: t.line,
            });
            if self.out.len() > MAX_TOKENS {
                return err(0, "shader too large");
            }
        }
        Ok(())
    }

    fn expand(&mut self, input: Vec<PpTok>) -> DResult<Vec<PpTok>> {
        let mut disabled = Vec::new();
        self.expand_with(input, &mut disabled, 0)
    }

    fn expand_with(
        &mut self,
        mut input: Vec<PpTok>,
        disabled: &mut Vec<String>,
        depth: u32,
    ) -> DResult<Vec<PpTok>> {
        if depth > 64 {
            return err(input.first().map_or(0, |t| t.line), "macro expansion too deep");
        }
        for t in &mut input {
            t.line = self.logical_once(t);
        }
        let mut stack = vec![Ctx {
            toks: input,
            pos: 0,
            macro_name: None,
        }];
        let base = disabled.len();
        let mut out = Vec::new();
        while let Some(mut tok) = next_tok(&mut stack, disabled, base) {
            if out.len() > MAX_TOKENS {
                return err(tok.line, "macro expansion too large");
            }
            let Some(name) = tok.ident().map(str::to_string) else {
                out.push(tok);
                continue;
            };
            if tok.no_expand {
                out.push(tok);
                continue;
            }
            if name == "defined" && self.in_if {
                out.push(tok);
                if let Some(mut n) = next_tok(&mut stack, disabled, base) {
                    if n.is_punct(Punct::LParen) {
                        out.push(n);
                        if let Some(mut id) = next_tok(&mut stack, disabled, base) {
                            id.no_expand = true;
                            out.push(id);
                        }
                    } else {
                        n.no_expand = true;
                        out.push(n);
                    }
                }
                continue;
            }
            if disabled.iter().any(|d| *d == name) {
                tok.no_expand = true;
                out.push(tok);
                continue;
            }
            if name == "__LINE__" {
                tok.kind = TokenKind::Number(tok.line.to_string());
                out.push(tok);
                continue;
            }
            if name == "__FILE__" {
                tok.kind = TokenKind::Number(self.file.to_string());
                out.push(tok);
                continue;
            }
            let Some(m) = self.macros.get(&name).cloned() else {
                out.push(tok);
                continue;
            };
            let mut line = tok.line;
            let replacement = match &m.params {
                None => m.body.clone(),
                Some(params) => {
                    if !peek_is_lparen(&stack) {
                        out.push(tok);
                        continue;
                    }
                    next_tok(&mut stack, disabled, base);
                    let mut args: Vec<Vec<PpTok>> = vec![Vec::new()];
                    let mut level = 0;
                    loop {
                        let Some(t) = next_tok(&mut stack, disabled, base) else {
                            return err(tok.line, format!("unterminated invocation of macro '{name}'"));
                        };
                        if t.is_punct(Punct::LParen) {
                            level += 1;
                        } else if t.is_punct(Punct::RParen) {
                            if level == 0 {
                                line = t.line;
                                break;
                            }
                            level -= 1;
                        } else if t.is_punct(Punct::Comma) && level == 0 {
                            args.push(Vec::new());
                            continue;
                        }
                        if let Some(last) = args.last_mut() {
                            last.push(t);
                        }
                    }
                    if params.is_empty() && args.len() == 1 && args[0].is_empty() {
                        args.clear();
                    }
                    if args.len() != params.len() {
                        return err(
                            tok.line,
                            format!(
                                "macro '{name}' expects {} arguments, got {}",
                                params.len(),
                                args.len()
                            ),
                        );
                    }
                    let mut expanded_args = Vec::new();
                    for a in args {
                        expanded_args.push(self.expand_with(a, disabled, depth + 1)?);
                    }
                    let mut body = Vec::new();
                    for b in &m.body {
                        if let Some(id) = b.ident() {
                            if let Some(i) = params.iter().position(|p| p == id) {
                                body.extend(expanded_args[i].iter().cloned());
                                continue;
                            }
                        }
                        body.push(b.clone());
                    }
                    body
                }
            };
            let replacement: Vec<PpTok> = replacement
                .into_iter()
                .map(|mut t| {
                    t.line = line;
                    t
                })
                .collect();
            disabled.push(name.clone());
            stack.push(Ctx {
                toks: replacement,
                pos: 0,
                macro_name: Some(name),
            });
        }
        disabled.truncate(base);
        Ok(out)
    }

    /// Converts a lexed token's physical line to a logical line, once: tokens
    /// coming from macro bodies already carry the invocation line.
    fn logical_once(&self, t: &PpTok) -> u32 {
        if t.line & PHYS_BIT != 0 {
            self.logical(t.line & !PHYS_BIT)
        } else {
            t.line
        }
    }

    fn run(&mut self, lines: Vec<LexLine>, stage: Stage) -> DResult<()> {
        let _ = stage;
        for line in lines {
            let is_directive = line.tokens.first().is_some_and(|t| t.is_punct(Punct::Hash));
            if is_directive {
                if self.active() {
                    self.flush()?;
                }
                self.directive(&line)?;
            } else if self.active() && !line.tokens.is_empty() {
                self.seen_anything = true;
                self.seen_text = true;
                self.pending.extend(line.tokens);
            }
        }
        if let Some(_c) = self.cond.last() {
            return err(self.out.last().map_or(0, |t| t.line), "unterminated conditional directive");
        }
        self.flush()
    }

    fn directive(&mut self, line: &LexLine) -> DResult<()> {
        let toks = &line.tokens;
        let l = self.logical(toks[0].line & !PHYS_BIT);
        let Some(name_tok) = toks.get(1) else {
            return Ok(());
        };
        let rest = &toks[2..];
        let name = match name_tok.ident() {
            Some(n) => n.to_string(),
            None => {
                if self.active() {
                    return err(l, format!("invalid directive '{}'", name_tok.kind.text()));
                }
                return Ok(());
            }
        };
        match name.as_str() {
            "if" | "ifdef" | "ifndef" => {
                if !self.active() {
                    self.cond.push(Cond {
                        parent_active: false,
                        active: false,
                        taken: true,
                        seen_else: false,
                    });
                    return Ok(());
                }
                self.seen_anything = true;
                let v = if name == "if" {
                    self.eval_if(rest, l)?
                } else {
                    let id = match rest.first().and_then(|t| t.ident()) {
                        Some(id) => id,
                        None => return err(l, format!("#{name} expects an identifier")),
                    };
                    if rest.len() > 1 {
                        return err(l, format!("unexpected tokens after #{name}"));
                    }
                    let d = self.macros.contains_key(id) || id == "__LINE__" || id == "__FILE__";
                    if name == "ifdef" {
                        d
                    } else {
                        !d
                    }
                };
                self.cond.push(Cond {
                    parent_active: true,
                    active: v,
                    taken: v,
                    seen_else: false,
                });
            }
            "elif" => {
                let Some(top) = self.cond.last() else {
                    return err(l, "#elif without #if");
                };
                if top.seen_else {
                    return err(l, "#elif after #else");
                }
                if !top.parent_active {
                    return Ok(());
                }
                if top.taken {
                    self.cond.last_mut().unwrap().active = false;
                    return Ok(());
                }
                self.cond.last_mut().unwrap().active = false;
                let v = self.eval_if(rest, l)?;
                let top = self.cond.last_mut().unwrap();
                top.active = v;
                top.taken = v;
            }
            "else" => {
                let Some(top) = self.cond.last_mut() else {
                    return err(l, "#else without #if");
                };
                if top.seen_else {
                    return err(l, "#else after #else");
                }
                top.seen_else = true;
                top.active = top.parent_active && !top.taken;
                top.taken = true;
                if top.parent_active && !rest.is_empty() {
                    return err(l, "unexpected tokens after #else");
                }
            }
            "endif" => {
                let Some(top) = self.cond.pop() else {
                    return err(l, "#endif without #if");
                };
                if top.parent_active && !rest.is_empty() {
                    return err(l, "unexpected tokens after #endif");
                }
            }
            _ if !self.active() => {}
            "version" => {
                if self.seen_anything {
                    return err(l, "#version must occur before anything else");
                }
                self.seen_anything = true;
                let num = match rest.first().map(|t| &t.kind) {
                    Some(TokenKind::Number(n)) => n.clone(),
                    _ => return err(l, "#version expects a version number"),
                };
                let profile = rest.get(1).and_then(|t| t.ident());
                let extra = match profile {
                    Some(_) => rest.len() > 2,
                    None => rest.len() > 1,
                };
                if extra || (profile.is_some() && profile != Some("es")) {
                    return err(l, "unexpected tokens after #version");
                }
                match (num.as_str(), profile) {
                    ("100", None) => self.version = ShaderVersion::Es100,
                    ("300", Some("es")) => self.version = ShaderVersion::Es300,
                    _ => {
                        return err(
                            l,
                            format!(
                                "version '{num}{}' is not supported",
                                profile.map_or(String::new(), |p| format!(" {p}"))
                            ),
                        )
                    }
                }
                let v = if self.version == ShaderVersion::Es300 { "300" } else { "100" };
                self.define_builtin("__VERSION__", v);
            }
            "define" => {
                self.seen_anything = true;
                self.define(rest, l)?;
            }
            "undef" => {
                self.seen_anything = true;
                let id = match rest.first().and_then(|t| t.ident()) {
                    Some(id) => id,
                    None => return err(l, "#undef expects an identifier"),
                };
                if rest.len() > 1 {
                    return err(l, "unexpected tokens after #undef");
                }
                if self.reserved(id) || self.macros.get(id).is_some_and(|m| m.predefined) {
                    return err(l, format!("cannot undefine predefined macro '{id}'"));
                }
                self.macros.remove(id);
            }
            "error" => {
                let msg: Vec<String> = rest.iter().map(|t| t.kind.text()).collect();
                return err(l, format!("#error {}", msg.join(" ")));
            }
            "pragma" => {
                self.seen_anything = true;
                let words: Vec<String> = rest.iter().map(|t| t.kind.text()).collect();
                if words == ["STDGL", "invariant", "(", "all", ")"] {
                    self.invariant_all = true;
                }
            }
            "extension" => {
                self.seen_anything = true;
                self.extension(rest, l)?;
            }
            "line" => {
                self.seen_anything = true;
                let expanded = self.expand(rest.to_vec())?;
                if expanded.is_empty() {
                    return err(l, "#line expects a line number");
                }
                let mut e = IfEval { toks: &expanded, pos: 0, line: l };
                let mut nums = vec![e.expr(0, true)?];
                if e.pos < expanded.len() {
                    nums.push(e.expr(0, true)?);
                }
                if e.pos < expanded.len() {
                    return err(l, "unexpected tokens after #line");
                }
                self.line_offset = nums[0] as i64 - (line.end_line as i64 + 1);
                if let Some(f) = nums.get(1) {
                    self.file = *f as i64;
                }
            }
            _ => return err(l, format!("invalid directive '#{name}'")),
        }
        Ok(())
    }

    fn define(&mut self, rest: &[PpTok], l: u32) -> DResult<()> {
        let name = match rest.first().and_then(|t| t.ident()) {
            Some(n) => n.to_string(),
            None => return err(l, "#define expects an identifier"),
        };
        if self.reserved(&name) || self.macros.get(&name).is_some_and(|m| m.predefined) {
            return err(l, format!("cannot define reserved macro name '{name}'"));
        }
        let mut i = 1;
        let params = if rest.get(1).is_some_and(|t| t.is_punct(Punct::LParen) && !t.space) {
            i = 2;
            let mut params: Vec<String> = Vec::new();
            if rest.get(i).is_some_and(|t| t.is_punct(Punct::RParen)) {
                i += 1;
            } else {
                loop {
                    let p = match rest.get(i).and_then(|t| t.ident()) {
                        Some(p) => p.to_string(),
                        None => return err(l, "invalid macro parameter list"),
                    };
                    if params.contains(&p) {
                        return err(l, format!("duplicate macro parameter '{p}'"));
                    }
                    params.push(p);
                    i += 1;
                    match rest.get(i) {
                        Some(t) if t.is_punct(Punct::Comma) => i += 1,
                        Some(t) if t.is_punct(Punct::RParen) => {
                            i += 1;
                            break;
                        }
                        _ => return err(l, "invalid macro parameter list"),
                    }
                }
            }
            Some(params)
        } else {
            None
        };
        let mut body: Vec<PpTok> = rest[i..].to_vec();
        for t in &mut body {
            t.line = 0;
        }
        if let Some(t) = body.first_mut() {
            t.space = false;
        }
        let m = Macro {
            params,
            body,
            predefined: false,
        };
        if let Some(old) = self.macros.get(&name) {
            let same = old.params == m.params
                && old.body.len() == m.body.len()
                && old
                    .body
                    .iter()
                    .zip(&m.body)
                    .all(|(a, b)| a.kind == b.kind && a.space == b.space);
            if !same {
                return err(l, format!("macro '{name}' redefined"));
            }
        }
        self.macros.insert(name, m);
        Ok(())
    }

    fn extension(&mut self, rest: &[PpTok], l: u32) -> DResult<()> {
        let name = match rest.first().and_then(|t| t.ident()) {
            Some(n) => n.to_string(),
            None => return err(l, "#extension expects an extension name"),
        };
        if !rest.get(1).is_some_and(|t| t.is_punct(Punct::Colon)) {
            return err(l, "#extension expects ':'");
        }
        let behavior = match rest.get(2).and_then(|t| t.ident()) {
            Some("require") => Behavior::Require,
            Some("enable") => Behavior::Enable,
            Some("warn") => Behavior::Warn,
            Some("disable") => Behavior::Disable,
            _ => return err(l, "#extension expects require, enable, warn or disable"),
        };
        if rest.len() > 3 {
            return err(l, "unexpected tokens after #extension");
        }
        if self.seen_text {
            return err(l, "#extension must occur before any non-preprocessor tokens");
        }
        if name == "all" {
            match behavior {
                Behavior::Require | Behavior::Enable => {
                    return err(l, "extension 'all' can only be used with warn or disable")
                }
                Behavior::Warn => {
                    for e in self.opts.extensions.iter() {
                        if extension_available(e, self.version) {
                            self.enabled.insert(e);
                        }
                    }
                }
                Behavior::Disable => self.enabled = ExtensionSet::empty(),
            }
            return Ok(());
        }
        let ext = Extension::from_name(&name)
            .filter(|e| self.opts.extensions.contains(*e) && extension_available(*e, self.version));
        match (ext, behavior) {
            (None, Behavior::Require) => err(l, format!("extension '{name}' is not supported")),
            (None, Behavior::Disable) => Ok(()),
            (None, _) => {
                self.warnings
                    .push_str(&warning(l, &format!("extension '{name}' is not supported")));
                Ok(())
            }
            (Some(e), Behavior::Disable) => {
                self.enabled.remove(e);
                Ok(())
            }
            (Some(e), _) => {
                self.enabled.insert(e);
                Ok(())
            }
        }
    }

    fn webgl(&self) -> bool {
        self.opts.mode == crate::SpecMode::WebGl
    }

    fn reserved(&self, name: &str) -> bool {
        is_reserved_macro_name(name) && (self.webgl() || name != "defined")
    }

    fn resolve_defined(&self, toks: &[PpTok], l: u32) -> DResult<Vec<PpTok>> {
        let mut resolved = Vec::new();
        let mut i = 0;
        while i < toks.len() {
            let t = &toks[i];
            if t.ident() == Some("defined") {
                let (id, next) = match (toks.get(i + 1), toks.get(i + 2), toks.get(i + 3)) {
                    (Some(a), _, _) if a.ident().is_some() => (a.ident().unwrap(), i + 2),
                    (Some(a), Some(b), Some(c))
                        if a.is_punct(Punct::LParen) && b.ident().is_some() =>
                    {
                        if !c.is_punct(Punct::RParen) {
                            return err(l, "expected ')' after defined");
                        }
                        (b.ident().unwrap(), i + 4)
                    }
                    _ => return err(l, "'defined' expects an identifier"),
                };
                let d = self.macros.contains_key(id) || id == "__LINE__" || id == "__FILE__";
                resolved.push(PpTok {
                    kind: TokenKind::Number(if d { "1" } else { "0" }.to_string()),
                    line: t.line,
                    space: true,
                    no_expand: true,
                });
                i = next;
            } else {
                resolved.push(t.clone());
                i += 1;
            }
        }
        Ok(resolved)
    }

    fn eval_if(&mut self, rest: &[PpTok], l: u32) -> DResult<bool> {
        if rest.is_empty() {
            return err(l, "#if with no expression");
        }
        let resolved = self.resolve_defined(rest, l)?;
        let user_defined = self.macros.remove("defined");
        self.in_if = true;
        let expanded = self.expand(resolved);
        self.in_if = false;
        if let Some(m) = user_defined {
            self.macros.insert("defined".to_string(), m);
        }
        let mut expanded = expanded?;
        if expanded.iter().any(|t| t.ident() == Some("defined")) {
            if self.webgl() {
                return err(l, "'defined' produced by macro expansion in #if");
            }
            expanded = self.resolve_defined(&expanded, l)?;
        }
        let mut e = IfEval { toks: &expanded, pos: 0, line: l };
        let v = e.expr(0, true)?;
        if e.pos < expanded.len() {
            return err(l, format!("unexpected token '{}' in #if", expanded[e.pos].kind.text()));
        }
        Ok(v != 0)
    }
}

/// Lines of lexed tokens are physical until converted; this bit marks them.
const PHYS_BIT: u32 = 1 << 31;

fn is_reserved_macro_name(name: &str) -> bool {
    name.starts_with("GL_")
        || matches!(name, "defined" | "__LINE__" | "__FILE__" | "__VERSION__")
}

fn next_tok(stack: &mut Vec<Ctx>, disabled: &mut Vec<String>, base: usize) -> Option<PpTok> {
    loop {
        let top = stack.last_mut()?;
        if top.pos < top.toks.len() {
            top.pos += 1;
            return Some(top.toks[top.pos - 1].clone());
        }
        let ctx = stack.pop()?;
        if ctx.macro_name.is_some() && disabled.len() > base {
            disabled.pop();
        }
        if stack.is_empty() {
            return None;
        }
    }
}

fn peek_is_lparen(stack: &[Ctx]) -> bool {
    for ctx in stack.iter().rev() {
        if let Some(t) = ctx.toks.get(ctx.pos) {
            return t.is_punct(Punct::LParen);
        }
    }
    false
}

struct IfEval<'t> {
    toks: &'t [PpTok],
    pos: usize,
    line: u32,
}

impl IfEval<'_> {
    fn peek_binop(&self) -> Option<(Punct, u8)> {
        let TokenKind::Punct(p) = self.toks.get(self.pos)?.kind else {
            return None;
        };
        let prec = match p {
            Punct::OrOr => 1,
            Punct::AndAnd => 2,
            Punct::Pipe => 3,
            Punct::Caret => 4,
            Punct::Amp => 5,
            Punct::EqEq | Punct::Ne => 6,
            Punct::Lt | Punct::Gt | Punct::Le | Punct::Ge => 7,
            Punct::Shl | Punct::Shr => 8,
            Punct::Plus | Punct::Minus => 9,
            Punct::Star | Punct::Slash | Punct::Percent => 10,
            _ => return None,
        };
        Some((p, prec))
    }

    fn expr(&mut self, min: u8, eval: bool) -> DResult<i32> {
        let mut lhs = self.unary(eval)?;
        while let Some((op, prec)) = self.peek_binop() {
            if prec <= min {
                break;
            }
            self.pos += 1;
            let rhs_eval = match op {
                Punct::AndAnd => eval && lhs != 0,
                Punct::OrOr => eval && lhs == 0,
                _ => eval,
            };
            let rhs = self.expr(prec, rhs_eval)?;
            lhs = match op {
                Punct::OrOr => ((lhs != 0) || (rhs != 0)) as i32,
                Punct::AndAnd => ((lhs != 0) && (rhs != 0)) as i32,
                Punct::Pipe => lhs | rhs,
                Punct::Caret => lhs ^ rhs,
                Punct::Amp => lhs & rhs,
                Punct::EqEq => (lhs == rhs) as i32,
                Punct::Ne => (lhs != rhs) as i32,
                Punct::Lt => (lhs < rhs) as i32,
                Punct::Gt => (lhs > rhs) as i32,
                Punct::Le => (lhs <= rhs) as i32,
                Punct::Ge => (lhs >= rhs) as i32,
                Punct::Shl => lhs.wrapping_shl(rhs as u32),
                Punct::Shr => lhs.wrapping_shr(rhs as u32),
                Punct::Plus => lhs.wrapping_add(rhs),
                Punct::Minus => lhs.wrapping_sub(rhs),
                Punct::Star => lhs.wrapping_mul(rhs),
                Punct::Slash | Punct::Percent => {
                    if rhs == 0 {
                        if eval {
                            return err(self.line, "division by zero in #if");
                        }
                        0
                    } else if op == Punct::Slash {
                        lhs.wrapping_div(rhs)
                    } else {
                        lhs.wrapping_rem(rhs)
                    }
                }
                _ => 0,
            };
        }
        Ok(lhs)
    }

    fn unary(&mut self, eval: bool) -> DResult<i32> {
        let Some(t) = self.toks.get(self.pos) else {
            return err(self.line, "unexpected end of #if expression");
        };
        self.pos += 1;
        match &t.kind {
            TokenKind::Punct(Punct::Plus) => self.unary(eval),
            TokenKind::Punct(Punct::Minus) => Ok(self.unary(eval)?.wrapping_neg()),
            TokenKind::Punct(Punct::Tilde) => Ok(!self.unary(eval)?),
            TokenKind::Punct(Punct::Bang) => Ok((self.unary(eval)? == 0) as i32),
            TokenKind::Punct(Punct::LParen) => {
                let v = self.expr(0, eval)?;
                if !self.toks.get(self.pos).is_some_and(|t| t.is_punct(Punct::RParen)) {
                    return err(self.line, "expected ')' in #if expression");
                }
                self.pos += 1;
                Ok(v)
            }
            TokenKind::Number(n) => match parse_int_literal(n) {
                Some(Ok(v)) => Ok(v as i32),
                Some(Err(())) => err(self.line, format!("integer overflow in '{n}'")),
                None => err(self.line, format!("invalid integer '{n}' in #if")),
            },
            TokenKind::Ident(id) => {
                if eval {
                    err(self.line, format!("undefined identifier '{id}' in #if"))
                } else {
                    Ok(0)
                }
            }
            k => err(self.line, format!("unexpected token '{}' in #if", k.text())),
        }
    }
}

pub fn preprocess(source: &str, stage: Stage, opts: &CompileOptions) -> Result<Preprocessed, Diag> {
    let mut lines = lex(source, sniff_version_300(source))?;
    for line in &mut lines {
        for t in &mut line.tokens {
            t.line |= PHYS_BIT;
        }
    }
    let mut pp = Pp {
        opts,
        version: ShaderVersion::Es100,
        macros: HashMap::new(),
        cond: Vec::new(),
        line_offset: 0,
        file: 0,
        in_if: false,
        out: Vec::new(),
        pending: Vec::new(),
        seen_anything: false,
        seen_text: false,
        enabled: ExtensionSet::empty(),
        invariant_all: false,
        warnings: String::new(),
    };
    pp.define_builtin("__VERSION__", "100");
    pp.define_builtin("GL_ES", "1");
    pp.define_builtin("GL_FRAGMENT_PRECISION_HIGH", "1");
    for e in Extension::ALL {
        if opts.extensions.contains(*e) {
            pp.define_builtin(e.name(), "1");
        }
    }
    pp.run(lines, stage)?;
    if pp.version == ShaderVersion::Es300 {
        for e in [
            Extension::OesStandardDerivatives,
            Extension::ExtShaderTextureLod,
            Extension::ExtFragDepth,
            Extension::ExtDrawBuffers,
            Extension::OesEglImageExternal,
        ] {
            pp.enabled.remove(e);
        }
    }
    Ok(Preprocessed {
        tokens: pp.out,
        version: pp.version,
        enabled: pp.enabled,
        invariant_all: pp.invariant_all,
        warnings: pp.warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pp(src: &str) -> Result<Vec<String>, Diag> {
        preprocess(src, Stage::Fragment, &CompileOptions::default())
            .map(|p| p.tokens.iter().map(|t| t.kind.text()).collect())
    }

    #[test]
    fn object_and_function_macros() {
        assert_eq!(
            pp("#define A (1 + 2)\n#define F(x, y) x * y\nF(A, 3)").unwrap(),
            ["(", "1", "+", "2", ")", "*", "3"]
        );
    }

    #[test]
    fn conditionals() {
        assert_eq!(pp("#if 1 || X\na\n#else\nb\n#endif").unwrap(), ["a"]);
        assert!(pp("#if X\na\n#endif").is_err());
        assert_eq!(pp("#if 0\n#foo\n#elif 2 > 1\nb\n#endif").unwrap(), ["b"]);
        assert!(pp("#if 1\n").is_err());
        assert!(pp("#endif\n").is_err());
    }

    #[test]
    fn line_directive() {
        let p = preprocess("#line 10\na\n__LINE__", Stage::Vertex, &CompileOptions::default()).unwrap();
        assert_eq!(p.tokens[0].line, 10);
        assert_eq!(p.tokens[1].kind, TokenKind::Number("11".into()));
    }

    #[test]
    fn version() {
        let p = preprocess("#version 300 es\nx", Stage::Vertex, &CompileOptions::default()).unwrap();
        assert_eq!(p.version, ShaderVersion::Es300);
        assert!(pp("x\n#version 100\n").is_err());
        assert!(pp("#version 300\n").is_err());
    }

    #[test]
    fn recursion_is_blocked() {
        assert_eq!(pp("#define A A B\n#define B A\nA").unwrap(), ["A", "A"]);
    }
}
