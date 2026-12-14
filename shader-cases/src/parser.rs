//! Parser for the dEQP shader-library `.test` format, following the WebGL
//! port's `glsShaderLibrary.js` token for token.

use std::fmt;

use crate::model::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for ParseError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Eof,
    Str,
    ShaderSource,
    Int,
    Float,
    Word,
    Symbol,
}

#[derive(Clone, Copy, Debug)]
struct Token<'a> {
    kind: Kind,
    text: &'a str,
    pos: usize,
}

const KEYWORDS: &[&str] = &[
    "true", "false", "desc", "expect", "group", "case", "end", "values", "both", "vertex",
    "fragment", "uniform", "input", "output", "version",
];

fn is_whitespace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\r' | b'\n')
}

fn is_case_name_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.')
}

struct Parser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    tok: Token<'a>,
    newlines: Vec<usize>,
}

type Result<T> = std::result::Result<T, ParseError>;

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Result<Self> {
        let mut p = Parser {
            input,
            bytes: input.as_bytes(),
            pos: 0,
            newlines: input
                .bytes()
                .enumerate()
                .filter(|&(_, c)| c == b'\n')
                .map(|(i, _)| i)
                .collect(),
            tok: Token {
                kind: Kind::Eof,
                text: "",
                pos: 0,
            },
        };
        p.advance()?;
        Ok(p)
    }

    fn at(&self, i: usize) -> u8 {
        self.bytes.get(i).copied().unwrap_or(0)
    }

    fn line_of(&self, pos: usize) -> usize {
        1 + self.newlines.partition_point(|&nl| nl < pos)
    }

    fn error_at<T>(&self, pos: usize, message: impl Into<String>) -> Result<T> {
        Err(ParseError {
            line: self.line_of(pos),
            message: message.into(),
        })
    }

    fn error<T>(&self, message: impl Into<String>) -> Result<T> {
        self.error_at(self.tok.pos, message)
    }

    fn advance(&mut self) -> Result<()> {
        let b = self.bytes;
        loop {
            while self.pos < b.len() && is_whitespace(b[self.pos]) {
                self.pos += 1;
            }
            if self.at(self.pos) == b'#' {
                while self.pos < b.len() && b[self.pos] != b'\n' && b[self.pos] != b'\r' {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }

        let start = self.pos;
        if start >= b.len() {
            self.tok = Token {
                kind: Kind::Eof,
                text: "<EOF>",
                pos: start,
            };
            return Ok(());
        }

        let c = b[start];
        let mut end = start + 1;
        let kind = if c.is_ascii_alphabetic() {
            while end < b.len() && is_case_name_char(b[end]) {
                end += 1;
            }
            Kind::Word
        } else if c.is_ascii_digit() {
            end = start;
            while self.at(end).is_ascii_digit() {
                end += 1;
            }
            if self.at(end) == b'.' {
                end += 1;
                while self.at(end).is_ascii_digit() {
                    end += 1;
                }
                if matches!(self.at(end), b'e' | b'E') {
                    end += 1;
                    if matches!(self.at(end), b'+' | b'-') {
                        end += 1;
                    }
                    if !self.at(end).is_ascii_digit() {
                        return self.error_at(start, "malformed float exponent");
                    }
                    while self.at(end).is_ascii_digit() {
                        end += 1;
                    }
                }
                Kind::Float
            } else {
                Kind::Int
            }
        } else if c == b'"' && self.at(start + 1) == b'"' {
            end = start + 2;
            while !(self.at(end) == b'"' && self.at(end + 1) == b'"') {
                if end >= b.len() {
                    return self.error_at(start, "unterminated shader source");
                }
                end += if b[end] == b'\\' { 2 } else { 1 };
            }
            end += 2;
            Kind::ShaderSource
        } else if c == b'"' || c == b'\'' {
            while self.at(end) != c {
                if end >= b.len() {
                    return self.error_at(start, "unterminated string");
                }
                end += if b[end] == b'\\' { 2 } else { 1 };
            }
            end += 1;
            Kind::Str
        } else if c.is_ascii() {
            Kind::Symbol
        } else {
            return self.error_at(start, "unexpected non-ASCII character");
        };

        self.pos = end;
        self.tok = Token {
            kind,
            text: &self.input[start..end],
            pos: start,
        };
        Ok(())
    }

    fn is_word(&self, word: &str) -> bool {
        self.tok.kind == Kind::Word && self.tok.text == word
    }

    fn is_identifier(&self) -> bool {
        self.tok.kind == Kind::Word && !KEYWORDS.contains(&self.tok.text)
    }

    fn is_symbol(&self, s: &str) -> bool {
        self.tok.kind == Kind::Symbol && self.tok.text == s
    }

    fn expect_word(&mut self, word: &str) -> Result<()> {
        if !self.is_word(word) {
            return self.error(format!("expected '{}', found '{}'", word, self.tok.text));
        }
        self.advance()
    }

    fn expect_symbol(&mut self, s: &str) -> Result<()> {
        if !self.is_symbol(s) {
            return self.error(format!("expected '{}', found '{}'", s, self.tok.text));
        }
        self.advance()
    }

    fn string_literal(&mut self) -> Result<String> {
        if self.tok.kind != Kind::Str {
            return self.error(format!("expected string, found '{}'", self.tok.text));
        }
        let text = self.tok.text;
        let s = unescape(&text[1..text.len() - 1]);
        self.advance()?;
        Ok(s)
    }

    fn parse_nodes(&mut self, top_level: bool) -> Result<Vec<Node>> {
        let mut nodes = Vec::new();
        loop {
            if self.is_word("case") {
                nodes.push(Node::Case(self.parse_case()?));
            } else if self.is_word("group") {
                nodes.push(Node::Group(self.parse_group()?));
            } else if (top_level && self.tok.kind == Kind::Eof)
                || (!top_level && self.is_word("end"))
            {
                return Ok(nodes);
            } else {
                let place = if top_level {
                    "at top level"
                } else {
                    "in group"
                };
                return self.error(format!("unexpected token '{}' {}", self.tok.text, place));
            }
        }
    }

    fn parse_group(&mut self) -> Result<Group> {
        let line = self.line_of(self.tok.pos);
        self.expect_word("group")?;
        if self.tok.kind == Kind::Eof {
            return self.error("expected group name");
        }
        let name = self.tok.text.to_string();
        self.advance()?;
        let description = self.string_literal()?;
        let children = self.parse_nodes(false)?;
        self.expect_word("end")?;
        Ok(Group {
            name,
            description,
            children,
            line,
        })
    }

    fn parse_case(&mut self) -> Result<Case> {
        let case_pos = self.tok.pos;
        self.expect_word("case")?;
        if self.tok.kind == Kind::Eof {
            return self.error("expected case name");
        }
        let name = self.tok.text.to_string();
        self.advance()?;

        let mut version = GlslVersion::Es100;
        let mut expectation = Expectation::Pass;
        let mut description = None;
        let mut value_blocks = Vec::new();
        let mut both = None;
        let mut vertex = None;
        let mut fragment = None;

        loop {
            if self.is_word("end") {
                break;
            } else if self.is_word("desc") {
                self.advance()?;
                description = Some(self.string_literal()?);
            } else if self.is_word("expect") {
                self.advance()?;
                if !self.is_identifier() {
                    return self.error(format!("expected expectation, found '{}'", self.tok.text));
                }
                expectation = match Expectation::from_keyword(self.tok.text) {
                    Some(e) => e,
                    None => return self.error(format!("invalid expectation '{}'", self.tok.text)),
                };
                self.advance()?;
            } else if self.is_word("values") {
                value_blocks.push(self.parse_value_block()?);
            } else if self.is_word("both") || self.is_word("vertex") || self.is_word("fragment") {
                let which = self.tok.text;
                self.advance()?;
                if self.tok.kind != Kind::ShaderSource {
                    return self
                        .error(format!("expected shader source, found '{}'", self.tok.text));
                }
                let text = self.tok.text;
                let source = shader_source(&text[2..text.len() - 2]);
                self.advance()?;
                match which {
                    "both" => both = Some(source),
                    "vertex" => vertex = Some(source),
                    _ => fragment = Some(source),
                }
            } else if self.is_word("require") {
                // VK-GL-CTS only (`full_glsl_es_100_support` and similar);
                // the requirement is not checked.
                self.advance()?;
                if !self.is_identifier() {
                    return self.error(format!("expected requirement, found '{}'", self.tok.text));
                }
                self.advance()?;
            } else if self.is_word("version") {
                self.advance()?;
                if self.tok.kind != Kind::Int {
                    return self.error(format!(
                        "expected version number, found '{}'",
                        self.tok.text
                    ));
                }
                let number: u32 = match self.tok.text.parse() {
                    Ok(n) => n,
                    Err(_) => return self.error("version number out of range"),
                };
                self.advance()?;
                let mut es = false;
                if self.is_identifier() {
                    es = self.tok.text == "es";
                    if !es {
                        return self.error(format!("unknown version suffix '{}'", self.tok.text));
                    }
                    self.advance()?;
                }
                version = match GlslVersion::from_number(number, es) {
                    Some(v) => v,
                    None => return self.error(format!("unknown GLSL version {}", number)),
                };
            } else {
                return self.error(format!("unexpected token '{}' in case", self.tok.text));
            }
        }
        self.expect_word("end")?;

        let sources = match (both, vertex, fragment) {
            (Some(both), None, None) => Sources::Both(both),
            (None, Some(vertex), Some(fragment)) => Sources::Separate { vertex, fragment },
            (Some(_), _, _) => {
                return self.error_at(
                    case_pos,
                    format!("case '{}' mixes both with vertex/fragment", name),
                )
            }
            _ => {
                return self.error_at(
                    case_pos,
                    format!("case '{}' needs both, or vertex and fragment", name),
                )
            }
        };

        Ok(Case {
            name,
            description,
            version,
            expectation,
            value_blocks,
            sources,
            line: self.line_of(case_pos),
        })
    }

    fn parse_value_block(&mut self) -> Result<ValueBlock> {
        let block_pos = self.tok.pos;
        self.expect_word("values")?;
        self.expect_symbol("{")?;
        let mut values = Vec::new();
        loop {
            let storage = if self.is_word("uniform") {
                Storage::Uniform
            } else if self.is_word("input") {
                Storage::Input
            } else if self.is_word("output") {
                Storage::Output
            } else if self.is_symbol("}") {
                break;
            } else {
                return self.error(format!(
                    "unexpected token '{}' in values block",
                    self.tok.text
                ));
            };
            self.advance()?;
            values.push(self.parse_value(storage)?);
        }
        self.expect_symbol("}")?;

        let mut array_length = 1;
        for v in &values {
            if v.array_length > 1 {
                if array_length != 1 && array_length != v.array_length {
                    return self.error_at(
                        block_pos,
                        format!(
                            "value '{}' has {} entries, others have {}",
                            v.name, v.array_length, array_length
                        ),
                    );
                }
                array_length = v.array_length;
            }
        }
        Ok(ValueBlock {
            values,
            array_length,
        })
    }

    fn parse_value(&mut self, storage: Storage) -> Result<Value> {
        let data_type = match (self.tok.kind, DataType::from_name(self.tok.text)) {
            (Kind::Word, Some(t)) => t,
            _ => return self.error(format!("expected value type, found '{}'", self.tok.text)),
        };
        self.advance()?;

        let name = if self.is_identifier() {
            let n = self.tok.text.to_string();
            self.advance()?;
            n
        } else if self.tok.kind == Kind::Str {
            self.string_literal()?
        } else {
            return self.error(format!("expected value name, found '{}'", self.tok.text));
        };

        self.expect_symbol("=")?;

        let mut elements = match data_type.scalar_type() {
            ScalarType::Float => Elements::Float(Vec::new()),
            ScalarType::Int => Elements::Int(Vec::new()),
            ScalarType::Uint => Elements::Uint(Vec::new()),
            ScalarType::Bool => Elements::Bool(Vec::new()),
        };
        let mut array_length = 0;
        if self.is_symbol("[") {
            self.advance()?;
            loop {
                self.parse_value_element(data_type, &mut elements)?;
                array_length += 1;
                if self.is_symbol("]") {
                    break;
                } else if self.is_symbol("|") {
                    self.advance()?;
                } else {
                    return self.error(format!(
                        "unexpected token '{}' in value list",
                        self.tok.text
                    ));
                }
            }
            self.advance()?;
        } else {
            self.parse_value_element(data_type, &mut elements)?;
            array_length = 1;
        }
        self.expect_symbol(";")?;

        Ok(Value {
            storage,
            data_type,
            name,
            array_length,
            elements,
        })
    }

    fn parse_value_element(&mut self, data_type: DataType, out: &mut Elements) -> Result<()> {
        let size = data_type.scalar_size();
        if size > 1 {
            if !self.is_word(data_type.name()) {
                return self.error(format!(
                    "expected '{}' constructor, found '{}'",
                    data_type.name(),
                    self.tok.text
                ));
            }
            self.advance()?;
            self.expect_symbol("(")?;
        }
        for i in 0..size {
            match out {
                Elements::Float(v) => {
                    let negative = self.eat_minus()?;
                    if self.tok.kind != Kind::Float {
                        return self
                            .error(format!("expected float literal, found '{}'", self.tok.text));
                    }
                    let x: f64 = match self.tok.text.parse() {
                        Ok(x) => x,
                        Err(_) => return self.error("bad float literal"),
                    };
                    v.push((if negative { -x } else { x }) as f32);
                    self.advance()?;
                }
                Elements::Int(v) => {
                    let x = self.signed_int()?;
                    match i32::try_from(x) {
                        Ok(x) => v.push(x),
                        Err(_) => return self.error("int literal out of range"),
                    }
                }
                Elements::Uint(v) => {
                    let x = self.signed_int()?;
                    match u32::try_from(x) {
                        Ok(x) => v.push(x),
                        Err(_) => return self.error("uint literal out of range"),
                    }
                }
                Elements::Bool(v) => {
                    if self.is_word("true") {
                        v.push(true);
                    } else if self.is_word("false") {
                        v.push(false);
                    } else {
                        return self.error(format!("expected bool, found '{}'", self.tok.text));
                    }
                    self.advance()?;
                }
            }
            if i + 1 != size {
                self.expect_symbol(",")?;
            }
        }
        if size > 1 {
            self.expect_symbol(")")?;
        }
        Ok(())
    }

    fn eat_minus(&mut self) -> Result<bool> {
        if self.is_symbol("-") {
            self.advance()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn signed_int(&mut self) -> Result<i64> {
        let negative = self.eat_minus()?;
        if self.tok.kind != Kind::Int {
            return self.error(format!("expected int literal, found '{}'", self.tok.text));
        }
        let x: i64 = match self.tok.text.parse() {
            Ok(x) => x,
            Err(_) => return self.error("int literal out of range"),
        };
        self.advance()?;
        Ok(if negative { -x } else { x })
    }
}

/// `\n` and `\t` become newline and tab; any other escaped character stands
/// for itself.
fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(other) => out.push(other),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Drops leading blank lines, unescapes, then removes the first line's
/// indentation (tab counts as 4) from every line.
fn shader_source(inner: &str) -> String {
    let leading_ws = inner.len() - inner.trim_start_matches(is_ws_char).len();
    let trimmed = match inner[..leading_ws].rfind('\n') {
        Some(nl) => &inner[nl + 1..],
        None => inner,
    };
    remove_extra_indentation(&unescape(trimmed))
}

fn is_ws_char(c: char) -> bool {
    c.is_ascii_whitespace() || c == '\x0b'
}

fn remove_extra_indentation(s: &str) -> String {
    let lines: Vec<&str> = split_lines(s);
    let indent_width = |c: char| if c == '\t' { 4 } else { 1 };
    let num_indent: usize = lines
        .first()
        .map(|l| {
            l.chars()
                .take_while(|&c| c == ' ' || c == '\t')
                .map(indent_width)
                .sum()
        })
        .unwrap_or(0);
    let mut out = Vec::with_capacity(lines.len());
    for line in lines {
        let mut removed = 0;
        let mut start = 0;
        for c in line.chars() {
            if removed >= num_indent || !(c == ' ' || c == '\t') {
                break;
            }
            removed += indent_width(c);
            start += 1;
        }
        out.push(&line[start..]);
    }
    out.join("\n")
}

fn split_lines(s: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let b = s.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'\r' => {
                lines.push(&s[start..i]);
                i += if b.get(i + 1) == Some(&b'\n') { 2 } else { 1 };
                start = i;
            }
            b'\n' => {
                lines.push(&s[start..i]);
                i += 1;
                start = i;
            }
            _ => i += 1,
        }
    }
    lines.push(&s[start..]);
    lines
}

/// Parses the text of one `.test` file.
pub fn parse(input: &str) -> Result<TestFile> {
    let mut parser = Parser::new(input)?;
    let nodes = parser.parse_nodes(true)?;
    Ok(TestFile { nodes })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_indentation_and_escapes() {
        let src =
            shader_source("\n\t\t\t#version 300 es\n\t\t\t#define A a \\\\ b\n\t\t\t\tx;\n\t\t");
        assert_eq!(src, "#version 300 es\n#define A a \\ b\n\tx;\n");
    }

    #[test]
    fn leading_blank_lines_dropped() {
        assert_eq!(shader_source("  \n\n    a\n      b\n  "), "a\n  b\n");
    }

    #[test]
    fn indentation_counts_tabs_as_four() {
        assert_eq!(remove_extra_indentation("\tx\n    y\n  z"), "x\ny\nz");
    }

    #[test]
    fn full_case() {
        let text = r#"
# comment
group g "Group"
    case c-1.x
        version 300 es
        desc "a \"quoted\" desc"
        expect pass
        values
        {
            input vec2 in0 = [ vec2(1.0, -2.5) | vec2(0.0, 1.0e2) ];
            uniform int u = -3;
            output bool "out0" = [ true | false ];
            uniform float val.a = 1.0;
        }
        both ""
            #version 300 es
            ${DECLARATIONS}
            void main() { ${OUTPUT} }
        ""
    end
end
case top
    expect link_fail
    vertex ""
        void main() {}
    ""
    fragment ""
        void main() {}
    ""
end
"#;
        let file = parse(text).unwrap();
        assert_eq!(file.group_count(), 1);
        let cases = file.cases();
        assert_eq!(cases.len(), 2);
        let (path, c) = &cases[0];
        assert_eq!(path, &vec!["g"]);
        assert_eq!(c.name, "c-1.x");
        assert_eq!(c.line, 4);
        assert_eq!(c.version, GlslVersion::Es300);
        assert_eq!(c.description.as_deref(), Some("a \"quoted\" desc"));
        let block = &c.value_blocks[0];
        assert_eq!(block.array_length, 2);
        assert_eq!(
            block.values[0].elements,
            Elements::Float(vec![1.0, -2.5, 0.0, 100.0])
        );
        assert_eq!(block.values[0].entry(1), Elements::Float(vec![0.0, 100.0]));
        assert_eq!(block.values[1].elements, Elements::Int(vec![-3]));
        assert_eq!(block.values[1].entry(1), Elements::Int(vec![-3]));
        assert_eq!(block.values[2].name, "out0");
        assert_eq!(block.values[3].name, "val.a");
        assert_eq!(
            c.sources,
            Sources::Both("#version 300 es\n${DECLARATIONS}\nvoid main() { ${OUTPUT} }\n".into())
        );
        assert_eq!(c.instances().len(), 2);
        assert_eq!(cases[1].1.expectation, Expectation::LinkFail);
        assert_eq!(cases[1].1.version, GlslVersion::Es100);
    }

    #[test]
    fn errors_report_line() {
        let err = parse("group g \"G\"\n  case c\n    expect maybe\n  end\nend\n").unwrap_err();
        assert_eq!(err.line, 3);
        let err = parse("case c\n values { input vec2 x = [ vec2(1.0, 2.0) | vec2(1, 2) ]; }\n")
            .unwrap_err();
        assert_eq!(err.line, 2);
        let err = parse("case c\n both \"\"\n x\n\"\"\n").unwrap_err();
        assert_eq!(err.line, 5);
    }
}
