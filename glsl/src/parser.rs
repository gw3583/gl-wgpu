//! ESSL 1.00 and 3.00 grammars, from preprocessed tokens to an AST with spans.

use std::collections::HashMap;

use crate::ast::*;
use crate::diag::{err, DResult};
use crate::preprocessor::{Punct, Token, TokenKind};
use crate::types::{Precision, Scalar, Type};
use crate::{Extension, ExtensionSet, GlType, ShaderVersion};

const MAX_DEPTH: u32 = 200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kw {
    Const,
    Uniform,
    Attribute,
    Varying,
    Layout,
    Centroid,
    Flat,
    Smooth,
    Break,
    Continue,
    Do,
    For,
    While,
    Switch,
    Case,
    Default,
    If,
    Else,
    In,
    Out,
    InOut,
    True,
    False,
    Invariant,
    Discard,
    Return,
    Struct,
    Precision,
    Lowp,
    Mediump,
    Highp,
}

enum Word {
    Ident,
    Kw(Kw),
    Type(Type),
    Reserved,
}

const RESERVED_COMMON: &[&str] = &[
    "asm", "class", "union", "enum", "typedef", "template", "this", "goto", "inline", "noinline",
    "volatile", "public", "static", "extern", "external", "interface", "long", "short", "double",
    "half", "fixed", "unsigned", "superp", "input", "output", "hvec2", "hvec3", "hvec4", "dvec2",
    "dvec3", "dvec4", "fvec2", "fvec3", "fvec4", "sampler1D", "sampler1DShadow", "sampler2DRect",
    "sampler3DRect", "sampler2DRectShadow", "sizeof", "cast", "namespace", "using",
];

const RESERVED_100: &[&str] = &["packed", "switch", "default", "flat", "sampler3D", "sampler2DShadow"];

/// Reserved in WebGL 2 (as in early ESSL 3.00 revisions) but not in the
/// current ESSL 3.00 specification.
const RESERVED_300_WEBGL: &[&str] = &["image1DShadow", "image2DShadow", "image1DArrayShadow", "image2DArrayShadow"];

const RESERVED_300: &[&str] = &[
    "attribute", "varying", "coherent", "restrict", "readonly", "writeonly", "resource",
    "atomic_uint", "noperspective", "patch", "sample", "subroutine", "common", "partition",
    "active", "filter", "image1D", "image2D", "image3D", "imageCube", "iimage1D", "iimage2D",
    "iimage3D", "iimageCube", "uimage1D", "uimage2D", "uimage3D", "uimageCube", "image1DArray",
    "image2DArray", "iimage1DArray", "iimage2DArray", "uimage1DArray", "uimage2DArray",
    "imageBuffer",
    "iimageBuffer", "uimageBuffer", "sampler1DArray", "sampler1DArrayShadow", "isampler1D",
    "isampler1DArray", "usampler1D", "usampler1DArray", "isampler2DRect", "usampler2DRect",
    "samplerBuffer", "isamplerBuffer", "usamplerBuffer", "sampler2DMS", "isampler2DMS",
    "usampler2DMS", "sampler2DMSArray", "isampler2DMSArray", "usampler2DMSArray",
];

fn basic_type(text: &str, es3: bool) -> Option<Type> {
    use Scalar::*;
    let t = match text {
        "void" => Type::Void,
        "float" => Type::FLOAT,
        "int" => Type::INT,
        "bool" => Type::BOOL,
        "vec2" => Type::Vector(Float, 2),
        "vec3" => Type::Vector(Float, 3),
        "vec4" => Type::Vector(Float, 4),
        "ivec2" => Type::Vector(Int, 2),
        "ivec3" => Type::Vector(Int, 3),
        "ivec4" => Type::Vector(Int, 4),
        "bvec2" => Type::Vector(Bool, 2),
        "bvec3" => Type::Vector(Bool, 3),
        "bvec4" => Type::Vector(Bool, 4),
        "mat2" => Type::Matrix(2, 2),
        "mat3" => Type::Matrix(3, 3),
        "mat4" => Type::Matrix(4, 4),
        "sampler2D" => Type::Sampler(GlType::Sampler2D),
        "samplerCube" => Type::Sampler(GlType::SamplerCube),
        _ if !es3 => return None,
        "uint" => Type::UINT,
        "uvec2" => Type::Vector(Uint, 2),
        "uvec3" => Type::Vector(Uint, 3),
        "uvec4" => Type::Vector(Uint, 4),
        "mat2x2" => Type::Matrix(2, 2),
        "mat3x3" => Type::Matrix(3, 3),
        "mat4x4" => Type::Matrix(4, 4),
        "mat2x3" => Type::Matrix(2, 3),
        "mat2x4" => Type::Matrix(2, 4),
        "mat3x2" => Type::Matrix(3, 2),
        "mat3x4" => Type::Matrix(3, 4),
        "mat4x2" => Type::Matrix(4, 2),
        "mat4x3" => Type::Matrix(4, 3),
        "sampler3D" => Type::Sampler(GlType::Sampler3D),
        "sampler2DShadow" => Type::Sampler(GlType::Sampler2DShadow),
        "samplerCubeShadow" => Type::Sampler(GlType::SamplerCubeShadow),
        "sampler2DArray" => Type::Sampler(GlType::Sampler2DArray),
        "sampler2DArrayShadow" => Type::Sampler(GlType::Sampler2DArrayShadow),
        "isampler2D" => Type::Sampler(GlType::IntSampler2D),
        "isampler3D" => Type::Sampler(GlType::IntSampler3D),
        "isamplerCube" => Type::Sampler(GlType::IntSamplerCube),
        "isampler2DArray" => Type::Sampler(GlType::IntSampler2DArray),
        "usampler2D" => Type::Sampler(GlType::UnsignedIntSampler2D),
        "usampler3D" => Type::Sampler(GlType::UnsignedIntSampler3D),
        "usamplerCube" => Type::Sampler(GlType::UnsignedIntSamplerCube),
        "usampler2DArray" => Type::Sampler(GlType::UnsignedIntSampler2DArray),
        _ => return None,
    };
    Some(t)
}

fn classify(text: &str, version: ShaderVersion, exts: ExtensionSet, webgl: bool) -> Word {
    let es3 = version == ShaderVersion::Es300;
    if text == "samplerExternalOES"
        && (exts.contains(Extension::OesEglImageExternal)
            || exts.contains(Extension::OesEglImageExternalEssl3))
    {
        return Word::Type(Type::Sampler(GlType::SamplerExternalOes));
    }
    if let Some(t) = basic_type(text, es3) {
        return Word::Type(t);
    }
    let kw = match text {
        "const" => Kw::Const,
        "uniform" => Kw::Uniform,
        "break" => Kw::Break,
        "continue" => Kw::Continue,
        "do" => Kw::Do,
        "for" => Kw::For,
        "while" => Kw::While,
        "if" => Kw::If,
        "else" => Kw::Else,
        "in" => Kw::In,
        "out" => Kw::Out,
        "inout" => Kw::InOut,
        "true" => Kw::True,
        "false" => Kw::False,
        "invariant" => Kw::Invariant,
        "discard" => Kw::Discard,
        "return" => Kw::Return,
        "struct" => Kw::Struct,
        "precision" => Kw::Precision,
        "lowp" => Kw::Lowp,
        "mediump" => Kw::Mediump,
        "highp" => Kw::Highp,
        "attribute" if !es3 => Kw::Attribute,
        "varying" if !es3 => Kw::Varying,
        "layout" if es3 => Kw::Layout,
        "centroid" if es3 => Kw::Centroid,
        "flat" if es3 => Kw::Flat,
        "smooth" if es3 => Kw::Smooth,
        "switch" if es3 => Kw::Switch,
        "case" if es3 => Kw::Case,
        "default" if es3 => Kw::Default,
        _ => {
            if RESERVED_COMMON.contains(&text)
                || (!es3 && RESERVED_100.contains(&text))
                || (es3 && RESERVED_300.contains(&text))
                || (es3 && webgl && RESERVED_300_WEBGL.contains(&text))
            {
                return Word::Reserved;
            }
            return Word::Ident;
        }
    };
    Word::Kw(kw)
}

pub struct Parser<'a> {
    toks: &'a [Token],
    pos: usize,
    version: ShaderVersion,
    exts: ExtensionSet,
    webgl: bool,
    /// Innermost last; `true` marks a type (struct) name.
    scopes: Vec<HashMap<String, bool>>,
    depth: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum QualRank {
    Invariant,
    Interp,
    Layout,
    Centroid,
    Storage,
    Param,
    Precision,
}

impl<'a> Parser<'a> {
    pub fn new(toks: &'a [Token], version: ShaderVersion, exts: ExtensionSet) -> Self {
        Parser {
            toks,
            pos: 0,
            version,
            exts,
            webgl: false,
            scopes: vec![HashMap::new()],
            depth: 0,
        }
    }

    fn es3(&self) -> bool {
        self.version == ShaderVersion::Es300
    }

    fn line(&self) -> Line {
        self.toks
            .get(self.pos)
            .or_else(|| self.toks.last())
            .map_or(1, |t| t.line)
    }

    fn peek_kind(&self, k: usize) -> Option<&TokenKind> {
        self.toks.get(self.pos + k).map(|t| &t.kind)
    }

    fn is_punct_at(&self, k: usize, p: Punct) -> bool {
        self.peek_kind(k) == Some(&TokenKind::Punct(p))
    }

    fn is_punct(&self, p: Punct) -> bool {
        self.is_punct_at(0, p)
    }

    fn eat_punct(&mut self, p: Punct) -> bool {
        if self.is_punct(p) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn unexpected<T>(&self) -> DResult<T> {
        match self.toks.get(self.pos) {
            None => err(self.line(), "syntax error: unexpected end of file"),
            Some(t) => err(t.line, format!("syntax error: unexpected '{}'", t.kind.text())),
        }
    }

    fn expect_punct(&mut self, p: Punct) -> DResult<()> {
        if self.eat_punct(p) {
            Ok(())
        } else {
            match self.toks.get(self.pos) {
                None => err(
                    self.line(),
                    format!("syntax error: expected '{}' at end of file", p.as_str()),
                ),
                Some(t) => err(
                    t.line,
                    format!(
                        "syntax error: expected '{}', found '{}'",
                        p.as_str(),
                        t.kind.text()
                    ),
                ),
            }
        }
    }

    fn word_at(&self, k: usize) -> Option<Word> {
        match self.peek_kind(k)? {
            TokenKind::Ident(s) => Some(classify(s, self.version, self.exts, self.webgl)),
            _ => None,
        }
    }

    fn kw_at(&self, k: usize) -> Option<Kw> {
        match self.word_at(k) {
            Some(Word::Kw(kw)) => Some(kw),
            _ => None,
        }
    }

    fn is_kw(&self, kw: Kw) -> bool {
        self.kw_at(0) == Some(kw)
    }

    fn eat_kw(&mut self, kw: Kw) -> bool {
        if self.is_kw(kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn check_reserved(&self) -> DResult<()> {
        if let Some(TokenKind::Ident(s)) = self.peek_kind(0) {
            if matches!(classify(s, self.version, self.exts, self.webgl), Word::Reserved) {
                return err(self.line(), format!("'{s}' is a reserved keyword"));
            }
        }
        Ok(())
    }

    /// An identifier that is not a keyword or type name.
    fn ident_at(&self, k: usize) -> Option<&'a str> {
        match self.toks.get(self.pos + k).map(|t| &t.kind) {
            Some(TokenKind::Ident(s)) if matches!(classify(s, self.version, self.exts, self.webgl), Word::Ident) => {
                Some(s.as_str())
            }
            _ => None,
        }
    }

    fn is_type_name(&self, name: &str) -> bool {
        for scope in self.scopes.iter().rev() {
            if let Some(t) = scope.get(name) {
                return *t;
            }
        }
        false
    }

    fn expect_ident(&mut self) -> DResult<String> {
        self.check_reserved()?;
        match self.ident_at(0) {
            Some(s) => {
                self.pos += 1;
                Ok(s.to_string())
            }
            None => match self.toks.get(self.pos) {
                None => err(self.line(), "syntax error: expected identifier at end of file"),
                Some(t) => err(
                    t.line,
                    format!("syntax error: expected identifier, found '{}'", t.kind.text()),
                ),
            },
        }
    }

    fn declare(&mut self, name: &str, is_type: bool) {
        if let Some(s) = self.scopes.last_mut() {
            s.insert(name.to_string(), is_type);
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn enter(&mut self) -> DResult<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return err(self.line(), "nesting too deep");
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    /// Whether a type specifier starts here.
    fn at_type(&self) -> bool {
        match self.word_at(0) {
            Some(Word::Type(_)) | Some(Word::Kw(Kw::Struct)) => true,
            Some(Word::Ident) => match self.peek_kind(0) {
                Some(TokenKind::Ident(s)) => self.is_type_name(s),
                _ => false,
            },
            _ => false,
        }
    }

    fn at_qualifier(&self) -> bool {
        matches!(
            self.kw_at(0),
            Some(
                Kw::Const
                    | Kw::Uniform
                    | Kw::Attribute
                    | Kw::Varying
                    | Kw::Layout
                    | Kw::Centroid
                    | Kw::Flat
                    | Kw::Smooth
                    | Kw::In
                    | Kw::Out
                    | Kw::InOut
                    | Kw::Invariant
                    | Kw::Lowp
                    | Kw::Mediump
                    | Kw::Highp
            )
        )
    }

    pub fn parse(mut self) -> DResult<TranslationUnit> {
        let mut decls = Vec::new();
        while self.pos < self.toks.len() {
            decls.push(self.external_decl()?);
        }
        Ok(TranslationUnit { decls })
    }

    fn external_decl(&mut self) -> DResult<ExternalDecl> {
        let line = self.line();
        if self.eat_punct(Punct::Semicolon) {
            return Ok(ExternalDecl::Decl(Declaration::Vars {
                ty: FullType {
                    quals: Qualifiers::default(),
                    spec: TypeSpec {
                        name: TypeName::Basic(Type::Void),
                        array: None,
                        line,
                    },
                },
                vars: Vec::new(),
                line,
            }));
        }
        if let Some(d) = self.declaration_head(true)? {
            return Ok(d);
        }
        self.unexpected()
    }

    /// Parses qualifiers and decides between the declaration forms. Returns a
    /// function definition only when `global`.
    fn declaration_head(&mut self, global: bool) -> DResult<Option<ExternalDecl>> {
        let line = self.line();
        if self.eat_kw(Kw::Precision) {
            let precision = match self.precision_kw() {
                Some(p) => p,
                None => return self.unexpected(),
            };
            let ty = self.type_spec(false)?;
            self.expect_punct(Punct::Semicolon)?;
            return Ok(Some(ExternalDecl::Decl(Declaration::Precision {
                precision,
                ty,
                line,
            })));
        }
        let quals = self.qualifiers(false)?;
        if !quals.is_empty() && self.is_punct(Punct::Semicolon) {
            self.pos += 1;
            return Ok(Some(ExternalDecl::Decl(Declaration::DefaultLayout { quals, line })));
        }
        if quals.invariant
            && quals.storage.is_none()
            && quals.interp.is_none()
            && quals.precision.is_none()
            && !quals.has_layout
            && self.ident_at(0).is_some()
            && !self.at_type()
        {
            let mut names = Vec::new();
            loop {
                let l = self.line();
                names.push((self.expect_ident()?, l));
                if !self.eat_punct(Punct::Comma) {
                    break;
                }
            }
            self.expect_punct(Punct::Semicolon)?;
            return Ok(Some(ExternalDecl::Decl(Declaration::Invariant { names, line })));
        }
        if quals.storage.is_some()
            && self.ident_at(0).is_some()
            && !self.at_type()
            && self.is_punct_at(1, Punct::LBrace)
        {
            if !self.es3() {
                return err(line, "interface blocks are not supported in GLSL ES 1.00");
            }
            let name = self.expect_ident()?;
            self.pos += 1;
            let fields = self.field_decls()?;
            let instance = if let Some(_) = self.ident_at(0) {
                let n = self.expect_ident()?;
                let arr = self.array_spec()?;
                Some((n, arr))
            } else {
                None
            };
            self.expect_punct(Punct::Semicolon)?;
            if let Some((n, _)) = &instance {
                self.declare(n, false);
            }
            return Ok(Some(ExternalDecl::Decl(Declaration::Block {
                quals,
                name,
                fields,
                instance,
                line,
            })));
        }
        if !self.at_type() {
            if quals.is_empty() {
                return Ok(None);
            }
            self.check_reserved()?;
            return self.unexpected();
        }
        let spec = self.type_spec(true)?;
        let ty = FullType { quals, spec };
        if self.ident_at(0).is_some() && self.is_punct_at(1, Punct::LParen) {
            let name = self.expect_ident()?;
            self.pos += 1;
            let proto = self.function_proto_rest(ty, name, line)?;
            if self.eat_punct(Punct::Semicolon) {
                return Ok(Some(ExternalDecl::Decl(Declaration::Prototype(proto))));
            }
            if !global {
                return err(line, "function definitions are not allowed here");
            }
            if !self.is_punct(Punct::LBrace) {
                return self.unexpected();
            }
            self.pos += 1;
            self.push_scope();
            for p in &proto.params {
                if let Some(n) = &p.name {
                    self.declare(n, false);
                }
            }
            let body = self.statements_until_rbrace();
            self.pop_scope();
            let body = body?;
            let end_line = self.toks.get(self.pos.saturating_sub(1)).map_or(line, |t| t.line);
            return Ok(Some(ExternalDecl::Function(FunctionDef {
                proto,
                body,
                end_line,
            })));
        }
        let vars = self.init_declarators()?;
        self.expect_punct(Punct::Semicolon)?;
        Ok(Some(ExternalDecl::Decl(Declaration::Vars { ty, vars, line })))
    }

    fn init_declarators(&mut self) -> DResult<Vec<VarDecl>> {
        let mut vars = Vec::new();
        if self.is_punct(Punct::Semicolon) {
            return Ok(vars);
        }
        loop {
            let line = self.line();
            let name = self.expect_ident()?;
            let array = self.array_spec()?;
            let init = if self.eat_punct(Punct::Assign) {
                Some(self.assignment_expr()?)
            } else {
                None
            };
            self.declare(&name, false);
            vars.push(VarDecl {
                name,
                array,
                init,
                line,
            });
            if !self.eat_punct(Punct::Comma) {
                break;
            }
        }
        Ok(vars)
    }

    fn function_proto_rest(&mut self, ret: FullType, name: String, line: Line) -> DResult<FunctionProto> {
        let mut params = Vec::new();
        if self.word_at(0).is_some_and(|w| matches!(w, Word::Type(Type::Void)))
            && self.is_punct_at(1, Punct::RParen)
        {
            self.pos += 2;
            return Ok(FunctionProto {
                ret,
                name,
                params,
                line,
            });
        }
        if self.eat_punct(Punct::RParen) {
            return Ok(FunctionProto {
                ret,
                name,
                params,
                line,
            });
        }
        loop {
            let pline = self.line();
            let quals = self.qualifiers(true)?;
            if !self.at_type() {
                self.check_reserved()?;
                return self.unexpected();
            }
            let ty = self.type_spec(false)?;
            let (pname, array) = if self.ident_at(0).is_some() || matches!(self.word_at(0), Some(Word::Reserved)) {
                let n = self.expect_ident()?;
                (Some(n), self.array_spec()?)
            } else {
                (None, None)
            };
            params.push(ParamDecl {
                quals,
                ty,
                name: pname,
                array,
                line: pline,
            });
            if self.eat_punct(Punct::Comma) {
                continue;
            }
            self.expect_punct(Punct::RParen)?;
            break;
        }
        Ok(FunctionProto {
            ret,
            name,
            params,
            line,
        })
    }

    fn precision_kw(&mut self) -> Option<Precision> {
        let p = match self.kw_at(0)? {
            Kw::Lowp => Precision::Low,
            Kw::Mediump => Precision::Medium,
            Kw::Highp => Precision::High,
            _ => return None,
        };
        self.pos += 1;
        Some(p)
    }

    fn qualifiers(&mut self, param: bool) -> DResult<Qualifiers> {
        let mut q = Qualifiers {
            line: self.line(),
            ..Default::default()
        };
        let mut last: Option<QualRank> = None;
        loop {
            let line = self.line();
            let Some(kw) = self.kw_at(0) else { break };
            let rank = match kw {
                Kw::Invariant => QualRank::Invariant,
                Kw::Flat | Kw::Smooth => QualRank::Interp,
                Kw::Layout => QualRank::Layout,
                Kw::Centroid => QualRank::Centroid,
                Kw::Const | Kw::Uniform | Kw::Attribute | Kw::Varying => QualRank::Storage,
                Kw::In | Kw::Out | Kw::InOut => {
                    if param {
                        QualRank::Param
                    } else {
                        QualRank::Storage
                    }
                }
                Kw::Lowp | Kw::Mediump | Kw::Highp => QualRank::Precision,
                _ => break,
            };
            if let Some(l) = last {
                if rank <= l {
                    return err(line, "invalid qualifier order or repeated qualifier");
                }
            }
            last = Some(rank);
            self.pos += 1;
            match kw {
                Kw::Invariant => q.invariant = true,
                Kw::Flat => q.interp = Some(Interp::Flat),
                Kw::Smooth => q.interp = Some(Interp::Smooth),
                Kw::Centroid => q.centroid = true,
                Kw::Layout => {
                    q.has_layout = true;
                    self.expect_punct(Punct::LParen)?;
                    loop {
                        let l = self.line();
                        let name = match self.peek_kind(0) {
                            Some(TokenKind::Ident(s)) => s.clone(),
                            _ => return self.unexpected(),
                        };
                        self.pos += 1;
                        let value = if self.eat_punct(Punct::Assign) {
                            match self.peek_kind(0) {
                                Some(TokenKind::Number(n)) => {
                                    let n = n.clone();
                                    self.pos += 1;
                                    match parse_number(&n, self.version, l)? {
                                        ExprKind::IntLit { value, .. } => Some(value as i64),
                                        _ => return err(l, "layout qualifier value must be an integer"),
                                    }
                                }
                                _ => return err(l, "layout qualifier value must be an integer literal"),
                            }
                        } else {
                            None
                        };
                        q.layout.push(LayoutItem { name, value, line: l });
                        if self.eat_punct(Punct::Comma) {
                            continue;
                        }
                        self.expect_punct(Punct::RParen)?;
                        break;
                    }
                }
                Kw::Const => q.storage = Some(StorageQual::Const),
                Kw::Uniform => q.storage = Some(StorageQual::Uniform),
                Kw::Attribute => q.storage = Some(StorageQual::Attribute),
                Kw::Varying => q.storage = Some(StorageQual::Varying),
                Kw::In | Kw::Out | Kw::InOut => {
                    let s = match kw {
                        Kw::In => StorageQual::In,
                        Kw::Out => StorageQual::Out,
                        _ => StorageQual::InOut,
                    };
                    if param && q.storage == Some(StorageQual::Const) {
                        if s != StorageQual::In {
                            return err(line, "const cannot be combined with out or inout");
                        }
                        continue;
                    }
                    if !param && s == StorageQual::InOut {
                        return err(line, "inout is only allowed on function parameters");
                    }
                    q.storage = Some(s);
                }
                Kw::Lowp => q.precision = Some(Precision::Low),
                Kw::Mediump => q.precision = Some(Precision::Medium),
                Kw::Highp => q.precision = Some(Precision::High),
                _ => {}
            }
        }
        if q.centroid && !matches!(q.storage, Some(StorageQual::In | StorageQual::Out)) {
            return err(q.line, "centroid must be followed by in or out");
        }
        Ok(q)
    }

    fn type_spec(&mut self, allow_struct_def: bool) -> DResult<TypeSpec> {
        let line = self.line();
        let name = match self.word_at(0) {
            Some(Word::Type(t)) => {
                self.pos += 1;
                TypeName::Basic(t)
            }
            Some(Word::Kw(Kw::Struct)) => {
                self.pos += 1;
                let _ = allow_struct_def;
                let sname = if self.is_punct(Punct::LBrace) {
                    None
                } else {
                    Some(self.expect_ident()?)
                };
                self.expect_punct(Punct::LBrace)?;
                let fields = self.field_decls()?;
                if let Some(n) = &sname {
                    self.declare(n, true);
                }
                TypeName::Struct(Box::new(StructDecl {
                    name: sname,
                    fields,
                    line,
                }))
            }
            Some(Word::Ident) => match self.peek_kind(0) {
                Some(TokenKind::Ident(s)) if self.is_type_name(s) => {
                    let s = s.clone();
                    self.pos += 1;
                    TypeName::Named(s)
                }
                _ => return self.unexpected(),
            },
            Some(Word::Reserved) => {
                self.check_reserved()?;
                return self.unexpected();
            }
            _ => return self.unexpected(),
        };
        let array = self.array_spec()?;
        Ok(TypeSpec { name, array, line })
    }

    fn array_spec(&mut self) -> DResult<Option<ArraySpec>> {
        if !self.is_punct(Punct::LBracket) {
            return Ok(None);
        }
        self.pos += 1;
        if self.eat_punct(Punct::RBracket) {
            if !self.es3() {
                return err(self.line(), "unsized arrays are not supported in GLSL ES 1.00");
            }
            return self.after_array(ArraySpec::Unsized);
        }
        let e = self.conditional_expr()?;
        self.expect_punct(Punct::RBracket)?;
        self.after_array(ArraySpec::Sized(Box::new(e)))
    }

    fn after_array(&mut self, spec: ArraySpec) -> DResult<Option<ArraySpec>> {
        if self.is_punct(Punct::LBracket) {
            return err(self.line(), "arrays of arrays are not supported");
        }
        Ok(Some(spec))
    }

    /// `{` already consumed; parses through the closing `}`.
    fn field_decls(&mut self) -> DResult<Vec<FieldDecl>> {
        let mut fields = Vec::new();
        self.push_scope();
        let r = (|| {
            while !self.eat_punct(Punct::RBrace) {
                if self.pos >= self.toks.len() {
                    return self.unexpected();
                }
                let line = self.line();
                let quals = self.qualifiers(false)?;
                if !self.at_type() {
                    self.check_reserved()?;
                    return self.unexpected();
                }
                let ty = self.type_spec(true)?;
                let mut declarators = Vec::new();
                loop {
                    let l = self.line();
                    let n = self.expect_ident()?;
                    let a = self.array_spec()?;
                    declarators.push((n, a, l));
                    if !self.eat_punct(Punct::Comma) {
                        break;
                    }
                }
                self.expect_punct(Punct::Semicolon)?;
                fields.push(FieldDecl {
                    quals,
                    ty,
                    declarators,
                    line,
                });
            }
            Ok(())
        })();
        let inner = self.scopes.pop();
        if let Some(inner) = inner {
            for (k, v) in inner {
                if v {
                    self.declare(&k, true);
                }
            }
        }
        r?;
        Ok(fields)
    }

    fn statements_until_rbrace(&mut self) -> DResult<Vec<Stmt>> {
        let mut stmts = Vec::new();
        loop {
            if self.eat_punct(Punct::RBrace) {
                return Ok(stmts);
            }
            if self.pos >= self.toks.len() {
                return self.unexpected();
            }
            stmts.push(self.statement()?);
        }
    }

    fn statement(&mut self) -> DResult<Stmt> {
        self.enter()?;
        let r = self.statement_inner();
        self.leave();
        r
    }

    fn compound_or_simple(&mut self, new_scope: bool) -> DResult<Stmt> {
        if new_scope {
            self.push_scope();
        }
        let r = self.statement();
        if new_scope {
            self.pop_scope();
        }
        r
    }

    fn statement_inner(&mut self) -> DResult<Stmt> {
        let line = self.line();
        if self.eat_punct(Punct::LBrace) {
            self.push_scope();
            let r = self.statements_until_rbrace();
            self.pop_scope();
            return Ok(Stmt::Block(r?, line));
        }
        if self.eat_punct(Punct::Semicolon) {
            return Ok(Stmt::Empty(line));
        }
        match self.kw_at(0) {
            Some(Kw::If) => {
                self.pos += 1;
                self.expect_punct(Punct::LParen)?;
                let cond = self.expression()?;
                self.expect_punct(Punct::RParen)?;
                let then = Box::new(self.compound_or_simple(true)?);
                let els = if self.eat_kw(Kw::Else) {
                    Some(Box::new(self.compound_or_simple(true)?))
                } else {
                    None
                };
                return Ok(Stmt::If {
                    cond,
                    then,
                    els,
                    line,
                });
            }
            Some(Kw::Switch) => {
                self.pos += 1;
                self.expect_punct(Punct::LParen)?;
                let expr = self.expression()?;
                self.expect_punct(Punct::RParen)?;
                self.expect_punct(Punct::LBrace)?;
                self.push_scope();
                let body = self.statements_until_rbrace();
                self.pop_scope();
                return Ok(Stmt::Switch {
                    expr,
                    body: body?,
                    line,
                });
            }
            Some(Kw::Case) => {
                self.pos += 1;
                let e = self.expression()?;
                self.expect_punct(Punct::Colon)?;
                return Ok(Stmt::Case(e, line));
            }
            Some(Kw::Default) => {
                self.pos += 1;
                self.expect_punct(Punct::Colon)?;
                return Ok(Stmt::Default(line));
            }
            Some(Kw::While) => {
                self.pos += 1;
                self.expect_punct(Punct::LParen)?;
                self.push_scope();
                let r = (|| {
                    let cond = self.condition()?;
                    self.expect_punct(Punct::RParen)?;
                    let body = Box::new(self.loop_body()?);
                    Ok(Stmt::While { cond, body, line })
                })();
                self.pop_scope();
                return r;
            }
            Some(Kw::Do) => {
                self.pos += 1;
                let body = Box::new(self.compound_or_simple(true)?);
                if !self.eat_kw(Kw::While) {
                    return self.unexpected();
                }
                self.expect_punct(Punct::LParen)?;
                let cond = self.expression()?;
                self.expect_punct(Punct::RParen)?;
                self.expect_punct(Punct::Semicolon)?;
                return Ok(Stmt::DoWhile { body, cond, line });
            }
            Some(Kw::For) => {
                self.pos += 1;
                self.expect_punct(Punct::LParen)?;
                self.push_scope();
                let r = (|| {
                    let init = Box::new(self.simple_statement()?);
                    let cond = if self.is_punct(Punct::Semicolon) {
                        None
                    } else {
                        Some(self.condition()?)
                    };
                    self.expect_punct(Punct::Semicolon)?;
                    let step = if self.is_punct(Punct::RParen) {
                        None
                    } else {
                        Some(self.expression()?)
                    };
                    self.expect_punct(Punct::RParen)?;
                    let body = Box::new(self.loop_body()?);
                    Ok(Stmt::For {
                        init,
                        cond,
                        step,
                        body,
                        line,
                    })
                })();
                self.pop_scope();
                return r;
            }
            Some(Kw::Continue) => {
                self.pos += 1;
                self.expect_punct(Punct::Semicolon)?;
                return Ok(Stmt::Continue(line));
            }
            Some(Kw::Break) => {
                self.pos += 1;
                self.expect_punct(Punct::Semicolon)?;
                return Ok(Stmt::Break(line));
            }
            Some(Kw::Discard) => {
                self.pos += 1;
                self.expect_punct(Punct::Semicolon)?;
                return Ok(Stmt::Discard(line));
            }
            Some(Kw::Return) => {
                self.pos += 1;
                if self.eat_punct(Punct::Semicolon) {
                    return Ok(Stmt::Return(None, line));
                }
                let e = self.expression()?;
                self.expect_punct(Punct::Semicolon)?;
                return Ok(Stmt::Return(Some(e), line));
            }
            _ => {}
        }
        self.simple_statement()
    }

    /// Loop bodies share the scope opened for the loop header.
    fn loop_body(&mut self) -> DResult<Stmt> {
        let line = self.line();
        if self.eat_punct(Punct::LBrace) {
            let r = self.statements_until_rbrace()?;
            return Ok(Stmt::Block(r, line));
        }
        self.statement()
    }

    fn condition(&mut self) -> DResult<Condition> {
        let save = self.pos;
        if self.at_type() || self.at_qualifier() {
            let line = self.line();
            let quals = self.qualifiers(false)?;
            if self.at_type() {
                let spec = self.type_spec(false)?;
                if self.ident_at(0).is_some() && self.is_punct_at(1, Punct::Assign) {
                    let name = self.expect_ident()?;
                    self.pos += 1;
                    let init = self.assignment_expr()?;
                    self.declare(&name, false);
                    return Ok(Condition::Decl {
                        ty: FullType { quals, spec },
                        name,
                        init,
                        line,
                    });
                }
            }
            self.pos = save;
        }
        Ok(Condition::Expr(self.expression()?))
    }

    /// Declaration or expression statement, including the trailing `;`.
    fn simple_statement(&mut self) -> DResult<Stmt> {
        let line = self.line();
        if self.eat_punct(Punct::Semicolon) {
            return Ok(Stmt::Empty(line));
        }
        if self.is_declaration_start() {
            match self.declaration_head(false)? {
                Some(ExternalDecl::Decl(d)) => return Ok(Stmt::Decl(d)),
                Some(ExternalDecl::Function(_)) => {
                    return err(line, "function definitions are not allowed here")
                }
                None => {}
            }
        }
        self.check_reserved()?;
        let e = self.expression()?;
        self.expect_punct(Punct::Semicolon)?;
        Ok(Stmt::Expr(e))
    }

    fn is_declaration_start(&self) -> bool {
        if self.is_kw(Kw::Precision) || self.at_qualifier() || self.is_kw(Kw::Struct) {
            return true;
        }
        if !self.at_type() {
            return false;
        }
        // A type followed by an identifier (possibly after `[...]`) declares.
        let mut k = 1;
        if self.is_punct_at(1, Punct::LBracket) {
            let mut level = 0;
            loop {
                match self.peek_kind(k) {
                    None => return false,
                    Some(TokenKind::Punct(Punct::LBracket)) => level += 1,
                    Some(TokenKind::Punct(Punct::RBracket)) => {
                        level -= 1;
                        if level == 0 {
                            k += 1;
                            break;
                        }
                    }
                    _ => {}
                }
                k += 1;
            }
        }
        match self.peek_kind(k) {
            Some(TokenKind::Ident(_)) => true,
            Some(TokenKind::Punct(Punct::Semicolon)) => true,
            _ => false,
        }
    }

    pub fn expression(&mut self) -> DResult<Expr> {
        let mut e = self.assignment_expr()?;
        while self.is_punct(Punct::Comma) {
            let line = self.line();
            self.pos += 1;
            let r = self.assignment_expr()?;
            e = Expr {
                kind: ExprKind::Comma(Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn assign_op(&self) -> Option<Option<BinaryOp>> {
        let TokenKind::Punct(p) = self.peek_kind(0)? else {
            return None;
        };
        Some(match p {
            Punct::Assign => None,
            Punct::AddAssign => Some(BinaryOp::Add),
            Punct::SubAssign => Some(BinaryOp::Sub),
            Punct::MulAssign => Some(BinaryOp::Mul),
            Punct::DivAssign => Some(BinaryOp::Div),
            Punct::ModAssign => Some(BinaryOp::Mod),
            Punct::ShlAssign => Some(BinaryOp::Shl),
            Punct::ShrAssign => Some(BinaryOp::Shr),
            Punct::AndAssign => Some(BinaryOp::BitAnd),
            Punct::OrAssign => Some(BinaryOp::BitOr),
            Punct::XorAssign => Some(BinaryOp::BitXor),
            _ => return None,
        })
    }

    fn assignment_expr(&mut self) -> DResult<Expr> {
        self.enter()?;
        let r = self.assignment_inner();
        self.leave();
        r
    }

    fn assignment_inner(&mut self) -> DResult<Expr> {
        let lhs = self.conditional_expr()?;
        if let Some(op) = self.assign_op() {
            let line = self.line();
            if !self.es3() && op.is_some_and(is_reserved_100_op) {
                return err(line, "reserved operator");
            }
            self.pos += 1;
            let rhs = self.assignment_expr()?;
            return Ok(Expr {
                kind: ExprKind::Assign(op, Box::new(lhs), Box::new(rhs)),
                line,
            });
        }
        Ok(lhs)
    }

    fn conditional_expr(&mut self) -> DResult<Expr> {
        let cond = self.binary_expr(0)?;
        if self.is_punct(Punct::Question) {
            let line = self.line();
            self.pos += 1;
            self.enter()?;
            let a = self.expression();
            self.leave();
            let a = a?;
            self.expect_punct(Punct::Colon)?;
            let b = self.assignment_expr()?;
            return Ok(Expr {
                kind: ExprKind::Ternary(Box::new(cond), Box::new(a), Box::new(b)),
                line,
            });
        }
        Ok(cond)
    }

    fn binop(&self) -> Option<(BinaryOp, u8)> {
        let TokenKind::Punct(p) = self.peek_kind(0)? else {
            return None;
        };
        Some(match p {
            Punct::OrOr => (BinaryOp::Or, 1),
            Punct::XorXor => (BinaryOp::Xor, 2),
            Punct::AndAnd => (BinaryOp::And, 3),
            Punct::Pipe => (BinaryOp::BitOr, 4),
            Punct::Caret => (BinaryOp::BitXor, 5),
            Punct::Amp => (BinaryOp::BitAnd, 6),
            Punct::EqEq => (BinaryOp::Eq, 7),
            Punct::Ne => (BinaryOp::Ne, 7),
            Punct::Lt => (BinaryOp::Lt, 8),
            Punct::Gt => (BinaryOp::Gt, 8),
            Punct::Le => (BinaryOp::Le, 8),
            Punct::Ge => (BinaryOp::Ge, 8),
            Punct::Shl => (BinaryOp::Shl, 9),
            Punct::Shr => (BinaryOp::Shr, 9),
            Punct::Plus => (BinaryOp::Add, 10),
            Punct::Minus => (BinaryOp::Sub, 10),
            Punct::Star => (BinaryOp::Mul, 11),
            Punct::Slash => (BinaryOp::Div, 11),
            Punct::Percent => (BinaryOp::Mod, 11),
            _ => return None,
        })
    }

    fn binary_expr(&mut self, min: u8) -> DResult<Expr> {
        let mut lhs = self.unary_expr()?;
        let mut chain = 0u32;
        while let Some((op, prec)) = self.binop() {
            if prec <= min {
                break;
            }
            let line = self.line();
            if !self.es3() && is_reserved_100_op(op) {
                return err(line, "reserved operator");
            }
            self.pos += 1;
            chain += 1;
            if chain > 2 * MAX_DEPTH {
                return err(line, "expression too complex");
            }
            self.enter()?;
            let rhs = self.binary_expr(prec);
            self.leave();
            lhs = Expr {
                kind: ExprKind::Binary(op, Box::new(lhs), Box::new(rhs?)),
                line,
            };
        }
        Ok(lhs)
    }

    fn unary_expr(&mut self) -> DResult<Expr> {
        let line = self.line();
        let op = match self.peek_kind(0) {
            Some(TokenKind::Punct(Punct::Plus)) => Some(UnaryOp::Plus),
            Some(TokenKind::Punct(Punct::Minus)) => Some(UnaryOp::Neg),
            Some(TokenKind::Punct(Punct::Bang)) => Some(UnaryOp::Not),
            Some(TokenKind::Punct(Punct::Tilde)) => Some(UnaryOp::BitNot),
            Some(TokenKind::Punct(Punct::Inc)) => Some(UnaryOp::PreInc),
            Some(TokenKind::Punct(Punct::Dec)) => Some(UnaryOp::PreDec),
            _ => None,
        };
        if let Some(op) = op {
            if op == UnaryOp::BitNot && !self.es3() {
                return err(line, "reserved operator '~'");
            }
            self.pos += 1;
            self.enter()?;
            let e = self.unary_expr();
            self.leave();
            return Ok(Expr {
                kind: ExprKind::Unary(op, Box::new(e?)),
                line,
            });
        }
        self.postfix_expr()
    }

    fn postfix_expr(&mut self) -> DResult<Expr> {
        let mut e = self.primary_expr()?;
        let mut chain = 0;
        loop {
            let line = self.line();
            chain += 1;
            if chain > MAX_DEPTH {
                return err(line, "expression too complex");
            }
            if self.eat_punct(Punct::LBracket) {
                self.enter()?;
                let idx = self.expression();
                self.leave();
                let idx = idx?;
                self.expect_punct(Punct::RBracket)?;
                e = Expr {
                    kind: ExprKind::Index(Box::new(e), Box::new(idx)),
                    line,
                };
            } else if self.eat_punct(Punct::Dot) {
                let name = match self.peek_kind(0) {
                    Some(TokenKind::Ident(s)) => s.clone(),
                    _ => return self.unexpected(),
                };
                self.pos += 1;
                if self.eat_punct(Punct::LParen) {
                    let args = self.call_args()?;
                    e = Expr {
                        kind: ExprKind::Method(Box::new(e), name, args),
                        line,
                    };
                } else {
                    e = Expr {
                        kind: ExprKind::Field(Box::new(e), name),
                        line,
                    };
                }
            } else if self.eat_punct(Punct::Inc) {
                e = Expr {
                    kind: ExprKind::Unary(UnaryOp::PostInc, Box::new(e)),
                    line,
                };
            } else if self.eat_punct(Punct::Dec) {
                e = Expr {
                    kind: ExprKind::Unary(UnaryOp::PostDec, Box::new(e)),
                    line,
                };
            } else {
                return Ok(e);
            }
        }
    }

    /// `(` already consumed.
    fn call_args(&mut self) -> DResult<Vec<Expr>> {
        let mut args = Vec::new();
        if self.eat_punct(Punct::RParen) {
            return Ok(args);
        }
        if self.word_at(0).is_some_and(|w| matches!(w, Word::Type(Type::Void)))
            && self.is_punct_at(1, Punct::RParen)
        {
            self.pos += 2;
            return Ok(args);
        }
        loop {
            args.push(self.assignment_expr()?);
            if self.eat_punct(Punct::Comma) {
                continue;
            }
            self.expect_punct(Punct::RParen)?;
            return Ok(args);
        }
    }

    fn primary_expr(&mut self) -> DResult<Expr> {
        let line = self.line();
        let Some(tok) = self.toks.get(self.pos) else {
            return self.unexpected();
        };
        match &tok.kind {
            TokenKind::Number(n) => {
                let n = n.clone();
                self.pos += 1;
                let kind = parse_number(&n, self.version, line)?;
                Ok(Expr { kind, line })
            }
            TokenKind::Punct(Punct::LParen) => {
                self.pos += 1;
                self.enter()?;
                let e = self.expression();
                self.leave();
                let e = e?;
                self.expect_punct(Punct::RParen)?;
                Ok(e)
            }
            TokenKind::Ident(_) => {
                if self.at_type() {
                    if self.is_kw(Kw::Struct) {
                        return err(line, "struct definitions are not allowed in expressions");
                    }
                    let spec = self.type_spec(false)?;
                    if !self.eat_punct(Punct::LParen) {
                        return self.unexpected();
                    }
                    let args = self.call_args()?;
                    return Ok(Expr {
                        kind: ExprKind::Call {
                            callee: Callee::Type(spec),
                            args,
                        },
                        line,
                    });
                }
                match self.word_at(0) {
                    Some(Word::Kw(Kw::True)) => {
                        self.pos += 1;
                        Ok(Expr {
                            kind: ExprKind::BoolLit(true),
                            line,
                        })
                    }
                    Some(Word::Kw(Kw::False)) => {
                        self.pos += 1;
                        Ok(Expr {
                            kind: ExprKind::BoolLit(false),
                            line,
                        })
                    }
                    Some(Word::Ident) => {
                        let name = self.expect_ident()?;
                        if self.eat_punct(Punct::LParen) {
                            let args = self.call_args()?;
                            return Ok(Expr {
                                kind: ExprKind::Call {
                                    callee: Callee::Name(name),
                                    args,
                                },
                                line,
                            });
                        }
                        Ok(Expr {
                            kind: ExprKind::Ident(name),
                            line,
                        })
                    }
                    _ => {
                        self.check_reserved()?;
                        self.unexpected()
                    }
                }
            }
            _ => self.unexpected(),
        }
    }
}

fn is_reserved_100_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Mod | BinaryOp::Shl | BinaryOp::Shr | BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor
    )
}

/// Validates and converts a preprocessing number to a literal.
pub fn parse_number(text: &str, version: ShaderVersion, line: Line) -> DResult<ExprKind> {
    let es3 = version == ShaderVersion::Es300;
    let bad = || err(line, format!("invalid number '{text}'"));
    let is_hex = text.starts_with("0x") || text.starts_with("0X");
    let is_float = !is_hex && (text.contains('.') || text.contains(['e', 'E']));
    if is_float {
        let body = match text.strip_suffix(['f', 'F']) {
            Some(b) if es3 => b,
            Some(_) => return bad(),
            None => text,
        };
        let (mantissa, exp) = match body.find(['e', 'E']) {
            Some(i) => (&body[..i], Some(&body[i + 1..])),
            None => (body, None),
        };
        let digits_ok = {
            let mut parts = mantissa.splitn(2, '.');
            let a = parts.next().unwrap_or("");
            let b = parts.next().unwrap_or("");
            a.chars().all(|c| c.is_ascii_digit())
                && b.chars().all(|c| c.is_ascii_digit())
                && (!a.is_empty() || !b.is_empty())
        };
        let exp_ok = exp.is_none_or(|e| {
            let e = e.strip_prefix(['+', '-']).unwrap_or(e);
            !e.is_empty() && e.chars().all(|c| c.is_ascii_digit())
        });
        if !digits_ok || !exp_ok {
            return bad();
        }
        let v: f64 = match body.parse() {
            Ok(v) => v,
            Err(_) => return bad(),
        };
        return Ok(ExprKind::FloatLit(v as f32));
    }
    let (body, unsigned) = match text.strip_suffix(['u', 'U']) {
        Some(b) if es3 => (b, true),
        Some(_) => return bad(),
        None => (text, false),
    };
    match crate::preprocessor::parse_int_literal(body) {
        Some(Ok(value)) => Ok(ExprKind::IntLit { value, unsigned }),
        Some(Err(())) => err(line, format!("integer constant '{text}' is too large")),
        None => bad(),
    }
}

pub fn parse(
    toks: &[Token],
    version: ShaderVersion,
    exts: ExtensionSet,
    mode: crate::SpecMode,
) -> DResult<TranslationUnit> {
    let mut p = Parser::new(toks, version, exts);
    p.webgl = mode == crate::SpecMode::WebGl;
    p.parse()
}
