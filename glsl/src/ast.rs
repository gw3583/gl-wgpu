//! Syntax tree produced by the parser. Every node carries its source line.

use crate::types::{Precision, Type};

pub type Line = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageQual {
    Const,
    Attribute,
    Varying,
    Uniform,
    In,
    Out,
    InOut,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interp {
    Smooth,
    Flat,
}

#[derive(Clone, Debug)]
pub struct LayoutItem {
    pub name: String,
    pub value: Option<i64>,
    pub line: Line,
}

#[derive(Clone, Debug, Default)]
pub struct Qualifiers {
    pub invariant: bool,
    pub interp: Option<Interp>,
    pub centroid: bool,
    pub storage: Option<StorageQual>,
    pub layout: Vec<LayoutItem>,
    pub has_layout: bool,
    pub precision: Option<Precision>,
    pub line: Line,
}

impl Qualifiers {
    pub fn is_empty(&self) -> bool {
        !self.invariant
            && self.interp.is_none()
            && !self.centroid
            && self.storage.is_none()
            && !self.has_layout
            && self.precision.is_none()
    }
}

#[derive(Clone, Debug)]
pub enum ArraySpec {
    Sized(Box<Expr>),
    Unsized,
}

#[derive(Clone, Debug)]
pub struct StructDecl {
    pub name: Option<String>,
    pub fields: Vec<FieldDecl>,
    pub line: Line,
}

#[derive(Clone, Debug)]
pub struct FieldDecl {
    pub quals: Qualifiers,
    pub ty: TypeSpec,
    pub declarators: Vec<(String, Option<ArraySpec>, Line)>,
    pub line: Line,
}

#[derive(Clone, Debug)]
pub enum TypeName {
    Basic(Type),
    Struct(Box<StructDecl>),
    Named(String),
}

#[derive(Clone, Debug)]
pub struct TypeSpec {
    pub name: TypeName,
    pub array: Option<ArraySpec>,
    pub line: Line,
}

#[derive(Clone, Debug)]
pub struct FullType {
    pub quals: Qualifiers,
    pub spec: TypeSpec,
}

#[derive(Clone, Debug)]
pub struct VarDecl {
    pub name: String,
    pub array: Option<ArraySpec>,
    pub init: Option<Expr>,
    pub line: Line,
}

#[derive(Clone, Debug)]
pub enum Declaration {
    Vars {
        ty: FullType,
        vars: Vec<VarDecl>,
        line: Line,
    },
    Precision {
        precision: Precision,
        ty: TypeSpec,
        line: Line,
    },
    Block {
        quals: Qualifiers,
        name: String,
        fields: Vec<FieldDecl>,
        instance: Option<(String, Option<ArraySpec>)>,
        line: Line,
    },
    Invariant {
        names: Vec<(String, Line)>,
        line: Line,
    },
    DefaultLayout {
        quals: Qualifiers,
        line: Line,
    },
    Prototype(FunctionProto),
}

#[derive(Clone, Debug)]
pub struct ParamDecl {
    pub quals: Qualifiers,
    pub ty: TypeSpec,
    pub name: Option<String>,
    pub array: Option<ArraySpec>,
    pub line: Line,
}

#[derive(Clone, Debug)]
pub struct FunctionProto {
    pub ret: FullType,
    pub name: String,
    pub params: Vec<ParamDecl>,
    pub line: Line,
}

#[derive(Clone, Debug)]
pub struct FunctionDef {
    pub proto: FunctionProto,
    pub body: Vec<Stmt>,
    pub end_line: Line,
}

#[derive(Clone, Debug)]
pub enum ExternalDecl {
    Function(FunctionDef),
    Decl(Declaration),
}

#[derive(Clone, Debug)]
pub enum Condition {
    Expr(Expr),
    Decl {
        ty: FullType,
        name: String,
        init: Expr,
        line: Line,
    },
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Decl(Declaration),
    Expr(Expr),
    Empty(Line),
    Block(Vec<Stmt>, Line),
    If {
        cond: Expr,
        then: Box<Stmt>,
        els: Option<Box<Stmt>>,
        line: Line,
    },
    Switch {
        expr: Expr,
        body: Vec<Stmt>,
        line: Line,
    },
    Case(Expr, Line),
    Default(Line),
    While {
        cond: Condition,
        body: Box<Stmt>,
        line: Line,
    },
    DoWhile {
        body: Box<Stmt>,
        cond: Expr,
        line: Line,
    },
    For {
        init: Box<Stmt>,
        cond: Option<Condition>,
        step: Option<Expr>,
        body: Box<Stmt>,
        line: Line,
    },
    Continue(Line),
    Break(Line),
    Return(Option<Expr>, Line),
    Discard(Line),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Plus,
    Neg,
    Not,
    BitNot,
    PreInc,
    PreDec,
    PostInc,
    PostDec,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Shl,
    Shr,
    BitAnd,
    BitOr,
    BitXor,
    And,
    Or,
    Xor,
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
}

impl BinaryOp {
    pub fn symbol(self) -> &'static str {
        use BinaryOp::*;
        match self {
            Add => "+",
            Sub => "-",
            Mul => "*",
            Div => "/",
            Mod => "%",
            Shl => "<<",
            Shr => ">>",
            BitAnd => "&",
            BitOr => "|",
            BitXor => "^",
            And => "&&",
            Or => "||",
            Xor => "^^",
            Eq => "==",
            Ne => "!=",
            Lt => "<",
            Gt => ">",
            Le => "<=",
            Ge => ">=",
        }
    }
}

#[derive(Clone, Debug)]
pub enum Callee {
    Name(String),
    Type(TypeSpec),
}

#[derive(Clone, Debug)]
pub enum ExprKind {
    Ident(String),
    IntLit { value: u32, unsigned: bool },
    FloatLit(f32),
    BoolLit(bool),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    Assign(Option<BinaryOp>, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Comma(Box<Expr>, Box<Expr>),
    Call {
        callee: Callee,
        args: Vec<Expr>,
    },
    Index(Box<Expr>, Box<Expr>),
    Field(Box<Expr>, String),
    Method(Box<Expr>, String, Vec<Expr>),
}

#[derive(Clone, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub line: Line,
}

#[derive(Clone, Debug, Default)]
pub struct TranslationUnit {
    pub decls: Vec<ExternalDecl>,
}
