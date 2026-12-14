//! Typed IR: the output of semantic analysis, input of the passes, the linker
//! and lowering.

use crate::ast::Interp;
use crate::builtins::{BuiltinFn, BuiltinVar};
use crate::constant::Value;
use crate::types::{Precision, Type};
use crate::{ExtensionSet, ShaderVersion, Stage};

pub type Line = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VarRef {
    Global(u32),
    /// Index into the enclosing function's `locals`.
    Local(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
    BitNot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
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
    /// Logical xor of two bools (`^^`).
    Xor,
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicOp {
    And,
    Or,
}

#[derive(Clone, Debug)]
pub enum ExprKind {
    Const(Value),
    Var(VarRef),
    Unary(UnOp, Box<Expr>),
    /// Operand types are as written; scalar-vector and scalar-matrix mixes
    /// are left for lowering to splat. `*` on matrices is the linear algebra
    /// product.
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// Short-circuiting `&&` and `||`.
    Logical(LogicOp, Box<Expr>, Box<Expr>),
    /// Simple or compound assignment; the value is the new value of the lhs.
    Assign(Option<BinOp>, Box<Expr>, Box<Expr>),
    IncDec {
        pre: bool,
        inc: bool,
        expr: Box<Expr>,
    },
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Comma(Box<Expr>, Box<Expr>),
    Call(u32, Vec<Expr>),
    Builtin(BuiltinFn, Vec<Expr>),
    /// Constructor of the expression's type.
    Construct(Vec<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Field(Box<Expr>, u32),
    Swizzle(Box<Expr>, Vec<u8>),
}

#[derive(Clone, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub ty: Type,
    pub line: Line,
}

#[derive(Clone, Debug)]
pub struct LoopCond {
    /// `while (T x = e)`: `x` is assigned `expr` before each test.
    pub decl: Option<u32>,
    pub expr: Expr,
}

#[derive(Clone, Debug)]
pub struct SwitchCase {
    /// `None` is `default`.
    pub label: Option<i64>,
    pub body: Vec<Stmt>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopKind {
    For,
    While,
    DoWhile,
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Expr(Expr),
    Local(u32, Option<Expr>),
    Block(Vec<Stmt>),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    Loop {
        kind: LoopKind,
        init: Vec<Stmt>,
        cond: Option<LoopCond>,
        step: Option<Expr>,
        body: Vec<Stmt>,
    },
    Switch(Expr, Vec<SwitchCase>),
    Break,
    Continue,
    Return(Option<Expr>),
    Discard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamQual {
    In,
    Out,
    InOut,
}

#[derive(Clone, Debug)]
pub struct Local {
    pub name: String,
    pub ty: Type,
}

#[derive(Clone, Debug)]
pub struct Param {
    pub ty: Type,
    pub qual: ParamQual,
    /// The local holding the parameter inside the body.
    pub local: u32,
}

#[derive(Clone, Debug)]
pub struct Function {
    pub name: String,
    pub params: Vec<Param>,
    pub ret: Type,
    pub locals: Vec<Local>,
    /// `None` for a prototype without a definition.
    pub body: Option<Vec<Stmt>>,
    pub line: Line,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    Private,
    Const,
    Uniform,
    /// Attribute, vertex `in`, `varying` or fragment `in`.
    Input,
    /// Vertex `varying`/`out` or fragment `out`.
    Output,
    /// A uniform block, or the instance of one; the type is the block struct
    /// (or an array of it).
    Block(u32),
    Builtin(BuiltinVar),
}

#[derive(Clone, Debug)]
pub struct Global {
    pub name: String,
    pub ty: Type,
    pub storage: Storage,
    pub precision: Option<Precision>,
    pub interp: Option<Interp>,
    pub centroid: bool,
    pub invariant: bool,
    pub location: Option<u32>,
    /// `layout(index)` of a fragment output (`GL_EXT_blend_func_extended`).
    pub index: Option<u32>,
    /// Folded value of a `const`, or a private global's initializer.
    pub init: Option<Expr>,
    pub line: Line,
    /// Statically used by the shader.
    pub used: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockLayout {
    Std140,
    Shared,
    Packed,
}

#[derive(Clone, Debug)]
pub struct BlockMember {
    pub name: String,
    pub ty: Type,
    pub precision: Option<Precision>,
    pub row_major: bool,
}

#[derive(Clone, Debug)]
pub struct UniformBlock {
    pub name: String,
    pub instance: Option<String>,
    pub array_size: Option<u32>,
    pub members: Vec<BlockMember>,
    pub layout: BlockLayout,
    /// The global through which the shader accesses the block.
    pub global: u32,
    pub line: Line,
}

/// Typed IR of one compiled shader.
#[derive(Clone, Debug)]
pub struct TypedUnit {
    pub stage: Stage,
    pub version: ShaderVersion,
    pub extensions: ExtensionSet,
    pub globals: Vec<Global>,
    pub functions: Vec<Function>,
    pub blocks: Vec<UniformBlock>,
    /// Index of `main` in `functions`.
    pub main: Option<u32>,
    /// Order in which private globals with initializers are initialized.
    pub init_order: Vec<u32>,
    pub invariant_all: bool,
}

impl Default for TypedUnit {
    fn default() -> Self {
        TypedUnit {
            stage: Stage::Vertex,
            version: ShaderVersion::Es100,
            extensions: ExtensionSet::empty(),
            globals: Vec::new(),
            functions: Vec::new(),
            blocks: Vec::new(),
            main: None,
            init_order: Vec::new(),
            invariant_all: false,
        }
    }
}
