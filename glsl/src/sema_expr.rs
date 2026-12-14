//! Semantic analysis of expressions.

use crate::ast::{self, BinaryOp, Callee, UnaryOp};
use crate::builtins::{self, BuiltinFn};
use crate::constant::{self, Sv, Value};
use crate::diag::{err, DResult};
use crate::sema::{Checker, Line, Symbol};
use crate::tir::{self, BinOp, ExprKind, LogicOp, ParamQual, Storage, UnOp, VarRef};
use crate::types::{Scalar, Type};

fn mk(kind: ExprKind, ty: Type, line: Line) -> tir::Expr {
    tir::Expr { kind, ty, line }
}

fn cst(v: Value, ty: Type, line: Line) -> tir::Expr {
    mk(ExprKind::Const(v), ty, line)
}

fn const_of(e: &tir::Expr) -> Option<&Value> {
    match &e.kind {
        ExprKind::Const(v) => Some(v),
        _ => None,
    }
}

fn bin_op(op: BinaryOp) -> BinOp {
    match op {
        BinaryOp::Add => BinOp::Add,
        BinaryOp::Sub => BinOp::Sub,
        BinaryOp::Mul => BinOp::Mul,
        BinaryOp::Div => BinOp::Div,
        BinaryOp::Mod => BinOp::Mod,
        BinaryOp::Shl => BinOp::Shl,
        BinaryOp::Shr => BinOp::Shr,
        BinaryOp::BitAnd => BinOp::BitAnd,
        BinaryOp::BitOr => BinOp::BitOr,
        BinaryOp::BitXor => BinOp::BitXor,
        BinaryOp::Xor => BinOp::Xor,
        BinaryOp::Eq => BinOp::Eq,
        BinaryOp::Ne => BinOp::Ne,
        BinaryOp::Lt => BinOp::Lt,
        BinaryOp::Gt => BinOp::Gt,
        BinaryOp::Le => BinOp::Le,
        BinaryOp::Ge => BinOp::Ge,
        BinaryOp::And | BinaryOp::Or => BinOp::Eq,
    }
}

/// Result type of a binary operator, or `None` if the operands are invalid.
pub(crate) fn binary_type(op: BinOp, lt: &Type, rt: &Type, es3: bool) -> Option<Type> {
    use BinOp::*;
    match op {
        Eq | Ne => {
            if lt != rt || lt.is_void() || lt.contains_sampler() {
                return None;
            }
            if !es3 && lt.contains_array() {
                return None;
            }
            Some(Type::BOOL)
        }
        Xor => (*lt == Type::BOOL && *rt == Type::BOOL).then_some(Type::BOOL),
        Lt | Gt | Le | Ge => {
            let ok = lt == rt && matches!(lt, Type::Scalar(Scalar::Float | Scalar::Int | Scalar::Uint));
            ok.then_some(Type::BOOL)
        }
        Shl | Shr => {
            if !lt.is_integer() || !rt.is_integer() {
                return None;
            }
            match (lt, rt) {
                (Type::Scalar(_), Type::Scalar(_)) => Some(lt.clone()),
                (Type::Vector(_, _), Type::Scalar(_)) => Some(lt.clone()),
                (Type::Vector(_, n), Type::Vector(_, m)) if n == m => Some(lt.clone()),
                _ => None,
            }
        }
        BitAnd | BitOr | BitXor => {
            if !lt.is_integer() || !rt.is_integer() || lt.scalar() != rt.scalar() {
                return None;
            }
            match (lt, rt) {
                (a, b) if a == b => Some(a.clone()),
                (Type::Scalar(_), v @ Type::Vector(..)) | (v @ Type::Vector(..), Type::Scalar(_)) => {
                    Some(v.clone())
                }
                _ => None,
            }
        }
        Add | Sub | Mul | Div | Mod => {
            if !lt.is_numeric_or_bool() || !rt.is_numeric_or_bool() {
                return None;
            }
            let (ls, rs) = (lt.scalar()?, rt.scalar()?);
            if ls != rs || ls == Scalar::Bool {
                return None;
            }
            if op == Mod && (ls == Scalar::Float || lt.is_matrix() || rt.is_matrix()) {
                return None;
            }
            match (lt, rt) {
                (Type::Matrix(c, r), Type::Matrix(c2, r2)) => {
                    if op == Mul {
                        (c == r2).then(|| Type::Matrix(*c2, *r))
                    } else {
                        (c == c2 && r == r2).then(|| lt.clone())
                    }
                }
                (Type::Matrix(c, r), Type::Vector(_, n)) => (op == Mul && c == n).then(|| Type::Vector(Scalar::Float, *r)),
                (Type::Vector(_, n), Type::Matrix(c, r)) => (op == Mul && r == n).then(|| Type::Vector(Scalar::Float, *c)),
                (Type::Scalar(_), t) | (t, Type::Scalar(_)) => Some(t.clone()),
                (Type::Vector(_, n), Type::Vector(_, m)) => (n == m).then(|| lt.clone()),
                _ => None,
            }
        }
    }
}

fn swizzle_index(c: char) -> Option<(u8, u8)> {
    Some(match c {
        'x' => (0, 0),
        'y' => (0, 1),
        'z' => (0, 2),
        'w' => (0, 3),
        'r' => (1, 0),
        'g' => (1, 1),
        'b' => (1, 2),
        'a' => (1, 3),
        's' => (2, 0),
        't' => (2, 1),
        'p' => (2, 2),
        'q' => (2, 3),
        _ => return None,
    })
}

impl Checker<'_> {
    pub fn expr(&mut self, e: &ast::Expr) -> DResult<tir::Expr> {
        self.depth_enter(e.line)?;
        let r = self.expr_inner(e);
        self.depth_leave();
        r
    }

    fn ident(&mut self, name: &str, line: Line) -> DResult<tir::Expr> {
        match self.lookup(name).cloned() {
            Some(Symbol::Var { var, ty, const_value, .. }) => {
                if let Some(v) = const_value {
                    return Ok(cst(v, ty, line));
                }
                return Ok(mk(ExprKind::Var(var), ty, line));
            }
            Some(Symbol::Type(_)) => return err(line, format!("'{name}' is a type, not a variable")),
            Some(Symbol::Function) => return err(line, format!("'{name}' is a function, not a variable")),
            Some(Symbol::Block) => return err(line, format!("'{name}' is a uniform block name")),
            Some(Symbol::BlockMember { global, index, ty }) => {
                let bty = self.unit.globals[global as usize].ty.clone();
                let base = mk(ExprKind::Var(VarRef::Global(global)), bty, line);
                return Ok(mk(ExprKind::Field(Box::new(base), index), ty, line));
            }
            None => {}
        }
        if let Some(v) = builtins::builtin_const(name, self.unit.version, self.unit.extensions, &self.opts.limits) {
            return Ok(cst(Value::scalar(Sv::I(v)), Type::INT, line));
        }
        if let Some((g, ty, _)) = self.builtin_global(name) {
            return Ok(mk(ExprKind::Var(VarRef::Global(g)), ty, line));
        }
        err(line, format!("'{name}': undeclared identifier"))
    }

    fn expr_inner(&mut self, e: &ast::Expr) -> DResult<tir::Expr> {
        let line = e.line;
        match &e.kind {
            ast::ExprKind::Ident(name) => self.ident(name, line),
            ast::ExprKind::IntLit { value, unsigned } => Ok(if *unsigned {
                cst(Value::scalar(Sv::U(*value)), Type::UINT, line)
            } else {
                cst(Value::scalar(Sv::I(*value as i32)), Type::INT, line)
            }),
            ast::ExprKind::FloatLit(f) => Ok(cst(Value::scalar(Sv::F(*f)), Type::FLOAT, line)),
            ast::ExprKind::BoolLit(b) => Ok(cst(Value::scalar(Sv::B(*b)), Type::BOOL, line)),
            ast::ExprKind::Unary(op, a) => self.unary(*op, a, line),
            ast::ExprKind::Binary(op, a, b) => self.binary(*op, a, b, line),
            ast::ExprKind::Assign(op, a, b) => self.assign(*op, a, b, line),
            ast::ExprKind::Ternary(c, a, b) => {
                let c = self.expr(c)?;
                if c.ty != Type::BOOL {
                    return err(line, "ternary condition must be a scalar boolean");
                }
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                if a.ty != b.ty {
                    return err(line, format!("ternary operands have different types '{}' and '{}'", a.ty, b.ty));
                }
                if a.ty.is_void() {
                    return err(line, "ternary operands cannot be void");
                }
                if !self.es3() && a.ty.is_array() {
                    return err(line, "ternary operands cannot be arrays in GLSL ES 1.00");
                }
                if a.ty.contains_sampler() {
                    return err(line, "ternary operands cannot be samplers");
                }
                if let (Some(cv), Some(_), Some(_)) = (const_of(&c), const_of(&a), const_of(&b)) {
                    return Ok(if cv.first().is_some_and(|s| s.as_bool()) { a } else { b });
                }
                let ty = a.ty.clone();
                Ok(mk(ExprKind::Ternary(Box::new(c), Box::new(a), Box::new(b)), ty, line))
            }
            ast::ExprKind::Comma(a, b) => {
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                if !self.es3() && (a.ty.is_array() || b.ty.is_array()) {
                    return err(line, "sequence operator cannot be used on arrays in GLSL ES 1.00");
                }
                let ty = b.ty.clone();
                Ok(mk(ExprKind::Comma(Box::new(a), Box::new(b)), ty, line))
            }
            ast::ExprKind::Call { callee, args } => {
                let mut targs = Vec::new();
                for a in args {
                    targs.push(self.expr(a)?);
                }
                for a in &targs {
                    if a.ty.is_void() {
                        return err(line, "void value used as an argument");
                    }
                }
                match callee {
                    Callee::Type(spec) => {
                        if matches!(spec.name, ast::TypeName::Struct(_)) {
                            return err(line, "structure definitions are not allowed in constructors");
                        }
                        let ty = self.type_spec(spec, false)?;
                        self.construct(ty, targs, line)
                    }
                    Callee::Name(name) => self.call(name, args, targs, line),
                }
            }
            ast::ExprKind::Index(b, i) => {
                let b = self.expr(b)?;
                let i = self.expr(i)?;
                self.index(b, i, line)
            }
            ast::ExprKind::Field(b, name) => {
                let b = self.expr(b)?;
                self.field(b, name, line)
            }
            ast::ExprKind::Method(b, name, args) => {
                let b = self.expr(b)?;
                if name == "length" && args.is_empty() && self.es3() {
                    if let Type::Array(_, n) = b.ty {
                        return Ok(cst(Value::scalar(Sv::I(n as i32)), Type::INT, line));
                    }
                }
                err(line, format!("invalid method call '{name}'"))
            }
        }
    }

    fn unary(&mut self, op: UnaryOp, a: &ast::Expr, line: Line) -> DResult<tir::Expr> {
        let x = self.expr(a)?;
        let numeric = x.ty.is_numeric_or_bool() && x.ty.scalar() != Some(Scalar::Bool);
        match op {
            UnaryOp::Plus => {
                if !numeric {
                    return err(line, format!("invalid operand type '{}' for unary +", x.ty));
                }
                Ok(x)
            }
            UnaryOp::Neg | UnaryOp::Not | UnaryOp::BitNot => {
                let (uop, ok) = match op {
                    UnaryOp::Neg => (UnOp::Neg, numeric),
                    UnaryOp::Not => (UnOp::Not, x.ty == Type::BOOL),
                    _ => (UnOp::BitNot, x.ty.is_integer()),
                };
                if !ok {
                    return err(line, format!("invalid operand type '{}' for unary operator", x.ty));
                }
                if let Some(v) = const_of(&x) {
                    if let Some(r) = constant::unary(uop, v) {
                        return Ok(cst(r, x.ty.clone(), line));
                    }
                }
                let ty = x.ty.clone();
                Ok(mk(ExprKind::Unary(uop, Box::new(x)), ty, line))
            }
            UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec => {
                if !numeric {
                    return err(line, format!("invalid operand type '{}' for ++ or --", x.ty));
                }
                self.check_lvalue(a, &x)?;
                let ty = x.ty.clone();
                Ok(mk(
                    ExprKind::IncDec {
                        pre: matches!(op, UnaryOp::PreInc | UnaryOp::PreDec),
                        inc: matches!(op, UnaryOp::PreInc | UnaryOp::PostInc),
                        expr: Box::new(x),
                    },
                    ty,
                    line,
                ))
            }
        }
    }

    fn binary(&mut self, op: BinaryOp, a: &ast::Expr, b: &ast::Expr, line: Line) -> DResult<tir::Expr> {
        let l = self.expr(a)?;
        let r = self.expr(b)?;
        if matches!(op, BinaryOp::And | BinaryOp::Or) {
            if l.ty != Type::BOOL || r.ty != Type::BOOL {
                return err(line, format!("operands of '{}' must be scalar booleans", op.symbol()));
            }
            if let (Some(x), Some(y)) = (const_of(&l), const_of(&r)) {
                let (x, y) = (x.first().is_some_and(|s| s.as_bool()), y.first().is_some_and(|s| s.as_bool()));
                let v = if op == BinaryOp::And { x && y } else { x || y };
                return Ok(cst(Value::scalar(Sv::B(v)), Type::BOOL, line));
            }
            let lop = if op == BinaryOp::And { LogicOp::And } else { LogicOp::Or };
            return Ok(mk(ExprKind::Logical(lop, Box::new(l), Box::new(r)), Type::BOOL, line));
        }
        let bop = bin_op(op);
        let Some(ty) = binary_type(bop, &l.ty, &r.ty, self.es3()) else {
            return err(
                line,
                format!("invalid operands '{}' and '{}' for operator '{}'", l.ty, r.ty, op.symbol()),
            );
        };
        if let (Some(x), Some(y)) = (const_of(&l), const_of(&r)) {
            if let Some(v) = constant::binary(bop, &l.ty, x, &r.ty, y, &ty) {
                return Ok(cst(v, ty, line));
            }
        }
        Ok(mk(ExprKind::Binary(bop, Box::new(l), Box::new(r)), ty, line))
    }

    fn assign(&mut self, op: Option<BinaryOp>, a: &ast::Expr, b: &ast::Expr, line: Line) -> DResult<tir::Expr> {
        let l = self.expr(a)?;
        let r = self.expr(b)?;
        self.check_lvalue(a, &l)?;
        if l.ty.contains_sampler() {
            return err(line, "samplers cannot be assigned");
        }
        if !self.es3() && l.ty.is_array() {
            return err(line, "arrays cannot be assigned in GLSL ES 1.00");
        }
        let bop = op.map(bin_op);
        match bop {
            None => {
                if l.ty != r.ty {
                    return err(line, format!("cannot assign '{}' to '{}'", r.ty, l.ty));
                }
            }
            Some(o) => {
                let t = binary_type(o, &l.ty, &r.ty, self.es3());
                if t.as_ref() != Some(&l.ty) {
                    return err(line, format!("invalid operands '{}' and '{}' for compound assignment", l.ty, r.ty));
                }
            }
        }
        let ty = l.ty.clone();
        Ok(mk(ExprKind::Assign(bop, Box::new(l), Box::new(r)), ty, line))
    }

    pub(crate) fn check_lvalue(&self, a: &ast::Expr, t: &tir::Expr) -> DResult<()> {
        let line = a.line;
        match (&a.kind, &t.kind) {
            (ast::ExprKind::Ident(name), ExprKind::Var(v)) => {
                if let VarRef::Local(l) = v {
                    if self.is_loop_index(*l) {
                        return err(line, format!("'{name}': loop index cannot be modified (ESSL 1.00 Appendix A)"));
                    }
                }
                match self.lookup(name) {
                    Some(Symbol::Var { readonly, const_value, .. }) => {
                        if *readonly || const_value.is_some() {
                            return err(line, format!("'{name}': l-value required (cannot modify a read-only variable)"));
                        }
                    }
                    _ => {
                        if let VarRef::Global(g) = v {
                            if let Storage::Builtin(_) = self.unit.globals[*g as usize].storage {
                                let ro = builtins::builtin_var(
                                    name,
                                    self.unit.version,
                                    self.unit.stage,
                                    self.unit.extensions,
                                    &self.opts.limits,
                                )
                                .is_none_or(|b| b.2);
                                if ro {
                                    return err(line, format!("'{name}': l-value required"));
                                }
                            }
                        }
                    }
                }
                if let VarRef::Global(g) = v {
                    let st = self.unit.globals[*g as usize].storage;
                    if matches!(st, Storage::Uniform | Storage::Input | Storage::Const | Storage::Block(_)) {
                        return err(line, format!("'{name}': l-value required"));
                    }
                }
                Ok(())
            }
            (ast::ExprKind::Index(ab, _), ExprKind::Index(tb, _)) => self.check_lvalue(ab, tb),
            (ast::ExprKind::Field(ab, _), ExprKind::Field(tb, _)) => self.check_lvalue(ab, tb),
            (ast::ExprKind::Field(ab, _), ExprKind::Swizzle(tb, comps)) => {
                for (i, c) in comps.iter().enumerate() {
                    if comps[..i].contains(c) {
                        return err(line, "l-value swizzle cannot contain duplicate components");
                    }
                }
                self.check_lvalue(ab, tb)
            }
            _ => err(line, "l-value required"),
        }
    }

    fn construct(&mut self, ty: Type, args: Vec<tir::Expr>, line: Line) -> DResult<tir::Expr> {
        if args.is_empty() {
            return err(line, format!("constructor of '{ty}' needs arguments"));
        }
        let ty = match ty {
            Type::Array(elem, n) => {
                if !self.es3() {
                    return err(line, "array constructors are not supported in GLSL ES 1.00");
                }
                let n = if n == 0 { args.len() as u32 } else { n };
                if args.len() as u32 != n {
                    return err(line, format!("array constructor needs {n} arguments"));
                }
                for a in &args {
                    if a.ty != *elem {
                        return err(line, format!("array constructor argument type '{}' does not match '{}'", a.ty, elem));
                    }
                }
                Type::Array(elem, n)
            }
            Type::Struct(ref s) => {
                if args.len() != s.fields.len() {
                    return err(line, format!("constructor of '{}' needs {} arguments", s.name, s.fields.len()));
                }
                for (a, f) in args.iter().zip(&s.fields) {
                    if a.ty != f.ty {
                        return err(line, format!("constructor argument type '{}' does not match field '{}'", a.ty, f.name));
                    }
                }
                if ty.contains_sampler() {
                    return err(line, "cannot construct structures containing samplers");
                }
                ty
            }
            Type::Scalar(_) | Type::Vector(..) | Type::Matrix(..) => {
                for a in &args {
                    if !a.ty.is_numeric_or_bool() {
                        return err(line, format!("invalid constructor argument of type '{}'", a.ty));
                    }
                }
                let needed = ty.component_count();
                if ty.is_scalar() {
                    if args.len() != 1 {
                        return err(line, "too many arguments to scalar constructor");
                    }
                } else if args.len() == 1 && args[0].ty.is_scalar() {
                } else if ty.is_matrix() && args.len() == 1 && args[0].ty.is_matrix() {
                } else {
                    if ty.is_matrix() && args.iter().any(|a| a.ty.is_matrix()) {
                        return err(line, "matrix constructor arguments cannot mix matrices with other values");
                    }
                    let total: u32 = args.iter().map(|a| a.ty.component_count()).sum();
                    if total < needed {
                        return err(line, format!("not enough data provided for constructor of '{ty}'"));
                    }
                    let before_last: u32 = args[..args.len() - 1].iter().map(|a| a.ty.component_count()).sum();
                    if before_last >= needed {
                        return err(line, format!("too many arguments to constructor of '{ty}'"));
                    }
                }
                ty
            }
            _ => return err(line, format!("cannot construct type '{ty}'")),
        };
        if args.iter().all(|a| const_of(a).is_some()) {
            let vals: Vec<(Type, Value)> = args.iter().map(|a| (a.ty.clone(), const_of(a).cloned().unwrap_or(Value::Basic(vec![])))).collect();
            if let Some(v) = constant::construct(&ty, &vals) {
                return Ok(cst(v, ty, line));
            }
        }
        Ok(mk(ExprKind::Construct(args), ty, line))
    }

    fn call(&mut self, name: &str, aargs: &[ast::Expr], args: Vec<tir::Expr>, line: Line) -> DResult<tir::Expr> {
        match self.lookup(name) {
            Some(Symbol::Var { .. }) | Some(Symbol::Block) | Some(Symbol::BlockMember { .. }) => {
                return err(line, format!("'{name}' is not a function"))
            }
            Some(Symbol::Type(s)) => {
                let ty = Type::Struct(s.clone());
                return self.construct(ty, args, line);
            }
            _ => {}
        }
        if let Some(cands) = self.overloads.get(name).cloned() {
            for idx in cands {
                let f = &self.unit.functions[idx as usize];
                if f.params.len() == args.len() && f.params.iter().zip(&args).all(|(p, a)| p.ty == a.ty) {
                    let quals: Vec<ParamQual> = f.params.iter().map(|p| p.qual).collect();
                    let ret = f.ret.clone();
                    for (i, q) in quals.iter().enumerate() {
                        if *q != ParamQual::In {
                            self.check_lvalue(&aargs[i], &args[i])
                                .map_err(|_| crate::diag::Diag::new(line, format!("argument {} of '{name}' must be an l-value (out or inout parameter)", i + 1)))?;
                        }
                    }
                    return Ok(mk(ExprKind::Call(idx, args), ret, line));
                }
            }
            if self.es3() || !builtins::is_builtin_function(name, &self.builtin_ctx()) {
                return err(line, format!("'{name}': no matching overloaded function found"));
            }
        }
        let ctx = self.builtin_ctx();
        if !builtins::is_builtin_function(name, &ctx) {
            return err(line, format!("'{name}': no matching function found"));
        }
        let tys: Vec<Type> = args.iter().map(|a| a.ty.clone()).collect();
        let Some(res) = builtins::resolve(name, &tys, &ctx) else {
            let list: Vec<String> = tys.iter().map(|t| t.to_string()).collect();
            return err(line, format!("'{name}': no matching overloaded function for ({})", list.join(", ")));
        };
        for i in &res.out_args {
            self.check_lvalue(&aargs[*i], &args[*i])?;
        }
        if let Some(i) = res.const_arg {
            let Some(v) = args.get(i).and_then(const_of) else {
                return err(line, format!("'{name}': texel offset must be a constant expression"));
            };
            let lim = &self.opts.limits;
            if let Some(comps) = v.basic() {
                for c in comps {
                    let x = c.as_i64();
                    if x < lim.min_program_texel_offset as i64 || x > lim.max_program_texel_offset as i64 {
                        return err(line, format!("'{name}': texel offset is out of range"));
                    }
                }
            }
        }
        let foldable = !matches!(
            res.func,
            BuiltinFn::Texture(_) | BuiltinFn::Modf
        );
        if foldable && args.iter().all(|a| const_of(a).is_some()) {
            let vals: Vec<(Type, Value)> = args.iter().map(|a| (a.ty.clone(), const_of(a).cloned().unwrap_or(Value::Basic(vec![])))).collect();
            if let Some(v) = builtins::fold(res.func, &vals, &res.ret) {
                return Ok(cst(v, res.ret, line));
            }
        }
        Ok(mk(ExprKind::Builtin(res.func, args), res.ret, line))
    }

    fn index(&mut self, b: tir::Expr, i: tir::Expr, line: Line) -> DResult<tir::Expr> {
        let (elem, n) = match &b.ty {
            Type::Array(t, n) => ((**t).clone(), *n),
            Type::Vector(s, n) => (Type::Scalar(*s), *n as u32),
            Type::Matrix(c, r) => (Type::Vector(Scalar::Float, *r), *c as u32),
            t => return err(line, format!("cannot index a value of type '{t}'")),
        };
        if !matches!(i.ty, Type::Scalar(Scalar::Int | Scalar::Uint)) {
            return err(line, "index must be a scalar integer");
        }
        if let Some(v) = const_of(&i) {
            let x = v.first().map_or(0, |s| s.as_i64());
            if x < 0 || x >= n as i64 {
                return err(line, format!("index {x} is out of range"));
            }
            if let Some(bv) = const_of(&b) {
                if let Some(r) = bv.index(&b.ty, x as usize) {
                    return Ok(cst(r, elem, line));
                }
            }
        } else {
            if self.appendix_a() && !self.is_const_index_expr(&i) {
                let mut root = &b;
                while let ExprKind::Index(x, _) | ExprKind::Field(x, _) | ExprKind::Swizzle(x, _) = &root.kind {
                    root = x;
                }
                let vertex_uniform = self.stage() == crate::Stage::Vertex
                    && !elem.contains_sampler()
                    && matches!(root.kind, ExprKind::Var(VarRef::Global(g)) if self.unit.globals[g as usize].storage == Storage::Uniform);
                if !vertex_uniform {
                    return err(line, "index must be a constant-index-expression (ESSL 1.00 Appendix A)");
                }
            }
            if elem.contains_sampler() && self.es3() {
                return err(line, "sampler arrays must be indexed with constant integral expressions");
            }
            if let ExprKind::Var(VarRef::Global(g)) = b.kind {
                if let Storage::Block(_) = self.unit.globals[g as usize].storage {
                    return err(line, "uniform block arrays must be indexed with constant integral expressions");
                }
            }
        }
        Ok(mk(ExprKind::Index(Box::new(b), Box::new(i)), elem, line))
    }

    fn field(&mut self, b: tir::Expr, name: &str, line: Line) -> DResult<tir::Expr> {
        match &b.ty {
            Type::Struct(s) => {
                let Some(i) = s.fields.iter().position(|f| f.name == name) else {
                    return err(line, format!("'{name}' is not a field of '{}'", s.name));
                };
                let fty = s.fields[i].ty.clone();
                if let Some(v) = const_of(&b) {
                    if let Value::Composite(fs) = v {
                        if let Some(fv) = fs.get(i) {
                            return Ok(cst(fv.clone(), fty, line));
                        }
                    }
                }
                Ok(mk(ExprKind::Field(Box::new(b), i as u32), fty, line))
            }
            Type::Vector(s, n) => {
                let s = *s;
                let n = *n;
                if name.is_empty() || name.len() > 4 {
                    return err(line, format!("invalid swizzle '{name}'"));
                }
                let mut set = None;
                let mut comps = Vec::new();
                for c in name.chars() {
                    let Some((st, idx)) = swizzle_index(c) else {
                        return err(line, format!("invalid swizzle '{name}'"));
                    };
                    if set.is_some_and(|x| x != st) {
                        return err(line, format!("swizzle '{name}' mixes component sets"));
                    }
                    set = Some(st);
                    if idx >= n {
                        return err(line, format!("swizzle '{name}' is out of range for '{}'", b.ty));
                    }
                    comps.push(idx);
                }
                let ty = Type::vec(s, comps.len() as u8);
                if let Some(v) = const_of(&b) {
                    if let Some(r) = v.swizzle(&comps) {
                        return Ok(cst(r, ty, line));
                    }
                }
                Ok(mk(ExprKind::Swizzle(Box::new(b), comps), ty, line))
            }
            t => err(line, format!("cannot select a field of type '{t}'")),
        }
    }
}
