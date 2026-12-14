//! Compile-time constant values and folding of operators and constructors.

use crate::tir::{BinOp, UnOp};
use crate::types::{Scalar, Type};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sv {
    F(f32),
    I(i32),
    U(u32),
    B(bool),
}

impl Sv {
    pub fn kind(self) -> Scalar {
        match self {
            Sv::F(_) => Scalar::Float,
            Sv::I(_) => Scalar::Int,
            Sv::U(_) => Scalar::Uint,
            Sv::B(_) => Scalar::Bool,
        }
    }

    pub fn convert(self, to: Scalar) -> Sv {
        match (self, to) {
            (Sv::F(f), Scalar::Float) => Sv::F(f),
            (Sv::F(f), Scalar::Int) => Sv::I(f as i32),
            (Sv::F(f), Scalar::Uint) => Sv::U(if f < 0.0 { (f as i32) as u32 } else { f as u32 }),
            (Sv::F(f), Scalar::Bool) => Sv::B(f != 0.0),
            (Sv::I(i), Scalar::Float) => Sv::F(i as f32),
            (Sv::I(i), Scalar::Int) => Sv::I(i),
            (Sv::I(i), Scalar::Uint) => Sv::U(i as u32),
            (Sv::I(i), Scalar::Bool) => Sv::B(i != 0),
            (Sv::U(u), Scalar::Float) => Sv::F(u as f32),
            (Sv::U(u), Scalar::Int) => Sv::I(u as i32),
            (Sv::U(u), Scalar::Uint) => Sv::U(u),
            (Sv::U(u), Scalar::Bool) => Sv::B(u != 0),
            (Sv::B(b), Scalar::Float) => Sv::F(b as u32 as f32),
            (Sv::B(b), Scalar::Int) => Sv::I(b as i32),
            (Sv::B(b), Scalar::Uint) => Sv::U(b as u32),
            (Sv::B(b), Scalar::Bool) => Sv::B(b),
        }
    }

    pub fn as_f32(self) -> f32 {
        match self.convert(Scalar::Float) {
            Sv::F(f) => f,
            _ => 0.0,
        }
    }

    pub fn as_i64(self) -> i64 {
        match self {
            Sv::I(i) => i as i64,
            Sv::U(u) => u as i64,
            Sv::F(f) => f as i64,
            Sv::B(b) => b as i64,
        }
    }

    pub fn as_bool(self) -> bool {
        matches!(self.convert(Scalar::Bool), Sv::B(true))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Components of a scalar, vector or matrix (column major).
    Basic(Vec<Sv>),
    /// Elements of an array or fields of a struct.
    Composite(Vec<Value>),
}

impl Value {
    pub fn scalar(s: Sv) -> Value {
        Value::Basic(vec![s])
    }

    pub fn basic(&self) -> Option<&[Sv]> {
        match self {
            Value::Basic(v) => Some(v),
            _ => None,
        }
    }

    pub fn first(&self) -> Option<Sv> {
        self.basic().and_then(|v| v.first().copied())
    }

    pub fn zero(ty: &Type) -> Value {
        match ty {
            Type::Array(t, n) => Value::Composite((0..*n).map(|_| Value::zero(t)).collect()),
            Type::Struct(s) => Value::Composite(s.fields.iter().map(|f| Value::zero(&f.ty)).collect()),
            t => {
                let s = t.scalar().unwrap_or(Scalar::Float);
                Value::Basic(vec![Sv::F(0.0).convert(s); t.component_count() as usize])
            }
        }
    }

    pub fn index(&self, ty: &Type, i: usize) -> Option<Value> {
        match (self, ty) {
            (Value::Composite(v), _) => v.get(i).cloned(),
            (Value::Basic(v), Type::Matrix(_, r)) => {
                let r = *r as usize;
                v.get(i * r..i * r + r).map(|s| Value::Basic(s.to_vec()))
            }
            (Value::Basic(v), Type::Vector(..)) => v.get(i).map(|s| Value::scalar(*s)),
            _ => None,
        }
    }

    pub fn swizzle(&self, comps: &[u8]) -> Option<Value> {
        let v = self.basic()?;
        let mut out = Vec::new();
        for c in comps {
            out.push(*v.get(*c as usize)?);
        }
        Some(Value::Basic(out))
    }
}

/// Folds a constructor of `ty` from argument values.
pub fn construct(ty: &Type, args: &[(Type, Value)]) -> Option<Value> {
    match ty {
        Type::Struct(_) | Type::Array(..) => {
            Some(Value::Composite(args.iter().map(|(_, v)| v.clone()).collect()))
        }
        Type::Scalar(s) | Type::Vector(s, _) => {
            let n = ty.component_count() as usize;
            let mut comps: Vec<Sv> = Vec::new();
            for (_, v) in args {
                comps.extend_from_slice(v.basic()?);
            }
            if args.len() == 1 && args[0].0.is_scalar() {
                return Some(Value::Basic(vec![comps[0].convert(*s); n]));
            }
            if comps.len() < n {
                return None;
            }
            Some(Value::Basic(comps[..n].iter().map(|c| c.convert(*s)).collect()))
        }
        Type::Matrix(c, r) => {
            let (c, r) = (*c as usize, *r as usize);
            if args.len() == 1 && args[0].0.is_scalar() {
                let d = args[0].1.first()?.as_f32();
                let mut out = vec![Sv::F(0.0); c * r];
                for i in 0..c.min(r) {
                    out[i * r + i] = Sv::F(d);
                }
                return Some(Value::Basic(out));
            }
            if args.len() == 1 {
                if let Type::Matrix(sc, sr) = args[0].0 {
                    let (sc, sr) = (sc as usize, sr as usize);
                    let src = args[0].1.basic()?;
                    let mut out = vec![Sv::F(0.0); c * r];
                    for i in 0..c {
                        for j in 0..r {
                            out[i * r + j] = if i < sc && j < sr {
                                src[i * sr + j]
                            } else {
                                Sv::F(if i == j { 1.0 } else { 0.0 })
                            };
                        }
                    }
                    return Some(Value::Basic(out));
                }
            }
            let mut comps = Vec::new();
            for (_, v) in args {
                comps.extend(v.basic()?.iter().map(|s| s.convert(Scalar::Float)));
            }
            if comps.len() < c * r {
                return None;
            }
            comps.truncate(c * r);
            Some(Value::Basic(comps))
        }
        _ => None,
    }
}

pub fn unary(op: UnOp, v: &Value) -> Option<Value> {
    let comps = v.basic()?;
    let out = comps
        .iter()
        .map(|s| match (op, *s) {
            (UnOp::Neg, Sv::F(f)) => Some(Sv::F(-f)),
            (UnOp::Neg, Sv::I(i)) => Some(Sv::I(i.wrapping_neg())),
            (UnOp::Neg, Sv::U(u)) => Some(Sv::U(u.wrapping_neg())),
            (UnOp::Not, Sv::B(b)) => Some(Sv::B(!b)),
            (UnOp::BitNot, Sv::I(i)) => Some(Sv::I(!i)),
            (UnOp::BitNot, Sv::U(u)) => Some(Sv::U(!u)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    Some(Value::Basic(out))
}

fn scalar_op(op: BinOp, a: Sv, b: Sv) -> Option<Sv> {
    use BinOp::*;
    if matches!(op, Shl | Shr) {
        let s = (b.as_i64() & 31) as u32;
        return Some(match (a, op) {
            (Sv::I(v), Shl) => Sv::I(v.wrapping_shl(s)),
            (Sv::I(v), _) => Sv::I(v.wrapping_shr(s)),
            (Sv::U(v), Shl) => Sv::U(v.wrapping_shl(s)),
            (Sv::U(v), _) => Sv::U(v.wrapping_shr(s)),
            _ => return None,
        });
    }
    Some(match (a, b) {
        (Sv::F(x), Sv::F(y)) => match op {
            Add => Sv::F(x + y),
            Sub => Sv::F(x - y),
            Mul => Sv::F(x * y),
            Div => Sv::F(x / y),
            Lt => Sv::B(x < y),
            Gt => Sv::B(x > y),
            Le => Sv::B(x <= y),
            Ge => Sv::B(x >= y),
            Eq => Sv::B(x == y),
            Ne => Sv::B(x != y),
            _ => return None,
        },
        (Sv::I(x), Sv::I(y)) => match op {
            Add => Sv::I(x.wrapping_add(y)),
            Sub => Sv::I(x.wrapping_sub(y)),
            Mul => Sv::I(x.wrapping_mul(y)),
            Div => Sv::I(if y == 0 { 0 } else { x.wrapping_div(y) }),
            Mod => Sv::I(if y == 0 { 0 } else { x.wrapping_rem(y) }),
            BitAnd => Sv::I(x & y),
            BitOr => Sv::I(x | y),
            BitXor => Sv::I(x ^ y),
            Lt => Sv::B(x < y),
            Gt => Sv::B(x > y),
            Le => Sv::B(x <= y),
            Ge => Sv::B(x >= y),
            Eq => Sv::B(x == y),
            Ne => Sv::B(x != y),
            _ => return None,
        },
        (Sv::U(x), Sv::U(y)) => match op {
            Add => Sv::U(x.wrapping_add(y)),
            Sub => Sv::U(x.wrapping_sub(y)),
            Mul => Sv::U(x.wrapping_mul(y)),
            Div => Sv::U(if y == 0 { u32::MAX } else { x / y }),
            Mod => Sv::U(if y == 0 { 0 } else { x % y }),
            BitAnd => Sv::U(x & y),
            BitOr => Sv::U(x | y),
            BitXor => Sv::U(x ^ y),
            Lt => Sv::B(x < y),
            Gt => Sv::B(x > y),
            Le => Sv::B(x <= y),
            Ge => Sv::B(x >= y),
            Eq => Sv::B(x == y),
            Ne => Sv::B(x != y),
            _ => return None,
        },
        (Sv::B(x), Sv::B(y)) => match op {
            Eq => Sv::B(x == y),
            Ne | Xor => Sv::B(x != y),
            _ => return None,
        },
        _ => return None,
    })
}

/// Folds a binary operator. `lt`/`rt` are the operand types and `ty` the
/// result type.
pub fn binary(op: BinOp, lt: &Type, l: &Value, rt: &Type, r: &Value, ty: &Type) -> Option<Value> {
    use BinOp::*;
    if matches!(op, Eq | Ne) {
        let eq = values_equal(l, r);
        return Some(Value::scalar(Sv::B(if op == Eq { eq } else { !eq })));
    }
    if op == Mul && (lt.is_matrix() || rt.is_matrix()) && !(lt.is_scalar() || rt.is_scalar()) {
        return matmul(lt, l.basic()?, rt, r.basic()?);
    }
    let a = l.basic()?;
    let b = r.basic()?;
    let n = ty.component_count().max(1) as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let x = if a.len() == 1 { a[0] } else { *a.get(i)? };
        let y = if b.len() == 1 { b[0] } else { *b.get(i)? };
        out.push(scalar_op(op, x, y)?);
    }
    Some(Value::Basic(out))
}

fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Basic(x), Value::Basic(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p == q),
        (Value::Composite(x), Value::Composite(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| values_equal(p, q))
        }
        _ => false,
    }
}

fn matmul(lt: &Type, a: &[Sv], rt: &Type, b: &[Sv]) -> Option<Value> {
    let fa: Vec<f32> = a.iter().map(|s| s.as_f32()).collect();
    let fb: Vec<f32> = b.iter().map(|s| s.as_f32()).collect();
    match (lt, rt) {
        (Type::Matrix(ac, ar), Type::Matrix(bc, br)) if ac == br => {
            let (ac, ar, bc) = (*ac as usize, *ar as usize, *bc as usize);
            let mut out = vec![Sv::F(0.0); bc * ar];
            for j in 0..bc {
                for i in 0..ar {
                    let mut s = 0.0;
                    for k in 0..ac {
                        s += fa[k * ar + i] * fb[j * ac + k];
                    }
                    out[j * ar + i] = Sv::F(s);
                }
            }
            Some(Value::Basic(out))
        }
        (Type::Matrix(ac, ar), Type::Vector(_, n)) if *ac == *n => {
            let (ac, ar) = (*ac as usize, *ar as usize);
            let out = (0..ar)
                .map(|i| Sv::F((0..ac).map(|k| fa[k * ar + i] * fb[k]).sum()))
                .collect();
            Some(Value::Basic(out))
        }
        (Type::Vector(_, n), Type::Matrix(bc, br)) if *br == *n => {
            let (bc, br) = (*bc as usize, *br as usize);
            let out = (0..bc)
                .map(|j| Sv::F((0..br).map(|k| fa[k] * fb[j * br + k]).sum()))
                .collect();
            Some(Value::Basic(out))
        }
        _ => None,
    }
}
