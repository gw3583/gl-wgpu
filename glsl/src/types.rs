//! GLSL types as seen by semantic analysis, linking and lowering.

use std::fmt;
use std::sync::Arc;

use crate::GlType;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scalar {
    Float,
    Int,
    Uint,
    Bool,
}

impl Scalar {
    pub fn name(self) -> &'static str {
        match self {
            Scalar::Float => "float",
            Scalar::Int => "int",
            Scalar::Uint => "uint",
            Scalar::Bool => "bool",
        }
    }

    fn vec_prefix(self) -> &'static str {
        match self {
            Scalar::Float => "",
            Scalar::Int => "i",
            Scalar::Uint => "u",
            Scalar::Bool => "b",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Precision {
    Low,
    Medium,
    High,
}

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Precision::Low => "lowp",
            Precision::Medium => "mediump",
            Precision::High => "highp",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Field {
    pub name: String,
    pub ty: Type,
    pub precision: Option<Precision>,
}

#[derive(Debug)]
pub struct StructType {
    /// Unique within one compiled shader.
    pub id: u32,
    pub name: String,
    pub fields: Vec<Field>,
}

#[derive(Clone, Debug)]
pub enum Type {
    Void,
    Scalar(Scalar),
    Vector(Scalar, u8),
    /// Columns, rows.
    Matrix(u8, u8),
    Sampler(GlType),
    Struct(Arc<StructType>),
    /// Length 0 means unsized (only before the size is known).
    Array(Box<Type>, u32),
}

impl PartialEq for Type {
    fn eq(&self, other: &Type) -> bool {
        match (self, other) {
            (Type::Void, Type::Void) => true,
            (Type::Scalar(a), Type::Scalar(b)) => a == b,
            (Type::Vector(a, n), Type::Vector(b, m)) => a == b && n == m,
            (Type::Matrix(a, b), Type::Matrix(c, d)) => a == c && b == d,
            (Type::Sampler(a), Type::Sampler(b)) => a == b,
            (Type::Struct(a), Type::Struct(b)) => a.id == b.id,
            (Type::Array(a, n), Type::Array(b, m)) => n == m && a == b,
            _ => false,
        }
    }
}

impl Eq for Type {}

impl Type {
    pub const FLOAT: Type = Type::Scalar(Scalar::Float);
    pub const INT: Type = Type::Scalar(Scalar::Int);
    pub const UINT: Type = Type::Scalar(Scalar::Uint);
    pub const BOOL: Type = Type::Scalar(Scalar::Bool);

    pub fn vec(s: Scalar, n: u8) -> Type {
        if n == 1 {
            Type::Scalar(s)
        } else {
            Type::Vector(s, n)
        }
    }

    pub fn scalar(&self) -> Option<Scalar> {
        match self {
            Type::Scalar(s) | Type::Vector(s, _) => Some(*s),
            Type::Matrix(..) => Some(Scalar::Float),
            _ => None,
        }
    }

    pub fn is_scalar(&self) -> bool {
        matches!(self, Type::Scalar(_))
    }

    pub fn is_vector(&self) -> bool {
        matches!(self, Type::Vector(..))
    }

    pub fn is_matrix(&self) -> bool {
        matches!(self, Type::Matrix(..))
    }

    pub fn is_array(&self) -> bool {
        matches!(self, Type::Array(..))
    }

    pub fn is_struct(&self) -> bool {
        matches!(self, Type::Struct(_))
    }

    pub fn is_sampler(&self) -> bool {
        matches!(self, Type::Sampler(_))
    }

    pub fn is_void(&self) -> bool {
        matches!(self, Type::Void)
    }

    /// Scalars, vectors and matrices.
    pub fn is_numeric_or_bool(&self) -> bool {
        matches!(self, Type::Scalar(_) | Type::Vector(..) | Type::Matrix(..))
    }

    /// Number of components of a scalar, vector or matrix.
    pub fn component_count(&self) -> u32 {
        match self {
            Type::Scalar(_) => 1,
            Type::Vector(_, n) => *n as u32,
            Type::Matrix(c, r) => (*c as u32) * (*r as u32),
            _ => 0,
        }
    }

    pub fn vector_size(&self) -> u8 {
        match self {
            Type::Scalar(_) => 1,
            Type::Vector(_, n) => *n,
            _ => 0,
        }
    }

    pub fn with_scalar(&self, s: Scalar) -> Type {
        match self {
            Type::Scalar(_) => Type::Scalar(s),
            Type::Vector(_, n) => Type::Vector(s, *n),
            t => t.clone(),
        }
    }

    pub fn element(&self) -> Option<Type> {
        match self {
            Type::Array(t, _) => Some((**t).clone()),
            Type::Vector(s, _) => Some(Type::Scalar(*s)),
            Type::Matrix(_, r) => Some(Type::Vector(Scalar::Float, *r)),
            _ => None,
        }
    }

    /// Whether the type is or contains a sampler.
    pub fn contains_sampler(&self) -> bool {
        match self {
            Type::Sampler(_) => true,
            Type::Array(t, _) => t.contains_sampler(),
            Type::Struct(s) => s.fields.iter().any(|f| f.ty.contains_sampler()),
            _ => false,
        }
    }

    pub fn contains_array(&self) -> bool {
        match self {
            Type::Array(..) => true,
            Type::Struct(s) => s.fields.iter().any(|f| f.ty.contains_array()),
            _ => false,
        }
    }

    pub fn contains_struct(&self) -> bool {
        match self {
            Type::Struct(_) => true,
            Type::Array(t, _) => t.contains_struct(),
            _ => false,
        }
    }

    pub fn contains_bool(&self) -> bool {
        match self {
            Type::Scalar(Scalar::Bool) | Type::Vector(Scalar::Bool, _) => true,
            Type::Array(t, _) => t.contains_bool(),
            Type::Struct(s) => s.fields.iter().any(|f| f.ty.contains_bool()),
            _ => false,
        }
    }

    pub fn is_integer(&self) -> bool {
        matches!(
            self,
            Type::Scalar(Scalar::Int | Scalar::Uint) | Type::Vector(Scalar::Int | Scalar::Uint, _)
        )
    }

    /// The `GL_*` type of a basic type.
    pub fn gl_type(&self) -> Option<GlType> {
        use GlType::*;
        Some(match self {
            Type::Scalar(Scalar::Float) => Float,
            Type::Scalar(Scalar::Int) => Int,
            Type::Scalar(Scalar::Uint) => UnsignedInt,
            Type::Scalar(Scalar::Bool) => Bool,
            Type::Vector(s, n) => match (s, n) {
                (Scalar::Float, 2) => FloatVec2,
                (Scalar::Float, 3) => FloatVec3,
                (Scalar::Float, 4) => FloatVec4,
                (Scalar::Int, 2) => IntVec2,
                (Scalar::Int, 3) => IntVec3,
                (Scalar::Int, 4) => IntVec4,
                (Scalar::Uint, 2) => UnsignedIntVec2,
                (Scalar::Uint, 3) => UnsignedIntVec3,
                (Scalar::Uint, 4) => UnsignedIntVec4,
                (Scalar::Bool, 2) => BoolVec2,
                (Scalar::Bool, 3) => BoolVec3,
                (Scalar::Bool, 4) => BoolVec4,
                _ => return None,
            },
            Type::Matrix(c, r) => match (c, r) {
                (2, 2) => FloatMat2,
                (3, 3) => FloatMat3,
                (4, 4) => FloatMat4,
                (2, 3) => FloatMat2x3,
                (2, 4) => FloatMat2x4,
                (3, 2) => FloatMat3x2,
                (3, 4) => FloatMat3x4,
                (4, 2) => FloatMat4x2,
                (4, 3) => FloatMat4x3,
                _ => return None,
            },
            Type::Sampler(t) => *t,
            _ => return None,
        })
    }

    /// Number of vertex attribute or varying locations (vec4 slots) used.
    pub fn location_count(&self) -> u32 {
        match self {
            Type::Matrix(c, _) => *c as u32,
            Type::Array(t, n) => t.location_count() * n,
            Type::Struct(s) => s.fields.iter().map(|f| f.ty.location_count()).sum(),
            _ => 1,
        }
    }

    /// Structural equality, used to match types across shaders at link time.
    pub fn same_shape(&self, other: &Type) -> bool {
        match (self, other) {
            (Type::Struct(a), Type::Struct(b)) => {
                a.name == b.name
                    && a.fields.len() == b.fields.len()
                    && a.fields.iter().zip(&b.fields).all(|(x, y)| {
                        x.name == y.name && x.ty.same_shape(&y.ty) && x.precision == y.precision
                    })
            }
            (Type::Array(a, n), Type::Array(b, m)) => n == m && a.same_shape(b),
            _ => self == other,
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Type::Void => f.write_str("void"),
            Type::Scalar(s) => f.write_str(s.name()),
            Type::Vector(s, n) => write!(f, "{}vec{}", s.vec_prefix(), n),
            Type::Matrix(c, r) if c == r => write!(f, "mat{c}"),
            Type::Matrix(c, r) => write!(f, "mat{c}x{r}"),
            Type::Sampler(t) => f.write_str(t.glsl_name()),
            Type::Struct(s) => write!(f, "struct {}", s.name),
            Type::Array(t, n) => write!(f, "{t}[{n}]"),
        }
    }
}
