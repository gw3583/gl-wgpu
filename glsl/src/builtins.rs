//! Built-in variables and functions: availability per version and stage,
//! overload resolution and constant folding.

use crate::constant::{Sv, Value};
use crate::types::{Scalar, Type};
use crate::{BuiltinLimits, Extension, ExtensionSet, GlType, SamplerDim, ShaderVersion, Stage};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinVar {
    Position,
    PointSize,
    VertexId,
    InstanceId,
    FragCoord,
    FrontFacing,
    PointCoord,
    FragColor,
    FragData,
    SecondaryFragColor,
    SecondaryFragData,
    FragDepth,
    DepthRange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// Implicit derivatives in fragment shaders, level 0 in vertex shaders.
    Implicit,
    Bias,
    Lod,
    Grad,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexOp {
    pub proj: bool,
    pub level: Level,
    pub offset: bool,
    pub fetch: bool,
    pub size: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltinFn {
    Radians,
    Degrees,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Atan2,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Pow,
    Exp,
    Log,
    Exp2,
    Log2,
    Sqrt,
    InverseSqrt,
    Abs,
    Sign,
    Floor,
    Trunc,
    Round,
    RoundEven,
    Ceil,
    Fract,
    Mod,
    Modf,
    Min,
    Max,
    Clamp,
    Mix,
    MixBool,
    Step,
    SmoothStep,
    IsNan,
    IsInf,
    FloatBitsToInt,
    FloatBitsToUint,
    IntBitsToFloat,
    UintBitsToFloat,
    PackSnorm2x16,
    UnpackSnorm2x16,
    PackUnorm2x16,
    UnpackUnorm2x16,
    PackHalf2x16,
    UnpackHalf2x16,
    Length,
    Distance,
    Dot,
    Cross,
    Normalize,
    FaceForward,
    Reflect,
    Refract,
    MatrixCompMult,
    OuterProduct,
    Transpose,
    Determinant,
    Inverse,
    LessThan,
    LessThanEqual,
    GreaterThan,
    GreaterThanEqual,
    Equal,
    NotEqual,
    Any,
    All,
    Not,
    DFdx,
    DFdy,
    Fwidth,
    Texture(TexOp),
}

pub struct BuiltinCtx {
    pub version: ShaderVersion,
    pub stage: Stage,
    pub exts: ExtensionSet,
}

impl BuiltinCtx {
    fn es3(&self) -> bool {
        self.version == ShaderVersion::Es300
    }
}

/// A resolved built-in call.
pub struct Resolved {
    pub func: BuiltinFn,
    pub ret: Type,
    /// Argument indices that are `out` parameters.
    pub out_args: Vec<usize>,
    /// Argument index that must be a constant expression (texel offsets).
    pub const_arg: Option<usize>,
}

fn gen_kind(t: &Type) -> Option<(Scalar, u8)> {
    match t {
        Type::Scalar(s) => Some((*s, 1)),
        Type::Vector(s, n) => Some((*s, *n)),
        _ => None,
    }
}

fn is_gen(t: &Type, s: Scalar) -> bool {
    gen_kind(t).is_some_and(|(k, _)| k == s)
}

const BUILTIN_NAMES: &[&str] = &[
    "radians", "degrees", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
    "asinh", "acosh", "atanh", "pow", "exp", "log", "exp2", "log2", "sqrt", "inversesqrt", "abs",
    "sign", "floor", "trunc", "round", "roundEven", "ceil", "fract", "mod", "modf", "min", "max",
    "clamp", "mix", "step", "smoothstep", "isnan", "isinf", "floatBitsToInt", "floatBitsToUint",
    "intBitsToFloat", "uintBitsToFloat", "packSnorm2x16", "unpackSnorm2x16", "packUnorm2x16",
    "unpackUnorm2x16", "packHalf2x16", "unpackHalf2x16", "length", "distance", "dot", "cross",
    "normalize", "faceforward", "reflect", "refract", "matrixCompMult", "outerProduct",
    "transpose", "determinant", "inverse", "lessThan", "lessThanEqual", "greaterThan",
    "greaterThanEqual", "equal", "notEqual", "any", "all", "not", "dFdx", "dFdy", "fwidth",
    "texture2D", "texture2DProj", "texture2DLod", "texture2DProjLod", "textureCube",
    "textureCubeLod", "texture2DLodEXT", "texture2DProjLodEXT", "textureCubeLodEXT",
    "texture2DGradEXT", "texture2DProjGradEXT", "textureCubeGradEXT", "texture", "textureProj",
    "textureLod", "textureOffset", "texelFetch", "texelFetchOffset", "textureProjOffset",
    "textureLodOffset", "textureProjLod", "textureProjLodOffset", "textureGrad",
    "textureGradOffset", "textureProjGrad", "textureProjGradOffset", "textureSize",
];

const ES3_ONLY: &[&str] = &[
    "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "trunc", "round", "roundEven", "modf",
    "isnan", "isinf", "floatBitsToInt", "floatBitsToUint", "intBitsToFloat", "uintBitsToFloat",
    "packSnorm2x16", "unpackSnorm2x16", "packUnorm2x16", "unpackUnorm2x16", "packHalf2x16",
    "unpackHalf2x16", "outerProduct", "transpose", "determinant", "inverse", "texture",
    "textureProj", "textureLod", "textureOffset", "texelFetch", "texelFetchOffset",
    "textureProjOffset", "textureLodOffset", "textureProjLod", "textureProjLodOffset",
    "textureGrad", "textureGradOffset", "textureProjGrad", "textureProjGradOffset", "textureSize",
];

const ES1_ONLY: &[&str] = &[
    "texture2D", "texture2DProj", "texture2DLod", "texture2DProjLod", "textureCube",
    "textureCubeLod", "texture2DLodEXT", "texture2DProjLodEXT", "textureCubeLodEXT",
    "texture2DGradEXT", "texture2DProjGradEXT", "textureCubeGradEXT",
];

/// Whether `name` is a built-in function in this context.
pub fn is_builtin_function(name: &str, ctx: &BuiltinCtx) -> bool {
    if !BUILTIN_NAMES.contains(&name) {
        return false;
    }
    if ctx.es3() {
        !ES1_ONLY.contains(&name)
    } else {
        if ES3_ONLY.contains(&name) {
            return false;
        }
        match name {
            "dFdx" | "dFdy" | "fwidth" => ctx.exts.contains(Extension::OesStandardDerivatives),
            "texture2DLodEXT" | "texture2DProjLodEXT" | "textureCubeLodEXT" | "texture2DGradEXT"
            | "texture2DProjGradEXT" | "textureCubeGradEXT" => {
                ctx.exts.contains(Extension::ExtShaderTextureLod) && ctx.stage == Stage::Fragment
            }
            "texture2DLod" | "texture2DProjLod" | "textureCubeLod" => ctx.stage == Stage::Vertex,
            _ => true,
        }
    }
}

fn r(func: BuiltinFn, ret: Type) -> Option<Resolved> {
    Some(Resolved {
        func,
        ret,
        out_args: Vec::new(),
        const_arg: None,
    })
}

/// Resolves a call to a built-in function. `None` if no overload matches.
pub fn resolve(name: &str, args: &[Type], ctx: &BuiltinCtx) -> Option<Resolved> {
    use BuiltinFn as B;
    let es3 = ctx.es3();
    let n = args.len();
    let a0 = args.first();
    let float1 = |f: BuiltinFn| -> Option<Resolved> {
        if n == 1 && is_gen(&args[0], Scalar::Float) {
            r(f, args[0].clone())
        } else {
            None
        }
    };
    let same = |k: usize| n == k && args.iter().all(|a| *a == args[0]);
    match name {
        "radians" => float1(B::Radians),
        "degrees" => float1(B::Degrees),
        "sin" => float1(B::Sin),
        "cos" => float1(B::Cos),
        "tan" => float1(B::Tan),
        "asin" => float1(B::Asin),
        "acos" => float1(B::Acos),
        "atan" => {
            if n == 2 && same(2) && is_gen(&args[0], Scalar::Float) {
                r(B::Atan2, args[0].clone())
            } else {
                float1(B::Atan)
            }
        }
        "sinh" => float1(B::Sinh),
        "cosh" => float1(B::Cosh),
        "tanh" => float1(B::Tanh),
        "asinh" => float1(B::Asinh),
        "acosh" => float1(B::Acosh),
        "atanh" => float1(B::Atanh),
        "pow" if same(2) && is_gen(&args[0], Scalar::Float) => r(B::Pow, args[0].clone()),
        "exp" => float1(B::Exp),
        "log" => float1(B::Log),
        "exp2" => float1(B::Exp2),
        "log2" => float1(B::Log2),
        "sqrt" => float1(B::Sqrt),
        "inversesqrt" => float1(B::InverseSqrt),
        "abs" | "sign" => {
            let f = if name == "abs" { B::Abs } else { B::Sign };
            if n == 1 && (is_gen(&args[0], Scalar::Float) || (es3 && is_gen(&args[0], Scalar::Int))) {
                r(f, args[0].clone())
            } else {
                None
            }
        }
        "floor" => float1(B::Floor),
        "trunc" => float1(B::Trunc),
        "round" => float1(B::Round),
        "roundEven" => float1(B::RoundEven),
        "ceil" => float1(B::Ceil),
        "fract" => float1(B::Fract),
        "mod" => {
            if n == 2
                && is_gen(&args[0], Scalar::Float)
                && (args[1] == args[0] || args[1] == Type::FLOAT)
            {
                r(B::Mod, args[0].clone())
            } else {
                None
            }
        }
        "modf" => {
            if same(2) && is_gen(&args[0], Scalar::Float) {
                Some(Resolved {
                    func: B::Modf,
                    ret: args[0].clone(),
                    out_args: vec![1],
                    const_arg: None,
                })
            } else {
                None
            }
        }
        "min" | "max" => {
            let f = if name == "min" { B::Min } else { B::Max };
            let (k, _) = gen_kind(a0?)?;
            let ok_kind = k == Scalar::Float || (es3 && matches!(k, Scalar::Int | Scalar::Uint));
            if n == 2 && ok_kind && (args[1] == args[0] || args[1] == Type::Scalar(k)) {
                r(f, args[0].clone())
            } else {
                None
            }
        }
        "clamp" => {
            let (k, _) = gen_kind(a0?)?;
            let ok_kind = k == Scalar::Float || (es3 && matches!(k, Scalar::Int | Scalar::Uint));
            if n == 3
                && ok_kind
                && ((args[1] == args[0] && args[2] == args[0])
                    || (args[1] == Type::Scalar(k) && args[2] == Type::Scalar(k)))
            {
                r(B::Clamp, args[0].clone())
            } else {
                None
            }
        }
        "mix" => {
            if n != 3 || !is_gen(&args[0], Scalar::Float) || args[1] != args[0] {
                return None;
            }
            if args[2] == args[0] || args[2] == Type::FLOAT {
                r(B::Mix, args[0].clone())
            } else if es3 && args[2] == args[0].with_scalar(Scalar::Bool) {
                r(B::MixBool, args[0].clone())
            } else {
                None
            }
        }
        "step" => {
            if n == 2
                && is_gen(&args[1], Scalar::Float)
                && (args[0] == args[1] || args[0] == Type::FLOAT)
            {
                r(B::Step, args[1].clone())
            } else {
                None
            }
        }
        "smoothstep" => {
            if n == 3
                && is_gen(&args[2], Scalar::Float)
                && ((args[0] == args[2] && args[1] == args[2])
                    || (args[0] == Type::FLOAT && args[1] == Type::FLOAT))
            {
                r(B::SmoothStep, args[2].clone())
            } else {
                None
            }
        }
        "isnan" | "isinf" => {
            let f = if name == "isnan" { B::IsNan } else { B::IsInf };
            if n == 1 && is_gen(&args[0], Scalar::Float) {
                r(f, args[0].with_scalar(Scalar::Bool))
            } else {
                None
            }
        }
        "floatBitsToInt" if n == 1 && is_gen(&args[0], Scalar::Float) => {
            r(B::FloatBitsToInt, args[0].with_scalar(Scalar::Int))
        }
        "floatBitsToUint" if n == 1 && is_gen(&args[0], Scalar::Float) => {
            r(B::FloatBitsToUint, args[0].with_scalar(Scalar::Uint))
        }
        "intBitsToFloat" if n == 1 && is_gen(&args[0], Scalar::Int) => {
            r(B::IntBitsToFloat, args[0].with_scalar(Scalar::Float))
        }
        "uintBitsToFloat" if n == 1 && is_gen(&args[0], Scalar::Uint) => {
            r(B::UintBitsToFloat, args[0].with_scalar(Scalar::Float))
        }
        "packSnorm2x16" | "packUnorm2x16" | "packHalf2x16"
            if n == 1 && args[0] == Type::Vector(Scalar::Float, 2) =>
        {
            let f = match name {
                "packSnorm2x16" => B::PackSnorm2x16,
                "packUnorm2x16" => B::PackUnorm2x16,
                _ => B::PackHalf2x16,
            };
            r(f, Type::UINT)
        }
        "unpackSnorm2x16" | "unpackUnorm2x16" | "unpackHalf2x16" if n == 1 && args[0] == Type::UINT => {
            let f = match name {
                "unpackSnorm2x16" => B::UnpackSnorm2x16,
                "unpackUnorm2x16" => B::UnpackUnorm2x16,
                _ => B::UnpackHalf2x16,
            };
            r(f, Type::Vector(Scalar::Float, 2))
        }
        "length" if n == 1 && is_gen(&args[0], Scalar::Float) => r(B::Length, Type::FLOAT),
        "distance" if same(2) && is_gen(&args[0], Scalar::Float) => r(B::Distance, Type::FLOAT),
        "dot" if same(2) && is_gen(&args[0], Scalar::Float) => r(B::Dot, Type::FLOAT),
        "cross" if same(2) && args[0] == Type::Vector(Scalar::Float, 3) => r(B::Cross, args[0].clone()),
        "normalize" => float1(B::Normalize),
        "faceforward" if same(3) && is_gen(&args[0], Scalar::Float) => {
            r(B::FaceForward, args[0].clone())
        }
        "reflect" if same(2) && is_gen(&args[0], Scalar::Float) => r(B::Reflect, args[0].clone()),
        "refract"
            if n == 3
                && is_gen(&args[0], Scalar::Float)
                && args[1] == args[0]
                && args[2] == Type::FLOAT =>
        {
            r(B::Refract, args[0].clone())
        }
        "matrixCompMult" if same(2) => match args[0] {
            Type::Matrix(c, rr) if es3 || c == rr => r(B::MatrixCompMult, args[0].clone()),
            _ => None,
        },
        "outerProduct" if n == 2 => match (&args[0], &args[1]) {
            (Type::Vector(Scalar::Float, c), Type::Vector(Scalar::Float, rr)) => {
                r(B::OuterProduct, Type::Matrix(*rr, *c))
            }
            _ => None,
        },
        "transpose" if n == 1 => match args[0] {
            Type::Matrix(c, rr) => r(B::Transpose, Type::Matrix(rr, c)),
            _ => None,
        },
        "determinant" if n == 1 => match args[0] {
            Type::Matrix(c, rr) if c == rr => r(B::Determinant, Type::FLOAT),
            _ => None,
        },
        "inverse" if n == 1 => match args[0] {
            Type::Matrix(c, rr) if c == rr => r(B::Inverse, args[0].clone()),
            _ => None,
        },
        "lessThan" | "lessThanEqual" | "greaterThan" | "greaterThanEqual" | "equal" | "notEqual" => {
            if !same(2) {
                return None;
            }
            let Type::Vector(k, sz) = args[0] else { return None };
            let eq = matches!(name, "equal" | "notEqual");
            let ok = match k {
                Scalar::Float | Scalar::Int => true,
                Scalar::Uint => es3,
                Scalar::Bool => eq,
            };
            if !ok {
                return None;
            }
            let f = match name {
                "lessThan" => B::LessThan,
                "lessThanEqual" => B::LessThanEqual,
                "greaterThan" => B::GreaterThan,
                "greaterThanEqual" => B::GreaterThanEqual,
                "equal" => B::Equal,
                _ => B::NotEqual,
            };
            r(f, Type::Vector(Scalar::Bool, sz))
        }
        "any" | "all" if n == 1 && matches!(args[0], Type::Vector(Scalar::Bool, _)) => {
            r(if name == "any" { B::Any } else { B::All }, Type::BOOL)
        }
        "not" if n == 1 && matches!(args[0], Type::Vector(Scalar::Bool, _)) => r(B::Not, args[0].clone()),
        "dFdx" | "dFdy" | "fwidth" => {
            if ctx.stage != Stage::Fragment {
                return None;
            }
            let f = match name {
                "dFdx" => B::DFdx,
                "dFdy" => B::DFdy,
                _ => B::Fwidth,
            };
            float1(f)
        }
        _ => resolve_texture(name, args, ctx),
    }
}

fn sampler_coord_size(t: GlType) -> Option<u8> {
    let info = t.sampler_info()?;
    Some(match (info.dim, info.shadow) {
        (SamplerDim::D2, false) => 2,
        (SamplerDim::D2, true) => 3,
        (SamplerDim::D3, _) => 3,
        (SamplerDim::Cube, false) => 3,
        (SamplerDim::Cube, true) => 4,
        (SamplerDim::D2Array, false) => 3,
        (SamplerDim::D2Array, true) => 4,
    })
}

fn texel_type(t: GlType) -> Type {
    let info = t.sampler_info().expect("sampler");
    if info.shadow {
        return Type::FLOAT;
    }
    let s = match info.kind {
        crate::ScalarKind::Int => Scalar::Int,
        crate::ScalarKind::Uint => Scalar::Uint,
        _ => Scalar::Float,
    };
    Type::Vector(s, 4)
}

fn vecf(n: u8) -> Type {
    Type::vec(Scalar::Float, n)
}

fn veci(n: u8) -> Type {
    Type::vec(Scalar::Int, n)
}

fn resolve_texture(name: &str, args: &[Type], ctx: &BuiltinCtx) -> Option<Resolved> {
    let Some(Type::Sampler(st)) = args.first() else {
        return None;
    };
    let st = *st;
    let info = st.sampler_info()?;
    let frag = ctx.stage == Stage::Fragment;
    let rest = &args[1..];
    let op = |proj, level, offset| TexOp {
        proj,
        level,
        offset,
        fetch: false,
        size: false,
    };
    let make = |t: TexOp, const_arg: Option<usize>| -> Option<Resolved> {
        Some(Resolved {
            func: BuiltinFn::Texture(t),
            ret: texel_type(st),
            out_args: Vec::new(),
            const_arg,
        })
    };
    if !ctx.es3() {
        let is2d = st == GlType::Sampler2D || st == GlType::SamplerExternalOes;
        let cube = st == GlType::SamplerCube;
        let f = Type::FLOAT;
        return match name {
            "texture2D" if is2d => match rest {
                [c] if *c == vecf(2) => make(op(false, Level::Implicit, false), None),
                [c, b] if *c == vecf(2) && *b == f && frag => make(op(false, Level::Bias, false), None),
                _ => None,
            },
            "texture2DProj" if is2d => match rest {
                [c] if *c == vecf(3) || *c == vecf(4) => make(op(true, Level::Implicit, false), None),
                [c, b] if (*c == vecf(3) || *c == vecf(4)) && *b == f && frag => {
                    make(op(true, Level::Bias, false), None)
                }
                _ => None,
            },
            "texture2DLod" | "texture2DLodEXT" if st == GlType::Sampler2D => match rest {
                [c, l] if *c == vecf(2) && *l == f => make(op(false, Level::Lod, false), None),
                _ => None,
            },
            "texture2DProjLod" | "texture2DProjLodEXT" if st == GlType::Sampler2D => match rest {
                [c, l] if (*c == vecf(3) || *c == vecf(4)) && *l == f => {
                    make(op(true, Level::Lod, false), None)
                }
                _ => None,
            },
            "textureCube" if cube => match rest {
                [c] if *c == vecf(3) => make(op(false, Level::Implicit, false), None),
                [c, b] if *c == vecf(3) && *b == f && frag => make(op(false, Level::Bias, false), None),
                _ => None,
            },
            "textureCubeLod" | "textureCubeLodEXT" if cube => match rest {
                [c, l] if *c == vecf(3) && *l == f => make(op(false, Level::Lod, false), None),
                _ => None,
            },
            "texture2DGradEXT" if st == GlType::Sampler2D => match rest {
                [c, x, y] if *c == vecf(2) && *x == vecf(2) && *y == vecf(2) => {
                    make(op(false, Level::Grad, false), None)
                }
                _ => None,
            },
            "texture2DProjGradEXT" if st == GlType::Sampler2D => match rest {
                [c, x, y] if (*c == vecf(3) || *c == vecf(4)) && *x == vecf(2) && *y == vecf(2) => {
                    make(op(true, Level::Grad, false), None)
                }
                _ => None,
            },
            "textureCubeGradEXT" if cube => match rest {
                [c, x, y] if *c == vecf(3) && *x == vecf(3) && *y == vecf(3) => {
                    make(op(false, Level::Grad, false), None)
                }
                _ => None,
            },
            _ => None,
        };
    }
    if info.external {
        return match (name, rest) {
            ("texture", [c]) if *c == vecf(2) => make(op(false, Level::Implicit, false), None),
            ("textureProj", [c]) if *c == vecf(3) || *c == vecf(4) => {
                make(op(true, Level::Implicit, false), None)
            }
            _ => None,
        };
    }
    let cs = sampler_coord_size(st)?;
    let dim = info.dim;
    let shadow = info.shadow;
    let grad_size: u8 = match dim {
        SamplerDim::D3 | SamplerDim::Cube => 3,
        _ => 2,
    };
    let offset_size = grad_size;
    let f = Type::FLOAT;
    let is_cube = dim == SamplerDim::Cube;
    let is_array = dim == SamplerDim::D2Array;
    // Projective forms: 2D (vec3/vec4), 3D (vec4), 2DShadow (vec4).
    let proj_ok = |c: &Type| -> bool {
        match (dim, shadow) {
            (SamplerDim::D2, false) => *c == vecf(3) || *c == vecf(4),
            (SamplerDim::D3, false) | (SamplerDim::D2, true) => *c == vecf(4),
            _ => false,
        }
    };
    let off_ok = |o: &Type| *o == veci(offset_size) && !is_cube;
    match name {
        "texture" => match rest {
            [c] if *c == vecf(cs) => make(op(false, Level::Implicit, false), None),
            [c, b] if *c == vecf(cs) && *b == f && frag && !(is_array && shadow) => {
                make(op(false, Level::Bias, false), None)
            }
            _ => None,
        },
        "textureProj" => match rest {
            [c] if proj_ok(c) => make(op(true, Level::Implicit, false), None),
            [c, b] if proj_ok(c) && *b == f && frag => make(op(true, Level::Bias, false), None),
            _ => None,
        },
        "textureLod" => match rest {
            [c, l] if *c == vecf(cs) && *l == f && !(shadow && (is_cube || is_array)) => {
                make(op(false, Level::Lod, false), None)
            }
            _ => None,
        },
        "textureOffset" => match rest {
            [c, o] if *c == vecf(cs) && off_ok(o) && !(is_array && shadow) => {
                make(op(false, Level::Implicit, true), Some(2))
            }
            [c, o, b] if *c == vecf(cs) && off_ok(o) && *b == f && frag && !(is_array && shadow) => {
                make(op(false, Level::Bias, true), Some(2))
            }
            _ => None,
        },
        "texelFetch" | "texelFetchOffset" => {
            if shadow || is_cube {
                return None;
            }
            let fetch = TexOp {
                proj: false,
                level: Level::Lod,
                offset: name == "texelFetchOffset",
                fetch: true,
                size: false,
            };
            match rest {
                [c, l] if name == "texelFetch" && *c == veci(cs) && *l == Type::INT => make(fetch, None),
                [c, l, o] if name == "texelFetchOffset" && *c == veci(cs) && *l == Type::INT && off_ok(o) => {
                    make(fetch, Some(3))
                }
                _ => None,
            }
        }
        "textureProjOffset" => match rest {
            [c, o] if proj_ok(c) && off_ok(o) => make(op(true, Level::Implicit, true), Some(2)),
            [c, o, b] if proj_ok(c) && off_ok(o) && *b == f && frag => {
                make(op(true, Level::Bias, true), Some(2))
            }
            _ => None,
        },
        "textureLodOffset" => match rest {
            [c, l, o] if *c == vecf(cs) && *l == f && off_ok(o) && !(is_array && shadow) => {
                make(op(false, Level::Lod, true), Some(3))
            }
            _ => None,
        },
        "textureProjLod" => match rest {
            [c, l] if proj_ok(c) && *l == f => make(op(true, Level::Lod, false), None),
            _ => None,
        },
        "textureProjLodOffset" => match rest {
            [c, l, o] if proj_ok(c) && *l == f && off_ok(o) => make(op(true, Level::Lod, true), Some(3)),
            _ => None,
        },
        "textureGrad" => match rest {
            [c, x, y] if *c == vecf(cs) && *x == vecf(grad_size) && *y == vecf(grad_size) => {
                make(op(false, Level::Grad, false), None)
            }
            _ => None,
        },
        "textureGradOffset" => match rest {
            [c, x, y, o]
                if *c == vecf(cs) && *x == vecf(grad_size) && *y == vecf(grad_size) && off_ok(o) =>
            {
                make(op(false, Level::Grad, true), Some(4))
            }
            _ => None,
        },
        "textureProjGrad" => match rest {
            [c, x, y] if proj_ok(c) && *x == vecf(grad_size) && *y == vecf(grad_size) => {
                make(op(true, Level::Grad, false), None)
            }
            _ => None,
        },
        "textureProjGradOffset" => match rest {
            [c, x, y, o] if proj_ok(c) && *x == vecf(grad_size) && *y == vecf(grad_size) && off_ok(o) => {
                make(op(true, Level::Grad, true), Some(4))
            }
            _ => None,
        },
        "textureSize" => match rest {
            [l] if *l == Type::INT => Some(Resolved {
                func: BuiltinFn::Texture(TexOp {
                    proj: false,
                    level: Level::Lod,
                    offset: false,
                    fetch: false,
                    size: true,
                }),
                ret: veci(match dim {
                    SamplerDim::D3 | SamplerDim::D2Array => 3,
                    _ => 2,
                }),
                out_args: Vec::new(),
                const_arg: None,
            }),
            _ => None,
        },
        _ => None,
    }
}

/// Built-in variables visible in a shader, with their types, precision and
/// whether they are read-only.
pub fn builtin_var(
    name: &str,
    version: ShaderVersion,
    stage: Stage,
    exts: ExtensionSet,
    limits: &BuiltinLimits,
) -> Option<(BuiltinVar, Type, bool)> {
    let es3 = version == ShaderVersion::Es300;
    let vs = stage == Stage::Vertex;
    let fs = stage == Stage::Fragment;
    let v4 = Type::Vector(Scalar::Float, 4);
    Some(match name {
        "gl_Position" if vs => (BuiltinVar::Position, v4, false),
        "gl_PointSize" if vs => (BuiltinVar::PointSize, Type::FLOAT, false),
        "gl_VertexID" if vs && es3 => (BuiltinVar::VertexId, Type::INT, true),
        "gl_InstanceID" if vs && es3 => (BuiltinVar::InstanceId, Type::INT, true),
        "gl_FragCoord" if fs => (BuiltinVar::FragCoord, v4, true),
        "gl_FrontFacing" if fs => (BuiltinVar::FrontFacing, Type::BOOL, true),
        "gl_PointCoord" if fs => (BuiltinVar::PointCoord, Type::Vector(Scalar::Float, 2), true),
        "gl_FragColor" if fs && !es3 => (BuiltinVar::FragColor, v4, false),
        "gl_FragData" if fs && !es3 => {
            let n = if exts.contains(Extension::ExtDrawBuffers) {
                limits.max_draw_buffers.max(1)
            } else {
                1
            };
            (BuiltinVar::FragData, Type::Array(Box::new(v4), n), false)
        }
        "gl_SecondaryFragColorEXT" if fs && !es3 && exts.contains(Extension::ExtBlendFuncExtended) => {
            (BuiltinVar::SecondaryFragColor, v4, false)
        }
        "gl_SecondaryFragDataEXT" if fs && !es3 && exts.contains(Extension::ExtBlendFuncExtended) => {
            let n = limits.max_dual_source_draw_buffers.max(1);
            (BuiltinVar::SecondaryFragData, Type::Array(Box::new(v4), n), false)
        }
        "gl_DepthRange" => (BuiltinVar::DepthRange, depth_range_type(), true),
        "gl_FragDepth" if fs && es3 => (BuiltinVar::FragDepth, Type::FLOAT, false),
        "gl_FragDepthEXT" if fs && !es3 && exts.contains(Extension::ExtFragDepth) => {
            (BuiltinVar::FragDepth, Type::FLOAT, false)
        }
        _ => return None,
    })
}

pub const DEPTH_RANGE_STRUCT_ID: u32 = u32::MAX;

pub fn depth_range_type() -> Type {
    let f = |n: &str| crate::types::Field {
        name: n.to_string(),
        ty: Type::FLOAT,
        precision: Some(crate::types::Precision::High),
    };
    Type::Struct(std::sync::Arc::new(crate::types::StructType {
        id: DEPTH_RANGE_STRUCT_ID,
        name: "gl_DepthRangeParameters".to_string(),
        fields: vec![f("near"), f("far"), f("diff")],
    }))
}

/// Built-in constants (`gl_Max*`).
pub fn builtin_const(
    name: &str,
    version: ShaderVersion,
    exts: ExtensionSet,
    limits: &BuiltinLimits,
) -> Option<i32> {
    let es3 = version == ShaderVersion::Es300;
    let v = match name {
        "gl_MaxVertexAttribs" => limits.max_vertex_attribs as i32,
        "gl_MaxVertexUniformVectors" => limits.max_vertex_uniform_vectors as i32,
        "gl_MaxFragmentUniformVectors" => limits.max_fragment_uniform_vectors as i32,
        "gl_MaxVaryingVectors" if !es3 => limits.max_varying_vectors as i32,
        "gl_MaxVertexOutputVectors" if es3 => limits.max_vertex_output_vectors as i32,
        "gl_MaxFragmentInputVectors" if es3 => limits.max_fragment_input_vectors as i32,
        "gl_MaxVertexTextureImageUnits" => limits.max_vertex_texture_image_units as i32,
        "gl_MaxCombinedTextureImageUnits" => limits.max_combined_texture_image_units as i32,
        "gl_MaxTextureImageUnits" => limits.max_texture_image_units as i32,
        "gl_MaxDrawBuffers" => limits.max_draw_buffers as i32,
        "gl_MinProgramTexelOffset" if es3 => limits.min_program_texel_offset,
        "gl_MaxProgramTexelOffset" if es3 => limits.max_program_texel_offset,
        "gl_MaxDualSourceDrawBuffersEXT" if exts.contains(Extension::ExtBlendFuncExtended) => {
            limits.max_dual_source_draw_buffers as i32
        }
        _ => return None,
    };
    Some(v)
}

fn map_f(v: &Value, f: impl Fn(f32) -> f32) -> Option<Value> {
    Some(Value::Basic(v.basic()?.iter().map(|s| Sv::F(f(s.as_f32()))).collect()))
}

fn zip_f(a: &Value, b: &Value, f: impl Fn(f32, f32) -> f32) -> Option<Value> {
    let a = a.basic()?;
    let b = b.basic()?;
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let x = if a.len() == 1 { a[0] } else { *a.get(i)? };
        let y = if b.len() == 1 { b[0] } else { *b.get(i)? };
        out.push(Sv::F(f(x.as_f32(), y.as_f32())));
    }
    Some(Value::Basic(out))
}

fn zip3_f(a: &Value, b: &Value, c: &Value, f: impl Fn(f32, f32, f32) -> f32) -> Option<Value> {
    let a = a.basic()?;
    let b = b.basic()?;
    let c = c.basic()?;
    let n = a.len().max(b.len()).max(c.len());
    let pick = |v: &[Sv], i: usize| -> Option<f32> {
        Some(if v.len() == 1 { v[0] } else { *v.get(i)? }.as_f32())
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(Sv::F(f(pick(a, i)?, pick(b, i)?, pick(c, i)?)));
    }
    Some(Value::Basic(out))
}

fn zip_any(a: &Value, b: &Value, f: impl Fn(Sv, Sv) -> Option<Sv>) -> Option<Value> {
    let a = a.basic()?;
    let b = b.basic()?;
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let x = if a.len() == 1 { a[0] } else { *a.get(i)? };
        let y = if b.len() == 1 { b[0] } else { *b.get(i)? };
        out.push(f(x, y)?);
    }
    Some(Value::Basic(out))
}

fn cmp_sv(a: Sv, b: Sv) -> Option<std::cmp::Ordering> {
    match (a, b) {
        (Sv::F(x), Sv::F(y)) => x.partial_cmp(&y),
        (Sv::I(x), Sv::I(y)) => Some(x.cmp(&y)),
        (Sv::U(x), Sv::U(y)) => Some(x.cmp(&y)),
        _ => None,
    }
}

fn dot(a: &[Sv], b: &[Sv]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x.as_f32() * y.as_f32()).sum()
}

/// Determinant of `m[row][col]`.
fn det(m: &[Vec<f64>]) -> f64 {
    match m.len() {
        0 => 1.0,
        1 => m[0][0],
        n => (0..n).map(|j| m[0][j] * cofactor(m, 0, j)).sum(),
    }
}

fn cofactor(m: &[Vec<f64>], i: usize, j: usize) -> f64 {
    let minor: Vec<Vec<f64>> = m
        .iter()
        .enumerate()
        .filter(|(r, _)| *r != i)
        .map(|(_, row)| row.iter().enumerate().filter(|(c, _)| *c != j).map(|(_, x)| *x).collect())
        .collect();
    let d = det(&minor);
    if (i + j) % 2 == 1 { -d } else { d }
}

fn f32_to_half(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 0xff {
        return sign | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let e16 = e - 127 + 15;
    if e16 >= 0x1f {
        return sign | 0x7c00;
    }
    let (mant, shift) = if e16 <= 0 {
        if e16 < -10 {
            return sign;
        }
        (m | 0x80_0000, (14 - e16) as u32)
    } else {
        (m, 13)
    };
    let half = 1u32 << (shift - 1);
    let rest = mant & ((1 << shift) - 1);
    let mut h = mant >> shift;
    if rest > half || (rest == half && h & 1 == 1) {
        h += 1;
    }
    if e16 > 0 {
        sign | (((e16 as u32) << 10) + h) as u16
    } else {
        sign | h as u16
    }
}

fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    sign * match e {
        0 => m * 2f32.powi(-24),
        0x1f if m == 0.0 => f32::INFINITY,
        0x1f => f32::NAN,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// Folds a built-in call with constant arguments where the result is exact
/// enough to be used as a constant expression.
pub fn fold(func: BuiltinFn, args: &[(Type, Value)], ret: &Type) -> Option<Value> {
    use BuiltinFn as B;
    let a = args.first().map(|x| &x.1);
    let b = args.get(1).map(|x| &x.1);
    let c = args.get(2).map(|x| &x.1);
    Some(match func {
        B::Radians => map_f(a?, |x| x.to_radians())?,
        B::Degrees => map_f(a?, |x| x.to_degrees())?,
        B::Sin => map_f(a?, f32::sin)?,
        B::Cos => map_f(a?, f32::cos)?,
        B::Tan => map_f(a?, f32::tan)?,
        B::Asin => map_f(a?, f32::asin)?,
        B::Acos => map_f(a?, f32::acos)?,
        B::Atan => map_f(a?, f32::atan)?,
        B::Atan2 => zip_f(a?, b?, f32::atan2)?,
        B::Sinh => map_f(a?, f32::sinh)?,
        B::Cosh => map_f(a?, f32::cosh)?,
        B::Tanh => map_f(a?, f32::tanh)?,
        B::Asinh => map_f(a?, f32::asinh)?,
        B::Acosh => map_f(a?, f32::acosh)?,
        B::Atanh => map_f(a?, f32::atanh)?,
        B::Pow => zip_f(a?, b?, f32::powf)?,
        B::Exp => map_f(a?, f32::exp)?,
        B::Log => map_f(a?, f32::ln)?,
        B::Exp2 => map_f(a?, f32::exp2)?,
        B::Log2 => map_f(a?, f32::log2)?,
        B::Sqrt => map_f(a?, f32::sqrt)?,
        B::InverseSqrt => map_f(a?, |x| 1.0 / x.sqrt())?,
        B::Abs => Value::Basic(
            a?.basic()?
                .iter()
                .map(|s| match s {
                    Sv::F(f) => Sv::F(f.abs()),
                    Sv::I(i) => Sv::I(i.wrapping_abs()),
                    x => *x,
                })
                .collect(),
        ),
        B::Sign => Value::Basic(
            a?.basic()?
                .iter()
                .map(|s| match s {
                    Sv::F(f) => Sv::F(if *f > 0.0 {
                        1.0
                    } else if *f < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }),
                    Sv::I(i) => Sv::I(i.signum()),
                    x => *x,
                })
                .collect(),
        ),
        B::Floor => map_f(a?, f32::floor)?,
        B::Trunc => map_f(a?, f32::trunc)?,
        B::Round => map_f(a?, f32::round)?,
        B::RoundEven => map_f(a?, f32::round_ties_even)?,
        B::Ceil => map_f(a?, f32::ceil)?,
        B::Fract => map_f(a?, |x| x - x.floor())?,
        B::Mod => zip_f(a?, b?, |x, y| x - y * (x / y).floor())?,
        B::Min | B::Max => {
            let want = if func == B::Min {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            };
            zip_any(a?, b?, |x, y| Some(if cmp_sv(y, x)? == want { y } else { x }))?
        }
        B::Clamp => {
            let lo = zip_any(a?, b?, |x, y| Some(if cmp_sv(x, y)? == std::cmp::Ordering::Less { y } else { x }))?;
            zip_any(&lo, c?, |x, y| Some(if cmp_sv(x, y)? == std::cmp::Ordering::Greater { y } else { x }))?
        }
        B::Mix => zip3_f(a?, b?, c?, |x, y, t| x * (1.0 - t) + y * t)?,
        B::MixBool => {
            let (x, y, t) = (a?.basic()?, b?.basic()?, c?.basic()?);
            Value::Basic(
                (0..x.len())
                    .map(|i| if t.get(i).or(t.first()).is_some_and(|s| s.as_bool()) { y[i] } else { x[i] })
                    .collect(),
            )
        }
        B::DFdx | B::DFdy | B::Fwidth => map_f(a?, |_| 0.0)?,
        B::PackSnorm2x16 | B::PackUnorm2x16 | B::PackHalf2x16 => {
            let v = a?.basic()?;
            let enc = |x: f32| -> u32 {
                match func {
                    B::PackSnorm2x16 => ((x.clamp(-1.0, 1.0) * 32767.0).round() as i32 as u32) & 0xffff,
                    B::PackUnorm2x16 => (x.clamp(0.0, 1.0) * 65535.0).round() as u32,
                    _ => f32_to_half(x) as u32,
                }
            };
            Value::scalar(Sv::U(enc(v.first()?.as_f32()) | enc(v.get(1)?.as_f32()) << 16))
        }
        B::UnpackSnorm2x16 | B::UnpackUnorm2x16 | B::UnpackHalf2x16 => {
            let Sv::U(u) = a?.first()? else { return None };
            let dec = |h: u32| -> f32 {
                match func {
                    B::UnpackSnorm2x16 => (h as u16 as i16 as f32 / 32767.0).clamp(-1.0, 1.0),
                    B::UnpackUnorm2x16 => h as f32 / 65535.0,
                    _ => half_to_f32(h as u16),
                }
            };
            Value::Basic(vec![Sv::F(dec(u & 0xffff)), Sv::F(dec(u >> 16))])
        }
        B::OuterProduct => {
            let x = a?.basic()?;
            let y = b?.basic()?;
            Value::Basic(y.iter().flat_map(|r| x.iter().map(move |c| Sv::F(c.as_f32() * r.as_f32()))).collect())
        }
        B::Inverse => {
            let v: Vec<f64> = a?.basic()?.iter().map(|s| s.as_f32() as f64).collect();
            let n = (v.len() as f64).sqrt() as usize;
            let m: Vec<Vec<f64>> = (0..n).map(|r| (0..n).map(|c| v[c * n + r]).collect()).collect();
            let d = det(&m);
            let mut out = Vec::with_capacity(n * n);
            for c in 0..n {
                for r in 0..n {
                    out.push(Sv::F((cofactor(&m, c, r) / d) as f32));
                }
            }
            Value::Basic(out)
        }
        B::Step => {
            let n = ret.component_count() as usize;
            let e = a?.basic()?;
            let x = b?.basic()?;
            Value::Basic(
                (0..n)
                    .map(|i| {
                        let ev = if e.len() == 1 { e[0] } else { e[i] }.as_f32();
                        Sv::F(if x[i].as_f32() < ev { 0.0 } else { 1.0 })
                    })
                    .collect(),
            )
        }
        B::SmoothStep => zip3_f(a?, b?, c?, |e0, e1, x| {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        })?,
        B::Length => Value::scalar(Sv::F(dot(a?.basic()?, a?.basic()?).sqrt())),
        B::Distance => {
            let d = zip_f(a?, b?, |x, y| x - y)?;
            let d = d.basic()?;
            Value::scalar(Sv::F(dot(d, d).sqrt()))
        }
        B::Dot => Value::scalar(Sv::F(dot(a?.basic()?, b?.basic()?))),
        B::Cross => {
            let x: Vec<f32> = a?.basic()?.iter().map(|s| s.as_f32()).collect();
            let y: Vec<f32> = b?.basic()?.iter().map(|s| s.as_f32()).collect();
            Value::Basic(vec![
                Sv::F(x[1] * y[2] - y[1] * x[2]),
                Sv::F(x[2] * y[0] - y[2] * x[0]),
                Sv::F(x[0] * y[1] - y[0] * x[1]),
            ])
        }
        B::Normalize => {
            let v = a?.basic()?;
            let l = dot(v, v).sqrt();
            map_f(a?, |x| x / l)?
        }
        B::FaceForward => {
            let d = dot(c?.basic()?, b?.basic()?);
            if d < 0.0 {
                a?.clone()
            } else {
                map_f(a?, |x| -x)?
            }
        }
        B::Reflect => {
            let d = dot(b?.basic()?, a?.basic()?);
            zip_f(a?, b?, |i, n| i - 2.0 * d * n)?
        }
        B::Refract => {
            let eta = c?.first()?.as_f32();
            let d = dot(b?.basic()?, a?.basic()?);
            let k = 1.0 - eta * eta * (1.0 - d * d);
            if k < 0.0 {
                map_f(a?, |_| 0.0)?
            } else {
                zip_f(a?, b?, |i, n| eta * i - (eta * d + k.sqrt()) * n)?
            }
        }
        B::MatrixCompMult => zip_f(a?, b?, |x, y| x * y)?,
        B::Transpose => {
            let Type::Matrix(rc, rr) = *ret else { return None };
            let v = a?.basic()?;
            let (rc, rr) = (rc as usize, rr as usize);
            let mut out = Vec::with_capacity(rc * rr);
            for i in 0..rc {
                for j in 0..rr {
                    out.push(v[j * rc + i]);
                }
            }
            Value::Basic(out)
        }
        B::Determinant => {
            let v: Vec<f64> = a?.basic()?.iter().map(|s| s.as_f32() as f64).collect();
            let n = (v.len() as f64).sqrt() as usize;
            let m: Vec<Vec<f64>> = (0..n).map(|r| (0..n).map(|c| v[c * n + r]).collect()).collect();
            Value::scalar(Sv::F(det(&m) as f32))
        }
        B::LessThan | B::LessThanEqual | B::GreaterThan | B::GreaterThanEqual => {
            use std::cmp::Ordering::*;
            zip_any(a?, b?, |x, y| {
                let o = cmp_sv(x, y);
                Some(Sv::B(match func {
                    B::LessThan => o == Some(Less),
                    B::LessThanEqual => matches!(o, Some(Less | Equal)),
                    B::GreaterThan => o == Some(Greater),
                    _ => matches!(o, Some(Greater | Equal)),
                }))
            })?
        }
        B::Equal => zip_any(a?, b?, |x, y| Some(Sv::B(x == y)))?,
        B::NotEqual => zip_any(a?, b?, |x, y| Some(Sv::B(x != y)))?,
        B::Any => Value::scalar(Sv::B(a?.basic()?.iter().any(|s| s.as_bool()))),
        B::All => Value::scalar(Sv::B(a?.basic()?.iter().all(|s| s.as_bool()))),
        B::Not => Value::Basic(a?.basic()?.iter().map(|s| Sv::B(!s.as_bool())).collect()),
        B::IsNan => Value::Basic(a?.basic()?.iter().map(|s| Sv::B(s.as_f32().is_nan())).collect()),
        B::IsInf => Value::Basic(a?.basic()?.iter().map(|s| Sv::B(s.as_f32().is_infinite())).collect()),
        B::FloatBitsToInt => Value::Basic(a?.basic()?.iter().map(|s| Sv::I(s.as_f32().to_bits() as i32)).collect()),
        B::FloatBitsToUint => Value::Basic(a?.basic()?.iter().map(|s| Sv::U(s.as_f32().to_bits())).collect()),
        B::IntBitsToFloat | B::UintBitsToFloat => Value::Basic(
            a?.basic()?
                .iter()
                .map(|s| {
                    Sv::F(f32::from_bits(match s {
                        Sv::I(i) => *i as u32,
                        Sv::U(u) => *u,
                        _ => 0,
                    }))
                })
                .collect(),
        ),
        _ => return None,
    })
}
