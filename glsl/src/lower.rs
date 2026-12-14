//! Lowering of linked typed IR to one `naga::Module` per stage, including the
//! clip-space fix-up at the end of the vertex entry point.

use std::collections::HashMap;

use naga::{
    BinaryOperator as Bo, Block, Expression as E, Handle, Literal, MathFunction as Mf, Span,
    Statement as S, TypeInner as Ti, VectorSize,
};

use crate::ast::Interp;
use crate::builtins::{BuiltinFn, BuiltinVar, Level, TexOp};
use crate::constant::{Sv, Value};
use crate::layout::{self, io_slots, struct_offsets};
use crate::tir::{self, BinOp, ExprKind, LogicOp, ParamQual, Storage, TypedUnit, UnOp, VarRef};
use crate::types::{Scalar, Type};
use crate::{GlType, ResourceBinding, SamplerDim, SamplerSlot, ScalarKind, Stage};

type H = Handle<E>;
type LResult<T> = Result<T, String>;

const SP: Span = Span::UNDEFINED;

/// Interpolation chosen at link time for one varying, used by both stages.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VaryingInterp {
    pub flat: bool,
    pub centroid: bool,
}

/// What lowering needs from the linker for one stage.
#[derive(Default)]
pub(crate) struct StageLayout {
    /// Binding, members (name, type) and size of the generated default block.
    pub default_block: Option<(ResourceBinding, Vec<(String, Type)>)>,
    /// Global index -> member index in the default block.
    pub uniform_member: HashMap<u32, u32>,
    /// Global index -> slot of every sampler leaf in canonical order.
    pub sampler_slots: HashMap<u32, Vec<SamplerSlot>>,
    /// Block index -> binding of each array element.
    pub block_bindings: HashMap<u32, Vec<ResourceBinding>>,
    /// Global index, base location and interpolation of active inputs.
    pub inputs: Vec<(u32, u32, VaryingInterp)>,
    pub outputs: Vec<(u32, u32, VaryingInterp)>,
    /// Fragment outputs (globals) with dual-source blend index 1.
    pub blend_index: std::collections::HashSet<u32>,
    /// Varying location of `gl_PointCoord`.
    pub point_coord: Option<u32>,
    /// Parameters of the point entry point; vertex only.
    pub point_params: Option<ResourceBinding>,
    pub tf: Option<TfLayout>,
    /// (global, sampler leaf) -> default block member holding its
    /// `IntegerSamplerParams` state.
    pub int_params: HashMap<(u32, u32), u32>,
}

pub(crate) fn is_integer_sampler(st: GlType) -> bool {
    st.sampler_info().is_some_and(|i| !i.shadow && i.kind != ScalarKind::Float)
}

pub(crate) const POINT_ENTRY: &str = "vs_point";
pub(crate) const TF_ENTRY: &str = "vs_tf";

pub(crate) struct TfLayout {
    pub params: ResourceBinding,
    /// Binding and stride in words of each buffer.
    pub buffers: Vec<(ResourceBinding, u32)>,
    pub captures: Vec<TfCapture>,
}

/// One captured varying: `path` from global `source` (`None` when the shader
/// never declares it, captured as zeros) to a value of type `ty`, stored at
/// word `offset` of the vertex record in `buffer`.
pub(crate) struct TfCapture {
    pub source: Option<u32>,
    pub path: Vec<u32>,
    pub ty: Type,
    pub buffer: u32,
    pub offset: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Variant {
    Main,
    Point,
    Tf,
}

#[derive(Clone, Debug)]
enum Repr {
    Natural,
    /// bool or bvecN stored as u32 or uvecN.
    BoolU32,
    /// A scalar or vector of `n` components in a 16-byte vec4 slot.
    Padded { n: u8, bool: bool },
    /// A matrix with 2 rows, stored as an array of vec4 columns.
    MatCols { rows: u8 },
    /// A row-major matrix: stored as its transpose with `inner` repr.
    RowMajor(Box<Repr>),
    Array(Box<Repr>),
    /// Per GLSL field: struct member index and repr, `None` for fields that
    /// take no space (samplers).
    Struct(Vec<Option<(u32, Repr)>>),
}

#[derive(Clone, Debug)]
enum Place {
    Ptr {
        ptr: H,
        ty: Type,
        repr: Repr,
        /// Uniform global and constant path, for finding samplers in structs.
        root: Option<(Root, Vec<u32>)>,
    },
    Swizzle {
        base: Box<Place>,
        comps: Vec<u8>,
    },
    BlockArray(u32),
    Sampler(H, H),
    SamplerPath(Root, Vec<u32>),
    Value(H, Type),
}

#[derive(Clone, Copy, Debug)]
enum Root {
    Global(u32),
    Local(u32),
}

#[derive(Clone, Copy)]
enum LocalSlot {
    None,
    Var(H),
    Ptr(H),
    Sampler(H, H),
}

pub(crate) struct Mb<'a> {
    m: naga::Module,
    unit: &'a TypedUnit,
    layout: &'a StageLayout,
    layouter: naga::proc::Layouter,
    privates: HashMap<u32, Handle<naga::GlobalVariable>>,
    default_block: Option<(Handle<naga::GlobalVariable>, Vec<Repr>)>,
    samplers: HashMap<(u32, u32), (Handle<naga::GlobalVariable>, Handle<naga::GlobalVariable>)>,
    blocks: HashMap<(u32, u32), (Handle<naga::GlobalVariable>, Repr)>,
    functions: HashMap<u32, Handle<naga::Function>>,
}

fn nscalar(s: Scalar) -> naga::Scalar {
    match s {
        Scalar::Float => naga::Scalar::F32,
        Scalar::Int => naga::Scalar::I32,
        Scalar::Uint => naga::Scalar::U32,
        Scalar::Bool => naga::Scalar::BOOL,
    }
}

fn vsize(n: u8) -> VectorSize {
    match n {
        2 => VectorSize::Bi,
        3 => VectorSize::Tri,
        _ => VectorSize::Quad,
    }
}

fn swz(i: u8) -> naga::SwizzleComponent {
    match i {
        0 => naga::SwizzleComponent::X,
        1 => naga::SwizzleComponent::Y,
        2 => naga::SwizzleComponent::Z,
        _ => naga::SwizzleComponent::W,
    }
}

fn round_up(x: u32, a: u32) -> u32 {
    x.div_ceil(a.max(1)) * a.max(1)
}

impl<'a> Mb<'a> {
    pub fn new(unit: &'a TypedUnit, layout: &'a StageLayout) -> Self {
        Mb {
            m: naga::Module::default(),
            unit,
            layout,
            layouter: naga::proc::Layouter::default(),
            privates: HashMap::new(),
            default_block: None,
            samplers: HashMap::new(),
            blocks: HashMap::new(),
            functions: HashMap::new(),
        }
    }

    fn insert_ty(&mut self, name: Option<String>, inner: Ti) -> Handle<naga::Type> {
        self.m.types.insert(naga::Type { name, inner }, SP)
    }

    fn size_align(&mut self, h: Handle<naga::Type>) -> (u32, u32) {
        let _ = self.layouter.update(self.m.to_ctx());
        let l = self.layouter[h];
        (l.size, l.alignment.round_up(1))
    }

    /// The natural (private/function space) naga type of a GLSL type.
    fn ty(&mut self, t: &Type) -> Handle<naga::Type> {
        match t {
            Type::Scalar(s) => self.insert_ty(None, Ti::Scalar(nscalar(*s))),
            Type::Vector(s, n) => self.insert_ty(
                None,
                Ti::Vector {
                    size: vsize(*n),
                    scalar: nscalar(*s),
                },
            ),
            Type::Matrix(c, r) => self.insert_ty(
                None,
                Ti::Matrix {
                    columns: vsize(*c),
                    rows: vsize(*r),
                    scalar: naga::Scalar::F32,
                },
            ),
            Type::Array(e, n) => {
                let base = self.ty(e);
                let (size, align) = self.size_align(base);
                let stride = round_up(size, align);
                self.insert_ty(
                    None,
                    Ti::Array {
                        base,
                        size: naga::ArraySize::Constant(std::num::NonZeroU32::new((*n).max(1)).expect("nonzero")),
                        stride,
                    },
                )
            }
            Type::Struct(s) => {
                let mut members = Vec::new();
                let mut off = 0;
                let mut max_align = 1;
                for f in &s.fields {
                    if !layout::has_data(&f.ty) {
                        continue;
                    }
                    let h = self.ty(&f.ty);
                    let (size, align) = self.size_align(h);
                    off = round_up(off, align);
                    members.push(naga::StructMember {
                        name: Some(f.name.clone()),
                        ty: h,
                        binding: None,
                        offset: off,
                    });
                    off += size;
                    max_align = max_align.max(align);
                }
                let span = round_up(off.max(1), max_align);
                self.insert_ty(Some(s.name.clone()), Ti::Struct { members, span })
            }
            Type::Sampler(_) | Type::Void => self.insert_ty(None, Ti::Scalar(naga::Scalar::F32)),
        }
    }

    /// naga type and repr of a value stored in a uniform buffer with std140
    /// layout (see `layout::std140`).
    fn ubo_ty(&mut self, t: &Type, row_major: bool, in_array: bool) -> (Handle<naga::Type>, Repr) {
        match t {
            Type::Scalar(s) | Type::Vector(s, _) => {
                let n = t.vector_size();
                let k = if *s == Scalar::Bool { Scalar::Uint } else { *s };
                let bool = *s == Scalar::Bool;
                if in_array && n < 4 {
                    let h = self.ty(&Type::Vector(k, 4));
                    return (h, Repr::Padded { n, bool });
                }
                let h = self.ty(&Type::vec(k, n));
                (h, if bool { Repr::BoolU32 } else { Repr::Natural })
            }
            Type::Matrix(c, r) => {
                if row_major {
                    let (h, inner) = self.ubo_ty(&Type::Matrix(*r, *c), false, in_array);
                    return (h, Repr::RowMajor(Box::new(inner)));
                }
                if *r == 2 {
                    let v4 = self.ty(&Type::Vector(Scalar::Float, 4));
                    let h = self.insert_ty(
                        None,
                        Ti::Array {
                            base: v4,
                            size: naga::ArraySize::Constant(std::num::NonZeroU32::new(*c as u32).expect("nonzero")),
                            stride: 16,
                        },
                    );
                    return (h, Repr::MatCols { rows: 2 });
                }
                (self.ty(t), Repr::Natural)
            }
            Type::Array(e, n) => {
                let (eh, er) = self.ubo_ty(e, row_major, true);
                let stride = layout::array_stride(e, row_major);
                let h = self.insert_ty(
                    None,
                    Ti::Array {
                        base: eh,
                        size: naga::ArraySize::Constant(std::num::NonZeroU32::new((*n).max(1)).expect("nonzero")),
                        stride,
                    },
                );
                (h, Repr::Array(Box::new(er)))
            }
            Type::Struct(s) => {
                let offs = struct_offsets(&s.fields, row_major);
                let mut members = Vec::new();
                let mut reprs = Vec::new();
                for (f, o) in s.fields.iter().zip(offs) {
                    match o {
                        None => reprs.push(None),
                        Some(o) => {
                            let (h, r) = self.ubo_ty(&f.ty, row_major, false);
                            reprs.push(Some((members.len() as u32, r)));
                            members.push(naga::StructMember {
                                name: Some(f.name.clone()),
                                ty: h,
                                binding: None,
                                offset: o,
                            });
                        }
                    }
                }
                let (size, _) = layout::std140(t, row_major);
                let h = self.insert_ty(
                    Some(format!("{}_std140", s.name)),
                    Ti::Struct {
                        members,
                        span: size.max(16),
                    },
                );
                (h, Repr::Struct(reprs))
            }
            _ => (self.ty(&Type::FLOAT), Repr::Natural),
        }
    }

    fn private(&mut self, g: u32) -> Handle<naga::GlobalVariable> {
        if let Some(h) = self.privates.get(&g) {
            return *h;
        }
        let gl = &self.unit.globals[g as usize];
        let name = gl.name.clone();
        let ty = gl.ty.clone();
        let t = self.ty(&ty);
        let h = self.m.global_variables.append(
            naga::GlobalVariable {
                name: Some(name),
                space: naga::AddressSpace::Private,
                binding: None,
                ty: t,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            SP,
        );
        self.privates.insert(g, h);
        h
    }

    fn default_block_var(&mut self) -> LResult<(Handle<naga::GlobalVariable>, Vec<Repr>)> {
        if let Some(d) = &self.default_block {
            return Ok(d.clone());
        }
        let Some((binding, members)) = &self.layout.default_block else {
            return Err("uniform without a default block".into());
        };
        let fields: Vec<crate::types::Field> = members
            .iter()
            .map(|(n, t)| crate::types::Field {
                name: n.clone(),
                ty: t.clone(),
                precision: None,
            })
            .collect();
        let offs = struct_offsets(&fields, false);
        let mut nm = Vec::new();
        let mut reprs = Vec::new();
        let mut end = 0;
        for (f, o) in fields.iter().zip(offs) {
            let (h, r) = self.ubo_ty(&f.ty, false, false);
            let o = o.unwrap_or(end);
            nm.push(naga::StructMember {
                name: Some(f.name.replace(['.', '[', ']'], "_")),
                ty: h,
                binding: None,
                offset: o,
            });
            end = o + layout::std140(&f.ty, false).0;
            reprs.push(r);
        }
        let span = round_up(end.max(16), 16);
        let st = self.insert_ty(Some("DefaultUniforms".into()), Ti::Struct { members: nm, span });
        let h = self.m.global_variables.append(
            naga::GlobalVariable {
                name: Some("default_uniforms".into()),
                space: naga::AddressSpace::Uniform,
                binding: Some(naga::ResourceBinding {
                    group: binding.group,
                    binding: binding.binding,
                }),
                ty: st,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            SP,
        );
        self.default_block = Some((h, reprs.clone()));
        Ok((h, reprs))
    }

    fn block_var(&mut self, block: u32, element: u32) -> LResult<(Handle<naga::GlobalVariable>, Repr)> {
        if let Some(v) = self.blocks.get(&(block, element)) {
            return Ok(v.clone());
        }
        let b = &self.unit.blocks[block as usize];
        let binding = self
            .layout
            .block_bindings
            .get(&block)
            .and_then(|v| v.get(element as usize))
            .copied()
            .ok_or_else(|| format!("uniform block '{}' has no binding", b.name))?;
        let fields: Vec<crate::types::Field> = b
            .members
            .iter()
            .map(|m| crate::types::Field {
                name: m.name.clone(),
                ty: m.ty.clone(),
                precision: m.precision,
            })
            .collect();
        let mut members = Vec::new();
        let mut reprs = Vec::new();
        let mut off = 0;
        for (m, f) in b.members.iter().zip(&fields) {
            let (s, a) = layout::std140(&f.ty, m.row_major);
            let o = round_up(off, a);
            let (h, r) = self.ubo_ty(&m.ty, m.row_major, false);
            reprs.push(Some((members.len() as u32, r)));
            members.push(naga::StructMember {
                name: Some(m.name.clone()),
                ty: h,
                binding: None,
                offset: o,
            });
            off = o + s;
        }
        let span = round_up(off.max(16), 16);
        let name = b.name.clone();
        let st = self.insert_ty(Some(name.clone()), Ti::Struct { members, span });
        let h = self.m.global_variables.append(
            naga::GlobalVariable {
                name: Some(if b.array_size.is_some() { format!("{name}_{element}") } else { name }),
                space: naga::AddressSpace::Uniform,
                binding: Some(naga::ResourceBinding {
                    group: binding.group,
                    binding: binding.binding,
                }),
                ty: st,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            SP,
        );
        let r = Repr::Struct(reprs);
        self.blocks.insert((block, element), (h, r.clone()));
        Ok((h, r))
    }

    fn sampler_globals(
        &mut self,
        g: u32,
        leaf: u32,
        st: GlType,
    ) -> LResult<(Handle<naga::GlobalVariable>, Handle<naga::GlobalVariable>)> {
        if let Some(v) = self.samplers.get(&(g, leaf)) {
            return Ok(*v);
        }
        let slot = self
            .layout
            .sampler_slots
            .get(&g)
            .and_then(|v| v.get(leaf as usize))
            .copied()
            .ok_or_else(|| "sampler has no binding".to_string())?;
        let (it, stt) = self.image_types(st);
        let name = self.unit.globals[g as usize].name.clone();
        let img = self.m.global_variables.append(
            naga::GlobalVariable {
                name: Some(format!("{name}_texture{leaf}")),
                space: naga::AddressSpace::Handle,
                binding: Some(naga::ResourceBinding {
                    group: slot.texture.group,
                    binding: slot.texture.binding,
                }),
                ty: it,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            SP,
        );
        let smp = self.m.global_variables.append(
            naga::GlobalVariable {
                name: Some(format!("{name}_sampler{leaf}")),
                space: naga::AddressSpace::Handle,
                binding: Some(naga::ResourceBinding {
                    group: slot.sampler.group,
                    binding: slot.sampler.binding,
                }),
                ty: stt,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            SP,
        );
        self.samplers.insert((g, leaf), (img, smp));
        Ok((img, smp))
    }

    fn image_types(&mut self, st: GlType) -> (Handle<naga::Type>, Handle<naga::Type>) {
        let info = st.sampler_info().expect("sampler");
        let dim = match info.dim {
            SamplerDim::D2 | SamplerDim::D2Array => naga::ImageDimension::D2,
            SamplerDim::D3 => naga::ImageDimension::D3,
            SamplerDim::Cube if is_integer_sampler(st) => naga::ImageDimension::D2,
            SamplerDim::Cube => naga::ImageDimension::Cube,
        };
        let class = if info.shadow {
            naga::ImageClass::Depth { multi: false }
        } else {
            naga::ImageClass::Sampled {
                kind: match info.kind {
                    ScalarKind::Int => naga::ScalarKind::Sint,
                    ScalarKind::Uint => naga::ScalarKind::Uint,
                    _ => naga::ScalarKind::Float,
                },
                multi: false,
            }
        };
        let it = self.insert_ty(
            None,
            Ti::Image {
                dim,
                arrayed: info.dim == SamplerDim::D2Array || (info.dim == SamplerDim::Cube && is_integer_sampler(st)),
                class,
            },
        );
        let stt = self.insert_ty(None, Ti::Sampler { comparison: info.shadow });
        (it, stt)
    }

    /// Lowers `f` and its callees (callees first, as naga requires).
    fn function(&mut self, f: u32) -> LResult<Handle<naga::Function>> {
        if let Some(h) = self.functions.get(&f) {
            return Ok(*h);
        }
        let tf = &self.unit.functions[f as usize];
        let Some(body) = &tf.body else {
            return Err(format!("function '{}' is declared but not defined", tf.name));
        };
        let mut callees = Vec::new();
        for s in body {
            crate::sema::visit_stmt_exprs(s, &mut |e| {
                if let ExprKind::Call(c, _) = e.kind {
                    callees.push(c);
                }
            });
        }
        for c in callees {
            if c != f {
                self.function(c)?;
            }
        }
        let mut fb = Fb::new(self);
        let mut args = Vec::new();
        let int_args = !fb.mb.layout.int_params.is_empty();
        let uv4 = fb.mb.ty(&Type::Vector(Scalar::Uint, 4));
        for p in &tf.params {
            match (&p.ty, p.qual) {
                (Type::Sampler(st), _) => {
                    let (it, stt) = fb.mb.image_types(*st);
                    args.push(naga::FunctionArgument { name: None, ty: it, binding: None });
                    args.push(naga::FunctionArgument { name: None, ty: stt, binding: None });
                    if int_args && is_integer_sampler(*st) {
                        args.push(naga::FunctionArgument { name: None, ty: uv4, binding: None });
                    }
                }
                (t, _) if t.contains_sampler() => {
                    if layout::has_data(t) {
                        let h = fb.mb.ty(t);
                        args.push(naga::FunctionArgument { name: None, ty: h, binding: None });
                    }
                    let mut tys = Vec::new();
                    layout::sampler_types(t, &mut tys);
                    for st in tys {
                        let (it, stt) = fb.mb.image_types(st);
                        args.push(naga::FunctionArgument { name: None, ty: it, binding: None });
                        args.push(naga::FunctionArgument { name: None, ty: stt, binding: None });
                        if int_args && is_integer_sampler(st) {
                            args.push(naga::FunctionArgument { name: None, ty: uv4, binding: None });
                        }
                    }
                }
                (t, ParamQual::In) => {
                    let h = fb.mb.ty(t);
                    args.push(naga::FunctionArgument { name: None, ty: h, binding: None });
                }
                (t, _) => {
                    let base = fb.mb.ty(t);
                    let h = fb.mb.insert_ty(
                        None,
                        Ti::Pointer {
                            base,
                            space: naga::AddressSpace::Function,
                        },
                    );
                    args.push(naga::FunctionArgument { name: None, ty: h, binding: None });
                }
            }
        }
        fb.f.arguments = args;
        fb.f.name = Some(format!("{}_{}", tf.name, f));
        if !tf.ret.is_void() {
            let h = fb.mb.ty(&tf.ret);
            fb.f.result = Some(naga::FunctionResult { ty: h, binding: None });
        }
        fb.tir_fn = Some(f);
        fb.setup_locals(tf)?;
        let mut ai = 0u32;
        for p in &tf.params {
            match (&p.ty, p.qual) {
                (Type::Sampler(st), _) => {
                    let i = fb.add(E::FunctionArgument(ai));
                    let s = fb.add(E::FunctionArgument(ai + 1));
                    fb.locals[p.local as usize] = LocalSlot::Sampler(i, s);
                    ai += 2;
                    if int_args && is_integer_sampler(*st) {
                        let a = fb.add(E::FunctionArgument(ai));
                        fb.int_src.insert(i, IntSrc::Arg(a));
                        ai += 1;
                    }
                }
                (t, _) if t.contains_sampler() => {
                    if layout::has_data(t) {
                        let a = fb.add(E::FunctionArgument(ai));
                        if let LocalSlot::Var(lv) = fb.locals[p.local as usize] {
                            fb.stmt(S::Store { pointer: lv, value: a });
                        }
                        ai += 1;
                    }
                    let mut leaves = Vec::new();
                    let mut tys = Vec::new();
                    layout::sampler_types(t, &mut tys);
                    for st in tys {
                        let i = fb.add(E::FunctionArgument(ai));
                        let s = fb.add(E::FunctionArgument(ai + 1));
                        leaves.push((i, s));
                        ai += 2;
                        if int_args && is_integer_sampler(st) {
                            let a = fb.add(E::FunctionArgument(ai));
                            fb.int_src.insert(i, IntSrc::Arg(a));
                            ai += 1;
                        }
                    }
                    fb.param_samplers.insert(p.local, leaves);
                }
                (_, ParamQual::In) => {
                    let a = fb.add(E::FunctionArgument(ai));
                    if let LocalSlot::Var(lv) = fb.locals[p.local as usize] {
                        fb.stmt(S::Store { pointer: lv, value: a });
                    }
                    ai += 1;
                }
                (_, _) => {
                    let a = fb.add(E::FunctionArgument(ai));
                    fb.locals[p.local as usize] = LocalSlot::Ptr(a);
                    ai += 1;
                }
            }
        }
        fb.block(body)?;
        if !tf.ret.is_void() && !fb.terminated() {
            let z = fb.zero(&tf.ret);
            fb.stmt(S::Return { value: Some(z) });
        }
        let func = fb.finish();
        let h = self.m.functions.append(func, SP);
        self.functions.insert(f, h);
        Ok(h)
    }
}

struct Fb<'b, 'a> {
    mb: &'b mut Mb<'a>,
    f: naga::Function,
    blocks: Vec<Block>,
    emit_start: usize,
    locals: Vec<LocalSlot>,
    gexprs: HashMap<Handle<naga::GlobalVariable>, H>,
    param_samplers: HashMap<u32, Vec<(H, H)>>,
    /// Image expression of an integer sampler -> where its sampler state is.
    int_src: HashMap<H, IntSrc>,
    tir_fn: Option<u32>,
}

struct IntSample {
    img: H,
    dim: SamplerDim,
    coord: H,
    layer: Option<H>,
    offset: Option<H>,
    params: H,
    lod: Option<H>,
    bias: Option<H>,
    grads: Option<(H, H)>,
    implicit: bool,
}

#[derive(Clone, Copy)]
enum IntSrc {
    Member(u32),
    Arg(H),
}

fn is_pure(e: &tir::Expr) -> bool {
    let mut pure = true;
    crate::sema::visit_expr(e, &mut |x| {
        if matches!(
            x.kind,
            ExprKind::Assign(..) | ExprKind::IncDec { .. } | ExprKind::Call(..) | ExprKind::Logical(..) | ExprKind::Ternary(..)
        ) {
            pure = false;
        }
        if let ExprKind::Builtin(BuiltinFn::Modf, _) = x.kind {
            pure = false;
        }
    });
    pure
}

impl<'b, 'a> Fb<'b, 'a> {
    fn new(mb: &'b mut Mb<'a>) -> Self {
        Fb {
            mb,
            f: naga::Function::default(),
            blocks: vec![Block::new()],
            emit_start: 0,
            locals: Vec::new(),
            gexprs: HashMap::new(),
            param_samplers: HashMap::new(),
            int_src: HashMap::new(),
            tir_fn: None,
        }
    }

    fn setup_locals(&mut self, tf: &tir::Function) -> LResult<()> {
        for (i, l) in tf.locals.iter().enumerate() {
            if l.ty.is_sampler() || (l.ty.contains_sampler() && !layout::has_data(&l.ty)) {
                self.locals.push(LocalSlot::None);
                continue;
            }
            let is_ptr_param = tf
                .params
                .iter()
                .any(|p| p.local == i as u32 && p.qual != ParamQual::In);
            if is_ptr_param {
                self.locals.push(LocalSlot::None);
                continue;
            }
            let t = self.mb.ty(&l.ty);
            let lv = self.f.local_variables.append(
                naga::LocalVariable {
                    name: Some(l.name.clone()),
                    ty: t,
                    init: None,
                },
                SP,
            );
            let e = self.add(E::LocalVariable(lv));
            self.locals.push(LocalSlot::Var(e));
        }
        Ok(())
    }

    fn finish(mut self) -> naga::Function {
        self.flush();
        let b = self.blocks.pop().unwrap_or_default();
        self.f.body = b;
        self.f
    }

    fn flush(&mut self) {
        let len = self.f.expressions.len();
        if len > self.emit_start {
            let r = self.f.expressions.range_from(self.emit_start);
            if let Some(b) = self.blocks.last_mut() {
                b.push(S::Emit(r), SP);
            }
        }
        self.emit_start = len;
    }

    fn add(&mut self, e: E) -> H {
        if e.needs_pre_emit() || matches!(e, E::CallResult(_)) {
            self.flush();
            let h = self.f.expressions.append(e, SP);
            self.emit_start = self.f.expressions.len();
            h
        } else {
            self.f.expressions.append(e, SP)
        }
    }

    fn stmt(&mut self, s: S) {
        self.flush();
        if let Some(b) = self.blocks.last_mut() {
            b.push(s, SP);
        }
    }

    fn begin(&mut self) {
        self.flush();
        self.blocks.push(Block::new());
    }

    fn end(&mut self) -> Block {
        self.flush();
        self.blocks.pop().unwrap_or_default()
    }

    fn terminated(&self) -> bool {
        self.blocks.last().and_then(|b| b.last()).is_some_and(|s| {
            matches!(s, S::Return { .. } | S::Kill | S::Break | S::Continue)
        })
    }

    fn global(&mut self, gv: Handle<naga::GlobalVariable>) -> H {
        if let Some(h) = self.gexprs.get(&gv) {
            return *h;
        }
        let h = self.add(E::GlobalVariable(gv));
        self.gexprs.insert(gv, h);
        h
    }

    fn lit(&mut self, s: Sv) -> H {
        self.add(E::Literal(match s {
            Sv::F(f) => Literal::F32(f),
            Sv::I(i) => Literal::I32(i),
            Sv::U(u) => Literal::U32(u),
            Sv::B(b) => Literal::Bool(b),
        }))
    }

    fn f32(&mut self, v: f32) -> H {
        self.lit(Sv::F(v))
    }

    fn zero(&mut self, t: &Type) -> H {
        let h = self.mb.ty(t);
        self.add(E::ZeroValue(h))
    }

    fn compose(&mut self, t: &Type, comps: Vec<H>) -> H {
        let ty = self.mb.ty(t);
        self.add(E::Compose { ty, components: comps })
    }

    fn splat(&mut self, v: H, n: u8) -> H {
        if n <= 1 {
            return v;
        }
        self.add(E::Splat { size: vsize(n), value: v })
    }

    fn component(&mut self, v: H, i: u32) -> H {
        self.add(E::AccessIndex { base: v, index: i })
    }

    fn swizzle(&mut self, v: H, comps: &[u8]) -> H {
        if comps.len() == 1 {
            return self.component(v, comps[0] as u32);
        }
        let mut pattern = [naga::SwizzleComponent::X; 4];
        for (i, c) in comps.iter().enumerate() {
            pattern[i] = swz(*c);
        }
        self.add(E::Swizzle {
            size: vsize(comps.len() as u8),
            vector: v,
            pattern,
        })
    }

    fn binary(&mut self, op: Bo, l: H, r: H) -> H {
        self.add(E::Binary { op, left: l, right: r })
    }

    fn math(&mut self, fun: Mf, args: &[H]) -> H {
        self.add(E::Math {
            fun,
            arg: args[0],
            arg1: args.get(1).copied(),
            arg2: args.get(2).copied(),
            arg3: args.get(3).copied(),
        })
    }

    fn load_ptr(&mut self, p: H) -> H {
        self.add(E::Load { pointer: p })
    }

    fn temp(&mut self, t: &Type) -> H {
        let ty = self.mb.ty(t);
        let lv = self.f.local_variables.append(
            naga::LocalVariable {
                name: None,
                ty,
                init: None,
            },
            SP,
        );
        self.add(E::LocalVariable(lv))
    }

    fn const_value(&mut self, v: &Value, t: &Type) -> LResult<H> {
        match (v, t) {
            (Value::Basic(c), Type::Scalar(s)) => Ok(self.lit(c.first().copied().unwrap_or(Sv::F(0.0)).convert(*s))),
            (Value::Basic(c), Type::Vector(s, n)) => {
                let comps = (0..*n as usize)
                    .map(|i| self.lit(c.get(i).copied().unwrap_or(Sv::F(0.0)).convert(*s)))
                    .collect();
                Ok(self.compose(t, comps))
            }
            (Value::Basic(c), Type::Matrix(cols, rows)) => {
                let col_t = Type::Vector(Scalar::Float, *rows);
                let mut columns = Vec::new();
                for ci in 0..*cols as usize {
                    let comps = (0..*rows as usize)
                        .map(|ri| self.lit(Sv::F(c.get(ci * *rows as usize + ri).map_or(0.0, |s| s.as_f32()))))
                        .collect();
                    columns.push(self.compose(&col_t, comps));
                }
                Ok(self.compose(t, columns))
            }
            (Value::Composite(els), Type::Array(e, _)) => {
                let mut comps = Vec::new();
                for el in els {
                    comps.push(self.const_value(el, e)?);
                }
                Ok(self.compose(t, comps))
            }
            (Value::Composite(fs), Type::Struct(s)) => {
                let mut comps = Vec::new();
                for (fv, f) in fs.iter().zip(&s.fields) {
                    comps.push(self.const_value(fv, &f.ty)?);
                }
                Ok(self.compose(t, comps))
            }
            _ => Err(format!("cannot lower constant of type '{t}'")),
        }
    }

    // ---- places ----

    fn global_place(&mut self, g: u32) -> LResult<Place> {
        let gl = &self.mb.unit.globals[g as usize];
        let ty = gl.ty.clone();
        match gl.storage {
            Storage::Uniform | Storage::Builtin(BuiltinVar::DepthRange) => {
                if let Some(&m) = self.mb.layout.uniform_member.get(&g) {
                    let (db, reprs) = self.mb.default_block_var()?;
                    let base = self.global(db);
                    let ptr = self.add(E::AccessIndex { base, index: m });
                    let repr = reprs.get(m as usize).cloned().unwrap_or(Repr::Natural);
                    Ok(Place::Ptr {
                        ptr,
                        ty,
                        repr,
                        root: Some((Root::Global(g), Vec::new())),
                    })
                } else if ty.contains_sampler() {
                    Ok(Place::SamplerPath(Root::Global(g), Vec::new()))
                } else {
                    Err(format!("uniform '{}' has no storage", gl.name))
                }
            }
            Storage::Block(b) => {
                if self.mb.unit.blocks[b as usize].array_size.is_some() {
                    return Ok(Place::BlockArray(b));
                }
                let (v, repr) = self.mb.block_var(b, 0)?;
                let ptr = self.global(v);
                Ok(Place::Ptr { ptr, ty, repr, root: None })
            }
            Storage::Const => {
                let init = gl.init.clone();
                match init {
                    Some(e) => {
                        let h = self.value(&e)?;
                        Ok(Place::Value(h, ty))
                    }
                    None => Err("const without value".into()),
                }
            }
            _ => {
                let v = self.mb.private(g);
                let ptr = self.global(v);
                Ok(Place::Ptr {
                    ptr,
                    ty,
                    repr: Repr::Natural,
                    root: None,
                })
            }
        }
    }

    fn place(&mut self, e: &tir::Expr) -> LResult<Place> {
        match &e.kind {
            ExprKind::Var(VarRef::Local(l)) => match self.locals.get(*l as usize).copied() {
                Some(LocalSlot::Var(h)) | Some(LocalSlot::Ptr(h)) => Ok(Place::Ptr {
                    ptr: h,
                    ty: e.ty.clone(),
                    repr: Repr::Natural,
                    root: e.ty.contains_sampler().then(|| (Root::Local(*l), Vec::new())),
                }),
                Some(LocalSlot::Sampler(i, s)) => Ok(Place::Sampler(i, s)),
                Some(LocalSlot::None) if self.param_samplers.contains_key(l) => {
                    Ok(Place::SamplerPath(Root::Local(*l), Vec::new()))
                }
                _ => Err("invalid local".into()),
            },
            ExprKind::Var(VarRef::Global(g)) => self.global_place(*g),
            ExprKind::Index(b, i) => {
                let bp = self.place(b)?;
                let k = match &i.kind {
                    ExprKind::Const(v) => v.first().map(|s| s.as_i64() as u32),
                    _ => None,
                };
                let idx = self.value(i)?;
                self.index_place(bp, idx, k, &e.ty)
            }
            ExprKind::Field(b, k) => {
                let bp = self.place(b)?;
                self.field_place(bp, *k, &e.ty)
            }
            ExprKind::Swizzle(b, comps) => {
                let bp = self.place(b)?;
                match bp {
                    Place::Swizzle { base, comps: inner } => Ok(Place::Swizzle {
                        base,
                        comps: comps.iter().map(|c| inner[*c as usize]).collect(),
                    }),
                    bp => Ok(Place::Swizzle {
                        base: Box::new(bp),
                        comps: comps.clone(),
                    }),
                }
            }
            _ => {
                let h = self.value(e)?;
                Ok(Place::Value(h, e.ty.clone()))
            }
        }
    }

    fn access(&mut self, base: H, idx: H, k: Option<u32>) -> H {
        match k {
            Some(k) => self.add(E::AccessIndex { base, index: k }),
            None => self.add(E::Access { base, index: idx }),
        }
    }

    fn index_place(&mut self, bp: Place, idx: H, k: Option<u32>, elem: &Type) -> LResult<Place> {
        match bp {
            Place::Ptr { ptr, ty, repr, root } => {
                let root = match (root, k) {
                    (Some((g, mut p)), Some(k)) => {
                        p.push(k);
                        Some((g, p))
                    }
                    _ => None,
                };
                let (repr, ptr) = match (&ty, repr) {
                    (_, Repr::Natural) => (Repr::Natural, self.access(ptr, idx, k)),
                    (Type::Vector(..), Repr::BoolU32) => (Repr::BoolU32, self.access(ptr, idx, k)),
                    (Type::Vector(..), Repr::Padded { bool, .. }) => (
                        if bool { Repr::BoolU32 } else { Repr::Natural },
                        self.access(ptr, idx, k),
                    ),
                    (Type::Matrix(_, r), Repr::MatCols { .. }) => (
                        Repr::Padded { n: *r, bool: false },
                        self.access(ptr, idx, k),
                    ),
                    (Type::Matrix(_, r), Repr::RowMajor(_)) => {
                        let mut comps = Vec::new();
                        for row in 0..*r as u32 {
                            let rp = self.add(E::AccessIndex { base: ptr, index: row });
                            let ep = self.access(rp, idx, k);
                            comps.push(self.load_ptr(ep));
                        }
                        let v = self.compose(elem, comps);
                        return Ok(Place::Value(v, elem.clone()));
                    }
                    (Type::Array(..), Repr::Array(er)) => (*er, self.access(ptr, idx, k)),
                    (t, r) => return Err(format!("cannot index '{t}' with layout {r:?}")),
                };
                if let (Some((g, p)), true) = (&root, elem.contains_sampler()) {
                    if !layout::has_data(elem) {
                        return Ok(Place::SamplerPath(*g, p.clone()));
                    }
                }
                Ok(Place::Ptr {
                    ptr,
                    ty: elem.clone(),
                    repr,
                    root,
                })
            }
            Place::Swizzle { base, comps } => match k {
                Some(k) => Ok(Place::Swizzle {
                    base,
                    comps: vec![comps[k as usize]],
                }),
                None => {
                    let v = self.load(&Place::Swizzle { base, comps })?;
                    let r = self.add(E::Access { base: v, index: idx });
                    Ok(Place::Value(r, elem.clone()))
                }
            },
            Place::BlockArray(b) => {
                let k = k.ok_or("uniform block arrays need constant indices")?;
                let (v, repr) = self.mb.block_var(b, k)?;
                let ptr = self.global(v);
                Ok(Place::Ptr {
                    ptr,
                    ty: elem.clone(),
                    repr,
                    root: None,
                })
            }
            Place::SamplerPath(g, mut p) => {
                let k = k.ok_or("dynamic indexing of sampler arrays is not supported")?;
                p.push(k);
                Ok(Place::SamplerPath(g, p))
            }
            Place::Sampler(..) => Err("cannot index a sampler".into()),
            Place::Value(h, ty) => match (&ty, k) {
                (Type::Vector(..), _) | (_, Some(_)) => {
                    let r = self.access(h, idx, k);
                    Ok(Place::Value(r, elem.clone()))
                }
                _ => {
                    let t = self.temp(&ty);
                    self.stmt(S::Store { pointer: t, value: h });
                    let p = self.add(E::Access { base: t, index: idx });
                    Ok(Place::Ptr {
                        ptr: p,
                        ty: elem.clone(),
                        repr: Repr::Natural,
                        root: None,
                    })
                }
            },
        }
    }

    fn field_place(&mut self, bp: Place, k: u32, fty: &Type) -> LResult<Place> {
        match bp {
            Place::Ptr { ptr, ty, repr, root } => {
                let root = root.map(|(g, mut p)| {
                    p.push(k);
                    (g, p)
                });
                match repr {
                    Repr::Natural => {
                        let Type::Struct(s) = &ty else { return Err("field of non-struct".into()) };
                        if fty.contains_sampler() && !layout::has_data(fty) {
                            return match root {
                                Some((g, p)) => Ok(Place::SamplerPath(g, p)),
                                None => Err("sampler in structure accessed without a constant path".into()),
                            };
                        }
                        let idx = s.fields[..k as usize].iter().filter(|f| layout::has_data(&f.ty)).count() as u32;
                        let p = self.add(E::AccessIndex { base: ptr, index: idx });
                        Ok(Place::Ptr {
                            ptr: p,
                            ty: fty.clone(),
                            repr: Repr::Natural,
                            root,
                        })
                    }
                    Repr::Struct(members) => match members.get(k as usize).cloned().flatten() {
                        Some((m, r)) => {
                            let p = self.add(E::AccessIndex { base: ptr, index: m });
                            Ok(Place::Ptr {
                                ptr: p,
                                ty: fty.clone(),
                                repr: r,
                                root,
                            })
                        }
                        None => match root {
                            Some((g, p)) => Ok(Place::SamplerPath(g, p)),
                            None => Err("sampler in structure accessed without a constant path".into()),
                        },
                    },
                    r => Err(format!("field access with layout {r:?}")),
                }
            }
            Place::Value(h, ty) => {
                let Type::Struct(s) = &ty else { return Err("field of non-struct".into()) };
                let idx = s.fields[..k as usize].iter().filter(|f| layout::has_data(&f.ty)).count() as u32;
                let r = self.add(E::AccessIndex { base: h, index: idx });
                Ok(Place::Value(r, fty.clone()))
            }
            Place::SamplerPath(g, mut p) => {
                p.push(k);
                Ok(Place::SamplerPath(g, p))
            }
            _ => Err("invalid field access".into()),
        }
    }

    fn load_repr(&mut self, ptr: H, ty: &Type, repr: &Repr) -> LResult<H> {
        Ok(match repr {
            Repr::Natural => self.load_ptr(ptr),
            Repr::BoolU32 => {
                let v = self.load_ptr(ptr);
                let z = self.lit(Sv::U(0));
                let z = self.splat(z, ty.vector_size());
                self.binary(Bo::NotEqual, v, z)
            }
            Repr::Padded { n, bool } => {
                let v = self.load_ptr(ptr);
                let comps: Vec<u8> = (0..*n).collect();
                let v = if *n == 4 { v } else { self.swizzle(v, &comps) };
                if *bool {
                    let z = self.lit(Sv::U(0));
                    let z = self.splat(z, *n);
                    self.binary(Bo::NotEqual, v, z)
                } else {
                    v
                }
            }
            Repr::MatCols { rows } => {
                let Type::Matrix(c, _) = ty else { return Err("matrix layout on non-matrix".into()) };
                let mut cols = Vec::new();
                for i in 0..*c as u32 {
                    let p = self.add(E::AccessIndex { base: ptr, index: i });
                    let v = self.load_ptr(p);
                    let comps: Vec<u8> = (0..*rows).collect();
                    cols.push(self.swizzle(v, &comps));
                }
                self.compose(ty, cols)
            }
            Repr::RowMajor(inner) => {
                let Type::Matrix(c, r) = ty else { return Err("matrix layout on non-matrix".into()) };
                let t = self.load_repr(ptr, &Type::Matrix(*r, *c), inner)?;
                self.add(E::Math {
                    fun: Mf::Transpose,
                    arg: t,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                })
            }
            Repr::Array(er) => {
                let Type::Array(et, n) = ty else { return Err("array layout on non-array".into()) };
                let mut els = Vec::new();
                for i in 0..*n {
                    let p = self.add(E::AccessIndex { base: ptr, index: i });
                    els.push(self.load_repr(p, et, er)?);
                }
                self.compose(ty, els)
            }
            Repr::Struct(members) => {
                let Type::Struct(s) = ty else { return Err("struct layout on non-struct".into()) };
                let mut fs = Vec::new();
                for (f, m) in s.fields.iter().zip(members) {
                    let Some((mi, r)) = m.as_ref() else { continue };
                    let p = self.add(E::AccessIndex { base: ptr, index: *mi });
                    fs.push(self.load_repr(p, &f.ty, r)?);
                }
                self.compose(ty, fs)
            }
        })
    }

    fn load(&mut self, p: &Place) -> LResult<H> {
        match p {
            Place::Ptr { ptr, ty, repr, .. } => self.load_repr(*ptr, &ty.clone(), &repr.clone()),
            Place::Swizzle { base, comps } => {
                let v = self.load(base)?;
                Ok(self.swizzle(v, comps))
            }
            Place::Value(h, _) => Ok(*h),
            _ => Err("samplers cannot be used as values".into()),
        }
    }

    fn store(&mut self, p: &Place, v: H) -> LResult<()> {
        match p {
            Place::Ptr { ptr, repr: Repr::Natural, .. } => {
                self.stmt(S::Store { pointer: *ptr, value: v });
                Ok(())
            }
            Place::Swizzle { base, comps } => match &**base {
                Place::Ptr { ptr, repr: Repr::Natural, .. } => {
                    for (i, c) in comps.iter().enumerate() {
                        let cp = self.add(E::AccessIndex { base: *ptr, index: *c as u32 });
                        let cv = if comps.len() == 1 { v } else { self.component(v, i as u32) };
                        self.stmt(S::Store { pointer: cp, value: cv });
                    }
                    Ok(())
                }
                _ => Err("invalid swizzle store".into()),
            },
            _ => Err("cannot store to this expression".into()),
        }
    }

    fn sampler_handles(&mut self, e: &tir::Expr) -> LResult<(H, H)> {
        let Type::Sampler(st) = e.ty else { return Err("expected a sampler".into()) };
        match self.place(e)? {
            Place::Sampler(i, s) => Ok((i, s)),
            Place::SamplerPath(root, path) => self.sampler_at(root, &path, st),
            _ => Err("unsupported sampler expression".into()),
        }
    }

    fn sampler_at(&mut self, root: Root, path: &[u32], st: crate::GlType) -> LResult<(H, H)> {
        match root {
            Root::Global(g) => {
                let gty = self.mb.unit.globals[g as usize].ty.clone();
                let leaf = layout::sampler_leaf(&gty, path).ok_or("invalid sampler path")?;
                let (img, smp) = self.mb.sampler_globals(g, leaf, st)?;
                let (i, s) = (self.global(img), self.global(smp));
                if let Some(&m) = self.mb.layout.int_params.get(&(g, leaf)) {
                    self.int_src.insert(i, IntSrc::Member(m));
                }
                Ok((i, s))
            }
            Root::Local(l) => {
                let f = self.tir_fn.ok_or("sampler parameter outside a function")?;
                let lty = self.mb.unit.functions[f as usize].locals[l as usize].ty.clone();
                let leaf = layout::sampler_leaf(&lty, path).ok_or("invalid sampler path")?;
                self.param_samplers
                    .get(&l)
                    .and_then(|v| v.get(leaf as usize))
                    .copied()
                    .ok_or_else(|| "invalid sampler parameter".into())
            }
        }
    }

    /// The sampler leaves of a composite argument, in canonical order.
    fn composite_samplers(&mut self, place: &Place, ty: &Type) -> LResult<Vec<(H, H)>> {
        let (root, base) = match place {
            Place::Ptr { root: Some((r, p)), .. } => (*r, p.clone()),
            Place::SamplerPath(r, p) => (*r, p.clone()),
            _ => return Err("samplers in structures need a constant access path".into()),
        };
        let mut tys = Vec::new();
        layout::sampler_types(ty, &mut tys);
        let mut out = Vec::new();
        for (k, st) in tys.into_iter().enumerate() {
            let mut path = base.clone();
            path.extend(layout::sampler_leaf_path(ty, k as u32).ok_or("invalid sampler path")?);
            out.push(self.sampler_at(root, &path, st)?);
        }
        Ok(out)
    }

    // ---- statements ----

    fn block(&mut self, stmts: &[tir::Stmt]) -> LResult<()> {
        for s in stmts {
            if self.terminated() {
                break;
            }
            self.statement(s)?;
        }
        Ok(())
    }

    fn sub_block(&mut self, stmts: &[tir::Stmt]) -> LResult<Block> {
        self.begin();
        let r = self.block(stmts);
        let b = self.end();
        r?;
        Ok(b)
    }

    fn statement(&mut self, s: &tir::Stmt) -> LResult<()> {
        use tir::Stmt as T;
        match s {
            T::Expr(e) => {
                self.expr(e)?;
            }
            T::Local(l, init) => {
                if let Some(e) = init {
                    let v = self.value(e)?;
                    if let Some(LocalSlot::Var(p)) = self.locals.get(*l as usize).copied() {
                        self.stmt(S::Store { pointer: p, value: v });
                    }
                }
            }
            T::Block(b) => {
                let b = self.sub_block(b)?;
                self.stmt(S::Block(b));
            }
            T::If(c, a, b) => {
                let cv = self.value(c)?;
                let accept = self.sub_block(a)?;
                let reject = self.sub_block(b)?;
                self.stmt(S::If {
                    condition: cv,
                    accept,
                    reject,
                });
            }
            T::Loop {
                kind,
                init,
                cond,
                step,
                body,
            } => {
                self.begin();
                self.block(init)?;
                self.begin();
                if *kind != tir::LoopKind::DoWhile {
                    if let Some(c) = cond {
                        let cv = self.value(&c.expr)?;
                        if let Some(l) = c.decl {
                            if let Some(LocalSlot::Var(p)) = self.locals.get(l as usize).copied() {
                                self.stmt(S::Store { pointer: p, value: cv });
                            }
                        }
                        let nc = self.add(E::Unary {
                            op: naga::UnaryOperator::LogicalNot,
                            expr: cv,
                        });
                        let mut brk = Block::new();
                        brk.push(S::Break, SP);
                        self.stmt(S::If {
                            condition: nc,
                            accept: brk,
                            reject: Block::new(),
                        });
                    }
                }
                self.block(body)?;
                let body_block = self.end();
                self.begin();
                let mut break_if = None;
                if let Some(st) = step {
                    self.expr(st)?;
                }
                if *kind == tir::LoopKind::DoWhile {
                    if let Some(c) = cond {
                        let cv = self.value(&c.expr)?;
                        break_if = Some(self.add(E::Unary {
                            op: naga::UnaryOperator::LogicalNot,
                            expr: cv,
                        }));
                    }
                }
                let continuing = self.end();
                self.stmt(S::Loop {
                    body: body_block,
                    continuing,
                    break_if,
                });
                let outer = self.end();
                self.stmt(S::Block(outer));
            }
            T::Switch(e, cases) => {
                let sel = self.value(e)?;
                let unsigned = e.ty == Type::UINT;
                let mut out = Vec::new();
                for c in cases {
                    let body = self.sub_block(&c.body)?;
                    let value = match c.label {
                        None => naga::SwitchValue::Default,
                        Some(v) if unsigned => naga::SwitchValue::U32(v as u32),
                        Some(v) => naga::SwitchValue::I32(v as i32),
                    };
                    out.push(naga::SwitchCase {
                        value,
                        body,
                        fall_through: true,
                    });
                }
                if !out.iter().any(|c| c.value == naga::SwitchValue::Default) {
                    out.push(naga::SwitchCase {
                        value: naga::SwitchValue::Default,
                        body: Block::new(),
                        fall_through: false,
                    });
                }
                if let Some(last) = out.last_mut() {
                    last.fall_through = false;
                }
                self.stmt(S::Switch { selector: sel, cases: out });
            }
            T::Break => self.stmt(S::Break),
            T::Continue => self.stmt(S::Continue),
            T::Discard => self.stmt(S::Kill),
            T::Return(e) => {
                let value = match e {
                    Some(e) => Some(self.value(e)?),
                    None => None,
                };
                self.stmt(S::Return { value });
            }
        }
        Ok(())
    }

    // ---- expressions ----

    fn value(&mut self, e: &tir::Expr) -> LResult<H> {
        self.expr(e)?.ok_or_else(|| "void value used".to_string())
    }

    fn expr(&mut self, e: &tir::Expr) -> LResult<Option<H>> {
        Ok(Some(match &e.kind {
            ExprKind::Const(v) => self.const_value(v, &e.ty)?,
            ExprKind::Var(_) | ExprKind::Index(..) | ExprKind::Field(..) | ExprKind::Swizzle(..) => {
                let p = self.place(e)?;
                self.load(&p)?
            }
            ExprKind::Unary(op, a) => {
                let v = self.value(a)?;
                match op {
                    UnOp::Neg if a.ty.is_matrix() => {
                        let m = self.f32(-1.0);
                        self.binary(Bo::Multiply, v, m)
                    }
                    UnOp::Neg if a.ty.scalar() == Some(Scalar::Uint) => {
                        let z = self.zero(&a.ty);
                        self.binary(Bo::Subtract, z, v)
                    }
                    UnOp::Neg => self.add(E::Unary {
                        op: naga::UnaryOperator::Negate,
                        expr: v,
                    }),
                    UnOp::Not => self.add(E::Unary {
                        op: naga::UnaryOperator::LogicalNot,
                        expr: v,
                    }),
                    UnOp::BitNot => self.add(E::Unary {
                        op: naga::UnaryOperator::BitwiseNot,
                        expr: v,
                    }),
                }
            }
            ExprKind::Binary(op, a, b) => {
                let l = self.value(a)?;
                let r = self.value(b)?;
                self.binary_vals(*op, l, &a.ty, r, &b.ty, &e.ty)?
            }
            ExprKind::Logical(op, a, b) => {
                let l = self.value(a)?;
                if is_pure(b) {
                    let r = self.value(b)?;
                    let bo = if *op == LogicOp::And { Bo::LogicalAnd } else { Bo::LogicalOr };
                    self.binary(bo, l, r)
                } else {
                    let t = self.temp(&Type::BOOL);
                    self.stmt(S::Store { pointer: t, value: l });
                    self.begin();
                    let r = self.value(b)?;
                    self.stmt(S::Store { pointer: t, value: r });
                    let rhs = self.end();
                    let (accept, reject) = if *op == LogicOp::And {
                        (rhs, Block::new())
                    } else {
                        (Block::new(), rhs)
                    };
                    self.stmt(S::If {
                        condition: l,
                        accept,
                        reject,
                    });
                    self.load_ptr(t)
                }
            }
            ExprKind::Assign(op, l, r) => {
                let p = self.place(l)?;
                let rv = self.value(r)?;
                let nv = match op {
                    None => rv,
                    Some(o) => {
                        let cur = self.load(&p)?;
                        self.binary_vals(*o, cur, &l.ty, rv, &r.ty, &l.ty)?
                    }
                };
                self.store(&p, nv)?;
                nv
            }
            ExprKind::IncDec { pre, inc, expr } => {
                let p = self.place(expr)?;
                let cur = self.load(&p)?;
                let s = expr.ty.scalar().unwrap_or(Scalar::Float);
                let one = self.lit(Sv::I(1).convert(s));
                let op = if *inc { BinOp::Add } else { BinOp::Sub };
                let nv = self.binary_vals(op, cur, &expr.ty, one, &Type::Scalar(s), &expr.ty)?;
                self.store(&p, nv)?;
                if *pre {
                    nv
                } else {
                    cur
                }
            }
            ExprKind::Ternary(c, a, b) => {
                let cv = self.value(c)?;
                let simple = matches!(e.ty, Type::Scalar(_) | Type::Vector(..));
                if simple && is_pure(a) && is_pure(b) {
                    let av = self.value(a)?;
                    let bv = self.value(b)?;
                    self.add(E::Select {
                        condition: cv,
                        accept: av,
                        reject: bv,
                    })
                } else {
                    let t = self.temp(&e.ty);
                    self.begin();
                    let av = self.value(a)?;
                    self.stmt(S::Store { pointer: t, value: av });
                    let accept = self.end();
                    self.begin();
                    let bv = self.value(b)?;
                    self.stmt(S::Store { pointer: t, value: bv });
                    let reject = self.end();
                    self.stmt(S::If {
                        condition: cv,
                        accept,
                        reject,
                    });
                    self.load_ptr(t)
                }
            }
            ExprKind::Comma(a, b) => {
                self.expr(a)?;
                return self.expr(b);
            }
            ExprKind::Call(f, args) => return self.call(*f, args),
            ExprKind::Builtin(f, args) => self.builtin(*f, args, &e.ty)?,
            ExprKind::Construct(args) => self.construct(&e.ty, args)?,
        }))
    }

    fn call(&mut self, f: u32, args: &[tir::Expr]) -> LResult<Option<H>> {
        let func = self.mb.function(f)?;
        let tf = &self.mb.unit.functions[f as usize];
        let params = tf.params.clone();
        let ret = tf.ret.clone();
        let mut argv = Vec::new();
        let mut writeback = Vec::new();
        for (p, a) in params.iter().zip(args) {
            match (&p.ty, p.qual) {
                (Type::Sampler(st), _) => {
                    let (i, s) = self.sampler_handles(a)?;
                    argv.push(i);
                    argv.push(s);
                    if !self.mb.layout.int_params.is_empty() && is_integer_sampler(*st) {
                        argv.push(self.int_params(i));
                    }
                }
                (t, _) if t.contains_sampler() => {
                    let place = self.place(a)?;
                    if layout::has_data(t) {
                        argv.push(self.load(&place)?);
                    }
                    let mut tys = Vec::new();
                    layout::sampler_types(t, &mut tys);
                    for ((i, s), st) in self.composite_samplers(&place, t)?.into_iter().zip(tys) {
                        argv.push(i);
                        argv.push(s);
                        if !self.mb.layout.int_params.is_empty() && is_integer_sampler(st) {
                            argv.push(self.int_params(i));
                        }
                    }
                }
                (_, ParamQual::In) => argv.push(self.value(a)?),
                (t, q) => {
                    let place = self.place(a)?;
                    let tmp = self.temp(t);
                    if q == ParamQual::InOut {
                        let v = self.load(&place)?;
                        self.stmt(S::Store { pointer: tmp, value: v });
                    }
                    argv.push(tmp);
                    writeback.push((place, tmp));
                }
            }
        }
        let result = if ret.is_void() {
            None
        } else {
            let ty = self.mb.ty(&ret);
            let _ = ty;
            Some(self.add(E::CallResult(func)))
        };
        self.stmt(S::Call {
            function: func,
            arguments: argv,
            result,
        });
        for (place, tmp) in writeback {
            let v = self.load_ptr(tmp);
            self.store(&place, v)?;
        }
        Ok(result)
    }

    fn convert(&mut self, v: H, from: Scalar, to: Scalar, n: u8) -> H {
        if from == to {
            return v;
        }
        if to == Scalar::Bool {
            let z = self.lit(Sv::I(0).convert(from));
            let z = self.splat(z, n);
            return self.binary(Bo::NotEqual, v, z);
        }
        if from == Scalar::Bool {
            let one = self.lit(Sv::I(1).convert(to));
            let zero = self.lit(Sv::I(0).convert(to));
            let one = self.splat(one, n);
            let zero = self.splat(zero, n);
            return self.add(E::Select {
                condition: v,
                accept: one,
                reject: zero,
            });
        }
        let kind = nscalar(to).kind;
        self.add(E::As {
            expr: v,
            target: naga::Scalar { kind, width: 4 },
        })
    }

    /// Scalar components of a value, converted to `to`.
    fn scalars(&mut self, v: H, ty: &Type, to: Scalar, out: &mut Vec<H>, limit: usize) {
        match ty {
            Type::Scalar(s) => {
                if out.len() < limit {
                    let c = self.convert(v, *s, to, 1);
                    out.push(c);
                }
            }
            Type::Vector(s, n) => {
                for i in 0..*n as u32 {
                    if out.len() >= limit {
                        break;
                    }
                    let c = self.component(v, i);
                    let c = self.convert(c, *s, to, 1);
                    out.push(c);
                }
            }
            Type::Matrix(c, r) => {
                for i in 0..*c as u32 {
                    if out.len() >= limit {
                        break;
                    }
                    let col = self.component(v, i);
                    self.scalars(col, &Type::Vector(Scalar::Float, *r), to, out, limit);
                }
            }
            _ => {}
        }
    }

    fn construct(&mut self, ty: &Type, args: &[tir::Expr]) -> LResult<H> {
        let mut vals = Vec::new();
        for a in args {
            vals.push(self.value(a)?);
        }
        match ty {
            Type::Struct(_) | Type::Array(..) => Ok(self.compose(ty, vals)),
            Type::Scalar(s) => {
                let mut out = Vec::new();
                self.scalars(vals[0], &args[0].ty, *s, &mut out, 1);
                out.into_iter().next().ok_or_else(|| "empty constructor".into())
            }
            Type::Vector(s, n) => {
                if args.len() == 1 && args[0].ty.is_scalar() {
                    let c = self.convert(vals[0], args[0].ty.scalar().unwrap_or(*s), *s, 1);
                    return Ok(self.splat(c, *n));
                }
                if args.len() == 1 && args[0].ty == *ty {
                    return Ok(vals[0]);
                }
                let mut out = Vec::new();
                for (v, a) in vals.iter().zip(args) {
                    self.scalars(*v, &a.ty, *s, &mut out, *n as usize);
                }
                Ok(self.compose(ty, out))
            }
            Type::Matrix(c, r) => {
                let col_t = Type::Vector(Scalar::Float, *r);
                if args.len() == 1 && args[0].ty.is_scalar() {
                    let mut out = Vec::new();
                    self.scalars(vals[0], &args[0].ty, Scalar::Float, &mut out, 1);
                    let d = out[0];
                    let z = self.f32(0.0);
                    let mut cols = Vec::new();
                    for ci in 0..*c {
                        let comps = (0..*r).map(|ri| if ri == ci { d } else { z }).collect();
                        cols.push(self.compose(&col_t, comps));
                    }
                    return Ok(self.compose(ty, cols));
                }
                if args.len() == 1 && args[0].ty.is_matrix() {
                    let Type::Matrix(sc, sr) = args[0].ty else { unreachable!() };
                    if sc == *c && sr == *r {
                        return Ok(vals[0]);
                    }
                    let z = self.f32(0.0);
                    let one = self.f32(1.0);
                    let mut cols = Vec::new();
                    for ci in 0..*c {
                        let src = if ci < sc { Some(self.component(vals[0], ci as u32)) } else { None };
                        let mut comps = Vec::new();
                        for ri in 0..*r {
                            comps.push(match src {
                                Some(col) if ri < sr => self.component(col, ri as u32),
                                _ => {
                                    if ri == ci {
                                        one
                                    } else {
                                        z
                                    }
                                }
                            });
                        }
                        cols.push(self.compose(&col_t, comps));
                    }
                    return Ok(self.compose(ty, cols));
                }
                let mut out = Vec::new();
                let total = (*c as usize) * (*r as usize);
                for (v, a) in vals.iter().zip(args) {
                    self.scalars(*v, &a.ty, Scalar::Float, &mut out, total);
                }
                let mut cols = Vec::new();
                for ci in 0..*c as usize {
                    let comps = out[ci * *r as usize..(ci + 1) * *r as usize].to_vec();
                    cols.push(self.compose(&col_t, comps));
                }
                Ok(self.compose(ty, cols))
            }
            _ => Err(format!("cannot construct '{ty}'")),
        }
    }

    fn per_column(&mut self, op: Bo, l: H, lt: &Type, r: H, rt: &Type, ty: &Type) -> H {
        let Type::Matrix(c, rows) = ty else { return l };
        let mut cols = Vec::new();
        for i in 0..*c as u32 {
            let lc = if lt.is_matrix() { self.component(l, i) } else { self.splat(l, *rows) };
            let rc = if rt.is_matrix() { self.component(r, i) } else { self.splat(r, *rows) };
            cols.push(self.binary(op, lc, rc));
        }
        self.compose(ty, cols)
    }

    fn equality(&mut self, l: H, r: H, ty: &Type) -> LResult<H> {
        Ok(match ty {
            Type::Scalar(_) => self.binary(Bo::Equal, l, r),
            Type::Vector(..) => {
                let e = self.binary(Bo::Equal, l, r);
                self.add(E::Relational {
                    fun: naga::RelationalFunction::All,
                    argument: e,
                })
            }
            Type::Matrix(c, rows) => {
                let mut acc = None;
                for i in 0..*c as u32 {
                    let lc = self.component(l, i);
                    let rc = self.component(r, i);
                    let e = self.equality(lc, rc, &Type::Vector(Scalar::Float, *rows))?;
                    acc = Some(match acc {
                        None => e,
                        Some(a) => self.binary(Bo::LogicalAnd, a, e),
                    });
                }
                acc.ok_or("empty matrix")?
            }
            Type::Array(et, n) => {
                let mut acc = None;
                for i in 0..*n {
                    let lc = self.component(l, i);
                    let rc = self.component(r, i);
                    let e = self.equality(lc, rc, et)?;
                    acc = Some(match acc {
                        None => e,
                        Some(a) => self.binary(Bo::LogicalAnd, a, e),
                    });
                }
                acc.ok_or("empty array")?
            }
            Type::Struct(s) => {
                let mut acc = None;
                for (i, f) in s.fields.iter().enumerate() {
                    let lc = self.component(l, i as u32);
                    let rc = self.component(r, i as u32);
                    let e = self.equality(lc, rc, &f.ty)?;
                    acc = Some(match acc {
                        None => e,
                        Some(a) => self.binary(Bo::LogicalAnd, a, e),
                    });
                }
                acc.ok_or("empty struct")?
            }
            t => return Err(format!("cannot compare values of type '{t}'")),
        })
    }

    fn binary_vals(&mut self, op: BinOp, l: H, lt: &Type, r: H, rt: &Type, ty: &Type) -> LResult<H> {
        use BinOp::*;
        Ok(match op {
            Eq | Ne => {
                let e = self.equality(l, r, lt)?;
                if op == Ne {
                    self.add(E::Unary {
                        op: naga::UnaryOperator::LogicalNot,
                        expr: e,
                    })
                } else {
                    e
                }
            }
            Xor => self.binary(Bo::NotEqual, l, r),
            Lt => self.binary(Bo::Less, l, r),
            Gt => self.binary(Bo::Greater, l, r),
            Le => self.binary(Bo::LessEqual, l, r),
            Ge => self.binary(Bo::GreaterEqual, l, r),
            Shl | Shr => {
                let n = rt.vector_size();
                let r = if rt.scalar() == Some(Scalar::Int) {
                    let to = match rt {
                        Type::Vector(_, n) => Type::Vector(Scalar::Uint, *n),
                        _ => Type::Scalar(Scalar::Uint),
                    };
                    let ty = self.mb.ty(&to);
                    self.add(E::Bitcast { expr: r, ty })
                } else {
                    r
                };
                let r = if n == 1 { self.splat(r, lt.vector_size()) } else { r };
                self.binary(if op == Shl { Bo::ShiftLeft } else { Bo::ShiftRight }, l, r)
            }
            _ => {
                let bo = match op {
                    Add => Bo::Add,
                    Sub => Bo::Subtract,
                    Mul => Bo::Multiply,
                    Div => Bo::Divide,
                    Mod => Bo::Modulo,
                    BitAnd => Bo::And,
                    BitOr => Bo::InclusiveOr,
                    _ => Bo::ExclusiveOr,
                };
                if lt.is_matrix() || rt.is_matrix() {
                    let linear = op == Mul && !(lt.is_scalar() && rt.is_scalar());
                    if linear || (op != Div && lt.is_matrix() && rt.is_matrix()) {
                        return Ok(self.binary(bo, l, r));
                    }
                    return Ok(self.per_column(bo, l, lt, r, rt, ty));
                }
                let n = ty.vector_size();
                let l = if lt.is_scalar() { self.splat(l, n) } else { l };
                let r = if rt.is_scalar() { self.splat(r, n) } else { r };
                self.binary(bo, l, r)
            }
        })
    }

    fn builtin(&mut self, f: BuiltinFn, args: &[tir::Expr], ty: &Type) -> LResult<H> {
        use BuiltinFn as B;
        if let B::Texture(op) = f {
            return self.texture(op, args, ty);
        }
        if f == B::Modf {
            let x = self.value(&args[0])?;
            let p = self.place(&args[1])?;
            let whole = self.math(Mf::Trunc, &[x]);
            let fract = self.binary(Bo::Subtract, x, whole);
            self.store(&p, whole)?;
            return Ok(fract);
        }
        let mut v = Vec::new();
        for a in args {
            v.push(self.value(a)?);
        }
        let n = ty.vector_size();
        let scalar_arg = |i: usize| args.get(i).is_some_and(|a| a.ty.is_scalar());
        Ok(match f {
            B::Radians => self.math(Mf::Radians, &v),
            B::Degrees => self.math(Mf::Degrees, &v),
            B::Sin => self.math(Mf::Sin, &v),
            B::Cos => self.math(Mf::Cos, &v),
            B::Tan => self.math(Mf::Tan, &v),
            B::Asin => self.math(Mf::Asin, &v),
            B::Acos => self.math(Mf::Acos, &v),
            B::Atan => self.math(Mf::Atan, &v),
            B::Atan2 => self.math(Mf::Atan2, &v),
            B::Sinh => self.math(Mf::Sinh, &v),
            B::Cosh => self.math(Mf::Cosh, &v),
            B::Tanh => self.math(Mf::Tanh, &v),
            B::Asinh => self.math(Mf::Asinh, &v),
            B::Acosh => self.math(Mf::Acosh, &v),
            B::Atanh => self.math(Mf::Atanh, &v),
            B::Pow => self.math(Mf::Pow, &v),
            B::Exp => self.math(Mf::Exp, &v),
            B::Log => self.math(Mf::Log, &v),
            B::Exp2 => self.math(Mf::Exp2, &v),
            B::Log2 => self.math(Mf::Log2, &v),
            B::Sqrt => self.math(Mf::Sqrt, &v),
            B::InverseSqrt => self.math(Mf::InverseSqrt, &v),
            B::Abs => self.math(Mf::Abs, &v),
            B::Sign => self.math(Mf::Sign, &v),
            B::Floor => self.math(Mf::Floor, &v),
            B::Trunc => self.math(Mf::Trunc, &v),
            B::Round | B::RoundEven => self.math(Mf::Round, &v),
            B::Ceil => self.math(Mf::Ceil, &v),
            B::Fract => self.math(Mf::Fract, &v),
            B::Mod => {
                let y = if scalar_arg(1) { self.splat(v[1], n) } else { v[1] };
                let q = self.binary(Bo::Divide, v[0], y);
                let fl = self.math(Mf::Floor, &[q]);
                let p = self.binary(Bo::Multiply, y, fl);
                self.binary(Bo::Subtract, v[0], p)
            }
            B::Min | B::Max => {
                let y = if scalar_arg(1) { self.splat(v[1], n) } else { v[1] };
                self.math(if f == B::Min { Mf::Min } else { Mf::Max }, &[v[0], y])
            }
            B::Clamp => {
                let lo = if scalar_arg(1) { self.splat(v[1], n) } else { v[1] };
                let hi = if scalar_arg(2) { self.splat(v[2], n) } else { v[2] };
                self.math(Mf::Clamp, &[v[0], lo, hi])
            }
            B::Mix => {
                let a = if scalar_arg(2) { self.splat(v[2], n) } else { v[2] };
                self.math(Mf::Mix, &[v[0], v[1], a])
            }
            B::MixBool => self.add(E::Select {
                condition: v[2],
                accept: v[1],
                reject: v[0],
            }),
            B::Step => {
                let e = if scalar_arg(0) { self.splat(v[0], n) } else { v[0] };
                self.math(Mf::Step, &[e, v[1]])
            }
            B::SmoothStep => {
                let e0 = if scalar_arg(0) { self.splat(v[0], n) } else { v[0] };
                let e1 = if scalar_arg(1) { self.splat(v[1], n) } else { v[1] };
                self.math(Mf::SmoothStep, &[e0, e1, v[2]])
            }
            B::IsNan | B::IsInf => self.add(E::Relational {
                fun: if f == B::IsNan {
                    naga::RelationalFunction::IsNan
                } else {
                    naga::RelationalFunction::IsInf
                },
                argument: v[0],
            }),
            B::FloatBitsToInt | B::FloatBitsToUint | B::IntBitsToFloat | B::UintBitsToFloat => {
                let ty = self.mb.ty(ty);
                self.add(E::Bitcast { expr: v[0], ty })
            }
            B::PackSnorm2x16 => self.math(Mf::Pack2x16snorm, &v),
            B::UnpackSnorm2x16 => self.math(Mf::Unpack2x16snorm, &v),
            B::PackUnorm2x16 => self.math(Mf::Pack2x16unorm, &v),
            B::UnpackUnorm2x16 => self.math(Mf::Unpack2x16unorm, &v),
            B::PackHalf2x16 => {
                let x = self.component(v[0], 0);
                let y = self.component(v[0], 1);
                let lo = self.f32_to_half(x);
                let hi = self.f32_to_half(y);
                let sixteen = self.lit(Sv::U(16));
                let hi = self.binary(Bo::ShiftLeft, hi, sixteen);
                self.binary(Bo::InclusiveOr, lo, hi)
            }
            B::UnpackHalf2x16 => {
                let mask = self.lit(Sv::U(0xffff));
                let lo = self.binary(Bo::And, v[0], mask);
                let sixteen = self.lit(Sv::U(16));
                let hi = self.binary(Bo::ShiftRight, v[0], sixteen);
                let x = self.half_to_f32(lo);
                let y = self.half_to_f32(hi);
                self.compose(&Type::Vector(Scalar::Float, 2), vec![x, y])
            }
            B::Length => {
                if scalar_arg(0) {
                    self.math(Mf::Abs, &v)
                } else {
                    self.math(Mf::Length, &v)
                }
            }
            B::Distance => {
                if scalar_arg(0) {
                    let d = self.binary(Bo::Subtract, v[0], v[1]);
                    self.math(Mf::Abs, &[d])
                } else {
                    self.math(Mf::Distance, &v)
                }
            }
            B::Dot => {
                if scalar_arg(0) {
                    self.binary(Bo::Multiply, v[0], v[1])
                } else {
                    self.math(Mf::Dot, &v)
                }
            }
            B::Cross => self.math(Mf::Cross, &v),
            B::Normalize => {
                if scalar_arg(0) {
                    self.math(Mf::Sign, &v)
                } else {
                    self.math(Mf::Normalize, &v)
                }
            }
            B::FaceForward => {
                if scalar_arg(0) {
                    let d = self.binary(Bo::Multiply, v[2], v[1]);
                    let z = self.f32(0.0);
                    let c = self.binary(Bo::Less, d, z);
                    let neg = self.add(E::Unary {
                        op: naga::UnaryOperator::Negate,
                        expr: v[0],
                    });
                    self.add(E::Select {
                        condition: c,
                        accept: v[0],
                        reject: neg,
                    })
                } else {
                    self.math(Mf::FaceForward, &v)
                }
            }
            B::Reflect => {
                if scalar_arg(0) {
                    let d = self.binary(Bo::Multiply, v[1], v[0]);
                    let two = self.f32(2.0);
                    let t = self.binary(Bo::Multiply, two, d);
                    let t = self.binary(Bo::Multiply, t, v[1]);
                    self.binary(Bo::Subtract, v[0], t)
                } else {
                    self.math(Mf::Reflect, &v)
                }
            }
            B::Refract => {
                if scalar_arg(0) {
                    self.refract_scalar(v[0], v[1], v[2])
                } else {
                    self.math(Mf::Refract, &v)
                }
            }
            B::MatrixCompMult => {
                let t = args[0].ty.clone();
                self.per_column(Bo::Multiply, v[0], &t, v[1], &t, &t)
            }
            B::OuterProduct => {
                let rows = args[0].ty.vector_size();
                let cols = args[1].ty.vector_size();
                let comps = (0..cols as u32)
                    .map(|j| {
                        let r = self.component(v[1], j);
                        self.binary(Bo::Multiply, v[0], r)
                    })
                    .collect();
                self.compose(&Type::Matrix(cols, rows), comps)
            }
            B::Transpose => self.math(Mf::Transpose, &v),
            B::Determinant => self.math(Mf::Determinant, &v),
            B::Inverse => {
                let n = match args[0].ty {
                    Type::Matrix(c, _) => c,
                    _ => return Err("inverse of a non-matrix".into()),
                };
                self.inverse(v[0], n)
            }
            B::LessThan => self.binary(Bo::Less, v[0], v[1]),
            B::LessThanEqual => self.binary(Bo::LessEqual, v[0], v[1]),
            B::GreaterThan => self.binary(Bo::Greater, v[0], v[1]),
            B::GreaterThanEqual => self.binary(Bo::GreaterEqual, v[0], v[1]),
            B::Equal => self.binary(Bo::Equal, v[0], v[1]),
            B::NotEqual => self.binary(Bo::NotEqual, v[0], v[1]),
            B::Any => self.add(E::Relational {
                fun: naga::RelationalFunction::Any,
                argument: v[0],
            }),
            B::All => self.add(E::Relational {
                fun: naga::RelationalFunction::All,
                argument: v[0],
            }),
            B::Not => self.add(E::Unary {
                op: naga::UnaryOperator::LogicalNot,
                expr: v[0],
            }),
            B::DFdx | B::DFdy | B::Fwidth => self.add(E::Derivative {
                axis: match f {
                    B::DFdx => naga::DerivativeAxis::X,
                    B::DFdy => naga::DerivativeAxis::Y,
                    _ => naga::DerivativeAxis::Width,
                },
                ctrl: naga::DerivativeControl::None,
                expr: v[0],
            }),
            B::Modf | B::Texture(_) => return Err("unreachable builtin".into()),
        })
    }

    fn bits(&mut self, v: H, kind: naga::ScalarKind) -> H {
        let ty = self.mb.insert_ty(None, Ti::Scalar(naga::Scalar { kind, width: 4 }));
        self.add(E::Bitcast { expr: v, ty })
    }

    /// Determinant of `a[row][col]` by cofactor expansion along row 0.
    fn det_sym(&mut self, a: &[Vec<H>]) -> H {
        let n = a.len();
        if n == 1 {
            return a[0][0];
        }
        if n == 2 {
            let p = self.binary(Bo::Multiply, a[0][0], a[1][1]);
            let q = self.binary(Bo::Multiply, a[0][1], a[1][0]);
            return self.binary(Bo::Subtract, p, q);
        }
        let mut acc = None;
        for j in 0..n {
            let c = self.cofactor(a, 0, j);
            let t = self.binary(Bo::Multiply, a[0][j], c);
            acc = Some(match acc {
                None => t,
                Some(x) => self.binary(Bo::Add, x, t),
            });
        }
        acc.unwrap()
    }

    fn cofactor(&mut self, a: &[Vec<H>], i: usize, j: usize) -> H {
        let minor: Vec<Vec<H>> = a
            .iter()
            .enumerate()
            .filter(|(r, _)| *r != i)
            .map(|(_, row)| row.iter().enumerate().filter(|(c, _)| *c != j).map(|(_, h)| *h).collect())
            .collect();
        let d = self.det_sym(&minor);
        if (i + j) % 2 == 1 {
            self.add(E::Unary {
                op: naga::UnaryOperator::Negate,
                expr: d,
            })
        } else {
            d
        }
    }

    /// Inverse of a square `n`x`n` matrix as adjugate over determinant;
    /// `MathFunction::Inverse` is not available on every backend.
    fn inverse(&mut self, m: H, n: u8) -> H {
        let n = n as usize;
        let mut a = vec![vec![m; n]; n];
        for c in 0..n {
            let col = self.component(m, c as u32);
            for (r, row) in a.iter_mut().enumerate() {
                row[c] = self.component(col, r as u32);
            }
        }
        let cof: Vec<Vec<H>> = (0..n).map(|i| (0..n).map(|j| self.cofactor(&a, i, j)).collect()).collect();
        let mut det = None;
        for j in 0..n {
            let t = self.binary(Bo::Multiply, a[0][j], cof[0][j]);
            det = Some(match det {
                None => t,
                Some(x) => self.binary(Bo::Add, x, t),
            });
        }
        let one = self.f32(1.0);
        let rd = self.binary(Bo::Divide, one, det.unwrap());
        let cols = (0..n)
            .map(|c| {
                let comps: Vec<H> = (0..n).map(|r| self.binary(Bo::Multiply, cof[c][r], rd)).collect();
                self.compose(&Type::Vector(Scalar::Float, n as u8), comps)
            })
            .collect();
        self.compose(&Type::Matrix(n as u8, n as u8), cols)
    }

    fn select(&mut self, c: H, a: H, b: H) -> H {
        self.add(E::Select { condition: c, accept: a, reject: b })
    }

    /// IEEE binary16 bits of an f32 (round to nearest even), without needing
    /// f16 support in the device.
    fn f32_to_half(&mut self, x: H) -> H {
        let u = self.bits(x, naga::ScalarKind::Uint);
        let c16 = self.lit(Sv::U(16));
        let sm = self.lit(Sv::U(0x8000));
        let sign = self.binary(Bo::ShiftRight, u, c16);
        let sign = self.binary(Bo::And, sign, sm);
        let a = self.math(Mf::Abs, &[x]);
        let ua = self.bits(a, naga::ScalarKind::Uint);
        let c23 = self.lit(Sv::U(23));
        let e = self.binary(Bo::ShiftRight, ua, c23);
        let c112 = self.lit(Sv::U(112));
        let e = self.binary(Bo::Subtract, e, c112);
        let c10 = self.lit(Sv::U(10));
        let e = self.binary(Bo::ShiftLeft, e, c10);
        let mm = self.lit(Sv::U(0x7fffff));
        let m = self.binary(Bo::And, ua, mm);
        let c13 = self.lit(Sv::U(13));
        let mh = self.binary(Bo::ShiftRight, m, c13);
        let half = self.binary(Bo::InclusiveOr, e, mh);
        let rm = self.lit(Sv::U(0x1fff));
        let rem = self.binary(Bo::And, m, rm);
        let hb = self.lit(Sv::U(0x1000));
        let gt = self.binary(Bo::Greater, rem, hb);
        let eq = self.binary(Bo::Equal, rem, hb);
        let one = self.lit(Sv::U(1));
        let odd = self.binary(Bo::And, half, one);
        let odd = self.binary(Bo::Equal, odd, one);
        let tie = self.binary(Bo::LogicalAnd, eq, odd);
        let up = self.binary(Bo::LogicalOr, gt, tie);
        let zero = self.lit(Sv::U(0));
        let inc = self.select(up, one, zero);
        let normal = self.binary(Bo::Add, half, inc);
        let scale = self.f32(16777216.0);
        let d = self.binary(Bo::Multiply, a, scale);
        let d = self.math(Mf::Round, &[d]);
        let denorm = self.add(E::As { expr: d, target: naga::Scalar::U32 });
        let min_normal = self.f32(6.1035156e-5);
        let is_den = self.binary(Bo::Less, a, min_normal);
        let r = self.select(is_den, denorm, normal);
        let max = self.f32(65520.0);
        let is_inf = self.binary(Bo::GreaterEqual, a, max);
        let inf = self.lit(Sv::U(0x7c00));
        let r = self.select(is_inf, inf, r);
        let is_nan = self.binary(Bo::NotEqual, x, x);
        let nan = self.lit(Sv::U(0x7e00));
        let r = self.select(is_nan, nan, r);
        self.binary(Bo::InclusiveOr, r, sign)
    }

    fn half_to_f32(&mut self, h: H) -> H {
        let c15 = self.lit(Sv::U(15));
        let s = self.binary(Bo::ShiftRight, h, c15);
        let c31 = self.lit(Sv::U(31));
        let sbits = self.binary(Bo::ShiftLeft, s, c31);
        let c10 = self.lit(Sv::U(10));
        let e = self.binary(Bo::ShiftRight, h, c10);
        let em = self.lit(Sv::U(0x1f));
        let e = self.binary(Bo::And, e, em);
        let mm = self.lit(Sv::U(0x3ff));
        let m = self.binary(Bo::And, h, mm);
        let c112 = self.lit(Sv::U(112));
        let en = self.binary(Bo::Add, e, c112);
        let is_special = self.binary(Bo::Equal, e, c31);
        let c255 = self.lit(Sv::U(255));
        let ef = self.select(is_special, c255, en);
        let c23 = self.lit(Sv::U(23));
        let ef = self.binary(Bo::ShiftLeft, ef, c23);
        let c13 = self.lit(Sv::U(13));
        let mf = self.binary(Bo::ShiftLeft, m, c13);
        let b = self.binary(Bo::InclusiveOr, sbits, ef);
        let b = self.binary(Bo::InclusiveOr, b, mf);
        let normal = self.bits(b, naga::ScalarKind::Float);
        let mfl = self.add(E::As { expr: m, target: naga::Scalar::F32 });
        let scale = self.f32(5.9604645e-8);
        let den = self.binary(Bo::Multiply, mfl, scale);
        let zero = self.lit(Sv::U(0));
        let neg = self.binary(Bo::NotEqual, s, zero);
        let nden = self.add(E::Unary { op: naga::UnaryOperator::Negate, expr: den });
        let den = self.select(neg, nden, den);
        let is_den = self.binary(Bo::Equal, e, zero);
        self.select(is_den, den, normal)
    }

    fn refract_scalar(&mut self, i: H, n: H, eta: H) -> H {
        let d = self.binary(Bo::Multiply, n, i);
        let one = self.f32(1.0);
        let d2 = self.binary(Bo::Multiply, d, d);
        let t = self.binary(Bo::Subtract, one, d2);
        let e2 = self.binary(Bo::Multiply, eta, eta);
        let t = self.binary(Bo::Multiply, e2, t);
        let k = self.binary(Bo::Subtract, one, t);
        let z = self.f32(0.0);
        let neg = self.binary(Bo::Less, k, z);
        let ei = self.binary(Bo::Multiply, eta, i);
        let sk = self.math(Mf::Sqrt, &[k]);
        let ed = self.binary(Bo::Multiply, eta, d);
        let s = self.binary(Bo::Add, ed, sk);
        let sn = self.binary(Bo::Multiply, s, n);
        let r = self.binary(Bo::Subtract, ei, sn);
        self.add(E::Select {
            condition: neg,
            accept: z,
            reject: r,
        })
    }

    fn texture(&mut self, op: TexOp, args: &[tir::Expr], ty: &Type) -> LResult<H> {
        let Type::Sampler(st) = args[0].ty else { return Err("expected sampler".into()) };
        let info = st.sampler_info().ok_or("not a sampler")?;
        let (img, smp) = self.sampler_handles(&args[0])?;
        let mut v = Vec::new();
        for a in &args[1..] {
            v.push(self.value(a)?);
        }
        let is_array = info.dim == SamplerDim::D2Array;
        if op.size {
            let lod = v[0];
            let size = self.add(E::ImageQuery {
                image: img,
                query: naga::ImageQuery::Size { level: Some(lod) },
            });
            let size = self.add(E::As {
                expr: size,
                target: naga::Scalar { kind: naga::ScalarKind::Sint, width: 4 },
            });
            if is_array {
                let layers = self.add(E::ImageQuery {
                    image: img,
                    query: naga::ImageQuery::NumLayers,
                });
                let layers = self.add(E::As {
                    expr: layers,
                    target: naga::Scalar { kind: naga::ScalarKind::Sint, width: 4 },
                });
                let x = self.component(size, 0);
                let y = self.component(size, 1);
                return Ok(self.compose(ty, vec![x, y, layers]));
            }
            return Ok(size);
        }
        let int_tex = !info.shadow && info.kind != ScalarKind::Float;
        let coord_n: u8 = match info.dim {
            SamplerDim::D2 | SamplerDim::D2Array => 2,
            _ => 3,
        };
        if op.fetch {
            let p = v[0];
            let lod = v[1];
            let (coord, layer) = if is_array {
                let xy = self.swizzle(p, &[0, 1]);
                (xy, Some(self.component(p, 2)))
            } else {
                (p, None)
            };
            let coord = if op.offset {
                let o = self.value_const_ivec(&args[3])?;
                self.binary(Bo::Add, coord, o)
            } else {
                coord
            };
            return Ok(self.add(E::ImageLoad {
                image: img,
                coordinate: coord,
                array_index: layer,
                sample: None,
                level: Some(lod),
            }));
        }
        let p = v[0];
        let pn = args[1].ty.vector_size();
        let (mut coord, mut depth_ref, mut layer) = (p, None, None);
        if op.proj {
            let q = self.component(p, pn as u32 - 1);
            let comps: Vec<u8> = (0..coord_n).collect();
            let c = self.swizzle(p, &comps);
            let qs = self.splat(q, coord_n);
            coord = self.binary(Bo::Divide, c, qs);
            if info.shadow {
                let z = self.component(p, 2);
                depth_ref = Some(self.binary(Bo::Divide, z, q));
            }
        } else {
            if info.shadow {
                depth_ref = Some(self.component(p, pn as u32 - 1));
            }
            if is_array {
                let z = self.component(p, 2);
                let half = self.f32(0.5);
                let zr = self.binary(Bo::Add, z, half);
                let zr = self.math(Mf::Floor, &[zr]);
                layer = Some(self.add(E::As {
                    expr: zr,
                    target: naga::Scalar { kind: naga::ScalarKind::Sint, width: 4 },
                }));
            }
            if pn != coord_n {
                let comps: Vec<u8> = (0..coord_n).collect();
                coord = self.swizzle(p, &comps);
            }
        }
        let next = 1usize;
        let frag = self.mb.unit.stage == Stage::Fragment;
        let mut level = match op.level {
            Level::Implicit => {
                if frag {
                    naga::SampleLevel::Auto
                } else {
                    naga::SampleLevel::Zero
                }
            }
            Level::Bias if op.offset => naga::SampleLevel::Bias(v[next + 1]),
            Level::Bias => naga::SampleLevel::Bias(v[next]),
            Level::Lod => naga::SampleLevel::Exact(v[next]),
            Level::Grad => naga::SampleLevel::Gradient {
                x: v[next],
                y: v[next + 1],
            },
        };
        if info.shadow && !matches!(level, naga::SampleLevel::Auto | naga::SampleLevel::Zero) {
            level = if frag && op.level != Level::Lod {
                naga::SampleLevel::Auto
            } else {
                naga::SampleLevel::Zero
            };
        }
        let offset = if op.offset {
            let oi = match op.level {
                Level::Grad => 4,
                Level::Lod => 3,
                _ => 2,
            };
            Some(self.value_const_ivec(&args[oi])?)
        } else {
            None
        };
        if int_tex {
            let params = self.int_params(img);
            let grads = match level {
                naga::SampleLevel::Gradient { x, y } => Some((x, y)),
                _ => None,
            };
            let (lod, bias) = match level {
                naga::SampleLevel::Exact(l) => (Some(l), None),
                naga::SampleLevel::Bias(b) => (None, Some(b)),
                _ => (None, None),
            };
            let implicit = frag && matches!(level, naga::SampleLevel::Auto | naga::SampleLevel::Bias(_));
            return self.int_sample(IntSample {
                img,
                dim: info.dim,
                coord,
                layer,
                offset,
                params,
                lod,
                bias,
                grads,
                implicit,
            });
        }
        let r = self.add(E::ImageSample {
            image: img,
            sampler: smp,
            gather: None,
            coordinate: coord,
            array_index: layer,
            offset,
            level,
            depth_ref,
            clamp_to_edge: false,
        });
        Ok(r)
    }

    /// The `IntegerSamplerParams` state of the integer sampler whose image
    /// expression is `img`, zero when the program has none.
    fn int_params(&mut self, img: H) -> H {
        match self.int_src.get(&img).copied() {
            Some(IntSrc::Arg(a)) => a,
            Some(IntSrc::Member(m)) => match self.mb.default_block_var() {
                Ok((gv, _)) => {
                    let g = self.global(gv);
                    let p = self.add(E::AccessIndex { base: g, index: m });
                    self.load_ptr(p)
                }
                Err(_) => self.zero(&Type::Vector(Scalar::Uint, 4)),
            },
            None => self.zero(&Type::Vector(Scalar::Uint, 4)),
        }
    }

    fn u32_lit(&mut self, v: u32) -> H {
        self.lit(Sv::U(v))
    }

    fn i32_lit(&mut self, v: i32) -> H {
        self.lit(Sv::I(v))
    }

    fn to_kind(&mut self, v: H, kind: naga::ScalarKind) -> H {
        self.add(E::As {
            expr: v,
            target: naga::Scalar { kind, width: 4 },
        })
    }

    /// Cube face (as i32) and face coordinates `(s, t)` in [0, 1] of a
    /// direction (ES 3.0 table 3.21), with the derivatives of `(s, t)` for
    /// direction derivatives `dirs`.
    fn cube_face(&mut self, r: H, dirs: &[H]) -> (H, H, Vec<H>) {
        let rx = self.component(r, 0);
        let ry = self.component(r, 1);
        let rz = self.component(r, 2);
        let ax = self.math(Mf::Abs, &[rx]);
        let ay = self.math(Mf::Abs, &[ry]);
        let az = self.math(Mf::Abs, &[rz]);
        let x_ge_y = self.binary(Bo::GreaterEqual, ax, ay);
        let x_ge_z = self.binary(Bo::GreaterEqual, ax, az);
        let is_x = self.binary(Bo::LogicalAnd, x_ge_y, x_ge_z);
        let is_y = self.binary(Bo::GreaterEqual, ay, az);
        let zero = self.f32(0.0);
        let one = self.f32(1.0);
        let half = self.f32(0.5);
        let xneg = self.binary(Bo::Less, rx, zero);
        let yneg = self.binary(Bo::Less, ry, zero);
        let zneg = self.binary(Bo::Less, rz, zero);
        // Per face: sc = a . r, tc = b . r, ma = c . r, as sign vectors.
        let face_vecs = |fb: &mut Self, sc: [f32; 3], tc: [f32; 3], ma: [f32; 3]| -> [H; 3] {
            let v3 = Type::Vector(Scalar::Float, 3);
            let mut out = [zero; 3];
            for (k, v) in [sc, tc, ma].into_iter().enumerate() {
                let c: Vec<H> = v.iter().map(|x| fb.f32(*x)).collect();
                out[k] = fb.compose(&v3, c);
            }
            out
        };
        let px = face_vecs(self, [0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]);
        let nx = face_vecs(self, [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]);
        let py = face_vecs(self, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        let ny = face_vecs(self, [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]);
        let pz = face_vecs(self, [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]);
        let nz = face_vecs(self, [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]);
        let mut sel = [zero; 3];
        for k in 0..3 {
            let xv = self.select(xneg, nx[k], px[k]);
            let yv = self.select(yneg, ny[k], py[k]);
            let zv = self.select(zneg, nz[k], pz[k]);
            let yz = self.select(is_y, yv, zv);
            sel[k] = self.select(is_x, xv, yz);
        }
        let fx = self.i32_lit(0);
        let fy = self.i32_lit(2);
        let fz = self.i32_lit(4);
        let one_i = self.i32_lit(1);
        let zero_i = self.i32_lit(0);
        let xo = self.select(xneg, one_i, zero_i);
        let yo = self.select(yneg, one_i, zero_i);
        let zo = self.select(zneg, one_i, zero_i);
        let xf = self.binary(Bo::Add, fx, xo);
        let yf = self.binary(Bo::Add, fy, yo);
        let zf = self.binary(Bo::Add, fz, zo);
        let yzf = self.select(is_y, yf, zf);
        let face = self.select(is_x, xf, yzf);
        let dot3 = |fb: &mut Self, a: H, b: H| fb.add(E::Math { fun: Mf::Dot, arg: a, arg1: Some(b), arg2: None, arg3: None });
        let sc = dot3(self, sel[0], r);
        let tc = dot3(self, sel[1], r);
        let ma = dot3(self, sel[2], r);
        let ama = self.math(Mf::Abs, &[ma]);
        let st_of = |fb: &mut Self, c: H| {
            let q = fb.binary(Bo::Divide, c, ama);
            let q = fb.binary(Bo::Add, q, one);
            fb.binary(Bo::Multiply, q, half)
        };
        let s = st_of(self, sc);
        let t = st_of(self, tc);
        let v2 = Type::Vector(Scalar::Float, 2);
        let st = self.compose(&v2, vec![s, t]);
        let sgn = self.math(Mf::Sign, &[ma]);
        let mut d = Vec::new();
        for &dr in dirs {
            let dsc = dot3(self, sel[0], dr);
            let dtc = dot3(self, sel[1], dr);
            let dma = dot3(self, sel[2], dr);
            let dama = self.binary(Bo::Multiply, sgn, dma);
            let m2 = self.binary(Bo::Multiply, ama, ama);
            let mut comps = Vec::new();
            for c in [(dsc, sc), (dtc, tc)] {
                let a = self.binary(Bo::Multiply, c.0, ama);
                let b = self.binary(Bo::Multiply, c.1, dama);
                let n = self.binary(Bo::Subtract, a, b);
                let n = self.binary(Bo::Divide, n, m2);
                comps.push(self.binary(Bo::Multiply, n, half));
            }
            d.push(self.compose(&v2, comps));
        }
        (face, st, d)
    }

    /// Nearest-filtered lookup of an integer texture with GL wrap modes and
    /// mip level selection (ES 3.0 3.8.10), driven by `IntegerSamplerParams`.
    fn int_sample(&mut self, a: IntSample) -> LResult<H> {
        let IntSample { img, dim, mut coord, mut layer, offset, params, lod, bias, grads, implicit } = a;
        let flags = self.component(params, 0);
        let levels = self.component(params, 1);
        let mask16 = self.u32_lit(0xffff);
        let sixteen = self.u32_lit(16);
        let base_u = self.binary(Bo::And, levels, mask16);
        let q_u = self.binary(Bo::ShiftRight, levels, sixteen);
        let base = self.to_kind(base_u, naga::ScalarKind::Sint);
        let q = self.to_kind(q_u, naga::ScalarKind::Sint);
        let z2 = self.component(params, 2);
        let min_lod = self.bits(z2, naga::ScalarKind::Float);
        let w3 = self.component(params, 3);
        let max_lod = self.bits(w3, naga::ScalarKind::Float);
        let cube = dim == SamplerDim::Cube;
        let n: u8 = match dim {
            SamplerDim::D3 => 3,
            _ => 2,
        };
        let vf = Type::Vector(Scalar::Float, n);
        let mut grads = grads;
        if cube {
            let mut dirs = Vec::new();
            if let Some((x, y)) = grads {
                dirs = vec![x, y];
            }
            let (face, st, d) = self.cube_face(coord, &dirs);
            coord = st;
            layer = Some(face);
            if grads.is_some() {
                grads = Some((d[0], d[1]));
            }
        }
        let size0 = self.add(E::ImageQuery {
            image: img,
            query: naga::ImageQuery::Size { level: Some(base) },
        });
        let size0f = self.to_kind(size0, naga::ScalarKind::Float);
        let lambda = if let Some(l) = lod {
            l
        } else if grads.is_some() || implicit {
            let (dx, dy) = match grads {
                Some(g) => g,
                None => (
                    self.add(E::Derivative { axis: naga::DerivativeAxis::X, ctrl: naga::DerivativeControl::None, expr: coord }),
                    self.add(E::Derivative { axis: naga::DerivativeAxis::Y, ctrl: naga::DerivativeControl::None, expr: coord }),
                ),
            };
            let dx = self.binary(Bo::Multiply, dx, size0f);
            let dy = self.binary(Bo::Multiply, dy, size0f);
            let lx = self.math(Mf::Length, &[dx]);
            let ly = self.math(Mf::Length, &[dy]);
            let rho = self.math(Mf::Max, &[lx, ly]);
            self.math(Mf::Log2, &[rho])
        } else {
            self.f32(0.0)
        };
        let lambda = match bias {
            Some(b) => self.binary(Bo::Add, lambda, b),
            None => lambda,
        };
        let lambda = self.math(Mf::Max, &[lambda, min_lod]);
        let lambda = self.math(Mf::Min, &[lambda, max_lod]);
        let bit12 = self.u32_lit(1 << 12);
        let mip = self.binary(Bo::And, flags, bit12);
        let zero_u = self.u32_lit(0);
        let mip = self.binary(Bo::NotEqual, mip, zero_u);
        let half = self.f32(0.5);
        let minif = self.binary(Bo::Greater, lambda, half);
        let use_mip = self.binary(Bo::LogicalAnd, mip, minif);
        let lc = self.binary(Bo::Add, lambda, half);
        let lc = self.math(Mf::Ceil, &[lc]);
        let big = self.f32(1000.0);
        let lc = self.math(Mf::Min, &[lc, big]);
        let li = self.to_kind(lc, naga::ScalarKind::Sint);
        let d = self.binary(Bo::Add, base, li);
        let one_i = self.i32_lit(1);
        let d = self.binary(Bo::Subtract, d, one_i);
        let d = self.math(Mf::Min, &[d, q]);
        let level = self.select(use_mip, d, base);
        let size = self.add(E::ImageQuery {
            image: img,
            query: naga::ImageQuery::Size { level: Some(level) },
        });
        let size = self.to_kind(size, naga::ScalarKind::Sint);
        let sizef = self.to_kind(size, naga::ScalarKind::Float);
        let _ = &vf;
        let u = self.binary(Bo::Multiply, coord, sizef);
        let u = self.math(Mf::Floor, &[u]);
        let mut i = self.to_kind(u, naga::ScalarKind::Sint);
        if let Some(o) = offset {
            i = self.binary(Bo::Add, i, o);
        }
        let vi = Type::Vector(Scalar::Int, n);
        let vu = Type::Vector(Scalar::Uint, n);
        let modes: Vec<H> = (0..n as u32)
            .map(|k| {
                let sh = self.u32_lit(4 * k);
                let m = self.binary(Bo::ShiftRight, flags, sh);
                let f = self.u32_lit(0xf);
                self.binary(Bo::And, m, f)
            })
            .collect();
        let modes = self.compose(&vu, modes);
        let zero_v = self.zero(&vi);
        let one_v = self.splat(one_i, n);
        let maxc = self.binary(Bo::Subtract, size, one_v);
        let clamped = self.math(Mf::Clamp, &[i, zero_v, maxc]);
        let r = self.binary(Bo::Modulo, i, size);
        let r = self.binary(Bo::Add, r, size);
        let repeat = self.binary(Bo::Modulo, r, size);
        let two = self.i32_lit(2);
        let two_v = self.splat(two, n);
        let s2 = self.binary(Bo::Multiply, size, two_v);
        let m = self.binary(Bo::Modulo, i, s2);
        let m = self.binary(Bo::Add, m, s2);
        let m = self.binary(Bo::Modulo, m, s2);
        let am = self.binary(Bo::Subtract, m, size);
        let neg = self.binary(Bo::Less, am, zero_v);
        let a1 = self.binary(Bo::Add, am, one_v);
        let na1 = self.add(E::Unary { op: naga::UnaryOperator::Negate, expr: a1 });
        let mir = self.select(neg, na1, am);
        let mirrored = self.binary(Bo::Subtract, maxc, mir);
        let one_uv = self.u32_lit(1);
        let one_uv = self.splat(one_uv, n);
        let two_uv = self.u32_lit(2);
        let two_uv = self.splat(two_uv, n);
        let is_rep = self.binary(Bo::Equal, modes, one_uv);
        let is_mir = self.binary(Bo::Equal, modes, two_uv);
        let w = self.select(is_mir, mirrored, clamped);
        let mut w = self.select(is_rep, repeat, w);
        if cube {
            w = clamped;
        }
        if let Some(l) = layer {
            let nl = self.add(E::ImageQuery { image: img, query: naga::ImageQuery::NumLayers });
            let nl = self.to_kind(nl, naga::ScalarKind::Sint);
            let last = self.binary(Bo::Subtract, nl, one_i);
            let z = self.i32_lit(0);
            layer = Some(self.math(Mf::Clamp, &[l, z, last]));
        }
        Ok(self.add(E::ImageLoad {
            image: img,
            coordinate: w,
            array_index: layer,
            sample: None,
            level: Some(level),
        }))
    }

    fn value_const_ivec(&mut self, e: &tir::Expr) -> LResult<H> {
        match &e.kind {
            ExprKind::Const(v) => self.const_value(v, &e.ty),
            _ => Err("texel offset must be constant".into()),
        }
    }
}

fn interp_binding(location: u32, ty: &Type, interp: VaryingInterp) -> naga::Binding {
    let flat = interp.flat || ty.scalar() != Some(Scalar::Float);
    naga::Binding::Location {
        location,
        interpolation: Some(if flat {
            naga::Interpolation::Flat
        } else {
            naga::Interpolation::Perspective
        }),
        sampling: Some(if flat {
            naga::Sampling::First
        } else if interp.centroid {
            naga::Sampling::Centroid
        } else {
            naga::Sampling::Center
        }),
        blend_src: None,
        per_primitive: false,
    }
}

impl VaryingInterp {
    pub fn of(g: &tir::Global) -> Self {
        VaryingInterp {
            flat: g.interp == Some(Interp::Flat),
            centroid: g.centroid,
        }
    }
}

/// Builds the naga module for one stage. `entry` names the entry point.
pub(crate) fn lower(unit: &TypedUnit, layout: &StageLayout, entry: &str) -> LResult<naga::Module> {
    let mut mb = Mb::new(unit, layout);
    let main = unit.main.ok_or("missing main()")?;
    let main_fn = mb.function(main)?;
    entry_point(&mut mb, main_fn, Variant::Main, entry)?;
    if layout.point_params.is_some() {
        entry_point(&mut mb, main_fn, Variant::Point, POINT_ENTRY)?;
    }
    if layout.tf.is_some() {
        entry_point(&mut mb, main_fn, Variant::Tf, TF_ENTRY)?;
    }
    Ok(mb.m)
}

/// Widens a fragment output to four components (missing ones `0, 0, 1`):
/// wgpu rejects targets with more channels than the shader writes.
fn pad_output(fb: &mut Fb, v: H, ty: &Type) -> (H, Type) {
    let n = ty.vector_size();
    let Some(sc) = ty.scalar() else { return (v, ty.clone()) };
    if n == 0 || n == 4 {
        return (v, ty.clone());
    }
    let lit = |k: i32| match sc {
        Scalar::Int => Sv::I(k),
        Scalar::Uint => Sv::U(k as u32),
        _ => Sv::F(k as f32),
    };
    let mut comps: Vec<H> = (0..n as u32).map(|i| if n == 1 { v } else { fb.component(v, i) }).collect();
    for i in n..4 {
        comps.push(fb.lit(lit(if i == 3 { 1 } else { 0 })));
    }
    let t = Type::Vector(sc, 4);
    (fb.compose(&t, comps), t)
}

fn builtin_arg(fb: &mut Fb, args: &mut Vec<naga::FunctionArgument>, bi: naga::BuiltIn, ty: &Type) -> u32 {
    let binding = Some(naga::Binding::BuiltIn(bi));
    if let Some(i) = args.iter().position(|a| a.binding == binding) {
        return i as u32;
    }
    let ty = fb.mb.ty(ty);
    args.push(naga::FunctionArgument { name: None, ty, binding });
    args.len() as u32 - 1
}

fn uniform_global(fb: &mut Fb, name: &str, ty: Handle<naga::Type>, b: ResourceBinding) -> Handle<naga::GlobalVariable> {
    fb.mb.m.global_variables.append(
        naga::GlobalVariable {
            name: Some(name.into()),
            space: naga::AddressSpace::Uniform,
            binding: Some(naga::ResourceBinding {
                group: b.group,
                binding: b.binding,
            }),
            ty,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        SP,
    )
}

fn entry_point(mb: &mut Mb, main_fn: Handle<naga::Function>, variant: Variant, entry: &str) -> LResult<()> {
    let unit = mb.unit;
    let layout = mb.layout;
    let stage = unit.stage;
    let mut fb = Fb::new(mb);
    let mut args = Vec::new();
    let mut ai = 0u32;
    // Inputs.
    let mut input_stores: Vec<(u32, Vec<u32>, u32, Type)> = Vec::new();
    let mut vslots: Vec<(u32, u32, Vec<u32>, Type)> = Vec::new();
    for (g, loc, interp) in &layout.inputs {
        let gty = unit.globals[*g as usize].ty.clone();
        if stage == Stage::Vertex {
            match &gty {
                Type::Matrix(c, r) => {
                    for i in 0..*c as u32 {
                        vslots.push((loc + i, *g, vec![i], Type::Vector(Scalar::Float, *r)));
                    }
                }
                t => vslots.push((*loc, *g, vec![], t.clone())),
            }
        } else {
            for slot in io_slots(&gty) {
                let h = fb.mb.ty(&slot.ty);
                args.push(naga::FunctionArgument {
                    name: Some(unit.globals[*g as usize].name.clone()),
                    ty: h,
                    binding: Some(interp_binding(loc + slot.offset, &slot.ty, *interp)),
                });
                input_stores.push((*g, slot.path.clone(), ai, slot.ty.clone()));
                ai += 1;
            }
        }
    }
    vslots.sort_by_key(|v| v.0);
    let mut i = 0;
    while i < vslots.len() {
        let loc = vslots[i].0;
        let n = vslots[i..].iter().take_while(|v| v.0 == loc).count();
        let group = &vslots[i..i + n];
        let ty = if n == 1 {
            group[0].3.clone()
        } else if group.iter().all(|v| v.3.scalar() == Some(Scalar::Float)) {
            Type::Vector(Scalar::Float, 4)
        } else {
            return Err("aliased attributes must have floating-point types".into());
        };
        let h = fb.mb.ty(&ty);
        args.push(naga::FunctionArgument {
            name: Some(format!("attr{loc}")),
            ty: h,
            binding: Some(naga::Binding::Location {
                location: loc,
                interpolation: None,
                sampling: None,
                blend_src: None,
                per_primitive: false,
            }),
        });
        for (_, g, path, t) in group {
            input_stores.push((*g, path.clone(), ai, if n == 1 { ty.clone() } else { t.clone() }));
        }
        ai += 1;
        i += n;
    }
    let mut builtin_inputs: Vec<(u32, Option<u32>, BuiltinVar)> = Vec::new();
    for (gi, g) in unit.globals.iter().enumerate() {
        let Storage::Builtin(b) = g.storage else { continue };
        if !g.used {
            continue;
        }
        let (bi, ty) = match (b, variant) {
            (BuiltinVar::VertexId, Variant::Point) => (naga::BuiltIn::InstanceIndex, Type::UINT),
            (BuiltinVar::InstanceId, Variant::Point) => {
                builtin_inputs.push((gi as u32, None, b));
                continue;
            }
            (BuiltinVar::VertexId, _) => (naga::BuiltIn::VertexIndex, Type::UINT),
            (BuiltinVar::InstanceId, _) => (naga::BuiltIn::InstanceIndex, Type::UINT),
            (BuiltinVar::FragCoord, _) => (naga::BuiltIn::Position { invariant: false }, Type::Vector(Scalar::Float, 4)),
            (BuiltinVar::FrontFacing, _) => (naga::BuiltIn::FrontFacing, Type::BOOL),
            (BuiltinVar::PointCoord, _) => {
                let Some(loc) = layout.point_coord else { continue };
                let v2 = Type::Vector(Scalar::Float, 2);
                let h = fb.mb.ty(&v2);
                args.push(naga::FunctionArgument {
                    name: Some(g.name.clone()),
                    ty: h,
                    binding: Some(interp_binding(loc, &v2, VaryingInterp { flat: false, centroid: false })),
                });
                builtin_inputs.push((gi as u32, Some(args.len() as u32 - 1), b));
                continue;
            }
            _ => continue,
        };
        let a = builtin_arg(&mut fb, &mut args, bi, &ty);
        builtin_inputs.push((gi as u32, Some(a), b));
    }
    let vertex_index = matches!(variant, Variant::Point | Variant::Tf)
        .then(|| builtin_arg(&mut fb, &mut args, naga::BuiltIn::VertexIndex, &Type::UINT));
    let instance_index =
        (variant == Variant::Tf).then(|| builtin_arg(&mut fb, &mut args, naga::BuiltIn::InstanceIndex, &Type::UINT));
    let _ = ai;
    fb.f.arguments = args;
    for (g, path, a, ty) in input_stores {
        let v = fb.add(E::FunctionArgument(a));
        let arg_ty = fb.f.arguments[a as usize].ty;
        let is_vec4 = matches!(fb.mb.m.types[arg_ty].inner, Ti::Vector { size: VectorSize::Quad, .. });
        let v = match ty.vector_size() {
            4 => v,
            1 if is_vec4 => fb.component(v, 0),
            k if is_vec4 => fb.swizzle(v, &(0..k).collect::<Vec<u8>>()),
            _ => v,
        };
        let gv = fb.mb.private(g);
        let mut ptr = fb.global(gv);
        for p in &path {
            ptr = fb.add(E::AccessIndex { base: ptr, index: *p });
        }
        fb.stmt(S::Store { pointer: ptr, value: v });
    }
    for (g, a, b) in builtin_inputs {
        let v = match a {
            Some(a) => fb.add(E::FunctionArgument(a)),
            None => fb.lit(Sv::I(0)),
        };
        let v = match b {
            BuiltinVar::VertexId | BuiltinVar::InstanceId if a.is_some() => fb.add(E::As {
                expr: v,
                target: naga::Scalar { kind: naga::ScalarKind::Sint, width: 4 },
            }),
            _ => v,
        };
        let gv = fb.mb.private(g);
        let ptr = fb.global(gv);
        fb.stmt(S::Store { pointer: ptr, value: v });
    }
    for g in &unit.init_order {
        if let Some(init) = &unit.globals[*g as usize].init {
            let v = fb.value(init)?;
            let gv = fb.mb.private(*g);
            let ptr = fb.global(gv);
            fb.stmt(S::Store { pointer: ptr, value: v });
        }
    }
    fb.stmt(S::Call {
        function: main_fn,
        arguments: Vec::new(),
        result: None,
    });
    if let (Some(tf), Some(vi), Some(ii)) = (&layout.tf, vertex_index, instance_index) {
        tf_stores(&mut fb, tf, vi, ii);
    }
    // Outputs.
    let mut members = Vec::new();
    let mut values = Vec::new();
    if stage == Stage::Vertex {
        let pos_g = unit
            .globals
            .iter()
            .position(|g| g.storage == Storage::Builtin(BuiltinVar::Position));
        let v4 = Type::Vector(Scalar::Float, 4);
        let pos = match pos_g {
            Some(g) => {
                let gv = fb.mb.private(g as u32);
                let p = fb.global(gv);
                fb.load_ptr(p)
            }
            None => fb.zero(&v4),
        };
        let x = fb.component(pos, 0);
        let y = fb.component(pos, 1);
        let z = fb.component(pos, 2);
        let w = fb.component(pos, 3);
        let ny = fb.add(E::Unary {
            op: naga::UnaryOperator::Negate,
            expr: y,
        });
        let existing = fb.mb.m.overrides.iter().next().map(|(h, _)| h);
        let ov = match existing {
            Some(h) => h,
            None => {
                let f32_ty = fb.mb.ty(&Type::FLOAT);
                let one = fb.mb.m.global_expressions.append(E::Literal(Literal::F32(1.0)), SP);
                fb.mb.m.overrides.append(
                    naga::Override {
                        name: Some(crate::DEPTH_SIGN_CONSTANT.into()),
                        id: None,
                        ty: f32_ty,
                        init: Some(one),
                    },
                    SP,
                )
            }
        };
        let sign = fb.add(E::Override(ov));
        let z = fb.binary(Bo::Multiply, sign, z);
        let zw = fb.binary(Bo::Add, w, z);
        let half = fb.f32(0.5);
        let nz = fb.binary(Bo::Multiply, zw, half);
        let mut fixed = fb.compose(&v4, vec![x, ny, nz, w]);
        let mut corner = None;
        if let (Variant::Point, Some(vi), Some(pb)) = (variant, vertex_index, layout.point_params) {
            let (fixed2, c) = point_expand(&mut fb, unit, pb, vi, [x, y, z, w], sign);
            fixed = fixed2;
            corner = Some(c);
        }
        let invariant = unit.invariant_all || pos_g.is_some_and(|g| unit.globals[g].invariant);
        let t = fb.mb.ty(&v4);
        members.push(naga::StructMember {
            name: Some("position".into()),
            ty: t,
            binding: Some(naga::Binding::BuiltIn(naga::BuiltIn::Position { invariant })),
            offset: 0,
        });
        values.push(fixed);
        if let Some(loc) = layout.point_coord {
            let v2 = Type::Vector(Scalar::Float, 2);
            let pc = match corner {
                Some(c) => c,
                None => fb.zero(&v2),
            };
            let t = fb.mb.ty(&v2);
            members.push(naga::StructMember {
                name: Some("point_coord".into()),
                ty: t,
                binding: Some(interp_binding(loc, &v2, VaryingInterp { flat: false, centroid: false })),
                offset: 0,
            });
            values.push(pc);
        }
        for (g, loc, interp) in &layout.outputs {
            let gty = unit.globals[*g as usize].ty.clone();
            for slot in io_slots(&gty) {
                let gv = fb.mb.private(*g);
                let mut ptr = fb.global(gv);
                for p in &slot.path {
                    ptr = fb.add(E::AccessIndex { base: ptr, index: *p });
                }
                let v = fb.load_ptr(ptr);
                let t = fb.mb.ty(&slot.ty);
                members.push(naga::StructMember {
                    name: Some(format!("{}_{}", unit.globals[*g as usize].name, slot.offset)),
                    ty: t,
                    binding: Some(interp_binding(loc + slot.offset, &slot.ty, *interp)),
                    offset: 0,
                });
                values.push(v);
            }
        }
    } else {
        let dual = !layout.blend_index.is_empty();
        let mut blend: [Option<(H, Type)>; 2] = [None, None];
        for (g, loc, _) in &layout.outputs {
            let gty = unit.globals[*g as usize].ty.clone();
            for slot in io_slots(&gty) {
                if dual && loc + slot.offset != 0 {
                    continue;
                }
                let gv = fb.mb.private(*g);
                let mut ptr = fb.global(gv);
                for p in &slot.path {
                    ptr = fb.add(E::AccessIndex { base: ptr, index: *p });
                }
                let v = fb.load_ptr(ptr);
                let (v, oty) = pad_output(&mut fb, v, &slot.ty);
                if dual {
                    blend[layout.blend_index.contains(g) as usize] = Some((v, oty));
                    continue;
                }
                let t = fb.mb.ty(&oty);
                members.push(naga::StructMember {
                    name: Some(format!("{}_{}", unit.globals[*g as usize].name, slot.offset)),
                    ty: t,
                    binding: Some(naga::Binding::Location {
                        location: loc + slot.offset,
                        interpolation: None,
                        sampling: None,
                        blend_src: None,
                        per_primitive: false,
                    }),
                    offset: 0,
                });
                values.push(v);
            }
        }
        if dual {
            let ty = blend.iter().flatten().next().map(|b| b.1.clone()).unwrap_or(Type::Vector(Scalar::Float, 4));
            for (i, b) in blend.into_iter().enumerate() {
                let v = match b {
                    Some((v, _)) => v,
                    None => fb.zero(&ty),
                };
                let t = fb.mb.ty(&ty);
                members.push(naga::StructMember {
                    name: Some(format!("blend_src{i}")),
                    ty: t,
                    binding: Some(naga::Binding::Location {
                        location: 0,
                        interpolation: None,
                        sampling: None,
                        blend_src: Some(i as u32),
                        per_primitive: false,
                    }),
                    offset: 0,
                });
                values.push(v);
            }
        }
        if let Some(g) = unit
            .globals
            .iter()
            .position(|g| g.storage == Storage::Builtin(BuiltinVar::FragDepth) && g.used)
        {
            let gv = fb.mb.private(g as u32);
            let p = fb.global(gv);
            let v = fb.load_ptr(p);
            let t = fb.mb.ty(&Type::FLOAT);
            members.push(naga::StructMember {
                name: Some("frag_depth".into()),
                ty: t,
                binding: Some(naga::Binding::BuiltIn(naga::BuiltIn::FragDepth)),
                offset: 0,
            });
            values.push(v);
        }
    }
    if !members.is_empty() {
        let mut off = 0;
        let mut max_align = 1;
        for m in &mut members {
            let (size, align) = fb.mb.size_align(m.ty);
            off = round_up(off, align);
            m.offset = off;
            off += size;
            max_align = max_align.max(align);
        }
        let span = round_up(off, max_align);
        let name = if stage == Stage::Vertex { "VertexOutput" } else { "FragmentOutput" };
        let name = if stage == Stage::Vertex && variant == Variant::Point { "PointVertexOutput" } else { name };
        let st = fb.mb.insert_ty(Some(name.into()), Ti::Struct { members, span });
        fb.f.result = Some(naga::FunctionResult { ty: st, binding: None });
        let r = fb.add(E::Compose { ty: st, components: values });
        fb.stmt(S::Return { value: Some(r) });
    }
    fb.f.name = Some(entry.to_string());
    let func = fb.finish();
    mb.m.entry_points.push(naga::EntryPoint {
        name: entry.to_string(),
        stage: match stage {
            Stage::Vertex => naga::ShaderStage::Vertex,
            Stage::Fragment => naga::ShaderStage::Fragment,
        },
        early_depth_test: None,
        workgroup_size: [0, 0, 0],
        workgroup_size_overrides: None,
        function: func,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });
    Ok(())
}

/// Moves a vertex to corner `vertex_index` of its point quad in GL clip
/// space, then applies the usual fix-up. Returns the position and the
/// `gl_PointCoord` of the corner.
fn point_expand(fb: &mut Fb, unit: &TypedUnit, pb: ResourceBinding, vi: u32, p: [H; 4], sign: H) -> (H, H) {
    let [x, y, z, w] = p;
    let v4 = Type::Vector(Scalar::Float, 4);
    let v2 = Type::Vector(Scalar::Float, 2);
    let t = fb.mb.ty(&v4);
    let at = fb.mb.insert_ty(
        None,
        Ti::Array {
            base: t,
            size: naga::ArraySize::Constant(std::num::NonZeroU32::new(2).unwrap()),
            stride: 16,
        },
    );
    let gv = uniform_global(fb, "gl_wgpu_point_params", at, pb);
    let pp = fb.global(gv);
    let p0 = fb.add(E::AccessIndex { base: pp, index: 0 });
    let params = fb.load_ptr(p0);
    let p1 = fb.add(E::AccessIndex { base: pp, index: 1 });
    let remap = fb.load_ptr(p1);
    let lo = fb.component(params, 2);
    let hi = fb.component(params, 3);
    let size = match unit.globals.iter().position(|g| g.storage == Storage::Builtin(BuiltinVar::PointSize)) {
        Some(g) => {
            let gv = fb.mb.private(g as u32);
            let p = fb.global(gv);
            fb.load_ptr(p)
        }
        None => fb.f32(1.0),
    };
    let size = fb.math(Mf::Clamp, &[size, lo, hi]);
    let vi = fb.add(E::FunctionArgument(vi));
    let one_u = fb.lit(Sv::U(1));
    let cxu = fb.binary(Bo::And, vi, one_u);
    let cyu = fb.binary(Bo::ShiftRight, vi, one_u);
    let mut c = [cxu, cyu];
    for v in &mut c {
        let f = fb.add(E::As {
            expr: *v,
            target: naga::Scalar { kind: naga::ScalarKind::Float, width: 4 },
        });
        let two = fb.f32(2.0);
        let one = fb.f32(1.0);
        let f = fb.binary(Bo::Multiply, f, two);
        *v = fb.binary(Bo::Subtract, f, one);
    }
    let sw = fb.binary(Bo::Multiply, size, w);
    let mut q = [x, y];
    for i in 0..2 {
        let s = fb.component(params, i as u32);
        let d = fb.binary(Bo::Multiply, sw, s);
        let d = fb.binary(Bo::Multiply, d, c[i]);
        let e = fb.binary(Bo::Add, q[i], d);
        let sc = fb.component(remap, i as u32);
        let of = fb.component(remap, i as u32 + 2);
        let e = fb.binary(Bo::Multiply, e, sc);
        let ow = fb.binary(Bo::Multiply, w, of);
        q[i] = fb.binary(Bo::Add, e, ow);
    }
    let mut inside = fb.add(E::Literal(Literal::Bool(true)));
    for v in [z] {
        let a = fb.math(Mf::Abs, &[v]);
        let le = fb.binary(Bo::LessEqual, a, w);
        inside = fb.binary(Bo::LogicalAnd, inside, le);
    }
    let zero = fb.f32(0.0);
    let wpos = fb.binary(Bo::Greater, w, zero);
    let inside = fb.binary(Bo::LogicalAnd, inside, wpos);
    let ny = fb.add(E::Unary {
        op: naga::UnaryOperator::Negate,
        expr: q[1],
    });
    let sz = fb.binary(Bo::Multiply, sign, z);
    let zw = fb.binary(Bo::Add, w, sz);
    let half = fb.f32(0.5);
    let nz = fb.binary(Bo::Multiply, zw, half);
    let pos = fb.compose(&v4, vec![q[0], ny, nz, w]);
    let two = fb.f32(2.0);
    let one = fb.f32(1.0);
    let outside = fb.compose(&v4, vec![two, two, two, one]);
    let pos = fb.select(inside, pos, outside);
    let s = fb.binary(Bo::Add, c[0], one);
    let s = fb.binary(Bo::Multiply, s, half);
    let t = fb.binary(Bo::Subtract, one, c[1]);
    let t = fb.binary(Bo::Multiply, t, half);
    let pc = fb.compose(&v2, vec![s, t]);
    (pos, pc)
}

/// Stores the captured varyings of this vertex, after the shader ran.
fn tf_stores(fb: &mut Fb, tf: &TfLayout, vi: u32, ii: u32) {
    let unit = fb.mb.unit;
    let u = fb.mb.ty(&Type::UINT);
    let uv4 = fb.mb.ty(&Type::Vector(Scalar::Uint, 4));
    let pt = fb.mb.insert_ty(
        None,
        Ti::Array {
            base: uv4,
            size: naga::ArraySize::Constant(std::num::NonZeroU32::new(2).unwrap()),
            stride: 16,
        },
    );
    let pg = uniform_global(fb, "gl_wgpu_tf_params", pt, tf.params);
    let rt = fb.mb.insert_ty(
        None,
        Ti::Array {
            base: u,
            size: naga::ArraySize::Dynamic,
            stride: 4,
        },
    );
    let bufs: Vec<_> = tf
        .buffers
        .iter()
        .enumerate()
        .map(|(i, (b, _))| {
            fb.mb.m.global_variables.append(
                naga::GlobalVariable {
                    name: Some(format!("gl_wgpu_tf_buffer{i}")),
                    space: naga::AddressSpace::Storage {
                        access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE,
                    },
                    binding: Some(naga::ResourceBinding {
                        group: b.group,
                        binding: b.binding,
                    }),
                    ty: rt,
                    init: None,
                    memory_decorations: naga::MemoryDecorations::empty(),
                },
                SP,
            )
        })
        .collect();
    let pp = fb.global(pg);
    let p0 = fb.add(E::AccessIndex { base: pp, index: 0 });
    let p0 = fb.load_ptr(p0);
    let p1 = fb.add(E::AccessIndex { base: pp, index: 1 });
    let p1 = fb.load_ptr(p1);
    let first = fb.component(p0, 0);
    let count = fb.component(p0, 1);
    let first_instance = fb.component(p0, 2);
    let limit = fb.component(p0, 3);
    let vi = fb.add(E::FunctionArgument(vi));
    let ii = fb.add(E::FunctionArgument(ii));
    let inst = fb.binary(Bo::Subtract, ii, first_instance);
    let inst = fb.binary(Bo::Multiply, inst, count);
    let rel = fb.binary(Bo::Subtract, vi, first);
    let idx = fb.binary(Bo::Add, inst, rel);
    let ok = fb.binary(Bo::Less, idx, limit);
    let mut starts = Vec::new();
    for (i, (_, stride)) in tf.buffers.iter().enumerate() {
        let base = fb.component(p1, i as u32);
        let s = fb.lit(Sv::U(*stride));
        let o = fb.binary(Bo::Multiply, idx, s);
        starts.push(fb.binary(Bo::Add, base, o));
    }
    fb.begin();
    for c in &tf.captures {
        let mut leaves = Vec::new();
        match c.source {
            Some(g) => {
                let gv = fb.mb.private(g);
                let mut ptr = fb.global(gv);
                for p in &c.path {
                    ptr = fb.add(E::AccessIndex { base: ptr, index: *p });
                }
                tf_leaves(fb, ptr, &c.ty, &mut leaves);
            }
            None => {
                for _ in 0..tf_words(&c.ty) {
                    leaves.push(fb.lit(Sv::U(0)));
                }
            }
        }
        let start = starts[c.buffer as usize];
        for (k, v) in leaves.into_iter().enumerate() {
            let off = fb.lit(Sv::U(c.offset + k as u32));
            let at = fb.binary(Bo::Add, start, off);
            let bp = fb.global(bufs[c.buffer as usize]);
            let ptr = fb.add(E::Access { base: bp, index: at });
            fb.stmt(S::Store { pointer: ptr, value: v });
        }
    }
    let accept = fb.end();
    fb.stmt(S::If {
        condition: ok,
        accept,
        reject: Block::new(),
    });
    let _ = unit;
}

pub(crate) fn tf_words(ty: &Type) -> u32 {
    match ty {
        Type::Array(t, n) => tf_words(t) * n,
        Type::Struct(s) => s.fields.iter().map(|f| tf_words(&f.ty)).sum(),
        t => t.component_count(),
    }
}

fn tf_leaves(fb: &mut Fb, ptr: H, ty: &Type, out: &mut Vec<H>) {
    match ty {
        Type::Array(t, n) => {
            for i in 0..*n {
                let p = fb.add(E::AccessIndex { base: ptr, index: i });
                tf_leaves(fb, p, t, out);
            }
        }
        Type::Struct(s) => {
            for (i, f) in s.fields.iter().enumerate() {
                let p = fb.add(E::AccessIndex { base: ptr, index: i as u32 });
                tf_leaves(fb, p, &f.ty, out);
            }
        }
        Type::Matrix(c, r) => {
            for i in 0..*c as u32 {
                let p = fb.add(E::AccessIndex { base: ptr, index: i });
                tf_leaves(fb, p, &Type::Vector(Scalar::Float, *r), out);
            }
        }
        Type::Vector(sc, n) => {
            for i in 0..*n as u32 {
                let p = fb.add(E::AccessIndex { base: ptr, index: i });
                tf_leaves(fb, p, &Type::Scalar(*sc), out);
            }
        }
        t => {
            let v = fb.load_ptr(ptr);
            let v = if t.scalar() == Some(Scalar::Uint) { v } else { fb.bits(v, naga::ScalarKind::Uint) };
            out.push(v);
        }
    }
}
