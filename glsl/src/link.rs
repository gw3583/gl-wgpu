//! Program linking: interface matching, resource layout and reflection
//! (docs/design.md, shader pipeline step 5), followed by lowering of each stage.

use std::collections::HashMap;

use crate::ast::Interp;
use crate::builtins::BuiltinVar;
use crate::layout::{self, sampler_types, struct_offsets, uniform_leaves};
use crate::lower::{self, StageLayout, VaryingInterp};
use crate::tir::{Storage, TypedUnit};
use crate::types::{Field, Type};
use crate::{
    Attribute, BufferBinding, FragmentOutput, InternalInputs, GlType, LinkOptions, LinkedProgram, ResourceBinding,
    SamplerSlot, Stage, StageMask, TransformFeedbackMode, TransformFeedbackVarying, Uniform,
    UniformBlock, UniformBlockMember, UniformStorage,
};


type LResult<T> = Result<T, String>;

fn gl(ty: &Type) -> GlType {
    ty.gl_type().unwrap_or(GlType::Float)
}

fn elem(ty: &Type) -> (&Type, u32) {
    match ty {
        Type::Array(t, n) => (t, *n),
        t => (t, 1),
    }
}

struct Binder {
    next: u32,
}

impl Binder {
    fn take(&mut self) -> ResourceBinding {
        let b = ResourceBinding {
            group: 0,
            binding: self.next,
        };
        self.next += 1;
        b
    }
}

fn check_versions(vs: &TypedUnit, fs: &TypedUnit) -> LResult<()> {
    if vs.stage != Stage::Vertex || fs.stage != Stage::Fragment {
        return Err("program needs one vertex and one fragment shader".into());
    }
    if vs.version != fs.version {
        return Err("shader versions do not match".into());
    }
    for (u, s) in [(vs, "vertex"), (fs, "fragment")] {
        match u.main {
            Some(m) if u.functions[m as usize].body.is_some() => {}
            _ => return Err(format!("missing main() in {s} shader")),
        }
    }
    Ok(())
}

struct Varying {
    vs: Option<u32>,
    fs: u32,
    location: u32,
    interp: VaryingInterp,
}

fn link_varyings(vs: &TypedUnit, fs: &TypedUnit, max: u32, warnings: &mut String) -> LResult<Vec<Varying>> {
    let es3 = vs.version == crate::ShaderVersion::Es300;
    let mut out = Vec::new();
    let mut next = 0;
    for (fi, f) in fs.globals.iter().enumerate() {
        if f.storage != Storage::Input {
            continue;
        }
        let v = vs
            .globals
            .iter()
            .position(|g| g.storage == Storage::Output && g.name == f.name);
        match v {
            None if f.used => {
                return Err(format!(
                    "varying '{}' is used in the fragment shader but not declared in the vertex shader",
                    f.name
                ));
            }
            None => continue,
            Some(vi) => {
                let g = &vs.globals[vi];
                if !g.ty.same_shape(&f.ty) {
                    return Err(format!("types of varying '{}' differ between shaders", f.name));
                }
                if es3 && (g.interp == Some(Interp::Flat)) != (f.interp == Some(Interp::Flat)) {
                    return Err(format!(
                        "interpolation qualifiers of varying '{}' differ between shaders",
                        f.name
                    ));
                }
                if !es3 && g.invariant != f.invariant && !vs.invariant_all {
                    return Err(format!("invariance of varying '{}' differs between shaders", f.name));
                }
                if !f.used {
                    continue;
                }
                let n = layout::io_slots(&f.ty).len() as u32;
                out.push(Varying {
                    vs: Some(vi as u32),
                    fs: fi as u32,
                    location: next,
                    interp: VaryingInterp::of(f),
                });
                next += n;
            }
        }
    }
    if next > max {
        return Err(format!("too many varyings ({next} locations, at most {max} supported)"));
    }
    let _ = warnings;
    Ok(out)
}

fn link_attributes(vs: &TypedUnit, opts: &LinkOptions) -> LResult<(Vec<Attribute>, Vec<(u32, u32)>)> {
    let max = opts.limits.max_vertex_attribs;
    let alias_ok = vs.version == crate::ShaderVersion::Es100 && !opts.forbid_attribute_aliasing;
    let mut used = vec![false; max as usize];
    let mut assigned: Vec<(u32, Option<u32>)> = Vec::new();
    for (i, g) in vs.globals.iter().enumerate() {
        if g.storage != Storage::Input || !g.used {
            continue;
        }
        let bound = g.location.or_else(|| {
            opts.attrib_bindings
                .iter()
                .rev()
                .find(|(n, _)| *n == g.name)
                .map(|(_, l)| *l)
        });
        assigned.push((i as u32, bound));
    }
    let mut out = Vec::new();
    for (g, loc) in &assigned {
        let Some(loc) = loc else { continue };
        let gl_ = &vs.globals[*g as usize];
        let n = gl_.ty.location_count();
        if loc + n > max {
            return Err(format!("attribute '{}' location {loc} exceeds the maximum", gl_.name));
        }
        for l in *loc..loc + n {
            if used[l as usize] && !alias_ok {
                return Err(format!("attribute '{}' aliases another attribute at location {l}", gl_.name));
            }
            used[l as usize] = true;
        }
        out.push((*g, *loc));
    }
    for (g, loc) in &assigned {
        if loc.is_some() {
            continue;
        }
        let gl_ = &vs.globals[*g as usize];
        let n = gl_.ty.location_count() as usize;
        let start = (0..=used.len().saturating_sub(n)).find(|s| used[*s..*s + n].iter().all(|u| !u));
        let Some(s) = start else {
            return Err("too many vertex attributes".into());
        };
        for u in &mut used[s..s + n] {
            *u = true;
        }
        out.push((*g, s as u32));
    }
    out.sort_by_key(|(g, _)| *g);
    let attrs = out
        .iter()
        .map(|(g, l)| {
            let gl_ = &vs.globals[*g as usize];
            Attribute {
                name: gl_.name.clone(),
                ty: gl(&gl_.ty),
                array_size: 1,
                is_array: false,
                location: *l,
            }
        })
        .collect();
    Ok((attrs, out))
}

/// Active fragment outputs and their (global, location, index) slots.
fn link_fragment_outputs(
    fs: &TypedUnit,
    opts: &LinkOptions,
) -> LResult<(Vec<FragmentOutput>, Vec<(u32, u32, u32)>)> {
    let mut outs = Vec::new();
    let mut slots = Vec::new();
    if fs.version == crate::ShaderVersion::Es100 {
        for (i, g) in fs.globals.iter().enumerate() {
            let (name, index) = match g.storage {
                Storage::Builtin(BuiltinVar::FragColor) => ("gl_FragColor", 0),
                Storage::Builtin(BuiltinVar::FragData) => ("gl_FragData", 0),
                Storage::Builtin(BuiltinVar::SecondaryFragColor) => ("gl_SecondaryFragColorEXT", 1),
                Storage::Builtin(BuiltinVar::SecondaryFragData) => ("gl_SecondaryFragDataEXT", 1),
                _ => continue,
            };
            if !g.used {
                continue;
            }
            let (e, n) = elem(&g.ty);
            outs.push(FragmentOutput {
                name: name.into(),
                ty: gl(e),
                array_size: n,
                is_array: g.ty.is_array(),
                location: 0,
                index,
            });
            slots.push((i as u32, 0, index));
        }
        return Ok((outs, slots));
    }
    let declared: Vec<usize> = fs
        .globals
        .iter()
        .enumerate()
        .filter(|(_, g)| g.storage == Storage::Output)
        .map(|(i, _)| i)
        .collect();
    let max = opts.limits.max_draw_buffers;
    let max_dual = opts.limits.max_dual_source_draw_buffers;
    let mut used = [vec![false; max as usize], vec![false; max as usize]];
    for &i in &declared {
        let g = &fs.globals[i];
        let bound = opts.frag_data_bindings.iter().rev().find(|(n, _, _)| *n == g.name);
        let (loc, index) = match (g.location, bound) {
            (Some(l), _) => (Some(l), g.index.unwrap_or(0)),
            (None, Some((_, l, x))) => (Some(*l), g.index.unwrap_or(*x)),
            (None, None) => (None, g.index.unwrap_or(0)),
        };
        let loc = match loc {
            Some(l) => l,
            None if declared.len() == 1 => 0,
            None => {
                return Err(format!(
                    "fragment output '{}' needs a location when there are several outputs",
                    g.name
                ))
            }
        };
        let (e, n) = elem(&g.ty);
        let limit = if index == 0 { max } else { max_dual };
        if index > 1 || loc + n > limit {
            return Err(format!("fragment output '{}' location exceeds the maximum draw buffers", g.name));
        }
        for l in loc..loc + n {
            if used[index as usize][l as usize] {
                return Err(format!("fragment output '{}' overlaps another output at location {l}", g.name));
            }
            used[index as usize][l as usize] = true;
        }
        outs.push(FragmentOutput {
            name: g.name.clone(),
            ty: gl(e),
            array_size: n,
            is_array: g.ty.is_array(),
            location: loc,
            index,
        });
        slots.push((i as u32, loc, index));
    }
    if used[1].iter().any(|u| *u) {
        if used[0].iter().skip(1).any(|u| *u) {
            return Err("outputs at locations other than 0 cannot be combined with an index 1 output".into());
        }
        let ty = |x: u32| {
            slots.iter().find(|s| s.1 == 0 && s.2 == x).map(|s| {
                let t = elem(&fs.globals[s.0 as usize].ty).0;
                t.scalar()
            })
        };
        if let (Some(a), Some(b)) = (ty(0), ty(1)) {
            if a != b {
                return Err("the index 0 and index 1 outputs at location 0 must have the same basic type".into());
            }
        }
    }
    Ok((outs, slots))
}

struct MergedUniform {
    name: String,
    ty: Type,
    stages: StageMask,
    vs: Option<u32>,
    fs: Option<u32>,
    internal: bool,
}

fn merge_uniforms(vs: &TypedUnit, fs: &TypedUnit) -> LResult<Vec<MergedUniform>> {
    let mut out: Vec<MergedUniform> = Vec::new();
    for (unit, stage) in [(vs, Stage::Vertex), (fs, Stage::Fragment)] {
        for (i, g) in unit.globals.iter().enumerate() {
            if g.storage != Storage::Uniform {
                continue;
            }
            if let Some(m) = out.iter_mut().find(|m| m.name == g.name) {
                let other = &vs.globals[m.vs.unwrap_or(0) as usize];
                if !m.ty.same_shape(&g.ty) {
                    return Err(format!("types of uniform '{}' differ between shaders", g.name));
                }
                if other.precision.is_some() && g.precision.is_some() && other.precision != g.precision {
                    return Err(format!("precisions of uniform '{}' differ between shaders", g.name));
                }
                if g.used {
                    m.stages = m.stages.union(stage.into());
                }
                m.fs = Some(i as u32);
                continue;
            }
            out.push(MergedUniform {
                name: g.name.clone(),
                ty: g.ty.clone(),
                stages: if g.used { stage.into() } else { StageMask::NONE },
                vs: (stage == Stage::Vertex).then_some(i as u32),
                fs: (stage == Stage::Fragment).then_some(i as u32),
                internal: false,
            });
        }
    }
    let depth_range = |u: &TypedUnit| {
        u.globals
            .iter()
            .position(|g| g.storage == Storage::Builtin(BuiltinVar::DepthRange) && g.used)
            .map(|g| g as u32)
    };
    let (dv, df) = (depth_range(vs), depth_range(fs));
    if dv.is_some() || df.is_some() {
        out.push(MergedUniform {
            name: "gl_DepthRange".into(),
            ty: crate::builtins::depth_range_type(),
            stages: StageMask::NONE
                .union(if dv.is_some() { StageMask::VERTEX } else { StageMask::NONE })
                .union(if df.is_some() { StageMask::FRAGMENT } else { StageMask::NONE }),
            vs: dv,
            fs: df,
            internal: true,
        });
    }
    for (unit, other) in [(vs, fs), (fs, vs)] {
        for g in unit.globals.iter().filter(|g| g.storage == Storage::Uniform) {
            for b in &other.blocks {
                if b.instance.is_none() && b.members.iter().any(|m| m.name == g.name) {
                    return Err(format!("uniform '{}' conflicts with a uniform block member", g.name));
                }
            }
        }
    }
    out.retain(|m| m.stages != StageMask::NONE);
    Ok(out)
}

struct MergedBlock {
    name: String,
    vs: Option<u32>,
    fs: Option<u32>,
    stages: StageMask,
}

fn merge_blocks(vs: &TypedUnit, fs: &TypedUnit) -> LResult<Vec<MergedBlock>> {
    let mut out: Vec<MergedBlock> = Vec::new();
    for (unit, stage) in [(vs, Stage::Vertex), (fs, Stage::Fragment)] {
        for (i, b) in unit.blocks.iter().enumerate() {
            if let Some(m) = out.iter_mut().find(|m| m.name == b.name) {
                let a = &vs.blocks[m.vs.unwrap_or(0) as usize];
                let same = a.array_size == b.array_size
                    && a.layout == b.layout
                    && a.members.len() == b.members.len()
                    && a.members.iter().zip(&b.members).all(|(x, y)| {
                        x.name == y.name
                            && x.ty.same_shape(&y.ty)
                            && x.row_major == y.row_major
                            && (x.precision.is_none() || y.precision.is_none() || x.precision == y.precision)
                    });
                if !same {
                    return Err(format!("definitions of uniform block '{}' differ between shaders", b.name));
                }
                if a.instance.is_some() != b.instance.is_some() {
                    return Err(format!("instance names of uniform block '{}' differ between shaders", b.name));
                }
                m.fs = Some(i as u32);
                m.stages = m.stages.union(stage.into());
                continue;
            }
            out.push(MergedBlock {
                name: b.name.clone(),
                vs: (stage == Stage::Vertex).then_some(i as u32),
                fs: (stage == Stage::Fragment).then_some(i as u32),
                stages: stage.into(),
            });
        }
    }
    Ok(out)
}

/// Whether a stage samples an integer texture with a filtering-style call.
fn samples_integer_textures(u: &TypedUnit) -> bool {
    let mut found = false;
    for f in &u.functions {
        for st in f.body.iter().flatten() {
            crate::sema::visit_stmt_exprs(st, &mut |e| {
                if let crate::tir::ExprKind::Builtin(crate::builtins::BuiltinFn::Texture(op), args) = &e.kind {
                    if let Some(Type::Sampler(t)) = args.first().map(|a| &a.ty) {
                        found |= !op.fetch && !op.size && lower::is_integer_sampler(*t);
                    }
                }
            });
        }
    }
    found
}

fn tf_resolve(vs: &TypedUnit, name: &str) -> LResult<(Option<u32>, Vec<u32>, Type)> {
    let bad = || format!("transform feedback varying '{name}' is not a vertex shader output");
    let end = name.find(['[', '.']).unwrap_or(name.len());
    let (base, mut rest) = name.split_at(end);
    let builtin = match base {
        "gl_Position" => Some((BuiltinVar::Position, Type::Vector(crate::types::Scalar::Float, 4))),
        "gl_PointSize" => Some((BuiltinVar::PointSize, Type::FLOAT)),
        _ => None,
    };
    let (source, mut ty) = match builtin {
        Some((b, t)) => (vs.globals.iter().position(|g| g.storage == Storage::Builtin(b)).map(|g| g as u32), t),
        None => {
            let g = vs
                .globals
                .iter()
                .position(|g| g.storage == Storage::Output && g.name == base)
                .ok_or_else(bad)?;
            (Some(g as u32), vs.globals[g].ty.clone())
        }
    };
    let mut path = Vec::new();
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix('[') {
            let close = r.find(']').ok_or_else(bad)?;
            let k: u32 = r[..close].parse().map_err(|_| bad())?;
            let Type::Array(t, n) = &ty else { return Err(bad()) };
            if k >= *n {
                return Err(format!("transform feedback varying '{name}' is not a valid array element"));
            }
            path.push(k);
            ty = (**t).clone();
            rest = &r[close + 1..];
        } else if let Some(r) = rest.strip_prefix('.') {
            let end = r.find(['[', '.']).unwrap_or(r.len());
            let Type::Struct(st) = &ty else { return Err(bad()) };
            let i = st.fields.iter().position(|f| f.name == r[..end]).ok_or_else(bad)?;
            path.push(i as u32);
            ty = st.fields[i].ty.clone();
            rest = &r[end..];
        } else {
            return Err(bad());
        }
    }
    if ty.contains_struct() {
        return Err(format!("transform feedback varying '{name}' is a structure"));
    }
    Ok((source, path, ty))
}

fn transform_feedback(
    vs: &TypedUnit,
    opts: &LinkOptions,
) -> LResult<(Vec<TransformFeedbackVarying>, Vec<lower::TfCapture>, Vec<u32>)> {
    let Some(spec) = opts.transform_feedback else {
        return Ok(Default::default());
    };
    let mut out = Vec::new();
    let mut captures = Vec::new();
    let mut strides = Vec::new();
    let mut total = 0;
    let separate = spec.mode == TransformFeedbackMode::Separate;
    for (i, name) in spec.varyings.iter().enumerate() {
        if spec.varyings[..i].contains(name) {
            return Err(format!("transform feedback varying '{name}' specified more than once"));
        }
        let (source, path, ty) = tf_resolve(vs, name)?;
        let (e, n) = elem(&ty);
        let comps = lower::tf_words(&ty);
        if separate && comps > opts.limits.max_transform_feedback_separate_components {
            return Err(format!("transform feedback varying '{name}' has too many components"));
        }
        captures.push(lower::TfCapture {
            source,
            path,
            ty: ty.clone(),
            buffer: if separate { i as u32 } else { 0 },
            offset: if separate { 0 } else { total },
        });
        if separate {
            strides.push(comps);
        }
        total += comps;
        out.push(TransformFeedbackVarying {
            name: name.clone(),
            ty: gl(e),
            array_size: n,
            is_array: ty.is_array(),
        });
    }
    if !separate && !out.is_empty() {
        strides.push(total);
    }
    match spec.mode {
        TransformFeedbackMode::Interleaved if total > opts.limits.max_transform_feedback_interleaved_components => {
            return Err("too many transform feedback components".into());
        }
        TransformFeedbackMode::Separate if out.len() as u32 > opts.limits.max_transform_feedback_separate_attribs => {
            return Err("too many separate transform feedback varyings".into());
        }
        _ => {}
    }
    Ok((out, captures, strides))
}

pub(crate) fn link(vs: &TypedUnit, fs: &TypedUnit, opts: &LinkOptions) -> LResult<(LinkedProgram, String)> {
    check_versions(vs, fs)?;
    let mut warnings = String::new();
    let uses_point_coord = fs
        .globals
        .iter()
        .any(|g| g.storage == Storage::Builtin(BuiltinVar::PointCoord) && g.used);
    let max_varyings = opts.limits.max_varying_vectors.saturating_sub(uses_point_coord as u32);
    let varyings = link_varyings(vs, fs, max_varyings, &mut warnings)?;
    let (attributes, attr_slots) = link_attributes(vs, opts)?;
    let (fragment_outputs, out_slots) = link_fragment_outputs(fs, opts)?;
    let (transform_feedback_varyings, tf_captures, tf_strides) = transform_feedback(vs, opts)?;
    let uniforms_m = merge_uniforms(vs, fs)?;
    let blocks_m = merge_blocks(vs, fs)?;

    let mut vl = StageLayout::default();
    let mut fl = StageLayout::default();
    for (g, l) in &attr_slots {
        vl.inputs.push((*g, *l, VaryingInterp { flat: false, centroid: false }));
    }
    for v in &varyings {
        if let Some(vi) = v.vs {
            vl.outputs.push((vi, v.location, v.interp));
        }
        fl.inputs.push((v.fs, v.location, v.interp));
    }
    if uses_point_coord {
        let loc = varyings.iter().map(|v| v.location + layout::io_slots(&fs.globals[v.fs as usize].ty).len() as u32).max().unwrap_or(0);
        vl.point_coord = Some(loc);
        fl.point_coord = Some(loc);
    }
    for (g, l, x) in &out_slots {
        fl.outputs.push((*g, *l, VaryingInterp { flat: false, centroid: false }));
        if *x == 1 {
            fl.blend_index.insert(*g);
        }
    }

    let mut binder = Binder { next: 0 };
    let int_params = samples_integer_textures(vs) || samples_integer_textures(fs);
    let has_int_samplers = int_params
        && uniforms_m.iter().any(|u| {
            let mut t = Vec::new();
            sampler_types(&u.ty, &mut t);
            t.iter().any(|t| lower::is_integer_sampler(*t))
        });
    let has_default = has_int_samplers || uniforms_m.iter().any(|u| layout::std140(&u.ty, false).0 > 0);
    let default_binding = has_default.then(|| binder.take());

    let mut uniform_blocks = Vec::new();
    let (mut vcount, mut fcount) = (0, 0);
    for b in &blocks_m {
        let (unit, bi) = match (b.vs, b.fs) {
            (Some(i), _) => (vs, i),
            (None, Some(i)) => (fs, i),
            _ => continue,
        };
        let blk = &unit.blocks[bi as usize];
        let n = blk.array_size.unwrap_or(1);
        if b.stages.contains(Stage::Vertex) {
            vcount += n;
        }
        if b.stages.contains(Stage::Fragment) {
            fcount += n;
        }
        let mut members = Vec::new();
        let fields: Vec<Field> = blk
            .members
            .iter()
            .map(|m| Field {
                name: m.name.clone(),
                ty: m.ty.clone(),
                precision: m.precision,
            })
            .collect();
        let mut off = 0u32;
        for (m, f) in blk.members.iter().zip(&fields) {
            let (s, a) = layout::std140(&f.ty, m.row_major);
            let o = off.div_ceil(a.max(1)) * a.max(1);
            off = o + s;
            let prefix = if blk.instance.is_some() {
                format!("{}.{}", blk.name, m.name)
            } else {
                m.name.clone()
            };
            for leaf in uniform_leaves(&prefix, &m.ty, o, m.row_major) {
                members.push(UniformBlockMember {
                    name: leaf.name,
                    ty: gl(&leaf.ty),
                    array_size: leaf.array_size,
                    is_array: leaf.is_array,
                    offset: leaf.offset,
                    array_stride: leaf.array_stride,
                    matrix_stride: leaf.matrix_stride,
                    row_major: leaf.row_major,
                });
            }
        }
        let data_size = off.div_ceil(16) * 16;
        if data_size > opts.limits.max_uniform_block_size {
            return Err(format!("uniform block '{}' exceeds the maximum block size", blk.name));
        }
        let mut bindings = Vec::new();
        for i in 0..n {
            let binding = binder.take();
            bindings.push(binding);
            uniform_blocks.push(UniformBlock {
                name: if blk.array_size.is_some() { format!("{}[{i}]", blk.name) } else { blk.name.clone() },
                data_size: data_size.max(16),
                members: members.clone(),
                binding,
                stages: b.stages,
            });
        }
        if let Some(i) = b.vs {
            vl.block_bindings.insert(i, bindings.clone());
        }
        if let Some(i) = b.fs {
            fl.block_bindings.insert(i, bindings);
        }
    }
    if vcount > opts.limits.max_vertex_uniform_blocks {
        return Err("too many uniform blocks in the vertex shader".into());
    }
    if fcount > opts.limits.max_fragment_uniform_blocks {
        return Err("too many uniform blocks in the fragment shader".into());
    }
    if vcount + fcount > opts.limits.max_combined_uniform_blocks {
        return Err("too many uniform blocks".into());
    }

    let mut members: Vec<(String, Type)> = Vec::new();
    let mut uniforms = Vec::new();
    let mut location = 0;
    let fields: Vec<Field> = uniforms_m
        .iter()
        .filter(|u| layout::std140(&u.ty, false).0 > 0)
        .map(|u| Field {
            name: u.name.clone(),
            ty: u.ty.clone(),
            precision: None,
        })
        .collect();
    let offsets = struct_offsets(&fields, false);
    let mut default_size = 0;
    let mut internal = InternalInputs::default();
    let mut int_leaves = Vec::new();
    for u in &uniforms_m {
        let in_block = layout::std140(&u.ty, false).0 > 0;
        let base = if in_block {
            let mi = members.len() as u32;
            let off = offsets[mi as usize].unwrap_or(0);
            default_size = default_size.max(off + layout::std140(&u.ty, false).0);
            members.push((u.name.clone(), u.ty.clone()));
            if let Some(g) = u.vs {
                vl.uniform_member.insert(g, mi);
            }
            if let Some(g) = u.fs {
                fl.uniform_member.insert(g, mi);
            }
            off
        } else {
            0
        };
        if u.internal {
            internal.depth_range = Some(base);
            continue;
        }
        let mut stypes = Vec::new();
        sampler_types(&u.ty, &mut stypes);
        let slots: Vec<SamplerSlot> = stypes
            .iter()
            .map(|_| SamplerSlot {
                texture: binder.take(),
                sampler: binder.take(),
            })
            .collect();
        if int_params {
            for (k, t) in stypes.iter().enumerate() {
                if lower::is_integer_sampler(*t) {
                    int_leaves.push((u.vs, u.fs, k as u32, slots[k].texture));
                }
            }
        }
        if !slots.is_empty() {
            if let Some(g) = u.vs {
                vl.sampler_slots.insert(g, slots.clone());
            }
            if let Some(g) = u.fs {
                fl.sampler_slots.insert(g, slots.clone());
            }
        }
        for leaf in uniform_leaves(&u.name, &u.ty, base, false) {
            let storage = if leaf.ty.is_sampler() {
                let s = leaf.sampler_index as usize;
                UniformStorage::Sampler {
                    slots: slots[s..s + leaf.array_size as usize].to_vec(),
                }
            } else {
                UniformStorage::DefaultBlock {
                    offset: leaf.offset,
                    array_stride: leaf.array_stride,
                    matrix_stride: leaf.matrix_stride,
                }
            };
            uniforms.push(Uniform {
                name: leaf.name,
                ty: gl(&leaf.ty),
                array_size: leaf.array_size,
                is_array: leaf.is_array,
                location,
                storage,
                stages: u.stages,
            });
            location += leaf.array_size;
        }
    }
    for (v, f, leaf, texture) in int_leaves {
        let off = default_size.div_ceil(16) * 16;
        default_size = off + 16;
        let mi = members.len() as u32;
        members.push((format!("gl_wgpu_isampler{mi}"), Type::Vector(crate::types::Scalar::Uint, 4)));
        if let Some(g) = v {
            vl.int_params.insert((g, leaf), mi);
        }
        if let Some(g) = f {
            fl.int_params.insert((g, leaf), mi);
        }
        internal.integer_samplers.push(crate::IntegerSamplerParams { texture, offset: off });
    }
    let default_block = default_binding.map(|binding| BufferBinding {
        binding,
        size: default_size.div_ceil(16).max(1) * 16,
        stages: uniforms_m
            .iter()
            .filter(|u| layout::std140(&u.ty, false).0 > 0 || (has_int_samplers && u.ty.contains_sampler()))
            .fold(StageMask::NONE, |a, u| a.union(u.stages)),
    });
    if let Some(b) = default_binding {
        vl.default_block = Some((b, members.clone()));
        fl.default_block = Some((b, members));
    }

    let has_flat_varyings = varyings.iter().any(|v| {
        v.interp.flat || fs.globals[v.fs as usize].ty.scalar().is_some_and(|s| s != crate::types::Scalar::Float)
    });
    let point_params = binder.take();
    vl.point_params = Some(point_params);
    let tf_variant = (!tf_captures.is_empty()).then(|| {
        let params = binder.take();
        let buffers: Vec<_> = tf_strides.iter().map(|s| (binder.take(), *s)).collect();
        let v = crate::TfVariant {
            vertex_entry: lower::TF_ENTRY.into(),
            buffers: buffers
                .iter()
                .map(|(b, s)| crate::TfBuffer { binding: *b, stride: s * 4 })
                .collect(),
            params,
        };
        vl.tf = Some(lower::TfLayout {
            params,
            buffers,
            captures: tf_captures,
        });
        v
    });
    let writes_point_size = vs
        .globals
        .iter()
        .any(|g| g.storage == Storage::Builtin(BuiltinVar::PointSize) && g.used);

    let vertex = lower::lower(vs, &vl, "vs_main").map_err(|e| format!("vertex shader: {e}"))?;
    let fragment = lower::lower(fs, &fl, "fs_main").map_err(|e| format!("fragment shader: {e}"))?;

    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default() | naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
    );
    for (m, s) in [(&vertex, "vertex"), (&fragment, "fragment")] {
        if let Err(e) = v.validate(m) {
            let mut msg = format!("internal error: generated {s} module is invalid: {e}");
            let mut src: Option<&dyn std::error::Error> = std::error::Error::source(e.as_inner());
            while let Some(s) = src {
                msg.push_str(&format!(": {s}"));
                src = s.source();
            }
            return Err(msg);
        }
    }

    let _ = HashMap::<u32, u32>::new();
    Ok((
        LinkedProgram {
            vertex,
            fragment,
            vertex_entry: "vs_main".into(),
            fragment_entry: "fs_main".into(),
            attributes,
            uniforms,
            uniform_blocks,
            default_block,
            fragment_outputs,
            transform_feedback_varyings,
            writes_point_size,
            internal,
            has_flat_varyings,
            point: Some(crate::PointVariant {
                vertex_entry: lower::POINT_ENTRY.into(),
                params: point_params,
                point_coord_location: fl.point_coord,
            }),
            transform_feedback: tf_variant,
            info_log: String::new(),
        },
        warnings,
    ))
}
