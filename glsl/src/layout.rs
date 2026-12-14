//! Buffer layout (std140) and interface flattening shared by the linker and
//! lowering, so offsets in the reflection match the generated naga types.

use crate::types::{Scalar, Type};
use crate::GlType;

fn round_up(x: u32, a: u32) -> u32 {
    x.div_ceil(a) * a
}

/// std140 `(size, alignment)` of a type. Samplers take no space. Matrices
/// are arrays of 16-byte-aligned columns (rows when `row_major`).
pub fn std140(ty: &Type, row_major: bool) -> (u32, u32) {
    match ty {
        Type::Scalar(_) => (4, 4),
        Type::Vector(_, 2) => (8, 8),
        Type::Vector(_, 3) => (12, 16),
        Type::Vector(_, _) => (16, 16),
        Type::Matrix(c, r) => {
            let n = if row_major { *r } else { *c };
            (n as u32 * 16, 16)
        }
        Type::Array(t, n) => {
            let (s, _) = std140(t, row_major);
            (array_stride(t, row_major) * n.max(&1), if s == 0 { 1 } else { 16 })
        }
        Type::Struct(s) => {
            let mut off = 0;
            let mut align = 1;
            for f in &s.fields {
                let (fs, fa) = std140(&f.ty, row_major);
                if fs == 0 {
                    continue;
                }
                off = round_up(off, fa) + fs;
                align = align.max(fa);
            }
            if off == 0 {
                return (0, 1);
            }
            let align = round_up(align, 16);
            (round_up(off, align), align)
        }
        Type::Sampler(_) | Type::Void => (0, 1),
    }
}

pub fn array_stride(elem: &Type, row_major: bool) -> u32 {
    let (s, _) = std140(elem, row_major);
    round_up(s, 16)
}

/// Offsets of struct fields; `None` for fields that take no space.
pub fn struct_offsets(fields: &[crate::types::Field], row_major: bool) -> Vec<Option<u32>> {
    let mut off = 0;
    let mut out = Vec::new();
    for f in fields {
        let (fs, fa) = std140(&f.ty, row_major);
        if fs == 0 {
            out.push(None);
            continue;
        }
        let o = round_up(off, fa);
        out.push(Some(o));
        off = o + fs;
    }
    out
}

/// One basic-typed (or sampler) leaf of a uniform, named as GL reports it.
#[derive(Clone, Debug)]
pub struct UniformLeaf {
    pub name: String,
    pub ty: Type,
    /// 1 for non-arrays.
    pub array_size: u32,
    pub is_array: bool,
    pub offset: u32,
    pub array_stride: u32,
    pub matrix_stride: u32,
    pub row_major: bool,
    /// Index of the first sampler leaf (canonical order) for sampler types.
    pub sampler_index: u32,
}

/// Number of sampler leaves (array elements counted) in a type.
pub fn sampler_count(ty: &Type) -> u32 {
    match ty {
        Type::Sampler(_) => 1,
        Type::Array(t, n) => sampler_count(t) * n,
        Type::Struct(s) => s.fields.iter().map(|f| sampler_count(&f.ty)).sum(),
        _ => 0,
    }
}

/// Flattens a uniform (or block member) into GL leaves: struct members and
/// struct array elements are expanded, arrays of basic types are one leaf.
pub fn uniform_leaves(name: &str, ty: &Type, base: u32, row_major: bool) -> Vec<UniformLeaf> {
    let mut out = Vec::new();
    let mut sampler = 0;
    leaves_rec(name, ty, base, row_major, &mut sampler, &mut out);
    out
}

fn leaves_rec(
    name: &str,
    ty: &Type,
    base: u32,
    row_major: bool,
    sampler: &mut u32,
    out: &mut Vec<UniformLeaf>,
) {
    match ty {
        Type::Struct(s) => {
            let offs = struct_offsets(&s.fields, row_major);
            for (f, o) in s.fields.iter().zip(offs) {
                leaves_rec(
                    &format!("{name}.{}", f.name),
                    &f.ty,
                    base + o.unwrap_or(0),
                    row_major,
                    sampler,
                    out,
                );
            }
        }
        Type::Array(t, n) if t.is_struct() => {
            let stride = array_stride(t, row_major);
            for i in 0..*n {
                leaves_rec(&format!("{name}[{i}]"), t, base + i * stride, row_major, sampler, out);
            }
        }
        Type::Array(t, n) => {
            let start = *sampler;
            *sampler += sampler_count(ty);
            out.push(UniformLeaf {
                name: format!("{name}[0]"),
                ty: (**t).clone(),
                array_size: *n,
                is_array: true,
                offset: base,
                array_stride: array_stride(t, row_major),
                matrix_stride: if t.is_matrix() { 16 } else { 0 },
                row_major: row_major && t.is_matrix(),
                sampler_index: start,
            });
        }
        t => {
            let start = *sampler;
            *sampler += sampler_count(t);
            out.push(UniformLeaf {
                name: name.to_string(),
                ty: t.clone(),
                array_size: 1,
                is_array: false,
                offset: base,
                array_stride: 0,
                matrix_stride: if t.is_matrix() { 16 } else { 0 },
                row_major: row_major && t.is_matrix(),
                sampler_index: start,
            });
        }
    }
}

/// Canonical index of the sampler leaf reached by a constant access path of
/// field and element indices.
pub fn sampler_leaf(ty: &Type, path: &[u32]) -> Option<u32> {
    match (ty, path.split_first()) {
        (Type::Sampler(_), None) => Some(0),
        (Type::Array(t, n), Some((i, rest))) => {
            if i >= n {
                return None;
            }
            Some(i * sampler_count(t) + sampler_leaf(t, rest)?)
        }
        (Type::Struct(s), Some((i, rest))) => {
            let f = s.fields.get(*i as usize)?;
            let before: u32 = s.fields[..*i as usize].iter().map(|f| sampler_count(&f.ty)).sum();
            Some(before + sampler_leaf(&f.ty, rest)?)
        }
        _ => None,
    }
}

/// Sampler types of every sampler leaf in canonical order.
pub fn sampler_types(ty: &Type, out: &mut Vec<GlType>) {
    match ty {
        Type::Sampler(s) => out.push(*s),
        Type::Array(t, n) => {
            for _ in 0..*n {
                sampler_types(t, out);
            }
        }
        Type::Struct(s) => {
            for f in &s.fields {
                sampler_types(&f.ty, out);
            }
        }
        _ => {}
    }
}

/// One scalar or vector slot of a shader input or output, reached from the
/// variable by a path of element/field indices.
#[derive(Clone, Debug)]
pub struct IoSlot {
    pub path: Vec<u32>,
    pub ty: Type,
    /// Offset from the variable's base location.
    pub offset: u32,
}

pub fn io_slots(ty: &Type) -> Vec<IoSlot> {
    let mut out = Vec::new();
    io_rec(ty, &mut Vec::new(), &mut 0, &mut out);
    out
}

fn io_rec(ty: &Type, path: &mut Vec<u32>, loc: &mut u32, out: &mut Vec<IoSlot>) {
    match ty {
        Type::Matrix(c, r) => {
            for i in 0..*c as u32 {
                path.push(i);
                out.push(IoSlot {
                    path: path.clone(),
                    ty: Type::Vector(Scalar::Float, *r),
                    offset: *loc,
                });
                *loc += 1;
                path.pop();
            }
        }
        Type::Array(t, n) => {
            for i in 0..*n {
                path.push(i);
                io_rec(t, path, loc, out);
                path.pop();
            }
        }
        Type::Struct(s) => {
            for (i, f) in s.fields.iter().enumerate() {
                path.push(i as u32);
                io_rec(&f.ty, path, loc, out);
                path.pop();
            }
        }
        t => {
            out.push(IoSlot {
                path: path.clone(),
                ty: t.clone(),
                offset: *loc,
            });
            *loc += 1;
        }
    }
}

/// Constant access path of the sampler leaf with canonical index `k`.
pub fn sampler_leaf_path(ty: &Type, mut k: u32) -> Option<Vec<u32>> {
    match ty {
        Type::Sampler(_) if k == 0 => Some(Vec::new()),
        Type::Array(t, n) => {
            let c = sampler_count(t);
            if c == 0 || k / c >= *n {
                return None;
            }
            let mut p = vec![k / c];
            p.extend(sampler_leaf_path(t, k % c)?);
            Some(p)
        }
        Type::Struct(s) => {
            for (i, f) in s.fields.iter().enumerate() {
                let c = sampler_count(&f.ty);
                if k < c {
                    let mut p = vec![i as u32];
                    p.extend(sampler_leaf_path(&f.ty, k)?);
                    return Some(p);
                }
                k -= c;
            }
            None
        }
        _ => None,
    }
}

/// Whether a type has any non-sampler data.
pub fn has_data(ty: &Type) -> bool {
    std140(ty, false).0 > 0
}
