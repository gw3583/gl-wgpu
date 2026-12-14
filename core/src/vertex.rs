use crate::gl;
use crate::store::Key;
use crate::{Context, GlError};

#[derive(Clone, Copy, Debug)]
pub(crate) struct VertexAttrib {
    pub enabled: bool,
    pub size: u32,
    pub ty: u32,
    pub normalized: bool,
    /// Set by `glVertexAttribIPointer`: values reach the shader unconverted.
    pub integer: bool,
    pub divisor: u32,
    /// The stride given to GL (0 means tightly packed).
    pub stride: u32,
    pub pointer: usize,
    pub buffer: Option<Key>,
}

impl Default for VertexAttrib {
    fn default() -> Self {
        VertexAttrib {
            enabled: false,
            size: 4,
            ty: gl::FLOAT,
            normalized: false,
            integer: false,
            divisor: 0,
            stride: 0,
            pointer: 0,
            buffer: None,
        }
    }
}

/// A vertex array object: attribute arrays and the element array binding.
/// The bound one lives in `Context::vao`; others wait in the store.
#[derive(Clone, Debug, Default)]
pub(crate) struct VertexArray {
    pub attribs: Vec<VertexAttrib>,
    pub element_buffer: Option<Key>,
}

/// The current value of a generic attribute, as set by `glVertexAttrib*`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum CurrentAttrib {
    Float([f32; 4]),
    Int([i32; 4]),
    Uint([u32; 4]),
}

impl CurrentAttrib {
    pub fn as_f64(&self) -> [f64; 4] {
        match *self {
            CurrentAttrib::Float(v) => v.map(|x| x as f64),
            CurrentAttrib::Int(v) => v.map(|x| x as f64),
            CurrentAttrib::Uint(v) => v.map(|x| x as f64),
        }
    }
}

pub(crate) fn is_packed(ty: u32) -> bool {
    matches!(ty, gl::INT_2_10_10_10_REV | gl::UNSIGNED_INT_2_10_10_10_REV)
}

pub(crate) fn type_size(ty: u32) -> Option<u32> {
    Some(match ty {
        gl::BYTE | gl::UNSIGNED_BYTE => 1,
        gl::SHORT | gl::UNSIGNED_SHORT | gl::HALF_FLOAT => 2,
        gl::FLOAT | gl::FIXED | gl::INT | gl::UNSIGNED_INT => 4,
        gl::INT_2_10_10_10_REV | gl::UNSIGNED_INT_2_10_10_10_REV => 4,
        _ => return None,
    })
}

impl VertexAttrib {
    pub fn element_size(&self) -> u32 {
        if is_packed(self.ty) {
            4
        } else {
            self.size * type_size(self.ty).unwrap_or(4)
        }
    }

    pub fn effective_stride(&self) -> u32 {
        if self.stride == 0 {
            self.element_size()
        } else {
            self.stride
        }
    }
}

impl Context {
    fn attrib_index(&mut self, index: u32) -> Option<usize> {
        if index >= self.caps.max_vertex_attribs {
            self.record_error(GlError::InvalidValue);
            return None;
        }
        Some(index as usize)
    }

    pub fn enable_vertex_attrib_array(&mut self, index: u32) {
        if let Some(i) = self.attrib_index(index) {
            self.vao.attribs[i].enabled = true;
        }
    }

    pub fn disable_vertex_attrib_array(&mut self, index: u32) {
        if let Some(i) = self.attrib_index(index) {
            self.vao.attribs[i].enabled = false;
        }
    }

    pub fn vertex_attrib_pointer(&mut self, index: u32, size: i32, ty: u32, normalized: bool, stride: i32, pointer: usize) {
        let es3_type = matches!(
            ty,
            gl::HALF_FLOAT | gl::INT | gl::UNSIGNED_INT | gl::INT_2_10_10_10_REV | gl::UNSIGNED_INT_2_10_10_10_REV
        );
        if type_size(ty).is_none() || (es3_type && !self.es3) {
            return self.record_error(GlError::InvalidEnum);
        }
        self.set_attrib_pointer(index, size, ty, normalized, false, stride, pointer)
    }

    pub(crate) fn vertex_attrib_i_pointer_impl(&mut self, index: u32, size: i32, ty: u32, stride: i32, pointer: usize) {
        if !matches!(
            ty,
            gl::BYTE | gl::UNSIGNED_BYTE | gl::SHORT | gl::UNSIGNED_SHORT | gl::INT | gl::UNSIGNED_INT
        ) {
            return self.record_error(GlError::InvalidEnum);
        }
        self.set_attrib_pointer(index, size, ty, false, true, stride, pointer)
    }

    #[allow(clippy::too_many_arguments)]
    fn set_attrib_pointer(
        &mut self,
        index: u32,
        size: i32,
        ty: u32,
        normalized: bool,
        integer: bool,
        stride: i32,
        pointer: usize,
    ) {
        let Some(i) = self.attrib_index(index) else { return };
        if !(1..=4).contains(&size) || stride < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        if is_packed(ty) && size != 4 {
            return self.record_error(GlError::InvalidOperation);
        }
        let buffer = self.bindings.array_buffer;
        if buffer.is_none() && pointer != 0 && self.bound_vao.is_some() {
            return self.record_error(GlError::InvalidOperation);
        }
        if let Some(k) = buffer {
            self.buffers.add_ref(k);
        }
        if let Some(old) = self.vao.attribs[i].buffer {
            self.buffers.release(old);
        }
        let a = &mut self.vao.attribs[i];
        a.size = size as u32;
        a.ty = ty;
        a.normalized = normalized;
        a.integer = integer;
        a.stride = stride as u32;
        a.pointer = pointer;
        a.buffer = buffer;
    }

    pub(crate) fn set_current_attrib(&mut self, index: u32, v: CurrentAttrib) {
        if let Some(i) = self.attrib_index(index) {
            self.current_attribs[i] = v;
        }
    }

    pub fn vertex_attrib_1f(&mut self, index: u32, x: f32) {
        self.set_current_attrib(index, CurrentAttrib::Float([x, 0.0, 0.0, 1.0]))
    }
    pub fn vertex_attrib_2f(&mut self, index: u32, x: f32, y: f32) {
        self.set_current_attrib(index, CurrentAttrib::Float([x, y, 0.0, 1.0]))
    }
    pub fn vertex_attrib_3f(&mut self, index: u32, x: f32, y: f32, z: f32) {
        self.set_current_attrib(index, CurrentAttrib::Float([x, y, z, 1.0]))
    }
    pub fn vertex_attrib_4f(&mut self, index: u32, x: f32, y: f32, z: f32, w: f32) {
        self.set_current_attrib(index, CurrentAttrib::Float([x, y, z, w]))
    }

    fn vertex_attrib_v(&mut self, index: u32, n: usize, v: &[f32]) {
        if v.len() < n {
            return self.record_error(GlError::InvalidValue);
        }
        let mut out = [0.0, 0.0, 0.0, 1.0];
        out[..n].copy_from_slice(&v[..n]);
        self.set_current_attrib(index, CurrentAttrib::Float(out))
    }

    pub fn vertex_attrib_1fv(&mut self, index: u32, v: &[f32]) {
        self.vertex_attrib_v(index, 1, v)
    }
    pub fn vertex_attrib_2fv(&mut self, index: u32, v: &[f32]) {
        self.vertex_attrib_v(index, 2, v)
    }
    pub fn vertex_attrib_3fv(&mut self, index: u32, v: &[f32]) {
        self.vertex_attrib_v(index, 3, v)
    }
    pub fn vertex_attrib_4fv(&mut self, index: u32, v: &[f32]) {
        self.vertex_attrib_v(index, 4, v)
    }

    fn vertex_attrib_param(&mut self, index: u32, pname: u32) -> Option<Vec<f64>> {
        let i = self.attrib_index(index)?;
        let a = self.vao.attribs[i];
        Some(match pname {
            gl::VERTEX_ATTRIB_ARRAY_ENABLED => vec![a.enabled as u8 as f64],
            gl::VERTEX_ATTRIB_ARRAY_SIZE => vec![a.size as f64],
            gl::VERTEX_ATTRIB_ARRAY_STRIDE => vec![a.stride as f64],
            gl::VERTEX_ATTRIB_ARRAY_TYPE => vec![a.ty as f64],
            gl::VERTEX_ATTRIB_ARRAY_NORMALIZED => vec![a.normalized as u8 as f64],
            gl::VERTEX_ATTRIB_ARRAY_INTEGER if self.es3 => vec![a.integer as u8 as f64],
            gl::VERTEX_ATTRIB_ARRAY_DIVISOR if self.es3 => vec![a.divisor as f64],
            gl::VERTEX_ATTRIB_ARRAY_BUFFER_BINDING => {
                vec![a.buffer.map_or(0, |k| self.buffers.name_of(k)) as f64]
            }
            gl::CURRENT_VERTEX_ATTRIB => self.current_attribs[i].as_f64().to_vec(),
            _ => {
                self.record_error(GlError::InvalidEnum);
                return None;
            }
        })
    }

    pub fn get_vertex_attribfv(&mut self, index: u32, pname: u32) -> Vec<f32> {
        self.vertex_attrib_param(index, pname)
            .map_or(Vec::new(), |v| v.into_iter().map(|x| x as f32).collect())
    }

    pub fn get_vertex_attribiv(&mut self, index: u32, pname: u32) -> Vec<i32> {
        self.vertex_attrib_param(index, pname)
            .map_or(Vec::new(), |v| v.into_iter().map(|x| x.round() as i64 as i32).collect())
    }

    pub(crate) fn get_vertex_attrib_iiv_impl(&mut self, index: u32, pname: u32) -> Option<Vec<i32>> {
        if pname == gl::CURRENT_VERTEX_ATTRIB {
            let i = self.attrib_index(index)?;
            return Some(match self.current_attribs[i] {
                CurrentAttrib::Int(v) => v.to_vec(),
                CurrentAttrib::Uint(v) => v.map(|x| x as i32).to_vec(),
                CurrentAttrib::Float(v) => v.map(|x| x.to_bits() as i32).to_vec(),
            });
        }
        Some(self.vertex_attrib_param(index, pname)?.into_iter().map(|x| x as i64 as i32).collect())
    }

    pub(crate) fn get_vertex_attrib_iuiv_impl(&mut self, index: u32, pname: u32) -> Option<Vec<u32>> {
        if pname == gl::CURRENT_VERTEX_ATTRIB {
            let i = self.attrib_index(index)?;
            return Some(match self.current_attribs[i] {
                CurrentAttrib::Int(v) => v.map(|x| x as u32).to_vec(),
                CurrentAttrib::Uint(v) => v.to_vec(),
                CurrentAttrib::Float(v) => v.map(|x| x.to_bits()).to_vec(),
            });
        }
        Some(self.vertex_attrib_param(index, pname)?.into_iter().map(|x| x as i64 as u32).collect())
    }

    pub(crate) fn vertex_attrib_divisor_impl(&mut self, index: u32, divisor: u32) {
        if let Some(i) = self.attrib_index(index) {
            self.vao.attribs[i].divisor = divisor;
        }
    }

    pub fn get_vertex_attrib_pointerv(&mut self, index: u32, pname: u32) -> Option<usize> {
        let i = self.attrib_index(index)?;
        if pname != gl::VERTEX_ATTRIB_ARRAY_POINTER {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        Some(self.vao.attribs[i].pointer)
    }

    /// Releases the buffer references held by a vertex array's state.
    pub(crate) fn release_vertex_array(&mut self, vao: VertexArray) {
        for a in vao.attribs {
            if let Some(k) = a.buffer {
                self.buffers.release(k);
            }
        }
        if let Some(k) = vao.element_buffer {
            self.buffers.release(k);
        }
    }

    pub(crate) fn bind_vertex_array_impl(&mut self, array: u32) {
        let key = if array == 0 {
            None
        } else {
            if !self.vertex_arrays.is_generated(array) {
                return self.record_error(GlError::InvalidOperation);
            }
            let attribs = self.caps.max_vertex_attribs as usize;
            Some(self.vertex_arrays.get_or_create(array, || VertexArray {
                attribs: vec![VertexAttrib::default(); attribs],
                element_buffer: None,
            }))
        };
        if key == self.bound_vao {
            return;
        }
        let incoming = match key {
            None => std::mem::take(&mut self.default_vao),
            Some(k) => std::mem::take(self.vertex_arrays.get_mut(k).unwrap()),
        };
        let outgoing = std::mem::replace(&mut self.vao, incoming);
        match self.bound_vao {
            None => self.default_vao = outgoing,
            Some(k) => match self.vertex_arrays.get_mut(k) {
                Some(slot) => *slot = outgoing,
                None => self.release_vertex_array(outgoing),
            },
        }
        self.bound_vao = key;
    }

    pub(crate) fn delete_vertex_arrays_impl(&mut self, arrays: &[u32]) {
        for &name in arrays {
            if name == 0 {
                continue;
            }
            let Some(key) = self.vertex_arrays.key(name) else {
                self.vertex_arrays.delete_name(name);
                continue;
            };
            if self.bound_vao == Some(key) {
                self.bind_vertex_array_impl(0);
            }
            let vao = std::mem::take(self.vertex_arrays.get_mut(key).unwrap());
            self.vertex_arrays.delete_name(name);
            self.release_vertex_array(vao);
        }
    }
}
