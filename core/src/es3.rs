//! OpenGL ES 3.0 entry points (those not next to their ES 2.0 relatives).

use crate::context::ActiveInfo;
use crate::gl;
use crate::program::Values;
use crate::vertex::CurrentAttrib;
use crate::{Context, GlError};

/// A sync object handle (`GLsync`); 0 is never a valid sync.
pub type SyncHandle = u64;

impl Context {
    /// The executable of the last successful link of `program`, recording
    /// errors for bad names.
    pub(crate) fn executable_of(&mut self, program: u32) -> Option<u64> {
        self.program_mut(program)?.executable
    }

    /// `(executable, block index)`, or `GL_INVALID_VALUE`.
    fn uniform_block(&mut self, program: u32, index: u32) -> Option<(u64, usize)> {
        self.program_mut(program)?;
        let found = self
            .executable_of(program)
            .filter(|e| (index as usize) < self.executables[e].linked.uniform_blocks.len());
        if found.is_none() {
            self.record_error(GlError::InvalidValue);
        }
        found.map(|e| (e, index as usize))
    }

    // Queries.
    pub fn gen_queries(&mut self, n: i32, ids: &mut [u32]) {
        self.gen_queries_impl(n, ids)
    }
    pub fn delete_queries(&mut self, n: i32, ids: &[u32]) {
        self.delete_queries_impl(n, ids)
    }
    pub fn is_query(&mut self, id: u32) -> bool {
        self.queries.is_object(id)
    }
    pub fn begin_query(&mut self, target: u32, id: u32) {
        self.begin_query_impl(target, id)
    }
    pub fn end_query(&mut self, target: u32) {
        self.end_query_impl(target)
    }
    pub fn get_queryiv(&mut self, target: u32, pname: u32) -> Option<i32> {
        self.get_queryiv_impl(target, pname)
    }
    pub fn get_query_objectuiv(&mut self, id: u32, pname: u32) -> Option<u32> {
        self.get_query_objectuiv_impl(id, pname)
    }

    // Sync objects.
    pub fn fence_sync(&mut self, condition: u32, flags: u32) -> SyncHandle {
        if condition != gl::SYNC_GPU_COMMANDS_COMPLETE {
            self.record_error(GlError::InvalidEnum);
            return 0;
        }
        if flags != 0 {
            self.record_error(GlError::InvalidValue);
            return 0;
        }
        let handle = self.next_sync;
        self.next_sync += 1;
        let fence = self.gpu.fence();
        self.syncs.insert(handle, fence);
        handle
    }
    pub fn is_sync(&mut self, sync: SyncHandle) -> bool {
        self.syncs.contains_key(&sync)
    }
    /// The fence holds no resources, so an unsignalled one is forgotten at
    /// once.
    pub fn delete_sync(&mut self, sync: SyncHandle) {
        if sync != 0 && self.syncs.remove(&sync).is_none() {
            self.record_error(GlError::InvalidValue);
        }
    }
    /// Returns `GL_ALREADY_SIGNALED`, `GL_TIMEOUT_EXPIRED`,
    /// `GL_CONDITION_SATISFIED` or `GL_WAIT_FAILED`. A fence whose commands
    /// have not been submitted yet is submitted whatever the flags, so that
    /// polling with a zero timeout cannot spin forever.
    pub fn client_wait_sync(&mut self, sync: SyncHandle, flags: u32, timeout: u64) -> u32 {
        let Some(&fence) = self.syncs.get(&sync) else {
            self.record_error(GlError::InvalidValue);
            return gl::WAIT_FAILED;
        };
        if flags & !gl::SYNC_FLUSH_COMMANDS_BIT != 0 {
            self.record_error(GlError::InvalidValue);
            return gl::WAIT_FAILED;
        }
        if self.gpu.fence_signalled(fence) {
            return gl::ALREADY_SIGNALED;
        }
        if timeout == 0 {
            return if self.gpu.fence_status(fence) { gl::ALREADY_SIGNALED } else { gl::TIMEOUT_EXPIRED };
        }
        if self.gpu.wait_fence(fence, timeout) {
            gl::CONDITION_SATISFIED
        } else {
            gl::TIMEOUT_EXPIRED
        }
    }
    /// Commands run in order on the one queue, so the server-side wait has
    /// nothing to do.
    pub fn wait_sync(&mut self, sync: SyncHandle, flags: u32, timeout: u64) {
        if !self.syncs.contains_key(&sync) || flags != 0 || timeout != gl::TIMEOUT_IGNORED {
            self.record_error(GlError::InvalidValue);
        }
    }
    pub fn get_synciv(&mut self, sync: SyncHandle, pname: u32) -> Option<Vec<i32>> {
        let Some(&fence) = self.syncs.get(&sync) else {
            self.record_error(GlError::InvalidValue);
            return None;
        };
        let v = match pname {
            gl::OBJECT_TYPE => gl::SYNC_FENCE,
            gl::SYNC_STATUS => {
                if self.gpu.fence_status(fence) { gl::SIGNALED } else { gl::UNSIGNALED }
            }
            gl::SYNC_CONDITION => gl::SYNC_GPU_COMMANDS_COMPLETE,
            gl::SYNC_FLAGS => 0,
            _ => {
                self.record_error(GlError::InvalidEnum);
                return None;
            }
        };
        Some(vec![v as i32])
    }

    // Buffers.
    pub fn bind_buffer_base(&mut self, target: u32, index: u32, buffer: u32) {
        self.bind_buffer_range_impl(target, index, buffer, None)
    }
    pub fn bind_buffer_range(&mut self, target: u32, index: u32, buffer: u32, offset: isize, size: isize) {
        self.bind_buffer_range_impl(target, index, buffer, Some((offset, size)))
    }
    pub fn copy_buffer_sub_data(
        &mut self,
        read_target: u32,
        write_target: u32,
        read_offset: isize,
        write_offset: isize,
        size: isize,
    ) {
        self.copy_buffer_sub_data_impl(read_target, write_target, read_offset, write_offset, size)
    }
    /// `glMapBufferRange`. The pointer stays valid until `unmap_buffer`, a
    /// redefinition of the buffer's data store or its deletion; it is null
    /// on error.
    pub fn map_buffer_range(&mut self, target: u32, offset: isize, length: isize, access: u32) -> *mut u8 {
        self.map_buffer_range_impl(target, offset, length, access)
    }
    pub fn flush_mapped_buffer_range(&mut self, target: u32, offset: isize, length: isize) {
        self.flush_mapped_buffer_range_impl(target, offset, length)
    }
    pub fn unmap_buffer(&mut self, target: u32) -> bool {
        self.unmap_buffer_impl(target)
    }
    /// `glGetBufferPointerv(target, GL_BUFFER_MAP_POINTER)`.
    pub fn get_buffer_pointerv(&mut self, target: u32, pname: u32) -> *mut u8 {
        self.get_buffer_pointerv_impl(target, pname)
    }
    pub fn get_buffer_parameteri64v(&mut self, target: u32, pname: u32) -> Option<i64> {
        self.get_buffer_parameteri64v_impl(target, pname)
    }

    // Indexed and 64-bit state queries.
    pub fn get_integeri_v(&mut self, target: u32, index: u32) -> Vec<i32> {
        self.indexed_buffer_param(target, index)
            .map_or(Vec::new(), |v| vec![v.min(i32::MAX as i64) as i32])
    }
    pub fn get_integer64i_v(&mut self, target: u32, index: u32) -> Vec<i64> {
        self.indexed_buffer_param(target, index).map_or(Vec::new(), |v| vec![v])
    }
    pub fn get_stringi(&mut self, name: u32, index: u32) -> Option<String> {
        if name != gl::EXTENSIONS {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        match self.caps.extensions.get(index as usize) {
            Some(e) => Some(e.to_string()),
            None => {
                self.record_error(GlError::InvalidValue);
                None
            }
        }
    }

    // Vertex arrays and attributes.
    pub fn gen_vertex_arrays(&mut self, n: i32, arrays: &mut [u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for a in arrays.iter_mut().take(n as usize) {
            *a = self.vertex_arrays.gen_name();
        }
    }
    pub fn delete_vertex_arrays(&mut self, n: i32, arrays: &[u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        let n = (n as usize).min(arrays.len());
        self.delete_vertex_arrays_impl(&arrays[..n]);
    }
    pub fn is_vertex_array(&mut self, array: u32) -> bool {
        self.vertex_arrays.is_object(array)
    }
    pub fn bind_vertex_array(&mut self, array: u32) {
        self.bind_vertex_array_impl(array)
    }
    /// `pointer` is a buffer offset, or a client address with no array
    /// buffer bound, as in `vertex_attrib_pointer`.
    pub fn vertex_attrib_i_pointer(&mut self, index: u32, size: i32, ty: u32, stride: i32, pointer: usize) {
        self.vertex_attrib_i_pointer_impl(index, size, ty, stride, pointer)
    }
    pub fn vertex_attrib_i4i(&mut self, index: u32, x: i32, y: i32, z: i32, w: i32) {
        self.set_current_attrib(index, CurrentAttrib::Int([x, y, z, w]))
    }
    pub fn vertex_attrib_i4iv(&mut self, index: u32, v: &[i32]) {
        match v.get(..4) {
            Some(v) => self.vertex_attrib_i4i(index, v[0], v[1], v[2], v[3]),
            None => self.record_error(GlError::InvalidValue),
        }
    }
    pub fn vertex_attrib_i4ui(&mut self, index: u32, x: u32, y: u32, z: u32, w: u32) {
        self.set_current_attrib(index, CurrentAttrib::Uint([x, y, z, w]))
    }
    pub fn vertex_attrib_i4uiv(&mut self, index: u32, v: &[u32]) {
        match v.get(..4) {
            Some(v) => self.vertex_attrib_i4ui(index, v[0], v[1], v[2], v[3]),
            None => self.record_error(GlError::InvalidValue),
        }
    }
    pub fn get_vertex_attrib_iiv(&mut self, index: u32, pname: u32) -> Option<Vec<i32>> {
        self.get_vertex_attrib_iiv_impl(index, pname)
    }
    pub fn get_vertex_attrib_iuiv(&mut self, index: u32, pname: u32) -> Option<Vec<u32>> {
        self.get_vertex_attrib_iuiv_impl(index, pname)
    }
    pub fn vertex_attrib_divisor(&mut self, index: u32, divisor: u32) {
        self.vertex_attrib_divisor_impl(index, divisor)
    }

    // Draws.
    pub fn draw_arrays_instanced(&mut self, mode: u32, first: i32, count: i32, instance_count: i32) {
        self.draw_arrays_impl(mode, first, count, instance_count)
    }
    /// `indices` as in `draw_elements`.
    pub fn draw_elements_instanced(&mut self, mode: u32, count: i32, ty: u32, indices: usize, instance_count: i32) {
        self.draw_elements_impl(mode, count, ty, indices, instance_count)
    }
    pub fn draw_range_elements(&mut self, mode: u32, start: u32, end: u32, count: i32, ty: u32, indices: usize) {
        if end < start {
            return self.record_error(GlError::InvalidValue);
        }
        self.draw_elements_impl(mode, count, ty, indices, 1)
    }

    // Uniforms and programs.
    pub fn uniform_1ui(&mut self, location: i32, x: u32) {
        self.uniform_1uiv(location, 1, &[x])
    }
    pub fn uniform_2ui(&mut self, location: i32, x: u32, y: u32) {
        self.uniform_2uiv(location, 1, &[x, y])
    }
    pub fn uniform_3ui(&mut self, location: i32, x: u32, y: u32, z: u32) {
        self.uniform_3uiv(location, 1, &[x, y, z])
    }
    pub fn uniform_4ui(&mut self, location: i32, x: u32, y: u32, z: u32, w: u32) {
        self.uniform_4uiv(location, 1, &[x, y, z, w])
    }
    pub fn uniform_1uiv(&mut self, location: i32, count: i32, value: &[u32]) {
        self.set_uniform(location, count, (1, 1), false, false, Values::U32(value))
    }
    pub fn uniform_2uiv(&mut self, location: i32, count: i32, value: &[u32]) {
        self.set_uniform(location, count, (1, 2), false, false, Values::U32(value))
    }
    pub fn uniform_3uiv(&mut self, location: i32, count: i32, value: &[u32]) {
        self.set_uniform(location, count, (1, 3), false, false, Values::U32(value))
    }
    pub fn uniform_4uiv(&mut self, location: i32, count: i32, value: &[u32]) {
        self.set_uniform(location, count, (1, 4), false, false, Values::U32(value))
    }
    pub fn uniform_matrix_2x3fv(&mut self, location: i32, count: i32, transpose: bool, value: &[f32]) {
        self.set_uniform(location, count, (2, 3), true, transpose, Values::F32(value))
    }
    pub fn uniform_matrix_3x2fv(&mut self, location: i32, count: i32, transpose: bool, value: &[f32]) {
        self.set_uniform(location, count, (3, 2), true, transpose, Values::F32(value))
    }
    pub fn uniform_matrix_2x4fv(&mut self, location: i32, count: i32, transpose: bool, value: &[f32]) {
        self.set_uniform(location, count, (2, 4), true, transpose, Values::F32(value))
    }
    pub fn uniform_matrix_4x2fv(&mut self, location: i32, count: i32, transpose: bool, value: &[f32]) {
        self.set_uniform(location, count, (4, 2), true, transpose, Values::F32(value))
    }
    pub fn uniform_matrix_3x4fv(&mut self, location: i32, count: i32, transpose: bool, value: &[f32]) {
        self.set_uniform(location, count, (3, 4), true, transpose, Values::F32(value))
    }
    pub fn uniform_matrix_4x3fv(&mut self, location: i32, count: i32, transpose: bool, value: &[f32]) {
        self.set_uniform(location, count, (4, 3), true, transpose, Values::F32(value))
    }
    pub fn get_uniformuiv(&mut self, program: u32, location: i32) -> Vec<u32> {
        self.get_uniformuiv_impl(program, location)
    }
    pub fn get_uniform_block_index(&mut self, program: u32, name: &str) -> u32 {
        let Some(e) = self.executable_of(program) else {
            return gl::INVALID_INDEX;
        };
        let blocks = &self.executables[&e].linked.uniform_blocks;
        let (base, index) = crate::program::parse_array_name(name);
        blocks
            .iter()
            .position(|b| {
                b.name == name || (index == Some(0) && b.name == base) || (index.is_none() && b.name == format!("{name}[0]"))
            })
            .filter(|_| index.is_none() || blocks.iter().any(|b| b.name == name) || index == Some(0))
            .map_or(gl::INVALID_INDEX, |i| i as u32)
    }
    pub fn get_active_uniform_block_name(&mut self, program: u32, index: u32) -> Option<String> {
        let b = self.uniform_block(program, index)?;
        Some(self.executables[&b.0].linked.uniform_blocks[b.1].name.clone())
    }
    pub fn get_active_uniform_blockiv(&mut self, program: u32, index: u32, pname: u32) -> Option<Vec<i32>> {
        let (e, bi) = self.uniform_block(program, index)?;
        let exec = &self.executables[&e];
        let b = &exec.linked.uniform_blocks[bi];
        let members = || {
            exec.active_uniforms()
                .iter()
                .enumerate()
                .filter(|(_, u)| u.block.is_some_and(|(i, _)| exec.linked.uniform_blocks[i].name == b.name)
                    || u.block.is_some_and(|(_, m)| b.members.iter().any(|bm| bm.name == *m.name)))
                .map(|(i, _)| i as i32)
                .collect::<Vec<_>>()
        };
        Some(match pname {
            gl::UNIFORM_BLOCK_BINDING => vec![exec.block_bindings[bi] as i32],
            gl::UNIFORM_BLOCK_DATA_SIZE => vec![b.data_size as i32],
            gl::UNIFORM_BLOCK_NAME_LENGTH => vec![b.name.len() as i32 + 1],
            gl::UNIFORM_BLOCK_ACTIVE_UNIFORMS => vec![members().len() as i32],
            gl::UNIFORM_BLOCK_ACTIVE_UNIFORM_INDICES => members(),
            gl::UNIFORM_BLOCK_REFERENCED_BY_VERTEX_SHADER => {
                vec![b.stages.contains(gl_wgpu_glsl::Stage::Vertex) as i32]
            }
            gl::UNIFORM_BLOCK_REFERENCED_BY_FRAGMENT_SHADER => {
                vec![b.stages.contains(gl_wgpu_glsl::Stage::Fragment) as i32]
            }
            _ => {
                self.record_error(GlError::InvalidEnum);
                return None;
            }
        })
    }
    pub fn uniform_block_binding(&mut self, program: u32, index: u32, binding: u32) {
        let max = self.bindings.uniform_buffers.len() as u32;
        let Some((e, bi)) = self.uniform_block(program, index) else { return };
        if binding >= max {
            return self.record_error(GlError::InvalidValue);
        }
        self.executables.get_mut(&e).unwrap().block_bindings[bi] = binding;
    }
    /// One index per name, `GL_INVALID_INDEX` for unknown names.
    pub fn get_uniform_indices(&mut self, program: u32, names: &[&str]) -> Option<Vec<u32>> {
        self.program_mut(program)?;
        let Some(e) = self.executable_of(program) else {
            return Some(vec![gl::INVALID_INDEX; names.len()]);
        };
        let list = self.executables[&e].active_uniforms();
        Some(
            names
                .iter()
                .map(|n| {
                    list.iter()
                        .position(|u| {
                            u.name == n || (u.name.ends_with("[0]") && u.name[..u.name.len() - 3] == **n)
                        })
                        .map_or(gl::INVALID_INDEX, |i| i as u32)
                })
                .collect(),
        )
    }
    /// One value per index.
    pub fn get_active_uniformsiv(&mut self, program: u32, indices: &[u32], pname: u32) -> Option<Vec<i32>> {
        self.program_mut(program)?;
        let e = self.executable_of(program);
        let list = e.map_or(Vec::new(), |e| self.executables[&e].active_uniforms());
        if indices.iter().any(|&i| i as usize >= list.len()) {
            self.record_error(GlError::InvalidValue);
            return None;
        }
        let mut out = Vec::new();
        for &i in indices {
            let u = &list[i as usize];
            let m = u.block.map(|(_, m)| m);
            out.push(match pname {
                gl::UNIFORM_TYPE => u.ty.gl_enum() as i32,
                gl::UNIFORM_SIZE => u.array_size.max(1) as i32,
                gl::UNIFORM_NAME_LENGTH => u.name.len() as i32 + 1,
                gl::UNIFORM_BLOCK_INDEX => u.block.map_or(-1, |(b, _)| b as i32),
                gl::UNIFORM_OFFSET => m.map_or(-1, |m| m.offset as i32),
                gl::UNIFORM_ARRAY_STRIDE => m.map_or(-1, |m| if m.is_array { m.array_stride as i32 } else { 0 }),
                gl::UNIFORM_MATRIX_STRIDE => m.map_or(-1, |m| if m.ty.is_matrix() { m.matrix_stride as i32 } else { 0 }),
                gl::UNIFORM_IS_ROW_MAJOR => m.is_some_and(|m| m.row_major) as i32,
                _ => {
                    self.record_error(GlError::InvalidEnum);
                    return None;
                }
            });
        }
        Some(out)
    }
    pub fn get_frag_data_location(&mut self, program: u32, name: &str) -> i32 {
        let Some(p) = self.program_mut(program) else { return -1 };
        if !p.link_status {
            self.record_error(GlError::InvalidOperation);
            return -1;
        }
        let Some(e) = self.executable_of(program) else { return -1 };
        let (base, index) = crate::program::parse_array_name(name);
        for o in &self.executables[&e].linked.fragment_outputs {
            let oname = o.name.strip_suffix("[0]").unwrap_or(&o.name);
            if o.name == name || oname == name {
                return o.location as i32;
            }
            if let Some(i) = index.filter(|&i| oname == base && i < o.array_size.max(1)) {
                return (o.location + i) as i32;
            }
        }
        -1
    }
    /// `(binaryFormat, binary)`; there are no binary formats.
    pub fn get_program_binary(&mut self, program: u32) -> Option<(u32, Vec<u8>)> {
        // No binary formats are supported, so there is never a binary to
        // return (as in Mesa with zero formats).
        self.program_mut(program)?;
        self.record_error(GlError::InvalidOperation);
        None
    }
    pub fn program_binary(&mut self, program: u32, format: u32, binary: &[u8]) {
        let _ = (format, binary);
        if self.program_mut(program).is_some() {
            self.record_error(GlError::InvalidEnum);
        }
    }
    pub fn program_parameteri(&mut self, program: u32, pname: u32, value: i32) {
        let Some(p) = self.program_mut(program) else { return };
        if pname != gl::PROGRAM_BINARY_RETRIEVABLE_HINT {
            return self.record_error(GlError::InvalidEnum);
        }
        if value != 0 && value != 1 {
            return self.record_error(GlError::InvalidValue);
        }
        p.binary_retrievable_hint = value == 1;
    }

    // Transform feedback.
    pub fn gen_transform_feedbacks(&mut self, n: i32, ids: &mut [u32]) {
        self.gen_transform_feedbacks_impl(n, ids)
    }
    pub fn delete_transform_feedbacks(&mut self, n: i32, ids: &[u32]) {
        self.delete_transform_feedbacks_impl(n, ids)
    }
    pub fn is_transform_feedback(&mut self, id: u32) -> bool {
        self.transform_feedbacks.is_object(id)
    }
    pub fn bind_transform_feedback(&mut self, target: u32, id: u32) {
        self.bind_transform_feedback_impl(target, id)
    }
    pub fn begin_transform_feedback(&mut self, primitive_mode: u32) {
        self.begin_transform_feedback_impl(primitive_mode)
    }
    pub fn end_transform_feedback(&mut self) {
        self.end_transform_feedback_impl()
    }
    pub fn pause_transform_feedback(&mut self) {
        self.pause_transform_feedback_impl(true)
    }
    pub fn resume_transform_feedback(&mut self) {
        self.pause_transform_feedback_impl(false)
    }
    pub fn transform_feedback_varyings(&mut self, program: u32, count: i32, varyings: &[&str], buffer_mode: u32) {
        if count < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        if !matches!(buffer_mode, gl::INTERLEAVED_ATTRIBS | gl::SEPARATE_ATTRIBS) {
            return self.record_error(GlError::InvalidEnum);
        }
        if buffer_mode == gl::SEPARATE_ATTRIBS && count > 4 {
            return self.record_error(GlError::InvalidValue);
        }
        if varyings.len() < count as usize {
            return self.record_error(GlError::InvalidValue);
        }
        let Some(p) = self.program_mut(program) else { return };
        p.tf_varyings = varyings[..count as usize].iter().map(|s| s.to_string()).collect();
        p.tf_mode = buffer_mode;
    }
    pub fn get_transform_feedback_varying(&mut self, program: u32, index: u32) -> Option<ActiveInfo> {
        let exec = self.program_mut(program)?.executable;
        let v = exec
            .and_then(|e| self.executables.get(&e))
            .and_then(|e| e.linked.transform_feedback_varyings.get(index as usize))
            .cloned();
        match v {
            Some(v) => Some(ActiveInfo {
                name: v.name,
                size: v.array_size.max(1) as i32,
                ty: v.ty.gl_enum(),
            }),
            None => {
                self.record_error(GlError::InvalidValue);
                None
            }
        }
    }

    // Samplers.
    pub fn gen_samplers(&mut self, n: i32, samplers: &mut [u32]) {
        self.gen_samplers_impl(n, samplers)
    }
    pub fn delete_samplers(&mut self, n: i32, samplers: &[u32]) {
        self.delete_samplers_impl(n, samplers)
    }
    pub fn is_sampler(&mut self, sampler: u32) -> bool {
        self.samplers.is_object(sampler)
    }
    pub fn bind_sampler(&mut self, unit: u32, sampler: u32) {
        self.bind_sampler_impl(unit, sampler)
    }
    pub fn sampler_parameteri(&mut self, sampler: u32, pname: u32, param: i32) {
        self.sampler_parameter(sampler, pname, param as f64)
    }
    pub fn sampler_parameterf(&mut self, sampler: u32, pname: u32, param: f32) {
        self.sampler_parameter(sampler, pname, param as f64)
    }
    pub fn sampler_parameteriv(&mut self, sampler: u32, pname: u32, params: &[i32]) {
        match params.first() {
            Some(p) => self.sampler_parameter(sampler, pname, *p as f64),
            None => self.record_error(GlError::InvalidValue),
        }
    }
    pub fn sampler_parameterfv(&mut self, sampler: u32, pname: u32, params: &[f32]) {
        match params.first() {
            Some(p) => self.sampler_parameter(sampler, pname, *p as f64),
            None => self.record_error(GlError::InvalidValue),
        }
    }
    pub fn get_sampler_parameteriv(&mut self, sampler: u32, pname: u32) -> Option<Vec<i32>> {
        self.get_sampler_parameter(sampler, pname).map(|v| vec![v.round() as i32])
    }
    pub fn get_sampler_parameterfv(&mut self, sampler: u32, pname: u32) -> Option<Vec<f32>> {
        self.get_sampler_parameter(sampler, pname).map(|v| vec![v as f32])
    }

    // Textures. `pixels`/`data` are a client address, or an offset into the
    // bound GL_PIXEL_UNPACK_BUFFER; 0 with no unpack buffer means no data.


    // Framebuffers.
}
