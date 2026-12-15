use crate::framebuffer::{AttachedObject, AttachmentPoint};
use crate::gl;
use crate::{Context, GlError};

/// A state value in its natural type, converted per ES 2.0 section 6.1.2.
enum Q {
    B(Vec<bool>),
    I(Vec<i64>),
    F(Vec<f32>),
    /// Floats that map linearly to the full integer range (colours, depth).
    N(Vec<f32>),
}

fn norm_to_int(f: f32) -> i32 {
    let v = (f as f64 * 4294967295.0 - 1.0) / 2.0;
    v.round().clamp(i32::MIN as f64, i32::MAX as f64) as i32
}

impl Context {
    fn name_of_binding(&self, key: Option<crate::store::Key>, store: u8) -> i64 {
        let Some(k) = key else { return 0 };
        (match store {
            0 => self.buffers.name_of(k),
            1 => self.textures.name_of(k),
            2 => self.framebuffers.name_of(k),
            _ => self.renderbuffers.name_of(k),
        }) as i64
    }

    fn point_bits(&self, p: Option<AttachmentPoint>) -> [u8; 6] {
        let Some(p) = p else { return [0; 6] };
        match p.object {
            AttachedObject::Texture(k) => self
                .textures
                .get(k)
                .and_then(|t| t.image(if t.target == gl::TEXTURE_CUBE_MAP { p.layer } else { 0 }, p.level))
                .map_or([0; 6], |i| i.format.bits),
            AttachedObject::Renderbuffer(k) => self
                .renderbuffers
                .get(k)
                .and_then(|r| r.format)
                .map_or([0; 6], |f| f.bits),
        }
    }

    /// r, g, b, a, depth and stencil bits of the bound framebuffer.
    fn framebuffer_bits(&self) -> [u8; 6] {
        match self.current_framebuffer() {
            None => self.default_fb.as_ref().map_or([0; 6], |d| {
                let c = d.config;
                [c.red_bits, c.green_bits, c.blue_bits, c.alpha_bits, c.depth_bits, c.stencil_bits]
            }),
            Some(fb) => {
                let first = fb.draw_buffers.first().filter(|b| **b != gl::NONE).and_then(|_| fb.colors[0]);
                let c = self.point_bits(first.or(fb.colors[0]));
                let d = self.point_bits(fb.depth);
                let s = self.point_bits(fb.stencil);
                [c[0], c[1], c[2], c[3], d[4], s[5]]
            }
        }
    }

    fn query_es3(&self, pname: u32) -> Option<Q> {
        use Q::*;
        let c = &self.caps;
        let u = |v: u32| I(vec![v as i64]);
        let block_components = (c.max_uniform_blocks_per_stage * c.max_uniform_block_size / 4) as i64;
        Some(match pname {
            gl::PRIMITIVE_RESTART_FIXED_INDEX => B(vec![self.state.primitive_restart_fixed_index]),
            gl::RASTERIZER_DISCARD => B(vec![self.state.rasterizer_discard]),
            gl::COPY_READ_BUFFER_BINDING => I(vec![self.name_of_binding(self.bindings.copy_read_buffer, 0)]),
            gl::COPY_WRITE_BUFFER_BINDING => I(vec![self.name_of_binding(self.bindings.copy_write_buffer, 0)]),
            gl::PIXEL_PACK_BUFFER_BINDING => I(vec![self.name_of_binding(self.bindings.pixel_pack_buffer, 0)]),
            gl::PIXEL_UNPACK_BUFFER_BINDING => I(vec![self.name_of_binding(self.bindings.pixel_unpack_buffer, 0)]),
            gl::UNIFORM_BUFFER_BINDING => I(vec![self.name_of_binding(self.bindings.uniform_buffer, 0)]),
            gl::TRANSFORM_FEEDBACK_BUFFER_BINDING => {
                I(vec![self.name_of_binding(self.bindings.transform_feedback_buffer, 0)])
            }
            gl::TEXTURE_BINDING_3D => {
                I(vec![self.name_of_binding(self.bindings.textures[self.bindings.active_texture as usize][2], 1)])
            }
            gl::TEXTURE_BINDING_2D_ARRAY => {
                I(vec![self.name_of_binding(self.bindings.textures[self.bindings.active_texture as usize][3], 1)])
            }
            gl::SAMPLER_BINDING => u(self.bindings.samplers[self.bindings.active_texture as usize]
                .map_or(0, |k| self.samplers.name_of(k))),
            gl::PACK_ROW_LENGTH => I(vec![self.state.pack[0] as i64]),
            gl::PACK_SKIP_ROWS => I(vec![self.state.pack[1] as i64]),
            gl::PACK_SKIP_PIXELS => I(vec![self.state.pack[2] as i64]),
            gl::UNPACK_ROW_LENGTH => I(vec![self.state.unpack[0] as i64]),
            gl::UNPACK_SKIP_ROWS => I(vec![self.state.unpack[1] as i64]),
            gl::UNPACK_SKIP_PIXELS => I(vec![self.state.unpack[2] as i64]),
            gl::UNPACK_IMAGE_HEIGHT => I(vec![self.state.unpack[3] as i64]),
            gl::UNPACK_SKIP_IMAGES => I(vec![self.state.unpack[4] as i64]),
            gl::TRANSFORM_FEEDBACK_ACTIVE => B(vec![self.tf.active]),
            gl::TRANSFORM_FEEDBACK_PAUSED => B(vec![self.tf.paused]),
            gl::TRANSFORM_FEEDBACK_BINDING => u(self.bound_tf.map_or(0, |k| self.transform_feedbacks.name_of(k))),
            gl::READ_BUFFER => u(match self.read_framebuffer() {
                None => self.default_read_buffer,
                Some(f) => f.read_buffer,
            }),
            p if (gl::DRAW_BUFFER0..gl::DRAW_BUFFER0 + c.max_draw_buffers).contains(&p) => {
                let i = (p - gl::DRAW_BUFFER0) as usize;
                u(match self.bindings.framebuffer.and_then(|k| self.framebuffers.get(k)) {
                    None if i == 0 => self.default_draw_buffer,
                    None => gl::NONE,
                    Some(f) => f.draw_buffers.get(i).copied().unwrap_or(gl::NONE),
                })
            }
            gl::VERTEX_ARRAY_BINDING => u(self.bound_vao.map_or(0, |k| self.vertex_arrays.name_of(k))),
            gl::MAJOR_VERSION => u(3),
            gl::MINOR_VERSION => u(0),
            gl::NUM_EXTENSIONS => u(c.extensions.len() as u32),
            gl::MAX_3D_TEXTURE_SIZE => u(c.max_3d_texture_size),
            gl::MAX_ARRAY_TEXTURE_LAYERS => u(c.max_array_texture_layers),
            gl::MAX_COLOR_ATTACHMENTS | gl::MAX_DRAW_BUFFERS => u(c.max_draw_buffers),
            gl::MAX_ELEMENTS_INDICES | gl::MAX_ELEMENTS_VERTICES => u(1 << 24),
            gl::MAX_ELEMENT_INDEX => u((1 << 24) - 1),
            gl::MAX_VERTEX_UNIFORM_COMPONENTS => u(c.max_vertex_uniform_vectors * 4),
            gl::MAX_FRAGMENT_UNIFORM_COMPONENTS => u(c.max_fragment_uniform_vectors * 4),
            gl::MAX_VARYING_COMPONENTS => u(c.max_varying_vectors * 4),
            gl::MAX_VERTEX_OUTPUT_COMPONENTS => u((c.max_varying_vectors + 1) * 4),
            gl::MAX_FRAGMENT_INPUT_COMPONENTS => u(c.max_varying_vectors * 4),
            gl::MAX_VERTEX_UNIFORM_BLOCKS | gl::MAX_FRAGMENT_UNIFORM_BLOCKS => {
                u(c.max_uniform_blocks_per_stage)
            }
            gl::MAX_COMBINED_UNIFORM_BLOCKS | gl::MAX_UNIFORM_BUFFER_BINDINGS => {
                u(c.max_uniform_blocks_per_stage * 2)
            }
            gl::MAX_UNIFORM_BLOCK_SIZE => u(c.max_uniform_block_size),
            gl::MAX_COMBINED_VERTEX_UNIFORM_COMPONENTS => {
                I(vec![block_components + c.max_vertex_uniform_vectors as i64 * 4])
            }
            gl::MAX_COMBINED_FRAGMENT_UNIFORM_COMPONENTS => {
                I(vec![block_components + c.max_fragment_uniform_vectors as i64 * 4])
            }
            gl::UNIFORM_BUFFER_OFFSET_ALIGNMENT => u(c.uniform_buffer_offset_alignment),
            gl::MIN_PROGRAM_TEXEL_OFFSET => I(vec![-8]),
            gl::MAX_PROGRAM_TEXEL_OFFSET => u(7),
            gl::MAX_SAMPLES => u(c.max_samples),
            gl::MAX_SERVER_WAIT_TIMEOUT => u(0),
            gl::MAX_TEXTURE_LOD_BIAS => F(vec![15.0]),
            gl::MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS => u(crate::transform_feedback::MAX_INTERLEAVED_COMPONENTS),
            gl::MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS => u(4),
            gl::MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS => u(crate::transform_feedback::MAX_SEPARATE_COMPONENTS),
            gl::NUM_PROGRAM_BINARY_FORMATS => u(0),
            gl::PROGRAM_BINARY_FORMATS => I(Vec::new()),
            _ => return None,
        })
    }

    fn query(&mut self, pname: u32) -> Option<Q> {
        use Q::*;
        if self.caps.timer_query {
            match pname {
                gl::TIMESTAMP_EXT => return Some(I(vec![self.gpu.current_timestamp_ns().min(i64::MAX as u64) as i64])),
                gl::GPU_DISJOINT_EXT => return Some(I(vec![self.gpu.take_timer_disjoint() as i64])),
                _ => {}
            }
        }
        if self.es3 {
            if let Some(q) = self.query_es3(pname) {
                return Some(q);
            }
        }
        let s = &self.state;
        let c = &self.caps;
        let u = |v: u32| I(vec![v as i64]);
        let unit = self.bindings.active_texture as usize;
        let bits = self.framebuffer_bits();
        Some(match pname {
            gl::ACTIVE_TEXTURE => u(gl::TEXTURE0 + self.bindings.active_texture),
            gl::ALIASED_LINE_WIDTH_RANGE => F(vec![1.0, 1.0]),
            gl::ALIASED_POINT_SIZE_RANGE => F(vec![1.0, crate::draw::MAX_POINT_SIZE]),
            gl::RED_BITS => u(bits[0] as u32),
            gl::GREEN_BITS => u(bits[1] as u32),
            gl::BLUE_BITS => u(bits[2] as u32),
            gl::ALPHA_BITS => u(bits[3] as u32),
            gl::DEPTH_BITS => u(bits[4] as u32),
            gl::STENCIL_BITS => u(bits[5] as u32),
            gl::ARRAY_BUFFER_BINDING => I(vec![self.name_of_binding(self.bindings.array_buffer, 0)]),
            gl::ELEMENT_ARRAY_BUFFER_BINDING => {
                I(vec![self.name_of_binding(self.vao.element_buffer, 0)])
            }
            gl::TEXTURE_BINDING_2D => I(vec![self.name_of_binding(self.bindings.textures[unit][0], 1)]),
            gl::TEXTURE_BINDING_CUBE_MAP => {
                I(vec![self.name_of_binding(self.bindings.textures[unit][1], 1)])
            }
            gl::FRAMEBUFFER_BINDING => I(vec![self.name_of_binding(self.bindings.framebuffer, 2)]),
            gl::READ_FRAMEBUFFER_BINDING if self.es3 => {
                I(vec![self.name_of_binding(self.bindings.read_framebuffer, 2)])
            }
            gl::RENDERBUFFER_BINDING => I(vec![self.name_of_binding(self.bindings.renderbuffer, 3)]),
            gl::CURRENT_PROGRAM => u(self.bindings.program),
            gl::MAX_DUAL_SOURCE_DRAW_BUFFERS_EXT if self.caps.dual_source_blending => u(1),
            gl::BLEND => B(vec![s.blend]),
            gl::CULL_FACE => B(vec![s.cull_face]),
            gl::DEPTH_TEST => B(vec![s.depth_test]),
            gl::DITHER => B(vec![s.dither]),
            gl::POLYGON_OFFSET_FILL => B(vec![s.polygon_offset_fill]),
            gl::SAMPLE_ALPHA_TO_COVERAGE => B(vec![s.sample_alpha_to_coverage]),
            gl::SAMPLE_COVERAGE => B(vec![s.sample_coverage]),
            gl::SCISSOR_TEST => B(vec![s.scissor_test]),
            gl::STENCIL_TEST => B(vec![s.stencil_test]),
            gl::BLEND_COLOR => N(s.blend_color.to_vec()),
            gl::BLEND_DST_ALPHA => u(s.blend_dst_alpha),
            gl::BLEND_DST_RGB => u(s.blend_dst_rgb),
            gl::BLEND_SRC_ALPHA => u(s.blend_src_alpha),
            gl::BLEND_SRC_RGB => u(s.blend_src_rgb),
            gl::BLEND_EQUATION_RGB => u(s.blend_eq_rgb),
            gl::BLEND_EQUATION_ALPHA => u(s.blend_eq_alpha),
            gl::COLOR_CLEAR_VALUE => N(s.clear_color.to_vec()),
            gl::COLOR_WRITEMASK => B(s.color_mask.to_vec()),
            gl::COMPRESSED_TEXTURE_FORMATS if self.es3 => {
                I((gl::COMPRESSED_R11_EAC..=gl::COMPRESSED_SRGB8_ALPHA8_ETC2_EAC).map(i64::from).collect())
            }
            gl::NUM_COMPRESSED_TEXTURE_FORMATS if self.es3 => {
                u(gl::COMPRESSED_SRGB8_ALPHA8_ETC2_EAC - gl::COMPRESSED_R11_EAC + 1)
            }
            gl::COMPRESSED_TEXTURE_FORMATS | gl::SHADER_BINARY_FORMATS => I(Vec::new()),
            gl::NUM_COMPRESSED_TEXTURE_FORMATS | gl::NUM_SHADER_BINARY_FORMATS => u(0),
            gl::CULL_FACE_MODE => u(s.cull_mode),
            gl::DEPTH_CLEAR_VALUE => N(vec![s.clear_depth]),
            gl::DEPTH_FUNC => u(s.depth_func),
            gl::DEPTH_RANGE => N(s.depth_range.to_vec()),
            gl::DEPTH_WRITEMASK => B(vec![s.depth_mask]),
            gl::FRONT_FACE => u(s.front_face),
            gl::GENERATE_MIPMAP_HINT => u(s.generate_mipmap_hint),
            gl::FRAGMENT_SHADER_DERIVATIVE_HINT if self.es3 => u(s.derivative_hint),
            gl::IMPLEMENTATION_COLOR_READ_FORMAT | gl::IMPLEMENTATION_COLOR_READ_TYPE => {
                let pair = match self.read_source() {
                    Ok(Some(src)) => self.implementation_read_format(&src.format),
                    Ok(None) => (gl::RGBA, gl::UNSIGNED_BYTE),
                    Err(_) => {
                        self.record_error(GlError::InvalidOperation);
                        return None;
                    }
                };
                u(if pname == gl::IMPLEMENTATION_COLOR_READ_FORMAT { pair.0 } else { pair.1 })
            }
            gl::LINE_WIDTH => F(vec![s.line_width]),
            gl::MAX_COMBINED_TEXTURE_IMAGE_UNITS => u(c.max_combined_texture_units),
            gl::MAX_CUBE_MAP_TEXTURE_SIZE => u(c.max_cube_map_size),
            gl::MAX_FRAGMENT_UNIFORM_VECTORS => u(c.max_fragment_uniform_vectors),
            gl::MAX_RENDERBUFFER_SIZE => u(c.max_renderbuffer_size),
            gl::MAX_TEXTURE_IMAGE_UNITS => u(c.max_texture_units),
            gl::MAX_TEXTURE_SIZE => u(c.max_texture_size),
            gl::MAX_VARYING_VECTORS => u(c.max_varying_vectors),
            gl::MAX_VERTEX_ATTRIBS => u(c.max_vertex_attribs),
            gl::MAX_VERTEX_TEXTURE_IMAGE_UNITS => u(c.max_vertex_texture_units),
            gl::MAX_VERTEX_UNIFORM_VECTORS => u(c.max_vertex_uniform_vectors),
            gl::MAX_VIEWPORT_DIMS => I(vec![c.max_viewport_dim as i64; 2]),
            gl::PACK_ALIGNMENT => I(vec![s.pack_alignment as i64]),
            gl::UNPACK_ALIGNMENT => I(vec![s.unpack_alignment as i64]),
            gl::POLYGON_OFFSET_FACTOR => F(vec![s.polygon_offset[0]]),
            gl::POLYGON_OFFSET_UNITS => F(vec![s.polygon_offset[1]]),
            gl::SAMPLE_BUFFERS | gl::SAMPLES => {
                let samples = self.draw_target().map_or(1, |t| t.samples);
                let samples = if samples > 1 { samples } else { 0 };
                u(if pname == gl::SAMPLES { samples } else { (samples > 0) as u32 })
            }
            gl::SAMPLE_COVERAGE_INVERT => B(vec![s.sample_coverage_invert]),
            gl::SAMPLE_COVERAGE_VALUE => F(vec![s.sample_coverage_value]),
            gl::SCISSOR_BOX => {
                let r = s.scissor;
                I(vec![r.x as i64, r.y as i64, r.width as i64, r.height as i64])
            }
            gl::VIEWPORT => {
                let r = s.viewport;
                I(vec![r.x as i64, r.y as i64, r.width as i64, r.height as i64])
            }
            gl::SHADER_COMPILER => B(vec![true]),
            gl::STENCIL_BACK_FAIL => u(s.stencil_back.fail),
            gl::STENCIL_BACK_FUNC => u(s.stencil_back.func),
            gl::STENCIL_BACK_PASS_DEPTH_FAIL => u(s.stencil_back.zfail),
            gl::STENCIL_BACK_PASS_DEPTH_PASS => u(s.stencil_back.zpass),
            gl::STENCIL_BACK_REF => I(vec![s.stencil_back.reference as i64]),
            gl::STENCIL_BACK_VALUE_MASK => u(s.stencil_back.value_mask),
            gl::STENCIL_BACK_WRITEMASK => u(s.stencil_back.write_mask),
            gl::STENCIL_FAIL => u(s.stencil_front.fail),
            gl::STENCIL_FUNC => u(s.stencil_front.func),
            gl::STENCIL_PASS_DEPTH_FAIL => u(s.stencil_front.zfail),
            gl::STENCIL_PASS_DEPTH_PASS => u(s.stencil_front.zpass),
            gl::STENCIL_REF => I(vec![s.stencil_front.reference as i64]),
            gl::STENCIL_VALUE_MASK => u(s.stencil_front.value_mask),
            gl::STENCIL_WRITEMASK => u(s.stencil_front.write_mask),
            gl::STENCIL_CLEAR_VALUE => I(vec![s.clear_stencil as i64]),
            gl::SUBPIXEL_BITS => u(4),
            _ => {
                self.record_error(GlError::InvalidEnum);
                return None;
            }
        })
    }

    pub fn get_integerv(&mut self, pname: u32) -> Vec<i32> {
        match self.query(pname) {
            None => Vec::new(),
            Some(Q::B(v)) => v.into_iter().map(|b| b as i32).collect(),
            Some(Q::I(v)) => v
                .into_iter()
                .map(|x| if x > i32::MAX as i64 { x as u32 as i32 } else { x as i32 })
                .collect(),
            Some(Q::F(v)) => v.into_iter().map(|f| f.round() as i32).collect(),
            Some(Q::N(v)) => v.into_iter().map(norm_to_int).collect(),
        }
    }

    pub fn get_integer64v(&mut self, pname: u32) -> Vec<i64> {
        match self.query(pname) {
            None => Vec::new(),
            Some(Q::B(v)) => v.into_iter().map(|b| b as i64).collect(),
            Some(Q::I(v)) => v,
            Some(Q::F(v)) => v.into_iter().map(|f| f.round() as i64).collect(),
            Some(Q::N(v)) => v.into_iter().map(|f| norm_to_int(f) as i64).collect(),
        }
    }

    pub fn get_floatv(&mut self, pname: u32) -> Vec<f32> {
        match self.query(pname) {
            None => Vec::new(),
            Some(Q::B(v)) => v.into_iter().map(|b| b as u8 as f32).collect(),
            Some(Q::I(v)) => v.into_iter().map(|x| x as f32).collect(),
            Some(Q::F(v)) | Some(Q::N(v)) => v,
        }
    }

    pub fn get_booleanv(&mut self, pname: u32) -> Vec<bool> {
        match self.query(pname) {
            None => Vec::new(),
            Some(Q::B(v)) => v,
            Some(Q::I(v)) => v.into_iter().map(|x| x != 0).collect(),
            Some(Q::F(v)) | Some(Q::N(v)) => v.into_iter().map(|f| f != 0.0).collect(),
        }
    }

    pub fn get_string(&mut self, name: u32) -> Option<String> {
        Some(match name {
            gl::VENDOR => "Mozilla".to_string(),
            gl::RENDERER => format!("gl-wgpu ({})", self.gpu.adapter_info().name),
            gl::VERSION if self.es3 => "OpenGL ES 3.0 gl-wgpu".to_string(),
            gl::SHADING_LANGUAGE_VERSION if self.es3 => "OpenGL ES GLSL ES 3.00 gl-wgpu".to_string(),
            gl::VERSION => "OpenGL ES 2.0 gl-wgpu".to_string(),
            gl::SHADING_LANGUAGE_VERSION => "OpenGL ES GLSL ES 1.00 gl-wgpu".to_string(),
            gl::EXTENSIONS => self.caps.extensions.join(" "),
            _ => {
                self.record_error(GlError::InvalidEnum);
                return None;
            }
        })
    }
}
