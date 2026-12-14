use std::collections::HashMap;

use gl_wgpu_glsl::{
    BuiltinLimits, CompileOptions, CompiledShader, ExtensionSet, GlType, LinkLimits, LinkOptions, LinkedProgram, TransformFeedbackMode, TransformFeedbackSpec,
    ScalarKind, Stage, UniformStorage,
};

use crate::backend::GpuProgram;
use crate::gl;
use crate::{ActiveInfo, Context, GlError, ShaderPrecisionFormat};

pub(crate) struct Shader {
    pub ty: u32,
    pub source: Vec<u8>,
    pub compiled: Option<CompiledShader>,
    pub compile_status: bool,
    pub info_log: String,
    pub delete_pending: bool,
    pub attached: u32,
}

#[derive(Default)]
pub(crate) struct Program {
    pub vertex: Option<u32>,
    pub fragment: Option<u32>,
    pub attrib_bindings: Vec<(String, u32)>,
    /// `glBindFragDataLocationIndexedEXT` (name, color number, index).
    pub frag_data_bindings: Vec<(String, u32, u32)>,
    /// `glTransformFeedbackVaryings` state for the next link.
    pub tf_varyings: Vec<String>,
    pub tf_mode: u32,
    pub binary_retrievable_hint: bool,
    pub link_status: bool,
    pub info_log: String,
    pub validate_status: bool,
    pub executable: Option<u64>,
    pub delete_pending: bool,
}

pub(crate) enum ShaderOrProgram {
    Shader(Shader),
    Program(Program),
}

/// Shaders and programs share one name space.
pub(crate) struct ShaderPrograms {
    objects: HashMap<u32, ShaderOrProgram>,
    next: u32,
}

impl Default for ShaderPrograms {
    fn default() -> Self {
        ShaderPrograms {
            objects: HashMap::new(),
            next: 1,
        }
    }
}

impl ShaderPrograms {
    fn insert(&mut self, o: ShaderOrProgram) -> u32 {
        while self.objects.contains_key(&self.next) || self.next == 0 {
            self.next = self.next.wrapping_add(1);
        }
        let name = self.next;
        self.objects.insert(name, o);
        self.next = self.next.wrapping_add(1);
        name
    }
}

/// The result of a successful link: reflection, wgpu objects and uniform
/// values. Shared by the program object and the current-program binding, so
/// that a failed relink leaves a current program usable.
pub(crate) struct Executable {
    pub linked: LinkedProgram,
    pub gpu: GpuProgram,
    pub uniform_data: Vec<u8>,
    /// Texture unit per sampler element, parallel to `linked.uniforms`.
    pub sampler_units: Vec<Vec<u32>>,
    /// `GL_TRANSFORM_FEEDBACK_BUFFER_MODE` at link time.
    pub tf_mode: u32,
    /// Uniform buffer binding point per entry of `linked.uniform_blocks`.
    pub block_bindings: Vec<u32>,
    locations: HashMap<u32, (usize, u32)>,
    refs: u32,
}

/// An entry of the GL active uniform list: default-block uniforms and
/// samplers first, then uniform block members (once per block array).
pub(crate) struct ActiveUniform<'a> {
    pub name: &'a String,
    pub ty: GlType,
    pub array_size: u32,
    /// Block index, offset, array stride, matrix stride and row-major flag;
    /// `None` outside blocks.
    pub block: Option<(usize, &'a gl_wgpu_glsl::UniformBlockMember)>,
}

impl Executable {
    pub(crate) fn active_uniforms(&self) -> Vec<ActiveUniform<'_>> {
        let mut out: Vec<ActiveUniform> = self
            .linked
            .uniforms
            .iter()
            .map(|u| ActiveUniform {
                name: &u.name,
                ty: u.ty,
                array_size: u.array_size,
                block: None,
            })
            .collect();
        let first = out.len();
        for (bi, b) in self.linked.uniform_blocks.iter().enumerate() {
            for m in &b.members {
                if out[first..].iter().any(|u| u.name == &m.name) {
                    continue;
                }
                out.push(ActiveUniform {
                    name: &m.name,
                    ty: m.ty,
                    array_size: m.array_size,
                    block: Some((bi, m)),
                });
            }
        }
        out
    }

    fn new(linked: LinkedProgram, gpu: GpuProgram) -> Self {
        let size = linked.default_block.map_or(0, |b| b.size as usize);
        let mut locations = HashMap::new();
        let mut sampler_units = Vec::new();
        for (i, u) in linked.uniforms.iter().enumerate() {
            for e in 0..u.array_size.max(1) {
                locations.insert(u.location + e, (i, e));
            }
            sampler_units.push(match &u.storage {
                UniformStorage::Sampler { slots } => vec![0; slots.len()],
                _ => Vec::new(),
            });
        }
        Executable {
            uniform_data: vec![0; size.next_multiple_of(16).max(16)],
            block_bindings: vec![0; linked.uniform_blocks.len()],
            linked,
            gpu,
            sampler_units,
            tf_mode: gl::INTERLEAVED_ATTRIBS,
            locations,
            refs: 0,
        }
    }
}

pub(crate) fn parse_array_name(name: &str) -> (&str, Option<u32>) {
    if let Some(stripped) = name.strip_suffix(']') {
        if let Some(open) = stripped.rfind('[') {
            let digits = &stripped[open + 1..];
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                if digits.len() > 1 && digits.starts_with('0') {
                    return (name, None);
                }
                if let Ok(i) = digits.parse() {
                    return (&stripped[..open], Some(i));
                }
            }
        }
    }
    (name, None)
}

#[derive(Clone, Copy)]
pub(crate) enum Values<'a> {
    F32(&'a [f32]),
    I32(&'a [i32]),
    U32(&'a [u32]),
}

impl Values<'_> {
    fn len(&self) -> usize {
        match self {
            Values::F32(v) => v.len(),
            Values::I32(v) => v.len(),
            Values::U32(v) => v.len(),
        }
    }

    fn as_bits(&self, i: usize, kind: ScalarKind) -> u32 {
        match (self, kind) {
            (Values::F32(v), ScalarKind::Bool) => (v[i] != 0.0) as u32,
            (Values::I32(v), ScalarKind::Bool) => (v[i] != 0) as u32,
            (Values::U32(v), ScalarKind::Bool) => (v[i] != 0) as u32,
            (Values::F32(v), _) => v[i].to_bits(),
            (Values::I32(v), _) => v[i] as u32,
            (Values::U32(v), _) => v[i],
        }
    }
}

impl Context {
    pub(crate) fn compile_options(&self) -> CompileOptions {
        let c = &self.caps;
        let mut options = CompileOptions {
            extensions: ExtensionSet::empty(),
            limits: BuiltinLimits {
                max_vertex_attribs: c.max_vertex_attribs,
                max_vertex_uniform_vectors: c.max_vertex_uniform_vectors,
                max_fragment_uniform_vectors: c.max_fragment_uniform_vectors,
                max_varying_vectors: c.max_varying_vectors,
                max_vertex_texture_image_units: c.max_vertex_texture_units,
                max_combined_texture_image_units: c.max_combined_texture_units,
                max_texture_image_units: c.max_texture_units,
                max_draw_buffers: if self.es3 { c.max_draw_buffers } else { 1 },
                ..BuiltinLimits::default()
            },
            ..Default::default()
        };
        if c.dual_source_blending {
            options.extensions.insert(gl_wgpu_glsl::Extension::ExtBlendFuncExtended);
        }
        if let Some(hook) = self.compile_options_hook {
            hook(&mut options);
        }
        options
    }

    pub(crate) fn link_limits(&self) -> LinkLimits {
        LinkLimits {
            max_vertex_attribs: self.caps.max_vertex_attribs,
            max_varying_vectors: self.caps.max_varying_vectors,
            max_draw_buffers: if self.es3 { self.caps.max_draw_buffers } else { 1 },
            max_vertex_uniform_blocks: self.caps.max_uniform_blocks_per_stage,
            max_fragment_uniform_blocks: self.caps.max_uniform_blocks_per_stage,
            max_combined_uniform_blocks: self.caps.max_uniform_blocks_per_stage * 2,
            max_uniform_block_size: self.caps.max_uniform_block_size,
            max_transform_feedback_interleaved_components: crate::transform_feedback::MAX_INTERLEAVED_COMPONENTS,
            max_transform_feedback_separate_components: crate::transform_feedback::MAX_SEPARATE_COMPONENTS,
            ..LinkLimits::default()
        }
    }

    /// Lets an embedder adjust the frontend's `CompileOptions` (for example
    /// to select WebGL rather than ES shader rules) for every later
    /// `glCompileShader`.
    pub fn set_compile_options_hook(&mut self, hook: Option<fn(&mut CompileOptions)>) {
        self.compile_options_hook = hook;
    }

    fn shader_mut(&mut self, name: u32) -> Option<&mut Shader> {
        match self.shader_programs.objects.get(&name) {
            Some(ShaderOrProgram::Shader(_)) => {}
            Some(ShaderOrProgram::Program(_)) => {
                self.record_error(GlError::InvalidOperation);
                return None;
            }
            None => {
                self.record_error(GlError::InvalidValue);
                return None;
            }
        }
        match self.shader_programs.objects.get_mut(&name) {
            Some(ShaderOrProgram::Shader(s)) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn program_mut(&mut self, name: u32) -> Option<&mut Program> {
        match self.shader_programs.objects.get(&name) {
            Some(ShaderOrProgram::Program(_)) => {}
            Some(ShaderOrProgram::Shader(_)) => {
                self.record_error(GlError::InvalidOperation);
                return None;
            }
            None => {
                self.record_error(GlError::InvalidValue);
                return None;
            }
        }
        match self.shader_programs.objects.get_mut(&name) {
            Some(ShaderOrProgram::Program(p)) => Some(p),
            _ => None,
        }
    }

    fn program_ref(&self, name: u32) -> Option<&Program> {
        match self.shader_programs.objects.get(&name) {
            Some(ShaderOrProgram::Program(p)) => Some(p),
            _ => None,
        }
    }

    fn shader_ref(&self, name: u32) -> Option<&Shader> {
        match self.shader_programs.objects.get(&name) {
            Some(ShaderOrProgram::Shader(s)) => Some(s),
            _ => None,
        }
    }

    fn exec_ref(&mut self, id: Option<u64>, add: bool) {
        let Some(id) = id else { return };
        let Some(e) = self.executables.get_mut(&id) else {
            return;
        };
        if add {
            e.refs += 1;
        } else {
            e.refs = e.refs.saturating_sub(1);
            if e.refs == 0 {
                self.executables.remove(&id);
            }
        }
    }

    pub(crate) fn current_executable(&self) -> Option<&Executable> {
        self.executables.get(&self.bindings.executable?)
    }

    pub fn create_shader(&mut self, ty: u32) -> u32 {
        if !matches!(ty, gl::VERTEX_SHADER | gl::FRAGMENT_SHADER) {
            self.record_error(GlError::InvalidEnum);
            return 0;
        }
        self.shader_programs.insert(ShaderOrProgram::Shader(Shader {
            ty,
            source: Vec::new(),
            compiled: None,
            compile_status: false,
            info_log: String::new(),
            delete_pending: false,
            attached: 0,
        }))
    }

    pub fn create_program(&mut self) -> u32 {
        self.shader_programs
            .insert(ShaderOrProgram::Program(Program::default()))
    }

    pub fn is_shader(&mut self, shader: u32) -> bool {
        self.shader_ref(shader).is_some()
    }

    pub fn is_program(&mut self, program: u32) -> bool {
        self.program_ref(program).is_some()
    }

    pub fn shader_source(&mut self, shader: u32, count: i32, strings: &[&[u8]]) {
        if count < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        if strings.len() < count as usize {
            return self.record_error(GlError::InvalidValue);
        }
        let Some(s) = self.shader_mut(shader) else { return };
        s.source = strings[..count as usize].concat();
    }

    pub fn compile_shader(&mut self, shader: u32) {
        let opts = self.compile_options();
        let Some(s) = self.shader_mut(shader) else { return };
        let stage = if s.ty == gl::VERTEX_SHADER {
            Stage::Vertex
        } else {
            Stage::Fragment
        };
        let result = match std::str::from_utf8(&s.source) {
            Ok(src) => gl_wgpu_glsl::compile(stage, src, &opts),
            Err(_) => Err(gl_wgpu_glsl::CompileError {
                info_log: "ERROR: 0:0: invalid character in shader source\n".into(),
            }),
        };
        match result {
            Ok(c) => {
                s.info_log = c.info_log().to_string();
                s.compiled = Some(c);
                s.compile_status = true;
            }
            Err(e) => {
                s.info_log = e.info_log;
                s.compiled = None;
                s.compile_status = false;
            }
        }
    }

    pub fn release_shader_compiler(&mut self) {}

    pub fn shader_binary(&mut self, n: i32, shaders: &[u32], binaryformat: u32, binary: &[u8]) {
        let _ = (shaders, binaryformat, binary);
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        self.record_error(GlError::InvalidEnum)
    }

    pub fn attach_shader(&mut self, program: u32, shader: u32) {
        let Some(p) = self.program_mut(program) else { return };
        let (vs, fs) = (p.vertex, p.fragment);
        let Some(s) = self.shader_mut(shader) else { return };
        let slot_taken = if s.ty == gl::VERTEX_SHADER { vs } else { fs };
        if slot_taken.is_some() {
            return self.record_error(GlError::InvalidOperation);
        }
        s.attached += 1;
        let is_vertex = s.ty == gl::VERTEX_SHADER;
        let p = self.program_mut(program).unwrap();
        if is_vertex {
            p.vertex = Some(shader);
        } else {
            p.fragment = Some(shader);
        }
    }

    fn release_shader(&mut self, shader: u32) {
        if let Some(ShaderOrProgram::Shader(s)) = self.shader_programs.objects.get_mut(&shader) {
            s.attached = s.attached.saturating_sub(1);
            if s.attached == 0 && s.delete_pending {
                self.shader_programs.objects.remove(&shader);
            }
        }
    }

    pub fn detach_shader(&mut self, program: u32, shader: u32) {
        if self.program_mut(program).is_none() || self.shader_mut(shader).is_none() {
            return;
        }
        let p = self.program_mut(program).unwrap();
        if p.vertex == Some(shader) {
            p.vertex = None;
        } else if p.fragment == Some(shader) {
            p.fragment = None;
        } else {
            return self.record_error(GlError::InvalidOperation);
        }
        self.release_shader(shader);
    }

    pub fn delete_shader(&mut self, shader: u32) {
        if shader == 0 {
            return;
        }
        let Some(s) = self.shader_mut(shader) else { return };
        s.delete_pending = true;
        if s.attached == 0 {
            self.shader_programs.objects.remove(&shader);
        }
    }

    fn destroy_program(&mut self, program: u32) {
        if let Some(ShaderOrProgram::Program(p)) = self.shader_programs.objects.remove(&program) {
            for s in [p.vertex, p.fragment].into_iter().flatten() {
                self.release_shader(s);
            }
            self.exec_ref(p.executable, false);
        }
    }

    pub fn delete_program(&mut self, program: u32) {
        if program == 0 {
            return;
        }
        let Some(p) = self.program_mut(program) else { return };
        p.delete_pending = true;
        if self.bindings.program != program {
            self.destroy_program(program);
        }
    }

    pub fn bind_attrib_location(&mut self, program: u32, index: u32, name: &str) {
        if index >= self.caps.max_vertex_attribs {
            return self.record_error(GlError::InvalidValue);
        }
        if name.starts_with("gl_") {
            return self.record_error(GlError::InvalidOperation);
        }
        let Some(p) = self.program_mut(program) else { return };
        p.attrib_bindings.push((name.to_string(), index));
    }

    pub fn bind_frag_data_location_indexed_ext(&mut self, program: u32, color_number: u32, index: u32, name: &str) {
        if !self.caps.dual_source_blending {
            return self.record_error(GlError::InvalidOperation);
        }
        let max = if index == 0 { self.link_limits().max_draw_buffers } else { 1 };
        if index > 1 || color_number >= max {
            return self.record_error(GlError::InvalidValue);
        }
        if name.starts_with("gl_") {
            return self.record_error(GlError::InvalidOperation);
        }
        let Some(p) = self.program_mut(program) else { return };
        p.frag_data_bindings.push((name.to_string(), color_number, index));
    }

    pub fn bind_frag_data_location_ext(&mut self, program: u32, color_number: u32, name: &str) {
        self.bind_frag_data_location_indexed_ext(program, color_number, 0, name)
    }

    pub fn get_frag_data_index_ext(&mut self, program: u32, name: &str) -> i32 {
        if !self.caps.dual_source_blending {
            self.record_error(GlError::InvalidOperation);
            return -1;
        }
        let Some(p) = self.program_mut(program) else { return -1 };
        if !p.link_status {
            self.record_error(GlError::InvalidOperation);
            return -1;
        }
        let Some(e) = self.executable_of(program) else { return -1 };
        let (base, index) = parse_array_name(name);
        for o in &self.executables[&e].linked.fragment_outputs {
            let oname = o.name.strip_suffix("[0]").unwrap_or(&o.name);
            if o.name == name || oname == name || index.is_some_and(|i| oname == base && i < o.array_size.max(1)) {
                return o.index as i32;
            }
        }
        -1
    }

    pub fn link_program(&mut self, program: u32) {
        let active_exec = self.tf.executable.filter(|_| self.tf.active);
        let Some(p) = self.program_mut(program) else { return };
        if active_exec.is_some() && p.executable == active_exec {
            return self.record_error(GlError::InvalidOperation);
        }
        let Some(p) = self.program_mut(program) else { return };
        let (vs, fs) = (p.vertex, p.fragment);
        let bindings = p.attrib_bindings.clone();
        let frag_data_bindings = p.frag_data_bindings.clone();
        let tf_varyings = p.tf_varyings.clone();
        let tf_mode = if p.tf_mode == gl::SEPARATE_ATTRIBS {
            TransformFeedbackMode::Separate
        } else {
            TransformFeedbackMode::Interleaved
        };
        let limits = self.link_limits();
        let compiled = |n: Option<u32>| -> Option<&CompiledShader> {
            self.shader_ref(n?)?.compiled.as_ref()
        };
        let result = match (compiled(vs), compiled(fs)) {
            (Some(v), Some(f)) => gl_wgpu_glsl::link(
                v,
                f,
                &LinkOptions {
                    attrib_bindings: &bindings,
                    frag_data_bindings: &frag_data_bindings,
                    transform_feedback: (!tf_varyings.is_empty()).then_some(TransformFeedbackSpec {
                        varyings: &tf_varyings,
                        mode: tf_mode,
                    }),
                    limits,
                    ..Default::default()
                },
            )
            .map_err(|e| e.info_log),
            (None, _) if vs.is_none() => Err("ERROR: no vertex shader attached\n".to_string()),
            (_, None) if fs.is_none() => Err("ERROR: no fragment shader attached\n".to_string()),
            _ => Err("ERROR: attached shader is not compiled\n".to_string()),
        };
        self.finish_link(program, result);
    }

    /// Testing hook: links `program` with a prebuilt `LinkedProgram` instead
    /// of the shaders attached to it, as if `glLinkProgram` had run.
    pub fn install_linked_program(&mut self, program: u32, linked: LinkedProgram) {
        if self.program_mut(program).is_none() {
            return;
        }
        self.finish_link(program, Ok(linked));
    }

    fn finish_link(&mut self, program: u32, result: Result<LinkedProgram, String>) {
        let result = result.and_then(|linked| {
            let gpu = self.gpu.create_program(&linked).map_err(|e| format!("ERROR: {e}\n"))?;
            Ok((linked, gpu))
        });
        let old = self.program_ref(program).and_then(|p| p.executable);
        self.exec_ref(old, false);
        let is_current = self.bindings.program == program;
        let p = self.program_mut(program).unwrap();
        match result {
            Ok((linked, gpu)) => {
                p.info_log = linked.info_log.clone();
                p.link_status = true;
                let tf_mode = if p.tf_mode == gl::SEPARATE_ATTRIBS { gl::SEPARATE_ATTRIBS } else { gl::INTERLEAVED_ATTRIBS };
                let id = self.next_executable;
                self.next_executable += 1;
                let mut exec = Executable::new(linked, gpu);
                exec.tf_mode = tf_mode;
                self.executables.insert(id, exec);
                let p = self.program_mut(program).unwrap();
                p.executable = Some(id);
                self.exec_ref(Some(id), true);
                if is_current {
                    let old = self.bindings.executable.replace(id);
                    self.exec_ref(Some(id), true);
                    self.exec_ref(old, false);
                }
            }
            Err(log) => {
                p.info_log = log;
                p.link_status = false;
                p.executable = None;
            }
        }
    }

    pub fn use_program(&mut self, program: u32) {
        if self.tf_active_unpaused() {
            return self.record_error(GlError::InvalidOperation);
        }
        let exec = if program == 0 {
            None
        } else {
            let Some(p) = self.program_mut(program) else { return };
            if !p.link_status {
                return self.record_error(GlError::InvalidOperation);
            }
            p.executable
        };
        let old_program = self.bindings.program;
        self.exec_ref(exec, true);
        let old = std::mem::replace(&mut self.bindings.executable, exec);
        self.exec_ref(old, false);
        self.bindings.program = program;
        if old_program != program
            && self.program_ref(old_program).is_some_and(|p| p.delete_pending)
        {
            self.destroy_program(old_program);
        }
    }

    pub fn validate_program(&mut self, program: u32) {
        let Some(p) = self.program_mut(program) else { return };
        let exec = p.executable;
        let ok = p.link_status && exec.is_some_and(|e| self.sampler_conflict(e).is_none());
        self.program_mut(program).unwrap().validate_status = ok;
    }

    /// ES 2.0 section 2.10.4: samplers of different types may not use the
    /// same texture unit.
    pub(crate) fn sampler_conflict(&self, exec: u64) -> Option<u32> {
        let e = self.executables.get(&exec)?;
        let mut seen: HashMap<u32, GlType> = HashMap::new();
        for (u, units) in e.linked.uniforms.iter().zip(&e.sampler_units) {
            for &unit in units {
                if let Some(t) = seen.insert(unit, u.ty) {
                    if t != u.ty {
                        return Some(unit);
                    }
                }
            }
        }
        None
    }

    pub fn get_programiv(&mut self, program: u32, pname: u32) -> Option<i32> {
        let es3 = self.es3;
        let p = self.program_mut(program)?;
        let exec = p.executable;
        let simple = match pname {
            gl::DELETE_STATUS => Some(p.delete_pending as i32),
            gl::LINK_STATUS => Some(p.link_status as i32),
            gl::VALIDATE_STATUS => Some(p.validate_status as i32),
            gl::INFO_LOG_LENGTH => Some(if p.info_log.is_empty() {
                0
            } else {
                p.info_log.len() as i32 + 1
            }),
            gl::ATTACHED_SHADERS => Some(p.vertex.is_some() as i32 + p.fragment.is_some() as i32),
            gl::PROGRAM_BINARY_RETRIEVABLE_HINT if es3 => Some(p.binary_retrievable_hint as i32),
            gl::PROGRAM_BINARY_LENGTH if es3 => Some(0),
            gl::TRANSFORM_FEEDBACK_BUFFER_MODE if self.es3 => {
                Some(exec.and_then(|id| self.executables.get(&id)).map_or(gl::INTERLEAVED_ATTRIBS, |e| e.tf_mode) as i32)
            }
            _ => None,
        };
        if simple.is_some() {
            return simple;
        }
        let e = exec.and_then(|id| self.executables.get(&id));
        let max_len = |names: &mut dyn Iterator<Item = &String>| {
            names.map(|n| n.len() as i32 + 1).max().unwrap_or(0)
        };
        match pname {
            gl::ACTIVE_ATTRIBUTES => Some(e.map_or(0, |e| e.linked.attributes.len() as i32)),
            gl::ACTIVE_ATTRIBUTE_MAX_LENGTH => {
                Some(e.map_or(0, |e| max_len(&mut e.linked.attributes.iter().map(|a| &a.name))))
            }
            gl::TRANSFORM_FEEDBACK_VARYINGS if self.es3 => {
                Some(e.map_or(0, |e| e.linked.transform_feedback_varyings.len() as i32))
            }
            gl::TRANSFORM_FEEDBACK_VARYING_MAX_LENGTH if self.es3 => Some(e.map_or(0, |e| {
                max_len(&mut e.linked.transform_feedback_varyings.iter().map(|v| &v.name))
            })),
            gl::ACTIVE_UNIFORMS => Some(e.map_or(0, |e| e.active_uniforms().len() as i32)),
            gl::ACTIVE_UNIFORM_MAX_LENGTH => {
                Some(e.map_or(0, |e| max_len(&mut e.active_uniforms().iter().map(|u| u.name))))
            }
            gl::ACTIVE_UNIFORM_BLOCKS if self.es3 => Some(e.map_or(0, |e| e.linked.uniform_blocks.len() as i32)),
            gl::ACTIVE_UNIFORM_BLOCK_MAX_NAME_LENGTH if self.es3 => {
                Some(e.map_or(0, |e| max_len(&mut e.linked.uniform_blocks.iter().map(|b| &b.name))))
            }
            _ => {
                self.record_error(GlError::InvalidEnum);
                None
            }
        }
    }

    pub fn get_shaderiv(&mut self, shader: u32, pname: u32) -> Option<i32> {
        let s = self.shader_mut(shader)?;
        let len = |n: usize| if n == 0 { 0 } else { n as i32 + 1 };
        match pname {
            gl::SHADER_TYPE => Some(s.ty as i32),
            gl::DELETE_STATUS => Some(s.delete_pending as i32),
            gl::COMPILE_STATUS => Some(s.compile_status as i32),
            gl::INFO_LOG_LENGTH => Some(len(s.info_log.len())),
            gl::SHADER_SOURCE_LENGTH => Some(len(s.source.len())),
            _ => {
                self.record_error(GlError::InvalidEnum);
                None
            }
        }
    }

    pub fn get_program_info_log(&mut self, program: u32) -> Option<String> {
        Some(self.program_mut(program)?.info_log.clone())
    }

    pub fn get_shader_info_log(&mut self, shader: u32) -> Option<String> {
        Some(self.shader_mut(shader)?.info_log.clone())
    }

    pub fn get_shader_source(&mut self, shader: u32) -> Option<Vec<u8>> {
        Some(self.shader_mut(shader)?.source.clone())
    }

    pub fn get_attached_shaders(&mut self, program: u32, max_count: i32) -> Vec<u32> {
        if max_count < 0 {
            self.record_error(GlError::InvalidValue);
            return Vec::new();
        }
        let Some(p) = self.program_mut(program) else {
            return Vec::new();
        };
        [p.vertex, p.fragment]
            .into_iter()
            .flatten()
            .take(max_count as usize)
            .collect()
    }

    pub fn get_shader_precision_format(&mut self, shadertype: u32, precisiontype: u32) -> Option<ShaderPrecisionFormat> {
        if !matches!(shadertype, gl::VERTEX_SHADER | gl::FRAGMENT_SHADER) {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        match precisiontype {
            gl::LOW_FLOAT | gl::MEDIUM_FLOAT | gl::HIGH_FLOAT => Some(ShaderPrecisionFormat {
                range: [127, 127],
                precision: 23,
            }),
            gl::LOW_INT | gl::MEDIUM_INT | gl::HIGH_INT => Some(ShaderPrecisionFormat {
                range: [31, 30],
                precision: 0,
            }),
            _ => {
                self.record_error(GlError::InvalidEnum);
                None
            }
        }
    }

    fn linked_executable(&mut self, program: u32) -> Option<u64> {
        let p = self.program_mut(program)?;
        if !p.link_status {
            self.record_error(GlError::InvalidOperation);
            return None;
        }
        p.executable
    }

    pub fn get_attrib_location(&mut self, program: u32, name: &str) -> i32 {
        let Some(e) = self.linked_executable(program) else {
            return -1;
        };
        if name.starts_with("gl_") {
            return -1;
        }
        let e = &self.executables[&e];
        e.linked
            .attributes
            .iter()
            .find(|a| a.name == name)
            .map_or(-1, |a| a.location as i32)
    }

    pub fn get_uniform_location(&mut self, program: u32, name: &str) -> i32 {
        let Some(e) = self.linked_executable(program) else {
            return -1;
        };
        if name.starts_with("gl_") {
            return -1;
        }
        let (base, index) = parse_array_name(name);
        for u in &self.executables[&e].linked.uniforms {
            if let Some(ubase) = u.name.strip_suffix("[0]") {
                if ubase == base {
                    let i = index.unwrap_or(0);
                    if i < u.array_size {
                        return (u.location + i) as i32;
                    }
                    return -1;
                }
            } else if u.name == name {
                return u.location as i32;
            }
        }
        -1
    }

    pub fn get_active_attrib(&mut self, program: u32, index: u32) -> Option<ActiveInfo> {
        let exec = self.program_mut(program)?.executable;
        let a = exec
            .and_then(|e| self.executables.get(&e))
            .and_then(|e| e.linked.attributes.get(index as usize))
            .cloned();
        match a {
            Some(a) => Some(ActiveInfo {
                name: a.name,
                size: a.array_size.max(1) as i32,
                ty: a.ty.gl_enum(),
            }),
            None => {
                self.record_error(GlError::InvalidValue);
                None
            }
        }
    }

    pub fn get_active_uniform(&mut self, program: u32, index: u32) -> Option<ActiveInfo> {
        let exec = self.program_mut(program)?.executable;
        let u = exec
            .and_then(|e| self.executables.get(&e))
            .and_then(|e| e.active_uniforms().into_iter().nth(index as usize));
        match u {
            Some(u) => Some(ActiveInfo {
                name: u.name.clone(),
                size: u.array_size.max(1) as i32,
                ty: u.ty.gl_enum(),
            }),
            None => {
                self.record_error(GlError::InvalidValue);
                None
            }
        }
    }

    /// Shared body of the `glUniform*` entry points. `shape` is (columns,
    /// rows) of the call's type; `matrix` distinguishes `glUniformMatrix*`.
    pub(crate) fn set_uniform(&mut self, location: i32, count: i32, shape: (u32, u32), matrix: bool, transpose: bool, values: Values) {
        let Some(exec) = self.bindings.executable else {
            return self.record_error(GlError::InvalidOperation);
        };
        if count < 0 || (transpose && !self.es3) {
            return self.record_error(GlError::InvalidValue);
        }
        if location == -1 {
            return;
        }
        let max_unit = self.caps.max_combined_texture_units;
        let e = self.executables.get_mut(&exec).unwrap();
        let Some(&(ui, elem)) = (location >= 0).then(|| e.locations.get(&(location as u32))).flatten() else {
            return self.record_error(GlError::InvalidOperation);
        };
        let u = &e.linked.uniforms[ui];
        let call_kind = match values {
            Values::F32(_) => ScalarKind::Float,
            Values::I32(_) => ScalarKind::Int,
            Values::U32(_) => ScalarKind::Uint,
        };
        let type_ok = if u.ty.is_sampler() {
            !matrix && call_kind == ScalarKind::Int && shape == (1, 1)
        } else {
            let kind = u.ty.scalar_kind().unwrap();
            u.ty.shape() == Some(shape)
                && (u.ty.is_matrix() == matrix)
                && match kind {
                    ScalarKind::Bool => !matrix,
                    k => k == call_kind,
                }
        };
        if !type_ok {
            return self.record_error(GlError::InvalidOperation);
        }
        if count > 1 && !u.is_array {
            return self.record_error(GlError::InvalidOperation);
        }
        let n = (shape.0 * shape.1) as usize;
        let count = (count as u32).min(u.array_size.max(1) - elem) as usize;
        if values.len() < count * n {
            return self.record_error(GlError::InvalidValue);
        }
        match &u.storage {
            UniformStorage::Sampler { .. } => {
                let Values::I32(v) = values else { unreachable!() };
                if v[..count].iter().any(|&x| x < 0 || x as u32 >= max_unit) {
                    return self.record_error(GlError::InvalidValue);
                }
                for i in 0..count {
                    e.sampler_units[ui][elem as usize + i] = v[i] as u32;
                }
            }
            UniformStorage::DefaultBlock {
                offset,
                array_stride,
                matrix_stride,
            } => {
                let kind = u.ty.scalar_kind().unwrap();
                let (cols, rows) = shape;
                for i in 0..count {
                    let base = *offset as usize + (elem as usize + i) * *array_stride as usize;
                    for c in 0..cols as usize {
                        for r in 0..rows as usize {
                            let src = if transpose {
                                i * n + r * cols as usize + c
                            } else {
                                i * n + c * rows as usize + r
                            };
                            let dst = base + c * *matrix_stride as usize + r * 4;
                            let bits = values.as_bits(src, kind);
                            if let Some(d) = e.uniform_data.get_mut(dst..dst + 4) {
                                d.copy_from_slice(&bits.to_ne_bytes());
                            }
                        }
                    }
                }
            }
        }
    }

    fn get_uniform_bits(&mut self, program: u32, location: i32) -> Option<(ScalarKind, Vec<u32>)> {
        let exec = self.linked_executable(program)?;
        let e = &self.executables[&exec];
        let Some(&(ui, elem)) = (location >= 0).then(|| e.locations.get(&(location as u32))).flatten() else {
            self.record_error(GlError::InvalidOperation);
            return None;
        };
        let u = &e.linked.uniforms[ui];
        match &u.storage {
            UniformStorage::Sampler { .. } => Some((ScalarKind::Int, vec![e.sampler_units[ui][elem as usize]])),
            UniformStorage::DefaultBlock {
                offset,
                array_stride,
                matrix_stride,
            } => {
                let (cols, rows) = u.ty.shape().unwrap();
                let base = *offset as usize + elem as usize * *array_stride as usize;
                let mut out = Vec::new();
                for c in 0..cols as usize {
                    for r in 0..rows as usize {
                        let o = base + c * *matrix_stride as usize + r * 4;
                        let b = e.uniform_data.get(o..o + 4).map_or(0, |b| u32::from_ne_bytes(b.try_into().unwrap()));
                        out.push(b);
                    }
                }
                Some((u.ty.scalar_kind().unwrap(), out))
            }
        }
    }

    pub fn get_uniformfv(&mut self, program: u32, location: i32) -> Vec<f32> {
        let Some((kind, bits)) = self.get_uniform_bits(program, location) else {
            return Vec::new();
        };
        bits.into_iter()
            .map(|b| match kind {
                ScalarKind::Float => f32::from_bits(b),
                ScalarKind::Uint | ScalarKind::Bool => b as f32,
                ScalarKind::Int => b as i32 as f32,
            })
            .collect()
    }

    pub(crate) fn get_uniformuiv_impl(&mut self, program: u32, location: i32) -> Vec<u32> {
        let Some((kind, bits)) = self.get_uniform_bits(program, location) else {
            return Vec::new();
        };
        bits.into_iter()
            .map(|b| match kind {
                ScalarKind::Float => f32::from_bits(b) as u32,
                _ => b,
            })
            .collect()
    }

    pub fn get_uniformiv(&mut self, program: u32, location: i32) -> Vec<i32> {
        let Some((kind, bits)) = self.get_uniform_bits(program, location) else {
            return Vec::new();
        };
        bits.into_iter()
            .map(|b| match kind {
                ScalarKind::Float => f32::from_bits(b) as i32,
                _ => b as i32,
            })
            .collect()
    }

    pub fn uniform_1f(&mut self, location: i32, v0: f32) {
        self.set_uniform(location, 1, (1, 1), false, false, Values::F32(&[v0]))
    }
    pub fn uniform_2f(&mut self, location: i32, v0: f32, v1: f32) {
        self.set_uniform(location, 1, (1, 2), false, false, Values::F32(&[v0, v1]))
    }
    pub fn uniform_3f(&mut self, location: i32, v0: f32, v1: f32, v2: f32) {
        self.set_uniform(location, 1, (1, 3), false, false, Values::F32(&[v0, v1, v2]))
    }
    pub fn uniform_4f(&mut self, location: i32, v0: f32, v1: f32, v2: f32, v3: f32) {
        self.set_uniform(location, 1, (1, 4), false, false, Values::F32(&[v0, v1, v2, v3]))
    }
    pub fn uniform_1i(&mut self, location: i32, v0: i32) {
        self.set_uniform(location, 1, (1, 1), false, false, Values::I32(&[v0]))
    }
    pub fn uniform_2i(&mut self, location: i32, v0: i32, v1: i32) {
        self.set_uniform(location, 1, (1, 2), false, false, Values::I32(&[v0, v1]))
    }
    pub fn uniform_3i(&mut self, location: i32, v0: i32, v1: i32, v2: i32) {
        self.set_uniform(location, 1, (1, 3), false, false, Values::I32(&[v0, v1, v2]))
    }
    pub fn uniform_4i(&mut self, location: i32, v0: i32, v1: i32, v2: i32, v3: i32) {
        self.set_uniform(location, 1, (1, 4), false, false, Values::I32(&[v0, v1, v2, v3]))
    }
    pub fn uniform_1fv(&mut self, location: i32, count: i32, value: &[f32]) {
        self.set_uniform(location, count, (1, 1), false, false, Values::F32(value))
    }
    pub fn uniform_2fv(&mut self, location: i32, count: i32, value: &[f32]) {
        self.set_uniform(location, count, (1, 2), false, false, Values::F32(value))
    }
    pub fn uniform_3fv(&mut self, location: i32, count: i32, value: &[f32]) {
        self.set_uniform(location, count, (1, 3), false, false, Values::F32(value))
    }
    pub fn uniform_4fv(&mut self, location: i32, count: i32, value: &[f32]) {
        self.set_uniform(location, count, (1, 4), false, false, Values::F32(value))
    }
    pub fn uniform_1iv(&mut self, location: i32, count: i32, value: &[i32]) {
        self.set_uniform(location, count, (1, 1), false, false, Values::I32(value))
    }
    pub fn uniform_2iv(&mut self, location: i32, count: i32, value: &[i32]) {
        self.set_uniform(location, count, (1, 2), false, false, Values::I32(value))
    }
    pub fn uniform_3iv(&mut self, location: i32, count: i32, value: &[i32]) {
        self.set_uniform(location, count, (1, 3), false, false, Values::I32(value))
    }
    pub fn uniform_4iv(&mut self, location: i32, count: i32, value: &[i32]) {
        self.set_uniform(location, count, (1, 4), false, false, Values::I32(value))
    }
    pub fn uniform_matrix_2fv(&mut self, location: i32, count: i32, transpose: bool, value: &[f32]) {
        self.set_uniform(location, count, (2, 2), true, transpose, Values::F32(value))
    }
    pub fn uniform_matrix_3fv(&mut self, location: i32, count: i32, transpose: bool, value: &[f32]) {
        self.set_uniform(location, count, (3, 3), true, transpose, Values::F32(value))
    }
    pub fn uniform_matrix_4fv(&mut self, location: i32, count: i32, transpose: bool, value: &[f32]) {
        self.set_uniform(location, count, (4, 4), true, transpose, Values::F32(value))
    }
}

#[cfg(test)]
mod tests {
    use super::parse_array_name;

    #[test]
    fn array_names() {
        assert_eq!(parse_array_name("a[3]"), ("a", Some(3)));
        assert_eq!(parse_array_name("s[1].f"), ("s[1].f", None));
        assert_eq!(parse_array_name("s[1].f[2]"), ("s[1].f", Some(2)));
        assert_eq!(parse_array_name("a[01]"), ("a[01]", None));
        assert_eq!(parse_array_name("a"), ("a", None));
    }
}
