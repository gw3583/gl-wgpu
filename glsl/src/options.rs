/// A GLSL ES extension the frontend knows how to implement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Extension {
    OesStandardDerivatives,
    ExtShaderTextureLod,
    ExtFragDepth,
    ExtDrawBuffers,
    OesEglImageExternal,
    OesEglImageExternalEssl3,
    ExtBlendFuncExtended,
}

impl Extension {
    pub const ALL: &'static [Extension] = &[
        Extension::OesStandardDerivatives,
        Extension::ExtShaderTextureLod,
        Extension::ExtFragDepth,
        Extension::ExtDrawBuffers,
        Extension::OesEglImageExternal,
        Extension::OesEglImageExternalEssl3,
        Extension::ExtBlendFuncExtended,
    ];

    /// The name used in `#extension` directives and `GL_EXTENSIONS`.
    pub fn name(self) -> &'static str {
        match self {
            Extension::OesStandardDerivatives => "GL_OES_standard_derivatives",
            Extension::ExtShaderTextureLod => "GL_EXT_shader_texture_lod",
            Extension::ExtFragDepth => "GL_EXT_frag_depth",
            Extension::ExtDrawBuffers => "GL_EXT_draw_buffers",
            Extension::OesEglImageExternal => "GL_OES_EGL_image_external",
            Extension::OesEglImageExternalEssl3 => "GL_OES_EGL_image_external_essl3",
            Extension::ExtBlendFuncExtended => "GL_EXT_blend_func_extended",
        }
    }

    pub fn from_name(name: &str) -> Option<Extension> {
        Self::ALL.iter().copied().find(|e| e.name() == name)
    }
}

/// The set of extensions a shader may enable with `#extension`. Anything not in
/// the set behaves as an unsupported extension.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExtensionSet {
    bits: u64,
}

impl ExtensionSet {
    pub const fn empty() -> Self {
        ExtensionSet { bits: 0 }
    }

    pub fn all() -> Self {
        Extension::ALL.iter().copied().collect()
    }

    pub fn insert(&mut self, ext: Extension) {
        self.bits |= 1 << ext as u8;
    }

    pub fn remove(&mut self, ext: Extension) {
        self.bits &= !(1 << ext as u8);
    }

    pub fn contains(&self, ext: Extension) -> bool {
        self.bits & (1 << ext as u8) != 0
    }

    pub fn iter(&self) -> impl Iterator<Item = Extension> + '_ {
        Extension::ALL.iter().copied().filter(|e| self.contains(*e))
    }
}

impl FromIterator<Extension> for ExtensionSet {
    fn from_iter<I: IntoIterator<Item = Extension>>(iter: I) -> Self {
        let mut set = ExtensionSet::empty();
        for ext in iter {
            set.insert(ext);
        }
        set
    }
}

/// Values of the `gl_Max*` / `gl_*TexelOffset` built-in constants. Where ESSL
/// 1.00 and 3.00 name the same limit differently, one field serves both.
/// Defaults are the ES 3.0 minimums.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BuiltinLimits {
    pub max_vertex_attribs: u32,
    pub max_vertex_uniform_vectors: u32,
    pub max_fragment_uniform_vectors: u32,
    /// `gl_MaxVaryingVectors` (both versions).
    pub max_varying_vectors: u32,
    /// `gl_MaxVertexOutputVectors` (3.00).
    pub max_vertex_output_vectors: u32,
    /// `gl_MaxFragmentInputVectors` (3.00).
    pub max_fragment_input_vectors: u32,
    pub max_vertex_texture_image_units: u32,
    pub max_combined_texture_image_units: u32,
    pub max_texture_image_units: u32,
    pub max_draw_buffers: u32,
    pub min_program_texel_offset: i32,
    pub max_program_texel_offset: i32,
    /// `gl_MaxDualSourceDrawBuffersEXT`, only visible with `GL_EXT_blend_func_extended`.
    pub max_dual_source_draw_buffers: u32,
}

impl Default for BuiltinLimits {
    fn default() -> Self {
        BuiltinLimits {
            max_vertex_attribs: 16,
            max_vertex_uniform_vectors: 256,
            max_fragment_uniform_vectors: 224,
            max_varying_vectors: 15,
            max_vertex_output_vectors: 16,
            max_fragment_input_vectors: 15,
            max_vertex_texture_image_units: 16,
            max_combined_texture_image_units: 32,
            max_texture_image_units: 16,
            max_draw_buffers: 4,
            min_program_texel_offset: -8,
            max_program_texel_offset: 7,
            max_dual_source_draw_buffers: 1,
        }
    }
}

/// Which specification's rules apply where OpenGL ES and WebGL differ.
///
/// Behaviours gated on `WebGl` (all others follow the ES specs):
/// - `#if`: `defined` produced by macro expansion is an error (ES: evaluated,
///   and `defined` is never macro-expanded inside `#if`).
/// - `#define defined` / `#undef defined` are errors (ES: allowed).
/// - `layout(packed)` uniform blocks are a compile error (ES: accepted, and
///   a packed/shared mismatch fails at link).
/// - `image1DShadow`, `image2DShadow`, `image1DArrayShadow` and
///   `image2DArrayShadow` are reserved in ESSL 3.00 (ES: identifiers).
/// - ESSL 1.00 Appendix A loop and indexing restrictions are enforced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SpecMode {
    #[default]
    Es,
    WebGl,
}

#[derive(Clone, Debug, Default)]
pub struct CompileOptions {
    pub extensions: ExtensionSet,
    pub limits: BuiltinLimits,
    pub mode: SpecMode,
}

/// Implementation limits enforced at link time that have no built-in constant.
/// Defaults are the ES 3.0 minimums.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LinkLimits {
    pub max_vertex_uniform_blocks: u32,
    pub max_fragment_uniform_blocks: u32,
    pub max_combined_uniform_blocks: u32,
    pub max_uniform_block_size: u32,
    pub max_transform_feedback_interleaved_components: u32,
    pub max_transform_feedback_separate_attribs: u32,
    pub max_transform_feedback_separate_components: u32,
    /// `GL_MAX_VERTEX_ATTRIBS`; a matrix attribute takes one per column.
    pub max_vertex_attribs: u32,
    /// Varying `@location`s available between the stages (one per vector,
    /// matrix column or array element; no GL packing).
    pub max_varying_vectors: u32,
    pub max_draw_buffers: u32,
    /// `GL_MAX_DUAL_SOURCE_DRAW_BUFFERS_EXT`.
    pub max_dual_source_draw_buffers: u32,
}

impl Default for LinkLimits {
    fn default() -> Self {
        LinkLimits {
            max_vertex_uniform_blocks: 12,
            max_fragment_uniform_blocks: 12,
            max_combined_uniform_blocks: 24,
            max_uniform_block_size: 16384,
            max_transform_feedback_interleaved_components: 64,
            max_transform_feedback_separate_attribs: 4,
            max_transform_feedback_separate_components: 4,
            max_vertex_attribs: 16,
            max_varying_vectors: 15,
            max_draw_buffers: 4,
            max_dual_source_draw_buffers: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransformFeedbackMode {
    Interleaved,
    Separate,
}

/// State set by `glTransformFeedbackVaryings` before link.
#[derive(Clone, Copy, Debug)]
pub struct TransformFeedbackSpec<'a> {
    pub varyings: &'a [String],
    pub mode: TransformFeedbackMode,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LinkOptions<'a> {
    /// `glBindAttribLocation` bindings, in call order (later calls win).
    pub attrib_bindings: &'a [(String, u32)],
    /// Fragment output (name, location, index) bindings
    /// (`glBindFragDataLocationIndexedEXT`), in call order (later calls win).
    pub frag_data_bindings: &'a [(String, u32, u32)],
    pub transform_feedback: Option<TransformFeedbackSpec<'a>>,
    pub limits: LinkLimits,
    /// Fail the link when two active attributes share a location (WebGL).
    /// ES allows it; then the aliased attributes read the same vertex input.
    pub forbid_attribute_aliasing: bool,
}
