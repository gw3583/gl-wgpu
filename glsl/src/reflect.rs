use crate::Stage;

/// GL type of an active attribute, uniform, varying or fragment output, as
/// reported by `glGetActive*`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GlType {
    #[default]
    Float,
    FloatVec2,
    FloatVec3,
    FloatVec4,
    Int,
    IntVec2,
    IntVec3,
    IntVec4,
    UnsignedInt,
    UnsignedIntVec2,
    UnsignedIntVec3,
    UnsignedIntVec4,
    Bool,
    BoolVec2,
    BoolVec3,
    BoolVec4,
    FloatMat2,
    FloatMat3,
    FloatMat4,
    FloatMat2x3,
    FloatMat2x4,
    FloatMat3x2,
    FloatMat3x4,
    FloatMat4x2,
    FloatMat4x3,
    Sampler2D,
    Sampler3D,
    SamplerCube,
    Sampler2DShadow,
    Sampler2DArray,
    Sampler2DArrayShadow,
    SamplerCubeShadow,
    IntSampler2D,
    IntSampler3D,
    IntSamplerCube,
    IntSampler2DArray,
    UnsignedIntSampler2D,
    UnsignedIntSampler3D,
    UnsignedIntSamplerCube,
    UnsignedIntSampler2DArray,
    SamplerExternalOes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarKind {
    Float,
    Int,
    Uint,
    Bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplerDim {
    D2,
    D3,
    Cube,
    D2Array,
}

/// Static description of a sampler type, for building wgpu texture and sampler
/// binding layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerInfo {
    pub dim: SamplerDim,
    /// Kind of the texel values returned (`Float` for shadow samplers).
    pub kind: ScalarKind,
    pub shadow: bool,
    pub external: bool,
}

impl GlType {
    /// The GLenum value (`GL_FLOAT_VEC4` etc.).
    pub fn gl_enum(self) -> u32 {
        use GlType::*;
        match self {
            Float => 0x1406,
            FloatVec2 => 0x8B50,
            FloatVec3 => 0x8B51,
            FloatVec4 => 0x8B52,
            Int => 0x1404,
            IntVec2 => 0x8B53,
            IntVec3 => 0x8B54,
            IntVec4 => 0x8B55,
            UnsignedInt => 0x1405,
            UnsignedIntVec2 => 0x8DC6,
            UnsignedIntVec3 => 0x8DC7,
            UnsignedIntVec4 => 0x8DC8,
            Bool => 0x8B56,
            BoolVec2 => 0x8B57,
            BoolVec3 => 0x8B58,
            BoolVec4 => 0x8B59,
            FloatMat2 => 0x8B5A,
            FloatMat3 => 0x8B5B,
            FloatMat4 => 0x8B5C,
            FloatMat2x3 => 0x8B65,
            FloatMat2x4 => 0x8B66,
            FloatMat3x2 => 0x8B67,
            FloatMat3x4 => 0x8B68,
            FloatMat4x2 => 0x8B69,
            FloatMat4x3 => 0x8B6A,
            Sampler2D => 0x8B5E,
            Sampler3D => 0x8B5F,
            SamplerCube => 0x8B60,
            Sampler2DShadow => 0x8B62,
            Sampler2DArray => 0x8DC1,
            Sampler2DArrayShadow => 0x8DC4,
            SamplerCubeShadow => 0x8DC5,
            IntSampler2D => 0x8DCA,
            IntSampler3D => 0x8DCB,
            IntSamplerCube => 0x8DCC,
            IntSampler2DArray => 0x8DCF,
            UnsignedIntSampler2D => 0x8DD2,
            UnsignedIntSampler3D => 0x8DD3,
            UnsignedIntSamplerCube => 0x8DD4,
            UnsignedIntSampler2DArray => 0x8DD7,
            SamplerExternalOes => 0x8D66,
        }
    }

    /// The GLSL type name.
    pub fn glsl_name(self) -> &'static str {
        use GlType::*;
        match self {
            Float => "float",
            FloatVec2 => "vec2",
            FloatVec3 => "vec3",
            FloatVec4 => "vec4",
            Int => "int",
            IntVec2 => "ivec2",
            IntVec3 => "ivec3",
            IntVec4 => "ivec4",
            UnsignedInt => "uint",
            UnsignedIntVec2 => "uvec2",
            UnsignedIntVec3 => "uvec3",
            UnsignedIntVec4 => "uvec4",
            Bool => "bool",
            BoolVec2 => "bvec2",
            BoolVec3 => "bvec3",
            BoolVec4 => "bvec4",
            FloatMat2 => "mat2",
            FloatMat3 => "mat3",
            FloatMat4 => "mat4",
            FloatMat2x3 => "mat2x3",
            FloatMat2x4 => "mat2x4",
            FloatMat3x2 => "mat3x2",
            FloatMat3x4 => "mat3x4",
            FloatMat4x2 => "mat4x2",
            FloatMat4x3 => "mat4x3",
            Sampler2D => "sampler2D",
            Sampler3D => "sampler3D",
            SamplerCube => "samplerCube",
            Sampler2DShadow => "sampler2DShadow",
            Sampler2DArray => "sampler2DArray",
            Sampler2DArrayShadow => "sampler2DArrayShadow",
            SamplerCubeShadow => "samplerCubeShadow",
            IntSampler2D => "isampler2D",
            IntSampler3D => "isampler3D",
            IntSamplerCube => "isamplerCube",
            IntSampler2DArray => "isampler2DArray",
            UnsignedIntSampler2D => "usampler2D",
            UnsignedIntSampler3D => "usampler3D",
            UnsignedIntSamplerCube => "usamplerCube",
            UnsignedIntSampler2DArray => "usampler2DArray",
            SamplerExternalOes => "samplerExternalOES",
        }
    }

    /// Scalar kind of a non-sampler type.
    pub fn scalar_kind(self) -> Option<ScalarKind> {
        use GlType::*;
        Some(match self {
            Float | FloatVec2 | FloatVec3 | FloatVec4 | FloatMat2 | FloatMat3 | FloatMat4
            | FloatMat2x3 | FloatMat2x4 | FloatMat3x2 | FloatMat3x4 | FloatMat4x2 | FloatMat4x3 => {
                ScalarKind::Float
            }
            Int | IntVec2 | IntVec3 | IntVec4 => ScalarKind::Int,
            UnsignedInt | UnsignedIntVec2 | UnsignedIntVec3 | UnsignedIntVec4 => ScalarKind::Uint,
            Bool | BoolVec2 | BoolVec3 | BoolVec4 => ScalarKind::Bool,
            _ => return None,
        })
    }

    /// `(columns, rows)`; scalars are `(1, 1)` and vectors `(1, n)`. `None` for samplers.
    pub fn shape(self) -> Option<(u32, u32)> {
        use GlType::*;
        Some(match self {
            Float | Int | UnsignedInt | Bool => (1, 1),
            FloatVec2 | IntVec2 | UnsignedIntVec2 | BoolVec2 => (1, 2),
            FloatVec3 | IntVec3 | UnsignedIntVec3 | BoolVec3 => (1, 3),
            FloatVec4 | IntVec4 | UnsignedIntVec4 | BoolVec4 => (1, 4),
            FloatMat2 => (2, 2),
            FloatMat3 => (3, 3),
            FloatMat4 => (4, 4),
            FloatMat2x3 => (2, 3),
            FloatMat2x4 => (2, 4),
            FloatMat3x2 => (3, 2),
            FloatMat3x4 => (3, 4),
            FloatMat4x2 => (4, 2),
            FloatMat4x3 => (4, 3),
            _ => return None,
        })
    }

    pub fn is_matrix(self) -> bool {
        matches!(self.shape(), Some((c, _)) if c > 1)
    }

    pub fn component_count(self) -> Option<u32> {
        self.shape().map(|(c, r)| c * r)
    }

    pub fn sampler_info(self) -> Option<SamplerInfo> {
        use GlType::*;
        use SamplerDim::*;
        let (dim, kind, shadow) = match self {
            Sampler2D => (D2, ScalarKind::Float, false),
            Sampler3D => (D3, ScalarKind::Float, false),
            SamplerCube => (Cube, ScalarKind::Float, false),
            Sampler2DShadow => (D2, ScalarKind::Float, true),
            Sampler2DArray => (D2Array, ScalarKind::Float, false),
            Sampler2DArrayShadow => (D2Array, ScalarKind::Float, true),
            SamplerCubeShadow => (Cube, ScalarKind::Float, true),
            IntSampler2D => (D2, ScalarKind::Int, false),
            IntSampler3D => (D3, ScalarKind::Int, false),
            IntSamplerCube => (Cube, ScalarKind::Int, false),
            IntSampler2DArray => (D2Array, ScalarKind::Int, false),
            UnsignedIntSampler2D => (D2, ScalarKind::Uint, false),
            UnsignedIntSampler3D => (D3, ScalarKind::Uint, false),
            UnsignedIntSamplerCube => (Cube, ScalarKind::Uint, false),
            UnsignedIntSampler2DArray => (D2Array, ScalarKind::Uint, false),
            SamplerExternalOes => {
                return Some(SamplerInfo {
                    dim: D2,
                    kind: ScalarKind::Float,
                    shadow: false,
                    external: true,
                })
            }
            _ => return None,
        };
        Some(SamplerInfo {
            dim,
            kind,
            shadow,
            external: false,
        })
    }

    pub fn is_sampler(self) -> bool {
        self.sampler_info().is_some()
    }
}

/// Set of shader stages that use a resource.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StageMask(u8);

impl StageMask {
    pub const NONE: StageMask = StageMask(0);
    pub const VERTEX: StageMask = StageMask(1);
    pub const FRAGMENT: StageMask = StageMask(2);
    pub const BOTH: StageMask = StageMask(3);

    pub fn contains(self, stage: Stage) -> bool {
        self.0 & StageMask::from(stage).0 != 0
    }

    pub fn union(self, other: StageMask) -> StageMask {
        StageMask(self.0 | other.0)
    }
}

impl From<Stage> for StageMask {
    fn from(stage: Stage) -> Self {
        match stage {
            Stage::Vertex => StageMask::VERTEX,
            Stage::Fragment => StageMask::FRAGMENT,
        }
    }
}

/// A wgpu bind group and binding number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ResourceBinding {
    pub group: u32,
    pub binding: u32,
}

/// A uniform buffer binding in the generated modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferBinding {
    pub binding: ResourceBinding,
    /// Minimum buffer size in bytes the modules require.
    pub size: u32,
    pub stages: StageMask,
}

/// An active vertex attribute. The naga vertex input uses `location` as its
/// `@location`; a matrix occupies one location per column starting there.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Attribute {
    pub name: String,
    pub ty: GlType,
    /// Number of array elements; 1 for a non-array.
    pub array_size: u32,
    /// Declared as an array, `T x[1]` included. Such entries are named with
    /// a `[0]` suffix where GL requires it and have a real `array_stride`.
    pub is_array: bool,
    pub location: u32,
}

/// Texture and sampler bindings that one element of a GLSL sampler uniform
/// was split into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerSlot {
    /// For `isamplerCube`/`usamplerCube` the shader declares a 2D-array
    /// texture: bind a 2D-array view of the six faces, layer = face index in
    /// GL order (+X, -X, +Y, -Y, +Z, -Z).
    pub texture: ResourceBinding,
    pub sampler: ResourceBinding,
}

impl Default for UniformStorage {
    fn default() -> Self {
        UniformStorage::DefaultBlock {
            offset: 0,
            array_stride: 0,
            matrix_stride: 0,
        }
    }
}

/// Where a default-block uniform's value lives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UniformStorage {
    /// Bytes in the generated default uniform buffer. Matrices are column major
    /// with `matrix_stride` between columns; bools are stored as 32-bit 0 or 1.
    DefaultBlock {
        offset: u32,
        array_stride: u32,
        matrix_stride: u32,
    },
    /// One slot per array element. The GL value of the uniform (a texture unit)
    /// is kept by the API layer, which binds that unit's texture and sampler
    /// at these slots at draw time.
    Sampler { slots: Vec<SamplerSlot> },
}

/// An active uniform outside any uniform block. Struct members and elements of
/// struct arrays are separate entries named as GL reports them (`s.f`,
/// `s[1].f`); arrays of basic types are one entry whose name ends in `[0]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Uniform {
    pub name: String,
    pub ty: GlType,
    /// Number of array elements; 1 for a non-array.
    pub array_size: u32,
    /// Declared as an array, `T x[1]` included. Such entries are named with
    /// a `[0]` suffix where GL requires it and have a real `array_stride`.
    pub is_array: bool,
    /// GL location of element 0; element `i` is at `location + i`.
    pub location: u32,
    pub storage: UniformStorage,
    pub stages: StageMask,
}

/// A member of a uniform block, with its std140 layout.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UniformBlockMember {
    /// Name as reported by `glGetActiveUniform`.
    pub name: String,
    pub ty: GlType,
    /// Number of array elements; 1 for a non-array.
    pub array_size: u32,
    /// Declared as an array, `T x[1]` included. Such entries are named with
    /// a `[0]` suffix where GL requires it and have a real `array_stride`.
    pub is_array: bool,
    pub offset: u32,
    pub array_stride: u32,
    pub matrix_stride: u32,
    pub row_major: bool,
}

/// An active uniform block. Each element of a block array is its own entry,
/// named `B[i]`. The API layer binds the buffer attached to the block's GL
/// binding point (`glUniformBlockBinding`) at `binding`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UniformBlock {
    pub name: String,
    pub data_size: u32,
    pub members: Vec<UniformBlockMember>,
    pub binding: ResourceBinding,
    pub stages: StageMask,
}

/// An active fragment shader output. For ESSL 1.00 these are `gl_FragColor`
/// or `gl_FragData`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FragmentOutput {
    pub name: String,
    pub ty: GlType,
    /// Number of array elements; 1 for a non-array.
    pub array_size: u32,
    /// Declared as an array, `T x[1]` included. Such entries are named with
    /// a `[0]` suffix where GL requires it and have a real `array_stride`.
    pub is_array: bool,
    /// Draw buffer index of element 0.
    pub location: u32,
    /// Dual-source blend index (`GL_EXT_blend_func_extended`), otherwise 0.
    pub index: u32,
}

/// A varying captured by transform feedback, in capture order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransformFeedbackVarying {
    pub name: String,
    pub ty: GlType,
    /// Number of array elements; 1 for a non-array.
    pub array_size: u32,
    /// Declared as an array, `T x[1]` included. Such entries are named with
    /// a `[0]` suffix where GL requires it and have a real `array_stride`.
    pub is_array: bool,
}

/// Result of a successful `glLinkProgram`. `Default` exists so that hand-built
/// programs (tests) can use `..Default::default()` as fields are added.
#[derive(Clone, Debug, Default)]
pub struct LinkedProgram {
    pub vertex: naga::Module,
    pub fragment: naga::Module,
    pub vertex_entry: String,
    pub fragment_entry: String,
    pub attributes: Vec<Attribute>,
    pub uniforms: Vec<Uniform>,
    pub uniform_blocks: Vec<UniformBlock>,
    /// Generated buffer holding all `UniformStorage::DefaultBlock` uniforms;
    /// `None` when there are none.
    pub default_block: Option<BufferBinding>,
    pub fragment_outputs: Vec<FragmentOutput>,
    pub transform_feedback_varyings: Vec<TransformFeedbackVarying>,
    /// The vertex shader statically writes `gl_PointSize`.
    pub writes_point_size: bool,
    /// Values the API layer supplies that are not GL uniforms.
    pub internal: InternalInputs,
    /// Some varying read by the fragment shader is flat. Flat inputs take the
    /// value of the first vertex of each primitive (`@interpolate(flat, first)`)
    /// whereas GL uses the last, so the API layer must select the last-vertex
    /// convention or rotate indices when this is set.
    pub has_flat_varyings: bool,
    /// Vertex entry point for point primitives; `None` only in hand-built
    /// programs.
    pub point: Option<PointVariant>,
    /// Vertex entry point that captures transform feedback; present when
    /// `transform_feedback_varyings` is not empty.
    pub transform_feedback: Option<TfVariant>,
    pub info_log: String,
}

/// Vertex entry point of `vertex` that expands each point into a quad.
///
/// Draw it with `TriangleStrip`, vertices `0..4` and instances
/// `first..first + count` (the GL vertex range), every vertex buffer stepped
/// per instance. `gl_VertexID` is the instance index and `gl_InstanceID` is 0.
/// The quad is `gl_PointSize` (clamped to the range in `params`, 1.0 when not
/// written) pixels wide, centred on the vertex, built in GL clip space before
/// the depth and Y fix-ups; it is dropped entirely when the centre is outside
/// the near/far planes (x and y are not clipped by the centre; fragments are
/// bounded by the wgpu viewport, which is what dEQP's reference renderer
/// does). The fragment module is shared with `vertex_entry`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointVariant {
    pub vertex_entry: String,
    /// Uniform buffer of two `vec4<f32>`, 32 bytes, used only by
    /// `vertex_entry`: `(1 / viewport_width, 1 / viewport_height, min_size,
    /// max_size)` for the GL viewport, then `(sx, sy, ox, oy)`, which map GL
    /// viewport clip coordinates to the wgpu viewport actually set. Currently
    /// unused: the API layer sets the GL viewport and writes the identity
    /// `(1, 1, 0, 0)`; to be removed at the next contract revision unless
    /// something needs it. Mapping:
    /// `x' = x * sx + w * ox`, `sx = gl_width / wgpu_width`,
    /// `ox = 2 * (gl_centre_x - wgpu_centre_x) / wgpu_width`, likewise for y
    /// in GL window orientation. Identity is `(1, 1, 0, 0)`.
    pub params: ResourceBinding,
    /// Varying location carrying `gl_PointCoord` when the fragment shader
    /// uses it. Every vertex entry writes it; it is `(0, 0)` outside points.
    pub point_coord_location: Option<u32>,
}

/// Vertex entry point of `vertex` that runs the vertex shader and also stores
/// the captured varyings. Its outputs are the same as the main entry point's,
/// so it can be used with the fragment module or with no fragment stage.
///
/// Only for non-indexed draws (`glDrawArrays[Instanced]`). The capture index
/// of a vertex is `(instance_index - first_instance) * count +
/// (vertex_index - first)`; vertices whose index is `>= limit` store
/// nothing. Values are stored as 32-bit words in GL order (matrices column by
/// column, arrays element by element) starting at word
/// `base[b] + index * stride[b] / 4 + offset` of buffer `b`, where `offset`
/// is the word offset of the varying within the vertex record (always 0 in
/// separate mode). `gl_Position` is captured before any clip-space fix-up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TfVariant {
    pub vertex_entry: String,
    /// One storage buffer (`array<u32>`, read-write) per GL feedback buffer:
    /// one in interleaved mode, one per varying in separate mode. Bind the
    /// whole buffer; the bound range starts at `base`.
    pub buffers: Vec<TfBuffer>,
    /// Uniform buffer of two `vec4<u32>`, 32 bytes:
    /// `(first, count, first_instance, limit)` then `(base[0], .., base[3])`,
    /// bases in 32-bit words; unused bases are ignored. `limit` is the number
    /// of vertices that may be captured by this draw.
    pub params: ResourceBinding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TfBuffer {
    pub binding: ResourceBinding,
    /// Bytes per captured vertex.
    pub stride: u32,
}

/// Name of the `f32` pipeline-overridable constant (`naga::Override`) every
/// vertex module declares. The vertex epilogue maps clip z to
/// `(w + sign * z) / 2`; the default is `1.0`. For `glDepthRangef(n, f)` with
/// `n > f` the API layer sets it to `-1.0` at pipeline creation and uses a
/// viewport depth range of `f..n`.
pub const DEPTH_SIGN_CONSTANT: &str = "gl_wgpu_depth_sign";

/// Inputs of the generated modules that are not GL uniforms: they are not in
/// `uniforms` and take no GL locations.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InternalInputs {
    /// Byte offset in the default block of three `f32` (near, far, far - near)
    /// from `glDepthRangef`, present when a stage statically uses
    /// `gl_DepthRange`. The default block then exists even with no uniforms.
    pub depth_range: Option<u32>,
    /// Sampler state of integer sampler slots, present for every integer
    /// sampler slot when some stage samples an integer texture with a call
    /// other than `texelFetch*`/`textureSize` (empty otherwise).
    pub integer_samplers: Vec<IntegerSamplerParams>,
}

/// Integer textures cannot be sampled through a wgpu sampler, so the shader
/// computes the texel and level itself from this state, a `vec4<u32>` at
/// `offset` in the default block, written by the API layer at draw time for
/// the texture unit bound to the slot whose texture binding is `texture`:
///
/// - word 0: `wrap_s | wrap_t << 4 | wrap_r << 8 | mipmap << 12`, wrap
///   0 = `CLAMP_TO_EDGE`, 1 = `REPEAT`, 2 = `MIRRORED_REPEAT`; `mipmap` is 1
///   when the min filter is `NEAREST_MIPMAP_NEAREST`, 0 for `NEAREST` (other
///   filters make an integer texture incomplete).
/// - word 1: `base | q << 16`: the level of the bound view holding
///   `TEXTURE_BASE_LEVEL`, and `q`, the last level that may be selected
///   (min of `TEXTURE_MAX_LEVEL` and the last existing level), both as view
///   level indices.
/// - words 2 and 3: `TEXTURE_MIN_LOD` and `TEXTURE_MAX_LOD` as `f32` bits.
///
/// All-zero state behaves as `CLAMP_TO_EDGE`, `NEAREST`, level 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntegerSamplerParams {
    pub texture: ResourceBinding,
    pub offset: u32,
}
