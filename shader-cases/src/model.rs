/// A parsed `.test` file: its top-level groups and cases in file order.
#[derive(Clone, Debug, PartialEq)]
pub struct TestFile {
    pub nodes: Vec<Node>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    Group(Group),
    Case(Case),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub name: String,
    pub description: String,
    pub children: Vec<Node>,
    pub line: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    pub name: String,
    pub description: Option<String>,
    /// Defaults to `100` when the case has no `version` line.
    pub version: GlslVersion,
    pub expectation: Expectation,
    pub value_blocks: Vec<ValueBlock>,
    pub sources: Sources,
    pub line: usize,
}

/// Shader sources after escape processing and indentation removal, with
/// `${...}` templates still unexpanded.
#[derive(Clone, Debug, PartialEq)]
pub enum Sources {
    /// `both ""...""`: the source is tested once as a vertex shader and once as
    /// a fragment shader, each paired with a generated shader.
    Both(String),
    /// `vertex ""...""` and `fragment ""...""`: a complete program.
    Separate { vertex: String, fragment: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Expectation {
    Pass,
    CompileFail,
    LinkFail,
    CompileOrLinkFail,
    BuildSuccessful,
}

impl Expectation {
    pub const ALL: [Expectation; 5] = [
        Expectation::Pass,
        Expectation::CompileFail,
        Expectation::LinkFail,
        Expectation::CompileOrLinkFail,
        Expectation::BuildSuccessful,
    ];

    pub fn keyword(self) -> &'static str {
        match self {
            Expectation::Pass => "pass",
            Expectation::CompileFail => "compile_fail",
            Expectation::LinkFail => "link_fail",
            Expectation::CompileOrLinkFail => "compile_or_link_fail",
            Expectation::BuildSuccessful => "build_successful",
        }
    }

    pub fn from_keyword(s: &str) -> Option<Expectation> {
        Self::ALL.into_iter().find(|e| e.keyword() == s)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GlslVersion {
    Es100,
    Es300,
    Es310,
    Glsl130,
    Glsl140,
    Glsl150,
    Glsl330,
    Glsl400,
    Glsl410,
    Glsl420,
    Glsl430,
    Glsl440,
    Glsl450,
}

impl GlslVersion {
    /// Text following `#version` in generated shaders (`100`, `300 es`).
    pub fn directive(self) -> &'static str {
        match self {
            GlslVersion::Es100 => "100",
            GlslVersion::Es300 => "300 es",
            GlslVersion::Es310 => "310 es",
            GlslVersion::Glsl130 => "130",
            GlslVersion::Glsl140 => "140",
            GlslVersion::Glsl150 => "150",
            GlslVersion::Glsl330 => "330",
            GlslVersion::Glsl400 => "400",
            GlslVersion::Glsl410 => "410",
            GlslVersion::Glsl420 => "420",
            GlslVersion::Glsl430 => "430",
            GlslVersion::Glsl440 => "440",
            GlslVersion::Glsl450 => "450",
        }
    }

    /// Accepts the `version` line forms the reference parser accepts.
    pub fn from_number(number: u32, es: bool) -> Option<GlslVersion> {
        Some(match (number, es) {
            (100, true) => GlslVersion::Es100,
            (300, true) => GlslVersion::Es300,
            (310, true) => GlslVersion::Es310,
            (130, false) => GlslVersion::Glsl130,
            (140, false) => GlslVersion::Glsl140,
            (150, false) => GlslVersion::Glsl150,
            (330, false) => GlslVersion::Glsl330,
            (400, false) => GlslVersion::Glsl400,
            (410, false) => GlslVersion::Glsl410,
            (420, false) => GlslVersion::Glsl420,
            (430, false) => GlslVersion::Glsl430,
            (440, false) => GlslVersion::Glsl440,
            (450, false) => GlslVersion::Glsl450,
            _ => return None,
        })
    }

    /// Whether the version uses `in`/`out` rather than `attribute`/`varying`.
    pub fn uses_inout(self) -> bool {
        !matches!(
            self,
            GlslVersion::Es100 | GlslVersion::Glsl130 | GlslVersion::Glsl140 | GlslVersion::Glsl150
        )
    }

    pub fn supports_fragment_highp(self) -> bool {
        self != GlslVersion::Es100
    }
}

/// One `values { ... }` block. Every value has either one entry or
/// `array_length` entries; the case is rendered once per entry index.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ValueBlock {
    pub values: Vec<Value>,
    /// Number of sub-cases (columns separated by `|`); at least 1.
    pub array_length: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Storage {
    /// Vertex attribute fed to the shader under test.
    Input,
    /// Value the shader must produce; checked against a `ref_` uniform.
    Output,
    Uniform,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    pub storage: Storage,
    pub data_type: DataType,
    /// May contain `.` for struct members (`val.a`).
    pub name: String,
    /// Number of entries: 1 for a single value, else the length of `[a | b | ...]`.
    pub array_length: usize,
    /// All entries flattened, `array_length * data_type.scalar_size()` scalars.
    /// Matrices are column major.
    pub elements: Elements,
}

impl Value {
    /// Scalars of entry `index`; a single-entry value serves every index.
    pub fn entry(&self, index: usize) -> Elements {
        let size = self.data_type.scalar_size();
        let start = if self.array_length == 1 {
            0
        } else {
            index * size
        };
        self.elements.slice(start, start + size)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Elements {
    Float(Vec<f32>),
    Int(Vec<i32>),
    Uint(Vec<u32>),
    Bool(Vec<bool>),
}

impl Elements {
    pub fn len(&self) -> usize {
        match self {
            Elements::Float(v) => v.len(),
            Elements::Int(v) => v.len(),
            Elements::Uint(v) => v.len(),
            Elements::Bool(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn slice(&self, start: usize, end: usize) -> Elements {
        match self {
            Elements::Float(v) => Elements::Float(v[start..end].to_vec()),
            Elements::Int(v) => Elements::Int(v[start..end].to_vec()),
            Elements::Uint(v) => Elements::Uint(v[start..end].to_vec()),
            Elements::Bool(v) => Elements::Bool(v[start..end].to_vec()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarType {
    Float,
    Int,
    Uint,
    Bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DataType {
    Float,
    Vec2,
    Vec3,
    Vec4,
    Mat2,
    Mat2x3,
    Mat2x4,
    Mat3x2,
    Mat3,
    Mat3x4,
    Mat4x2,
    Mat4x3,
    Mat4,
    Int,
    IVec2,
    IVec3,
    IVec4,
    Uint,
    UVec2,
    UVec3,
    UVec4,
    Bool,
    BVec2,
    BVec3,
    BVec4,
}

impl DataType {
    pub const ALL: [DataType; 25] = [
        DataType::Float,
        DataType::Vec2,
        DataType::Vec3,
        DataType::Vec4,
        DataType::Mat2,
        DataType::Mat2x3,
        DataType::Mat2x4,
        DataType::Mat3x2,
        DataType::Mat3,
        DataType::Mat3x4,
        DataType::Mat4x2,
        DataType::Mat4x3,
        DataType::Mat4,
        DataType::Int,
        DataType::IVec2,
        DataType::IVec3,
        DataType::IVec4,
        DataType::Uint,
        DataType::UVec2,
        DataType::UVec3,
        DataType::UVec4,
        DataType::Bool,
        DataType::BVec2,
        DataType::BVec3,
        DataType::BVec4,
    ];

    pub fn name(self) -> &'static str {
        use DataType::*;
        match self {
            Float => "float",
            Vec2 => "vec2",
            Vec3 => "vec3",
            Vec4 => "vec4",
            Mat2 => "mat2",
            Mat2x3 => "mat2x3",
            Mat2x4 => "mat2x4",
            Mat3x2 => "mat3x2",
            Mat3 => "mat3",
            Mat3x4 => "mat3x4",
            Mat4x2 => "mat4x2",
            Mat4x3 => "mat4x3",
            Mat4 => "mat4",
            Int => "int",
            IVec2 => "ivec2",
            IVec3 => "ivec3",
            IVec4 => "ivec4",
            Uint => "uint",
            UVec2 => "uvec2",
            UVec3 => "uvec3",
            UVec4 => "uvec4",
            Bool => "bool",
            BVec2 => "bvec2",
            BVec3 => "bvec3",
            BVec4 => "bvec4",
        }
    }

    pub fn from_name(name: &str) -> Option<DataType> {
        Self::ALL.into_iter().find(|t| t.name() == name)
    }

    pub fn scalar_type(self) -> ScalarType {
        use DataType::*;
        match self {
            Int | IVec2 | IVec3 | IVec4 => ScalarType::Int,
            Uint | UVec2 | UVec3 | UVec4 => ScalarType::Uint,
            Bool | BVec2 | BVec3 | BVec4 => ScalarType::Bool,
            _ => ScalarType::Float,
        }
    }

    /// `(columns, rows)`; vectors and scalars have one column.
    pub fn shape(self) -> (usize, usize) {
        use DataType::*;
        match self {
            Float | Int | Uint | Bool => (1, 1),
            Vec2 | IVec2 | UVec2 | BVec2 => (1, 2),
            Vec3 | IVec3 | UVec3 | BVec3 => (1, 3),
            Vec4 | IVec4 | UVec4 | BVec4 => (1, 4),
            Mat2 => (2, 2),
            Mat2x3 => (2, 3),
            Mat2x4 => (2, 4),
            Mat3x2 => (3, 2),
            Mat3 => (3, 3),
            Mat3x4 => (3, 4),
            Mat4x2 => (4, 2),
            Mat4x3 => (4, 3),
            Mat4 => (4, 4),
        }
    }

    pub fn scalar_size(self) -> usize {
        let (c, r) = self.shape();
        c * r
    }

    pub fn is_matrix(self) -> bool {
        self.shape().0 > 1
    }

    /// Float type with the same shape, used for attributes and varyings that
    /// carry non-float values (`getDataTypeFloatScalars`).
    pub fn float_equivalent(self) -> DataType {
        match (self.scalar_type(), self.scalar_size()) {
            (ScalarType::Float, _) => self,
            (_, 1) => DataType::Float,
            (_, 2) => DataType::Vec2,
            (_, 3) => DataType::Vec3,
            _ => DataType::Vec4,
        }
    }

    pub fn is_int_or_ivec(self) -> bool {
        self.scalar_type() == ScalarType::Int
    }
}

/// How one `.test` case is run. A `both` case yields a vertex-only and a
/// fragment-only instance, named with `_vertex` and `_fragment` suffixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CaseKind {
    Complete,
    VertexOnly,
    FragmentOnly,
}

impl Case {
    pub fn instances(&self) -> Vec<(String, CaseKind)> {
        match self.sources {
            Sources::Both(_) => vec![
                (format!("{}_vertex", self.name), CaseKind::VertexOnly),
                (format!("{}_fragment", self.name), CaseKind::FragmentOnly),
            ],
            Sources::Separate { .. } => vec![(self.name.clone(), CaseKind::Complete)],
        }
    }
}

impl TestFile {
    /// All cases in file order, each with its group path.
    pub fn cases(&self) -> Vec<(Vec<&str>, &Case)> {
        fn walk<'a>(
            nodes: &'a [Node],
            path: &mut Vec<&'a str>,
            out: &mut Vec<(Vec<&'a str>, &'a Case)>,
        ) {
            for node in nodes {
                match node {
                    Node::Case(c) => out.push((path.clone(), c)),
                    Node::Group(g) => {
                        path.push(&g.name);
                        walk(&g.children, path, out);
                        path.pop();
                    }
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.nodes, &mut Vec::new(), &mut out);
        out
    }

    pub fn group_count(&self) -> usize {
        fn count(nodes: &[Node]) -> usize {
            nodes
                .iter()
                .map(|n| match n {
                    Node::Group(g) => 1 + count(&g.children),
                    Node::Case(_) => 0,
                })
                .sum()
        }
        count(&self.nodes)
    }
}
