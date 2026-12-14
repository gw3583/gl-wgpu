//! Template expansion and generated companion shaders, reproducing
//! `glsShaderLibraryCase.js` byte for byte.

use crate::model::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramSources {
    pub vertex: String,
    pub fragment: String,
}

/// The vertex and fragment sources the reference runner compiles for one case
/// instance. Templates are expanded against the case's first value block, as
/// the reference does.
pub fn program_sources(case: &Case, kind: CaseKind) -> ProgramSources {
    let empty = ValueBlock::default();
    let block = case.value_blocks.first().unwrap_or(&empty);
    let version = case.version;
    match (&case.sources, kind) {
        (Sources::Separate { vertex, fragment }, _) => ProgramSources {
            vertex: specialize_vertex_only(vertex, block, version),
            fragment: specialize_fragment_only(fragment, block, version),
        },
        (Sources::Both(src), CaseKind::VertexOnly) => ProgramSources {
            vertex: specialize_vertex_shader(src, block, version),
            fragment: gen_fragment_shader(block, version),
        },
        (Sources::Both(src), _) => ProgramSources {
            vertex: gen_vertex_shader(block, version),
            fragment: specialize_fragment_shader(src, block, version),
        },
    }
}

fn is_float(v: &Value) -> bool {
    v.data_type.scalar_type() == ScalarType::Float
}

fn vtx_in(version: GlslVersion) -> &'static str {
    if version.uses_inout() {
        "in"
    } else {
        "attribute"
    }
}

fn vtx_out(version: GlslVersion) -> &'static str {
    if version.uses_inout() {
        "out"
    } else {
        "varying"
    }
}

fn frag_in(version: GlslVersion) -> &'static str {
    if version.uses_inout() {
        "in"
    } else {
        "varying"
    }
}

fn frag_color(version: GlslVersion) -> &'static str {
    if version.uses_inout() {
        "dEQP_FragColor"
    } else {
        "gl_FragColor"
    }
}

fn values_with(block: &ValueBlock, storage: Storage) -> impl Iterator<Item = &Value> {
    block.values.iter().filter(move |v| v.storage == storage)
}

/// Vertex shader paired with the fragment half of a `both` case.
pub fn gen_vertex_shader(block: &ValueBlock, version: GlslVersion) -> String {
    let (vin, vout) = (vtx_in(version), vtx_out(version));
    let mut res = format!("#version {}\n", version.directive());
    res += "precision highp float;\n";
    res += "precision highp int;\n";
    res += "\n";
    res += &format!("{vin} highp vec4 dEQP_Position;\n");
    for v in values_with(block, Storage::Input) {
        let float_type = v.data_type.float_equivalent().name();
        res += &format!("{vin} {float_type} a_{};\n", v.name);
        if is_float(v) {
            res += &format!("{vout} {float_type} {};\n", v.name);
        } else {
            res += &format!("{vout} {float_type} v_{};\n", v.name);
        }
    }
    res += "\n";
    res += "void main()\n";
    res += " {\n";
    res += "\tgl_Position = dEQP_Position;\n";
    for v in values_with(block, Storage::Input) {
        if is_float(v) {
            res += &format!("\t{0} = a_{0};\n", v.name);
        } else {
            res += &format!("\tv_{0} = a_{0};\n", v.name);
        }
    }
    res += "}\n";
    res
}

fn gen_compare_functions(block: &ValueBlock, use_float_types: bool) -> String {
    let found = |t: DataType| values_with(block, Storage::Output).any(|v| v.data_type == t);
    let mut s = String::new();
    let mut add = |t: DataType, line: &str| {
        if found(t) {
            s.push_str(line);
            s.push('\n');
        }
    };
    use DataType::*;
    if use_float_types {
        add(
            Bool,
            "bool isOk (float a, bool b) { return ((a > 0.5) == b); }",
        );
        add(
            BVec2,
            "bool isOk (vec2 a, bvec2 b) { return (greaterThan(a, vec2(0.5)) == b); }",
        );
        add(
            BVec3,
            "bool isOk (vec3 a, bvec3 b) { return (greaterThan(a, vec3(0.5)) == b); }",
        );
        add(
            BVec4,
            "bool isOk (vec4 a, bvec4 b) { return (greaterThan(a, vec4(0.5)) == b); }",
        );
        add(Int, "bool isOk (float a, int b) { float atemp = a+0.5; return (float(b) <= atemp && atemp <= float(b+1)); }");
        add(
            IVec2,
            "bool isOk (vec2 a, ivec2 b) { return (ivec2(floor(a + 0.5)) == b); }",
        );
        add(
            IVec3,
            "bool isOk (vec3 a, ivec3 b) { return (ivec3(floor(a + 0.5)) == b); }",
        );
        add(
            IVec4,
            "bool isOk (vec4 a, ivec4 b) { return (ivec4(floor(a + 0.5)) == b); }",
        );
        add(Uint, "bool isOk (float a, uint b) { float atemp = a+0.5; return (float(b) <= atemp && atemp <= float(b+1u)); }");
        add(
            UVec2,
            "bool isOk (vec2 a, uvec2 b) { return (uvec2(floor(a + 0.5)) == b); }",
        );
        add(
            UVec3,
            "bool isOk (vec3 a, uvec3 b) { return (uvec3(floor(a + 0.5)) == b); }",
        );
        add(
            UVec4,
            "bool isOk (vec4 a, uvec4 b) { return (uvec4(floor(a + 0.5)) == b); }",
        );
    } else {
        add(Bool, "bool isOk (bool a, bool b) { return (a == b); }");
        add(BVec2, "bool isOk (bvec2 a, bvec2 b) { return (a == b); }");
        add(BVec3, "bool isOk (bvec3 a, bvec3 b) { return (a == b); }");
        add(BVec4, "bool isOk (bvec4 a, bvec4 b) { return (a == b); }");
        add(Int, "bool isOk (int a, int b) { return (a == b); }");
        add(IVec2, "bool isOk (ivec2 a, ivec2 b) { return (a == b); }");
        add(IVec3, "bool isOk (ivec3 a, ivec3 b) { return (a == b); }");
        add(IVec4, "bool isOk (ivec4 a, ivec4 b) { return (a == b); }");
        add(Uint, "bool isOk (uint a, uint b) { return (a == b); }");
        add(UVec2, "bool isOk (uvec2 a, uvec2 b) { return (a == b); }");
        add(UVec3, "bool isOk (uvec3 a, uvec3 b) { return (a == b); }");
        add(UVec4, "bool isOk (uvec4 a, uvec4 b) { return (a == b); }");
    }
    add(
        Float,
        "bool isOk (float a, float b, float eps) { return (abs(a-b) <= (eps*abs(b) + eps)); }",
    );
    add(Vec2, "bool isOk (vec2 a, vec2 b, float eps) { return all(lessThanEqual(abs(a-b), (eps*abs(b) + eps))); }");
    add(Vec3, "bool isOk (vec3 a, vec3 b, float eps) { return all(lessThanEqual(abs(a-b), (eps*abs(b) + eps))); }");
    add(Vec4, "bool isOk (vec4 a, vec4 b, float eps) { return all(lessThanEqual(abs(a-b), (eps*abs(b) + eps))); }");
    add(Mat2, "bool isOk (mat2 a, mat2 b, float eps) { vec2 diff = max(abs(a[0]-b[0]), abs(a[1]-b[1])); return all(lessThanEqual(diff, vec2(eps))); }");
    add(Mat2x3, "bool isOk (mat2x3 a, mat2x3 b, float eps) { vec3 diff = max(abs(a[0]-b[0]), abs(a[1]-b[1])); return all(lessThanEqual(diff, vec3(eps))); }");
    add(Mat2x4, "bool isOk (mat2x4 a, mat2x4 b, float eps) { vec4 diff = max(abs(a[0]-b[0]), abs(a[1]-b[1])); return all(lessThanEqual(diff, vec4(eps))); }");
    add(Mat3x2, "bool isOk (mat3x2 a, mat3x2 b, float eps) { vec2 diff = max(max(abs(a[0]-b[0]), abs(a[1]-b[1])), abs(a[2]-b[2])); return all(lessThanEqual(diff, vec2(eps))); }");
    add(Mat3, "bool isOk (mat3 a, mat3 b, float eps) { vec3 diff = max(max(abs(a[0]-b[0]), abs(a[1]-b[1])), abs(a[2]-b[2])); return all(lessThanEqual(diff, vec3(eps))); }");
    add(Mat3x4, "bool isOk (mat3x4 a, mat3x4 b, float eps) { vec4 diff = max(max(abs(a[0]-b[0]), abs(a[1]-b[1])), abs(a[2]-b[2])); return all(lessThanEqual(diff, vec4(eps))); }");
    add(Mat4x2, "bool isOk (mat4x2 a, mat4x2 b, float eps) { vec2 diff = max(max(abs(a[0]-b[0]), abs(a[1]-b[1])), max(abs(a[2]-b[2]), abs(a[3]-b[3]))); return all(lessThanEqual(diff, vec2(eps))); }");
    add(Mat4x3, "bool isOk (mat4x3 a, mat4x3 b, float eps) { vec3 diff = max(max(abs(a[0]-b[0]), abs(a[1]-b[1])), max(abs(a[2]-b[2]), abs(a[3]-b[3]))); return all(lessThanEqual(diff, vec3(eps))); }");
    add(Mat4, "bool isOk (mat4 a, mat4 b, float eps) { vec4 diff = max(max(abs(a[0]-b[0]), abs(a[1]-b[1])), max(abs(a[2]-b[2]), abs(a[3]-b[3]))); return all(lessThanEqual(diff, vec4(eps))); }");
    s
}

fn gen_compare_op(dst: &str, block: &ValueBlock, non_float_prefix: &str) -> String {
    let mut out = String::new();
    let mut first = true;
    for v in values_with(block, Storage::Output) {
        out += if first {
            "bool RES = "
        } else {
            "RES = RES && "
        };
        first = false;
        if is_float(v) {
            out += &format!("isOk({0}, ref_{0}, 0.05);\n", v.name);
        } else {
            out += &format!("isOk({non_float_prefix}{0}, ref_{0});\n", v.name);
        }
    }
    if first {
        out += &format!("{dst} = vec4(1.0);\n");
    } else {
        out += &format!("{dst} = vec4(RES, RES, RES, 1.0);\n");
    }
    out
}

/// Fragment shader paired with the vertex half of a `both` case.
pub fn gen_fragment_shader(block: &ValueBlock, version: GlslVersion) -> String {
    let custom_out = version.uses_inout();
    let prec = if version.supports_fragment_highp() {
        "highp"
    } else {
        "mediump"
    };
    let mut s = format!("#version {}\n", version.directive());
    s += &format!("precision {prec} float;\n");
    s += &format!("precision {prec} int;\n");
    s += "\n";
    if custom_out {
        s += "layout(location = 0) out mediump vec4 dEQP_FragColor;\n";
        s += "\n";
    }
    s += &gen_compare_functions(block, true);
    s += "\n";
    for v in values_with(block, Storage::Output) {
        let float_type = v.data_type.float_equivalent().name();
        if is_float(v) {
            s += &format!("{} {float_type} {};\n", frag_in(version), v.name);
        } else {
            s += &format!("{} {float_type} v_{};\n", frag_in(version), v.name);
        }
        s += &format!("uniform {} ref_{};\n", v.data_type.name(), v.name);
    }
    s += "\n";
    s += "void main()\n";
    s += " {\n";
    s += "\t";
    s += &gen_compare_op(frag_color(version), block, "v_");
    s += "}\n";
    s
}

fn single_line(s: &str) -> String {
    s.replace('\n', " ")
}

/// Vertex half of a `both` case: `${DECLARATIONS}`, `${SETUP}`, `${OUTPUT}`,
/// `${POSITION_FRAG_COLOR}`.
pub fn specialize_vertex_shader(src: &str, block: &ValueBlock, version: GlslVersion) -> String {
    let (vin, vout) = (vtx_in(version), vtx_out(version));
    let mut decl = format!("{vin} highp vec4 dEQP_Position;\n");
    let mut setup = String::new();
    let mut output = String::from("gl_Position = dEQP_Position;\n");
    for v in &block.values {
        let float_type = v.data_type.float_equivalent().name();
        let type_name = v.data_type.name();
        match v.storage {
            Storage::Input if is_float(v) => decl += &format!("{vin} {float_type} {};\n", v.name),
            Storage::Input => {
                decl += &format!("{vin} {float_type} a_{};\n", v.name);
                setup += &format!("{type_name} {0} = {type_name}(a_{0});\n", v.name);
            }
            Storage::Output if is_float(v) => decl += &format!("{vout} {float_type} {};\n", v.name),
            Storage::Output => {
                decl += &format!("{vout} {float_type} v_{};\n", v.name);
                decl += &format!("{type_name} {};\n", v.name);
                output += &format!("v_{0} = {float_type}({0});\n", v.name);
            }
            Storage::Uniform => {}
        }
    }
    src.replace("${DECLARATIONS}", &decl)
        .replace("${DECLARATIONS:single-line}", &single_line(&decl))
        .replace("${SETUP}", &setup)
        .replace("${OUTPUT}", &output)
        .replace("${POSITION_FRAG_COLOR}", "gl_Position")
}

/// Vertex shader of a complete case: `${VERTEX_DECLARATIONS}`,
/// `${VERTEX_SETUP}`, `${VERTEX_OUTPUT}`.
pub fn specialize_vertex_only(src: &str, block: &ValueBlock, version: GlslVersion) -> String {
    let vin = vtx_in(version);
    let mut decl = format!("{vin} highp vec4 dEQP_Position;\n");
    let mut setup = String::new();
    let output = "gl_Position = dEQP_Position;\n";
    for v in &block.values {
        let type_name = v.data_type.name();
        match v.storage {
            Storage::Input if is_float(v) => decl += &format!("{vin} {type_name} {};\n", v.name),
            Storage::Input => {
                let float_type = v.data_type.float_equivalent().name();
                decl += &format!("{vin} {float_type} a_{};\n", v.name);
                setup += &format!("{type_name} {0} = {type_name}(a_{0});\n", v.name);
            }
            Storage::Uniform if !v.name.contains('.') => {
                decl += &format!("uniform {type_name} {};\n", v.name)
            }
            _ => {}
        }
    }
    src.replace("${VERTEX_DECLARATIONS}", &decl)
        .replace("${VERTEX_DECLARATIONS:single-line}", &single_line(&decl))
        .replace("${VERTEX_SETUP}", &setup)
        .replace("${VERTEX_OUTPUT}", output)
}

/// Fragment half of a `both` case: `${DECLARATIONS}`, `${SETUP}`, `${OUTPUT}`,
/// `${POSITION_FRAG_COLOR}`.
pub fn specialize_fragment_shader(src: &str, block: &ValueBlock, version: GlslVersion) -> String {
    let color = frag_color(version);
    let mut decl = gen_compare_functions(block, false);
    let mut setup = String::new();
    let output = gen_compare_op(color, block, "");
    if version.uses_inout() {
        decl += "layout(location = 0) out mediump vec4 dEQP_FragColor;\n";
    }
    for v in &block.values {
        let float_type = v.data_type.float_equivalent().name();
        let ref_type = v.data_type.name();
        match v.storage {
            Storage::Input if is_float(v) => {
                decl += &format!("{} {float_type} {};\n", frag_in(version), v.name)
            }
            Storage::Input => {
                decl += &format!("{} {float_type} v_{};\n", frag_in(version), v.name);
                let offset = if v.data_type.is_int_or_ivec() {
                    " * 1.0025"
                } else {
                    ""
                };
                setup += &format!("{ref_type} {0} = {ref_type}(v_{0}{offset});\n", v.name);
            }
            Storage::Output => {
                decl += &format!("uniform {ref_type} ref_{};\n", v.name);
                decl += &format!("{ref_type} {};\n", v.name);
            }
            Storage::Uniform => {}
        }
    }
    src.replace("${DECLARATIONS}", &decl)
        .replace("${DECLARATIONS:single-line}", &single_line(&decl))
        .replace("${SETUP}", &setup)
        .replace("${OUTPUT}", &output)
        .replace("${POSITION_FRAG_COLOR}", color)
}

/// Fragment shader of a complete case: `${FRAGMENT_DECLARATIONS}`,
/// `${FRAGMENT_OUTPUT}`, `${FRAG_COLOR}`.
pub fn specialize_fragment_only(src: &str, block: &ValueBlock, version: GlslVersion) -> String {
    let color = frag_color(version);
    let mut decl = gen_compare_functions(block, false);
    let output = gen_compare_op(color, block, "");
    if version.uses_inout() {
        decl += "layout(location = 0) out mediump vec4 dEQP_FragColor;\n";
    }
    for v in &block.values {
        let ref_type = v.data_type.name();
        match v.storage {
            Storage::Output => {
                decl += &format!("uniform {ref_type} ref_{};\n", v.name);
                decl += &format!("{ref_type} {};\n", v.name);
            }
            Storage::Uniform if !v.name.contains('.') => {
                decl += &format!("uniform {ref_type} {};\n", v.name)
            }
            _ => {}
        }
    }
    src.replace("${FRAGMENT_DECLARATIONS}", &decl)
        .replace("${FRAGMENT_DECLARATIONS:single-line}", &single_line(&decl))
        .replace("${FRAGMENT_OUTPUT}", &output)
        .replace("${FRAG_COLOR}", color)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse;

    const CASE: &str = r#"
case c
    version 300 es
    values
    {
        input int in0 = [ 1 | 2 ];
        output float out0 = [ 1.0 | 2.0 ];
        output bool out1 = [ true | false ];
    }
    both ""
        #version 300 es
        precision highp float;
        ${DECLARATIONS}
        void main()
        {
            ${SETUP}
            out0 = float(in0);
            out1 = in0 == 1;
            ${OUTPUT}
        }
    ""
end
"#;

    fn case() -> Case {
        parse(CASE).unwrap().cases()[0].1.clone()
    }

    #[test]
    fn vertex_half_of_both_case() {
        let p = program_sources(&case(), CaseKind::VertexOnly);
        assert_eq!(
            p.vertex,
            "#version 300 es\nprecision highp float;\n\
             in highp vec4 dEQP_Position;\nin float a_in0;\nout float out0;\nout float v_out1;\nbool out1;\n\n\
             void main()\n{\n\
             \x20   int in0 = int(a_in0);\n\n\
             \x20   out0 = float(in0);\n    out1 = in0 == 1;\n\
             \x20   gl_Position = dEQP_Position;\nv_out1 = float(out1);\n\n}\n"
        );
        assert_eq!(
            p.fragment,
            "#version 300 es\nprecision highp float;\nprecision highp int;\n\n\
             layout(location = 0) out mediump vec4 dEQP_FragColor;\n\n\
             bool isOk (float a, bool b) { return ((a > 0.5) == b); }\n\
             bool isOk (float a, float b, float eps) { return (abs(a-b) <= (eps*abs(b) + eps)); }\n\n\
             in float out0;\nuniform float ref_out0;\nin float v_out1;\nuniform bool ref_out1;\n\n\
             void main()\n {\n\
             \tbool RES = isOk(out0, ref_out0, 0.05);\nRES = RES && isOk(v_out1, ref_out1);\n\
             dEQP_FragColor = vec4(RES, RES, RES, 1.0);\n}\n"
        );
    }

    #[test]
    fn fragment_half_of_both_case() {
        let p = program_sources(&case(), CaseKind::FragmentOnly);
        assert_eq!(
            p.vertex,
            "#version 300 es\nprecision highp float;\nprecision highp int;\n\n\
             in highp vec4 dEQP_Position;\nin float a_in0;\nout float v_in0;\n\n\
             void main()\n {\n\tgl_Position = dEQP_Position;\n\tv_in0 = a_in0;\n}\n"
        );
        assert!(p.fragment.contains("in float v_in0;\n"));
        assert!(p.fragment.contains("    int in0 = int(v_in0 * 1.0025);\n"));
        assert!(p.fragment.contains("uniform bool ref_out1;\nbool out1;\n"));
        assert!(p.fragment.contains("RES = RES && isOk(out1, ref_out1);\n"));
        assert!(!p.fragment.contains("${"));
    }

    #[test]
    fn es100_uses_attribute_and_gl_frag_color() {
        let text = CASE
            .replace("#version 300 es\n", "")
            .replace("version 300 es\n", "");
        let c = parse(&text).unwrap().cases()[0].1.clone();
        let p = program_sources(&c, CaseKind::VertexOnly);
        assert!(p
            .vertex
            .starts_with("precision highp float;\nattribute highp vec4 dEQP_Position;\n"));
        assert!(p
            .fragment
            .starts_with("#version 100\nprecision mediump float;\n"));
        assert!(p
            .fragment
            .contains("gl_FragColor = vec4(RES, RES, RES, 1.0);\n"));
    }
}
