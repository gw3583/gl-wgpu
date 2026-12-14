use crate::*;

fn build(vs: &str, fs: &str) -> Result<LinkedProgram, String> {
    let o = CompileOptions {
        extensions: ExtensionSet::all(),
        ..Default::default()
    };
    let v = compile(Stage::Vertex, vs, &o).map_err(|e| format!("vs: {e}"))?;
    let f = compile(Stage::Fragment, fs, &o).map_err(|e| format!("fs: {e}"))?;
    link(&v, &f, &LinkOptions::default()).map_err(|e| format!("link: {e}"))
}

const VS100: &str = "attribute vec4 p; void main() { gl_Position = p; }";
const VS300: &str = "#version 300 es\nin vec4 p; void main() { gl_Position = p; }";

fn fs100(body: &str) -> String {
    format!("precision mediump float;\n{body}")
}

fn fs300(body: &str) -> String {
    format!("#version 300 es\nprecision highp float;\nprecision highp int;\nout vec4 o;\n{body}")
}

#[track_caller]
fn ok(vs: &str, fs: &str) -> LinkedProgram {
    match build(vs, fs) {
        Ok(p) => p,
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn textures_es100() {
    ok(
        "attribute vec4 p; uniform sampler2D t; uniform samplerCube c; varying vec4 v;\n\
         void main() { v = texture2DLod(t, p.xy, 0.0) + texture2DProjLod(t, p.xyz, 1.0) + textureCubeLod(c, p.xyz, 0.0); gl_Position = p; }",
        &fs100(
            "uniform sampler2D t; uniform samplerCube c; varying vec4 v;\n\
             void main() { gl_FragColor = v + texture2D(t, v.xy) + texture2D(t, v.xy, 1.0) + texture2DProj(t, v) + texture2DProj(t, v.xyz, 0.5) + textureCube(c, v.xyz); }",
        ),
    );
}

#[test]
fn textures_es300() {
    ok(
        VS300,
        &fs300(
            "uniform sampler2D a; uniform highp sampler3D b; uniform highp sampler2DArray c; uniform highp sampler2DShadow d;\n\
             uniform highp isampler2D e; uniform highp usampler3D f; uniform highp samplerCubeShadow g; uniform highp sampler2DArrayShadow h;\n\
             void main() {\n\
               vec4 r = texture(a, vec2(0.5)) + texture(a, vec2(0.5), 1.0) + textureLod(a, vec2(0.5), 0.0) + textureOffset(a, vec2(0.5), ivec2(1, -1));\n\
               r += textureProj(a, vec3(0.5)) + textureGrad(a, vec2(0.5), vec2(0.1), vec2(0.1)) + texelFetch(a, ivec2(0), 0) + texelFetchOffset(a, ivec2(0), 0, ivec2(1));\n\
               r += texture(b, vec3(0.5)) + texture(c, vec3(0.5, 0.5, 1.0)) + textureLodOffset(c, vec3(0.5), 0.0, ivec2(1));\n\
               r.x += texture(d, vec3(0.5)) + textureProj(d, vec4(0.5)) + textureLod(d, vec3(0.5), 0.0) + texture(g, vec4(0.5)) + texture(h, vec4(0.5));\n\
               r += vec4(texture(e, vec2(0.5))) + vec4(texelFetch(f, ivec3(0), 0));\n\
               r.xy += vec2(textureSize(a, 0)) + vec2(textureSize(c, 0).xy);\n\
               o = r; }",
        ),
    );
}

#[test]
fn sampler_arrays_structs_and_params() {
    let p = ok(
        VS300,
        &fs300(
            "struct S { sampler2D t; vec4 c; }; uniform S s[2]; uniform sampler2D arr[3];\n\
             vec4 f(sampler2D x, vec2 uv) { return texture(x, uv); }\n\
             void main() { o = f(arr[2], vec2(0.0)) + texture(s[1].t, vec2(0.0)) + s[0].c; }",
        ),
    );
    let names: Vec<_> = p.uniforms.iter().map(|u| u.name.as_str()).collect();
    assert_eq!(names, ["s[0].t", "s[0].c", "s[1].t", "s[1].c", "arr[0]"]);
    match &p.uniforms[4].storage {
        UniformStorage::Sampler { slots } => assert_eq!(slots.len(), 3),
        s => panic!("{s:?}"),
    }
}

#[test]
fn default_block_layout() {
    let p = ok(
        "attribute vec4 p; uniform mat3 m; uniform float f[3]; uniform bool b; uniform vec3 v; varying vec4 o;\n\
         void main() { o = vec4(m * v, f[1]) + (b ? 1.0 : 0.0); gl_Position = p; }",
        &fs100("varying vec4 o; uniform mat2 n[2]; void main() { gl_FragColor = o + n[1][0].xyxy; }"),
    );
    let get = |n: &str| {
        let u = p.uniforms.iter().find(|u| u.name == n).unwrap();
        match u.storage {
            UniformStorage::DefaultBlock {
                offset,
                array_stride,
                matrix_stride,
            } => (offset, array_stride, matrix_stride),
            _ => panic!(),
        }
    };
    assert_eq!(get("m"), (0, 0, 16));
    assert_eq!(get("f[0]"), (48, 16, 0));
    assert_eq!(get("b"), (96, 0, 0));
    assert_eq!(get("v"), (112, 0, 0));
    assert_eq!(get("n[0]"), (128, 32, 16));
    assert_eq!(p.default_block.unwrap().size, 192);
}

#[test]
fn uniform_blocks() {
    let p = ok(
        "#version 300 es\nlayout(std140) uniform B { mat3 m; layout(row_major) mat2x3 r; float f[2]; bool b; } inst; in vec4 p;\n\
         void main() { gl_Position = p + vec4(inst.m[0] + inst.r[1].xyx + inst.f[1], inst.b ? 1.0 : 0.0); }",
        &fs300(
            "uniform C { vec4 a; } c[2]; struct S { vec2 x; float y; }; uniform D { S s; uvec3 u; };\n\
             void main() { o = c[1].a + vec4(s.x, s.y, float(u.z)); }",
        ),
    );
    let names: Vec<_> = p.uniform_blocks.iter().map(|b| b.name.as_str()).collect();
    assert_eq!(names, ["B", "C[0]", "C[1]", "D"]);
    let b = &p.uniform_blocks[0];
    let m: Vec<_> = b.members.iter().map(|m| (m.name.as_str(), m.offset)).collect();
    assert_eq!(m, [("B.m", 0), ("B.r", 48), ("B.f[0]", 96), ("B.b", 128)]);
    assert!(b.members[1].row_major);
}

#[test]
fn control_flow_and_functions() {
    ok(
        VS300,
        &fs300(
            "void g(inout vec4 a, out float b, in int c) { a.yx = a.xy; b = float(c); }\n\
             float h(float x) { if (x > 1.0) return x; else return -x; }\n\
             void main() {\n\
               vec4 a = vec4(1.0); float b; int n = 0; mat3 m = mat3(2.0);\n\
               for (int i = 0; i < 4; i++) { if (i == 2) continue; n += i; }\n\
               while (n > 0) { n--; if (n == 3) break; }\n\
               do { n++; } while (n < 2);\n\
               switch (n) { case 1: a.x = 1.0; case 2: a.y = 2.0; break; default: a.z = 3.0; }\n\
               g(a, b, n); g(a, a.w, 1);\n\
               bool t = (n > 1 && h(a.x) > 0.0) || b == 1.0;\n\
               int k = 0; float z = t ? h(1.0) : h(2.0);\n\
               m[k][k] = z; m[1] = vec3(1.0); a.xyz = m * a.xyz;\n\
               float arr[3] = float[3](1.0, 2.0, 3.0); arr[k] = 4.0;\n\
               if (arr == float[3](4.0, 2.0, 3.0) && m != mat3(1.0)) discard;\n\
               a += vec4(arr.length()) * float((ivec2(3) % 2 << 1).x);\n\
               o = a + vec4(b, z, float(n), 0.0); }",
        ),
    );
}

#[test]
fn structs_and_globals() {
    ok(
        "attribute vec4 p; struct L { vec3 d; float k; }; varying vec3 v; varying mat2 vm;\n\
         L f(L l) { l.k *= 2.0; return l; } float gg = 2.0;\n\
         void main() { L l = L(p.xyz, 1.0); L m = f(l); v = m.d * m.k * gg; vm = mat2(p); gl_Position = p; gl_PointSize = 2.0; }",
        &fs100("varying vec3 v; varying mat2 vm; void main() { gl_FragColor = vec4(v, vm[1][1]) + gl_FragCoord * (gl_FrontFacing ? 1.0 : 0.0); }"),
    );
}

#[test]
fn builtin_functions() {
    ok(
        VS300,
        &fs300(
            "uniform vec4 u; void main() {\n\
               vec4 r = mod(u, 2.0) + clamp(u, 0.0, 1.0) + mix(u, u.wzyx, 0.5) + step(0.5, u) + smoothstep(0.0, 1.0, u);\n\
               r += vec4(length(u), distance(u, u), dot(u, u), determinant(mat2(u))) + normalize(u) + faceforward(u, u, u);\n\
               r += reflect(u, u) + refract(u, u, 0.5) + vec4(cross(u.xyz, u.zyx), 1.0) + fwidth(u) + dFdx(u) + dFdy(u);\n\
               mat3 m = inverse(mat3(u.x)) * transpose(mat3(u.y)); r.xyz += m[0] + outerProduct(u.xyz, u.xyz)[1];\n\
               vec4 ip; r += modf(u, ip) + ip;\n\
               r += vec4(floatBitsToInt(u.x), floatBitsToUint(u.y), uintBitsToFloat(1u), intBitsToFloat(1));\n\
               r.x += unpackHalf2x16(packHalf2x16(u.xy)).x + unpackSnorm2x16(packSnorm2x16(u.xy)).y;\n\
               r += vec4(mix(u.xy, u.zw, bvec2(true, false)), round(u.x), roundEven(u.y)) + vec4(isnan(u)) + vec4(isinf(u));\n\
               r += vec4(min(ivec4(u), 3)) + vec4(max(uvec4(u), uvec4(1u))) + vec4(abs(ivec4(u))) + vec4(sign(ivec4(u)));\n\
               r.x += sinh(u.x) + atan(u.x, u.y) + atan(u.x) + inversesqrt(u.x) + exp2(u.x) + log2(u.x) + pow(u.x, u.y);\n\
               r = matrixCompMult(mat4(r, r, r, r), mat4(u, u, u, u))[0];\n\
               o = r; }",
        ),
    );
}

#[test]
fn fragdata_and_outputs() {
    let p = ok(
        VS100,
        "#extension GL_EXT_draw_buffers : require\nprecision mediump float; void main() { gl_FragData[0] = vec4(1.0); gl_FragData[1] = vec4(0.0); }",
    );
    assert_eq!(p.fragment_outputs[0].array_size, 4);
    let p = ok(
        VS300,
        "#version 300 es\nprecision highp float; layout(location = 1) out vec4 a; layout(location = 0) out ivec2 b; void main() { a = vec4(1.0); b = ivec2(2); }",
    );
    assert_eq!(p.fragment_outputs.len(), 2);
}

#[test]
fn blend_func_extended() {
    let idx = |p: &LinkedProgram| -> Vec<(String, u32, u32)> {
        p.fragment_outputs.iter().map(|o| (o.name.clone(), o.location, o.index)).collect()
    };
    let p = ok(
        VS300,
        "#version 300 es\n#extension GL_EXT_blend_func_extended : require\nprecision highp float;\n\
         layout(location = 0, index = 0) out vec4 a; layout(location = 0, index = 1) out vec4 b;\n\
         void main() { a = vec4(1.0); b = vec4(0.5); }",
    );
    assert_eq!(idx(&p), [("a".into(), 0, 0), ("b".into(), 0, 1)]);
    let p = ok(
        VS300,
        "#version 300 es\n#extension GL_EXT_blend_func_extended : require\nprecision highp float;\n\
         layout(location = 0, index = 1) out vec3 b; void main() { b = vec3(0.5); gl_FragDepth = 0.5; }",
    );
    assert_eq!(idx(&p), [("b".into(), 0, 1)]);
    let p = ok(
        VS100,
        "#extension GL_EXT_blend_func_extended : require\nprecision mediump float;\n\
         void main() { gl_FragColor = vec4(1.0); gl_SecondaryFragColorEXT = vec4(gl_MaxDualSourceDrawBuffersEXT); }",
    );
    assert_eq!(idx(&p), [("gl_FragColor".into(), 0, 0), ("gl_SecondaryFragColorEXT".into(), 0, 1)]);
    let p = ok(
        VS100,
        "#extension GL_EXT_blend_func_extended : require\n#extension GL_EXT_draw_buffers : require\nprecision mediump float;\n\
         void main() { gl_FragData[0] = vec4(1.0); gl_SecondaryFragDataEXT[0] = vec4(0.5); }",
    );
    assert_eq!(p.fragment_outputs[1].array_size, 1);

    let o = CompileOptions { extensions: ExtensionSet::all(), ..Default::default() };
    let v = compile(Stage::Vertex, VS300, &o).unwrap();
    let f = compile(
        Stage::Fragment,
        "#version 300 es\n#extension GL_EXT_blend_func_extended : require\nprecision highp float;\nout vec4 a; out vec4 b;\n\
         void main() { a = vec4(1.0); b = vec4(0.5); }",
        &o,
    )
    .unwrap();
    let bindings = [("a".to_string(), 0, 0), ("b".to_string(), 0, 1)];
    let p = link(&v, &f, &LinkOptions { frag_data_bindings: &bindings, ..Default::default() }).unwrap();
    assert_eq!(idx(&p), [("a".into(), 0, 0), ("b".into(), 0, 1)]);
    let bindings = [("a".to_string(), 1, 0), ("b".to_string(), 0, 1)];
    assert!(link(&v, &f, &LinkOptions { frag_data_bindings: &bindings, ..Default::default() }).is_err());
    let bindings = [("a".to_string(), 0, 0), ("b".to_string(), 1, 1)];
    assert!(link(&v, &f, &LinkOptions { frag_data_bindings: &bindings, ..Default::default() }).is_err());

    for (fs, what) in [
        (
            "#version 300 es\nprecision highp float; layout(location = 0, index = 1) out vec4 b; void main() { b = vec4(0.5); }",
            "index without the extension",
        ),
        (
            "#version 300 es\n#extension GL_EXT_blend_func_extended : require\nprecision highp float; layout(location = 0, index = 2) out vec4 b; void main() { b = vec4(0.5); }",
            "index 2",
        ),
        (
            "#extension GL_EXT_blend_func_extended : require\nprecision mediump float; void main() { gl_FragColor = vec4(1.0); gl_SecondaryFragDataEXT[0] = vec4(0.5); }",
            "gl_FragColor with gl_SecondaryFragDataEXT",
        ),
        (
            "precision mediump float; void main() { gl_SecondaryFragColorEXT = vec4(0.5); }",
            "secondary output without the extension",
        ),
    ] {
        let vs = if fs.starts_with("#version") { VS300 } else { VS100 };
        assert!(build(vs, fs).is_err(), "{what}");
    }
}

#[test]
fn attributes_and_varyings() {
    let p = ok(
        "#version 300 es\nlayout(location = 3) in vec4 p; in mat3 m; in ivec2 i; flat out ivec2 fi; centroid out vec3 c; out float arr[2];\n\
         void main() { fi = i; c = m[0]; arr[0] = 1.0; arr[1] = 2.0; gl_Position = p; }",
        &fs300("flat in ivec2 fi; centroid in vec3 c; in float arr[2]; void main() { o = vec4(vec2(fi), c.x, arr[1]); }"),
    );
    let a: Vec<_> = p.attributes.iter().map(|a| (a.name.as_str(), a.location)).collect();
    assert_eq!(a, [("p", 3), ("m", 0), ("i", 4)]);
}

#[test]
fn link_errors() {
    let e = build(VS100, &fs100("varying vec4 v; void main() { gl_FragColor = v; }")).unwrap_err();
    assert!(e.contains("not declared in the vertex shader"), "{e}");
    let e = build(
        "attribute vec4 p; varying vec3 v; void main() { v = p.xyz; gl_Position = p; }",
        &fs100("varying vec4 v; void main() { gl_FragColor = v; }"),
    )
    .unwrap_err();
    assert!(e.contains("types of varying"), "{e}");
    let e = build(
        "attribute vec4 p; uniform vec4 u; void main() { gl_Position = p + u; }",
        &fs100("uniform vec3 u; void main() { gl_FragColor = u.xyzx; }"),
    )
    .unwrap_err();
    assert!(e.contains("types of uniform"), "{e}");
    let e = build("attribute vec4 p; float f(); void main() { gl_Position = p * f(); }", &fs100("void main() {}")).unwrap_err();
    assert!(e.contains("not defined"), "{e}");
}

#[test]
fn clip_space_fixup_present() {
    let p = ok(VS100, &fs100("void main() { gl_FragColor = vec4(1.0); }"));
    let ep = &p.vertex.entry_points[0];
    assert_eq!(ep.name, p.vertex_entry);
    assert!(ep.function.expressions.iter().any(|(_, e)| matches!(
        e,
        naga::Expression::Unary {
            op: naga::UnaryOperator::Negate,
            ..
        }
    )));
}

#[test]
fn depth_range_and_sign() {
    let p = ok(
        "attribute vec4 p; varying float d; void main() { d = gl_DepthRange.diff; gl_Position = p; }",
        &fs100("varying float d; void main() { gl_FragColor = vec4(d, gl_DepthRange.near, gl_DepthRange.far, 1.0); }"),
    );
    assert!(p.uniforms.is_empty());
    assert_eq!(p.internal.depth_range, Some(0));
    assert_eq!(p.default_block.unwrap().size, 16);
    assert!(p.vertex.overrides.iter().any(|(_, o)| o.name.as_deref() == Some(DEPTH_SIGN_CONSTANT)));
    let p = ok(VS100, &fs100("uniform vec2 u; void main() { gl_FragColor = vec4(u, gl_DepthRange.far, 1.0); }"));
    assert_eq!(p.uniforms.len(), 1);
    assert_eq!(p.internal.depth_range, Some(16));
}

#[test]
fn attribute_aliasing() {
    let o = CompileOptions::default();
    let v = compile(
        Stage::Vertex,
        "attribute mat2 a_0; attribute vec4 a_1; attribute vec4 a_2; uniform float u_A; varying vec4 c;\n\
         void main() { c = vec4(0.0); if (u_A != 0.0) c += vec4(a_0[0], a_0[1]); if (u_A == 0.0) c += a_1; if (0 != 0) c += a_2; gl_Position = c; }",
        &o,
    )
    .unwrap();
    let f = compile(Stage::Fragment, &fs100("varying vec4 c; void main() { gl_FragColor = c; }"), &o).unwrap();
    let b = [("a_0".to_string(), 1), ("a_1".to_string(), 2), ("a_2".to_string(), 2)];
    let p = link(&v, &f, &LinkOptions { attrib_bindings: &b, ..Default::default() }).unwrap();
    let a: Vec<_> = p.attributes.iter().map(|a| (a.name.as_str(), a.location)).collect();
    assert_eq!(a, [("a_0", 1), ("a_1", 2)]);
    let e = link(&v, &f, &LinkOptions { attrib_bindings: &b, forbid_attribute_aliasing: true, ..Default::default() }).unwrap_err();
    assert!(e.info_log.contains("aliases"), "{}", e.info_log);
}

#[test]
fn sampler_struct_arguments() {
    ok(
        VS100,
        &fs100(
            "struct S { sampler2D source; }; mediump vec4 fun(S s) { return texture2D(s.source, vec2(0.5)); }\n\
             mediump vec4 fun2(S s[2]) { return texture2D(s[1].source, vec2(0.5)); }\n\
             struct T { float f; S inner; sampler2D t2; }; vec4 g(T t) { return t.f * texture2D(t.inner.source, vec2(0.0)) + fun(t.inner) + texture2D(t.t2, vec2(1.0)); }\n\
             uniform S s; uniform S sa[2]; uniform T t;\n\
             void main() { gl_FragColor = fun(s) + fun2(sa) + g(t); }",
        ),
    );
}

#[test]
fn scoping_and_preprocessor_rules() {
    let o = CompileOptions::default();
    compile(Stage::Vertex, "int func(int inp, int x) { int x = 5; return inp + x; } void main() { gl_Position = vec4(func(1, 2)); }", &o).unwrap();
    compile(Stage::Vertex, "#version 300 es\nint func(int inp, int x) { int x = 5; return inp + x; } void main() { gl_Position = vec4(func(1, 2)); }", &o).unwrap_err();
    compile(Stage::Vertex, "#define AAA defined(BBB)\n#if !AAA\nvoid main() {}\n#endif\n", &o).unwrap();
    compile(Stage::Vertex, "void main() {\n#extension all : disable\n}", &o).unwrap_err();
    compile(Stage::Vertex, "const vec2 r = refract(vec2(1.0, 0.0), vec2(0.0, 1.0), 0.5); void main() { gl_Position = vec4(r, 0.0, 1.0); }", &o).unwrap();
}

#[test]
fn webgl_mode_rules() {
    let es = CompileOptions::default();
    let web = CompileOptions { mode: SpecMode::WebGl, ..Default::default() };
    let vs = |body: &str| format!("attribute vec4 p; uniform vec4 u[4]; varying vec4 v[2];\nvoid main() {{ vec4 a[3]; int k = int(p.x); {body} gl_Position = p; }}");
    let cases = [
        ("for (int i = 0; i < 3; i++) { a[i] = u[i]; v[i - 1 + 1] = a[i]; }", true),
        ("for (float f = 0.0; f <= 2.0; f += 0.5) { a[0].x += f; }", true),
        ("a[0] = u[k];", true),
        ("a[k] = p;", false),
        ("v[k] = p;", false),
        ("int n = 0; while (n < 2) { n++; }", false),
        ("int n = 0; do { n++; } while (n < 2);", false),
        ("for (int i = 0; i < k; i++) {}", false),
        ("for (int i = k; i < 3; i++) {}", false),
        ("for (int i = 0; i < 3; i += k) {}", false),
        ("for (int i = 0; i < 3; i++) { i = 2; }", false),
        ("int j; for (j = 0; j < 3; j++) {}", false),
    ];
    for (body, ok_web) in cases {
        let src = vs(body);
        assert!(compile(Stage::Vertex, &src, &es).is_ok(), "es: {body}");
        assert_eq!(compile(Stage::Vertex, &src, &web).is_ok(), ok_web, "webgl: {body}");
    }
    let fs = "precision mediump float; uniform vec4 u[4]; uniform int k; void main() { gl_FragColor = u[k]; }";
    compile(Stage::Fragment, fs, &es).unwrap();
    compile(Stage::Fragment, fs, &web).unwrap_err();
    let pp = "#define AAA defined(BBB)\n#if !AAA\nvoid main() {}\n#endif\n";
    compile(Stage::Vertex, pp, &es).unwrap();
    compile(Stage::Vertex, pp, &web).unwrap_err();
    let packed = "#version 300 es\nlayout(packed) uniform B { vec4 x; }; void main() { gl_Position = x; }";
    compile(Stage::Vertex, packed, &es).unwrap();
    compile(Stage::Vertex, packed, &web).unwrap_err();
    let kw = "#version 300 es\nvoid main() { float image2DShadow = 1.0; gl_Position = vec4(image2DShadow); }";
    compile(Stage::Vertex, kw, &es).unwrap();
    compile(Stage::Vertex, kw, &web).unwrap_err();
}

fn build_tf(vs: &str, fs: &str, names: &[&str], mode: TransformFeedbackMode) -> Result<LinkedProgram, String> {
    let o = CompileOptions::default();
    let v = compile(Stage::Vertex, vs, &o).map_err(|e| format!("vs: {e}"))?;
    let f = compile(Stage::Fragment, fs, &o).map_err(|e| format!("fs: {e}"))?;
    let varyings: Vec<String> = names.iter().map(|s| s.to_string()).collect();
    let lo = LinkOptions {
        transform_feedback: Some(TransformFeedbackSpec { varyings: &varyings, mode }),
        ..Default::default()
    };
    link(&v, &f, &lo).map_err(|e| format!("link: {e}"))
}

#[test]
fn transform_feedback_variant() {
    let vs = "#version 300 es\nstruct S { float a; vec2 b; };\nin vec4 p; out S s; flat out uint u[3]; out mat2 m;\n\
              void main() { s.a = p.x; s.b = p.yz; u[0] = 1u; u[1] = 2u; u[2] = 3u; m = mat2(p); gl_Position = p; gl_PointSize = 2.0; }";
    let fs = fs300("void main() { o = vec4(1.0); }");
    let p = build_tf(vs, &fs, &["gl_Position", "s.a", "s.b", "u", "m", "gl_PointSize"], TransformFeedbackMode::Interleaved).unwrap();
    let tf = p.transform_feedback.as_ref().unwrap();
    assert_eq!(tf.buffers.len(), 1);
    assert_eq!(tf.buffers[0].stride, (4 + 1 + 2 + 3 + 4 + 1) * 4);
    assert!(p.vertex.entry_points.iter().any(|e| e.name == tf.vertex_entry));
    assert_eq!(p.transform_feedback_varyings[3].array_size, 3);
    let p = build_tf(vs, &fs, &["s.b", "u[2]", "m"], TransformFeedbackMode::Separate).unwrap();
    let tf = p.transform_feedback.unwrap();
    assert_eq!(tf.buffers.iter().map(|b| b.stride).collect::<Vec<_>>(), vec![8, 4, 16]);
    for bad in ["s", "u[3]", "nope", "s.c", "m[0]x", "s.b[0]"] {
        assert!(build_tf(vs, &fs, &[bad], TransformFeedbackMode::Interleaved).is_err(), "{bad}");
    }
    assert!(build_tf(VS300, &fs, &[], TransformFeedbackMode::Interleaved).unwrap().transform_feedback.is_none());
}

#[test]
fn point_variant_and_flat() {
    let p = ok(
        "#version 300 es\nin vec4 p; flat out int i; out vec2 t;\nvoid main() { i = gl_VertexID + gl_InstanceID; t = p.xy; gl_PointSize = p.z; gl_Position = p; }",
        &fs300("flat in int i; in vec2 t;\nvoid main() { o = vec4(gl_PointCoord, t) + float(i); }"),
    );
    assert!(p.has_flat_varyings);
    let pt = p.point.unwrap();
    assert_eq!(pt.point_coord_location, Some(2));
    assert!(p.vertex.entry_points.iter().any(|e| e.name == pt.vertex_entry));
    let p = ok(VS300, &fs300("void main() { o = vec4(1.0); }"));
    assert!(!p.has_flat_varyings);
    assert_eq!(p.point.unwrap().point_coord_location, None);
    let decl: String = (0..15).map(|i| format!("out vec4 v{i};")).collect();
    let fdecl: String = (0..15).map(|i| format!("in vec4 v{i};")).collect();
    let sum: String = (0..15).map(|i| format!("+v{i}")).collect();
    let vs = format!("#version 300 es\nin vec4 p; {decl}\nvoid main() {{ gl_Position = p; {} }}", (0..15).map(|i| format!("v{i} = p;")).collect::<String>());
    ok(&vs, &fs300(&format!("{fdecl}\nvoid main() {{ o = vec4(0.0){sum}; }}")));
    assert!(build(&vs, &fs300(&format!("{fdecl}\nvoid main() {{ o = vec4(gl_PointCoord, 0.0, 0.0){sum}; }}"))).is_err());
}

#[test]
fn size_one_arrays() {
    let p = ok(
        "#version 300 es\nin vec4 p; uniform B { vec3 q[1]; vec3 r; }; uniform float a[1];\nvoid main() { gl_Position = p + vec4(q[0] + r, a[0]); }",
        &fs300("out vec4 o2[1];\nvoid main() { o = vec4(1.0); }").replace("out vec4 o;\n", "layout(location = 0) out vec4 o;\nlayout(location = 1) "),
    );
    let m = &p.uniform_blocks[0].members;
    assert_eq!((m[0].name.as_str(), m[0].is_array, m[0].array_size, m[0].array_stride), ("q[0]", true, 1, 16));
    assert_eq!((m[1].name.as_str(), m[1].is_array, m[1].array_stride), ("r", false, 0));
    let a = p.uniforms.iter().find(|u| u.name.starts_with('a')).unwrap();
    assert_eq!((a.name.as_str(), a.is_array), ("a[0]", true));
    assert!(!p.attributes[0].is_array);
    let o2 = p.fragment_outputs.iter().find(|o| o.name == "o2").unwrap();
    assert!(o2.is_array && o2.array_size == 1);
}
