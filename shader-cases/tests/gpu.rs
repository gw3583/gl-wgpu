//! The runner's GPU path, fed hand-built `LinkedProgram`s parsed from WGSL.

use gl_wgpu_glsl::{
    Attribute, BufferBinding, GlType, LinkedProgram, ResourceBinding, StageMask, Uniform,
    UniformStorage,
};
use shader_cases::gpu::Gpu;
use shader_cases::run::{render, ResultClass};
use shader_cases::{parse, CaseKind};

const CASE: &str = r#"
case double
    values
    {
        input float in0 = [ 1.0 | 2.0 | -3.5 ];
        output float out0 = [ 2.0 | 4.0 | -7.0 ];
        uniform mat2 m = [ mat2(1.0, 2.0, 3.0, 4.0) | mat2(1.0, 2.0, 3.0, 4.0) | mat2(1.0, 2.0, 3.0, 4.0) ];
    }
    both ""
        ${DECLARATIONS}
        void main() {}
    ""
end
"#;

fn vertex_wgsl(factor: f32) -> String {
    format!(
        r#"
struct VOut {{ @builtin(position) pos: vec4<f32>, @location(0) out0: f32 }}
@vertex
fn main(@location(0) p: vec4<f32>, @location(1) in0: f32) -> VOut {{
    var o: VOut;
    o.pos = vec4<f32>(p.x, -p.y, (p.z + p.w) * 0.5, p.w);
    o.out0 = in0 * {factor:.1};
    return o;
}}
"#
    )
}

const FRAGMENT_WGSL: &str = r#"
struct Block { ref_out0: f32, m: mat2x2<f32> }
@group(0) @binding(0) var<uniform> u: Block;
@fragment
fn main(@location(0) out0: f32) -> @location(0) vec4<f32> {
    let ok = abs(out0 - u.ref_out0) <= 0.05 * abs(u.ref_out0) + 0.05
        && all(u.m[0] == vec2<f32>(1.0, 2.0)) && all(u.m[1] == vec2<f32>(3.0, 4.0));
    let r = select(0.0, 1.0, ok);
    return vec4<f32>(r, r, r, 1.0);
}
"#;

fn program(factor: f32, binding: u32) -> LinkedProgram {
    let vertex = naga::front::wgsl::parse_str(&vertex_wgsl(factor)).unwrap();
    let fragment = naga::front::wgsl::parse_str(FRAGMENT_WGSL).unwrap();
    let block = |offset, matrix_stride| UniformStorage::DefaultBlock {
        offset,
        array_stride: 0,
        matrix_stride,
    };
    LinkedProgram {
        vertex,
        fragment,
        vertex_entry: "main".into(),
        fragment_entry: "main".into(),
        attributes: vec![
            Attribute {
                name: "dEQP_Position".into(),
                ty: GlType::FloatVec4,
                array_size: 1,
                location: 0,
                ..Default::default()
            },
            Attribute {
                name: "in0".into(),
                ty: GlType::Float,
                array_size: 1,
                location: 1,
                ..Default::default()
            },
        ],
        uniforms: vec![
            Uniform {
                name: "ref_out0".into(),
                ty: GlType::Float,
                array_size: 1,
                location: 0,
                storage: block(0, 0),
                stages: StageMask::FRAGMENT,
                ..Default::default()
            },
            Uniform {
                name: "m".into(),
                ty: GlType::FloatMat2,
                array_size: 1,
                location: 1,
                storage: block(8, 8),
                stages: StageMask::FRAGMENT,
                ..Default::default()
            },
        ],
        uniform_blocks: vec![],
        default_block: Some(BufferBinding {
            binding: ResourceBinding { group: 0, binding },
            size: 24,
            stages: StageMask::FRAGMENT,
        }),
        fragment_outputs: vec![],
        transform_feedback_varyings: vec![],
        writes_point_size: false,
        ..Default::default()
    }
}

fn gpu() -> Option<Gpu> {
    match Gpu::new(std::env::var("SHADER_CASES_ADAPTER").ok().as_deref()) {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

#[test]
fn hand_built_programs() {
    let Some(gpu) = gpu() else { return };
    let file = parse(CASE).unwrap();
    let case = file.cases()[0].1;

    let good = render(case, CaseKind::VertexOnly, &program(2.0, 0), &gpu, None);
    assert_eq!(good.class, ResultClass::Pass, "{}", good.reason);

    let bad = render(case, CaseKind::VertexOnly, &program(3.0, 0), &gpu, None);
    assert_eq!(bad.class, ResultClass::WrongValues, "{}", bad.reason);
    assert!(bad.reason.contains("sub-case 1/3"), "{}", bad.reason);
    assert!(bad.reason.contains("all black"), "{}", bad.reason);

    let wrong_binding = render(case, CaseKind::VertexOnly, &program(2.0, 1), &gpu, None);
    assert_eq!(wrong_binding.class, ResultClass::Rejected, "{}", wrong_binding.reason);

    eprintln!("bad: {}\nwrong binding: {}", bad.reason, wrong_binding.reason);
    let fragment_kind = render(case, CaseKind::FragmentOnly, &program(2.0, 0), &gpu, None);
    assert_eq!(fragment_kind.class, ResultClass::WrongValues, "{}", fragment_kind.reason);
}
