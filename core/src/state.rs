use crate::gl;
use crate::{Context, GlError};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StencilFace {
    pub func: u32,
    pub reference: i32,
    pub value_mask: u32,
    pub write_mask: u32,
    pub fail: u32,
    pub zfail: u32,
    pub zpass: u32,
}

impl Default for StencilFace {
    fn default() -> Self {
        StencilFace {
            func: gl::ALWAYS,
            reference: 0,
            value_mask: !0,
            write_mask: !0,
            fail: gl::KEEP,
            zfail: gl::KEEP,
            zpass: gl::KEEP,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Fixed-function state, tracked eagerly and translated at draw time.
#[derive(Clone, Debug)]
pub(crate) struct State {
    pub blend: bool,
    pub cull_face: bool,
    pub depth_test: bool,
    pub dither: bool,
    pub polygon_offset_fill: bool,
    pub sample_alpha_to_coverage: bool,
    pub sample_coverage: bool,
    pub scissor_test: bool,
    pub stencil_test: bool,
    pub primitive_restart_fixed_index: bool,
    pub rasterizer_discard: bool,

    pub blend_color: [f32; 4],
    pub blend_eq_rgb: u32,
    pub blend_eq_alpha: u32,
    pub blend_src_rgb: u32,
    pub blend_dst_rgb: u32,
    pub blend_src_alpha: u32,
    pub blend_dst_alpha: u32,
    pub color_mask: [bool; 4],

    pub clear_color: [f32; 4],
    pub clear_depth: f32,
    pub clear_stencil: i32,

    pub cull_mode: u32,
    pub front_face: u32,
    pub depth_func: u32,
    pub depth_mask: bool,
    pub depth_range: [f32; 2],
    pub stencil_front: StencilFace,
    pub stencil_back: StencilFace,
    pub polygon_offset: [f32; 2],
    pub line_width: f32,
    pub sample_coverage_value: f32,
    pub sample_coverage_invert: bool,

    pub viewport: Rect,
    pub scissor: Rect,

    pub pack_alignment: i32,
    pub unpack_alignment: i32,
    /// ES 3.0 `PACK_ROW_LENGTH`, `PACK_SKIP_ROWS`, `PACK_SKIP_PIXELS`.
    pub pack: [i32; 3],
    /// ES 3.0 `UNPACK_ROW_LENGTH`, `UNPACK_SKIP_ROWS`, `UNPACK_SKIP_PIXELS`,
    /// `UNPACK_IMAGE_HEIGHT`, `UNPACK_SKIP_IMAGES`.
    pub unpack: [i32; 5],
    pub generate_mipmap_hint: u32,
    pub derivative_hint: u32,
}

impl State {
    pub fn new(width: i32, height: i32) -> Self {
        let r = Rect {
            x: 0,
            y: 0,
            width,
            height,
        };
        State {
            blend: false,
            cull_face: false,
            depth_test: false,
            dither: true,
            polygon_offset_fill: false,
            sample_alpha_to_coverage: false,
            sample_coverage: false,
            scissor_test: false,
            stencil_test: false,
            primitive_restart_fixed_index: false,
            rasterizer_discard: false,
            blend_color: [0.0; 4],
            blend_eq_rgb: gl::FUNC_ADD,
            blend_eq_alpha: gl::FUNC_ADD,
            blend_src_rgb: gl::ONE,
            blend_dst_rgb: gl::ZERO,
            blend_src_alpha: gl::ONE,
            blend_dst_alpha: gl::ZERO,
            color_mask: [true; 4],
            clear_color: [0.0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            cull_mode: gl::BACK,
            front_face: gl::CCW,
            depth_func: gl::LESS,
            depth_mask: true,
            depth_range: [0.0, 1.0],
            stencil_front: StencilFace::default(),
            stencil_back: StencilFace::default(),
            polygon_offset: [0.0, 0.0],
            line_width: 1.0,
            sample_coverage_value: 1.0,
            sample_coverage_invert: false,
            viewport: r,
            scissor: r,
            pack_alignment: 4,
            unpack_alignment: 4,
            pack: [0; 3],
            unpack: [0; 5],
            generate_mipmap_hint: gl::DONT_CARE,
            derivative_hint: gl::DONT_CARE,
        }
    }

    pub fn cap_mut(&mut self, cap: u32, es3: bool) -> Option<&mut bool> {
        Some(match cap {
            gl::BLEND => &mut self.blend,
            gl::CULL_FACE => &mut self.cull_face,
            gl::DEPTH_TEST => &mut self.depth_test,
            gl::DITHER => &mut self.dither,
            gl::POLYGON_OFFSET_FILL => &mut self.polygon_offset_fill,
            gl::SAMPLE_ALPHA_TO_COVERAGE => &mut self.sample_alpha_to_coverage,
            gl::SAMPLE_COVERAGE => &mut self.sample_coverage,
            gl::SCISSOR_TEST => &mut self.scissor_test,
            gl::STENCIL_TEST => &mut self.stencil_test,
            gl::PRIMITIVE_RESTART_FIXED_INDEX if es3 => &mut self.primitive_restart_fixed_index,
            gl::RASTERIZER_DISCARD if es3 => &mut self.rasterizer_discard,
            _ => return None,
        })
    }
}

pub(crate) fn is_blend_equation(mode: u32, es3: bool) -> bool {
    match mode {
        gl::FUNC_ADD | gl::FUNC_SUBTRACT | gl::FUNC_REVERSE_SUBTRACT => true,
        gl::MIN | gl::MAX => es3,
        _ => false,
    }
}

pub(crate) fn is_src1_factor(f: u32) -> bool {
    matches!(
        f,
        gl::SRC1_COLOR_EXT | gl::ONE_MINUS_SRC1_COLOR_EXT | gl::SRC1_ALPHA_EXT | gl::ONE_MINUS_SRC1_ALPHA_EXT
    )
}

pub(crate) fn is_blend_factor(f: u32, dual_source: bool) -> bool {
    (dual_source && is_src1_factor(f))
        || matches!(
        f,
        gl::ZERO
            | gl::ONE
            | gl::SRC_COLOR
            | gl::ONE_MINUS_SRC_COLOR
            | gl::DST_COLOR
            | gl::ONE_MINUS_DST_COLOR
            | gl::SRC_ALPHA
            | gl::ONE_MINUS_SRC_ALPHA
            | gl::DST_ALPHA
            | gl::ONE_MINUS_DST_ALPHA
            | gl::CONSTANT_COLOR
            | gl::ONE_MINUS_CONSTANT_COLOR
            | gl::CONSTANT_ALPHA
            | gl::ONE_MINUS_CONSTANT_ALPHA
            | gl::SRC_ALPHA_SATURATE
    )
}

pub(crate) fn is_compare_func(f: u32) -> bool {
    (gl::NEVER..=gl::ALWAYS).contains(&f)
}

fn is_stencil_op(op: u32) -> bool {
    matches!(
        op,
        gl::KEEP | gl::ZERO | gl::REPLACE | gl::INCR | gl::DECR | gl::INVERT | gl::INCR_WRAP | gl::DECR_WRAP
    )
}

fn clamp01(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

impl Context {
    fn stencil_faces(&mut self, face: u32) -> Option<(bool, bool)> {
        match face {
            gl::FRONT => Some((true, false)),
            gl::BACK => Some((false, true)),
            gl::FRONT_AND_BACK => Some((true, true)),
            _ => {
                self.record_error(GlError::InvalidEnum);
                None
            }
        }
    }

    fn update_stencil(&mut self, face: u32, f: impl Fn(&mut crate::state::StencilFace)) {
        if let Some((front, back)) = self.stencil_faces(face) {
            if front {
                f(&mut self.state.stencil_front);
            }
            if back {
                f(&mut self.state.stencil_back);
            }
        }
    }

    pub fn enable(&mut self, cap: u32) {
        match self.state.cap_mut(cap, self.es3) {
            Some(v) => *v = true,
            None => self.record_error(GlError::InvalidEnum),
        }
    }

    pub fn disable(&mut self, cap: u32) {
        match self.state.cap_mut(cap, self.es3) {
            Some(v) => *v = false,
            None => self.record_error(GlError::InvalidEnum),
        }
    }

    pub fn is_enabled(&mut self, cap: u32) -> bool {
        match self.state.cap_mut(cap, self.es3) {
            Some(v) => *v,
            None => {
                self.record_error(GlError::InvalidEnum);
                false
            }
        }
    }

    pub fn blend_color(&mut self, red: f32, green: f32, blue: f32, alpha: f32) {
        self.state.blend_color = [clamp01(red), clamp01(green), clamp01(blue), clamp01(alpha)];
    }

    pub fn blend_equation(&mut self, mode: u32) {
        self.blend_equation_separate(mode, mode)
    }

    pub fn blend_equation_separate(&mut self, mode_rgb: u32, mode_alpha: u32) {
        if !is_blend_equation(mode_rgb, self.es3) || !is_blend_equation(mode_alpha, self.es3) {
            return self.record_error(GlError::InvalidEnum);
        }
        self.state.blend_eq_rgb = mode_rgb;
        self.state.blend_eq_alpha = mode_alpha;
    }

    pub fn blend_func(&mut self, sfactor: u32, dfactor: u32) {
        self.blend_func_separate(sfactor, dfactor, sfactor, dfactor)
    }

    pub fn blend_func_separate(&mut self, src_rgb: u32, dst_rgb: u32, src_alpha: u32, dst_alpha: u32) {
        if ![src_rgb, dst_rgb, src_alpha, dst_alpha]
            .iter()
            .all(|f| is_blend_factor(*f, self.caps.dual_source_blending))
        {
            return self.record_error(GlError::InvalidEnum);
        }
        let s = &mut self.state;
        s.blend_src_rgb = src_rgb;
        s.blend_dst_rgb = dst_rgb;
        s.blend_src_alpha = src_alpha;
        s.blend_dst_alpha = dst_alpha;
    }

    pub fn clear_color(&mut self, red: f32, green: f32, blue: f32, alpha: f32) {
        self.state.clear_color = [clamp01(red), clamp01(green), clamp01(blue), clamp01(alpha)];
    }

    pub fn clear_depthf(&mut self, depth: f32) {
        self.state.clear_depth = clamp01(depth);
    }

    pub fn clear_stencil(&mut self, s: i32) {
        self.state.clear_stencil = s;
    }

    pub fn color_mask(&mut self, red: bool, green: bool, blue: bool, alpha: bool) {
        self.state.color_mask = [red, green, blue, alpha];
    }

    pub fn cull_face(&mut self, mode: u32) {
        match mode {
            gl::FRONT | gl::BACK | gl::FRONT_AND_BACK => self.state.cull_mode = mode,
            _ => self.record_error(GlError::InvalidEnum),
        }
    }

    pub fn front_face(&mut self, mode: u32) {
        match mode {
            gl::CW | gl::CCW => self.state.front_face = mode,
            _ => self.record_error(GlError::InvalidEnum),
        }
    }

    pub fn depth_func(&mut self, func: u32) {
        if !is_compare_func(func) {
            return self.record_error(GlError::InvalidEnum);
        }
        self.state.depth_func = func;
    }

    pub fn depth_mask(&mut self, flag: bool) {
        self.state.depth_mask = flag;
    }

    pub fn depth_rangef(&mut self, n: f32, f: f32) {
        self.state.depth_range = [clamp01(n), clamp01(f)];
    }

    pub fn hint(&mut self, target: u32, mode: u32) {
        if !matches!(mode, gl::DONT_CARE | gl::FASTEST | gl::NICEST) {
            return self.record_error(GlError::InvalidEnum);
        }
        match target {
            gl::GENERATE_MIPMAP_HINT => self.state.generate_mipmap_hint = mode,
            gl::FRAGMENT_SHADER_DERIVATIVE_HINT if self.es3 => self.state.derivative_hint = mode,
            _ => self.record_error(GlError::InvalidEnum),
        }
    }

    pub fn line_width(&mut self, width: f32) {
        if width <= 0.0 || width.is_nan() {
            return self.record_error(GlError::InvalidValue);
        }
        self.state.line_width = width;
    }

    pub fn pixel_storei(&mut self, pname: u32, param: i32) {
        let es3 = self.es3;
        let s = &mut self.state;
        let slot = match pname {
            gl::PACK_ALIGNMENT => &mut s.pack_alignment,
            gl::UNPACK_ALIGNMENT => &mut s.unpack_alignment,
            gl::PACK_ROW_LENGTH if es3 => &mut s.pack[0],
            gl::PACK_SKIP_ROWS if es3 => &mut s.pack[1],
            gl::PACK_SKIP_PIXELS if es3 => &mut s.pack[2],
            gl::UNPACK_ROW_LENGTH if es3 => &mut s.unpack[0],
            gl::UNPACK_SKIP_ROWS if es3 => &mut s.unpack[1],
            gl::UNPACK_SKIP_PIXELS if es3 => &mut s.unpack[2],
            gl::UNPACK_IMAGE_HEIGHT if es3 => &mut s.unpack[3],
            gl::UNPACK_SKIP_IMAGES if es3 => &mut s.unpack[4],
            _ => return self.record_error(GlError::InvalidEnum),
        };
        if !matches!(pname, gl::PACK_ALIGNMENT | gl::UNPACK_ALIGNMENT) {
            if param < 0 {
                return self.record_error(GlError::InvalidValue);
            }
            *slot = param;
            return;
        }
        if !matches!(param, 1 | 2 | 4 | 8) {
            return self.record_error(GlError::InvalidValue);
        }
        *slot = param;
    }

    pub fn polygon_offset(&mut self, factor: f32, units: f32) {
        self.state.polygon_offset = [factor, units];
    }

    pub fn sample_coverage(&mut self, value: f32, invert: bool) {
        self.state.sample_coverage_value = clamp01(value);
        self.state.sample_coverage_invert = invert;
    }

    pub fn scissor(&mut self, x: i32, y: i32, width: i32, height: i32) {
        if width < 0 || height < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        self.state.scissor = Rect {
            x,
            y,
            width,
            height,
        };
    }

    pub fn viewport(&mut self, x: i32, y: i32, width: i32, height: i32) {
        if width < 0 || height < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        let max = self.caps.max_viewport_dim as i32;
        self.state.viewport = Rect {
            x,
            y,
            width: width.min(max),
            height: height.min(max),
        };
    }

    pub fn stencil_func(&mut self, func: u32, reference: i32, mask: u32) {
        self.stencil_func_separate(gl::FRONT_AND_BACK, func, reference, mask)
    }

    pub fn stencil_func_separate(&mut self, face: u32, func: u32, reference: i32, mask: u32) {
        if !is_compare_func(func) {
            return self.record_error(GlError::InvalidEnum);
        }
        self.update_stencil(face, |s| {
            s.func = func;
            s.reference = reference;
            s.value_mask = mask;
        })
    }

    pub fn stencil_mask(&mut self, mask: u32) {
        self.stencil_mask_separate(gl::FRONT_AND_BACK, mask)
    }

    pub fn stencil_mask_separate(&mut self, face: u32, mask: u32) {
        self.update_stencil(face, |s| s.write_mask = mask)
    }

    pub fn stencil_op(&mut self, fail: u32, zfail: u32, zpass: u32) {
        self.stencil_op_separate(gl::FRONT_AND_BACK, fail, zfail, zpass)
    }

    pub fn stencil_op_separate(&mut self, face: u32, sfail: u32, dpfail: u32, dppass: u32) {
        if !is_stencil_op(sfail) || !is_stencil_op(dpfail) || !is_stencil_op(dppass) {
            return self.record_error(GlError::InvalidEnum);
        }
        self.update_stencil(face, |s| {
            s.fail = sfail;
            s.zfail = dpfail;
            s.zpass = dppass;
        })
    }
}
