//! Minimal EGL 1.4: one display, pbuffer surfaces, ES 2.0/3.0 contexts, plus
//! `EGL_KHR_create_context`, `EGL_KHR_surfaceless_context` and
//! `EGL_KHR_(client_)get_all_proc_addresses`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::sync::{Arc, Mutex, MutexGuard};

use gl_wgpu_core::{AdapterOptions, ApiVersion, Context, FramebufferConfig};

use crate::current::{Binding, ContextEntry, GlState, THREAD};
use crate::gles2::{put, slice_mut};
use crate::types::*;

pub const FALSE: EGLBoolean = 0;
pub const TRUE: EGLBoolean = 1;
pub const DONT_CARE: EGLint = -1;

pub const SUCCESS: EGLint = 0x3000;
pub const NOT_INITIALIZED: EGLint = 0x3001;
pub const BAD_ACCESS: EGLint = 0x3002;
pub const BAD_ALLOC: EGLint = 0x3003;
pub const BAD_ATTRIBUTE: EGLint = 0x3004;
pub const BAD_CONFIG: EGLint = 0x3005;
pub const BAD_CONTEXT: EGLint = 0x3006;
pub const BAD_DISPLAY: EGLint = 0x3008;
pub const BAD_MATCH: EGLint = 0x3009;
pub const BAD_NATIVE_PIXMAP: EGLint = 0x300A;
pub const BAD_NATIVE_WINDOW: EGLint = 0x300B;
pub const BAD_PARAMETER: EGLint = 0x300C;
pub const BAD_SURFACE: EGLint = 0x300D;

pub const BUFFER_SIZE: EGLint = 0x3020;
pub const ALPHA_SIZE: EGLint = 0x3021;
pub const BLUE_SIZE: EGLint = 0x3022;
pub const GREEN_SIZE: EGLint = 0x3023;
pub const RED_SIZE: EGLint = 0x3024;
pub const DEPTH_SIZE: EGLint = 0x3025;
pub const STENCIL_SIZE: EGLint = 0x3026;
pub const CONFIG_CAVEAT: EGLint = 0x3027;
pub const CONFIG_ID: EGLint = 0x3028;
pub const LEVEL: EGLint = 0x3029;
pub const MAX_PBUFFER_HEIGHT: EGLint = 0x302A;
pub const MAX_PBUFFER_PIXELS: EGLint = 0x302B;
pub const MAX_PBUFFER_WIDTH: EGLint = 0x302C;
pub const NATIVE_RENDERABLE: EGLint = 0x302D;
pub const NATIVE_VISUAL_ID: EGLint = 0x302E;
pub const NATIVE_VISUAL_TYPE: EGLint = 0x302F;
pub const SAMPLES: EGLint = 0x3031;
pub const SAMPLE_BUFFERS: EGLint = 0x3032;
pub const SURFACE_TYPE: EGLint = 0x3033;
pub const TRANSPARENT_TYPE: EGLint = 0x3034;
pub const TRANSPARENT_BLUE_VALUE: EGLint = 0x3035;
pub const TRANSPARENT_GREEN_VALUE: EGLint = 0x3036;
pub const TRANSPARENT_RED_VALUE: EGLint = 0x3037;
pub const NONE: EGLint = 0x3038;
pub const BIND_TO_TEXTURE_RGB: EGLint = 0x3039;
pub const BIND_TO_TEXTURE_RGBA: EGLint = 0x303A;
pub const MIN_SWAP_INTERVAL: EGLint = 0x303B;
pub const MAX_SWAP_INTERVAL: EGLint = 0x303C;
pub const LUMINANCE_SIZE: EGLint = 0x303D;
pub const ALPHA_MASK_SIZE: EGLint = 0x303E;
pub const COLOR_BUFFER_TYPE: EGLint = 0x303F;
pub const RENDERABLE_TYPE: EGLint = 0x3040;
pub const MATCH_NATIVE_PIXMAP: EGLint = 0x3041;
pub const CONFORMANT: EGLint = 0x3042;
pub const RGB_BUFFER: EGLint = 0x308E;

pub const PBUFFER_BIT: EGLint = 0x0001;
pub const OPENGL_ES2_BIT: EGLint = 0x0004;
pub const OPENGL_ES3_BIT: EGLint = 0x0040;

pub const VENDOR: EGLint = 0x3053;
pub const VERSION: EGLint = 0x3054;
pub const EXTENSIONS: EGLint = 0x3055;
pub const CLIENT_APIS: EGLint = 0x308D;

pub const HEIGHT: EGLint = 0x3056;
pub const WIDTH: EGLint = 0x3057;
pub const LARGEST_PBUFFER: EGLint = 0x3058;
pub const NO_TEXTURE: EGLint = 0x305C;
pub const TEXTURE_FORMAT: EGLint = 0x3080;
pub const TEXTURE_TARGET: EGLint = 0x3081;
pub const MIPMAP_TEXTURE: EGLint = 0x3082;
pub const MIPMAP_LEVEL: EGLint = 0x3083;
pub const BACK_BUFFER: EGLint = 0x3084;
pub const RENDER_BUFFER: EGLint = 0x3086;
pub const VG_COLORSPACE: EGLint = 0x3087;
pub const VG_ALPHA_FORMAT: EGLint = 0x3088;
pub const HORIZONTAL_RESOLUTION: EGLint = 0x3090;
pub const VERTICAL_RESOLUTION: EGLint = 0x3091;
pub const PIXEL_ASPECT_RATIO: EGLint = 0x3092;
pub const SWAP_BEHAVIOR: EGLint = 0x3093;
pub const BUFFER_DESTROYED: EGLint = 0x3095;
pub const MULTISAMPLE_RESOLVE: EGLint = 0x3099;
pub const MULTISAMPLE_RESOLVE_DEFAULT: EGLint = 0x309A;
pub const VG_COLORSPACE_SRGB: EGLint = 0x3089;
pub const VG_ALPHA_FORMAT_NONPRE: EGLint = 0x308B;
pub const UNKNOWN: EGLint = -1;

pub const CONTEXT_CLIENT_TYPE: EGLint = 0x3097;
pub const CONTEXT_MAJOR_VERSION: EGLint = 0x3098;
pub const CONTEXT_MINOR_VERSION: EGLint = 0x30FB;
pub const CONTEXT_FLAGS_KHR: EGLint = 0x30FC;
pub const CONTEXT_OPENGL_PROFILE_MASK: EGLint = 0x30FD;
pub const CONTEXT_OPENGL_DEBUG_BIT_KHR: EGLint = 0x1;

pub const OPENGL_ES_API: EGLenum = 0x30A0;
pub const CORE_NATIVE_ENGINE: EGLint = 0x305B;
pub const DRAW: EGLint = 0x3059;

const CLIENT_EXTENSIONS: &CStr = c"EGL_EXT_client_extensions EGL_KHR_client_get_all_proc_addresses";
const DISPLAY_EXTENSIONS: &CStr =
    c"EGL_KHR_create_context EGL_KHR_get_all_proc_addresses EGL_KHR_surfaceless_context";

const DISPLAY: usize = 1;
const MAX_PBUFFER_SIZE: EGLint = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub id: EGLint,
    pub red: EGLint,
    pub green: EGLint,
    pub blue: EGLint,
    pub alpha: EGLint,
    pub depth: EGLint,
    pub stencil: EGLint,
    /// 0 or 4.
    pub samples: EGLint,
}

impl Config {
    /// The colour, depth and stencil combinations `gl-wgpu-core` accepts for
    /// framebuffer 0.
    pub fn all() -> Vec<Config> {
        let mut out = Vec::new();
        for samples in [0, 4] {
            for alpha in [8, 0] {
                for depth in [24, 16, 0] {
                    for stencil in [8, 0] {
                        out.push(Config {
                            id: out.len() as EGLint + 1,
                            red: 8,
                            green: 8,
                            blue: 8,
                            alpha,
                            depth,
                            stencil,
                            samples,
                        });
                    }
                }
            }
        }
        out
    }

    pub fn get(&self, attribute: EGLint) -> Option<EGLint> {
        let es = OPENGL_ES2_BIT | OPENGL_ES3_BIT;
        Some(match attribute {
            BUFFER_SIZE => self.red + self.green + self.blue + self.alpha,
            RED_SIZE => self.red,
            GREEN_SIZE => self.green,
            BLUE_SIZE => self.blue,
            ALPHA_SIZE => self.alpha,
            DEPTH_SIZE => self.depth,
            STENCIL_SIZE => self.stencil,
            CONFIG_ID => self.id,
            CONFIG_CAVEAT => NONE,
            LEVEL => 0,
            MAX_PBUFFER_WIDTH | MAX_PBUFFER_HEIGHT => MAX_PBUFFER_SIZE,
            MAX_PBUFFER_PIXELS => MAX_PBUFFER_SIZE * MAX_PBUFFER_SIZE,
            NATIVE_RENDERABLE => FALSE as EGLint,
            NATIVE_VISUAL_ID => 0,
            NATIVE_VISUAL_TYPE => NONE,
            SAMPLES => self.samples,
            SAMPLE_BUFFERS => (self.samples > 0) as EGLint,
            SURFACE_TYPE => PBUFFER_BIT,
            TRANSPARENT_TYPE => NONE,
            TRANSPARENT_RED_VALUE | TRANSPARENT_GREEN_VALUE | TRANSPARENT_BLUE_VALUE => 0,
            BIND_TO_TEXTURE_RGB | BIND_TO_TEXTURE_RGBA => FALSE as EGLint,
            MIN_SWAP_INTERVAL | MAX_SWAP_INTERVAL => 0,
            LUMINANCE_SIZE | ALPHA_MASK_SIZE => 0,
            COLOR_BUFFER_TYPE => RGB_BUFFER,
            RENDERABLE_TYPE | CONFORMANT => es,
            _ => return None,
        })
    }

    fn framebuffer(&self, width: u32, height: u32) -> FramebufferConfig {
        FramebufferConfig {
            width,
            height,
            red_bits: self.red as u8,
            green_bits: self.green as u8,
            blue_bits: self.blue as u8,
            alpha_bits: self.alpha as u8,
            depth_bits: self.depth as u8,
            stencil_bits: self.stencil as u8,
            samples: self.samples as u8,
        }
    }
}

enum Match {
    AtLeast,
    Exact,
    Mask,
    Ignore,
}

/// `(attribute, default, criterion)` from the EGL 1.4 `eglChooseConfig` table.
const CHOOSE_ATTRIBUTES: &[(EGLint, EGLint, Match)] = &[
    (BUFFER_SIZE, 0, Match::AtLeast),
    (RED_SIZE, 0, Match::AtLeast),
    (GREEN_SIZE, 0, Match::AtLeast),
    (BLUE_SIZE, 0, Match::AtLeast),
    (LUMINANCE_SIZE, 0, Match::AtLeast),
    (ALPHA_SIZE, 0, Match::AtLeast),
    (ALPHA_MASK_SIZE, 0, Match::AtLeast),
    (BIND_TO_TEXTURE_RGB, DONT_CARE, Match::Exact),
    (BIND_TO_TEXTURE_RGBA, DONT_CARE, Match::Exact),
    (COLOR_BUFFER_TYPE, RGB_BUFFER, Match::Exact),
    (CONFIG_CAVEAT, DONT_CARE, Match::Exact),
    (CONFIG_ID, DONT_CARE, Match::Exact),
    (CONFORMANT, 0, Match::Mask),
    (DEPTH_SIZE, 0, Match::AtLeast),
    (LEVEL, 0, Match::Exact),
    (MATCH_NATIVE_PIXMAP, NONE, Match::Ignore),
    (MAX_PBUFFER_WIDTH, DONT_CARE, Match::Ignore),
    (MAX_PBUFFER_HEIGHT, DONT_CARE, Match::Ignore),
    (MAX_PBUFFER_PIXELS, DONT_CARE, Match::Ignore),
    (MAX_SWAP_INTERVAL, DONT_CARE, Match::Exact),
    (MIN_SWAP_INTERVAL, DONT_CARE, Match::Exact),
    (NATIVE_RENDERABLE, DONT_CARE, Match::Exact),
    (NATIVE_VISUAL_ID, DONT_CARE, Match::Ignore),
    (NATIVE_VISUAL_TYPE, DONT_CARE, Match::Exact),
    (RENDERABLE_TYPE, 0x1, Match::Mask),
    (SAMPLE_BUFFERS, 0, Match::AtLeast),
    (SAMPLES, 0, Match::AtLeast),
    (STENCIL_SIZE, 0, Match::AtLeast),
    (SURFACE_TYPE, 0x4, Match::Mask),
    (TRANSPARENT_TYPE, NONE, Match::Exact),
    (TRANSPARENT_RED_VALUE, DONT_CARE, Match::Exact),
    (TRANSPARENT_GREEN_VALUE, DONT_CARE, Match::Exact),
    (TRANSPARENT_BLUE_VALUE, DONT_CARE, Match::Exact),
];

/// Configs matching `requested` (attribute/value pairs), sorted as
/// `eglChooseConfig` requires, or the EGL error for a bad attribute.
pub fn choose(configs: &[Config], requested: &[(EGLint, EGLint)]) -> Result<Vec<Config>, EGLint> {
    let mut wanted: HashMap<EGLint, EGLint> =
        CHOOSE_ATTRIBUTES.iter().map(|(a, d, _)| (*a, *d)).collect();
    for &(a, v) in requested {
        if !wanted.contains_key(&a) {
            return Err(BAD_ATTRIBUTE);
        }
        wanted.insert(a, v);
    }
    let by_id = wanted[&CONFIG_ID] != DONT_CARE;
    let mut out: Vec<Config> = configs
        .iter()
        .filter(|c| {
            if by_id {
                return c.id == wanted[&CONFIG_ID];
            }
            CHOOSE_ATTRIBUTES.iter().all(|(a, _, rule)| {
                let w = wanted[a];
                if w == DONT_CARE {
                    return true;
                }
                let have = c.get(*a).unwrap_or(0);
                match rule {
                    Match::AtLeast => have >= w,
                    Match::Exact => have == w,
                    Match::Mask => have & w == w,
                    Match::Ignore => true,
                }
            })
        })
        .copied()
        .collect();
    let requested_bits = |c: &Config| -> EGLint {
        [(RED_SIZE, c.red), (GREEN_SIZE, c.green), (BLUE_SIZE, c.blue), (ALPHA_SIZE, c.alpha)]
            .iter()
            .filter(|(a, _)| {
                let w = wanted[a];
                w != 0 && w != DONT_CARE
            })
            .map(|(_, v)| *v)
            .sum()
    };
    out.sort_by_key(|c| {
        (
            -requested_bits(c),
            c.get(BUFFER_SIZE).unwrap(),
            c.samples > 0,
            c.samples,
            c.depth,
            c.stencil,
            c.id,
        )
    });
    Ok(out)
}

struct Surface {
    config: Config,
    width: EGLint,
    height: EGLint,
}

struct Display {
    initialized: bool,
    configs: Vec<Config>,
    contexts: HashMap<usize, Arc<ContextEntry>>,
    surfaces: HashMap<usize, Surface>,
    next_handle: usize,
}

static STATE: Mutex<Option<Display>> = Mutex::new(None);

fn display() -> MutexGuard<'static, Option<Display>> {
    let mut d = STATE.lock().unwrap_or_else(|e| e.into_inner());
    d.get_or_insert_with(|| Display {
        initialized: false,
        configs: Config::all(),
        contexts: HashMap::new(),
        surfaces: HashMap::new(),
        next_handle: 0x1000,
    });
    d
}

fn set_error(e: EGLint) {
    THREAD.with(|t| t.borrow_mut().error = e);
}

fn fail<T>(e: EGLint, value: T) -> T {
    set_error(e);
    value
}

fn ok<T>(value: T) -> T {
    set_error(SUCCESS);
    value
}

/// Checks the display handle and that it is initialised; runs `f` on it.
fn with_display<T>(dpy: EGLDisplay, failure: T, f: impl FnOnce(&mut Display) -> T) -> T {
    if dpy as usize != DISPLAY {
        return fail(BAD_DISPLAY, failure);
    }
    let mut guard = display();
    let d = guard.as_mut().unwrap();
    if !d.initialized {
        return fail(NOT_INITIALIZED, failure);
    }
    f(d)
}

unsafe fn attribs(list: *const EGLint) -> Vec<(EGLint, EGLint)> {
    let mut out = Vec::new();
    if list.is_null() {
        return out;
    }
    let mut p = list;
    while *p != NONE {
        out.push((*p, *p.add(1)));
        p = p.add(2);
    }
    out
}

fn config_of(d: &Display, config: EGLConfig) -> Option<Config> {
    let id = config as usize;
    d.configs.iter().find(|c| c.id as usize == id).copied()
}

#[no_mangle]
pub unsafe extern "C" fn eglGetError() -> EGLint {
    THREAD.with(|t| std::mem::replace(&mut t.borrow_mut().error, SUCCESS))
}

#[no_mangle]
pub unsafe extern "C" fn eglGetDisplay(_native: EGLNativeDisplayType) -> EGLDisplay {
    ok(DISPLAY as EGLDisplay)
}

#[no_mangle]
pub unsafe extern "C" fn eglInitialize(dpy: EGLDisplay, major: *mut EGLint, minor: *mut EGLint) -> EGLBoolean {
    if dpy as usize != DISPLAY {
        return fail(BAD_DISPLAY, FALSE);
    }
    display().as_mut().unwrap().initialized = true;
    put(major, 1);
    put(minor, 4);
    ok(TRUE)
}

#[no_mangle]
pub unsafe extern "C" fn eglTerminate(dpy: EGLDisplay) -> EGLBoolean {
    if dpy as usize != DISPLAY {
        return fail(BAD_DISPLAY, FALSE);
    }
    let mut guard = display();
    let d = guard.as_mut().unwrap();
    d.initialized = false;
    d.contexts.clear();
    d.surfaces.clear();
    ok(TRUE)
}

#[no_mangle]
pub unsafe extern "C" fn eglQueryString(dpy: EGLDisplay, name: EGLint) -> *const c_char {
    if dpy.is_null() {
        return match name {
            EXTENSIONS => ok(CLIENT_EXTENSIONS.as_ptr()),
            _ => fail(BAD_DISPLAY, std::ptr::null()),
        };
    }
    with_display(dpy, std::ptr::null(), |_| match name {
        VENDOR => ok(c"gl-wgpu".as_ptr()),
        VERSION => ok(c"1.4 gl-wgpu".as_ptr()),
        EXTENSIONS => ok(DISPLAY_EXTENSIONS.as_ptr()),
        CLIENT_APIS => ok(c"OpenGL_ES".as_ptr()),
        _ => fail(BAD_PARAMETER, std::ptr::null()),
    })
}

#[no_mangle]
pub unsafe extern "C" fn eglGetConfigs(dpy: EGLDisplay, configs: *mut EGLConfig, size: EGLint,
    num: *mut EGLint) -> EGLBoolean {
    with_display(dpy, FALSE, |d| {
        if num.is_null() {
            return fail(BAD_PARAMETER, FALSE);
        }
        let all: Vec<EGLConfig> = d.configs.iter().map(|c| c.id as usize as EGLConfig).collect();
        write_configs(&all, configs, size, num);
        ok(TRUE)
    })
}

unsafe fn write_configs(list: &[EGLConfig], configs: *mut EGLConfig, size: EGLint, num: *mut EGLint) {
    if configs.is_null() {
        *num = list.len() as EGLint;
        return;
    }
    let n = list.len().min(size.max(0) as usize);
    slice_mut(configs, n).copy_from_slice(&list[..n]);
    *num = n as EGLint;
}

#[no_mangle]
pub unsafe extern "C" fn eglChooseConfig(dpy: EGLDisplay, attrib_list: *const EGLint, configs: *mut EGLConfig,
    size: EGLint, num: *mut EGLint) -> EGLBoolean {
    with_display(dpy, FALSE, |d| {
        if num.is_null() {
            return fail(BAD_PARAMETER, FALSE);
        }
        match choose(&d.configs, &attribs(attrib_list)) {
            Ok(list) => {
                let handles: Vec<EGLConfig> = list.iter().map(|c| c.id as usize as EGLConfig).collect();
                write_configs(&handles, configs, size, num);
                ok(TRUE)
            }
            Err(e) => fail(e, FALSE),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn eglGetConfigAttrib(dpy: EGLDisplay, config: EGLConfig, attribute: EGLint,
    value: *mut EGLint) -> EGLBoolean {
    with_display(dpy, FALSE, |d| {
        let Some(c) = config_of(d, config) else {
            return fail(BAD_CONFIG, FALSE);
        };
        match c.get(attribute) {
            Some(v) => {
                put(value, v);
                ok(TRUE)
            }
            None => fail(BAD_ATTRIBUTE, FALSE),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn eglCreatePbufferSurface(dpy: EGLDisplay, config: EGLConfig,
    attrib_list: *const EGLint) -> EGLSurface {
    let none = std::ptr::null_mut();
    with_display(dpy, none, |d| {
        let Some(c) = config_of(d, config) else {
            return fail(BAD_CONFIG, none);
        };
        let (mut width, mut height) = (0, 0);
        for (a, v) in attribs(attrib_list) {
            match a {
                WIDTH => width = v,
                HEIGHT => height = v,
                LARGEST_PBUFFER | MIPMAP_TEXTURE | VG_COLORSPACE | VG_ALPHA_FORMAT => {}
                TEXTURE_FORMAT | TEXTURE_TARGET if v == NO_TEXTURE => {}
                TEXTURE_FORMAT | TEXTURE_TARGET => return fail(BAD_MATCH, none),
                _ => return fail(BAD_ATTRIBUTE, none),
            }
        }
        if width < 0 || height < 0 {
            return fail(BAD_PARAMETER, none);
        }
        if width > MAX_PBUFFER_SIZE || height > MAX_PBUFFER_SIZE {
            return fail(BAD_ALLOC, none);
        }
        let handle = d.next_handle;
        d.next_handle += 1;
        d.surfaces.insert(handle, Surface { config: c, width, height });
        ok(handle as EGLSurface)
    })
}

#[no_mangle]
pub unsafe extern "C" fn eglCreateWindowSurface(dpy: EGLDisplay, _config: EGLConfig,
    _win: EGLNativeWindowType, _attrib_list: *const EGLint) -> EGLSurface {
    with_display(dpy, std::ptr::null_mut(), |_| fail(BAD_MATCH, std::ptr::null_mut()))
}

#[no_mangle]
pub unsafe extern "C" fn eglCreatePixmapSurface(dpy: EGLDisplay, _config: EGLConfig,
    _pixmap: EGLNativePixmapType, _attrib_list: *const EGLint) -> EGLSurface {
    with_display(dpy, std::ptr::null_mut(), |_| fail(BAD_MATCH, std::ptr::null_mut()))
}

#[no_mangle]
pub unsafe extern "C" fn eglCreatePbufferFromClientBuffer(dpy: EGLDisplay, _buftype: EGLenum,
    _buffer: EGLClientBuffer, _config: EGLConfig, _attrib_list: *const EGLint) -> EGLSurface {
    with_display(dpy, std::ptr::null_mut(), |_| fail(BAD_PARAMETER, std::ptr::null_mut()))
}

#[no_mangle]
pub unsafe extern "C" fn eglDestroySurface(dpy: EGLDisplay, surface: EGLSurface) -> EGLBoolean {
    with_display(dpy, FALSE, |d| match d.surfaces.remove(&(surface as usize)) {
        Some(_) => ok(TRUE),
        None => fail(BAD_SURFACE, FALSE),
    })
}

#[no_mangle]
pub unsafe extern "C" fn eglQuerySurface(dpy: EGLDisplay, surface: EGLSurface, attribute: EGLint,
    value: *mut EGLint) -> EGLBoolean {
    with_display(dpy, FALSE, |d| {
        let Some(s) = d.surfaces.get(&(surface as usize)) else {
            return fail(BAD_SURFACE, FALSE);
        };
        let v = match attribute {
            WIDTH => s.width,
            HEIGHT => s.height,
            CONFIG_ID => s.config.id,
            LARGEST_PBUFFER | MIPMAP_TEXTURE | MIPMAP_LEVEL => 0,
            TEXTURE_FORMAT | TEXTURE_TARGET => NO_TEXTURE,
            RENDER_BUFFER => BACK_BUFFER,
            SWAP_BEHAVIOR => BUFFER_DESTROYED,
            MULTISAMPLE_RESOLVE => MULTISAMPLE_RESOLVE_DEFAULT,
            VG_COLORSPACE => VG_COLORSPACE_SRGB,
            VG_ALPHA_FORMAT => VG_ALPHA_FORMAT_NONPRE,
            HORIZONTAL_RESOLUTION | VERTICAL_RESOLUTION | PIXEL_ASPECT_RATIO => UNKNOWN,
            _ => return fail(BAD_ATTRIBUTE, FALSE),
        };
        put(value, v);
        ok(TRUE)
    })
}

#[no_mangle]
pub unsafe extern "C" fn eglSurfaceAttrib(dpy: EGLDisplay, surface: EGLSurface, attribute: EGLint,
    value: EGLint) -> EGLBoolean {
    with_display(dpy, FALSE, |d| {
        if !d.surfaces.contains_key(&(surface as usize)) {
            return fail(BAD_SURFACE, FALSE);
        }
        match (attribute, value) {
            (SWAP_BEHAVIOR, BUFFER_DESTROYED) | (MIPMAP_LEVEL, _) => ok(TRUE),
            (SWAP_BEHAVIOR, _) | (MULTISAMPLE_RESOLVE, _) => fail(BAD_MATCH, FALSE),
            _ => fail(BAD_ATTRIBUTE, FALSE),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn eglBindTexImage(dpy: EGLDisplay, _surface: EGLSurface, _buffer: EGLint) -> EGLBoolean {
    with_display(dpy, FALSE, |_| fail(BAD_MATCH, FALSE))
}

#[no_mangle]
pub unsafe extern "C" fn eglReleaseTexImage(dpy: EGLDisplay, _surface: EGLSurface, _buffer: EGLint) -> EGLBoolean {
    with_display(dpy, FALSE, |_| fail(BAD_MATCH, FALSE))
}

#[no_mangle]
pub unsafe extern "C" fn eglSwapInterval(dpy: EGLDisplay, _interval: EGLint) -> EGLBoolean {
    with_display(dpy, FALSE, |_| ok(TRUE))
}

#[no_mangle]
pub unsafe extern "C" fn eglBindAPI(api: EGLenum) -> EGLBoolean {
    if api != OPENGL_ES_API {
        return fail(BAD_PARAMETER, FALSE);
    }
    THREAD.with(|t| t.borrow_mut().api = api);
    ok(TRUE)
}

#[no_mangle]
pub unsafe extern "C" fn eglQueryAPI() -> EGLenum {
    THREAD.with(|t| t.borrow().api)
}

fn adapter_options() -> AdapterOptions {
    AdapterOptions::from_env()
}

#[no_mangle]
pub unsafe extern "C" fn eglCreateContext(dpy: EGLDisplay, config: EGLConfig, share: EGLContext,
    attrib_list: *const EGLint) -> EGLContext {
    let none = std::ptr::null_mut();
    with_display(dpy, none, |d| {
        let Some(c) = config_of(d, config) else {
            return fail(BAD_CONFIG, none);
        };
        if !share.is_null() {
            if !d.contexts.contains_key(&(share as usize)) {
                return fail(BAD_CONTEXT, none);
            }
            return fail(BAD_MATCH, none);
        }
        let (mut major, mut minor) = (1, 0);
        for (a, v) in attribs(attrib_list) {
            match a {
                CONTEXT_MAJOR_VERSION => major = v,
                CONTEXT_MINOR_VERSION => minor = v,
                CONTEXT_FLAGS_KHR if v & !CONTEXT_OPENGL_DEBUG_BIT_KHR == 0 => {}
                CONTEXT_OPENGL_PROFILE_MASK => {}
                _ => return fail(BAD_ATTRIBUTE, none),
            }
        }
        let (bit, version) = match (major, minor) {
            (2, 0) => (OPENGL_ES2_BIT, ApiVersion::Es2),
            (3, 0) => (OPENGL_ES3_BIT, ApiVersion::Es3),
            _ => return fail(BAD_MATCH, none),
        };
        if c.get(RENDERABLE_TYPE).unwrap() & bit == 0 {
            return fail(BAD_MATCH, none);
        }
        let gl = match Context::new_with_version(&adapter_options(), None, version) {
            Ok(gl) => gl,
            Err(e) => {
                eprintln!("gl-wgpu: eglCreateContext: {e}");
                return fail(BAD_ALLOC, none);
            }
        };
        let handle = d.next_handle;
        d.next_handle += 1;
        d.contexts.insert(
            handle,
            Arc::new(ContextEntry {
                handle,
                config: c.id as usize,
                major_version: major,
                state: Mutex::new(GlState::new(gl)),
                binding: Mutex::new(Binding::default()),
            }),
        );
        ok(handle as EGLContext)
    })
}

fn release_current() {
    THREAD.with(|t| {
        let mut t = t.borrow_mut();
        if let Some(entry) = t.context.take() {
            entry.binding.lock().unwrap().thread = None;
        }
        t.surface = 0;
    });
}

#[no_mangle]
pub unsafe extern "C" fn eglDestroyContext(dpy: EGLDisplay, ctx: EGLContext) -> EGLBoolean {
    with_display(dpy, FALSE, |d| match d.contexts.remove(&(ctx as usize)) {
        Some(entry) => {
            entry.binding.lock().unwrap().destroyed = true;
            ok(TRUE)
        }
        None => fail(BAD_CONTEXT, FALSE),
    })
}

#[no_mangle]
pub unsafe extern "C" fn eglMakeCurrent(dpy: EGLDisplay, draw: EGLSurface, read: EGLSurface,
    ctx: EGLContext) -> EGLBoolean {
    if dpy as usize != DISPLAY {
        return fail(BAD_DISPLAY, FALSE);
    }
    if ctx.is_null() {
        if !draw.is_null() || !read.is_null() {
            return fail(BAD_MATCH, FALSE);
        }
        release_current();
        return ok(TRUE);
    }
    let mut guard = display();
    let d = guard.as_mut().unwrap();
    if !d.initialized {
        return fail(NOT_INITIALIZED, FALSE);
    }
    let Some(entry) = d.contexts.get(&(ctx as usize)).cloned() else {
        return fail(BAD_CONTEXT, FALSE);
    };
    if draw != read {
        return fail(BAD_MATCH, FALSE);
    }
    let framebuffer = if draw.is_null() {
        None
    } else {
        let Some(s) = d.surfaces.get(&(draw as usize)) else {
            return fail(BAD_SURFACE, FALSE);
        };
        if s.config.id as usize != entry.config {
            return fail(BAD_MATCH, FALSE);
        }
        Some((s.config.framebuffer(s.width as u32, s.height as u32), s.width, s.height))
    };
    drop(guard);

    let this = std::thread::current().id();
    {
        let b = entry.binding.lock().unwrap();
        if b.thread.is_some_and(|t| t != this) {
            return fail(BAD_ACCESS, FALSE);
        }
    }
    let already = THREAD.with(|t| t.borrow().context.as_ref().is_some_and(|c| Arc::ptr_eq(c, &entry)));
    if !already {
        release_current();
    }
    let mut b = entry.binding.lock().unwrap();
    if b.surface != draw as usize {
        let mut state = entry.lock();
        if let Err(e) = state.gl.set_default_framebuffer(framebuffer.as_ref().map(|f| &f.0)) {
            eprintln!("gl-wgpu: eglMakeCurrent: {e}");
            return fail(BAD_MATCH, FALSE);
        }
        if let (Some((_, w, h)), false) = (&framebuffer, b.sized) {
            state.gl.viewport(0, 0, *w, *h);
            state.gl.scissor(0, 0, *w, *h);
            b.sized = true;
        }
        drop(state);
        b.surface = draw as usize;
    }
    b.thread = Some(this);
    drop(b);
    THREAD.with(|t| {
        let mut t = t.borrow_mut();
        t.context = Some(entry);
        t.surface = draw as usize;
    });
    ok(TRUE)
}

#[no_mangle]
pub unsafe extern "C" fn eglGetCurrentContext() -> EGLContext {
    THREAD.with(|t| t.borrow().context.as_ref().map_or(0, |c| c.handle)) as EGLContext
}

#[no_mangle]
pub unsafe extern "C" fn eglGetCurrentSurface(which: EGLint) -> EGLSurface {
    let _ = which;
    THREAD.with(|t| t.borrow().surface) as EGLSurface
}

#[no_mangle]
pub unsafe extern "C" fn eglGetCurrentDisplay() -> EGLDisplay {
    let current = THREAD.with(|t| t.borrow().context.is_some());
    (if current { DISPLAY } else { 0 }) as EGLDisplay
}

#[no_mangle]
pub unsafe extern "C" fn eglQueryContext(dpy: EGLDisplay, ctx: EGLContext, attribute: EGLint,
    value: *mut EGLint) -> EGLBoolean {
    with_display(dpy, FALSE, |d| {
        let Some(entry) = d.contexts.get(&(ctx as usize)) else {
            return fail(BAD_CONTEXT, FALSE);
        };
        let v = match attribute {
            CONFIG_ID => entry.config as EGLint,
            CONTEXT_CLIENT_TYPE => OPENGL_ES_API as EGLint,
            CONTEXT_MAJOR_VERSION => entry.major_version,
            RENDER_BUFFER => {
                if entry.binding.lock().unwrap().surface == 0 {
                    NONE
                } else {
                    BACK_BUFFER
                }
            }
            _ => return fail(BAD_ATTRIBUTE, FALSE),
        };
        put(value, v);
        ok(TRUE)
    })
}

#[no_mangle]
pub unsafe extern "C" fn eglWaitClient() -> EGLBoolean {
    crate::current::with_gl(|s| s.gl.finish());
    ok(TRUE)
}

#[no_mangle]
pub unsafe extern "C" fn eglWaitGL() -> EGLBoolean {
    eglWaitClient()
}

#[no_mangle]
pub unsafe extern "C" fn eglWaitNative(engine: EGLint) -> EGLBoolean {
    if engine != CORE_NATIVE_ENGINE {
        return fail(BAD_PARAMETER, FALSE);
    }
    ok(TRUE)
}

#[no_mangle]
pub unsafe extern "C" fn eglReleaseThread() -> EGLBoolean {
    release_current();
    ok(TRUE)
}

#[no_mangle]
pub unsafe extern "C" fn eglSwapBuffers(dpy: EGLDisplay, surface: EGLSurface) -> EGLBoolean {
    with_display(dpy, FALSE, |d| {
        if !d.surfaces.contains_key(&(surface as usize)) {
            return fail(BAD_SURFACE, FALSE);
        }
        ok(TRUE)
    })
}

#[no_mangle]
pub unsafe extern "C" fn eglCopyBuffers(dpy: EGLDisplay, surface: EGLSurface,
    _target: EGLNativePixmapType) -> EGLBoolean {
    with_display(dpy, FALSE, |d| {
        if !d.surfaces.contains_key(&(surface as usize)) {
            return fail(BAD_SURFACE, FALSE);
        }
        fail(BAD_NATIVE_PIXMAP, FALSE)
    })
}

#[no_mangle]
pub unsafe extern "C" fn eglGetProcAddress(name: *const c_char) -> *const c_void {
    if name.is_null() {
        return std::ptr::null();
    }
    let name = CStr::from_ptr(name).to_string_lossy();
    crate::get_proc_address(&name).unwrap_or(std::ptr::null())
}

macro_rules! egl_names {
    ($($name:ident),* $(,)?) => {
        pub(crate) const NAMES: &[&str] = &[$(stringify!($name)),*];

        pub(crate) fn lookup(name: &str) -> Option<*const c_void> {
            match name {
                $(stringify!($name) => Some($name as *const c_void),)*
                _ => None,
            }
        }
    };
}

egl_names!(
    eglBindAPI, eglBindTexImage, eglChooseConfig, eglCopyBuffers, eglCreateContext,
    eglCreatePbufferFromClientBuffer, eglCreatePbufferSurface, eglCreatePixmapSurface,
    eglCreateWindowSurface, eglDestroyContext, eglDestroySurface, eglGetConfigAttrib,
    eglGetConfigs, eglGetCurrentContext, eglGetCurrentDisplay, eglGetCurrentSurface,
    eglGetDisplay, eglGetError, eglGetProcAddress, eglInitialize, eglMakeCurrent, eglQueryAPI,
    eglQueryContext, eglQueryString, eglQuerySurface, eglReleaseTexImage, eglReleaseThread,
    eglSurfaceAttrib, eglSwapBuffers, eglSwapInterval, eglTerminate, eglWaitClient, eglWaitGL,
    eglWaitNative,
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choose_config_like_deqp_surfaceless() {
        let configs = Config::all();
        let req = [
            (RENDERABLE_TYPE, OPENGL_ES2_BIT),
            (SURFACE_TYPE, PBUFFER_BIT),
            (RED_SIZE, 8),
            (GREEN_SIZE, 8),
            (BLUE_SIZE, 8),
            (ALPHA_SIZE, 8),
            (DEPTH_SIZE, 24),
            (STENCIL_SIZE, 8),
            (SAMPLES, 0),
        ];
        let found = choose(&configs, &req).unwrap();
        assert_eq!((found[0].alpha, found[0].depth, found[0].stencil), (8, 24, 8));
        let window = choose(&configs, &[(RENDERABLE_TYPE, OPENGL_ES2_BIT)]).unwrap();
        assert!(window.is_empty(), "default SURFACE_TYPE is EGL_WINDOW_BIT");
        let any = choose(&configs, &[(SURFACE_TYPE, DONT_CARE), (RENDERABLE_TYPE, OPENGL_ES2_BIT)]).unwrap();
        assert_eq!(any.len(), configs.len());
        assert_eq!(any[0].get(BUFFER_SIZE), Some(24), "smallest buffer first when no colour is requested");
        assert_eq!(choose(&configs, &[(0x1234, 0)]), Err(BAD_ATTRIBUTE));
        assert_eq!(found[0].samples, 0);
        let ms = choose(&configs, &[(RENDERABLE_TYPE, OPENGL_ES3_BIT), (SURFACE_TYPE, PBUFFER_BIT), (SAMPLES, 4)]).unwrap();
        assert!(!ms.is_empty() && ms.iter().all(|c| c.samples == 4 && c.get(SAMPLE_BUFFERS) == Some(1)));
    }
}
