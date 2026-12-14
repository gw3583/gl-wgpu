//! C ABI over `gl-wgpu-core`: the OpenGL ES 3.0 entry points and a minimal
//! EGL 1.4 (pbuffer surfaces only). Built as a `cdylib` that can stand in for
//! both `libEGL.so` and `libGLESv2.so`. All `unsafe` pointer handling of the
//! project lives in this crate.

use std::ffi::c_void;

pub use gl_wgpu_core as core;

/// Defines `extern "C"` GL entry points whose bodies run on the current
/// context, plus a `lookup` from name to function for `eglGetProcAddress`.
macro_rules! entry_points {
    ($( fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? |$s:ident| $body:block )*) => {
        $(
            #[no_mangle]
            pub unsafe extern "C" fn $name($($arg: $ty),*) $(-> $ret)? {
                with_gl(|$s: &mut GlState| $body)
            }
        )*

        pub(crate) const NAMES: &[&str] = &[$(stringify!($name)),*];

        pub(crate) fn lookup(name: &str) -> Option<*const c_void> {
            match name {
                $(stringify!($name) => Some($name as *const c_void),)*
                _ => None,
            }
        }
    };
}

mod current;
pub mod egl;
pub mod gles2;
pub mod gles3;
pub mod types;

/// `eglGetProcAddress` for any exported GL or EGL function.
pub fn get_proc_address(name: &str) -> Option<*const c_void> {
    gles2::lookup(name)
        .or_else(|| gles3::lookup(name))
        .or_else(|| egl::lookup(name))
}

/// Names of every exported GL entry point.
pub fn gl_entry_points() -> impl Iterator<Item = &'static str> {
    gles2::NAMES.iter().chain(gles3::NAMES).copied()
}

/// Names of every exported EGL function.
pub fn egl_entry_points() -> impl Iterator<Item = &'static str> {
    egl::NAMES.iter().copied()
}
