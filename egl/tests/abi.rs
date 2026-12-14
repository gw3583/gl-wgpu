//! Drives the C ABI the way dEQP's `surfaceless` platform does.

use std::ffi::{CStr, CString};

use gl_wgpu_egl::egl::*;
use gl_wgpu_egl::gles2::*;
use gl_wgpu_egl::gles3::*;
use gl_wgpu_egl::types::*;

#[test]
fn surfaceless_platform_sequence() {
    unsafe {
        let dpy = eglGetDisplay(std::ptr::null_mut());
        assert!(!dpy.is_null());
        let (mut major, mut minor) = (0, 0);
        assert_eq!(eglInitialize(dpy, &mut major, &mut minor), TRUE);
        assert_eq!((major, minor), (1, 4));

        let client = CStr::from_ptr(eglQueryString(std::ptr::null_mut(), EXTENSIONS));
        assert!(client.to_str().unwrap().contains("EGL_KHR_client_get_all_proc_addresses"));

        let attribs = [
            RENDERABLE_TYPE, OPENGL_ES3_BIT, SURFACE_TYPE, PBUFFER_BIT, RED_SIZE, 8, GREEN_SIZE, 8,
            BLUE_SIZE, 8, ALPHA_SIZE, 8, DEPTH_SIZE, 24, STENCIL_SIZE, 8, SAMPLES, 0, NONE,
        ];
        let mut n = 0;
        assert_eq!(eglChooseConfig(dpy, attribs.as_ptr(), std::ptr::null_mut(), 0, &mut n), TRUE);
        assert!(n > 0);
        let mut configs = vec![std::ptr::null_mut(); n as usize];
        assert_eq!(eglChooseConfig(dpy, attribs.as_ptr(), configs.as_mut_ptr(), n, &mut n), TRUE);
        let config = configs[0];
        let mut depth = 0;
        assert_eq!(eglGetConfigAttrib(dpy, config, DEPTH_SIZE, &mut depth), TRUE);
        assert_eq!(depth, 24);

        let surface_attribs = [WIDTH, 64, HEIGHT, 32, NONE];
        let surface = eglCreatePbufferSurface(dpy, config, surface_attribs.as_ptr());
        assert!(!surface.is_null(), "error {:#x}", eglGetError());
        assert_eq!(eglBindAPI(OPENGL_ES_API), TRUE);

        let Some(ctx) = create_context(dpy, config, 2) else { return };
        assert_eq!(eglMakeCurrent(dpy, surface, surface, ctx), TRUE, "error {:#x}", eglGetError());
        assert_eq!(eglGetCurrentContext(), ctx);
        for pname in [0x0BA2, 0x0C10] {
            let mut rect = [-1i32; 4];
            glGetIntegerv(pname, rect.as_mut_ptr());
            assert_eq!(rect, [0, 0, 64, 32], "{pname:#x}");
        }

        for name in gl_wgpu_egl::gl_entry_points().chain(gl_wgpu_egl::egl_entry_points()) {
            let c = CString::new(name).unwrap();
            assert!(!eglGetProcAddress(c.as_ptr()).is_null(), "{name}");
        }
        let missing = CString::new("glNotAFunction").unwrap();
        assert!(eglGetProcAddress(missing.as_ptr()).is_null());

        assert_eq!(glGetError(), 0);
        glGetShaderSource(0, -1, std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        assert!(version().starts_with("OpenGL ES 2.0"));
        assert_eq!(glGetError(), 0);
        release(dpy, ctx);

        let Some(ctx) = create_context(dpy, config, 3) else { return };
        assert_eq!(eglMakeCurrent(dpy, surface, surface, ctx), TRUE, "error {:#x}", eglGetError());
        assert!(version().starts_with("OpenGL ES 3.0"), "{}", version());
        let mut v = [0i32; 1];
        glGetIntegerv(GL_MAJOR_VERSION, v.as_mut_ptr());
        assert_eq!(v[0], 3);
        glGetIntegerv(GL_NUM_EXTENSIONS, v.as_mut_ptr());
        assert_eq!(glGetError(), 0);
        let all = CStr::from_ptr(glGetString(GL_EXTENSIONS) as *const _).to_str().unwrap().to_owned();
        let listed: Vec<String> = (0..v[0] as u32)
            .map(|i| CStr::from_ptr(glGetStringi(GL_EXTENSIONS, i) as *const _).to_str().unwrap().to_owned())
            .collect();
        assert_eq!(listed, all.split_whitespace().collect::<Vec<_>>());
        assert!(glGetStringi(GL_EXTENSIONS, v[0] as u32).is_null());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glGetSynciv(std::ptr::null_mut(), 0, -1, std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glGetActiveUniformsiv(0, -1, std::ptr::null(), 0, std::ptr::null_mut());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        let program = glCreateProgram();
        let one = c"gl_Position".as_ptr();
        glTransformFeedbackVaryings(program, 5, &one, 0x8C8D);
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glTransformFeedbackVaryings(program, 1, &one, 0x8C8D);
        assert_eq!(glGetError(), 0);
        glDeleteProgram(program);
        release(dpy, ctx);

        assert_eq!(eglDestroySurface(dpy, surface), TRUE);
        assert_eq!(eglTerminate(dpy), TRUE);
    }
}

const GL_EXTENSIONS: GLenum = 0x1F03;
const GL_MAJOR_VERSION: GLenum = 0x821B;
const GL_NUM_EXTENSIONS: GLenum = 0x821D;

unsafe fn create_context(dpy: EGLDisplay, config: EGLConfig, major: EGLint) -> Option<EGLContext> {
    let attribs = [CONTEXT_MAJOR_VERSION, major, CONTEXT_MINOR_VERSION, 0, CONTEXT_FLAGS_KHR, 0, NONE];
    let ctx = eglCreateContext(dpy, config, std::ptr::null_mut(), attribs.as_ptr());
    if ctx.is_null() {
        eprintln!("skipping: eglCreateContext failed with {:#x} (no adapter?)", eglGetError());
        return None;
    }
    Some(ctx)
}

unsafe fn release(dpy: EGLDisplay, ctx: EGLContext) {
    assert_eq!(eglMakeCurrent(dpy, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()), TRUE);
    assert!(eglGetCurrentContext().is_null());
    assert_eq!(eglDestroyContext(dpy, ctx), TRUE);
}

unsafe fn version() -> String {
    CStr::from_ptr(glGetString(0x1F02) as *const _).to_string_lossy().into_owned()
}
