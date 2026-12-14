//! Context objects shared between EGL and the GL entry points, and the
//! thread-local current context.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::ThreadId;

use gl_wgpu_core::{ClientMemory, Context, GlError};

/// GL state of one EGL context as seen by the C entry points.
pub struct GlState {
    pub gl: Context,
    strings: HashMap<u32, CString>,
    retired: Vec<CString>,
}

impl GlState {
    pub fn new(mut gl: Context) -> GlState {
        gl.set_client_memory(Some(Box::new(RawClientMemory)));
        GlState {
            gl,
            strings: HashMap::new(),
            retired: Vec::new(),
        }
    }

    /// Records an error raised by the C layer itself (argument checks core
    /// cannot see, entry points core lacks).
    pub fn error(&mut self, error: u32) {
        if let Some(e) = GlError::from_gl_enum(error) {
            self.gl.record_gl_error(e);
        }
    }

    pub fn get_error(&mut self) -> u32 {
        self.gl.get_error()
    }

    /// A pointer to `value` that stays valid while the context lives.
    pub fn cache_string(&mut self, name: u32, value: String) -> *const u8 {
        let bytes: Vec<u8> = value.into_bytes().into_iter().filter(|b| *b != 0).collect();
        let c = CString::new(bytes).unwrap();
        match self.strings.get(&name) {
            Some(old) if *old == c => {}
            _ => {
                if let Some(old) = self.strings.insert(name, c) {
                    self.retired.push(old);
                }
            }
        }
        self.strings[&name].as_ptr() as *const u8
    }
}

/// Reads client-side vertex arrays and index pointers. GL guarantees the
/// memory is valid for the draw call that names it.
struct RawClientMemory;

impl ClientMemory for RawClientMemory {
    fn read(&self, address: usize, len: usize) -> Option<&[u8]> {
        if address == 0 {
            return None;
        }
        // SAFETY: the address comes from the application's glVertexAttribPointer
        // or glDrawElements pointer, which GL requires to cover `len` bytes.
        Some(unsafe { std::slice::from_raw_parts(address as *const u8, len) })
    }

    fn read_mut(&self, address: usize, len: usize) -> Option<&mut [u8]> {
        if address == 0 {
            return None;
        }
        // SAFETY: the address comes from the application's glReadPixels
        // pointer, which GL requires to cover `len` writable bytes.
        Some(unsafe { std::slice::from_raw_parts_mut(address as *mut u8, len) })
    }
}

pub struct ContextEntry {
    pub handle: usize,
    pub config: usize,
    pub major_version: i32,
    pub state: Mutex<GlState>,
    pub binding: Mutex<Binding>,
}

#[derive(Default)]
pub struct Binding {
    pub thread: Option<ThreadId>,
    /// Surface whose size and format framebuffer 0 currently has
    /// (0 for none), so `eglMakeCurrent` only resets it on a change.
    pub surface: usize,
    pub destroyed: bool,
    /// Viewport and scissor have been set to the first surface's size.
    pub sized: bool,
}

impl ContextEntry {
    pub fn lock(&self) -> MutexGuard<'_, GlState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub struct ThreadState {
    pub context: Option<Arc<ContextEntry>>,
    pub surface: usize,
    pub error: i32,
    pub api: u32,
}

thread_local! {
    pub static THREAD: RefCell<ThreadState> = const {
        RefCell::new(ThreadState {
            context: None,
            surface: 0,
            error: crate::egl::SUCCESS,
            api: crate::egl::OPENGL_ES_API,
        })
    };
}

/// Value returned by a GL entry point called with no current context.
pub trait NoContext {
    fn none() -> Self;
}

macro_rules! no_context {
    ($($t:ty = $v:expr),*) => {
        $(impl NoContext for $t { fn none() -> Self { $v } })*
    };
}
no_context!(() = (), u8 = 0, u32 = 0, i32 = 0, isize = 0, *const u8 = std::ptr::null(), *mut std::ffi::c_void = std::ptr::null_mut());

/// Runs `f` on the current context's GL state, or returns a default when
/// there is none (calling GL without a current context is undefined).
pub fn with_gl<R: NoContext>(f: impl FnOnce(&mut GlState) -> R) -> R {
    let entry = THREAD.with(|t| t.borrow().context.clone());
    match entry {
        Some(entry) => f(&mut entry.lock()),
        None => R::none(),
    }
}
