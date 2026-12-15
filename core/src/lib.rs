//! OpenGL ES contexts, object model, state tracking and validation,
//! translated to wgpu. All wgpu use is confined to the [`backend`] module.
//!
//! [`Context`] has one safe method per GL entry point, named after the GL
//! function in snake_case without the `gl` prefix (`glTexImage2D` is
//! [`Context::tex_image_2d`]). Arguments keep their GL types (`u32` for
//! `GLenum`/`GLuint`/`GLbitfield`, `i32` for `GLint`/`GLsizei`, `f32`, `bool`
//! for `GLboolean`, `isize` for `GLsizeiptr`/`GLintptr`). Every method
//! validates its arguments and records errors for [`Context::get_error`]; no
//! input can panic or reach wgpu unvalidated.
//!
//! Pointer parameters are represented as follows (see `API.md`):
//!
//! - A count and an array (`glGenTextures(n, p)`, `glUniform4fv(loc, n, v)`)
//!   become the GL count plus a slice. The count is validated as in GL; the
//!   slice must hold at least the elements the count implies, otherwise the
//!   call records `GL_INVALID_VALUE`.
//! - Pixel data is a byte slice. Its length must be at least
//!   [`Context::client_image_size`] for the same arguments, which accounts for
//!   the current pack or unpack alignment.
//! - `glVertexAttribPointer`'s pointer and `glDrawElements`' indices are a
//!   `usize`: a byte offset into the bound buffer, or a client address when no
//!   buffer is bound. Client addresses are only dereferenced through the
//!   [`ClientMemory`] installed with [`Context::set_client_memory`].
//! - `glGet*` results are returned (`Vec` for multi-valued queries, `Option`
//!   for single values). On error nothing is returned and the error is
//!   recorded, matching GL's "no change to params".
//! - Strings in are `&str` (names) or `&[u8]` (shader source); strings out are
//!   `String`.

pub mod backend;
mod buffer;
mod context;
mod draw;
mod error;
mod es3;
mod etc;
mod format;
mod framebuffer;
pub mod gl;
mod hash;
mod program;
mod query;
mod query_object;
mod sampler;
mod small_vec;
mod state;
mod store;
mod texture;
mod transform_feedback;
mod vertex;

pub use backend::{AdapterOptions, ContextError, PresentOutcome, WindowHandles};
pub use raw_window_handle;
pub use context::{
    ActiveInfo, ApiVersion, ClientMemory, Context, FramebufferConfig, ShaderPrecisionFormat,
};
pub use es3::SyncHandle;
pub use error::GlError;
