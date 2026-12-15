use crate::backend::types::{Attachment, ClearAspect, ClearOps, Target};
use crate::backend::GpuTexture;
use crate::context::DefaultFramebuffer;
use crate::format::{self, ImageFormat, PixelStore, SampleKind, StorageFormat};
use crate::gl;
use crate::store::{Key, Store};
use crate::texture::{face_index, Texture};
use crate::{Context, GlError};

/// Colour attachment points a framebuffer object has.
pub(crate) const MAX_COLOR_ATTACHMENTS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttachedObject {
    Texture(Key),
    Renderbuffer(Key),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttachmentPoint {
    pub object: AttachedObject,
    pub level: u32,
    /// Cube face, array layer or 3D slice.
    pub layer: u32,
    /// Attached with `glFramebufferTextureLayer`.
    pub layered: bool,
}

pub(crate) struct Framebuffer {
    pub colors: [Option<AttachmentPoint>; MAX_COLOR_ATTACHMENTS],
    pub depth: Option<AttachmentPoint>,
    pub stencil: Option<AttachmentPoint>,
    /// `glDrawBuffers` state: per draw buffer, `COLOR_ATTACHMENTi` or `NONE`.
    pub draw_buffers: Vec<u32>,
    pub read_buffer: u32,
}

impl Default for Framebuffer {
    fn default() -> Self {
        Framebuffer {
            colors: [None; MAX_COLOR_ATTACHMENTS],
            depth: None,
            stencil: None,
            draw_buffers: vec![gl::COLOR_ATTACHMENT0],
            read_buffer: gl::COLOR_ATTACHMENT0,
        }
    }
}

impl Framebuffer {
    fn point_mut(&mut self, attachment: u32) -> Option<&mut Option<AttachmentPoint>> {
        match attachment {
            gl::DEPTH_ATTACHMENT => Some(&mut self.depth),
            gl::STENCIL_ATTACHMENT => Some(&mut self.stencil),
            a if (gl::COLOR_ATTACHMENT0..gl::COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS as u32).contains(&a) => {
                Some(&mut self.colors[(a - gl::COLOR_ATTACHMENT0) as usize])
            }
            _ => None,
        }
    }

    fn point(&self, attachment: u32) -> Option<AttachmentPoint> {
        match attachment {
            gl::DEPTH_ATTACHMENT => self.depth,
            gl::STENCIL_ATTACHMENT => self.stencil,
            gl::DEPTH_STENCIL_ATTACHMENT => self.depth.filter(|d| Some(*d) == self.stencil),
            a if (gl::COLOR_ATTACHMENT0..gl::COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS as u32).contains(&a) => {
                self.colors[(a - gl::COLOR_ATTACHMENT0) as usize]
            }
            _ => None,
        }
    }

    fn points(&self) -> impl Iterator<Item = (u32, AttachmentPoint)> + '_ {
        let colors = self
            .colors
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.map(|p| (gl::COLOR_ATTACHMENT0 + i as u32, p)));
        colors
            .chain(self.depth.map(|p| (gl::DEPTH_ATTACHMENT, p)))
            .chain(self.stencil.map(|p| (gl::STENCIL_ATTACHMENT, p)))
    }
}

pub(crate) struct Renderbuffer {
    pub internal_format: u32,
    pub format: Option<ImageFormat>,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub gpu: Option<GpuTexture>,
}

impl Default for Renderbuffer {
    fn default() -> Self {
        Renderbuffer {
            internal_format: gl::RGBA4,
            format: None,
            width: 0,
            height: 0,
            samples: 0,
            gpu: None,
        }
    }
}

/// An attached image: size, format and where its texels are.
struct Image<'a> {
    width: u32,
    height: u32,
    format: ImageFormat,
    samples: u32,
    location: Option<(&'a GpuTexture, u32, u32)>,
    /// The layer is outside the attached texture level.
    layer_out_of_range: bool,
}

fn attached_image<'a>(
    p: &AttachmentPoint,
    textures: &'a Store<Texture>,
    renderbuffers: &'a Store<Renderbuffer>,
) -> Option<Image<'a>> {
    match p.object {
        AttachedObject::Texture(k) => {
            let t = textures.get(k)?;
            let face = if t.target == gl::TEXTURE_CUBE_MAP { p.layer } else { 0 };
            let img = t.image(face, p.level)?;
            let extra = if t.target == gl::TEXTURE_CUBE_MAP { 0 } else { p.layer };
            Some(Image {
                width: img.width,
                height: img.height,
                format: img.format,
                samples: 1,
                location: t.location(face, p.level).map(|(g, l, layer)| (g, l, layer + extra)),
                layer_out_of_range: extra >= img.depth,
            })
        }
        AttachedObject::Renderbuffer(k) => {
            let r = renderbuffers.get(k)?;
            Some(Image {
                width: r.width,
                height: r.height,
                format: r.format?,
                samples: r.gpu.as_ref().map_or(1, |g| g.samples),
                location: r.gpu.as_ref().map(|g| (g, 0, 0)),
                layer_out_of_range: false,
            })
        }
    }
}

/// Framebuffer completeness (ES 2.0 section 4.4.5, ES 3.0 section 4.4.4).
/// Attachments of different sizes, which wgpu cannot render to together,
/// are `GL_FRAMEBUFFER_UNSUPPORTED` in ES 3.0.
pub(crate) fn status(fb: &Framebuffer, textures: &Store<Texture>, renderbuffers: &Store<Renderbuffer>, es3: bool) -> u32 {
    let mut size = None;
    let mut samples = None;
    let mut any = false;
    let mut dims_mismatch = false;
    let mut samples_mismatch = false;
    for (attachment, p) in fb.points() {
        any = true;
        let Some(img) = attached_image(&p, textures, renderbuffers) else {
            return gl::FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
        };
        let f = &img.format;
        let renderable = match attachment {
            gl::DEPTH_ATTACHMENT => f.storage.has_depth(),
            gl::STENCIL_ATTACHMENT => f.storage.has_stencil(),
            _ => f.color_renderable && f.storage.is_color(),
        };
        if img.width == 0 || img.height == 0 || !renderable || img.layer_out_of_range {
            return gl::FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
        }
        match size {
            None => size = Some((img.width, img.height)),
            Some(s) if s != (img.width, img.height) => dims_mismatch = true,
            _ => {}
        }
        match samples {
            None => samples = Some(img.samples),
            Some(s) if s != img.samples => samples_mismatch = true,
            _ => {}
        }
    }
    if !any {
        return gl::FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT;
    }
    if dims_mismatch {
        return if es3 { gl::FRAMEBUFFER_UNSUPPORTED } else { gl::FRAMEBUFFER_INCOMPLETE_DIMENSIONS };
    }
    if samples_mismatch {
        return gl::FRAMEBUFFER_INCOMPLETE_MULTISAMPLE;
    }
    if let (Some(d), Some(s)) = (fb.depth, fb.stencil) {
        if d != s {
            return gl::FRAMEBUFFER_UNSUPPORTED;
        }
    }
    let colors = fb.colors.iter().flatten().filter_map(|p| attached_image(p, textures, renderbuffers)).map(|i| i.format.storage);
    if !crate::backend::color_attachments_fit(colors) {
        return gl::FRAMEBUFFER_UNSUPPORTED;
    }
    gl::FRAMEBUFFER_COMPLETE
}

fn default_format(d: &DefaultFramebuffer) -> ImageFormat {
    format::sized_format(if d.config.alpha_bits > 0 { gl::RGBA8 } else { gl::RGB8 }).unwrap()
}

/// What the completeness of the bound draw framebuffer depends on: it is
/// unchanged while this is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct TargetStamp {
    framebuffer: Key,
    framebuffers: u64,
    textures: u64,
    renderbuffers: u64,
}

/// The completeness status of the draw framebuffer as of a stamp.
pub(crate) type StatusCache = std::cell::Cell<Option<(TargetStamp, u32)>>;

/// The render target for the bound draw framebuffer, or the completeness
/// status if it is not complete.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_target<'a>(
    fb_key: Option<Key>,
    framebuffers: &'a Store<Framebuffer>,
    textures: &'a Store<Texture>,
    renderbuffers: &'a Store<Renderbuffer>,
    default: Option<&'a DefaultFramebuffer>,
    default_draw_buffer: u32,
    es3: bool,
    status_cache: &StatusCache,
) -> Result<Target<'a>, u32> {
    let fb = fb_key.and_then(|k| framebuffers.get(k));
    let Some(fb) = fb else {
        let Some(d) = default else {
            return Err(gl::FRAMEBUFFER_UNSUPPORTED);
        };
        let color = (default_draw_buffer != gl::NONE).then_some(Attachment {
            texture: &d.color,
            level: 0,
            layer: 0,
            alpha_masked: d.config.alpha_bits == 0,
        });
        return Ok(Target {
            colors: color.into_iter().map(Some).collect(),
            depth_stencil: d.depth_stencil.as_ref().map(|t| Attachment {
                texture: t,
                level: 0,
                layer: 0,
                alpha_masked: false,
            }),
            depth_attached: true,
            stencil_attached: true,
            width: d.config.width,
            height: d.config.height,
            samples: d.color.samples,
        });
    };
    let stamp = TargetStamp {
        framebuffer: fb_key.unwrap(),
        framebuffers: framebuffers.mutations(),
        textures: textures.mutations(),
        renderbuffers: renderbuffers.mutations(),
    };
    let s = match status_cache.get() {
        Some((st, s)) if st == stamp => s,
        _ => {
            let s = status(fb, textures, renderbuffers, es3);
            status_cache.set(Some((stamp, s)));
            s
        }
    };
    if s != gl::FRAMEBUFFER_COMPLETE {
        return Err(s);
    }
    let mut width = 0;
    let mut height = 0;
    let mut samples = 1;
    let mut attach = |p: Option<AttachmentPoint>| -> Option<Attachment<'a>> {
        let img = attached_image(&p?, textures, renderbuffers)?;
        width = img.width;
        height = img.height;
        samples = img.samples;
        let (texture, level, layer) = img.location?;
        Some(Attachment {
            texture,
            level,
            layer,
            alpha_masked: !img.format.components.alpha,
        })
    };
    let mut colors: crate::small_vec::SmallVec<Option<Attachment<'a>>, 8> = fb
        .draw_buffers
        .iter()
        .enumerate()
        .map(|(i, &b)| if b == gl::NONE { None } else { attach(fb.colors[i]) })
        .collect();
    while colors.last().is_some_and(|c| c.is_none()) {
        colors.pop();
    }
    let depth_stencil = attach(fb.depth).or_else(|| attach(fb.stencil));
    for p in fb.points() {
        attach(Some(p.1));
        break;
    }
    Ok(Target {
        colors,
        depth_stencil,
        depth_attached: fb.depth.is_some(),
        stencil_attached: fb.stencil.is_some(),
        width,
        height,
        samples,
    })
}

/// The colour image `glReadPixels`, `glCopyTex*` and blits read.
pub(crate) struct ReadSource<'a> {
    pub texture: &'a GpuTexture,
    pub level: u32,
    pub layer: u32,
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
}

pub(crate) fn read_source<'a>(
    fb: Option<&'a Framebuffer>,
    textures: &'a Store<Texture>,
    renderbuffers: &'a Store<Renderbuffer>,
    default: Option<&'a DefaultFramebuffer>,
    default_read_buffer: u32,
    es3: bool,
) -> Result<Option<ReadSource<'a>>, u32> {
    let Some(fb) = fb else {
        let Some(d) = default else {
            return Err(gl::FRAMEBUFFER_UNSUPPORTED);
        };
        if default_read_buffer == gl::NONE {
            return Ok(None);
        }
        return Ok(Some(ReadSource {
            texture: &d.color,
            level: 0,
            layer: 0,
            format: default_format(d),
            width: d.config.width,
            height: d.config.height,
        }));
    };
    let s = status(fb, textures, renderbuffers, es3);
    if s != gl::FRAMEBUFFER_COMPLETE {
        return Err(s);
    }
    if fb.read_buffer == gl::NONE {
        return Ok(None);
    }
    let Some(p) = fb.point(fb.read_buffer) else {
        return Ok(None);
    };
    let Some(img) = attached_image(&p, textures, renderbuffers) else {
        return Ok(None);
    };
    let Some((texture, level, layer)) = img.location else {
        return Ok(None);
    };
    Ok(Some(ReadSource {
        texture,
        level,
        layer,
        format: img.format,
        width: img.width,
        height: img.height,
    }))
}

/// Borrows the parts of a context that the read source lives in, leaving
/// `gpu` free.
macro_rules! read_source_of {
    ($ctx:expr) => {
        $crate::framebuffer::read_source(
            $ctx.bindings.read_framebuffer.and_then(|k| $ctx.framebuffers.get(k)),
            &$ctx.textures,
            &$ctx.renderbuffers,
            $ctx.default_fb.as_ref(),
            $ctx.default_read_buffer,
            $ctx.es3,
        )
    };
}

/// As `read_source_of!` for the draw target.
macro_rules! draw_target_of {
    ($ctx:expr) => {
        $crate::framebuffer::resolve_target(
            $ctx.bindings.framebuffer,
            &$ctx.framebuffers,
            &$ctx.textures,
            &$ctx.renderbuffers,
            $ctx.default_fb.as_ref(),
            $ctx.default_draw_buffer,
            $ctx.es3,
            &$ctx.draw_status,
        )
    };
}
pub(crate) use draw_target_of;

/// Pixel rectangle clipped to a `width` x `height` framebuffer: the
/// destination offset and the source rectangle.
pub(crate) fn clip_rect(x: i32, y: i32, w: i32, h: i32, width: u32, height: u32) -> Option<((u32, u32), (u32, u32), (u32, u32))> {
    let x0 = (x as i64).max(0);
    let y0 = (y as i64).max(0);
    let x1 = (x as i64 + w as i64).min(width as i64);
    let y1 = (y as i64 + h as i64).min(height as i64);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some((
        ((x0 - x as i64) as u32, (y0 - y as i64) as u32),
        (x0 as u32, y0 as u32),
        ((x1 - x0) as u32, (y1 - y0) as u32),
    ))
}

fn is_color_attachment(a: u32) -> bool {
    (gl::COLOR_ATTACHMENT0..gl::COLOR_ATTACHMENT0 + 32).contains(&a)
}

impl Context {
    pub(crate) fn current_framebuffer(&self) -> Option<&Framebuffer> {
        self.framebuffers.get(self.bindings.framebuffer?)
    }

    pub(crate) fn read_framebuffer(&self) -> Option<&Framebuffer> {
        self.framebuffers.get(self.bindings.read_framebuffer?)
    }

    /// The bound draw framebuffer's render target.
    pub(crate) fn draw_target(&self) -> Result<Target<'_>, u32> {
        draw_target_of!(self)
    }

    /// The read framebuffer's read buffer, `Ok(None)` for `GL_NONE` or a
    /// missing attachment.
    pub(crate) fn read_source(&self) -> Result<Option<ReadSource<'_>>, u32> {
        read_source(
            self.read_framebuffer(),
            &self.textures,
            &self.renderbuffers,
            self.default_fb.as_ref(),
            self.default_read_buffer,
            self.es3,
        )
    }

    fn read_samples(&self) -> u32 {
        match self.read_framebuffer() {
            None => 1,
            Some(fb) => fb
                .points()
                .next()
                .and_then(|(_, p)| attached_image(&p, &self.textures, &self.renderbuffers))
                .map_or(1, |i| i.samples),
        }
    }

    /// The read buffer's format for `glReadPixels` and `glCopyTex*`,
    /// recording the GL error when it cannot be read.
    pub(crate) fn read_buffer_format(&mut self) -> Option<ImageFormat> {
        let r = self.read_source().map(|s| s.map(|s| s.format));
        match r {
            Err(_) => {
                self.record_error(GlError::InvalidFramebufferOperation);
                None
            }
            Ok(None) => {
                self.record_error(GlError::InvalidOperation);
                None
            }
            Ok(Some(_)) if self.read_samples() > 1 => {
                self.record_error(GlError::InvalidOperation);
                None
            }
            Ok(Some(f)) => Some(f),
        }
    }

    /// Reads a rectangle of the read buffer as decoded RGBA, row by row;
    /// texels outside the framebuffer are 0.
    fn read_rgba(&mut self, x: i32, y: i32, w: usize, h: usize) -> Vec<[f64; 4]> {
        let mut out = vec![[0.0; 4]; w * h];
        let Ok(Some(src)) = read_source_of!(self) else {
            return out;
        };
        let Some((dst_off, origin, size)) = clip_rect(x, y, w as i32, h as i32, src.width, src.height) else {
            return out;
        };
        let storage = src.format.storage;
        let data = self.gpu.read_texture(src.texture, src.level, src.layer, origin, size);
        let texel = storage.texel_size();
        for row in 0..size.1 as usize {
            for col in 0..size.0 as usize {
                let s = (row * size.0 as usize + col) * texel;
                let d = (row + dst_off.1 as usize) * w + col + dst_off.0 as usize;
                out[d] = storage.decode(&data[s..s + texel]);
            }
        }
        out
    }

    /// Reads a framebuffer rectangle converted to `dst`'s storage encoding.
    pub(crate) fn read_framebuffer_region(&mut self, x: i32, y: i32, w: i32, h: i32, dst: &ImageFormat) -> Vec<u8> {
        let (w, h) = (w.max(0) as usize, h.max(0) as usize);
        let rgba = self.read_rgba(x, y, w, h);
        let mut out = Vec::with_capacity(w * h * dst.storage.texel_size());
        for v in rgba {
            dst.storage.encode(format::store_components(v, dst.components), &mut out);
        }
        out
    }

    fn attach_ref(&mut self, o: AttachedObject, add: bool) {
        match (o, add) {
            (AttachedObject::Texture(k), true) => self.textures.add_ref(k),
            (AttachedObject::Texture(k), false) => self.textures.release(k),
            (AttachedObject::Renderbuffer(k), true) => self.renderbuffers.add_ref(k),
            (AttachedObject::Renderbuffer(k), false) => self.renderbuffers.release(k),
        }
    }

    fn set_attachment(&mut self, fb_key: Key, attachment: u32, point: Option<AttachmentPoint>) {
        if attachment == gl::DEPTH_STENCIL_ATTACHMENT {
            self.set_attachment(fb_key, gl::DEPTH_ATTACHMENT, point);
            return self.set_attachment(fb_key, gl::STENCIL_ATTACHMENT, point);
        }
        let fb = self.framebuffers.get_mut(fb_key).unwrap();
        let slot = fb.point_mut(attachment).unwrap();
        let old = std::mem::replace(slot, point);
        if let Some(p) = point {
            self.attach_ref(p.object, true);
        }
        if let Some(p) = old {
            self.attach_ref(p.object, false);
        }
    }

    /// Detaches `object` from the bound draw and read framebuffers (what
    /// deleting it does).
    pub(crate) fn detach_from_bound_framebuffers(&mut self, object: AttachedObject) {
        let bound = [self.bindings.framebuffer, self.bindings.read_framebuffer];
        for (i, key) in bound.into_iter().enumerate() {
            let Some(key) = key else { continue };
            if i == 1 && Some(key) == bound[0] {
                continue;
            }
            let attached: Vec<u32> = self
                .framebuffers
                .get(key)
                .unwrap()
                .points()
                .filter(|(_, p)| p.object == object)
                .map(|(a, _)| a)
                .collect();
            for a in attached {
                self.set_attachment(key, a, None);
            }
        }
    }

    pub fn gen_framebuffers(&mut self, n: i32, framebuffers: &mut [u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for f in framebuffers.iter_mut().take(n as usize) {
            *f = self.framebuffers.gen_name();
        }
    }

    pub fn gen_renderbuffers(&mut self, n: i32, renderbuffers: &mut [u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for r in renderbuffers.iter_mut().take(n as usize) {
            *r = self.renderbuffers.gen_name();
        }
    }

    /// The framebuffer bindings `target` names: (draw, read).
    fn framebuffer_target(&self, target: u32) -> Option<(bool, bool)> {
        match target {
            gl::FRAMEBUFFER => Some((true, true)),
            gl::DRAW_FRAMEBUFFER if self.es3 => Some((true, false)),
            gl::READ_FRAMEBUFFER if self.es3 => Some((false, true)),
            _ => None,
        }
    }

    /// The framebuffer bound to `target` (the draw one for `GL_FRAMEBUFFER`).
    fn target_framebuffer(&self, target: u32) -> Option<Key> {
        if target == gl::READ_FRAMEBUFFER {
            self.bindings.read_framebuffer
        } else {
            self.bindings.framebuffer
        }
    }

    pub fn bind_framebuffer(&mut self, target: u32, framebuffer: u32) {
        let Some((draw, read)) = self.framebuffer_target(target) else {
            return self.record_error(GlError::InvalidEnum);
        };
        let key = (framebuffer != 0).then(|| self.framebuffers.get_or_create(framebuffer, Framebuffer::default));
        if draw {
            self.bindings.framebuffer = key;
        }
        if read {
            self.bindings.read_framebuffer = key;
        }
    }

    pub fn bind_renderbuffer(&mut self, target: u32, renderbuffer: u32) {
        if target != gl::RENDERBUFFER {
            return self.record_error(GlError::InvalidEnum);
        }
        self.bindings.renderbuffer = (renderbuffer != 0)
            .then(|| self.renderbuffers.get_or_create(renderbuffer, Renderbuffer::default));
    }

    pub fn is_framebuffer(&mut self, framebuffer: u32) -> bool {
        self.framebuffers.is_object(framebuffer)
    }

    pub fn is_renderbuffer(&mut self, renderbuffer: u32) -> bool {
        self.renderbuffers.is_object(renderbuffer)
    }

    pub fn delete_framebuffers(&mut self, n: i32, framebuffers: &[u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for &name in framebuffers.iter().take(n as usize) {
            if name == 0 {
                continue;
            }
            if let Some(key) = self.framebuffers.key(name) {
                if self.bindings.framebuffer == Some(key) {
                    self.bindings.framebuffer = None;
                }
                if self.bindings.read_framebuffer == Some(key) {
                    self.bindings.read_framebuffer = None;
                }
                let points: Vec<AttachmentPoint> = self.framebuffers.get(key).unwrap().points().map(|p| p.1).collect();
                for p in points {
                    self.attach_ref(p.object, false);
                }
            }
            self.framebuffers.delete_name(name);
        }
    }

    pub fn delete_renderbuffers(&mut self, n: i32, renderbuffers: &[u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for &name in renderbuffers.iter().take(n as usize) {
            if name == 0 {
                continue;
            }
            if let Some(key) = self.renderbuffers.key(name) {
                if self.bindings.renderbuffer == Some(key) {
                    self.bindings.renderbuffer = None;
                }
                self.detach_from_bound_framebuffers(AttachedObject::Renderbuffer(key));
                if let Some(id) = self.renderbuffers.get(key).and_then(|r| r.gpu.as_ref()).map(|g| g.id) {
                    self.gpu.release_texture(id);
                }
            }
            self.renderbuffers.delete_name(name);
        }
    }

    /// Validates the target and attachment of an attach or query call and
    /// returns the framebuffer bound to the target.
    fn check_attachment_call(&mut self, target: u32, attachment: u32) -> Option<Key> {
        if self.framebuffer_target(target).is_none() {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let ok = match attachment {
            gl::COLOR_ATTACHMENT0 | gl::DEPTH_ATTACHMENT | gl::STENCIL_ATTACHMENT => true,
            gl::DEPTH_STENCIL_ATTACHMENT => self.es3,
            a => self.es3 && is_color_attachment(a),
        };
        if !ok {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        if is_color_attachment(attachment) && attachment - gl::COLOR_ATTACHMENT0 >= self.caps.max_draw_buffers {
            self.record_error(GlError::InvalidOperation);
            return None;
        }
        let Some(fb) = self.target_framebuffer(target) else {
            self.record_error(GlError::InvalidOperation);
            return None;
        };
        Some(fb)
    }

    pub fn framebuffer_texture_2d(&mut self, target: u32, attachment: u32, textarget: u32, texture: u32, level: i32) {
        let Some(fb) = self.check_attachment_call(target, attachment) else {
            return;
        };
        let Some(face) = face_index(textarget) else {
            return self.record_error(GlError::InvalidEnum);
        };
        if texture == 0 {
            return self.set_attachment(fb, attachment, None);
        }
        let Some(key) = self.textures.key(texture) else {
            return self.record_error(GlError::InvalidOperation);
        };
        let t = self.textures.get(key).unwrap();
        let expected = if textarget == gl::TEXTURE_2D {
            gl::TEXTURE_2D
        } else {
            gl::TEXTURE_CUBE_MAP
        };
        if t.target != expected {
            return self.record_error(GlError::InvalidOperation);
        }
        let max = if expected == gl::TEXTURE_2D { self.caps.max_texture_size } else { self.caps.max_cube_map_size };
        let max_level = 31 - max.max(1).leading_zeros() as i32;
        if (self.es3 && (level < 0 || level > max_level)) || (!self.es3 && level != 0) {
            return self.record_error(GlError::InvalidValue);
        }
        self.set_attachment(
            fb,
            attachment,
            Some(AttachmentPoint {
                object: AttachedObject::Texture(key),
                level: level as u32,
                layer: face,
                layered: false,
            }),
        );
    }

    pub fn framebuffer_texture_layer(&mut self, target: u32, attachment: u32, texture: u32, level: i32, layer: i32) {
        let Some(fb) = self.check_attachment_call(target, attachment) else {
            return;
        };
        if texture == 0 {
            return self.set_attachment(fb, attachment, None);
        }
        let Some(key) = self.textures.key(texture) else {
            return self.record_error(GlError::InvalidOperation);
        };
        let t = self.textures.get(key).unwrap();
        let (max_size, max_layer) = match t.target {
            gl::TEXTURE_3D => (self.caps.max_3d_texture_size, self.caps.max_3d_texture_size),
            gl::TEXTURE_2D_ARRAY => (self.caps.max_texture_size, self.caps.max_array_texture_layers),
            _ => return self.record_error(GlError::InvalidOperation),
        };
        let max_level = 31 - max_size.max(1).leading_zeros() as i32;
        if level < 0 || level > max_level || layer < 0 || layer as u32 >= max_layer {
            return self.record_error(GlError::InvalidValue);
        }
        self.set_attachment(
            fb,
            attachment,
            Some(AttachmentPoint {
                object: AttachedObject::Texture(key),
                level: level as u32,
                layer: layer as u32,
                layered: true,
            }),
        );
    }

    pub fn framebuffer_renderbuffer(&mut self, target: u32, attachment: u32, renderbuffertarget: u32, renderbuffer: u32) {
        let Some(fb) = self.check_attachment_call(target, attachment) else {
            return;
        };
        if renderbuffertarget != gl::RENDERBUFFER {
            return self.record_error(GlError::InvalidEnum);
        }
        if renderbuffer == 0 {
            return self.set_attachment(fb, attachment, None);
        }
        let Some(key) = self.renderbuffers.key(renderbuffer) else {
            return self.record_error(GlError::InvalidOperation);
        };
        self.set_attachment(
            fb,
            attachment,
            Some(AttachmentPoint {
                object: AttachedObject::Renderbuffer(key),
                level: 0,
                layer: 0,
                layered: false,
            }),
        );
    }

    fn renderbuffer_storage_impl(&mut self, target: u32, samples: i32, internalformat: u32, width: i32, height: i32) {
        if target != gl::RENDERBUFFER {
            return self.record_error(GlError::InvalidEnum);
        }
        let packed = self.caps.extensions.contains(&"GL_OES_packed_depth_stencil") || self.es3;
        let Some(format) = format::renderbuffer_format(internalformat, packed, self.es3) else {
            return self.record_error(GlError::InvalidEnum);
        };
        let max = self.caps.max_renderbuffer_size as i32;
        if samples < 0 || width < 0 || height < 0 || width > max || height > max {
            return self.record_error(GlError::InvalidValue);
        }
        if samples as u32 > self.caps.max_samples {
            return self.record_error(GlError::InvalidOperation);
        }
        if samples > 0 && format.is_depth_or_stencil() == false && format.kind() != SampleKind::Float {
            return self.record_error(GlError::InvalidOperation);
        }
        let Some(key) = self.bindings.renderbuffer else {
            return self.record_error(GlError::InvalidOperation);
        };
        let (w, h) = (width as u32, height as u32);
        if samples > 0 && !self.gpu.supports_msaa(format.storage) {
            return self.record_error(GlError::InvalidOperation);
        }
        let sample_count = if samples > 0 { 4 } else { 1 };
        let gpu = (w > 0 && h > 0).then(|| self.gpu.create_texture_ext(format.storage, w, h, 1, 1, false, sample_count));
        if let Some(g) = &gpu {
            if format.storage.is_color() && !format.components.alpha && sample_count == 1 {
                let mut texel = Vec::new();
                format.storage.encode([0.0, 0.0, 0.0, 1.0], &mut texel);
                let data = texel.repeat((w * h) as usize);
                self.gpu.write_texture(g, 0, (0, 0, 0), (w, h, 1), &data);
            }
        }
        let r = self.renderbuffers.get_mut(key).unwrap();
        if let Some(old) = r.gpu.take() {
            self.gpu.release_texture(old.id);
        }
        r.internal_format = internalformat;
        r.format = Some(format);
        r.width = w;
        r.height = h;
        r.samples = if samples > 0 { sample_count } else { 0 };
        r.gpu = gpu;
    }

    pub fn renderbuffer_storage(&mut self, target: u32, internalformat: u32, width: i32, height: i32) {
        self.renderbuffer_storage_impl(target, 0, internalformat, width, height)
    }

    pub fn renderbuffer_storage_multisample(&mut self, target: u32, samples: i32, internalformat: u32, width: i32, height: i32) {
        self.renderbuffer_storage_impl(target, samples, internalformat, width, height)
    }

    pub fn get_renderbuffer_parameteriv(&mut self, target: u32, pname: u32) -> Option<i32> {
        if target != gl::RENDERBUFFER {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let bits_index = match pname {
            gl::RENDERBUFFER_WIDTH | gl::RENDERBUFFER_HEIGHT | gl::RENDERBUFFER_INTERNAL_FORMAT => None,
            gl::RENDERBUFFER_SAMPLES if self.es3 => None,
            gl::RENDERBUFFER_RED_SIZE => Some(0),
            gl::RENDERBUFFER_GREEN_SIZE => Some(1),
            gl::RENDERBUFFER_BLUE_SIZE => Some(2),
            gl::RENDERBUFFER_ALPHA_SIZE => Some(3),
            gl::RENDERBUFFER_DEPTH_SIZE => Some(4),
            gl::RENDERBUFFER_STENCIL_SIZE => Some(5),
            _ => {
                self.record_error(GlError::InvalidEnum);
                return None;
            }
        };
        let Some(key) = self.bindings.renderbuffer else {
            self.record_error(GlError::InvalidOperation);
            return None;
        };
        let r = self.renderbuffers.get(key)?;
        Some(match (pname, bits_index) {
            (gl::RENDERBUFFER_WIDTH, _) => r.width as i32,
            (gl::RENDERBUFFER_HEIGHT, _) => r.height as i32,
            (gl::RENDERBUFFER_INTERNAL_FORMAT, _) => r.internal_format as i32,
            (gl::RENDERBUFFER_SAMPLES, _) => r.samples as i32,
            (_, Some(i)) => r.format.map_or(0, |f| f.bits[i] as i32),
            _ => 0,
        })
    }

    pub fn get_framebuffer_attachment_parameteriv(&mut self, target: u32, attachment: u32, pname: u32) -> Option<i32> {
        if self.framebuffer_target(target).is_none() {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let es3 = self.es3;
        let sizes = [
            gl::FRAMEBUFFER_ATTACHMENT_RED_SIZE,
            gl::FRAMEBUFFER_ATTACHMENT_GREEN_SIZE,
            gl::FRAMEBUFFER_ATTACHMENT_BLUE_SIZE,
            gl::FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE,
            gl::FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE,
            gl::FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE,
        ];
        let known = matches!(
            pname,
            gl::FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE
                | gl::FRAMEBUFFER_ATTACHMENT_OBJECT_NAME
                | gl::FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL
                | gl::FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE
        ) || (es3
            && (sizes.contains(&pname)
                || matches!(
                    pname,
                    gl::FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER
                        | gl::FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE
                        | gl::FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING
                )));
        let Some(fb_key) = self.target_framebuffer(target) else {
            if !es3 {
                self.record_error(GlError::InvalidOperation);
                return None;
            }
            return self.default_attachment_parameter(attachment, pname, known);
        };
        let ok_attachment = match attachment {
            gl::COLOR_ATTACHMENT0 | gl::DEPTH_ATTACHMENT | gl::STENCIL_ATTACHMENT => true,
            gl::DEPTH_STENCIL_ATTACHMENT => es3,
            a => es3 && is_color_attachment(a),
        };
        if !ok_attachment {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        if is_color_attachment(attachment) && attachment - gl::COLOR_ATTACHMENT0 >= self.caps.max_draw_buffers {
            self.record_error(GlError::InvalidOperation);
            return None;
        }
        if !known {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let fb = self.framebuffers.get(fb_key)?;
        if attachment == gl::DEPTH_STENCIL_ATTACHMENT && fb.depth != fb.stencil {
            self.record_error(GlError::InvalidOperation);
            return None;
        }
        let Some(p) = fb.point(attachment) else {
            return match pname {
                gl::FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE => Some(gl::NONE as i32),
                gl::FRAMEBUFFER_ATTACHMENT_OBJECT_NAME if es3 => Some(0),
                _ => {
                    self.record_error(if es3 { GlError::InvalidOperation } else { GlError::InvalidEnum });
                    None
                }
            };
        };
        let image_format = attached_image(&p, &self.textures, &self.renderbuffers).map(|i| i.format);
        let is_texture = matches!(p.object, AttachedObject::Texture(_));
        match pname {
            gl::FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE => {
                return Some(if is_texture { gl::TEXTURE } else { gl::RENDERBUFFER } as i32)
            }
            gl::FRAMEBUFFER_ATTACHMENT_OBJECT_NAME => {
                return Some(match p.object {
                    AttachedObject::Texture(k) => self.textures.name_of(k),
                    AttachedObject::Renderbuffer(k) => self.renderbuffers.name_of(k),
                } as i32)
            }
            p_ if sizes.contains(&p_) => {
                let i = sizes.iter().position(|s| *s == p_).unwrap();
                return Some(image_format.map_or(0, |f| f.bits[i] as i32));
            }
            gl::FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE => {
                if attachment == gl::DEPTH_STENCIL_ATTACHMENT {
                    self.record_error(GlError::InvalidOperation);
                    return None;
                }
                return Some(image_format.map_or(gl::NONE, |f| {
                    if attachment == gl::STENCIL_ATTACHMENT {
                        gl::UNSIGNED_INT
                    } else {
                        f.component_type
                    }
                }) as i32);
            }
            gl::FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING => {
                let srgb = image_format.is_some_and(|f| f.storage == StorageFormat::Rgba8Srgb);
                return Some(if srgb { gl::SRGB } else { gl::LINEAR } as i32);
            }
            _ => {}
        }
        if !is_texture {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let AttachedObject::Texture(k) = p.object else { unreachable!() };
        let target = self.textures.get(k).map_or(0, |t| t.target);
        match pname {
            gl::FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL => Some(p.level as i32),
            gl::FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE => Some(if target == gl::TEXTURE_CUBE_MAP {
                (gl::TEXTURE_CUBE_MAP_POSITIVE_X + p.layer) as i32
            } else {
                0
            }),
            gl::FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER => Some(if p.layered { p.layer as i32 } else { 0 }),
            _ => {
                self.record_error(GlError::InvalidEnum);
                None
            }
        }
    }

    fn default_attachment_parameter(&mut self, attachment: u32, pname: u32, known: bool) -> Option<i32> {
        if !matches!(attachment, gl::BACK | gl::DEPTH | gl::STENCIL) {
            self.record_error(GlError::InvalidOperation);
            return None;
        }
        if !known {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let c = self.default_fb.as_ref().map(|d| d.config);
        let present = c.is_some_and(|c| match attachment {
            gl::DEPTH => c.depth_bits > 0,
            gl::STENCIL => c.stencil_bits > 0,
            _ => true,
        });
        if pname == gl::FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE {
            return Some(if present { gl::FRAMEBUFFER_DEFAULT } else { gl::NONE } as i32);
        }
        if !present {
            if pname == gl::FRAMEBUFFER_ATTACHMENT_OBJECT_NAME {
                return Some(0);
            }
            self.record_error(GlError::InvalidOperation);
            return None;
        }
        if pname == gl::FRAMEBUFFER_ATTACHMENT_OBJECT_NAME {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let c = c.unwrap();
        let bits = match attachment {
            gl::DEPTH => [0, 0, 0, 0, c.depth_bits, 0],
            gl::STENCIL => [0, 0, 0, 0, 0, c.stencil_bits],
            _ => [c.red_bits, c.green_bits, c.blue_bits, c.alpha_bits, 0, 0],
        };
        Some(match pname {
            gl::FRAMEBUFFER_ATTACHMENT_RED_SIZE => bits[0] as i32,
            gl::FRAMEBUFFER_ATTACHMENT_GREEN_SIZE => bits[1] as i32,
            gl::FRAMEBUFFER_ATTACHMENT_BLUE_SIZE => bits[2] as i32,
            gl::FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE => bits[3] as i32,
            gl::FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE => bits[4] as i32,
            gl::FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE => bits[5] as i32,
            gl::FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE => {
                (if attachment == gl::STENCIL { gl::UNSIGNED_INT } else { gl::UNSIGNED_NORMALIZED }) as i32
            }
            gl::FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING => gl::LINEAR as i32,
            _ => {
                self.record_error(GlError::InvalidEnum);
                return None;
            }
        })
    }

    pub fn check_framebuffer_status(&mut self, target: u32) -> u32 {
        if self.framebuffer_target(target).is_none() {
            self.record_error(GlError::InvalidEnum);
            return 0;
        }
        match self.target_framebuffer(target).and_then(|k| self.framebuffers.get(k)) {
            None => gl::FRAMEBUFFER_COMPLETE,
            Some(fb) => status(fb, &self.textures, &self.renderbuffers, self.es3),
        }
    }

    pub fn draw_buffers(&mut self, n: i32, bufs: &[u32]) {
        let max = self.caps.max_draw_buffers;
        if n < 0 || n as u32 > max || bufs.len() < n as usize {
            return self.record_error(GlError::InvalidValue);
        }
        let bufs = &bufs[..n as usize];
        if bufs.iter().any(|&b| b != gl::NONE && b != gl::BACK && !is_color_attachment(b)) {
            return self.record_error(GlError::InvalidEnum);
        }
        match self.bindings.framebuffer {
            None => {
                if n != 1 || !matches!(bufs[0], gl::BACK | gl::NONE) {
                    return self.record_error(GlError::InvalidOperation);
                }
                self.default_draw_buffer = bufs[0];
            }
            Some(k) => {
                let ok = bufs
                    .iter()
                    .enumerate()
                    .all(|(i, &b)| b == gl::NONE || b == gl::COLOR_ATTACHMENT0 + i as u32);
                if !ok {
                    return self.record_error(GlError::InvalidOperation);
                }
                self.framebuffers.get_mut(k).unwrap().draw_buffers = bufs.to_vec();
            }
        }
    }

    pub fn read_buffer(&mut self, src: u32) {
        let attachment = is_color_attachment(src);
        if src != gl::NONE && src != gl::BACK && !attachment {
            return self.record_error(GlError::InvalidEnum);
        }
        match self.bindings.read_framebuffer {
            None => {
                if attachment {
                    return self.record_error(GlError::InvalidOperation);
                }
                self.default_read_buffer = src;
            }
            Some(k) => {
                if src == gl::BACK || (attachment && src - gl::COLOR_ATTACHMENT0 >= self.caps.max_draw_buffers) {
                    return self.record_error(GlError::InvalidOperation);
                }
                self.framebuffers.get_mut(k).unwrap().read_buffer = src;
            }
        }
    }

    fn invalidate_check(&mut self, target: u32, n: i32, attachments: &[u32]) {
        if self.framebuffer_target(target).is_none() {
            return self.record_error(GlError::InvalidEnum);
        }
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        let default = self.target_framebuffer(target).is_none();
        for &a in attachments.iter().take(n as usize) {
            let ok = if default {
                matches!(a, gl::COLOR | gl::DEPTH | gl::STENCIL)
            } else {
                matches!(a, gl::DEPTH_ATTACHMENT | gl::STENCIL_ATTACHMENT | gl::DEPTH_STENCIL_ATTACHMENT) || is_color_attachment(a)
            };
            if !ok {
                return self.record_error(GlError::InvalidEnum);
            }
            if !default && is_color_attachment(a) && a - gl::COLOR_ATTACHMENT0 >= self.caps.max_draw_buffers {
                return self.record_error(GlError::InvalidOperation);
            }
        }
    }

    pub fn invalidate_framebuffer(&mut self, target: u32, n: i32, attachments: &[u32]) {
        self.invalidate_check(target, n, attachments)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn invalidate_sub_framebuffer(&mut self, target: u32, n: i32, attachments: &[u32], x: i32, y: i32, width: i32, height: i32) {
        let _ = (x, y);
        self.invalidate_check(target, n, attachments);
        if width < 0 || height < 0 {
            self.record_error(GlError::InvalidValue);
        }
    }

    /// Shared body of `glClearBuffer*`: `color` for `GL_COLOR`, else depth
    /// and stencil values.
    fn clear_buffer(&mut self, buffer: u32, drawbuffer: i32, color: Option<[f64; 4]>, depth: Option<f32>, stencil: Option<i32>) {
        if drawbuffer < 0 || (buffer == gl::COLOR && drawbuffer as u32 >= self.caps.max_draw_buffers) || (buffer != gl::COLOR && drawbuffer != 0) {
            return self.record_error(GlError::InvalidValue);
        }
        let Ok(target) = self.draw_target() else {
            return self.record_error(GlError::InvalidFramebufferOperation);
        };
        if self.state.rasterizer_discard {
            return;
        }
        let Some(scissor) = self.scissor_rect(target.width, target.height) else {
            return;
        };
        let full = scissor == [0, 0, target.width, target.height];
        let s = &self.state;
        let mut ops = ClearOps {
            color_mask: s.color_mask,
            stencil_write_mask: s.stencil_front.write_mask,
            scissor,
            ..Default::default()
        };
        if let Some(v) = color {
            let i = drawbuffer as usize;
            let Some(Some(a)) = target.colors.get(i) else {
                return;
            };
            let mut m = s.color_mask;
            let mut v = v;
            if a.alpha_masked {
                v[3] = 1.0;
                m[3] = true;
            }
            ops.colors = vec![None; target.colors.len()];
            if m.iter().all(|x| *x) && full {
                ops.colors[i] = Some(ClearAspect::Full(v));
            } else if m.iter().any(|x| *x) {
                ops.colors[i] = Some(ClearAspect::Partial(v));
            }
        }
        if let Some(d) = depth {
            if target.has_depth() && s.depth_mask {
                let d = d.clamp(0.0, 1.0);
                ops.depth = Some(if full { ClearAspect::Full(d) } else { ClearAspect::Partial(d) });
            }
        }
        if let Some(st) = stencil {
            if target.has_stencil() {
                let wm = s.stencil_front.write_mask & 0xff;
                let v = (st as u32) & 0xff;
                if wm == 0xff && full {
                    ops.stencil = Some(ClearAspect::Full(v));
                } else if wm != 0 {
                    ops.stencil = Some(ClearAspect::Partial(v));
                }
            }
        }
        drop(target);
        let target = draw_target_of!(self).unwrap();
        self.gpu.clear(&target, &ops);
    }

    /// `value` holds 4 components for `GL_COLOR`, 1 for `GL_STENCIL`.
    pub fn clear_bufferiv(&mut self, buffer: u32, drawbuffer: i32, value: &[i32]) {
        match buffer {
            gl::COLOR if value.len() >= 4 => {
                let v = [value[0] as f64, value[1] as f64, value[2] as f64, value[3] as f64];
                self.clear_buffer(buffer, drawbuffer, Some(v), None, None)
            }
            gl::STENCIL if !value.is_empty() => self.clear_buffer(buffer, drawbuffer, None, None, Some(value[0])),
            gl::COLOR | gl::STENCIL => self.record_error(GlError::InvalidValue),
            _ => self.record_error(GlError::InvalidEnum),
        }
    }

    pub fn clear_bufferuiv(&mut self, buffer: u32, drawbuffer: i32, value: &[u32]) {
        match buffer {
            gl::COLOR if value.len() >= 4 => {
                let v = [value[0] as f64, value[1] as f64, value[2] as f64, value[3] as f64];
                self.clear_buffer(buffer, drawbuffer, Some(v), None, None)
            }
            gl::COLOR => self.record_error(GlError::InvalidValue),
            _ => self.record_error(GlError::InvalidEnum),
        }
    }

    /// `value` holds 4 components for `GL_COLOR`, 1 for `GL_DEPTH`.
    pub fn clear_bufferfv(&mut self, buffer: u32, drawbuffer: i32, value: &[f32]) {
        match buffer {
            gl::COLOR if value.len() >= 4 => {
                let v = [value[0] as f64, value[1] as f64, value[2] as f64, value[3] as f64];
                self.clear_buffer(buffer, drawbuffer, Some(v), None, None)
            }
            gl::DEPTH if !value.is_empty() => self.clear_buffer(buffer, drawbuffer, None, Some(value[0]), None),
            gl::COLOR | gl::DEPTH => self.record_error(GlError::InvalidValue),
            _ => self.record_error(GlError::InvalidEnum),
        }
    }

    pub fn clear_bufferfi(&mut self, buffer: u32, drawbuffer: i32, depth: f32, stencil: i32) {
        if buffer != gl::DEPTH_STENCIL {
            return self.record_error(GlError::InvalidEnum);
        }
        self.clear_buffer(buffer, drawbuffer, None, Some(depth), Some(stencil))
    }

    /// The `(format, type)` pairs `glReadPixels` accepts for a read buffer
    /// of format `f` besides the implementation-chosen one.
    fn read_pixels_ok(&self, f: &ImageFormat, format: u32, ty: u32) -> bool {
        if (format, ty) == self.implementation_read_format(f) {
            return true;
        }
        match f.kind() {
            SampleKind::Int => (format, ty) == (gl::RGBA_INTEGER, gl::INT),
            SampleKind::Uint => (format, ty) == (gl::RGBA_INTEGER, gl::UNSIGNED_INT),
            SampleKind::Float if f.component_type == gl::FLOAT => (format, ty) == (gl::RGBA, gl::FLOAT),
            SampleKind::Float => {
                (format, ty) == (gl::RGBA, gl::UNSIGNED_BYTE)
                    || (self.es3 && f.internal == gl::RGB10_A2 && (format, ty) == (gl::RGBA, gl::UNSIGNED_INT_2_10_10_10_REV))
            }
        }
    }

    /// `GL_IMPLEMENTATION_COLOR_READ_FORMAT` / `_TYPE` for a read buffer.
    pub(crate) fn implementation_read_format(&self, f: &ImageFormat) -> (u32, u32) {
        if !self.es3 {
            return (gl::RGBA, gl::UNSIGNED_BYTE);
        }
        let integer = f.kind() != SampleKind::Float;
        let format = match (f.components.color, f.components.alpha, integer) {
            (1, false, false) => gl::RED,
            (2, false, false) => gl::RG,
            (1, false, true) => gl::RED_INTEGER,
            (2, false, true) => gl::RG_INTEGER,
            (_, _, true) => gl::RGBA_INTEGER,
            _ => gl::RGBA,
        };
        let ty = match (f.storage, f.kind()) {
            (_, SampleKind::Int) => gl::INT,
            (_, SampleKind::Uint) => gl::UNSIGNED_INT,
            (StorageFormat::Rgb10a2Unorm, _) => gl::UNSIGNED_INT_2_10_10_10_REV,
            _ if f.component_type == gl::FLOAT => gl::FLOAT,
            _ => gl::UNSIGNED_BYTE,
        };
        (format, ty)
    }

    /// Validates a `glReadPixels` call and returns the read buffer's format.
    fn read_pixels_check(&mut self, width: i32, height: i32, format: u32, ty: u32) -> Option<ImageFormat> {
        if !format::is_pixel_format(format, self.es3) || format == gl::BGRA_EXT || !format::is_pixel_type(ty, self.es3) {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        if width < 0 || height < 0 {
            self.record_error(GlError::InvalidValue);
            return None;
        }
        let f = self.read_buffer_format()?;
        if !self.read_pixels_ok(&f, format, ty) {
            self.record_error(GlError::InvalidOperation);
            return None;
        }
        Some(f)
    }

    fn pack_store(&self) -> PixelStore {
        let s = &self.state;
        PixelStore {
            alignment: s.pack_alignment as usize,
            row_length: s.pack[0] as usize,
            skip_rows: s.pack[1] as usize,
            skip_pixels: s.pack[2] as usize,
            ..Default::default()
        }
    }

    /// Reads into `out`, which covers the pack layout of the rectangle.
    #[allow(clippy::too_many_arguments)]
    fn read_pixels_into(&mut self, x: i32, y: i32, width: i32, height: i32, format: u32, ty: u32, out: &mut [u8]) {
        let (w, h) = (width as usize, height as usize);
        let Some(layout) = format::client_layout(w, h, 1, format, ty, &self.pack_store()) else {
            return;
        };
        let Ok(Some(src)) = self.read_source() else {
            return;
        };
        let Some((dst_off, _, size)) = clip_rect(x, y, width, height, src.width, src.height) else {
            return;
        };
        let rgba = self.read_rgba(x, y, w, h);
        let mut px = Vec::with_capacity(16);
        for row in dst_off.1 as usize..(dst_off.1 + size.1) as usize {
            for col in dst_off.0 as usize..(dst_off.0 + size.0) as usize {
                px.clear();
                format::encode_client(format, ty, rgba[row * w + col], &mut px);
                let d = layout.offset(col, row, 0);
                if let Some(dst) = out.get_mut(d..d + px.len()) {
                    dst.copy_from_slice(&px);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn read_pixels(&mut self, x: i32, y: i32, width: i32, height: i32, format: u32, ty: u32, pixels: &mut [u8]) {
        if self.read_pixels_check(width, height, format, ty).is_none() {
            return;
        }
        let needed = format::client_layout(width as usize, height as usize, 1, format, ty, &self.pack_store()).map_or(0, |l| l.end);
        if pixels.len() < needed {
            return self.record_error(GlError::InvalidValue);
        }
        self.read_pixels_into(x, y, width, height, format, ty, pixels);
    }

    /// `glReadPixels` writing to a client address (through
    /// `ClientMemory::read_mut`) or into the bound GL_PIXEL_PACK_BUFFER.
    #[allow(clippy::too_many_arguments)]
    pub fn read_pixels_at(&mut self, x: i32, y: i32, width: i32, height: i32, format: u32, ty: u32, pixels: usize) {
        if self.read_pixels_check(width, height, format, ty).is_none() {
            return;
        }
        let Some(layout) = format::client_layout(width as usize, height as usize, 1, format, ty, &self.pack_store()) else {
            return self.record_error(GlError::InvalidValue);
        };
        if layout.end == 0 {
            return;
        }
        if let Some(key) = self.bindings.pixel_pack_buffer {
            self.pull_buffer(Some(key));
            let type_size = format::pixel_size(gl::RED, ty).unwrap_or(1).min(4);
            let len = self.buffers.get(key).unwrap().data.len();
            if self.is_mapped(Some(key)) || pixels % type_size != 0 || pixels.checked_add(layout.end).is_none_or(|e| e > len) {
                return self.record_error(GlError::InvalidOperation);
            }
            let mut out = self.buffers.get(key).unwrap().data[pixels..pixels + layout.end].to_vec();
            self.read_pixels_into(x, y, width, height, format, ty, &mut out);
            let b = self.buffers.get_mut(key).unwrap();
            b.data[pixels..pixels + layout.end].copy_from_slice(&out);
            b.mark_dirty(pixels..pixels + layout.end);
            return;
        }
        if pixels == 0 {
            return;
        }
        let mut out = vec![0u8; layout.end];
        if let Some(existing) = self.client_memory.as_ref().and_then(|m| m.read(pixels, layout.end)) {
            out.copy_from_slice(existing);
        }
        self.read_pixels_into(x, y, width, height, format, ty, &mut out);
        match self.client_memory.as_ref().and_then(|m| m.read_mut(pixels, layout.end)) {
            Some(dst) => dst.copy_from_slice(&out),
            None => self.record_error(GlError::InvalidOperation),
        }
    }

    /// `glGetInternalformativ`: the sample counts of renderbuffer formats.
    pub fn get_internalformativ(&mut self, target: u32, internalformat: u32, pname: u32) -> Option<Vec<i32>> {
        if target != gl::RENDERBUFFER {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let Some(f) = format::renderbuffer_format(internalformat, true, true).filter(|f| f.internal == internalformat || internalformat == gl::RGBA8)
        else {
            self.record_error(GlError::InvalidEnum);
            return None;
        };
        let msaa = (f.is_depth_or_stencil() || f.kind() == SampleKind::Float) && self.gpu.supports_msaa(f.storage);
        let v = match pname {
            gl::NUM_SAMPLE_COUNTS => vec![msaa as i32],
            gl::SAMPLES => {
                if msaa {
                    vec![4]
                } else {
                    Vec::new()
                }
            }
            _ => {
                self.record_error(GlError::InvalidEnum);
                return None;
            }
        };
        Some(v)
    }

    /// `glBlitFramebuffer`. Colour blits read the source on the CPU unless
    /// the copy is 1:1 between same-format images; depth and stencil blits
    /// must be 1:1.
    #[allow(clippy::too_many_arguments)]
    pub fn blit_framebuffer(
        &mut self,
        src_x0: i32,
        src_y0: i32,
        src_x1: i32,
        src_y1: i32,
        dst_x0: i32,
        dst_y0: i32,
        dst_x1: i32,
        dst_y1: i32,
        mask: u32,
        filter: u32,
    ) {
        if mask & !(gl::COLOR_BUFFER_BIT | gl::DEPTH_BUFFER_BIT | gl::STENCIL_BUFFER_BIT) != 0 {
            return self.record_error(GlError::InvalidValue);
        }
        if !matches!(filter, gl::NEAREST | gl::LINEAR) {
            return self.record_error(GlError::InvalidEnum);
        }
        if filter == gl::LINEAR && mask & (gl::DEPTH_BUFFER_BIT | gl::STENCIL_BUFFER_BIT) != 0 {
            return self.record_error(GlError::InvalidOperation);
        }
        let dst = self.draw_target().map(|t| (t.samples, t.depth_stencil_format()));
        let src_fmt = self.read_source().map(|s| s.map(|s| s.format));
        let (Ok((dst_samples, dst_ds)), Ok(src_fmt)) = (dst, src_fmt) else {
            return self.record_error(GlError::InvalidFramebufferOperation);
        };
        let read_samples = self.read_samples();
        let same_rect = (src_x0, src_y0, src_x1, src_y1) == (dst_x0, dst_y0, dst_x1, dst_y1);
        if dst_samples > 1 || (read_samples > 1 && !same_rect) {
            return self.record_error(GlError::InvalidOperation);
        }
        if mask & gl::COLOR_BUFFER_BIT != 0 {
            if let Some(sf) = &src_fmt {
                let dst_formats = self.draw_color_formats();
                for df in &dst_formats {
                    let float = |f: &ImageFormat| f.kind() == SampleKind::Float;
                    if sf.kind() != df.kind() || (filter == gl::LINEAR && !float(sf)) {
                        return self.record_error(GlError::InvalidOperation);
                    }
                    if read_samples > 1 && (sf.storage != df.storage || sf.internal != df.internal) {
                        return self.record_error(GlError::InvalidOperation);
                    }
                }
            }
        }
        let src_ds = self.read_depth_stencil_format();
        if mask & (gl::DEPTH_BUFFER_BIT | gl::STENCIL_BUFFER_BIT) != 0 && src_ds.is_some() && dst_ds.is_some() && src_ds != dst_ds {
            return self.record_error(GlError::InvalidOperation);
        }
        if mask & gl::COLOR_BUFFER_BIT != 0 && src_fmt.is_some() {
            self.blit_color([src_x0, src_y0, src_x1, src_y1], [dst_x0, dst_y0, dst_x1, dst_y1], filter);
        }
        if mask & (gl::DEPTH_BUFFER_BIT | gl::STENCIL_BUFFER_BIT) != 0 && src_ds.is_some() && dst_ds.is_some() {
            self.blit_depth_stencil([src_x0, src_y0, src_x1, src_y1], [dst_x0, dst_y0, dst_x1, dst_y1], mask);
        }
    }

    fn draw_color_formats(&self) -> Vec<ImageFormat> {
        match self.current_framebuffer() {
            None => self.default_fb.as_ref().map(default_format).into_iter().collect(),
            Some(fb) => fb
                .draw_buffers
                .iter()
                .enumerate()
                .filter(|(_, b)| **b != gl::NONE)
                .filter_map(|(i, _)| fb.colors[i])
                .filter_map(|p| attached_image(&p, &self.textures, &self.renderbuffers).map(|i| i.format))
                .collect(),
        }
    }

    fn read_depth_stencil_format(&self) -> Option<StorageFormat> {
        match self.read_framebuffer() {
            None => self.default_fb.as_ref()?.depth_stencil.as_ref().map(|t| t.format),
            Some(fb) => {
                let p = fb.depth.or(fb.stencil)?;
                attached_image(&p, &self.textures, &self.renderbuffers).map(|i| i.format.storage)
            }
        }
    }

    fn blit_color(&mut self, s: [i32; 4], d: [i32; 4], filter: u32) {
        let (tw, th) = match self.draw_target() {
            Ok(t) => (t.width, t.height),
            Err(_) => return,
        };
        let Some(scissor) = self.scissor_rect(tw, th) else { return };
        let (dx0, dx1) = (d[0].min(d[2]), d[0].max(d[2]));
        let (dy0, dy1) = (d[1].min(d[3]), d[1].max(d[3]));
        let flip_x = (s[2] < s[0]) != (d[2] < d[0]);
        let flip_y = (s[3] < s[1]) != (d[3] < d[1]);
        let (sx0, sx1) = (s[0].min(s[2]) as f64, s[0].max(s[2]) as f64);
        let (sy0, sy1) = (s[1].min(s[3]) as f64, s[1].max(s[3]) as f64);
        let x0 = dx0.max(scissor[0] as i32).max(0);
        let y0 = dy0.max(scissor[1] as i32).max(0);
        let x1 = dx1.min((scissor[0] + scissor[2]) as i32).min(tw as i32);
        let y1 = dy1.min((scissor[1] + scissor[3]) as i32).min(th as i32);
        if x1 <= x0 || y1 <= y0 || sx1 <= sx0 || sy1 <= sy0 {
            return;
        }
        let (src_data, sw, sh, src_storage) = {
            let Ok(Some(src)) = read_source_of!(self) else { return };
            let (sw, sh, storage) = (src.width, src.height, src.format.storage);
            let data = if src.texture.samples > 1 {
                let r = self.gpu.resolve_texture(src.texture);
                self.gpu.read_texture(&r, 0, 0, (0, 0), (sw, sh))
            } else {
                self.gpu.read_texture(src.texture, src.level, src.layer, (0, 0), (sw, sh))
            };
            (data, sw, sh, storage)
        };
        let scale_x = (sx1 - sx0) / (dx1 - dx0) as f64;
        let scale_y = (sy1 - sy0) / (dy1 - dy0) as f64;
        let texel = src_storage.texel_size();
        let fetch = |x: i64, y: i64| -> Option<[f64; 4]> {
            if x < 0 || y < 0 || x >= sw as i64 || y >= sh as i64 {
                return None;
            }
            let o = (y as usize * sw as usize + x as usize) * texel;
            let mut v = src_storage.decode(&src_data[o..o + texel]);
            if src_storage == StorageFormat::Rgba8Srgb {
                for c in &mut v[..3] {
                    *c = srgb_to_linear(*c);
                }
            }
            Some(v)
        };
        let (w, h) = ((x1 - x0) as u32, (y1 - y0) as u32);
        let mut pixels: Vec<Option<[f64; 4]>> = Vec::with_capacity((w * h) as usize);
        for y in y0..y1 {
            for x in x0..x1 {
                let mut u = (x - dx0) as f64 + 0.5;
                let mut v = (y - dy0) as f64 + 0.5;
                if flip_x {
                    u = (dx1 - dx0) as f64 - u;
                }
                if flip_y {
                    v = (dy1 - dy0) as f64 - v;
                }
                let sx = sx0 + u * scale_x;
                let sy = sy0 + v * scale_y;
                if sx < 0.0 || sy < 0.0 || sx >= sw as f64 || sy >= sh as f64 {
                    pixels.push(None);
                    continue;
                }
                pixels.push(if filter == gl::LINEAR {
                    let fx = sx - 0.5;
                    let fy = sy - 0.5;
                    let (ix, iy) = (fx.floor() as i64, fy.floor() as i64);
                    let (ax, ay) = (fx - fx.floor(), fy - fy.floor());
                    let c = |x: i64, y: i64| fetch(x.clamp(0, sw as i64 - 1), y.clamp(0, sh as i64 - 1)).unwrap_or_default();
                    let mut out = [0.0; 4];
                    for (i, o) in out.iter_mut().enumerate() {
                        let top = c(ix, iy)[i] * (1.0 - ax) + c(ix + 1, iy)[i] * ax;
                        let bottom = c(ix, iy + 1)[i] * (1.0 - ax) + c(ix + 1, iy + 1)[i] * ax;
                        *o = top * (1.0 - ay) + bottom * ay;
                    }
                    Some(out)
                } else {
                    fetch(sx.floor() as i64, sy.floor() as i64)
                });
            }
        }
        let mask = self.state.color_mask;
        let needs_existing = pixels.iter().any(|p| p.is_none()) || !mask.iter().all(|m| *m);
        let target = draw_target_of!(self).unwrap();
        for a in target.colors.iter().flatten() {
            let fmt = a.texture.format;
            let fmt_texel = fmt.texel_size();
            let existing = (needs_existing || a.alpha_masked)
                .then(|| self.gpu.read_texture(a.texture, a.level, a.layer, (x0 as u32, y0 as u32), (w, h)));
            let mut out = Vec::with_capacity((w * h) as usize * fmt_texel);
            for (i, p) in pixels.iter().enumerate() {
                let old = existing.as_ref().map(|e| fmt.decode(&e[i * fmt_texel..(i + 1) * fmt_texel]));
                let p = p.map(|mut p| {
                    if fmt == StorageFormat::Rgba8Srgb {
                        for c in &mut p[..3] {
                            *c = linear_to_srgb(*c);
                        }
                    }
                    p
                });
                let v = match (&p, old) {
                    (Some(p), Some(o)) => {
                        let mut v = *p;
                        for c in 0..4 {
                            if !mask[c] || (c == 3 && a.alpha_masked) {
                                v[c] = o[c];
                            }
                        }
                        v
                    }
                    (Some(p), None) => *p,
                    (None, Some(o)) => o,
                    (None, None) => [0.0; 4],
                };
                fmt.encode(v, &mut out);
            }
            self.gpu.write_texture(a.texture, a.level, (x0 as u32, y0 as u32, a.layer), (w, h, 1), &out);
        }
    }

    fn blit_depth_stencil(&mut self, s: [i32; 4], d: [i32; 4], mask: u32) {
        let src = match self.bindings.read_framebuffer.and_then(|k| self.framebuffers.get(k)) {
            None => self.default_fb.as_ref().and_then(|d| d.depth_stencil.as_ref()).map(|t| (t, 0, 0)),
            Some(fb) => fb
                .depth
                .or(fb.stencil)
                .and_then(|p| attached_image(&p, &self.textures, &self.renderbuffers))
                .and_then(|i| i.location),
        };
        let Ok(target) = draw_target_of!(self) else { return };
        let dst = target.depth_stencil.map(|a| (a.texture, a.level, a.layer));
        let (Some((st, sl, slayer)), Some((dt, dl, dlayer))) = (src, dst) else { return };
        if st.id == dt.id {
            return;
        }
        let bounds = [d[0].min(d[2]), d[1].min(d[3]), d[0].max(d[2]), d[1].max(d[3])];
        let Some(scissor) = self.scissor_rect(target.width, target.height) else { return };
        let x0 = bounds[0].max(scissor[0] as i32);
        let y0 = bounds[1].max(scissor[1] as i32);
        let x1 = bounds[2].min((scissor[0] + scissor[2]) as i32);
        let y1 = bounds[3].min((scissor[1] + scissor[3]) as i32);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let blit = crate::backend::DsBlit {
            src_rect: s.map(|v| v as f32),
            dst_rect: d.map(|v| v as f32),
            scissor: [x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32],
            depth: mask & gl::DEPTH_BUFFER_BIT != 0 && target.has_depth(),
            stencil: mask & gl::STENCIL_BUFFER_BIT != 0 && target.has_stencil(),
        };
        self.gpu.blit_depth_stencil(st, sl, slayer, dt, dl, dlayer, &blit);
    }
}

fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c < 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}
