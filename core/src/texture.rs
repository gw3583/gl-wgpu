use crate::hash::FxHashMap;

use crate::backend::types::{Channel, IncompleteKind, SamplerKey, TexDim, IDENTITY_SWIZZLE};
use crate::backend::{Gpu, GpuTexture};
use crate::format::{self, ClientLayout, ImageFormat, PixelStore, SampleKind};
use crate::gl;
use crate::sampler::SamplerParams;
use crate::store::Key;
use crate::{Context, GlError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LevelImage {
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D image or layer count of an array image; 1 otherwise.
    pub depth: u32,
    pub format: ImageFormat,
}

impl LevelImage {
    fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0 || self.depth == 0
    }
}

/// A GL texture object.
///
/// Every defined image with a non-zero size lives either in `storage`, a
/// wgpu texture with a mip chain whose mip 0 is GL level `storage_base`, or,
/// when it does not fit there (wrong size or format for its level), in its
/// own single-level texture in `orphans`. Sampling a complete texture moves
/// the images it needs into a storage texture that matches them.
pub(crate) struct Texture {
    pub target: u32,
    pub sampler: SamplerParams,
    pub params: Es3Params,
    /// `[face][level]`.
    pub images: Vec<Vec<Option<LevelImage>>>,
    pub storage: Option<GpuTexture>,
    pub storage_base: u32,
    pub orphans: FxHashMap<(u32, u32), GpuTexture>,
}

/// Texture parameters added by ES 3.0 that sampler objects do not have.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Es3Params {
    pub base_level: u32,
    pub max_level: u32,
    pub swizzle: [u32; 4],
    /// `glTexStorage*` levels; `None` while the format is mutable.
    pub immutable_levels: Option<u32>,
}

impl Default for Es3Params {
    fn default() -> Self {
        Es3Params {
            base_level: 0,
            max_level: 1000,
            swizzle: [gl::RED, gl::GREEN, gl::BLUE, gl::ALPHA],
            immutable_levels: None,
        }
    }
}

pub(crate) fn face_index(target: u32) -> Option<u32> {
    match target {
        gl::TEXTURE_2D => Some(0),
        gl::TEXTURE_CUBE_MAP_POSITIVE_X..=gl::TEXTURE_CUBE_MAP_NEGATIVE_Z => {
            Some(target - gl::TEXTURE_CUBE_MAP_POSITIVE_X)
        }
        _ => None,
    }
}

fn mip_count(w: u32, h: u32) -> u32 {
    32 - w.max(h).max(1).leading_zeros()
}

fn is_pot(v: u32) -> bool {
    v.is_power_of_two()
}

fn uses_mipmaps(min_filter: u32) -> bool {
    !matches!(min_filter, gl::NEAREST | gl::LINEAR)
}

/// Where a texture image's texels are: texture, mip and first layer.
pub(crate) type Location<'a> = (&'a GpuTexture, u32, u32);

impl Texture {
    pub(crate) fn new(target: u32) -> Self {
        let faces = if target == gl::TEXTURE_CUBE_MAP { 6 } else { 1 };
        Texture {
            target,
            sampler: SamplerParams::default(),
            params: Es3Params::default(),
            images: vec![Vec::new(); faces],
            storage: None,
            storage_base: 0,
            orphans: Default::default(),
        }
    }

    pub fn is_3d(&self) -> bool {
        self.target == gl::TEXTURE_3D
    }

    fn is_layered(&self) -> bool {
        matches!(self.target, gl::TEXTURE_3D | gl::TEXTURE_2D_ARRAY)
    }

    pub fn image(&self, face: u32, level: u32) -> Option<LevelImage> {
        self.images.get(face as usize)?.get(level as usize).copied().flatten()
    }

    fn set_image(&mut self, face: u32, level: u32, image: Option<LevelImage>) {
        let levels = &mut self.images[face as usize];
        if levels.len() <= level as usize {
            levels.resize(level as usize + 1, None);
        }
        levels[level as usize] = image;
    }

    fn mips_for(&self, image: &LevelImage) -> u32 {
        if self.is_3d() {
            32 - image.width.max(image.height).max(image.depth).max(1).leading_zeros()
        } else {
            mip_count(image.width, image.height)
        }
    }

    fn fits(&self, s: &GpuTexture, base: u32, face: u32, level: u32, image: &LevelImage) -> bool {
        if s.format != image.format.storage || level < base || level - base >= s.levels {
            return false;
        }
        let (w, h, d) = s.level_extent(level - base);
        if (w, h) != (image.width, image.height) {
            return false;
        }
        if self.is_layered() {
            d == image.depth
        } else {
            image.depth == 1 && face < s.layers
        }
    }

    fn fits_storage(&self, face: u32, level: u32, image: &LevelImage) -> bool {
        self.storage
            .as_ref()
            .is_some_and(|s| self.fits(s, self.storage_base, face, level, image))
    }

    /// The wgpu texture, mip level and first layer holding an image's texels.
    pub fn location(&self, face: u32, level: u32) -> Option<Location<'_>> {
        if let Some(t) = self.orphans.get(&(face, level)) {
            return Some((t, 0, 0));
        }
        let image = self.image(face, level)?;
        if image.is_empty() || !self.fits_storage(face, level, &image) {
            return None;
        }
        let layer = if self.target == gl::TEXTURE_CUBE_MAP { face } else { 0 };
        Some((self.storage.as_ref().unwrap(), level - self.storage_base, layer))
    }

    fn layers_of(&self, image: &LevelImage) -> u32 {
        match self.target {
            gl::TEXTURE_CUBE_MAP => 6,
            gl::TEXTURE_3D | gl::TEXTURE_2D_ARRAY => image.depth,
            _ => 1,
        }
    }

    fn create_orphan(&self, gpu: &mut Gpu, image: &LevelImage) -> GpuTexture {
        let layers = if self.is_layered() { image.depth } else { 1 };
        gpu.create_texture_ext(image.format.storage, image.width, image.height, layers, 1, self.is_3d(), 1)
    }

    /// Replaces the storage texture with one whose mip 0 is GL level
    /// `base_level` with `base`'s size and format, keeping every other
    /// image's texels.
    fn reallocate(&mut self, gpu: &mut Gpu, base_level: u32, base: &LevelImage, levels: Option<u32>) {
        let layers = self.layers_of(base);
        let levels = levels.unwrap_or_else(|| self.mips_for(base));
        let new = gpu.create_texture_ext(base.format.storage, base.width, base.height, layers, levels, self.is_3d(), 1);
        let old_base = self.storage_base;
        if let Some(old) = self.storage.take() {
            gpu.release_texture(old.id);
            for face in 0..self.images.len() as u32 {
                for level in 0..self.images[face as usize].len() as u32 {
                    let Some(img) = self.image(face, level) else {
                        continue;
                    };
                    if self.orphans.contains_key(&(face, level))
                        || img.is_empty()
                        || !self.fits(&old, old_base, face, level, &img)
                    {
                        continue;
                    }
                    let cube = self.target == gl::TEXTURE_CUBE_MAP;
                    let z = if cube { face } else { 0 };
                    let size = (img.width, img.height, if self.is_layered() { img.depth } else { 1 });
                    if self.fits(&new, base_level, face, level, &img) {
                        gpu.copy_texture(&old, level - old_base, (0, 0, z), &new, level - base_level, (0, 0, z), size);
                    } else {
                        let o = self.create_orphan(gpu, &img);
                        gpu.copy_texture(&old, level - old_base, (0, 0, z), &o, 0, (0, 0, 0), size);
                        self.orphans.insert((face, level), o);
                    }
                }
            }
        }
        self.storage = Some(new);
        self.storage_base = base_level;
    }

    /// Defines an image and stores `data` (tightly packed texels in the
    /// storage encoding, or `None` for undefined contents) as its texels.
    pub fn define(&mut self, gpu: &mut Gpu, face: u32, level: u32, image: LevelImage, data: Option<&[u8]>) {
        if let Some(o) = self.orphans.remove(&(face, level)) {
            gpu.release_texture(o.id);
        }
        self.set_image(face, level, Some(image));
        if image.is_empty() {
            return;
        }
        let base = self.params.base_level;
        if !self.fits_storage(face, level, &image) && (level == base || self.storage.is_none()) {
            self.reallocate(gpu, level, &image, None);
        }
        let fill;
        let data = match data {
            Some(d) => Some(d),
            None if image.format.storage.is_color() => {
                let mut texel = Vec::new();
                image.format.storage.encode([0.0, 0.0, 0.0, 1.0], &mut texel);
                fill = texel.repeat((image.width * image.height * image.depth) as usize);
                Some(&fill[..])
            }
            None => None,
        };
        let size = (image.width, image.height, image.depth);
        if self.fits_storage(face, level, &image) {
            if let Some(d) = data {
                let s = self.storage.as_ref().unwrap();
                let z = if self.target == gl::TEXTURE_CUBE_MAP { face } else { 0 };
                gpu.write_texture(s, level - self.storage_base, (0, 0, z), size, d);
            }
        } else {
            let o = self.create_orphan(gpu, &image);
            if let Some(d) = data {
                gpu.write_texture(&o, 0, (0, 0, 0), size, d);
            }
            self.orphans.insert((face, level), o);
        }
    }

    fn effective_levels(&self) -> (u32, u32) {
        let p = self.params;
        match p.immutable_levels {
            Some(n) => {
                let base = p.base_level.min(n - 1);
                (base, p.max_level.clamp(base, n - 1))
            }
            None => (p.base_level, p.max_level),
        }
    }

    /// The first level and number of levels sampling uses with `sampler`, or
    /// `None` if the texture is incomplete (ES 3.0 section 3.8.13; with
    /// `es2_rules`, ES 2.0 section 3.7.10).
    pub fn completeness(&self, sampler: &SamplerParams, es2_rules: bool) -> Option<(u32, u32)> {
        let (base_level, max_level) = if es2_rules { (0, 1000) } else { self.effective_levels() };
        if base_level > max_level {
            return None;
        }
        let base = self.image(0, base_level)?;
        if base.is_empty() {
            return None;
        }
        let cube = self.target == gl::TEXTURE_CUBE_MAP;
        if cube {
            if base.width != base.height {
                return None;
            }
            for face in 1..6 {
                if self.image(face, base_level) != Some(base) {
                    return None;
                }
            }
        }
        let mips = uses_mipmaps(sampler.min_filter);
        if es2_rules
            && (!is_pot(base.width) || !is_pot(base.height))
            && (mips || sampler.wrap_s != gl::CLAMP_TO_EDGE || sampler.wrap_t != gl::CLAMP_TO_EDGE)
        {
            return None;
        }
        let f = base.format;
        let depth_compare = f.storage.has_depth() && sampler.compare_mode != gl::NONE;
        let filterable = f.filterable || depth_compare || es2_rules;
        if !filterable
            && (sampler.mag_filter != gl::NEAREST
                || !matches!(sampler.min_filter, gl::NEAREST | gl::NEAREST_MIPMAP_NEAREST))
        {
            return None;
        }
        if !mips {
            return Some((base_level, 1));
        }
        let q = (base_level + self.mips_for(&base) - 1).min(max_level);
        for face in 0..self.images.len() as u32 {
            for level in base_level + 1..=q {
                let img = self.image(face, level)?;
                let i = level - base_level;
                let expected_depth = if self.is_3d() { (base.depth >> i).max(1) } else { base.depth };
                if img.format != base.format
                    || img.width != (base.width >> i).max(1)
                    || img.height != (base.height >> i).max(1)
                    || img.depth != expected_depth
                {
                    return None;
                }
            }
        }
        Some((base_level, q - base_level + 1))
    }

    fn storage_fits(&self, base: u32, levels: u32) -> bool {
        let base_image = self.image(0, base).unwrap();
        self.fits_storage(0, base, &base_image)
            && self.storage.as_ref().is_some_and(|s| s.levels - (base - self.storage_base) >= levels)
    }

    /// Whether `consolidate` has anything to do.
    pub fn needs_consolidate(&self, base: u32, levels: u32) -> bool {
        !self.orphans.is_empty() || !self.storage_fits(base, levels)
    }

    /// Moves levels `base..base + levels` into one storage texture.
    pub fn consolidate(&mut self, gpu: &mut Gpu, base: u32, levels: u32) {
        let base_image = self.image(0, base).unwrap();
        let fits = self.storage_fits(base, levels);
        if !fits {
            self.reallocate(gpu, base, &base_image, None);
        }
        let cube = self.target == gl::TEXTURE_CUBE_MAP;
        for face in 0..self.images.len() as u32 {
            for level in base..base + levels {
                if let Some(o) = self.orphans.remove(&(face, level)) {
                    let s = self.storage.as_ref().unwrap();
                    let size = (o.width, o.height, o.layers);
                    let z = if cube { face } else { 0 };
                    gpu.copy_texture(&o, 0, (0, 0, 0), s, level - self.storage_base, (0, 0, z), size);
                    gpu.release_texture(o.id);
                }
            }
        }
    }

    pub fn release_all(&mut self, gpu: &mut Gpu) {
        for t in self.storage.take().into_iter().chain(self.orphans.drain().map(|(_, t)| t)) {
            gpu.release_texture(t.id);
        }
    }
}

/// The sampler state for drawing: `sampler`'s, with compare enabled only for
/// depth textures.
pub(crate) fn sampler_key(p: &SamplerParams, shadow: bool) -> SamplerKey {
    SamplerKey {
        min_filter: p.min_filter,
        mag_filter: p.mag_filter,
        wrap_s: p.wrap_s,
        wrap_t: p.wrap_t,
        wrap_r: p.wrap_r,
        min_lod_bits: p.min_lod.to_bits(),
        max_lod_bits: p.max_lod.to_bits(),
        compare: if shadow { p.compare_func } else { 0 },
    }
}

fn target_slot(target: u32, es3: bool) -> Option<usize> {
    match target {
        gl::TEXTURE_2D => Some(0),
        gl::TEXTURE_CUBE_MAP => Some(1),
        gl::TEXTURE_3D if es3 => Some(2),
        gl::TEXTURE_2D_ARRAY if es3 => Some(3),
        _ => None,
    }
}

/// Where the pixels of an upload come from.
#[derive(Clone, Copy)]
pub(crate) enum PixelSource<'a> {
    /// The ES 2.0 style entry points: client data already in a slice.
    Slice(Option<&'a [u8]>),
    /// A client address or, with an unpack buffer bound, an offset into it.
    At(usize),
}

/// Upload data checked by `Context::unpack_source`.
enum UnpackSource<'a> {
    /// An offset into an unpack buffer.
    Buffer(Key, usize),
    Client(usize),
    Slice(&'a [u8]),
}

/// The first `len` bytes of `src`. Takes the context's fields rather than
/// the context so that the texture and the GPU stay borrowable.
fn unpack_bytes<'s>(
    src: &UnpackSource<'s>,
    buffers: &'s crate::store::Store<crate::buffer::Buffer>,
    memory: &'s Option<Box<dyn crate::context::ClientMemory>>,
    len: usize,
) -> &'s [u8] {
    match *src {
        UnpackSource::Buffer(key, offset) => &buffers.get(key).unwrap().data[offset..offset + len],
        UnpackSource::Client(address) => memory.as_ref().and_then(|m| m.read(address, len)).unwrap_or(&[]),
        UnpackSource::Slice(p) => &p[..len],
    }
}

/// Larger conversion buffers are freed after the upload.
const MAX_KEPT_SCRATCH: usize = 16 << 20;

/// Checks the ES 3.0 rules for copying from a read buffer of format `src`
/// into an image of format `dst`.
fn copy_compatible(src: &ImageFormat, dst: &ImageFormat, es3: bool) -> bool {
    let c = dst.components;
    let src_rgb = src.components.color;
    let comps_ok = (!c.alpha || src.components.alpha)
        && (c.color as u32 <= src_rgb as u32)
        && (!c.luminance || src_rgb >= 1);
    if !es3 {
        return comps_ok;
    }
    let float = |f: &ImageFormat| f.component_type == gl::FLOAT;
    let srgb = |f: &ImageFormat| f.storage == format::StorageFormat::Rgba8Srgb;
    comps_ok && src.kind() == dst.kind() && float(src) == float(dst) && srgb(src) == srgb(dst)
}

impl Context {
    /// The texture bound to `target` on the active unit.
    pub(crate) fn bound_texture(&self, target: u32) -> Option<Key> {
        self.bindings.textures[self.bindings.active_texture as usize][target_slot(target, self.es3)?]
    }

    fn max_level_size(&self, target: u32) -> u32 {
        match target {
            gl::TEXTURE_2D | gl::TEXTURE_2D_ARRAY => self.caps.max_texture_size,
            gl::TEXTURE_3D => self.caps.max_3d_texture_size,
            _ => self.caps.max_cube_map_size,
        }
    }

    fn check_level(&mut self, target: u32, level: i32) -> bool {
        let max = self.max_level_size(target);
        if level < 0 || level as u32 >= mip_count(max, max) {
            self.record_error(GlError::InvalidValue);
            return false;
        }
        true
    }

    fn check_level_size(&mut self, target: u32, level: i32, width: i32, height: i32, depth: i32) -> bool {
        if !self.check_level(target, level) {
            return false;
        }
        let max = self.max_level_size(target) >> level;
        let max_depth = match target {
            gl::TEXTURE_3D => max,
            gl::TEXTURE_2D_ARRAY => self.caps.max_array_texture_layers,
            _ => 1,
        };
        if width < 0
            || height < 0
            || depth < 0
            || width as u32 > max
            || height as u32 > max
            || depth as u32 > max_depth
        {
            self.record_error(GlError::InvalidValue);
            return false;
        }
        if face_index(target).is_some_and(|f| target != gl::TEXTURE_2D || f != 0) && width != height {
            self.record_error(GlError::InvalidValue);
            return false;
        }
        true
    }

    /// Resolves a 2D image target (`GL_TEXTURE_2D` or a cube face) or, with
    /// `layered`, `GL_TEXTURE_3D` / `GL_TEXTURE_2D_ARRAY`, to the bound
    /// texture and face. Records `GL_INVALID_ENUM` for other targets.
    fn image_target(&mut self, target: u32, layered: bool) -> Option<(Key, u32)> {
        let (bind, face) = if layered {
            match target {
                gl::TEXTURE_3D | gl::TEXTURE_2D_ARRAY if self.es3 => (target, 0),
                _ => {
                    self.record_error(GlError::InvalidEnum);
                    return None;
                }
            }
        } else {
            let Some(face) = face_index(target) else {
                self.record_error(GlError::InvalidEnum);
                return None;
            };
            (if target == gl::TEXTURE_2D { gl::TEXTURE_2D } else { gl::TEXTURE_CUBE_MAP }, face)
        };
        match self.bound_texture(bind) {
            Some(k) => Some((k, face)),
            None => {
                self.record_error(GlError::InvalidOperation);
                None
            }
        }
    }

    pub(crate) fn unpack_store(&self, layered: bool) -> PixelStore {
        let s = &self.state;
        PixelStore {
            alignment: s.unpack_alignment as usize,
            row_length: s.unpack[0] as usize,
            skip_rows: s.unpack[1] as usize,
            skip_pixels: s.unpack[2] as usize,
            image_height: if layered { s.unpack[3] as usize } else { 0 },
            skip_images: if layered { s.unpack[4] as usize } else { 0 },
        }
    }

    /// Fetches upload data: the client bytes or unpack buffer contents
    /// covering `layout`. `Ok(None)` for no data. Records the GL error.
    pub(crate) fn fetch_unpack(&mut self, source: PixelSource, layout: &ClientLayout, type_size: usize) -> Result<Option<Vec<u8>>, ()> {
        let src = self.unpack_source(source, layout, type_size)?;
        Ok(src.map(|s| unpack_bytes(&s, &self.buffers, &self.client_memory, layout.end).to_vec()))
    }

    /// Validates an upload source as `fetch_unpack` does, without copying
    /// its bytes; `unpack_bytes` reads them.
    fn unpack_source<'a>(&mut self, source: PixelSource<'a>, layout: &ClientLayout, type_size: usize) -> Result<Option<UnpackSource<'a>>, ()> {
        let unpack_buffer = self.bindings.pixel_unpack_buffer.filter(|_| self.es3);
        match source {
            PixelSource::At(offset) if unpack_buffer.is_some() => {
                let key = unpack_buffer.unwrap();
                self.pull_buffer(Some(key));
                if self.is_mapped(Some(key)) || offset % type_size.max(1) != 0 {
                    self.record_error(GlError::InvalidOperation);
                    return Err(());
                }
                let data = &self.buffers.get(key).unwrap().data;
                if offset.checked_add(layout.end).is_none_or(|e| e > data.len()) {
                    self.record_error(GlError::InvalidOperation);
                    return Err(());
                }
                Ok(Some(UnpackSource::Buffer(key, offset)))
            }
            PixelSource::At(0) => Ok(None),
            PixelSource::At(address) => {
                if layout.end == 0 {
                    return Ok(None);
                }
                if self.client_memory.as_ref().and_then(|m| m.read(address, layout.end)).is_none() {
                    self.record_error(GlError::InvalidOperation);
                    return Err(());
                }
                Ok(Some(UnpackSource::Client(address)))
            }
            PixelSource::Slice(None) => Ok(None),
            PixelSource::Slice(Some(p)) => {
                if p.len() < layout.end {
                    self.record_error(GlError::InvalidValue);
                    return Err(());
                }
                Ok(Some(UnpackSource::Slice(p)))
            }
        }
    }

    pub fn active_texture(&mut self, texture: u32) {
        let unit = texture.wrapping_sub(gl::TEXTURE0);
        if unit >= self.caps.max_combined_texture_units {
            return self.record_error(GlError::InvalidEnum);
        }
        self.bindings.active_texture = unit;
    }

    pub fn gen_textures(&mut self, n: i32, textures: &mut [u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for t in textures.iter_mut().take(n as usize) {
            *t = self.textures.gen_name();
        }
    }

    pub fn bind_texture(&mut self, target: u32, texture: u32) {
        let Some(slot) = target_slot(target, self.es3) else {
            return self.record_error(GlError::InvalidEnum);
        };
        let key = if texture == 0 {
            Some(self.default_textures[slot])
        } else {
            if let Some(t) = self.textures.by_name(texture) {
                if t.target != target {
                    return self.record_error(GlError::InvalidOperation);
                }
            }
            Some(self.textures.get_or_create(texture, || Texture::new(target)))
        };
        let unit = self.bindings.active_texture as usize;
        self.bindings.textures[unit][slot] = key;
    }

    pub fn is_texture(&mut self, texture: u32) -> bool {
        self.textures.is_object(texture)
    }

    pub fn delete_textures(&mut self, n: i32, textures: &[u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for &name in textures.iter().take(n as usize) {
            if name == 0 {
                continue;
            }
            if let Some(key) = self.textures.key(name) {
                for unit in &mut self.bindings.textures {
                    for (b, d) in unit.iter_mut().zip(self.default_textures) {
                        if *b == Some(key) {
                            *b = Some(d);
                        }
                    }
                }
                self.detach_from_bound_framebuffers(crate::framebuffer::AttachedObject::Texture(key));
                // Attachments of unbound framebuffers keep the texture alive.
                if !self.textures.is_referenced(key) {
                    if let Some(t) = self.textures.get_mut(key) {
                        t.release_all(&mut self.gpu);
                    }
                }
            }
            self.textures.delete_name(name);
        }
    }

    /// Shared body of `glTexImage2D` and `glTexImage3D`.
    #[allow(clippy::too_many_arguments)]
    fn tex_image(
        &mut self,
        target: u32,
        level: i32,
        internalformat: i32,
        size: (i32, i32, i32),
        border: i32,
        format: u32,
        ty: u32,
        pixels: PixelSource,
        layered: bool,
    ) {
        let target_ok = if layered {
            matches!(target, gl::TEXTURE_3D | gl::TEXTURE_2D_ARRAY)
        } else {
            face_index(target).is_some()
        };
        if !target_ok {
            return self.record_error(GlError::InvalidEnum);
        }
        if !format::is_pixel_format(format, self.es3) || !format::is_pixel_type(ty, self.es3) {
            return self.record_error(GlError::InvalidEnum);
        }
        let (width, height, depth) = size;
        if !self.check_level_size(target, level, width, height, depth) {
            return;
        }
        if border != 0 {
            return self.record_error(GlError::InvalidValue);
        }
        if target == gl::TEXTURE_3D && matches!(format, gl::DEPTH_COMPONENT | gl::DEPTH_STENCIL) {
            return self.record_error(GlError::InvalidOperation);
        }
        // EXT_texture_format_BGRA8888 also accepts the sized BGRA8_EXT.
        let internal = match internalformat as u32 {
            gl::BGRA8_EXT => gl::BGRA_EXT,
            i => i,
        };
        let image_format = match format::texture_format(internal, format, ty, self.es3) {
            Ok(f) => f,
            Err(e) => return self.record_error(e),
        };
        if target == gl::TEXTURE_3D && image_format.is_depth_or_stencil() {
            return self.record_error(GlError::InvalidOperation);
        }
        let Some((key, face)) = self.image_target(target, layered) else {
            return;
        };
        if self.textures.get(key).unwrap().params.immutable_levels.is_some() {
            return self.record_error(GlError::InvalidOperation);
        }
        let (w, h, d) = (width as usize, height as usize, depth as usize);
        let store = self.unpack_store(layered);
        let Some(layout) = format::client_layout(w, h, d, format, ty, &store) else {
            return self.record_error(GlError::InvalidValue);
        };
        let Ok(src) = self.unpack_source(pixels, &layout, type_size(ty)) else {
            return;
        };
        if let Some(s) = &src {
            let bytes = unpack_bytes(s, &self.buffers, &self.client_memory, layout.end);
            format::unpack_into(bytes, &layout, (w, h, d), format, ty, &image_format, &mut self.upload_scratch);
        }
        let image = LevelImage {
            width: width as u32,
            height: height as u32,
            depth: depth as u32,
            format: image_format,
        };
        let t = self.textures.get_mut(key).unwrap();
        t.define(&mut self.gpu, face, level as u32, image, src.as_ref().map(|_| &self.upload_scratch[..]));
        self.trim_upload_scratch();
    }

    fn trim_upload_scratch(&mut self) {
        if self.upload_scratch.capacity() > MAX_KEPT_SCRATCH {
            self.upload_scratch = Vec::new();
        }
    }

    /// Shared body of `glTexSubImage2D` and `glTexSubImage3D`.
    #[allow(clippy::too_many_arguments)]
    fn tex_sub_image(
        &mut self,
        target: u32,
        level: i32,
        offset: (i32, i32, i32),
        size: (i32, i32, i32),
        format: u32,
        ty: u32,
        pixels: PixelSource,
        layered: bool,
    ) {
        let target_ok = if layered {
            matches!(target, gl::TEXTURE_3D | gl::TEXTURE_2D_ARRAY)
        } else {
            face_index(target).is_some()
        };
        if !target_ok {
            return self.record_error(GlError::InvalidEnum);
        }
        if !format::is_pixel_format(format, self.es3) || !format::is_pixel_type(ty, self.es3) {
            return self.record_error(GlError::InvalidEnum);
        }
        if !self.check_level(target, level) {
            return;
        }
        let (width, height, depth) = size;
        if offset.0 < 0 || offset.1 < 0 || offset.2 < 0 || width < 0 || height < 0 || depth < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        let Some((key, face)) = self.image_target(target, layered) else {
            return;
        };
        let Some(image) = self.textures.get(key).unwrap().image(face, level as u32) else {
            return self.record_error(GlError::InvalidOperation);
        };
        if offset.0 as i64 + width as i64 > image.width as i64
            || offset.1 as i64 + height as i64 > image.height as i64
            || offset.2 as i64 + depth as i64 > image.depth as i64
        {
            return self.record_error(GlError::InvalidValue);
        }
        if format::is_compressed(image.format.internal) || !format::sub_image_compatible(&image.format, format, ty) {
            return self.record_error(GlError::InvalidOperation);
        }
        let (w, h, d) = (width as usize, height as usize, depth as usize);
        let store = self.unpack_store(layered);
        let Some(layout) = format::client_layout(w, h, d, format, ty, &store) else {
            return self.record_error(GlError::InvalidValue);
        };
        let Ok(src) = self.unpack_source(pixels, &layout, type_size(ty)) else {
            return;
        };
        if w == 0 || h == 0 || d == 0 {
            return;
        }
        let Some(src) = src else {
            return;
        };
        let t = self.textures.get(key).unwrap();
        let Some((gt, l, layer)) = t.location(face, level as u32) else {
            return;
        };
        let origin = (offset.0 as u32, offset.1 as u32, offset.2 as u32 + layer);
        let size = (w as u32, h as u32, d as u32);
        let bytes = unpack_bytes(&src, &self.buffers, &self.client_memory, layout.end);
        if format::unpack_is_copy(&layout, (w, h, d), format, ty, &image.format) {
            let pitch = (layout.row_pitch as u32, format::unpack_rows_per_image(&layout, h, d) as u32);
            self.gpu.write_texture_strided(gt, l, origin, size, pitch, &bytes[layout.start..layout.end]);
        } else {
            format::unpack_into(bytes, &layout, (w, h, d), format, ty, &image.format, &mut self.upload_scratch);
            self.gpu.write_texture(gt, l, origin, size, &self.upload_scratch);
            self.trim_upload_scratch();
        }
    }

    fn write_image_region(&mut self, key: Key, face: u32, level: u32, origin: (u32, u32, u32), size: (u32, u32, u32), data: &[u8]) {
        let t = self.textures.get(key).unwrap();
        if let Some((gt, l, layer)) = t.location(face, level) {
            let origin = (origin.0, origin.1, origin.2 + layer);
            self.gpu.write_texture(gt, l, origin, size, data);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tex_image_2d(
        &mut self,
        target: u32,
        level: i32,
        internalformat: i32,
        width: i32,
        height: i32,
        border: i32,
        format: u32,
        ty: u32,
        pixels: Option<&[u8]>,
    ) {
        self.tex_image(target, level, internalformat, (width, height, 1), border, format, ty, PixelSource::Slice(pixels), false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tex_sub_image_2d(
        &mut self,
        target: u32,
        level: i32,
        xoffset: i32,
        yoffset: i32,
        width: i32,
        height: i32,
        format: u32,
        ty: u32,
        pixels: &[u8],
    ) {
        self.tex_sub_image(target, level, (xoffset, yoffset, 0), (width, height, 1), format, ty, PixelSource::Slice(Some(pixels)), false)
    }

    /// `glTexImage2D` taking a client address or unpack buffer offset
    /// (ES 3.0 callers should use these `_at` forms).
    #[allow(clippy::too_many_arguments)]
    pub fn tex_image_2d_at(
        &mut self,
        target: u32,
        level: i32,
        internalformat: i32,
        width: i32,
        height: i32,
        border: i32,
        format: u32,
        ty: u32,
        pixels: usize,
    ) {
        self.tex_image(target, level, internalformat, (width, height, 1), border, format, ty, PixelSource::At(pixels), false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tex_sub_image_2d_at(
        &mut self,
        target: u32,
        level: i32,
        xoffset: i32,
        yoffset: i32,
        width: i32,
        height: i32,
        format: u32,
        ty: u32,
        pixels: usize,
    ) {
        self.tex_sub_image(target, level, (xoffset, yoffset, 0), (width, height, 1), format, ty, PixelSource::At(pixels), false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tex_image_3d(
        &mut self,
        target: u32,
        level: i32,
        internalformat: i32,
        width: i32,
        height: i32,
        depth: i32,
        border: i32,
        format: u32,
        ty: u32,
        pixels: usize,
    ) {
        self.tex_image(target, level, internalformat, (width, height, depth), border, format, ty, PixelSource::At(pixels), true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tex_sub_image_3d(
        &mut self,
        target: u32,
        level: i32,
        xoffset: i32,
        yoffset: i32,
        zoffset: i32,
        width: i32,
        height: i32,
        depth: i32,
        format: u32,
        ty: u32,
        pixels: usize,
    ) {
        self.tex_sub_image(target, level, (xoffset, yoffset, zoffset), (width, height, depth), format, ty, PixelSource::At(pixels), true)
    }

    /// `glTexStorage2D` (`depth` 1) and `glTexStorage3D`.
    fn tex_storage(&mut self, target: u32, levels: i32, internalformat: u32, size: (i32, i32, i32), layered: bool) {
        let ok = if layered {
            matches!(target, gl::TEXTURE_3D | gl::TEXTURE_2D_ARRAY)
        } else {
            matches!(target, gl::TEXTURE_2D | gl::TEXTURE_CUBE_MAP)
        };
        if !ok {
            return self.record_error(GlError::InvalidEnum);
        }
        let Some(image_format) = format::storage_format(internalformat).or_else(|| format::compressed_format(internalformat)) else {
            return self.record_error(GlError::InvalidEnum);
        };
        let (w, h, d) = size;
        if levels < 1 || w < 1 || h < 1 || d < 1 {
            return self.record_error(GlError::InvalidValue);
        }
        let max = self.max_level_size(target);
        let max_depth = match target {
            gl::TEXTURE_3D => max,
            gl::TEXTURE_2D_ARRAY => self.caps.max_array_texture_layers,
            _ => 1,
        };
        if w as u32 > max || h as u32 > max || d as u32 > max_depth || (target == gl::TEXTURE_CUBE_MAP && w != h) {
            return self.record_error(GlError::InvalidValue);
        }
        let largest = if target == gl::TEXTURE_3D { w.max(h).max(d) } else { w.max(h) } as u32;
        if levels as u32 > 32 - largest.leading_zeros() {
            return self.record_error(GlError::InvalidOperation);
        }
        if target == gl::TEXTURE_3D && (image_format.is_depth_or_stencil() || format::is_compressed(internalformat)) {
            return self.record_error(GlError::InvalidOperation);
        }
        let Some(key) = self.bound_texture(target).filter(|k| !self.default_textures.contains(k)) else {
            return self.record_error(GlError::InvalidOperation);
        };
        let t = self.textures.get_mut(key).unwrap();
        if t.params.immutable_levels.is_some() {
            return self.record_error(GlError::InvalidOperation);
        }
        t.release_all(&mut self.gpu);
        let levels = levels as u32;
        let (w, h, d) = (w as u32, h as u32, d as u32);
        let faces = t.images.len() as u32;
        for face in 0..faces {
            t.images[face as usize].clear();
            for level in 0..levels {
                let image = LevelImage {
                    width: (w >> level).max(1),
                    height: (h >> level).max(1),
                    depth: if target == gl::TEXTURE_3D { (d >> level).max(1) } else { d },
                    format: image_format,
                };
                t.set_image(face, level, Some(image));
            }
        }
        let base = t.image(0, 0).unwrap();
        t.reallocate(&mut self.gpu, 0, &base, Some(levels));
        if image_format.storage.is_color() && !image_format.components.alpha {
            let mut texel = Vec::new();
            image_format.storage.encode([0.0, 0.0, 0.0, 1.0], &mut texel);
            let s = t.storage.as_ref().unwrap();
            for level in 0..levels {
                let (lw, lh, ld) = s.level_extent(level);
                let data = texel.repeat((lw * lh * ld) as usize);
                self.gpu.write_texture(s, level, (0, 0, 0), (lw, lh, ld), &data);
            }
        }
        t.params.immutable_levels = Some(levels);
    }

    pub fn tex_storage_2d(&mut self, target: u32, levels: i32, internalformat: u32, width: i32, height: i32) {
        self.tex_storage(target, levels, internalformat, (width, height, 1), false)
    }

    pub fn tex_storage_3d(&mut self, target: u32, levels: i32, internalformat: u32, width: i32, height: i32, depth: i32) {
        self.tex_storage(target, levels, internalformat, (width, height, depth), true)
    }

    pub fn tex_parameteri(&mut self, target: u32, pname: u32, param: i32) {
        self.tex_parameter(target, pname, param as f64)
    }

    pub fn tex_parameterf(&mut self, target: u32, pname: u32, param: f32) {
        self.tex_parameter(target, pname, param as f64)
    }

    pub fn tex_parameteriv(&mut self, target: u32, pname: u32, params: &[i32]) {
        match params.first() {
            Some(p) => self.tex_parameteri(target, pname, *p),
            None => self.record_error(GlError::InvalidValue),
        }
    }

    pub fn tex_parameterfv(&mut self, target: u32, pname: u32, params: &[f32]) {
        match params.first() {
            Some(p) => self.tex_parameterf(target, pname, *p),
            None => self.record_error(GlError::InvalidValue),
        }
    }

    fn tex_parameter(&mut self, target: u32, pname: u32, value: f64) {
        if target_slot(target, self.es3).is_none() {
            return self.record_error(GlError::InvalidEnum);
        }
        let Some(key) = self.bound_texture(target) else {
            return self.record_error(GlError::InvalidOperation);
        };
        let es3 = self.es3;
        let t = self.textures.get_mut(key).unwrap();
        let enum_value = if value.fract() == 0.0 { Some(value as i64 as u32) } else { None };
        let ok = match pname {
            gl::TEXTURE_BASE_LEVEL | gl::TEXTURE_MAX_LEVEL if es3 => {
                let v = value.round();
                if v < 0.0 {
                    return self.record_error(GlError::InvalidValue);
                }
                let v = v.min(u32::MAX as f64) as u32;
                if pname == gl::TEXTURE_BASE_LEVEL {
                    t.params.base_level = v;
                } else {
                    t.params.max_level = v;
                }
                true
            }
            gl::TEXTURE_SWIZZLE_R | gl::TEXTURE_SWIZZLE_G | gl::TEXTURE_SWIZZLE_B | gl::TEXTURE_SWIZZLE_A if es3 => {
                match enum_value {
                    Some(v @ (gl::RED | gl::GREEN | gl::BLUE | gl::ALPHA | gl::ZERO | gl::ONE)) => {
                        t.params.swizzle[(pname - gl::TEXTURE_SWIZZLE_R) as usize] = v;
                        true
                    }
                    _ => false,
                }
            }
            _ => t.sampler.set(pname, value, es3),
        };
        if !ok {
            self.record_error(GlError::InvalidEnum);
        }
    }

    fn tex_parameter_value(&mut self, target: u32, pname: u32) -> Option<f64> {
        if target_slot(target, self.es3).is_none() {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let Some(key) = self.bound_texture(target) else {
            self.record_error(GlError::InvalidOperation);
            return None;
        };
        let t = self.textures.get(key)?;
        let e = t.params;
        let es3 = self.es3;
        let v = match pname {
            gl::TEXTURE_BASE_LEVEL if es3 => Some(e.base_level as f64),
            gl::TEXTURE_MAX_LEVEL if es3 => Some(e.max_level as f64),
            gl::TEXTURE_SWIZZLE_R | gl::TEXTURE_SWIZZLE_G | gl::TEXTURE_SWIZZLE_B | gl::TEXTURE_SWIZZLE_A if es3 => {
                Some(e.swizzle[(pname - gl::TEXTURE_SWIZZLE_R) as usize] as f64)
            }
            gl::TEXTURE_IMMUTABLE_FORMAT if es3 => Some(e.immutable_levels.is_some() as u8 as f64),
            gl::TEXTURE_IMMUTABLE_LEVELS if es3 => Some(e.immutable_levels.unwrap_or(0) as f64),
            _ => t.sampler.get(pname, es3),
        };
        if v.is_none() {
            self.record_error(GlError::InvalidEnum);
        }
        v
    }

    pub fn get_tex_parameteriv(&mut self, target: u32, pname: u32) -> Option<i32> {
        self.tex_parameter_value(target, pname).map(|v| v.round() as i32)
    }

    pub fn get_tex_parameterfv(&mut self, target: u32, pname: u32) -> Option<f32> {
        self.tex_parameter_value(target, pname).map(|v| v as f32)
    }

    pub fn generate_mipmap(&mut self, target: u32) {
        if target_slot(target, self.es3).is_none() {
            return self.record_error(GlError::InvalidEnum);
        }
        let Some(key) = self.bound_texture(target) else {
            return self.record_error(GlError::InvalidOperation);
        };
        let es3 = self.es3;
        let t = self.textures.get(key).unwrap();
        let (base_level, max_level) = if es3 { t.effective_levels() } else { (0, 1000) };
        let Some(base) = t.image(0, base_level) else {
            return self.record_error(GlError::InvalidOperation);
        };
        let faces = t.images.len() as u32;
        if (1..faces).any(|f| t.image(f, base_level) != Some(base)) || (faces == 6 && base.width != base.height) {
            return self.record_error(GlError::InvalidOperation);
        }
        if !es3 && (!is_pot(base.width) || !is_pot(base.height)) {
            return self.record_error(GlError::InvalidOperation);
        }
        let f = base.format;
        let renderable = f.color_renderable || f.components.luminance || f.internal == gl::ALPHA;
        if f.is_depth_or_stencil() || format::is_compressed(f.internal) || (es3 && !(renderable && f.filterable)) {
            return self.record_error(GlError::InvalidOperation);
        }
        if base.is_empty() || base_level >= max_level {
            return;
        }
        let top = (base_level + t.mips_for(&base) - 1).min(max_level);
        let levels = top - base_level + 1;
        let is_3d = t.is_3d();
        let t = self.textures.get_mut(key).unwrap();
        for face in 0..faces {
            for level in base_level + 1..=top {
                if let Some(o) = t.orphans.remove(&(face, level)) {
                    self.gpu.release_texture(o.id);
                }
                let i = level - base_level;
                let img = LevelImage {
                    width: (base.width >> i).max(1),
                    height: (base.height >> i).max(1),
                    depth: if is_3d { (base.depth >> i).max(1) } else { base.depth },
                    format: base.format,
                };
                t.set_image(face, level, Some(img));
            }
        }
        t.consolidate(&mut self.gpu, base_level, levels);
        let storage = t.storage.as_ref().unwrap();
        let first = base_level - t.storage_base;
        let layers = if is_3d { 1 } else { storage.layers };
        for layer in 0..layers {
            self.gpu.generate_mipmaps(storage, layer, first, first + levels);
        }
    }

    /// Shared body of `glCopyTexSubImage2D/3D`: copies a read framebuffer
    /// rectangle into `layer` of an existing image.
    #[allow(clippy::too_many_arguments)]
    fn copy_tex_sub_image(
        &mut self,
        target: u32,
        level: i32,
        offset: (i32, i32, i32),
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        layered: bool,
    ) {
        let target_ok = if layered {
            matches!(target, gl::TEXTURE_3D | gl::TEXTURE_2D_ARRAY)
        } else {
            face_index(target).is_some()
        };
        if !target_ok {
            return self.record_error(GlError::InvalidEnum);
        }
        if !self.check_level(target, level) {
            return;
        }
        if offset.0 < 0 || offset.1 < 0 || offset.2 < 0 || width < 0 || height < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        let Some((key, face)) = self.image_target(target, layered) else {
            return;
        };
        let Some(image) = self.textures.get(key).unwrap().image(face, level as u32) else {
            return self.record_error(GlError::InvalidOperation);
        };
        if offset.0 as i64 + width as i64 > image.width as i64
            || offset.1 as i64 + height as i64 > image.height as i64
            || offset.2 as i64 >= image.depth as i64
        {
            return self.record_error(GlError::InvalidValue);
        }
        let Some(src) = self.read_buffer_format() else {
            return;
        };
        if format::is_compressed(image.format.internal) || !copy_compatible(&src, &image.format, self.es3) {
            return self.record_error(GlError::InvalidOperation);
        }
        if width == 0 || height == 0 {
            return;
        }
        let data = self.read_framebuffer_region(x, y, width, height, &image.format);
        let origin = (offset.0 as u32, offset.1 as u32, offset.2 as u32);
        self.write_image_region(key, face, level as u32, origin, (width as u32, height as u32, 1), &data);
    }

    /// `glCopyTexImage2D` and `glCopyTexSubImage*` read the framebuffer on
    /// the CPU and upload the result.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_tex_image_2d(
        &mut self,
        target: u32,
        level: i32,
        internalformat: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        border: i32,
    ) {
        if face_index(target).is_none() {
            return self.record_error(GlError::InvalidEnum);
        }
        if !self.check_level_size(target, level, width, height, 1) {
            return;
        }
        if border != 0 {
            return self.record_error(GlError::InvalidValue);
        }
        let image_format = match format::copy_format(internalformat, self.es3) {
            Ok(f) => f,
            Err(e) => return self.record_error(e),
        };
        let Some(src) = self.read_buffer_format() else {
            return;
        };
        if !copy_compatible(&src, &image_format, self.es3) {
            return self.record_error(GlError::InvalidOperation);
        }
        let Some((key, face)) = self.image_target(target, false) else {
            return;
        };
        if self.textures.get(key).unwrap().params.immutable_levels.is_some() {
            return self.record_error(GlError::InvalidOperation);
        }
        let data = self.read_framebuffer_region(x, y, width, height, &image_format);
        let image = LevelImage {
            width: width as u32,
            height: height as u32,
            depth: 1,
            format: image_format,
        };
        let t = self.textures.get_mut(key).unwrap();
        t.define(&mut self.gpu, face, level as u32, image, Some(&data));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_tex_sub_image_2d(
        &mut self,
        target: u32,
        level: i32,
        xoffset: i32,
        yoffset: i32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) {
        self.copy_tex_sub_image(target, level, (xoffset, yoffset, 0), x, y, width, height, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_tex_sub_image_3d(
        &mut self,
        target: u32,
        level: i32,
        xoffset: i32,
        yoffset: i32,
        zoffset: i32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) {
        self.copy_tex_sub_image(target, level, (xoffset, yoffset, zoffset), x, y, width, height, true)
    }

    /// Shared body of the compressed image entry points.
    #[allow(clippy::too_many_arguments)]
    fn compressed_tex_image(
        &mut self,
        target: u32,
        level: i32,
        internalformat: u32,
        size: (i32, i32, i32),
        border: i32,
        image_size: i32,
        data: PixelSource,
        layered: bool,
    ) {
        let target_ok = if layered {
            matches!(target, gl::TEXTURE_3D | gl::TEXTURE_2D_ARRAY)
        } else {
            face_index(target).is_some()
        };
        if !target_ok {
            return self.record_error(GlError::InvalidEnum);
        }
        let Some(image_format) = format::compressed_format(internalformat).filter(|_| self.es3) else {
            return self.record_error(GlError::InvalidEnum);
        };
        let (width, height, depth) = size;
        if !self.check_level_size(target, level, width, height, depth) {
            return;
        }
        if border != 0 {
            return self.record_error(GlError::InvalidValue);
        }
        if target == gl::TEXTURE_3D {
            return self.record_error(GlError::InvalidOperation);
        }
        let (w, h, d) = (width as u32, height as u32, depth as u32);
        let expected = format::compressed_size(internalformat, w, h, d);
        if image_size < 0 || image_size as usize != expected {
            return self.record_error(GlError::InvalidValue);
        }
        let Some((key, face)) = self.image_target(target, layered) else {
            return;
        };
        if self.textures.get(key).unwrap().params.immutable_levels.is_some() {
            return self.record_error(GlError::InvalidOperation);
        }
        let layout = ClientLayout {
            bpp: 1,
            row_pitch: 0,
            image_pitch: 0,
            start: 0,
            end: expected,
        };
        let Ok(src) = self.fetch_unpack(data, &layout, 1) else {
            return;
        };
        let decoded = src.map(|s| format::decompress(internalformat, &s, w, h, d));
        let image = LevelImage {
            width: w,
            height: h,
            depth: d,
            format: image_format,
        };
        let t = self.textures.get_mut(key).unwrap();
        t.define(&mut self.gpu, face, level as u32, image, decoded.as_deref());
    }

    #[allow(clippy::too_many_arguments)]
    fn compressed_tex_sub_image(
        &mut self,
        target: u32,
        level: i32,
        offset: (i32, i32, i32),
        size: (i32, i32, i32),
        fmt: u32,
        image_size: i32,
        data: PixelSource,
        layered: bool,
    ) {
        let target_ok = if layered {
            matches!(target, gl::TEXTURE_3D | gl::TEXTURE_2D_ARRAY)
        } else {
            face_index(target).is_some()
        };
        if !target_ok {
            return self.record_error(GlError::InvalidEnum);
        }
        if format::compressed_format(fmt).filter(|_| self.es3).is_none() {
            return self.record_error(GlError::InvalidEnum);
        }
        if !self.check_level(target, level) {
            return;
        }
        let (width, height, depth) = size;
        if offset.0 < 0 || offset.1 < 0 || offset.2 < 0 || width < 0 || height < 0 || depth < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        let (w, h, d) = (width as u32, height as u32, depth as u32);
        if image_size < 0 || image_size as usize != format::compressed_size(fmt, w, h, d) {
            return self.record_error(GlError::InvalidValue);
        }
        if target == gl::TEXTURE_3D {
            return self.record_error(GlError::InvalidOperation);
        }
        let Some((key, face)) = self.image_target(target, layered) else {
            return;
        };
        let Some(image) = self.textures.get(key).unwrap().image(face, level as u32) else {
            return self.record_error(GlError::InvalidOperation);
        };
        if image.format.internal != fmt {
            return self.record_error(GlError::InvalidOperation);
        }
        let (x, y, z) = (offset.0 as u32, offset.1 as u32, offset.2 as u32);
        if x + w > image.width || y + h > image.height || z + d > image.depth {
            return self.record_error(GlError::InvalidValue);
        }
        let aligned = |o: u32, s: u32, full: u32| o % 4 == 0 && (s % 4 == 0 || o + s == full);
        if !aligned(x, w, image.width) || !aligned(y, h, image.height) {
            return self.record_error(GlError::InvalidOperation);
        }
        let layout = ClientLayout {
            bpp: 1,
            row_pitch: 0,
            image_pitch: 0,
            start: 0,
            end: image_size as usize,
        };
        let Ok(Some(src)) = self.fetch_unpack(data, &layout, 1) else {
            return;
        };
        if w == 0 || h == 0 || d == 0 {
            return;
        }
        let decoded = format::decompress(fmt, &src, w, h, d);
        self.write_image_region(key, face, level as u32, (x, y, z), (w, h, d), &decoded);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compressed_tex_image_2d(
        &mut self,
        target: u32,
        level: i32,
        internalformat: u32,
        width: i32,
        height: i32,
        border: i32,
        image_size: i32,
        data: &[u8],
    ) {
        self.compressed_tex_image(target, level, internalformat, (width, height, 1), border, image_size, PixelSource::Slice(Some(data)), false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compressed_tex_sub_image_2d(
        &mut self,
        target: u32,
        level: i32,
        xoffset: i32,
        yoffset: i32,
        width: i32,
        height: i32,
        format: u32,
        image_size: i32,
        data: &[u8],
    ) {
        self.compressed_tex_sub_image(target, level, (xoffset, yoffset, 0), (width, height, 1), format, image_size, PixelSource::Slice(Some(data)), false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compressed_tex_image_2d_at(
        &mut self,
        target: u32,
        level: i32,
        internalformat: u32,
        width: i32,
        height: i32,
        border: i32,
        image_size: i32,
        data: usize,
    ) {
        self.compressed_tex_image(target, level, internalformat, (width, height, 1), border, image_size, PixelSource::At(data), false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compressed_tex_sub_image_2d_at(
        &mut self,
        target: u32,
        level: i32,
        xoffset: i32,
        yoffset: i32,
        width: i32,
        height: i32,
        format: u32,
        image_size: i32,
        data: usize,
    ) {
        self.compressed_tex_sub_image(target, level, (xoffset, yoffset, 0), (width, height, 1), format, image_size, PixelSource::At(data), false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compressed_tex_image_3d(
        &mut self,
        target: u32,
        level: i32,
        internalformat: u32,
        width: i32,
        height: i32,
        depth: i32,
        border: i32,
        image_size: i32,
        data: usize,
    ) {
        self.compressed_tex_image(target, level, internalformat, (width, height, depth), border, image_size, PixelSource::At(data), true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compressed_tex_sub_image_3d(
        &mut self,
        target: u32,
        level: i32,
        xoffset: i32,
        yoffset: i32,
        zoffset: i32,
        width: i32,
        height: i32,
        depth: i32,
        format: u32,
        image_size: i32,
        data: usize,
    ) {
        self.compressed_tex_sub_image(
            target,
            level,
            (xoffset, yoffset, zoffset),
            (width, height, depth),
            format,
            image_size,
            PixelSource::At(data),
            true,
        )
    }

    /// The sampling state for a texture unit: the bound sampler object's,
    /// else the texture's.
    pub(crate) fn unit_sampler(&self, unit: u32, texture: &Texture) -> SamplerParams {
        self.bindings
            .samplers
            .get(unit as usize)
            .copied()
            .flatten()
            .and_then(|k| self.samplers.get(k))
            .copied()
            .unwrap_or(texture.sampler)
    }

    /// Resolves a sampler's texture unit for drawing: consolidates the
    /// texture if it is complete and returns it with its base level and
    /// level count.
    pub(crate) fn prepare_texture_unit(&mut self, unit: u32, dim: TexDim) -> Option<(Key, u32, u32)> {
        let slot = match dim {
            TexDim::D2 => 0,
            TexDim::Cube => 1,
            TexDim::D3 => 2,
            TexDim::D2Array => 3,
        };
        let key = self.bindings.textures.get(unit as usize)?[slot]?;
        let t = self.textures.get(key)?;
        let sampler = self.unit_sampler(unit, t);
        let (base, levels) = t.completeness(&sampler, !self.es3)?;
        if t.needs_consolidate(base, levels) {
            let t = self.textures.get_mut(key)?;
            t.consolidate(&mut self.gpu, base, levels);
        }
        Some((key, base, levels))
    }
}

/// How a sampler of `kind` (`None` for shadow samplers) reads a complete
/// texture of `format`: `Some(unfilterable)`, or `None` when the texture
/// cannot be bound and the unit samples the incomplete texture of the
/// returned kind.
pub(crate) fn sample_binding(sampler_kind: Option<SampleKind>, format: &ImageFormat, compare_mode: u32) -> Result<bool, IncompleteKind> {
    let storage = format.storage;
    match sampler_kind {
        None => {
            if storage.has_depth() && compare_mode != gl::NONE {
                Ok(false)
            } else {
                Err(IncompleteKind::Depth)
            }
        }
        Some(SampleKind::Float) => {
            if storage.has_depth() {
                Ok(true)
            } else if storage.has_stencil() || storage.kind() != SampleKind::Float {
                Err(IncompleteKind::Float)
            } else {
                Ok(storage.is_float32())
            }
        }
        Some(k) => {
            if storage.is_color() && storage.kind() == k {
                Ok(false)
            } else if k == SampleKind::Int {
                Err(IncompleteKind::Sint)
            } else {
                Err(IncompleteKind::Uint)
            }
        }
    }
}

/// The sampled view swizzle for GL `TEXTURE_SWIZZLE_*` state `gl_swizzle`,
/// composed with where each GL component of `format` lives in storage.
pub(crate) fn view_swizzle(format: &ImageFormat, gl_swizzle: [u32; 4]) -> [Channel; 4] {
    if gl_swizzle == [gl::RED, gl::GREEN, gl::BLUE, gl::ALPHA] {
        return IDENTITY_SWIZZLE;
    }
    let c = format.components;
    let base = if format.is_depth_or_stencil() {
        [Channel::R, Channel::Zero, Channel::Zero, Channel::One]
    } else {
        let color = |i: u8, ch: Channel| {
            if c.luminance {
                Channel::R
            } else if c.color > i {
                ch
            } else {
                Channel::Zero
            }
        };
        [
            color(0, Channel::R),
            color(1, Channel::G),
            color(2, Channel::B),
            if c.alpha { Channel::A } else { Channel::One },
        ]
    };
    gl_swizzle.map(|s| match s {
        gl::RED => base[0],
        gl::GREEN => base[1],
        gl::BLUE => base[2],
        gl::ALPHA => base[3],
        gl::ZERO => Channel::Zero,
        _ => Channel::One,
    })
}

fn type_size(ty: u32) -> usize {
    match ty {
        gl::UNSIGNED_BYTE | gl::BYTE => 1,
        gl::UNSIGNED_SHORT | gl::SHORT | gl::HALF_FLOAT | gl::UNSIGNED_SHORT_4_4_4_4 | gl::UNSIGNED_SHORT_5_5_5_1 | gl::UNSIGNED_SHORT_5_6_5 => 2,
        _ => 4,
    }
}
