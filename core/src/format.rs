use crate::gl;
use crate::GlError;

/// Storage format of a wgpu texture backing a GL image. The backend maps
/// these one to one to wgpu formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StorageFormat {
    R8Unorm,
    R8Snorm,
    R8Uint,
    R8Sint,
    R16Uint,
    R16Sint,
    R16Float,
    R32Uint,
    R32Sint,
    R32Float,
    Rg8Unorm,
    Rg8Snorm,
    Rg8Uint,
    Rg8Sint,
    Rg16Uint,
    Rg16Sint,
    Rg16Float,
    Rg32Uint,
    Rg32Sint,
    Rg32Float,
    Rgba8,
    Rgba8Srgb,
    Rgba8Snorm,
    Rgba8Uint,
    Rgba8Sint,
    Rgb10a2Unorm,
    Rgb10a2Uint,
    Rg11b10Float,
    Rgb9e5Float,
    Rgba16Uint,
    Rgba16Sint,
    Rgba16Float,
    Rgba32Uint,
    Rgba32Sint,
    Rgba32Float,
    Depth16,
    Depth24,
    Depth32Float,
    Depth24Stencil8,
    Depth32FloatStencil8,
    Stencil8,
}

/// How a shader reads a format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SampleKind {
    Float,
    Int,
    Uint,
}

/// Per-channel encoding of a colour storage format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channel {
    Unorm8,
    Snorm8,
    U8,
    I8,
    U16,
    I16,
    F16,
    U32,
    I32,
    F32,
}

impl StorageFormat {
    pub fn has_depth(self) -> bool {
        use StorageFormat::*;
        matches!(self, Depth16 | Depth24 | Depth32Float | Depth24Stencil8 | Depth32FloatStencil8)
    }

    pub fn has_stencil(self) -> bool {
        use StorageFormat::*;
        matches!(self, Depth24Stencil8 | Depth32FloatStencil8 | Stencil8)
    }

    pub fn is_color(self) -> bool {
        !self.has_depth() && !self.has_stencil()
    }

    pub fn kind(self) -> SampleKind {
        use StorageFormat::*;
        match self {
            R8Uint | R16Uint | R32Uint | Rg8Uint | Rg16Uint | Rg32Uint | Rgba8Uint | Rgb10a2Uint | Rgba16Uint
            | Rgba32Uint | Stencil8 => SampleKind::Uint,
            R8Sint | R16Sint | R32Sint | Rg8Sint | Rg16Sint | Rg32Sint | Rgba8Sint | Rgba16Sint | Rgba32Sint => {
                SampleKind::Int
            }
            _ => SampleKind::Float,
        }
    }

    /// 32-bit float formats, which wgpu only filters with
    /// `FLOAT32_FILTERABLE`.
    pub fn is_float32(self) -> bool {
        matches!(self, Self::R32Float | Self::Rg32Float | Self::Rgba32Float)
    }

    /// Channel count and encoding, or `None` for packed and depth formats.
    fn channels(self) -> Option<(usize, Channel)> {
        use Channel as C;
        use StorageFormat::*;
        Some(match self {
            R8Unorm => (1, C::Unorm8),
            R8Snorm => (1, C::Snorm8),
            R8Uint => (1, C::U8),
            R8Sint => (1, C::I8),
            R16Uint => (1, C::U16),
            R16Sint => (1, C::I16),
            R16Float => (1, C::F16),
            R32Uint => (1, C::U32),
            R32Sint => (1, C::I32),
            R32Float => (1, C::F32),
            Rg8Unorm => (2, C::Unorm8),
            Rg8Snorm => (2, C::Snorm8),
            Rg8Uint => (2, C::U8),
            Rg8Sint => (2, C::I8),
            Rg16Uint => (2, C::U16),
            Rg16Sint => (2, C::I16),
            Rg16Float => (2, C::F16),
            Rg32Uint => (2, C::U32),
            Rg32Sint => (2, C::I32),
            Rg32Float => (2, C::F32),
            Rgba8 | Rgba8Srgb => (4, C::Unorm8),
            Rgba8Snorm => (4, C::Snorm8),
            Rgba8Uint => (4, C::U8),
            Rgba8Sint => (4, C::I8),
            Rgba16Uint => (4, C::U16),
            Rgba16Sint => (4, C::I16),
            Rgba16Float => (4, C::F16),
            Rgba32Uint => (4, C::U32),
            Rgba32Sint => (4, C::I32),
            Rgba32Float => (4, C::F32),
            _ => return None,
        })
    }

    /// Bytes per texel of a colour format (and `Depth16`, `Stencil8`).
    pub fn texel_size(self) -> usize {
        match self.channels() {
            Some((n, c)) => n * channel_size(c),
            None => match self {
                Self::Depth16 => 2,
                Self::Stencil8 => 1,
                Self::Depth24Stencil8 | Self::Depth32FloatStencil8 => 8,
                _ => 4,
            },
        }
    }

    /// Encodes one texel. `v` holds RGBA (colour) or depth, stencil.
    pub fn encode(self, v: [f64; 4], out: &mut Vec<u8>) {
        if let Some((n, c)) = self.channels() {
            for x in &v[..n] {
                encode_channel(c, *x, out);
            }
            return;
        }
        match self {
            Self::Rgb10a2Unorm => {
                let q = |x: f64, b: u32| (x.clamp(0.0, 1.0) * ((1u32 << b) - 1) as f64).round() as u32;
                let p = q(v[0], 10) | q(v[1], 10) << 10 | q(v[2], 10) << 20 | q(v[3], 2) << 30;
                out.extend_from_slice(&p.to_le_bytes());
            }
            Self::Rgb10a2Uint => {
                let q = |x: f64, b: u32| (x as i64 as u32) & ((1u32 << b) - 1);
                let p = q(v[0], 10) | q(v[1], 10) << 10 | q(v[2], 10) << 20 | q(v[3], 2) << 30;
                out.extend_from_slice(&p.to_le_bytes());
            }
            Self::Rg11b10Float => {
                let p = f32_to_uf(v[0] as f32, 6) | f32_to_uf(v[1] as f32, 6) << 11 | f32_to_uf(v[2] as f32, 5) << 22;
                out.extend_from_slice(&p.to_le_bytes());
            }
            Self::Rgb9e5Float => out.extend_from_slice(&encode_rgb9e5([v[0], v[1], v[2]]).to_le_bytes()),
            Self::Depth16 => out.extend_from_slice(&((v[0].clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes()),
            Self::Stencil8 => out.push(v[1] as i64 as u8),
            Self::Depth24Stencil8 | Self::Depth32FloatStencil8 => {
                out.extend_from_slice(&(v[0] as f32).to_le_bytes());
                out.extend_from_slice(&(v[1] as i64 as u32).to_le_bytes());
            }
            _ => out.extend_from_slice(&(v[0] as f32).to_le_bytes()),
        }
    }

    /// Decodes one colour texel to RGBA; missing channels read as 0 and
    /// alpha as 1.
    pub fn decode(self, b: &[u8]) -> [f64; 4] {
        let mut out = [0.0, 0.0, 0.0, 1.0];
        if let Some((n, c)) = self.channels() {
            let s = channel_size(c);
            for (i, o) in out.iter_mut().enumerate().take(n) {
                *o = decode_channel(c, &b[i * s..(i + 1) * s]);
            }
            return out;
        }
        let p = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        match self {
            Self::Rgb10a2Unorm => [
                (p & 0x3ff) as f64 / 1023.0,
                (p >> 10 & 0x3ff) as f64 / 1023.0,
                (p >> 20 & 0x3ff) as f64 / 1023.0,
                (p >> 30) as f64 / 3.0,
            ],
            Self::Rgb10a2Uint => [(p & 0x3ff) as f64, (p >> 10 & 0x3ff) as f64, (p >> 20 & 0x3ff) as f64, (p >> 30) as f64],
            Self::Rg11b10Float => [
                uf_to_f32(p & 0x7ff, 6) as f64,
                uf_to_f32(p >> 11 & 0x7ff, 6) as f64,
                uf_to_f32(p >> 22 & 0x3ff, 5) as f64,
                1.0,
            ],
            Self::Rgb9e5Float => {
                let [r, g, b] = decode_rgb9e5(p);
                [r, g, b, 1.0]
            }
            _ => out,
        }
    }
}

fn channel_size(c: Channel) -> usize {
    match c {
        Channel::Unorm8 | Channel::Snorm8 | Channel::U8 | Channel::I8 => 1,
        Channel::U16 | Channel::I16 | Channel::F16 => 2,
        _ => 4,
    }
}

fn encode_channel(c: Channel, x: f64, out: &mut Vec<u8>) {
    match c {
        Channel::Unorm8 => out.push((x.clamp(0.0, 1.0) * 255.0).round() as u8),
        Channel::Snorm8 => out.push((x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8),
        Channel::U8 => out.push(x as i64 as u8),
        Channel::I8 => out.push(x as i64 as i8 as u8),
        Channel::U16 => out.extend_from_slice(&(x as i64 as u16).to_le_bytes()),
        Channel::I16 => out.extend_from_slice(&(x as i64 as i16).to_le_bytes()),
        Channel::F16 => out.extend_from_slice(&f32_to_f16(x as f32).to_le_bytes()),
        Channel::U32 => out.extend_from_slice(&(x as i64 as u32).to_le_bytes()),
        Channel::I32 => out.extend_from_slice(&(x as i64 as i32).to_le_bytes()),
        Channel::F32 => out.extend_from_slice(&(x as f32).to_le_bytes()),
    }
}

fn decode_channel(c: Channel, b: &[u8]) -> f64 {
    match c {
        Channel::Unorm8 => b[0] as f64 / 255.0,
        Channel::Snorm8 => (b[0] as i8 as f64 / 127.0).max(-1.0),
        Channel::U8 => b[0] as f64,
        Channel::I8 => b[0] as i8 as f64,
        Channel::U16 => u16::from_le_bytes([b[0], b[1]]) as f64,
        Channel::I16 => i16::from_le_bytes([b[0], b[1]]) as f64,
        Channel::F16 => f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64,
        Channel::U32 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        Channel::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        Channel::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
    }
}

pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as f32;
    sign * match exp {
        0 => mant * 2f32.powi(-24),
        31 if mant == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + mant / 1024.0) * 2f32.powi(exp - 15),
    }
}

pub(crate) fn f32_to_f16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    if f.is_nan() {
        return sign | 0x7e00;
    }
    let a = f.abs();
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    if a < 2f32.powi(-24) * 0.5 {
        return sign;
    }
    if a < 2f32.powi(-14) {
        return sign | (a / 2f32.powi(-24)).round() as u16;
    }
    let exp = a.log2().floor() as i32;
    let mut e = exp;
    let mut m = ((a / 2f32.powi(e) - 1.0) * 1024.0).round() as u32;
    if m == 1024 {
        m = 0;
        e += 1;
    }
    if e > 15 {
        return sign | 0x7c00;
    }
    sign | (((e + 15) as u16) << 10) | m as u16
}

/// Unsigned small float with `mbits` mantissa bits and a 5-bit exponent
/// (the R11F_G11F_B10F channels).
fn f32_to_uf(f: f32, mbits: u32) -> u32 {
    if f.is_nan() {
        return (0x1f << mbits) | 1;
    }
    if f <= 0.0 {
        return 0;
    }
    let max_m = (1u32 << mbits) as f32;
    let max = (2.0 - 1.0 / max_m) * 2f32.powi(15);
    if f >= max * (1.0 + 0.5 / max_m) || f.is_infinite() {
        return 0x1f << mbits;
    }
    let f = f.min(max);
    if f < 2f32.powi(-14) {
        let m = (f / 2f32.powi(-14) * max_m).round() as u32;
        return m.min((1 << mbits) - 1) | if m >> mbits != 0 { 1 << mbits } else { 0 };
    }
    let mut e = f.log2().floor() as i32;
    let mut m = ((f / 2f32.powi(e) - 1.0) * max_m).round() as u32;
    if m == 1 << mbits {
        m = 0;
        e += 1;
    }
    (((e + 15) as u32) << mbits) | m
}

fn uf_to_f32(v: u32, mbits: u32) -> f32 {
    let e = (v >> mbits) as i32;
    let m = (v & ((1 << mbits) - 1)) as f32 / (1u32 << mbits) as f32;
    match e {
        0 => m * 2f32.powi(-14),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m) * 2f32.powi(e - 15),
    }
}

fn encode_rgb9e5(rgb: [f64; 3]) -> u32 {
    let max = 65408.0f64;
    let c = rgb.map(|x| if x.is_nan() { 0.0 } else { x.clamp(0.0, max) });
    let maxc = c[0].max(c[1]).max(c[2]);
    let mut exp = (maxc.log2().floor() as i32).max(-16) + 1 + 15;
    if maxc == 0.0 {
        exp = 0;
    }
    let mut denom = 2f64.powi(exp - 15 - 9);
    if (maxc / denom).round() as u32 == 512 {
        denom *= 2.0;
        exp += 1;
    }
    let q = c.map(|x| (x / denom).round() as u32);
    q[0] | q[1] << 9 | q[2] << 18 | (exp as u32) << 27
}

fn decode_rgb9e5(p: u32) -> [f64; 3] {
    let e = (p >> 27) as i32;
    let s = 2f64.powi(e - 15 - 9);
    [(p & 0x1ff) as f64 * s, (p >> 9 & 0x1ff) as f64 * s, (p >> 18 & 0x1ff) as f64 * s]
}

/// Which GL components an image format has. Components the format lacks
/// read back as 0 (colour) or 1 (alpha).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Components {
    /// Number of R, G, B channels present (0 to 3).
    pub color: u8,
    pub alpha: bool,
    pub luminance: bool,
}

const fn comps(color: u8, alpha: bool) -> Components {
    Components {
        color,
        alpha,
        luminance: false,
    }
}

/// A GL image format: its (effective) internal format and how it is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ImageFormat {
    pub internal: u32,
    pub storage: StorageFormat,
    pub components: Components,
    /// GL bits per component as reported by queries: r, g, b, a, depth, stencil.
    pub bits: [u8; 6],
    pub color_renderable: bool,
    /// Texture-filterable in ES 3.0 terms.
    pub filterable: bool,
    /// GL component type for `*_COMPONENT_TYPE` queries.
    pub component_type: u32,
}

impl ImageFormat {
    pub fn kind(&self) -> SampleKind {
        self.storage.kind()
    }

    pub fn is_depth_or_stencil(&self) -> bool {
        !self.storage.is_color()
    }
}

/// A sized ES 3.0 (or ES 2.0 renderbuffer) internal format.
pub(crate) fn sized_format(internal: u32) -> Option<ImageFormat> {
    use StorageFormat as S;
    let (n, f, u, i) = (gl::UNSIGNED_NORMALIZED, gl::FLOAT, gl::UNSIGNED_INT, gl::INT);
    let sn = gl::SIGNED_NORMALIZED;
    let (storage, components, bits, renderable, filterable, ctype): (S, Components, [u8; 6], bool, bool, u32) =
        match internal {
            gl::R8 => (S::R8Unorm, comps(1, false), [8, 0, 0, 0, 0, 0], true, true, n),
            gl::R8_SNORM => (S::R8Snorm, comps(1, false), [8, 0, 0, 0, 0, 0], false, true, sn),
            gl::R16F => (S::R16Float, comps(1, false), [16, 0, 0, 0, 0, 0], true, true, f),
            gl::R32F => (S::R32Float, comps(1, false), [32, 0, 0, 0, 0, 0], true, false, f),
            gl::R8UI => (S::R8Uint, comps(1, false), [8, 0, 0, 0, 0, 0], true, false, u),
            gl::R8I => (S::R8Sint, comps(1, false), [8, 0, 0, 0, 0, 0], true, false, i),
            gl::R16UI => (S::R16Uint, comps(1, false), [16, 0, 0, 0, 0, 0], true, false, u),
            gl::R16I => (S::R16Sint, comps(1, false), [16, 0, 0, 0, 0, 0], true, false, i),
            gl::R32UI => (S::R32Uint, comps(1, false), [32, 0, 0, 0, 0, 0], true, false, u),
            gl::R32I => (S::R32Sint, comps(1, false), [32, 0, 0, 0, 0, 0], true, false, i),
            gl::RG8 => (S::Rg8Unorm, comps(2, false), [8, 8, 0, 0, 0, 0], true, true, n),
            gl::RG8_SNORM => (S::Rg8Snorm, comps(2, false), [8, 8, 0, 0, 0, 0], false, true, sn),
            gl::RG16F => (S::Rg16Float, comps(2, false), [16, 16, 0, 0, 0, 0], true, true, f),
            gl::RG32F => (S::Rg32Float, comps(2, false), [32, 32, 0, 0, 0, 0], true, false, f),
            gl::RG8UI => (S::Rg8Uint, comps(2, false), [8, 8, 0, 0, 0, 0], true, false, u),
            gl::RG8I => (S::Rg8Sint, comps(2, false), [8, 8, 0, 0, 0, 0], true, false, i),
            gl::RG16UI => (S::Rg16Uint, comps(2, false), [16, 16, 0, 0, 0, 0], true, false, u),
            gl::RG16I => (S::Rg16Sint, comps(2, false), [16, 16, 0, 0, 0, 0], true, false, i),
            gl::RG32UI => (S::Rg32Uint, comps(2, false), [32, 32, 0, 0, 0, 0], true, false, u),
            gl::RG32I => (S::Rg32Sint, comps(2, false), [32, 32, 0, 0, 0, 0], true, false, i),
            gl::RGB8 => (S::Rgba8, comps(3, false), [8, 8, 8, 0, 0, 0], true, true, n),
            gl::SRGB8 => (S::Rgba8Srgb, comps(3, false), [8, 8, 8, 0, 0, 0], false, true, n),
            gl::RGB565 => (S::Rgba8, comps(3, false), [5, 6, 5, 0, 0, 0], true, true, n),
            gl::RGB8_SNORM => (S::Rgba8Snorm, comps(3, false), [8, 8, 8, 0, 0, 0], false, true, sn),
            gl::R11F_G11F_B10F => {
                (S::Rg11b10Float, comps(3, false), [11, 11, 10, 0, 0, 0], crate::backend::rg11b10_renderable(), true, f)
            }
            gl::RGB9_E5 => (S::Rgb9e5Float, comps(3, false), [9, 9, 9, 0, 0, 0], false, true, f),
            gl::RGB16F => (S::Rgba16Float, comps(3, false), [16, 16, 16, 0, 0, 0], false, true, f),
            gl::RGB32F => (S::Rgba32Float, comps(3, false), [32, 32, 32, 0, 0, 0], false, false, f),
            gl::RGB8UI => (S::Rgba8Uint, comps(3, false), [8, 8, 8, 0, 0, 0], false, false, u),
            gl::RGB8I => (S::Rgba8Sint, comps(3, false), [8, 8, 8, 0, 0, 0], false, false, i),
            gl::RGB16UI => (S::Rgba16Uint, comps(3, false), [16, 16, 16, 0, 0, 0], false, false, u),
            gl::RGB16I => (S::Rgba16Sint, comps(3, false), [16, 16, 16, 0, 0, 0], false, false, i),
            gl::RGB32UI => (S::Rgba32Uint, comps(3, false), [32, 32, 32, 0, 0, 0], false, false, u),
            gl::RGB32I => (S::Rgba32Sint, comps(3, false), [32, 32, 32, 0, 0, 0], false, false, i),
            gl::RGBA8 => (S::Rgba8, comps(3, true), [8, 8, 8, 8, 0, 0], true, true, n),
            gl::SRGB8_ALPHA8 => (S::Rgba8Srgb, comps(3, true), [8, 8, 8, 8, 0, 0], true, true, n),
            gl::RGBA8_SNORM => (S::Rgba8Snorm, comps(3, true), [8, 8, 8, 8, 0, 0], false, true, sn),
            gl::RGB5_A1 => (S::Rgba8, comps(3, true), [5, 5, 5, 1, 0, 0], true, true, n),
            gl::RGBA4 => (S::Rgba8, comps(3, true), [4, 4, 4, 4, 0, 0], true, true, n),
            gl::RGB10_A2 => (S::Rgb10a2Unorm, comps(3, true), [10, 10, 10, 2, 0, 0], true, true, n),
            gl::RGBA16F => (S::Rgba16Float, comps(3, true), [16, 16, 16, 16, 0, 0], true, true, f),
            gl::RGBA32F => (S::Rgba32Float, comps(3, true), [32, 32, 32, 32, 0, 0], true, false, f),
            gl::RGBA8UI => (S::Rgba8Uint, comps(3, true), [8, 8, 8, 8, 0, 0], true, false, u),
            gl::RGBA8I => (S::Rgba8Sint, comps(3, true), [8, 8, 8, 8, 0, 0], true, false, i),
            gl::RGB10_A2UI => (S::Rgb10a2Uint, comps(3, true), [10, 10, 10, 2, 0, 0], true, false, u),
            gl::RGBA16UI => (S::Rgba16Uint, comps(3, true), [16, 16, 16, 16, 0, 0], true, false, u),
            gl::RGBA16I => (S::Rgba16Sint, comps(3, true), [16, 16, 16, 16, 0, 0], true, false, i),
            gl::RGBA32UI => (S::Rgba32Uint, comps(3, true), [32, 32, 32, 32, 0, 0], true, false, u),
            gl::RGBA32I => (S::Rgba32Sint, comps(3, true), [32, 32, 32, 32, 0, 0], true, false, i),
            gl::DEPTH_COMPONENT16 => (S::Depth16, comps(0, false), [0, 0, 0, 0, 16, 0], false, false, n),
            gl::DEPTH_COMPONENT24 => (S::Depth24, comps(0, false), [0, 0, 0, 0, 24, 0], false, false, n),
            gl::DEPTH_COMPONENT32F => (S::Depth32Float, comps(0, false), [0, 0, 0, 0, 32, 0], false, false, f),
            gl::DEPTH24_STENCIL8 => (S::Depth24Stencil8, comps(0, false), [0, 0, 0, 0, 24, 8], false, false, n),
            gl::DEPTH32F_STENCIL8 => {
                (S::Depth32FloatStencil8, comps(0, false), [0, 0, 0, 0, 32, 8], false, false, f)
            }
            gl::STENCIL_INDEX8 => (S::Stencil8, comps(0, false), [0, 0, 0, 0, 0, 8], false, false, u),
            _ => return None,
        };
    Some(ImageFormat {
        internal,
        storage,
        components,
        bits,
        color_renderable: renderable,
        filterable,
        component_type: ctype,
    })
}

/// The unsized (ES 2.0 style) formats.
fn unsized_format(internal: u32, ty: u32) -> Option<ImageFormat> {
    let lum = |alpha| Components {
        color: 0,
        alpha,
        luminance: true,
    };
    let (components, bits, renderable) = match (internal, ty) {
        (gl::RGBA | gl::BGRA_EXT, gl::UNSIGNED_BYTE) => (comps(3, true), [8, 8, 8, 8, 0, 0], true),
        (gl::RGBA, gl::UNSIGNED_SHORT_4_4_4_4) => (comps(3, true), [4, 4, 4, 4, 0, 0], true),
        (gl::RGBA, gl::UNSIGNED_SHORT_5_5_5_1) => (comps(3, true), [5, 5, 5, 1, 0, 0], true),
        (gl::RGB, gl::UNSIGNED_BYTE) => (comps(3, false), [8, 8, 8, 0, 0, 0], true),
        (gl::RGB, gl::UNSIGNED_SHORT_5_6_5) => (comps(3, false), [5, 6, 5, 0, 0, 0], true),
        (gl::ALPHA, gl::UNSIGNED_BYTE) => (comps(0, true), [0, 0, 0, 8, 0, 0], false),
        (gl::LUMINANCE, gl::UNSIGNED_BYTE) => (lum(false), [0, 0, 0, 0, 0, 0], false),
        (gl::LUMINANCE_ALPHA, gl::UNSIGNED_BYTE) => (lum(true), [0, 0, 0, 8, 0, 0], false),
        _ => return None,
    };
    Some(ImageFormat {
        internal,
        storage: StorageFormat::Rgba8,
        components,
        bits,
        color_renderable: renderable,
        filterable: true,
        component_type: gl::UNSIGNED_NORMALIZED,
    })
}

fn is_unsized(internal: u32) -> bool {
    matches!(
        internal,
        gl::RGBA | gl::RGB | gl::LUMINANCE_ALPHA | gl::LUMINANCE | gl::ALPHA | gl::BGRA_EXT
    )
}

/// The (format, type) pairs a sized internal format accepts (ES 3.0 table
/// 3.2).
fn sized_accepts(internal: u32, format: u32, ty: u32) -> bool {
    use gl::*;
    let types: &[u32] = match internal {
        R8 | RG8 | RGB8 | SRGB8 | RGBA8 | SRGB8_ALPHA8 => &[UNSIGNED_BYTE],
        R8_SNORM | RG8_SNORM | RGB8_SNORM | RGBA8_SNORM => &[BYTE],
        R16F | RG16F | RGB16F | RGBA16F => &[HALF_FLOAT, FLOAT],
        R32F | RG32F | RGB32F | RGBA32F => &[FLOAT],
        R8UI | RG8UI | RGB8UI | RGBA8UI => &[UNSIGNED_BYTE],
        R8I | RG8I | RGB8I | RGBA8I => &[BYTE],
        R16UI | RG16UI | RGB16UI | RGBA16UI => &[UNSIGNED_SHORT],
        R16I | RG16I | RGB16I | RGBA16I => &[SHORT],
        R32UI | RG32UI | RGB32UI | RGBA32UI => &[UNSIGNED_INT],
        R32I | RG32I | RGB32I | RGBA32I => &[INT],
        RGB565 => &[UNSIGNED_BYTE, UNSIGNED_SHORT_5_6_5],
        R11F_G11F_B10F => &[UNSIGNED_INT_10F_11F_11F_REV, HALF_FLOAT, FLOAT],
        RGB9_E5 => &[UNSIGNED_INT_5_9_9_9_REV, HALF_FLOAT, FLOAT],
        RGB5_A1 => &[UNSIGNED_BYTE, UNSIGNED_SHORT_5_5_5_1, UNSIGNED_INT_2_10_10_10_REV],
        RGBA4 => &[UNSIGNED_BYTE, UNSIGNED_SHORT_4_4_4_4],
        RGB10_A2 | RGB10_A2UI => &[UNSIGNED_INT_2_10_10_10_REV],
        DEPTH_COMPONENT16 => &[UNSIGNED_SHORT, UNSIGNED_INT],
        DEPTH_COMPONENT24 => &[UNSIGNED_INT],
        DEPTH_COMPONENT32F => &[FLOAT],
        DEPTH24_STENCIL8 => &[UNSIGNED_INT_24_8],
        DEPTH32F_STENCIL8 => &[FLOAT_32_UNSIGNED_INT_24_8_REV],
        _ => &[],
    };
    let Some(f) = sized_format(internal) else { return false };
    let int = f.kind() != SampleKind::Float && f.storage.is_color();
    let expected = match (f.components.color, f.components.alpha, int) {
        _ if f.storage.has_depth() && f.storage.has_stencil() => DEPTH_STENCIL,
        _ if f.storage.has_depth() => DEPTH_COMPONENT,
        (1, _, false) => RED,
        (2, _, false) => RG,
        (3, false, false) => RGB,
        (3, true, false) => RGBA,
        (1, _, true) => RED_INTEGER,
        (2, _, true) => RG_INTEGER,
        (3, false, true) => RGB_INTEGER,
        _ => RGBA_INTEGER,
    };
    format == expected && types.contains(&ty)
}

pub(crate) fn is_pixel_format(format: u32, es3: bool) -> bool {
    match format {
        gl::RGBA | gl::BGRA_EXT | gl::RGB | gl::LUMINANCE_ALPHA | gl::LUMINANCE | gl::ALPHA => true,
        gl::RED | gl::RG | gl::RED_INTEGER | gl::RG_INTEGER | gl::RGB_INTEGER | gl::RGBA_INTEGER
        | gl::DEPTH_COMPONENT | gl::DEPTH_STENCIL => es3,
        _ => false,
    }
}

pub(crate) fn is_pixel_type(ty: u32, es3: bool) -> bool {
    match ty {
        gl::UNSIGNED_BYTE | gl::UNSIGNED_SHORT_4_4_4_4 | gl::UNSIGNED_SHORT_5_5_5_1 | gl::UNSIGNED_SHORT_5_6_5 => true,
        gl::BYTE
        | gl::UNSIGNED_SHORT
        | gl::SHORT
        | gl::UNSIGNED_INT
        | gl::INT
        | gl::HALF_FLOAT
        | gl::FLOAT
        | gl::UNSIGNED_INT_2_10_10_10_REV
        | gl::UNSIGNED_INT_10F_11F_11F_REV
        | gl::UNSIGNED_INT_5_9_9_9_REV
        | gl::UNSIGNED_INT_24_8
        | gl::FLOAT_32_UNSIGNED_INT_24_8_REV => es3,
        _ => false,
    }
}

/// The image format `glTexImage*` creates for `internal`, `format`, `ty`, or
/// the error to record. Enum validity of `format` and `ty` is checked first.
pub(crate) fn texture_format(internal: u32, format: u32, ty: u32, es3: bool) -> Result<ImageFormat, GlError> {
    if !is_pixel_format(format, es3) || !is_pixel_type(ty, es3) {
        return Err(GlError::InvalidEnum);
    }
    if is_unsized(internal) {
        if internal != format {
            return Err(GlError::InvalidOperation);
        }
        return unsized_format(internal, ty).ok_or(GlError::InvalidOperation);
    }
    if !es3 {
        return Err(GlError::InvalidValue);
    }
    // The ES 3.0 unsized depth formats (table 3.3) store as their sized
    // equivalents.
    let sized = match (internal, format, ty) {
        (gl::DEPTH_COMPONENT, gl::DEPTH_COMPONENT, gl::UNSIGNED_SHORT) => Some(gl::DEPTH_COMPONENT16),
        (gl::DEPTH_COMPONENT, gl::DEPTH_COMPONENT, gl::UNSIGNED_INT) => Some(gl::DEPTH_COMPONENT24),
        (gl::DEPTH_STENCIL, gl::DEPTH_STENCIL, gl::UNSIGNED_INT_24_8) => Some(gl::DEPTH24_STENCIL8),
        (gl::DEPTH_COMPONENT | gl::DEPTH_STENCIL, ..) => return Err(GlError::InvalidOperation),
        _ => None,
    };
    if let Some(s) = sized {
        return Ok(sized_format(s).unwrap());
    }
    let Some(f) = sized_format(internal) else {
        return Err(GlError::InvalidValue);
    };
    if f.internal == gl::STENCIL_INDEX8 {
        return Err(GlError::InvalidValue);
    }
    if !sized_accepts(internal, format, ty) {
        return Err(GlError::InvalidOperation);
    }
    Ok(f)
}

/// Whether `format`/`ty` can update an image of `dst` (`glTexSubImage*`).
pub(crate) fn sub_image_compatible(dst: &ImageFormat, format: u32, ty: u32) -> bool {
    if is_unsized(dst.internal) {
        return dst.internal == format && unsized_format(format, ty).is_some();
    }
    if sized_accepts(dst.internal, format, ty) {
        return true;
    }
    // ES 2.0 style unsized uploads into the equivalent sized format.
    unsized_format(format, ty).is_some_and(|u| u.storage == dst.storage && u.components == dst.components)
}

pub(crate) fn is_compressed(internal: u32) -> bool {
    (gl::COMPRESSED_R11_EAC..=gl::COMPRESSED_SRGB8_ALPHA8_ETC2_EAC).contains(&internal)
}

/// The ES 3.0 ETC2/EAC formats, stored decoded (see `etc`).
pub(crate) fn compressed_format(internal: u32) -> Option<ImageFormat> {
    use StorageFormat as S;
    let (storage, color, alpha, ctype) = match internal {
        gl::COMPRESSED_R11_EAC => (S::R16Float, 1, false, gl::UNSIGNED_NORMALIZED),
        gl::COMPRESSED_SIGNED_R11_EAC => (S::R16Float, 1, false, gl::SIGNED_NORMALIZED),
        gl::COMPRESSED_RG11_EAC => (S::Rg16Float, 2, false, gl::UNSIGNED_NORMALIZED),
        gl::COMPRESSED_SIGNED_RG11_EAC => (S::Rg16Float, 2, false, gl::SIGNED_NORMALIZED),
        gl::COMPRESSED_RGB8_ETC2 => (S::Rgba8, 3, false, gl::UNSIGNED_NORMALIZED),
        gl::COMPRESSED_SRGB8_ETC2 => (S::Rgba8Srgb, 3, false, gl::UNSIGNED_NORMALIZED),
        gl::COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2 | gl::COMPRESSED_RGBA8_ETC2_EAC => {
            (S::Rgba8, 3, true, gl::UNSIGNED_NORMALIZED)
        }
        gl::COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2 | gl::COMPRESSED_SRGB8_ALPHA8_ETC2_EAC => {
            (S::Rgba8Srgb, 3, true, gl::UNSIGNED_NORMALIZED)
        }
        _ => return None,
    };
    Some(ImageFormat {
        internal,
        storage,
        components: comps(color, alpha),
        bits: [0; 6],
        color_renderable: false,
        filterable: true,
        component_type: ctype,
    })
}

/// The size `glCompressedTex*Image*` data must have.
pub(crate) fn compressed_size(internal: u32, width: u32, height: u32, depth: u32) -> usize {
    width.div_ceil(4) as usize * height.div_ceil(4) as usize * depth as usize * crate::etc::block_size(internal)
}

pub(crate) use crate::etc::decompress;

/// The image format `glCopyTexImage2D` creates for `internal`.
pub(crate) fn copy_format(internal: u32, es3: bool) -> Result<ImageFormat, GlError> {
    if is_unsized(internal) && internal != gl::BGRA_EXT {
        return Ok(unsized_format(internal, gl::UNSIGNED_BYTE).unwrap());
    }
    if !es3 {
        return Err(GlError::InvalidValue);
    }
    match sized_format(internal) {
        Some(f) if f.is_depth_or_stencil() => Err(GlError::InvalidOperation),
        Some(f) => Ok(f),
        None => Err(GlError::InvalidValue),
    }
}

/// A format usable for `glTexStorage*` and `glRenderbufferStorage*`.
pub(crate) fn storage_format(internal: u32) -> Option<ImageFormat> {
    sized_format(internal).filter(|f| f.internal != gl::STENCIL_INDEX8)
}

pub(crate) fn renderbuffer_format(internal: u32, packed_depth_stencil: bool, es3: bool) -> Option<ImageFormat> {
    match internal {
        gl::RGB8_OES => sized_format(gl::RGB8),
        gl::RGBA8_OES | gl::BGRA_EXT | gl::BGRA8_EXT => {
            sized_format(gl::RGBA8).map(|f| ImageFormat { internal, ..f })
        }
        gl::RGBA4 | gl::RGB5_A1 | gl::RGB565 | gl::DEPTH_COMPONENT16 | gl::STENCIL_INDEX8 => sized_format(internal),
        gl::DEPTH24_STENCIL8 if packed_depth_stencil => sized_format(internal),
        _ if es3 => sized_format(internal)
            .filter(|f| f.color_renderable || f.is_depth_or_stencil()),
        _ => None,
    }
}

/// Bytes per pixel of client data.
pub(crate) fn pixel_size(format: u32, ty: u32) -> Option<usize> {
    let channels = match format {
        gl::RGBA | gl::BGRA_EXT | gl::RGBA_INTEGER => 4,
        gl::RGB | gl::RGB_INTEGER => 3,
        gl::LUMINANCE_ALPHA | gl::RG | gl::RG_INTEGER => 2,
        gl::LUMINANCE | gl::ALPHA | gl::RED | gl::RED_INTEGER | gl::DEPTH_COMPONENT => 1,
        gl::DEPTH_STENCIL => 1,
        _ => return None,
    };
    Some(match ty {
        gl::UNSIGNED_BYTE | gl::BYTE => channels,
        gl::UNSIGNED_SHORT | gl::SHORT | gl::HALF_FLOAT => channels * 2,
        gl::UNSIGNED_INT | gl::INT | gl::FLOAT => channels * 4,
        gl::UNSIGNED_SHORT_4_4_4_4 | gl::UNSIGNED_SHORT_5_5_5_1 | gl::UNSIGNED_SHORT_5_6_5 => 2,
        gl::UNSIGNED_INT_2_10_10_10_REV
        | gl::UNSIGNED_INT_10F_11F_11F_REV
        | gl::UNSIGNED_INT_5_9_9_9_REV
        | gl::UNSIGNED_INT_24_8 => 4,
        gl::FLOAT_32_UNSIGNED_INT_24_8_REV => 8,
        _ => return None,
    })
}

/// `glPixelStorei` state for one direction (pack or unpack).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PixelStore {
    pub alignment: usize,
    pub row_length: usize,
    pub skip_rows: usize,
    pub skip_pixels: usize,
    pub image_height: usize,
    pub skip_images: usize,
}

/// Where the pixels of a client image are.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClientLayout {
    pub bpp: usize,
    pub row_pitch: usize,
    pub image_pitch: usize,
    /// Byte offset of pixel (0, 0, 0).
    pub start: usize,
    /// Bytes from the start of the client data to the end of the last pixel.
    pub end: usize,
}

impl ClientLayout {
    pub fn offset(&self, x: usize, y: usize, z: usize) -> usize {
        self.start + z * self.image_pitch + y * self.row_pitch + x * self.bpp
    }
}

pub(crate) fn client_layout(
    width: usize,
    height: usize,
    depth: usize,
    format: u32,
    ty: u32,
    store: &PixelStore,
) -> Option<ClientLayout> {
    let bpp = pixel_size(format, ty)?;
    let row_pixels = if store.row_length > 0 { store.row_length } else { width };
    let row = row_pixels.checked_mul(bpp)?;
    let align = store.alignment.max(1);
    let row_pitch = row.checked_add(align - 1)? / align * align;
    let rows = if store.image_height > 0 { store.image_height } else { height };
    let image_pitch = row_pitch.checked_mul(rows)?;
    let start = store
        .skip_images
        .checked_mul(image_pitch)?
        .checked_add(store.skip_rows.checked_mul(row_pitch)?)?
        .checked_add(store.skip_pixels.checked_mul(bpp)?)?;
    let end = if width == 0 || height == 0 || depth == 0 {
        0
    } else {
        start
            .checked_add((depth - 1).checked_mul(image_pitch)?)?
            .checked_add((height - 1).checked_mul(row_pitch)?)?
            .checked_add(width.checked_mul(bpp)?)?
    };
    Some(ClientLayout {
        bpp,
        row_pitch,
        image_pitch,
        start,
        end,
    })
}

/// Row pitch and total size of a 2D client image under `alignment` only (the
/// ES 2.0 rules). The last row is not padded, as in GL.
pub(crate) fn image_layout(
    width: usize,
    height: usize,
    format: u32,
    ty: u32,
    alignment: usize,
) -> Option<(usize, usize)> {
    let store = PixelStore {
        alignment,
        ..Default::default()
    };
    let l = client_layout(width, height, 1, format, ty, &store)?;
    Some((l.row_pitch, l.end))
}

fn unorm(v: u32, bits: u32) -> f64 {
    v as f64 / ((1u64 << bits) - 1) as f64
}

/// Decodes one client pixel to RGBA (or depth, stencil) in GL's conversion
/// rules: normalized types to [0, 1] / [-1, 1], integers unchanged.
pub(crate) fn decode_client(format: u32, ty: u32, p: &[u8]) -> [f64; 4] {
    let word = |i: usize| u32::from_ne_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
    let integer = matches!(format, gl::RED_INTEGER | gl::RG_INTEGER | gl::RGB_INTEGER | gl::RGBA_INTEGER);
    match ty {
        gl::UNSIGNED_SHORT_4_4_4_4 => {
            let v = u16::from_ne_bytes([p[0], p[1]]) as u32;
            return [unorm(v >> 12, 4), unorm(v >> 8 & 0xf, 4), unorm(v >> 4 & 0xf, 4), unorm(v & 0xf, 4)];
        }
        gl::UNSIGNED_SHORT_5_5_5_1 => {
            let v = u16::from_ne_bytes([p[0], p[1]]) as u32;
            return [unorm(v >> 11, 5), unorm(v >> 6 & 0x1f, 5), unorm(v >> 1 & 0x1f, 5), unorm(v & 1, 1)];
        }
        gl::UNSIGNED_SHORT_5_6_5 => {
            let v = u16::from_ne_bytes([p[0], p[1]]) as u32;
            return [unorm(v >> 11, 5), unorm(v >> 5 & 0x3f, 6), unorm(v & 0x1f, 5), 1.0];
        }
        gl::UNSIGNED_INT_2_10_10_10_REV => {
            let v = word(0);
            let c = [v & 0x3ff, v >> 10 & 0x3ff, v >> 20 & 0x3ff, v >> 30];
            return if integer {
                c.map(|x| x as f64)
            } else {
                [unorm(c[0], 10), unorm(c[1], 10), unorm(c[2], 10), unorm(c[3], 2)]
            };
        }
        gl::UNSIGNED_INT_10F_11F_11F_REV => {
            let v = word(0);
            return [
                uf_to_f32(v & 0x7ff, 6) as f64,
                uf_to_f32(v >> 11 & 0x7ff, 6) as f64,
                uf_to_f32(v >> 22, 5) as f64,
                1.0,
            ];
        }
        gl::UNSIGNED_INT_5_9_9_9_REV => {
            let [r, g, b] = decode_rgb9e5(word(0));
            return [r, g, b, 1.0];
        }
        gl::UNSIGNED_INT_24_8 => {
            let v = word(0);
            return [unorm(v >> 8, 24), (v & 0xff) as f64, 0.0, 0.0];
        }
        gl::FLOAT_32_UNSIGNED_INT_24_8_REV => {
            return [f32::from_bits(word(0)) as f64, (word(4) & 0xff) as f64, 0.0, 0.0];
        }
        _ => {}
    }
    let n = pixel_size(format, ty).unwrap_or(1) / pixel_size(format, gl::UNSIGNED_BYTE).unwrap_or(1).max(1);
    let size = n.max(1);
    let comp = |i: usize| -> f64 {
        let b = &p[i * size..];
        match ty {
            gl::UNSIGNED_BYTE if integer => b[0] as f64,
            gl::UNSIGNED_BYTE => b[0] as f64 / 255.0,
            gl::BYTE if integer => b[0] as i8 as f64,
            gl::BYTE => (b[0] as i8 as f64 / 127.0).max(-1.0),
            gl::UNSIGNED_SHORT if format == gl::DEPTH_COMPONENT => u16::from_ne_bytes([b[0], b[1]]) as f64 / 65535.0,
            gl::UNSIGNED_SHORT => u16::from_ne_bytes([b[0], b[1]]) as f64,
            gl::SHORT => i16::from_ne_bytes([b[0], b[1]]) as f64,
            gl::UNSIGNED_INT if format == gl::DEPTH_COMPONENT => {
                u32::from_ne_bytes([b[0], b[1], b[2], b[3]]) as f64 / 4294967295.0
            }
            gl::UNSIGNED_INT => u32::from_ne_bytes([b[0], b[1], b[2], b[3]]) as f64,
            gl::INT => i32::from_ne_bytes([b[0], b[1], b[2], b[3]]) as f64,
            gl::HALF_FLOAT => f16_to_f32(u16::from_ne_bytes([b[0], b[1]])) as f64,
            gl::FLOAT => f32::from_ne_bytes([b[0], b[1], b[2], b[3]]) as f64,
            _ => 0.0,
        }
    };
    match format {
        gl::RGBA | gl::RGBA_INTEGER => [comp(0), comp(1), comp(2), comp(3)],
        gl::BGRA_EXT => [comp(2), comp(1), comp(0), comp(3)],
        gl::RGB | gl::RGB_INTEGER => [comp(0), comp(1), comp(2), 1.0],
        gl::RG | gl::RG_INTEGER => [comp(0), comp(1), 0.0, 1.0],
        gl::RED | gl::RED_INTEGER => [comp(0), 0.0, 0.0, 1.0],
        gl::LUMINANCE_ALPHA => [comp(0), comp(0), comp(0), comp(1)],
        gl::LUMINANCE => [comp(0), comp(0), comp(0), 1.0],
        gl::ALPHA => [0.0, 0.0, 0.0, comp(0)],
        gl::DEPTH_COMPONENT => [comp(0), 0.0, 0.0, 0.0],
        _ => [0.0, 0.0, 0.0, 1.0],
    }
}

/// Encodes RGBA into one client pixel (`glReadPixels`).
pub(crate) fn encode_client(format: u32, ty: u32, v: [f64; 4], out: &mut Vec<u8>) {
    let un = |x: f64, bits: u32| (x.clamp(0.0, 1.0) * ((1u64 << bits) - 1) as f64).round() as u32;
    let integer = matches!(format, gl::RGBA_INTEGER | gl::RGB_INTEGER | gl::RG_INTEGER | gl::RED_INTEGER);
    match ty {
        gl::UNSIGNED_SHORT_4_4_4_4 => {
            let p = un(v[0], 4) << 12 | un(v[1], 4) << 8 | un(v[2], 4) << 4 | un(v[3], 4);
            return out.extend_from_slice(&(p as u16).to_ne_bytes());
        }
        gl::UNSIGNED_SHORT_5_5_5_1 => {
            let p = un(v[0], 5) << 11 | un(v[1], 5) << 6 | un(v[2], 5) << 1 | un(v[3], 1);
            return out.extend_from_slice(&(p as u16).to_ne_bytes());
        }
        gl::UNSIGNED_SHORT_5_6_5 => {
            let p = un(v[0], 5) << 11 | un(v[1], 6) << 5 | un(v[2], 5);
            return out.extend_from_slice(&(p as u16).to_ne_bytes());
        }
        gl::UNSIGNED_INT_2_10_10_10_REV => {
            let p = if integer {
                let q = |x: f64, b: u32| (x as i64 as u32) & ((1 << b) - 1);
                q(v[0], 10) | q(v[1], 10) << 10 | q(v[2], 10) << 20 | q(v[3], 2) << 30
            } else {
                un(v[0], 10) | un(v[1], 10) << 10 | un(v[2], 10) << 20 | un(v[3], 2) << 30
            };
            return out.extend_from_slice(&p.to_ne_bytes());
        }
        gl::UNSIGNED_INT_10F_11F_11F_REV => {
            let p = f32_to_uf(v[0] as f32, 6) | f32_to_uf(v[1] as f32, 6) << 11 | f32_to_uf(v[2] as f32, 5) << 22;
            return out.extend_from_slice(&p.to_ne_bytes());
        }
        _ => {}
    }
    let comps: &[usize] = match format {
        gl::RGBA | gl::RGBA_INTEGER => &[0, 1, 2, 3],
        gl::RGB | gl::RGB_INTEGER => &[0, 1, 2],
        gl::RG | gl::RG_INTEGER => &[0, 1],
        gl::RED | gl::RED_INTEGER => &[0],
        gl::LUMINANCE_ALPHA => &[0, 3],
        gl::LUMINANCE => &[0],
        gl::ALPHA => &[3],
        _ => &[0, 1, 2, 3],
    };
    for &c in comps {
        let x = v[c];
        match ty {
            gl::UNSIGNED_BYTE if integer => out.push(x as i64 as u8),
            gl::UNSIGNED_BYTE => out.push(un(x, 8) as u8),
            gl::BYTE if integer => out.push(x as i64 as i8 as u8),
            gl::BYTE => out.push((x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8),
            gl::UNSIGNED_SHORT => out.extend_from_slice(&(x as i64 as u16).to_ne_bytes()),
            gl::SHORT => out.extend_from_slice(&(x as i64 as i16).to_ne_bytes()),
            gl::UNSIGNED_INT => out.extend_from_slice(&(x as i64 as u32).to_ne_bytes()),
            gl::INT => out.extend_from_slice(&(x as i64 as i32).to_ne_bytes()),
            gl::HALF_FLOAT => out.extend_from_slice(&f32_to_f16(x as f32).to_ne_bytes()),
            _ => out.extend_from_slice(&(x as f32).to_ne_bytes()),
        }
    }
}

/// Applies a destination format's component set to an RGBA value, as GL
/// does when converting to an internal format (`glCopyTexImage2D` too).
pub(crate) fn store_components(v: [f64; 4], dst: Components) -> [f64; 4] {
    let [r, g, b, a] = v;
    let a = if dst.alpha { a } else { 1.0 };
    if dst.luminance {
        return [r, r, r, a];
    }
    match dst.color {
        0 => [0.0, 0.0, 0.0, a],
        1 => [r, 0.0, 0.0, a],
        2 => [r, g, 0.0, a],
        _ => [r, g, b, a],
    }
}

/// Converts client pixels to tightly packed texels of `dst`. `layout` locates
/// the pixels of a `width` x `height` x `depth` box in `src`; missing source
/// bytes read as zero.
pub(crate) fn unpack(
    src: &[u8],
    layout: &ClientLayout,
    size: (usize, usize, usize),
    format: u32,
    ty: u32,
    dst: &ImageFormat,
) -> Vec<u8> {
    let (w, h, d) = size;
    let fast = dst.storage == StorageFormat::Rgba8 && format == gl::RGBA && ty == gl::UNSIGNED_BYTE;
    let texel = dst.storage.texel_size();
    let mut out = Vec::with_capacity(w * h * d * texel);
    let zero = [0u8; 16];
    for z in 0..d {
        for y in 0..h {
            let row = layout.offset(0, y, z);
            if fast && dst.components.alpha {
                match src.get(row..row + w * 4) {
                    Some(r) => out.extend_from_slice(r),
                    None => out.resize(out.len() + w * 4, 0),
                }
                continue;
            }
            for x in 0..w {
                let o = row + x * layout.bpp;
                let p = src.get(o..o + layout.bpp).unwrap_or(&zero[..layout.bpp]);
                let v = decode_client(format, ty, p);
                let v = if dst.storage.is_color() { store_components(v, dst.components) } else { v };
                dst.storage.encode(v, &mut out);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_alignment() {
        assert_eq!(image_layout(3, 2, gl::RGB, gl::UNSIGNED_BYTE, 4), Some((12, 21)));
        assert_eq!(image_layout(3, 2, gl::RGB, gl::UNSIGNED_BYTE, 1), Some((9, 18)));
        assert_eq!(image_layout(1, 3, gl::ALPHA, gl::UNSIGNED_BYTE, 8), Some((8, 17)));
    }

    #[test]
    fn layout_skips() {
        let store = PixelStore {
            alignment: 4,
            row_length: 5,
            skip_rows: 1,
            skip_pixels: 2,
            image_height: 3,
            skip_images: 1,
        };
        let l = client_layout(2, 2, 2, gl::RGBA, gl::UNSIGNED_BYTE, &store).unwrap();
        assert_eq!((l.row_pitch, l.image_pitch, l.start), (20, 60, 60 + 20 + 8));
        assert_eq!(l.end, l.start + 60 + 20 + 8);
    }

    #[test]
    fn unpack_565_and_luminance() {
        let v: u16 = 0b11111_000000_11111;
        let f = texture_format(gl::RGB, gl::RGB, gl::UNSIGNED_SHORT_5_6_5, false).unwrap();
        let l = client_layout(1, 1, 1, gl::RGB, gl::UNSIGNED_SHORT_5_6_5, &PixelStore { alignment: 4, ..Default::default() }).unwrap();
        let out = unpack(&v.to_ne_bytes(), &l, (1, 1, 1), gl::RGB, gl::UNSIGNED_SHORT_5_6_5, &f);
        assert_eq!(out, [255, 0, 255, 255]);
        let f = texture_format(gl::LUMINANCE_ALPHA, gl::LUMINANCE_ALPHA, gl::UNSIGNED_BYTE, false).unwrap();
        let l = client_layout(1, 1, 1, gl::LUMINANCE_ALPHA, gl::UNSIGNED_BYTE, &PixelStore { alignment: 4, ..Default::default() }).unwrap();
        let out = unpack(&[7, 9], &l, (1, 1, 1), gl::LUMINANCE_ALPHA, gl::UNSIGNED_BYTE, &f);
        assert_eq!(out, [7, 7, 7, 9]);
    }

    #[test]
    fn small_floats_round_trip() {
        for v in [0.0f32, 1.0, 0.5, 3.75, 65000.0, 1e-5] {
            assert!((f16_to_f32(f32_to_f16(v)) - v).abs() <= v * 1e-3 + 1e-7, "{v}");
            let back = uf_to_f32(f32_to_uf(v, 6), 6);
            assert!((back - v).abs() <= v * 2e-2 + 1e-6, "{v} -> {back}");
        }
        let p = encode_rgb9e5([1.0, 0.5, 0.25]);
        assert_eq!(decode_rgb9e5(p), [1.0, 0.5, 0.25]);
    }
}
