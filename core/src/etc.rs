//! CPU decoding of the ETC2 and EAC formats that ES 3.0 requires: wgpu only
//! samples them natively with `TEXTURE_COMPRESSION_ETC2`, which desktop
//! adapters lack.

use crate::format::f32_to_f16;
use crate::gl;

const MODIFIERS: [[i32; 2]; 8] = [[2, 8], [5, 17], [9, 29], [13, 42], [18, 60], [24, 80], [33, 106], [47, 183]];
const DISTANCES: [i32; 8] = [3, 6, 11, 16, 23, 32, 41, 64];
const EAC: [[i32; 8]; 16] = [
    [-3, -6, -9, -15, 2, 5, 8, 14],
    [-3, -7, -10, -13, 2, 6, 9, 12],
    [-2, -5, -8, -13, 1, 4, 7, 12],
    [-2, -4, -6, -13, 1, 3, 5, 12],
    [-3, -6, -8, -12, 2, 5, 7, 11],
    [-3, -7, -9, -11, 2, 6, 8, 10],
    [-4, -7, -8, -11, 3, 6, 7, 10],
    [-3, -5, -8, -11, 2, 4, 7, 10],
    [-2, -6, -8, -10, 1, 5, 7, 9],
    [-2, -5, -8, -10, 1, 4, 7, 9],
    [-2, -4, -8, -10, 1, 3, 7, 9],
    [-2, -5, -7, -10, 1, 4, 6, 9],
    [-3, -4, -7, -10, 2, 3, 6, 9],
    [-1, -2, -3, -10, 0, 1, 2, 9],
    [-4, -6, -8, -9, 3, 5, 7, 8],
    [-3, -5, -7, -9, 2, 4, 6, 8],
];

/// Bytes per 4x4 block.
pub(crate) fn block_size(format: u32) -> usize {
    match format {
        gl::COMPRESSED_RG11_EAC | gl::COMPRESSED_SIGNED_RG11_EAC | gl::COMPRESSED_RGBA8_ETC2_EAC | gl::COMPRESSED_SRGB8_ALPHA8_ETC2_EAC => 16,
        _ => 8,
    }
}

fn ext4(v: u64) -> i32 {
    let v = (v & 15) as i32;
    (v << 4) | v
}

fn ext5(v: i32) -> i32 {
    (v << 3) | (v >> 2)
}

fn clamp8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Decodes an ETC2 RGB block into 16 RGBA texels (index `x * 4 + y`).
/// `punchthrough` selects RGB8_PUNCHTHROUGH_ALPHA1_ETC2.
fn decode_etc2(block: &[u8], punchthrough: bool) -> [[u8; 4]; 16] {
    let b = u64::from_be_bytes(block[..8].try_into().unwrap());
    let mut out = [[0u8, 0, 0, 255]; 16];
    let diff = (b >> 33) & 1 == 1;
    let flip = (b >> 32) & 1 == 1;
    let opaque = !punchthrough || diff;
    let index = |i: usize| (((b >> (16 + i)) & 1) << 1 | ((b >> i) & 1)) as usize;
    if !diff && !punchthrough {
        let c1 = [ext4(b >> 60), ext4(b >> 52), ext4(b >> 44)];
        let c2 = [ext4(b >> 56), ext4(b >> 48), ext4(b >> 40)];
        let cw = [((b >> 37) & 7) as usize, ((b >> 34) & 7) as usize];
        return sub_blocks(&mut out, [c1, c2], cw, flip, true, index);
    }
    let r = ((b >> 59) & 31) as i32;
    let g = ((b >> 51) & 31) as i32;
    let bl = ((b >> 43) & 31) as i32;
    let signed3 = |v: u64| ((v & 7) as i32) << 29 >> 29;
    let r2 = r + signed3(b >> 56);
    let g2 = g + signed3(b >> 48);
    let b2 = bl + signed3(b >> 40);
    let paint = |out: &mut [[u8; 4]; 16], colors: [[i32; 3]; 4]| {
        for (i, px) in out.iter_mut().enumerate() {
            let idx = index(i);
            if !opaque && idx == 2 {
                *px = [0, 0, 0, 0];
            } else {
                let c = colors[idx];
                *px = [clamp8(c[0]), clamp8(c[1]), clamp8(c[2]), 255];
            }
        }
    };
    if !(0..32).contains(&r2) {
        let c1 = [ext4(((b >> 59) & 3) << 2 | ((b >> 56) & 3)), ext4(b >> 52), ext4(b >> 48)];
        let c2 = [ext4(b >> 44), ext4(b >> 40), ext4(b >> 36)];
        let d = DISTANCES[(((b >> 34) & 3) << 1 | ((b >> 32) & 1)) as usize];
        let add = |c: [i32; 3], d: i32| [c[0] + d, c[1] + d, c[2] + d];
        paint(&mut out, [c1, add(c2, d), c2, add(c2, -d)]);
        return out;
    }
    if !(0..32).contains(&g2) {
        let r1 = (b >> 59) & 15;
        let g1 = ((b >> 56) & 7) << 1 | ((b >> 52) & 1);
        let b1 = ((b >> 51) & 1) << 3 | ((b >> 47) & 7);
        let (rr2, gg2, bb2) = ((b >> 43) & 15, (b >> 39) & 15, (b >> 35) & 15);
        let v1 = r1 << 8 | g1 << 4 | b1;
        let v2 = rr2 << 8 | gg2 << 4 | bb2;
        let di = (((b >> 34) & 1) << 2 | ((b >> 32) & 1) << 1 | (v1 >= v2) as u64) as usize;
        let d = DISTANCES[di];
        let c1 = [ext4(r1), ext4(g1), ext4(b1)];
        let c2 = [ext4(rr2), ext4(gg2), ext4(bb2)];
        let add = |c: [i32; 3], d: i32| [c[0] + d, c[1] + d, c[2] + d];
        paint(&mut out, [add(c1, d), add(c1, -d), add(c2, d), add(c2, -d)]);
        return out;
    }
    if !(0..32).contains(&b2) {
        let e6 = |v: u64| {
            let v = (v & 63) as i32;
            (v << 2) | (v >> 4)
        };
        let e7 = |v: u64| {
            let v = (v & 127) as i32;
            (v << 1) | (v >> 6)
        };
        let ro = e6(b >> 57);
        let go = e7(((b >> 56) & 1) << 6 | ((b >> 49) & 63));
        let bo = e6(((b >> 48) & 1) << 5 | ((b >> 43) & 3) << 3 | ((b >> 39) & 7));
        let rh = e6(((b >> 34) & 31) << 1 | ((b >> 32) & 1));
        let gh = e7(b >> 25);
        let bh = e6(b >> 19);
        let rv = e6(b >> 13);
        let gv = e7(b >> 6);
        let bv = e6(b);
        for x in 0..4i32 {
            for y in 0..4i32 {
                let f = |o: i32, h: i32, v: i32| clamp8((x * (h - o) + y * (v - o) + 4 * o + 2) >> 2);
                out[(x * 4 + y) as usize] = [f(ro, rh, rv), f(go, gh, gv), f(bo, bh, bv), 255];
            }
        }
        return out;
    }
    let c1 = [ext5(r), ext5(g), ext5(bl)];
    let c2 = [ext5(r2), ext5(g2), ext5(b2)];
    let cw = [((b >> 37) & 7) as usize, ((b >> 34) & 7) as usize];
    sub_blocks(&mut out, [c1, c2], cw, flip, opaque, index)
}

fn sub_blocks(
    out: &mut [[u8; 4]; 16],
    colors: [[i32; 3]; 2],
    cw: [usize; 2],
    flip: bool,
    opaque: bool,
    index: impl Fn(usize) -> usize,
) -> [[u8; 4]; 16] {
    for x in 0..4 {
        for y in 0..4 {
            let i = x * 4 + y;
            let s = if flip { (y >= 2) as usize } else { (x >= 2) as usize };
            let [a, b] = MODIFIERS[cw[s]];
            let idx = index(i);
            let m = match (idx, opaque) {
                (2, false) => {
                    out[i] = [0, 0, 0, 0];
                    continue;
                }
                (0, false) => 0,
                (0, true) => a,
                (1, _) => b,
                (2, true) => -a,
                _ => -b,
            };
            let c = colors[s];
            out[i] = [clamp8(c[0] + m), clamp8(c[1] + m), clamp8(c[2] + m), 255];
        }
    }
    *out
}

/// Decodes an EAC block to 16 values (index `x * 4 + y`): alpha bytes, or
/// 11-bit values normalized to [0, 1] / [-1, 1].
fn decode_eac(block: &[u8], eleven: bool, signed: bool) -> [f64; 16] {
    let base = if signed { (block[0] as i8 as i32).max(-127) } else { block[0] as i32 };
    let mult = (block[1] >> 4) as i32;
    let table = EAC[(block[1] & 15) as usize];
    let bits = u64::from_be_bytes(block[..8].try_into().unwrap());
    let mut out = [0.0; 16];
    for (i, o) in out.iter_mut().enumerate() {
        let m = table[((bits >> (45 - 3 * i)) & 7) as usize];
        *o = if !eleven {
            (base + m * mult).clamp(0, 255) as f64
        } else if signed {
            let v = if mult == 0 { base * 8 + m } else { base * 8 + m * mult * 8 };
            v.clamp(-1023, 1023) as f64 / 1023.0
        } else {
            let v = if mult == 0 { base * 8 + 4 + m } else { base * 8 + 4 + m * mult * 8 };
            v.clamp(0, 2047) as f64 / 2047.0
        };
    }
    out
}

/// Decodes a compressed image to tightly packed texels of its storage
/// format (RGBA8 for ETC2, R16F/RG16F for EAC). Missing data reads as zero.
pub(crate) fn decompress(format: u32, data: &[u8], width: u32, height: u32, depth: u32) -> Vec<u8> {
    let (w, h, d) = (width as usize, height as usize, depth as usize);
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let bs = block_size(format);
    let channels = match format {
        gl::COMPRESSED_R11_EAC | gl::COMPRESSED_SIGNED_R11_EAC => 1,
        gl::COMPRESSED_RG11_EAC | gl::COMPRESSED_SIGNED_RG11_EAC => 2,
        _ => 0,
    };
    let texel = if channels == 0 { 4 } else { channels * 2 };
    let mut out = vec![0u8; w * h * d * texel];
    let zero = [0u8; 16];
    for z in 0..d {
        for by in 0..bh {
            for bx in 0..bw {
                let o = ((z * bh + by) * bw + bx) * bs;
                let block = data.get(o..o + bs).unwrap_or(&zero[..bs]);
                let mut texels = [[0u8; 4]; 16];
                let mut values = [[0.0f64; 16]; 2];
                match format {
                    gl::COMPRESSED_R11_EAC | gl::COMPRESSED_SIGNED_R11_EAC => {
                        values[0] = decode_eac(block, true, format == gl::COMPRESSED_SIGNED_R11_EAC)
                    }
                    gl::COMPRESSED_RG11_EAC | gl::COMPRESSED_SIGNED_RG11_EAC => {
                        let s = format == gl::COMPRESSED_SIGNED_RG11_EAC;
                        values[0] = decode_eac(&block[..8], true, s);
                        values[1] = decode_eac(&block[8..], true, s);
                    }
                    gl::COMPRESSED_RGBA8_ETC2_EAC | gl::COMPRESSED_SRGB8_ALPHA8_ETC2_EAC => {
                        texels = decode_etc2(&block[8..], false);
                        let a = decode_eac(&block[..8], false, false);
                        for (t, a) in texels.iter_mut().zip(a) {
                            t[3] = a as u8;
                        }
                    }
                    gl::COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2 | gl::COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2 => {
                        texels = decode_etc2(block, true)
                    }
                    _ => texels = decode_etc2(block, false),
                }
                for x in 0..4 {
                    for y in 0..4 {
                        let (px, py) = (bx * 4 + x, by * 4 + y);
                        if px >= w || py >= h {
                            continue;
                        }
                        let dst = ((z * h + py) * w + px) * texel;
                        let i = x * 4 + y;
                        if channels == 0 {
                            out[dst..dst + 4].copy_from_slice(&texels[i]);
                        } else {
                            for c in 0..channels {
                                let v = f32_to_f16(values[c][i] as f32).to_le_bytes();
                                out[dst + c * 2..dst + c * 2 + 2].copy_from_slice(&v);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn individual_mode_block() {
        // R1=R2=8, G=4, B=2 (4-bit), table 0 on both halves, all indices 0.
        let block = [0x88, 0x44, 0x22, 0x00, 0, 0, 0, 0];
        let t = decode_etc2(&block, false);
        assert_eq!(t[0], [0x88 + 2, 0x44 + 2, 0x22 + 2, 255]);
    }

    #[test]
    fn eac_alpha_constant() {
        // Base 200, multiplier 0: every index adds 0.
        let block = [200, 0x0d, 0x92, 0x49, 0x24, 0x92, 0x49, 0x24];
        let a = decode_eac(&block, false, false);
        assert!(a.iter().all(|&v| v == 200.0 + EAC[13][4] as f64 * 0.0));
    }
}
