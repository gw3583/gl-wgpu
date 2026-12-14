use crate::gl;
use crate::{Context, GlError};

/// Sampling state shared by texture objects and ES 3.0 sampler objects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SamplerParams {
    pub min_filter: u32,
    pub mag_filter: u32,
    pub wrap_s: u32,
    pub wrap_t: u32,
    pub wrap_r: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub compare_mode: u32,
    pub compare_func: u32,
}

impl Default for SamplerParams {
    fn default() -> Self {
        SamplerParams {
            min_filter: gl::NEAREST_MIPMAP_LINEAR,
            mag_filter: gl::LINEAR,
            wrap_s: gl::REPEAT,
            wrap_t: gl::REPEAT,
            wrap_r: gl::REPEAT,
            min_lod: -1000.0,
            max_lod: 1000.0,
            compare_mode: gl::NONE,
            compare_func: gl::LEQUAL,
        }
    }
}

fn is_wrap(v: u32) -> bool {
    matches!(v, gl::REPEAT | gl::CLAMP_TO_EDGE | gl::MIRRORED_REPEAT)
}

fn is_compare_func(v: u32) -> bool {
    (gl::NEVER..=gl::ALWAYS).contains(&v)
}

impl SamplerParams {
    /// Sets `pname`; false if `pname` or the value is not a valid enum.
    pub fn set(&mut self, pname: u32, value: f64, es3: bool) -> bool {
        let e = if value.fract() == 0.0 && value >= 0.0 && value <= u32::MAX as f64 {
            value as u32
        } else {
            u32::MAX
        };
        match pname {
            gl::TEXTURE_MIN_FILTER if (gl::NEAREST_MIPMAP_NEAREST..=gl::LINEAR_MIPMAP_LINEAR).contains(&e)
                || matches!(e, gl::NEAREST | gl::LINEAR) =>
            {
                self.min_filter = e
            }
            gl::TEXTURE_MAG_FILTER if matches!(e, gl::NEAREST | gl::LINEAR) => self.mag_filter = e,
            gl::TEXTURE_WRAP_S if is_wrap(e) => self.wrap_s = e,
            gl::TEXTURE_WRAP_T if is_wrap(e) => self.wrap_t = e,
            gl::TEXTURE_WRAP_R if es3 && is_wrap(e) => self.wrap_r = e,
            gl::TEXTURE_MIN_LOD if es3 => self.min_lod = value as f32,
            gl::TEXTURE_MAX_LOD if es3 => self.max_lod = value as f32,
            gl::TEXTURE_COMPARE_MODE if es3 && matches!(e, gl::NONE | gl::COMPARE_REF_TO_TEXTURE) => {
                self.compare_mode = e
            }
            gl::TEXTURE_COMPARE_FUNC if es3 && is_compare_func(e) => self.compare_func = e,
            _ => return false,
        }
        true
    }

    pub fn get(&self, pname: u32, es3: bool) -> Option<f64> {
        Some(match pname {
            gl::TEXTURE_MIN_FILTER => self.min_filter as f64,
            gl::TEXTURE_MAG_FILTER => self.mag_filter as f64,
            gl::TEXTURE_WRAP_S => self.wrap_s as f64,
            gl::TEXTURE_WRAP_T => self.wrap_t as f64,
            gl::TEXTURE_WRAP_R if es3 => self.wrap_r as f64,
            gl::TEXTURE_MIN_LOD if es3 => self.min_lod as f64,
            gl::TEXTURE_MAX_LOD if es3 => self.max_lod as f64,
            gl::TEXTURE_COMPARE_MODE if es3 => self.compare_mode as f64,
            gl::TEXTURE_COMPARE_FUNC if es3 => self.compare_func as f64,
            _ => return None,
        })
    }
}

impl Context {
    pub(crate) fn gen_samplers_impl(&mut self, n: i32, out: &mut [u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for s in out.iter_mut().take(n as usize) {
            *s = self.samplers.gen_name();
            self.samplers.get_or_create(*s, SamplerParams::default);
        }
    }

    pub(crate) fn delete_samplers_impl(&mut self, n: i32, samplers: &[u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for &name in samplers.iter().take(n as usize) {
            if let Some(key) = self.samplers.key(name) {
                for unit in &mut self.bindings.samplers {
                    if *unit == Some(key) {
                        *unit = None;
                    }
                }
            }
            self.samplers.delete_name(name);
        }
    }

    pub(crate) fn bind_sampler_impl(&mut self, unit: u32, sampler: u32) {
        if unit >= self.caps.max_combined_texture_units {
            return self.record_error(GlError::InvalidValue);
        }
        let key = if sampler == 0 {
            None
        } else {
            match self.samplers.key(sampler) {
                Some(k) => Some(k),
                None => return self.record_error(GlError::InvalidOperation),
            }
        };
        self.bindings.samplers[unit as usize] = key;
    }

    pub(crate) fn sampler_parameter(&mut self, sampler: u32, pname: u32, value: f64) {
        let Some(key) = self.samplers.key(sampler) else {
            return self.record_error(GlError::InvalidOperation);
        };
        let s = self.samplers.get_mut(key).unwrap();
        if !s.set(pname, value, true) {
            self.record_error(GlError::InvalidEnum);
        }
    }

    pub(crate) fn get_sampler_parameter(&mut self, sampler: u32, pname: u32) -> Option<f64> {
        let Some(key) = self.samplers.key(sampler) else {
            self.record_error(GlError::InvalidOperation);
            return None;
        };
        let v = self.samplers.get(key).unwrap().get(pname, true);
        if v.is_none() {
            self.record_error(GlError::InvalidEnum);
        }
        v
    }
}
