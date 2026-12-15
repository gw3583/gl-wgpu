use crate::buffer::IndexedBuffer;
use crate::gl;
use crate::store::Key;
use crate::{Context, GlError};

/// Capture writes storage buffers, so these exceed the ES 3.0 minimums.
pub(crate) const MAX_INTERLEAVED_COMPONENTS: u32 = 128;
pub(crate) const MAX_SEPARATE_COMPONENTS: u32 = 64;

/// A transform feedback object. The bound one's buffer bindings live in
/// `Bindings::transform_feedback_buffers` and its state in `Context::tf`.
#[derive(Clone, Debug, Default)]
pub(crate) struct TransformFeedback {
    pub buffers: Vec<IndexedBuffer>,
    pub state: TfState,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TfState {
    pub active: bool,
    pub paused: bool,
    pub primitive_mode: u32,
    /// The executable captured from, fixed by `glBeginTransformFeedback`.
    pub executable: Option<u64>,
    /// Vertices captured since `glBeginTransformFeedback`.
    pub written: u32,
}

/// What one draw captures.
pub(crate) struct CapturePlan {
    pub buffers: Vec<Key>,
    pub params: crate::backend::Transient,
    pub vertices: u32,
    pub vertices_per_primitive: u32,
}

impl Context {
    pub(crate) fn tf_active_unpaused(&self) -> bool {
        self.tf.active && !self.tf.paused
    }

    pub(crate) fn gen_transform_feedbacks_impl(&mut self, n: i32, ids: &mut [u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for id in ids.iter_mut().take(n as usize) {
            *id = self.transform_feedbacks.gen_name();
        }
    }

    pub(crate) fn delete_transform_feedbacks_impl(&mut self, n: i32, ids: &[u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        let ids = &ids[..(n as usize).min(ids.len())];
        for &id in ids {
            let Some(key) = self.transform_feedbacks.key(id) else { continue };
            let active = if self.bound_tf == Some(key) {
                self.tf.active
            } else {
                self.transform_feedbacks.get(key).is_some_and(|t| t.state.active)
            };
            if active {
                return self.record_error(GlError::InvalidOperation);
            }
        }
        for &id in ids {
            if id == 0 {
                continue;
            }
            if let Some(key) = self.transform_feedbacks.key(id) {
                if self.bound_tf == Some(key) {
                    self.bind_tf_object(None);
                }
                let held: Vec<Key> = self.transform_feedbacks.get(key).map_or(Vec::new(), |t| {
                    t.buffers.iter().filter_map(|b| b.buffer).collect()
                });
                for k in held {
                    self.buffers.release(k);
                }
            }
            self.transform_feedbacks.delete_name(id);
        }
    }

    pub(crate) fn bind_transform_feedback_impl(&mut self, target: u32, id: u32) {
        if target != gl::TRANSFORM_FEEDBACK {
            return self.record_error(GlError::InvalidEnum);
        }
        if self.tf_active_unpaused() || (id != 0 && !self.transform_feedbacks.is_generated(id)) {
            return self.record_error(GlError::InvalidOperation);
        }
        let key = (id != 0).then(|| {
            let n = self.bindings.transform_feedback_buffers.len();
            self.transform_feedbacks.get_or_create(id, || TransformFeedback {
                buffers: vec![IndexedBuffer::default(); n],
                state: TfState::default(),
            })
        });
        self.bind_tf_object(key);
    }

    fn bind_tf_object(&mut self, key: Option<Key>) {
        if key == self.bound_tf {
            return;
        }
        let incoming = match key {
            None => std::mem::take(&mut self.default_tf),
            Some(k) => std::mem::take(self.transform_feedbacks.get_mut(k).unwrap()),
        };
        let outgoing = TransformFeedback {
            buffers: std::mem::replace(&mut self.bindings.transform_feedback_buffers, incoming.buffers),
            state: std::mem::replace(&mut self.tf, incoming.state),
        };
        match self.bound_tf {
            None => self.default_tf = outgoing,
            Some(k) => {
                if let Some(slot) = self.transform_feedbacks.get_mut(k) {
                    *slot = outgoing;
                }
            }
        }
        self.bound_tf = key;
    }

    pub(crate) fn begin_transform_feedback_impl(&mut self, primitive_mode: u32) {
        if !matches!(primitive_mode, gl::POINTS | gl::LINES | gl::TRIANGLES) {
            return self.record_error(GlError::InvalidEnum);
        }
        if self.tf.active {
            return self.record_error(GlError::InvalidOperation);
        }
        let Some(exec) = self.bindings.executable else {
            return self.record_error(GlError::InvalidOperation);
        };
        let e = &self.executables[&exec];
        let n = e.linked.transform_feedback_varyings.len();
        if n == 0 {
            return self.record_error(GlError::InvalidOperation);
        }
        let needed = if e.tf_mode == gl::SEPARATE_ATTRIBS { n } else { 1 };
        if self.bindings.transform_feedback_buffers[..needed].iter().any(|b| b.buffer.is_none()) {
            return self.record_error(GlError::InvalidOperation);
        }
        self.tf = TfState {
            active: true,
            paused: false,
            primitive_mode,
            executable: Some(exec),
            written: 0,
        };
    }

    /// Plans the capture of a non-indexed draw of `count` vertices from
    /// `first` (in the backend's vertex numbering) per instance: the
    /// buffers, the `vs_tf` parameters and how many vertices fit.
    pub(crate) fn tf_capture_plan(&mut self, mode: u32, first: u32, count: u32, instances: u32) -> Option<CapturePlan> {
        let exec = self.current_executable()?;
        let tf = exec.linked.transform_feedback.as_ref()?;
        let strides: Vec<u32> = tf.buffers.iter().map(|b| b.stride).collect();
        let vpp = crate::draw::vertices_per_primitive(mode) as u32;
        let mut buffers = Vec::new();
        let mut bases = [0u32; 4];
        let mut room = u64::MAX;
        for (i, &stride) in strides.iter().enumerate() {
            let bound = self.bindings.transform_feedback_buffers.get(i).copied()?;
            let key = bound.buffer?;
            let len = self.buffers.get(key)?.data.len();
            let end = if bound.size == 0 { len } else { (bound.offset + bound.size).min(len) };
            let base = bound.offset as u64 + self.tf.written as u64 * stride as u64;
            room = room.min((end as u64).saturating_sub(base) / stride.max(1) as u64);
            if i < 4 {
                bases[i] = (base / 4) as u32;
            }
            buffers.push(key);
        }
        for &k in &buffers {
            self.buffers.get_mut(k).unwrap().sync(&mut self.gpu)?;
        }
        let total = count as u64 * instances as u64;
        let vertices = total.min(room / vpp as u64 * vpp as u64) as u32;
        let words = [first, count, 0, vertices, bases[0], bases[1], bases[2], bases[3]];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let align = self.gpu.limits.min_uniform_buffer_offset_alignment as u64;
        let params = self.gpu.transient(&bytes, align);
        Some(CapturePlan {
            buffers,
            params,
            vertices,
            vertices_per_primitive: vpp,
        })
    }

    pub(crate) fn finish_capture(&mut self, plan: &CapturePlan) {
        self.tf.written += plan.vertices;
        for &k in &plan.buffers {
            if let Some(b) = self.buffers.get_mut(k) {
                b.gpu_written = true;
                b.forget_stream();
            }
        }
        if let Some(q) = &mut self.active_queries[2] {
            q.value += plan.vertices / plan.vertices_per_primitive;
        }
    }

    pub(crate) fn end_transform_feedback_impl(&mut self) {
        if !self.tf.active {
            return self.record_error(GlError::InvalidOperation);
        }
        self.tf = TfState::default();
    }

    pub(crate) fn pause_transform_feedback_impl(&mut self, pause: bool) {
        if !self.tf.active || self.tf.paused == pause {
            return self.record_error(GlError::InvalidOperation);
        }
        if !pause && self.tf.executable != self.bindings.executable {
            return self.record_error(GlError::InvalidOperation);
        }
        self.tf.paused = pause;
    }
}
