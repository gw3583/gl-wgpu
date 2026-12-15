use crate::backend::{Occlusion, Stamp};
use crate::gl;
use crate::store::Key;
use crate::{Context, GlError};

/// An ES 3.0 query object.
#[derive(Clone, Debug, Default)]
pub(crate) struct QueryObject {
    /// The target of the first `glBeginQuery` or `glQueryCounterEXT`; 0
    /// before that.
    pub target: u32,
    pub result: u32,
    pub occlusion: Option<Occlusion>,
    pub timer: Option<TimerQuery>,
}

/// The GPU timestamps behind a `GL_TIME_ELAPSED_EXT` or `GL_TIMESTAMP_EXT`
/// query, replaced by the result in nanoseconds once it is known.
#[derive(Clone, Debug)]
pub(crate) enum TimerQuery {
    Begun(Stamp),
    Elapsed(Stamp, Stamp),
    Timestamp(Stamp),
    Done(u64),
}

/// The query active for one target.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ActiveQuery {
    pub key: Key,
    pub value: u32,
}

const TIMER_SLOT: usize = 3;

/// Bits of `GL_QUERY_COUNTER_BITS_EXT`: results are nanoseconds in a `u64`.
/// wgpu does not report the device's valid timestamp bits.
const TIMER_COUNTER_BITS: i32 = 64;

impl Context {
    /// Index into `Context::active_queries`.
    fn query_slot(&self, target: u32) -> Option<usize> {
        match target {
            gl::ANY_SAMPLES_PASSED => Some(0),
            gl::ANY_SAMPLES_PASSED_CONSERVATIVE => Some(1),
            gl::TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN => Some(2),
            gl::TIME_ELAPSED_EXT if self.caps.timer_query => Some(TIMER_SLOT),
            _ => None,
        }
    }

    fn is_active_query(&self, key: Key) -> bool {
        self.active_queries.iter().flatten().any(|q| q.key == key)
    }

    pub(crate) fn gen_queries_impl(&mut self, n: i32, ids: &mut [u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for id in ids.iter_mut().take(n as usize) {
            *id = self.queries.gen_name();
        }
    }

    pub(crate) fn delete_queries_impl(&mut self, n: i32, ids: &[u32]) {
        if n < 0 {
            return self.record_error(GlError::InvalidValue);
        }
        for &id in ids.iter().take(n as usize) {
            if let Some(key) = self.queries.key(id) {
                for slot in &mut self.active_queries {
                    if slot.is_some_and(|q| q.key == key) {
                        *slot = None;
                    }
                }
            }
            self.queries.delete_name(id);
        }
    }

    pub(crate) fn begin_query_impl(&mut self, target: u32, id: u32) {
        let Some(slot) = self.query_slot(target) else {
            return self.record_error(GlError::InvalidEnum);
        };
        let other_occlusion = match slot {
            0 => self.active_queries[1].is_some(),
            1 => self.active_queries[0].is_some(),
            _ => false,
        };
        if id == 0 || !self.queries.is_generated(id) || self.active_queries[slot].is_some() || other_occlusion {
            return self.record_error(GlError::InvalidOperation);
        }
        let key = self.queries.get_or_create(id, QueryObject::default);
        if self.is_active_query(key) {
            return self.record_error(GlError::InvalidOperation);
        }
        let q = self.queries.get_mut(key).unwrap();
        if q.target != 0 && q.target != target {
            return self.record_error(GlError::InvalidOperation);
        }
        q.target = target;
        q.occlusion = None;
        q.timer = None;
        self.active_queries[slot] = Some(ActiveQuery { key, value: 0 });
        if slot < 2 {
            self.gpu.begin_occlusion();
        }
        if slot == TIMER_SLOT {
            let begin = self.gpu.write_timestamp();
            self.queries.get_mut(key).unwrap().timer = Some(begin.map_or(TimerQuery::Done(0), TimerQuery::Begun));
        }
    }

    pub(crate) fn end_query_impl(&mut self, target: u32) {
        let Some(slot) = self.query_slot(target) else {
            return self.record_error(GlError::InvalidEnum);
        };
        let Some(q) = self.active_queries[slot].take() else {
            return self.record_error(GlError::InvalidOperation);
        };
        let occlusion = (slot < 2).then(|| self.gpu.end_occlusion());
        let end = if slot == TIMER_SLOT { self.gpu.write_timestamp() } else { None };
        if let Some(obj) = self.queries.get_mut(q.key) {
            obj.result = q.value;
            obj.occlusion = occlusion;
            if slot == TIMER_SLOT {
                obj.timer = Some(match (obj.timer.take(), end) {
                    (Some(TimerQuery::Begun(b)), Some(e)) => TimerQuery::Elapsed(b, e),
                    _ => TimerQuery::Done(0),
                });
            }
        }
    }

    pub(crate) fn get_queryiv_impl(&mut self, target: u32, pname: u32) -> Option<i32> {
        let timestamp = target == gl::TIMESTAMP_EXT && self.caps.timer_query;
        let slot = self.query_slot(target);
        if slot.is_none() && !timestamp {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        match pname {
            gl::CURRENT_QUERY => {
                Some(slot.and_then(|s| self.active_queries[s]).map_or(0, |q| self.queries.name_of(q.key)) as i32)
            }
            gl::QUERY_COUNTER_BITS_EXT if timestamp || slot == Some(TIMER_SLOT) => Some(TIMER_COUNTER_BITS),
            _ => {
                self.record_error(GlError::InvalidEnum);
                None
            }
        }
    }

    /// `glGetQueryObject*v`: the result or its availability, unclamped.
    fn query_object_value(&mut self, id: u32, pname: u32) -> Option<u64> {
        if !matches!(pname, gl::QUERY_RESULT | gl::QUERY_RESULT_AVAILABLE) {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let key = self.queries.key(id).filter(|k| self.queries.get(*k).is_some_and(|q| q.target != 0));
        let Some(key) = key.filter(|k| !self.is_active_query(*k)) else {
            self.record_error(GlError::InvalidOperation);
            return None;
        };
        let wait = pname == gl::QUERY_RESULT;
        let obj = self.queries.get(key).unwrap();
        if let Some(timer) = obj.timer.clone() {
            let v = match &timer {
                TimerQuery::Done(v) => Some(*v),
                TimerQuery::Elapsed(b, e) => self.gpu.elapsed_ns(b, e, wait),
                TimerQuery::Timestamp(s) => self.gpu.timestamp_ns(s, wait),
                TimerQuery::Begun(_) => Some(0),
            };
            if let Some(v) = v {
                self.queries.get_mut(key).unwrap().timer = Some(TimerQuery::Done(v));
            }
            return Some(if wait { v.unwrap_or(0) } else { v.is_some() as u64 });
        }
        let Some(occlusion) = obj.occlusion.clone() else {
            return Some(if wait { obj.result as u64 } else { 1 });
        };
        let r = self.gpu.occlusion_result(&occlusion, wait);
        Some(match pname {
            gl::QUERY_RESULT => r.unwrap_or(false) as u64,
            _ => r.is_some() as u64,
        })
    }

    pub(crate) fn get_query_objectuiv_impl(&mut self, id: u32, pname: u32) -> Option<u32> {
        self.query_object_value(id, pname).map(|v| v.min(u32::MAX as u64) as u32)
    }

    /// Records `GL_INVALID_OPERATION` when `GL_EXT_disjoint_timer_query` is
    /// not advertised, and `GL_INVALID_ENUM` for a target an ES 2.0 context
    /// only has through the extension.
    fn timer_ext_call(&mut self, target: Option<u32>, allowed_es2: &[u32]) -> bool {
        if !self.caps.timer_query {
            self.record_error(GlError::InvalidOperation);
            return false;
        }
        if let Some(t) = target {
            if !self.es3 && !allowed_es2.contains(&t) {
                self.record_error(GlError::InvalidEnum);
                return false;
            }
        }
        true
    }

    // GL_EXT_disjoint_timer_query. In an ES 3.0 context the EXT forms of
    // the ES 3.0 query functions behave like them.
    pub fn gen_queries_ext(&mut self, n: i32, ids: &mut [u32]) {
        if self.timer_ext_call(None, &[]) {
            self.gen_queries_impl(n, ids)
        }
    }
    pub fn delete_queries_ext(&mut self, n: i32, ids: &[u32]) {
        if self.timer_ext_call(None, &[]) {
            self.delete_queries_impl(n, ids)
        }
    }
    pub fn is_query_ext(&mut self, id: u32) -> bool {
        self.timer_ext_call(None, &[]) && self.queries.is_object(id)
    }
    pub fn begin_query_ext(&mut self, target: u32, id: u32) {
        if self.timer_ext_call(Some(target), &[gl::TIME_ELAPSED_EXT]) {
            self.begin_query_impl(target, id)
        }
    }
    pub fn end_query_ext(&mut self, target: u32) {
        if self.timer_ext_call(Some(target), &[gl::TIME_ELAPSED_EXT]) {
            self.end_query_impl(target)
        }
    }
    pub fn get_queryiv_ext(&mut self, target: u32, pname: u32) -> Option<i32> {
        if !self.timer_ext_call(Some(target), &[gl::TIME_ELAPSED_EXT, gl::TIMESTAMP_EXT]) {
            return None;
        }
        self.get_queryiv_impl(target, pname)
    }

    /// `glQueryCounterEXT`: records the GPU time once all previous commands
    /// have finished.
    pub fn query_counter_ext(&mut self, id: u32, target: u32) {
        if !self.timer_ext_call(None, &[]) {
            return;
        }
        if target != gl::TIMESTAMP_EXT {
            return self.record_error(GlError::InvalidEnum);
        }
        if id == 0 || !self.queries.is_generated(id) {
            return self.record_error(GlError::InvalidOperation);
        }
        let key = self.queries.get_or_create(id, QueryObject::default);
        if self.is_active_query(key) {
            return self.record_error(GlError::InvalidOperation);
        }
        let q = self.queries.get_mut(key).unwrap();
        if q.target != 0 && q.target != target {
            return self.record_error(GlError::InvalidOperation);
        }
        q.target = target;
        q.occlusion = None;
        let stamp = self.gpu.write_timestamp();
        self.queries.get_mut(key).unwrap().timer = Some(stamp.map_or(TimerQuery::Done(0), TimerQuery::Timestamp));
    }

    pub fn get_query_objectiv_ext(&mut self, id: u32, pname: u32) -> Option<i32> {
        if !self.timer_ext_call(None, &[]) {
            return None;
        }
        self.query_object_value(id, pname).map(|v| v.min(i32::MAX as u64) as i32)
    }
    pub fn get_query_objectuiv_ext(&mut self, id: u32, pname: u32) -> Option<u32> {
        if !self.timer_ext_call(None, &[]) {
            return None;
        }
        self.get_query_objectuiv_impl(id, pname)
    }
    pub fn get_query_objecti64v_ext(&mut self, id: u32, pname: u32) -> Option<i64> {
        if !self.timer_ext_call(None, &[]) {
            return None;
        }
        self.query_object_value(id, pname).map(|v| v.min(i64::MAX as u64) as i64)
    }
    pub fn get_query_objectui64v_ext(&mut self, id: u32, pname: u32) -> Option<u64> {
        if !self.timer_ext_call(None, &[]) {
            return None;
        }
        self.query_object_value(id, pname)
    }
    /// `glGetInteger64vEXT`, for ES 2.0 contexts; the same as
    /// `get_integer64v`.
    pub fn get_integer64v_ext(&mut self, pname: u32) -> Vec<i64> {
        if !self.timer_ext_call(None, &[]) {
            return Vec::new();
        }
        self.get_integer64v(pname)
    }
}
