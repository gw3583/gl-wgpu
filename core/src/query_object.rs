use crate::backend::Occlusion;
use crate::gl;
use crate::store::Key;
use crate::{Context, GlError};

/// An ES 3.0 query object.
#[derive(Clone, Debug, Default)]
pub(crate) struct QueryObject {
    /// The target of the first `glBeginQuery`; 0 before that.
    pub target: u32,
    pub result: u32,
    pub occlusion: Option<Occlusion>,
}

/// The query active for one target.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ActiveQuery {
    pub key: Key,
    pub value: u32,
}

/// Index into `Context::active_queries`.
fn query_slot(target: u32) -> Option<usize> {
    match target {
        gl::ANY_SAMPLES_PASSED => Some(0),
        gl::ANY_SAMPLES_PASSED_CONSERVATIVE => Some(1),
        gl::TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN => Some(2),
        _ => None,
    }
}

impl Context {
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
        let Some(slot) = query_slot(target) else {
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
        if self.active_queries.iter().flatten().any(|q| q.key == key) {
            return self.record_error(GlError::InvalidOperation);
        }
        let q = self.queries.get_mut(key).unwrap();
        if q.target != 0 && q.target != target {
            return self.record_error(GlError::InvalidOperation);
        }
        q.target = target;
        q.occlusion = None;
        self.active_queries[slot] = Some(ActiveQuery { key, value: 0 });
        if slot < 2 {
            self.gpu.begin_occlusion();
        }
    }

    pub(crate) fn end_query_impl(&mut self, target: u32) {
        let Some(slot) = query_slot(target) else {
            return self.record_error(GlError::InvalidEnum);
        };
        let Some(q) = self.active_queries[slot].take() else {
            return self.record_error(GlError::InvalidOperation);
        };
        let occlusion = (slot < 2).then(|| self.gpu.end_occlusion());
        if let Some(obj) = self.queries.get_mut(q.key) {
            obj.result = q.value;
            obj.occlusion = occlusion;
        }
    }

    pub(crate) fn get_queryiv_impl(&mut self, target: u32, pname: u32) -> Option<i32> {
        let Some(slot) = query_slot(target) else {
            self.record_error(GlError::InvalidEnum);
            return None;
        };
        if pname != gl::CURRENT_QUERY {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        Some(self.active_queries[slot].map_or(0, |q| self.queries.name_of(q.key)) as i32)
    }

    pub(crate) fn get_query_objectuiv_impl(&mut self, id: u32, pname: u32) -> Option<u32> {
        if !matches!(pname, gl::QUERY_RESULT | gl::QUERY_RESULT_AVAILABLE) {
            self.record_error(GlError::InvalidEnum);
            return None;
        }
        let key = self.queries.key(id).filter(|k| self.queries.get(*k).is_some_and(|q| q.target != 0));
        let Some(key) = key.filter(|k| !self.active_queries.iter().flatten().any(|q| q.key == *k)) else {
            self.record_error(GlError::InvalidOperation);
            return None;
        };
        let obj = self.queries.get(key).unwrap();
        let Some(occlusion) = obj.occlusion.clone() else {
            return Some(if pname == gl::QUERY_RESULT { obj.result } else { 1 });
        };
        let r = self.gpu.occlusion_result(&occlusion, pname == gl::QUERY_RESULT);
        Some(match pname {
            gl::QUERY_RESULT => r.unwrap_or(false) as u32,
            _ => r.is_some() as u32,
        })
    }
}
