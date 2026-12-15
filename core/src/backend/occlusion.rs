//! Occlusion queries. A GL query spans any number of draws and passes, a wgpu
//! occlusion query covers one draw in one pass: each draw recorded while a GL
//! query is active gets its own wgpu query, and the GL result is whether any
//! of them passed samples.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::{wgpu, Gpu};

const SET_SIZE: u32 = 1024;

pub(crate) struct OcclusionRun {
    pub(super) set: wgpu::QuerySet,
    used: u32,
    segments: Vec<(wgpu::Buffer, u32)>,
}

#[derive(Default)]
struct OcclusionState {
    segments: Vec<(wgpu::Buffer, u32)>,
    mapping: bool,
    result: Option<bool>,
}

/// The result of one GL occlusion query.
#[derive(Clone)]
pub struct Occlusion {
    state: Arc<Mutex<OcclusionState>>,
    mapped: Arc<AtomicUsize>,
    failed: Arc<AtomicBool>,
    /// The submission that resolves the query.
    submission: u64,
}

impl std::fmt::Debug for Occlusion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Occlusion")
    }
}

impl Gpu {
    fn new_query_set(&self) -> wgpu::QuerySet {
        self.dev.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Occlusion,
            count: SET_SIZE,
        })
    }

    pub fn begin_occlusion(&mut self) {
        self.end_pass();
        self.occlusion = Some(OcclusionRun {
            set: self.new_query_set(),
            used: 0,
            segments: Vec::new(),
        });
    }

    /// Resolves the queries recorded in the current set; the pass must be
    /// ended.
    fn resolve_occlusion_set(&mut self) {
        let Some(run) = self.occlusion.as_mut() else { return };
        if run.used == 0 {
            return;
        }
        let n = run.used;
        let size = n as u64 * 8;
        let resolve = self.dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fresh = self.new_query_set();
        let run = self.occlusion.as_mut().unwrap();
        let set = std::mem::replace(&mut run.set, fresh);
        run.used = 0;
        run.segments.push((readback.clone(), n));
        let encoder = self.encoder();
        encoder.resolve_query_set(&set, 0..n, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, size);
    }

    pub fn end_occlusion(&mut self) -> Occlusion {
        self.end_pass();
        self.resolve_occlusion_set();
        let run = self.occlusion.take();
        let segments = run.map_or(Vec::new(), |r| r.segments);
        let result = segments.is_empty().then_some(false);
        Occlusion {
            state: Arc::new(Mutex::new(OcclusionState {
                segments,
                mapping: false,
                result,
            })),
            mapped: Arc::new(AtomicUsize::new(0)),
            failed: Arc::new(AtomicBool::new(false)),
            submission: self.fence(),
        }
    }

    /// Makes the open pass fit the occlusion state and returns the wgpu
    /// query index for the next draw, if a GL query is active. Called
    /// after `set_target`.
    pub(super) fn prepare_occlusion_draw(&mut self) -> Option<u32> {
        let active = self.occlusion.is_some();
        if self.pass.is_some() && self.pass_queries != active {
            self.end_pass();
        }
        if self.occlusion.as_ref().is_some_and(|r| r.used == SET_SIZE) {
            self.end_pass();
            self.resolve_occlusion_set();
        }
        self.ensure_pass();
        let run = self.occlusion.as_mut()?;
        if !self.pass_queries {
            return None;
        }
        run.used += 1;
        Some(run.used - 1)
    }

    /// The query's result, once the GPU has produced it. With `wait`,
    /// blocks until then.
    pub fn occlusion_result(&mut self, q: &Occlusion, wait: bool) -> Option<bool> {
        let mut state = q.state.lock().unwrap();
        if let Some(r) = state.result {
            return Some(r);
        }
        if !state.mapping {
            drop(state);
            if q.submission > self.submitted {
                self.submit();
            }
            state = q.state.lock().unwrap();
            state.mapping = true;
            for (buffer, _) in &state.segments {
                let mapped = q.mapped.clone();
                let failed = q.failed.clone();
                buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                    if r.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    mapped.fetch_add(1, Ordering::AcqRel);
                });
            }
        }
        let n = state.segments.len();
        let poll = if wait { wgpu::PollType::wait_indefinitely() } else { wgpu::PollType::Poll };
        let _ = self.poll_device(poll);
        if q.mapped.load(Ordering::Acquire) < n {
            if !wait {
                return None;
            }
            while q.mapped.load(Ordering::Acquire) < n {
                let _ = self.poll_device(wgpu::PollType::wait_indefinitely());
            }
        }
        if q.failed.load(Ordering::Acquire) {
            state.segments.clear();
            self.internal_error("occlusion query readback failed".into());
            state.result = Some(true);
            return Some(true);
        }
        let mut any = false;
        for (buffer, count) in state.segments.drain(..) {
            {
                match buffer.slice(..).get_mapped_range() {
                    Ok(data) => {
                        any |= data[..count as usize * 8]
                            .chunks(8)
                            .any(|c| u64::from_ne_bytes(c.try_into().unwrap()) != 0)
                    }
                    Err(_) => any = true,
                }
            }
            buffer.unmap();
        }
        state.result = Some(any);
        Some(any)
    }
}
