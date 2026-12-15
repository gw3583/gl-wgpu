//! Reuse of wgpu bind groups between draws that bind the same resources.

use std::sync::{Arc, Mutex};

pub(crate) use crate::hash::{FxHashMap, FxHashSet};

/// Ids of GPU objects that have been dropped, collected so that cached bind
/// groups holding them can be released.
#[derive(Clone, Default)]
pub(crate) struct Graveyard(Arc<Mutex<Vec<u64>>>);

impl Graveyard {
    pub fn bury(&self, id: u64) {
        if let Ok(mut ids) = self.0.lock() {
            ids.push(id);
        }
    }

    fn take(&self) -> Vec<u64> {
        self.0.lock().map(|mut ids| std::mem::take(&mut *ids)).unwrap_or_default()
    }
}

/// Reports `id` to the graveyard when dropped.
pub(crate) struct Tombstone {
    id: u64,
    graveyard: Graveyard,
}

impl Tombstone {
    pub fn new(id: u64, graveyard: &Graveyard) -> Self {
        Tombstone {
            id,
            graveyard: graveyard.clone(),
        }
    }
}

impl Drop for Tombstone {
    fn drop(&mut self) {
        self.graveyard.bury(self.id);
    }
}

struct Entry {
    group: wgpu::BindGroup,
    /// Ids of the textures, buffers and transient chunks the group holds.
    refs: Box<[u64]>,
    last_used: u64,
}

/// Submissions an entry may go unused before it is dropped.
const MAX_AGE: u64 = 256;
/// Entries beyond which unused ones are dropped at once.
const MAX_ENTRIES: usize = 4096;

/// Bind groups keyed by layout and the identity of every bound resource.
/// Resource ids are never reused, so a key cannot match a group built for
/// a deleted or reallocated object; such groups are released when their
/// objects are dropped (through the graveyard) or after `MAX_AGE`
/// submissions without use.
pub(crate) struct BindGroupCache {
    map: FxHashMap<Box<[u64]>, Entry>,
    /// Scratch key and resource ids built by the caller before `get`.
    pub key: Vec<u64>,
    pub refs: Vec<u64>,
    pub graveyard: Graveyard,
    pub enabled: bool,
    epoch: u64,
    pub created: u64,
    pub hits: u64,
}

impl BindGroupCache {
    pub fn new() -> Self {
        BindGroupCache {
            map: FxHashMap::default(),
            key: Vec::new(),
            refs: Vec::new(),
            graveyard: Graveyard::default(),
            enabled: std::env::var_os("GL_WGPU_NO_BIND_GROUP_CACHE").is_none(),
            epoch: 0,
            created: 0,
            hits: 0,
        }
    }

    pub fn begin(&mut self) {
        self.key.clear();
        self.refs.clear();
    }

    /// The group for the current `key`, if cached.
    pub fn get(&mut self) -> Option<wgpu::BindGroup> {
        if !self.enabled {
            return None;
        }
        let e = self.map.get_mut(self.key.as_slice())?;
        e.last_used = self.epoch;
        self.hits += 1;
        Some(e.group.clone())
    }

    /// Records a group created for the current `key` and `refs`.
    pub fn insert(&mut self, group: &wgpu::BindGroup) {
        self.created += 1;
        if !self.enabled {
            return;
        }
        if self.map.len() >= MAX_ENTRIES {
            let epoch = self.epoch;
            self.map.retain(|_, e| e.last_used == epoch);
            if self.map.len() >= MAX_ENTRIES {
                self.map.clear();
            }
        }
        self.map.insert(
            self.key.as_slice().into(),
            Entry {
                group: group.clone(),
                refs: self.refs.as_slice().into(),
                last_used: self.epoch,
            },
        );
    }

    /// Called after each submission: drops groups that hold dead objects
    /// or have not been used for a while.
    pub fn end_submit(&mut self) {
        self.epoch += 1;
        let dead = self.graveyard.take();
        if self.map.is_empty() {
            return;
        }
        if !dead.is_empty() {
            let dead: FxHashSet<u64> = dead.into_iter().collect();
            self.map.retain(|_, e| !e.refs.iter().any(|id| dead.contains(id)));
        }
        if self.epoch % 32 == 0 {
            let epoch = self.epoch;
            self.map.retain(|_, e| e.last_used + MAX_AGE > epoch);
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }
}
