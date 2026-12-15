use crate::hash::FxHashMap;

/// Internal identity of a GL object, stable across name deletion and reuse:
/// a slot index in the low 32 bits and the slot's generation in the high 32,
/// so a key is never reused for another object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Key(pub u64);

impl Key {
    fn index(self) -> usize {
        self.0 as u32 as usize
    }

    fn generation(self) -> u32 {
        (self.0 >> 32) as u32
    }
}

struct Slot<T> {
    obj: T,
    name: Option<u32>,
    /// The name the object had before it was deleted, still reported by
    /// queries on containers that keep it alive.
    former_name: u32,
    refs: u32,
}

struct Entry<T> {
    generation: u32,
    slot: Option<Slot<T>>,
}

/// One GL object namespace. Names map to objects; an object outlives its name
/// while something (a framebuffer attachment, a vertex array binding) still
/// refers to it. Objects live in a slab indexed by key.
pub(crate) struct Store<T> {
    names: FxHashMap<u32, Option<Key>>,
    entries: Vec<Entry<T>>,
    free: Vec<u32>,
    next_name: u32,
    /// Counts calls that may change an object or which objects exist.
    mutations: u64,
}

impl<T> Default for Store<T> {
    fn default() -> Self {
        Store {
            names: FxHashMap::default(),
            entries: Vec::new(),
            free: Vec::new(),
            next_name: 1,
            mutations: 0,
        }
    }
}

impl<T> Store<T> {
    pub fn gen_name(&mut self) -> u32 {
        while self.names.contains_key(&self.next_name) || self.next_name == 0 {
            self.next_name = self.next_name.wrapping_add(1);
        }
        let name = self.next_name;
        self.names.insert(name, None);
        self.next_name = self.next_name.wrapping_add(1);
        name
    }

    pub fn key(&self, name: u32) -> Option<Key> {
        self.names.get(&name).copied().flatten()
    }

    /// Whether `name` was generated (or used) and not deleted.
    pub fn is_generated(&self, name: u32) -> bool {
        self.names.contains_key(&name)
    }

    pub fn is_object(&self, name: u32) -> bool {
        name != 0 && self.key(name).is_some()
    }

    /// Returns the object for `name`, creating it with `make` if the name is
    /// unused or only generated.
    pub fn get_or_create(&mut self, name: u32, make: impl FnOnce() -> T) -> Key {
        if let Some(key) = self.key(name) {
            return key;
        }
        let key = self.insert_unnamed(make());
        self.slot_mut(key).unwrap().name = Some(name);
        self.names.insert(name, Some(key));
        key
    }

    fn slot(&self, key: Key) -> Option<&Slot<T>> {
        self.entries
            .get(key.index())
            .filter(|e| e.generation == key.generation())
            .and_then(|e| e.slot.as_ref())
    }

    fn slot_mut(&mut self, key: Key) -> Option<&mut Slot<T>> {
        self.entries
            .get_mut(key.index())
            .filter(|e| e.generation == key.generation())
            .and_then(|e| e.slot.as_mut())
    }

    /// Changes whenever an object may have been changed, created or
    /// destroyed.
    pub fn mutations(&self) -> u64 {
        self.mutations
    }

    fn remove(&mut self, key: Key) {
        self.mutations += 1;
        if let Some(e) = self.entries.get_mut(key.index()).filter(|e| e.generation == key.generation()) {
            if e.slot.take().is_some() {
                e.generation = e.generation.wrapping_add(1);
                if e.generation != 0 {
                    self.free.push(key.index() as u32);
                }
            }
        }
    }

    pub fn insert_unnamed(&mut self, obj: T) -> Key {
        self.mutations += 1;
        let slot = Slot {
            obj,
            name: None,
            former_name: 0,
            refs: 0,
        };
        let index = match self.free.pop() {
            Some(i) => i as usize,
            None => {
                self.entries.push(Entry { generation: 1, slot: None });
                self.entries.len() - 1
            }
        };
        let e = &mut self.entries[index];
        e.slot = Some(slot);
        Key((e.generation as u64) << 32 | index as u64)
    }

    /// Frees `name`. Returns the object's key if it had one; the object is
    /// dropped unless references remain.
    pub fn delete_name(&mut self, name: u32) -> Option<Key> {
        let key = self.names.remove(&name)??;
        let slot = self.slot_mut(key)?;
        slot.name = None;
        slot.former_name = name;
        if slot.refs == 0 {
            self.remove(key);
        }
        Some(key)
    }

    pub fn add_ref(&mut self, key: Key) {
        if let Some(slot) = self.slot_mut(key) {
            slot.refs += 1;
        }
    }

    pub fn release(&mut self, key: Key) {
        if let Some(slot) = self.slot_mut(key) {
            slot.refs = slot.refs.saturating_sub(1);
            if slot.refs == 0 && slot.name.is_none() {
                self.remove(key);
            }
        }
    }

    /// Whether something other than the name keeps the object alive.
    pub fn is_referenced(&self, key: Key) -> bool {
        self.slot(key).is_some_and(|s| s.refs > 0)
    }

    pub fn name_of(&self, key: Key) -> u32 {
        self.slot(key).map_or(0, |s| s.name.unwrap_or(s.former_name))
    }

    pub fn get(&self, key: Key) -> Option<&T> {
        self.slot(key).map(|s| &s.obj)
    }

    pub fn get_mut(&mut self, key: Key) -> Option<&mut T> {
        self.mutations += 1;
        self.slot_mut(key).map(|s| &mut s.obj)
    }

    pub fn by_name(&self, name: u32) -> Option<&T> {
        self.get(self.key(name)?)
    }

}
