use std::collections::HashMap;

/// Internal identity of a GL object, stable across name deletion and reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Key(pub u64);

struct Slot<T> {
    obj: T,
    name: Option<u32>,
    /// The name the object had before it was deleted, still reported by
    /// queries on containers that keep it alive.
    former_name: u32,
    refs: u32,
}

/// One GL object namespace. Names map to objects; an object outlives its name
/// while something (a framebuffer attachment, a vertex array binding) still
/// refers to it.
pub(crate) struct Store<T> {
    names: HashMap<u32, Option<Key>>,
    objects: HashMap<Key, Slot<T>>,
    next_name: u32,
    next_key: u64,
}

impl<T> Default for Store<T> {
    fn default() -> Self {
        Store {
            names: HashMap::new(),
            objects: HashMap::new(),
            next_name: 1,
            next_key: 1,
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
        self.objects.get_mut(&key).unwrap().name = Some(name);
        self.names.insert(name, Some(key));
        key
    }

    pub fn insert_unnamed(&mut self, obj: T) -> Key {
        let key = Key(self.next_key);
        self.next_key += 1;
        self.objects.insert(
            key,
            Slot {
                obj,
                name: None,
                former_name: 0,
                refs: 0,
            },
        );
        key
    }

    /// Frees `name`. Returns the object's key if it had one; the object is
    /// dropped unless references remain.
    pub fn delete_name(&mut self, name: u32) -> Option<Key> {
        let key = self.names.remove(&name)??;
        let slot = self.objects.get_mut(&key)?;
        slot.name = None;
        slot.former_name = name;
        if slot.refs == 0 {
            self.objects.remove(&key);
        }
        Some(key)
    }

    pub fn add_ref(&mut self, key: Key) {
        if let Some(slot) = self.objects.get_mut(&key) {
            slot.refs += 1;
        }
    }

    pub fn release(&mut self, key: Key) {
        if let Some(slot) = self.objects.get_mut(&key) {
            slot.refs = slot.refs.saturating_sub(1);
            if slot.refs == 0 && slot.name.is_none() {
                self.objects.remove(&key);
            }
        }
    }

    /// Whether something other than the name keeps the object alive.
    pub fn is_referenced(&self, key: Key) -> bool {
        self.objects.get(&key).is_some_and(|s| s.refs > 0)
    }

    pub fn name_of(&self, key: Key) -> u32 {
        self.objects.get(&key).map_or(0, |s| s.name.unwrap_or(s.former_name))
    }

    pub fn get(&self, key: Key) -> Option<&T> {
        self.objects.get(&key).map(|s| &s.obj)
    }

    pub fn get_mut(&mut self, key: Key) -> Option<&mut T> {
        self.objects.get_mut(&key).map(|s| &mut s.obj)
    }

    pub fn by_name(&self, name: u32) -> Option<&T> {
        self.get(self.key(name)?)
    }

}
