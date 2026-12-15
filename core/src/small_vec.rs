//! A vector of `Copy` values that keeps up to `N` of them inline and moves to
//! the heap beyond that, for per-draw lists whose length is almost always
//! small.

use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};

pub(crate) struct SmallVec<T: Copy, const N: usize> {
    len: usize,
    inline: [MaybeUninit<T>; N],
    heap: Option<Vec<T>>,
}

impl<T: Copy, const N: usize> SmallVec<T, N> {
    pub fn new() -> Self {
        SmallVec {
            len: 0,
            inline: [const { MaybeUninit::uninit() }; N],
            heap: None,
        }
    }

    pub fn push(&mut self, value: T) {
        if let Some(heap) = &mut self.heap {
            heap.push(value);
        } else if self.len < N {
            self.inline[self.len].write(value);
            self.len += 1;
        } else {
            let mut heap = Vec::with_capacity(N * 2);
            heap.extend_from_slice(self.as_slice());
            heap.push(value);
            self.heap = Some(heap);
        }
    }

    pub fn pop(&mut self) -> Option<T> {
        match &mut self.heap {
            Some(heap) => heap.pop(),
            None if self.len > 0 => {
                self.len -= 1;
                Some(unsafe { self.inline[self.len].assume_init() })
            }
            None => None,
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
        self.heap = None;
    }

    pub fn as_slice(&self) -> &[T] {
        match &self.heap {
            Some(heap) => heap,
            // The first `len` elements are initialized.
            None => unsafe { std::slice::from_raw_parts(self.inline.as_ptr() as *const T, self.len) },
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match &mut self.heap {
            Some(heap) => heap,
            None => unsafe { std::slice::from_raw_parts_mut(self.inline.as_mut_ptr() as *mut T, self.len) },
        }
    }
}

impl<T: Copy, const N: usize> Default for SmallVec<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy, const N: usize> Clone for SmallVec<T, N> {
    fn clone(&self) -> Self {
        self.iter().copied().collect()
    }
}

impl<T: Copy, const N: usize> Deref for SmallVec<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy, const N: usize> DerefMut for SmallVec<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy, const N: usize> FromIterator<T> for SmallVec<T, N> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut v = SmallVec::new();
        v.extend(iter);
        v
    }
}

impl<T: Copy, const N: usize> Extend<T> for SmallVec<T, N> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        for x in iter {
            self.push(x);
        }
    }
}

impl<'a, T: Copy, const N: usize> IntoIterator for &'a SmallVec<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<T: Copy + PartialEq, const N: usize> PartialEq for SmallVec<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Eq, const N: usize> Eq for SmallVec<T, N> {}

impl<T: Copy + std::hash::Hash, const N: usize> std::hash::Hash for SmallVec<T, N> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state)
    }
}

impl<T: Copy + std::fmt::Debug, const N: usize> std::fmt::Debug for SmallVec<T, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::SmallVec;

    #[test]
    fn spills_to_the_heap() {
        let mut v: SmallVec<u32, 2> = SmallVec::new();
        v.push(1);
        v.push(2);
        assert_eq!(&v[..], &[1, 2]);
        v.push(3);
        assert_eq!(&v[..], &[1, 2, 3]);
        assert_eq!(v.pop(), Some(3));
        v[0] = 7;
        assert_eq!(&v[..], &[7, 2]);
        v.clear();
        assert!(v.is_empty());
        assert_eq!(v.pop(), None);
        let w: SmallVec<u32, 2> = (0..5).collect();
        assert_eq!(w.clone(), w);
        assert_eq!(w.len(), 5);
    }
}
