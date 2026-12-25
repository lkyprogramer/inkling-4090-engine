// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! A short list whose entries are named by keys that are never given out twice. An index names whatever moved into its place; a key names
//! its entry or, once that is gone, nothing.

use std::fmt;
use std::marker::PhantomData;

/// Names one entry of a [`Shelf`] for as long as the shelf lives. Later entries have greater keys.
pub(super) struct Key<T>(u64, PhantomData<fn() -> T>);

impl<T> Clone for Key<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Key<T> {}

impl<T> PartialEq for Key<T> {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}

impl<T> Eq for Key<T> {}

impl<T> PartialOrd for Key<T> {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl<T> Ord for Key<T> {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.cmp(&o.0)
    }
}

impl<T> fmt::Debug for Key<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}

/// Entries in the order of their keys, the order they were put in.
pub(super) struct Shelf<T> {
    items: Vec<(Key<T>, T)>,
    last: u64,
}

impl<T> Default for Shelf<T> {
    fn default() -> Self {
        Self { items: Vec::new(), last: 0 }
    }
}

impl<T> Shelf<T> {
    pub(super) fn put(&mut self, x: T) -> Key<T> {
        self.last += 1;
        let k = Key(self.last, PhantomData);
        self.items.push((k, x));
        k
    }

    fn at(&self, k: Key<T>) -> Option<usize> {
        self.items.binary_search_by_key(&k, |e| e.0).ok()
    }

    pub(super) fn get(&self, k: Key<T>) -> Option<&T> {
        self.at(k).map(|i| &self.items[i].1)
    }

    pub(super) fn get_mut(&mut self, k: Key<T>) -> Option<&mut T> {
        self.at(k).map(|i| &mut self.items[i].1)
    }

    pub(super) fn take(&mut self, k: Key<T>) -> Option<T> {
        self.at(k).map(|i| self.items.remove(i).1)
    }

    /// An entry taken out goes back under its key.
    pub(super) fn put_back(&mut self, k: Key<T>, x: T) {
        debug_assert!(k.0 <= self.last, "{k:?} is not of this shelf");
        match self.items.binary_search_by_key(&k, |e| e.0) {
            Ok(_) => debug_assert!(false, "{k:?} is on the shelf already"),
            Err(i) => self.items.insert(i, (k, x)),
        }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (Key<T>, &T)> {
        self.items.iter().map(|(k, x)| (*k, x))
    }

    pub(super) fn iter_mut(&mut self) -> impl Iterator<Item = (Key<T>, &mut T)> {
        self.items.iter_mut().map(|(k, x)| (*k, x))
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &T> {
        self.items.iter().map(|(_, x)| x)
    }

    /// The first entry that satisfies `f`.
    pub(super) fn find(&self, f: impl Fn(&T) -> bool) -> Option<Key<T>> {
        self.items.iter().find(|(_, x)| f(x)).map(|e| e.0)
    }

    pub(super) fn len(&self) -> usize {
        self.items.len()
    }
}

#[cfg(test)]
mod tests {
    use super::Shelf;

    #[test]
    fn a_key_names_its_entry_or_nothing() {
        let mut s = Shelf::default();
        let k: Vec<_> = ["a", "b", "c", "d"].into_iter().map(|x| s.put(x)).collect();
        assert_eq!(s.take(k[0]), Some("a"));
        // The others moved up; their keys still find them.
        assert_eq!((s.get(k[2]), s.get(k[0])), (Some(&"c"), None));
        assert_eq!((s.take(k[0]), s.find(|x| *x == "c")), (None, Some(k[2])));
        assert_eq!(s.take(k[3]), Some("d"));
        // The last key is not used again.
        let e = s.put("e");
        assert!(e > k[3] && s.get(k[3]).is_none());
        s.put_back(k[0], "a");
        assert_eq!(s.values().copied().collect::<Vec<_>>(), ["a", "b", "c", "e"]);
        assert_eq!(s.iter().map(|(_, x)| *x).max(), Some("e"));
    }
}
