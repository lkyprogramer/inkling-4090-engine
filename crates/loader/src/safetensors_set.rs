// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! A multi-shard safetensors checkpoint: `model.safetensors.index.json` (its `weight_map` names the
//! shard of every tensor) plus the shards, or a single `model.safetensors`. Every indexed tensor
//! must be in the shard the index names and every tensor of a shard must be indexed to that shard,
//! so a stale, mixed or partly downloaded directory is an error rather than a partial load. Shard
//! names must be plain file names. Reads are bounded byte ranges of one tensor (positioned reads,
//! no mmap), so a caller can take one row of a large table without reading the rest.

use crate::safetensors::{Safetensors, StTensor};
use astral_core::{AstralError, Result};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

fn bad(m: String) -> AstralError {
    AstralError::Invalid(format!("safetensors set: {m}"))
}

/// Validates that a `weight_map` shard entry is a plain filename within the checkpoint directory.
pub(crate) fn validate_shard_filename(tensor: &str, shard: &str) -> Result<()> {
    let mut components = Path::new(shard).components();
    let single_normal = matches!((components.next(), components.next()), (Some(Component::Normal(_)), None));
    if shard.is_empty() || shard.contains('/') || shard.contains('\\') || shard.starts_with('.') || !single_normal {
        return Err(AstralError::Invalid(format!("{tensor}: shard {shard:?} is not a plain file name")));
    }
    Ok(())
}

/// A tensor found once by name ([`SafetensorsSet::locate`]), for repeated reads without the name lookups
/// ([`SafetensorsSet::read_located`]).
#[derive(Debug, Clone)]
pub struct TensorLoc {
    shard: usize,
    t: StTensor,
}

impl TensorLoc {
    pub fn tensor(&self) -> &StTensor {
        &self.t
    }
}

pub struct SafetensorsSet {
    dir: PathBuf,
    shards: Vec<(String, Safetensors)>,
    index: BTreeMap<String, usize>,
}

impl SafetensorsSet {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let idx_path = dir.join("model.safetensors.index.json");
        let mut shards = Vec::new();
        let mut index = BTreeMap::new();
        if idx_path.is_file() {
            let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&idx_path)?).map_err(|e| bad(format!("index JSON: {e}")))?;
            let map = v.get("weight_map").and_then(|m| m.as_object()).ok_or_else(|| bad("index has no weight_map object".into()))?;
            let mut by_file: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for (name, f) in map {
                let f = f.as_str().ok_or_else(|| bad(format!("{name}: shard is not a string")))?;
                validate_shard_filename(name, f)?;
                by_file.entry(f.to_string()).or_default().push(name.clone());
            }
            for (f, names) in by_file {
                let st = Safetensors::open(dir.join(&f))?;
                let i = shards.len();
                for n in &names {
                    if st.tensor(n).is_none() {
                        return Err(bad(format!("{n}: indexed in {f} but not present there")));
                    }
                    index.insert(n.clone(), i);
                }
                shards.push((f, st));
            }
            for (i, (f, st)) in shards.iter().enumerate() {
                for n in st.names() {
                    if index.get(n) != Some(&i) {
                        return Err(bad(format!("{n}: present in {f} but not indexed to it")));
                    }
                }
            }
        } else {
            let f = "model.safetensors".to_string();
            let st = Safetensors::open(dir.join(&f))?;
            for n in st.names() {
                index.insert(n.to_string(), 0);
            }
            shards.push((f, st));
        }
        Ok(Self { dir, shards, index })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }

    pub fn shard_names(&self) -> impl Iterator<Item = &str> {
        self.shards.iter().map(|(f, _)| f.as_str())
    }

    pub fn tensor(&self, name: &str) -> Option<&StTensor> {
        let &i = self.index.get(name)?;
        self.shards[i].1.tensor(name)
    }

    pub fn shard_of(&self, name: &str) -> Option<&str> {
        let &i = self.index.get(name)?;
        Some(self.shards[i].0.as_str())
    }

    /// Where tensor `name` is, for [`SafetensorsSet::read_located`].
    pub fn locate(&self, name: &str) -> Option<TensorLoc> {
        let &shard = self.index.get(name)?;
        Some(TensorLoc { shard, t: self.shards[shard].1.tensor(name)?.clone() })
    }

    /// [`SafetensorsSet::read_range`] of a located tensor: the same bounds check, no name lookup.
    pub fn read_located(&self, loc: &TensorLoc, start: u64, out: &mut [u8]) -> Result<()> {
        let (_, st) = self.shards.get(loc.shard).ok_or_else(|| bad(format!("{}: shard {} of {}", loc.t.name, loc.shard, self.shards.len())))?;
        st.read_range_into(&loc.t, start, out)
    }

    /// The shard a located tensor is in, by number, and its file.
    pub fn file_of(&self, loc: &TensorLoc) -> Result<(usize, &std::fs::File)> {
        let (_, st) = self.shards.get(loc.shard).ok_or_else(|| bad(format!("{}: shard {} of {}", loc.t.name, loc.shard, self.shards.len())))?;
        Ok((loc.shard, st.file()))
    }

    /// Reads `out.len()` bytes of tensor `name` starting `start` bytes into it.
    pub fn read_range(&self, name: &str, start: u64, out: &mut [u8]) -> Result<()> {
        let &i = self.index.get(name).ok_or_else(|| bad(format!("no tensor {name}")))?;
        let st = &self.shards[i].1;
        let t = st.tensor(name).ok_or_else(|| bad(format!("{name}: missing from its shard")))?;
        st.read_range_into(t, start, out)
    }

    /// The whole tensor, refused above `max_bytes` so a mistaken call cannot pull a 20 GB table.
    pub fn read(&self, name: &str, max_bytes: u64) -> Result<Vec<u8>> {
        let t = self.tensor(name).ok_or_else(|| bad(format!("no tensor {name}")))?;
        if t.len > max_bytes {
            return Err(bad(format!("{name}: {} bytes exceeds the {max_bytes}-byte limit", t.len)));
        }
        let mut v = vec![0u8; t.len as usize];
        self.read_range(name, 0, &mut v)?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    struct Dir(PathBuf);

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn dir(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("astral-stset-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir(&p).unwrap();
        Dir(p)
    }

    fn shard(d: &Path, file: &str, tensors: &[(&str, &[u8])]) {
        let mut header = serde_json::Map::new();
        let mut off = 0;
        for &(n, b) in tensors {
            header.insert(n.into(), serde_json::json!({"dtype": "U8", "shape": [b.len()], "data_offsets": [off, off + b.len()]}));
            off += b.len();
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut f = std::fs::File::create(d.join(file)).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        for &(_, b) in tensors {
            f.write_all(b).unwrap();
        }
    }

    fn index(d: &Path, map: &[(&str, &str)]) {
        let m: serde_json::Map<String, serde_json::Value> = map.iter().map(|&(n, f)| (n.to_string(), serde_json::json!(f))).collect();
        std::fs::write(d.join("model.safetensors.index.json"), serde_json::to_vec(&serde_json::json!({"metadata": {}, "weight_map": m})).unwrap()).unwrap();
    }

    #[test]
    fn single_file_and_bounded_reads() {
        let d = dir("single");
        shard(&d.0, "model.safetensors", &[("a", &[1, 2, 3, 4]), ("b", &[9, 8])]);
        let s = SafetensorsSet::open(&d.0).unwrap();
        assert_eq!(s.len(), 2);
        let mut out = [0u8; 2];
        s.read_range("a", 2, &mut out).unwrap();
        assert_eq!(out, [3, 4]);
        assert!(s.read_range("a", 3, &mut out).is_err());
        assert!(s.read_range("zz", 0, &mut out).is_err());
        assert_eq!(s.read("b", 2).unwrap(), vec![9, 8]);
        assert!(s.read("a", 3).is_err());
    }

    #[test]
    fn indexed_shards_open() {
        let d = dir("ok");
        shard(&d.0, "s1.safetensors", &[("a", &[1])]);
        shard(&d.0, "s2.safetensors", &[("b", &[2, 2])]);
        index(&d.0, &[("a", "s1.safetensors"), ("b", "s2.safetensors")]);
        let s = SafetensorsSet::open(&d.0).unwrap();
        assert_eq!(s.shard_of("b"), Some("s2.safetensors"));
        assert_eq!(s.names().collect::<Vec<_>>(), vec!["a", "b"]);
        assert_eq!(s.read("b", 8).unwrap(), vec![2, 2]);
        // M4-E: a located read is the named read, with the same bounds.
        let l = s.locate("b").unwrap();
        assert_eq!(l.tensor().len, 2);
        let mut out = [0u8; 1];
        s.read_located(&l, 1, &mut out).unwrap();
        assert_eq!(out, [2]);
        assert!(s.read_located(&l, 2, &mut out).is_err());
        assert!(s.locate("zz").is_none());
    }

    #[test]
    fn rejects_inconsistent_index_or_shards() {
        // Indexed tensor missing from its shard.
        let d = dir("missing");
        shard(&d.0, "s1.safetensors", &[("a", &[1])]);
        index(&d.0, &[("a", "s1.safetensors"), ("b", "s1.safetensors")]);
        assert!(SafetensorsSet::open(&d.0).err().expect("open must fail").to_string().contains("b: indexed in s1.safetensors"));
        // Tensor in a shard that the index does not list.
        let d = dir("unindexed");
        shard(&d.0, "s1.safetensors", &[("a", &[1]), ("c", &[3])]);
        index(&d.0, &[("a", "s1.safetensors")]);
        assert!(SafetensorsSet::open(&d.0).err().expect("open must fail").to_string().contains("c: present in s1.safetensors"));
        // The same tensor in two shards.
        let d = dir("dup");
        shard(&d.0, "s1.safetensors", &[("a", &[1])]);
        shard(&d.0, "s2.safetensors", &[("a", &[1]), ("b", &[2])]);
        index(&d.0, &[("a", "s1.safetensors"), ("b", "s2.safetensors")]);
        assert!(SafetensorsSet::open(&d.0).err().expect("open must fail").to_string().contains("a: present in s2.safetensors"));
        // A shard name that is a path.
        let d = dir("path");
        shard(&d.0, "s1.safetensors", &[("a", &[1])]);
        index(&d.0, &[("a", "../s1.safetensors")]);
        assert!(SafetensorsSet::open(&d.0).err().expect("open must fail").to_string().contains("not a plain file name"));
    }
}
