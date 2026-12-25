// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Minimal, bounds-checked safetensors reader (single file): an 8-byte little-endian header
//! length, a JSON header `{name: {dtype, shape, data_offsets: [begin, end]}, ...}`, then the
//! data. Tensors are read on demand with positioned reads (no mmap).

use astral_core::{AstralError, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Component, Path};

/// Returns whether `name` is a plain filename within a checkpoint directory (no path separators,
/// no leading dot, and a single normal path component).
pub(crate) fn validate_shard_filename(name: &str) -> bool {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.starts_with('.') {
        return false;
    }
    let mut components = Path::new(name).components();
    matches!((components.next(), components.next()), (Some(Component::Normal(_)), None))
}

fn bad(m: String) -> AstralError {
    AstralError::Invalid(format!("safetensors: {}", astral_core::printable_error(&m)))
}

/// Largest header, and index file of a set, as in the reference implementation.
const MAX_HEADER: u64 = 100_000_000;

/// A set's index file, unless it is too large to be one.
pub(crate) fn read_index(path: &Path) -> Result<Vec<u8>> {
    let n = std::fs::metadata(path)?.len();
    if n > MAX_HEADER {
        return Err(bad(format!("{}: an index of {n} bytes", path.display())));
    }
    Ok(std::fs::read(path)?)
}

/// A header's entry of one tensor.
#[derive(serde::Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: (u64, u64),
}

/// A header, read straight into its entries: a JSON tree of it could take many times its size.
#[derive(Default)]
struct Header {
    metadata: BTreeMap<String, String>,
    entries: BTreeMap<String, Entry>,
}

impl<'de> serde::Deserialize<'de> for Header {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Header;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an object of tensors")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut m: A) -> std::result::Result<Header, A::Error> {
                let mut h = Header::default();
                while let Some(name) = m.next_key::<String>()? {
                    if name == "__metadata__" {
                        h.metadata = m.next_value::<Option<BTreeMap<String, String>>>()?.unwrap_or_default();
                    } else {
                        let e = m.next_value().map_err(|e| serde::de::Error::custom(format!("{name}: {e}")))?;
                        h.entries.insert(name, e);
                    }
                }
                Ok(h)
            }
        }
        d.deserialize_map(V)
    }
}

#[derive(Debug, Clone)]
pub struct StTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Absolute byte offset in the file and length.
    pub offset: u64,
    pub len: u64,
}

impl StTensor {
    pub fn n_elements(&self) -> Option<u64> {
        self.shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))
    }
}

pub struct Safetensors {
    file: File,
    tensors: BTreeMap<String, StTensor>,
    pub metadata: BTreeMap<String, String>,
}

impl Safetensors {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        let size = file.metadata()?.len();
        let mut lenb = [0u8; 8];
        file.read_exact_at(&mut lenb, 0)?;
        let hlen = u64::from_le_bytes(lenb);
        if hlen > MAX_HEADER || 8 + hlen > size {
            return Err(bad(format!("header of {hlen} bytes does not fit a {size}-byte file")));
        }
        let mut hb = vec![0u8; hlen as usize];
        file.read_exact_at(&mut hb, 8)?;
        let Header { metadata, entries } = serde_json::from_slice(&hb).map_err(|e| bad(format!("header JSON: {e}")))?;
        drop(hb);
        let base = 8 + hlen;
        let mut tensors = BTreeMap::new();
        for (name, Entry { dtype, shape, data_offsets: (a, b) }) in entries {
            if a > b || base.checked_add(b).is_none_or(|end| end > size) || shape.contains(&u64::MAX) {
                return Err(bad(format!("{name}: data [{a}, {b}) outside the file")));
            }
            let offset = base.checked_add(a).ok_or_else(|| bad(format!("{name}: data [{a}, {b}) outside the file")))?;
            let esize: u64 = match dtype.as_str() {
                "F32" | "I32" | "U32" => 4,
                "F16" | "BF16" | "I16" | "U16" => 2,
                "U8" | "I8" | "F8_E4M3" | "F8_E5M2" | "BOOL" => 1,
                "F64" | "I64" | "U64" => 8,
                d => return Err(bad(format!("{name}: unsupported dtype {d}"))),
            };
            let n: u64 = shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)).ok_or_else(|| bad(format!("{name}: shape {shape:?} overflows element count")))?;
            if n.checked_mul(esize) != Some(b - a) {
                return Err(bad(format!("{name}: {} bytes for {n} x {dtype}", b - a)));
            }
            tensors.insert(name.clone(), StTensor { name, dtype, shape, offset, len: b - a });
        }
        Ok(Self { file, tensors, metadata })
    }

    pub fn tensor(&self, name: &str) -> Option<&StTensor> {
        self.tensors.get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    /// The open file, for a mapping of it.
    pub fn file(&self) -> &File {
        &self.file
    }

    pub fn read(&self, t: &StTensor) -> Result<Vec<u8>> {
        let mut v = vec![0u8; t.len as usize];
        self.read_range_into(t, 0, &mut v)?;
        Ok(v)
    }

    /// Reads into a caller-owned buffer using a byte offset within the tensor.
    pub(crate) fn read_range_into(&self, t: &StTensor, start: u64, out: &mut [u8]) -> Result<()> {
        if start.checked_add(out.len() as u64).is_none_or(|end| end > t.len) {
            return Err(bad(format!("{}: read [{start}, +{}) exceeds {} bytes", t.name, out.len(), t.len)));
        }
        let pos = t.offset.checked_add(start).ok_or_else(|| bad(format!("{}: read offset overflow ({} + {start})", t.name, t.offset)))?;
        self.file.read_exact_at(out, pos)?;
        Ok(())
    }

    /// A tensor converted to f32 (F32, BF16 or F16).
    pub fn read_f32(&self, t: &StTensor) -> Result<Vec<f32>> {
        let b = self.read(t)?;
        Ok(match t.dtype.as_str() {
            "F32" => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            "BF16" => b.as_chunks::<2>().0.iter().map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16)).collect(),
            "F16" => b.as_chunks::<2>().0.iter().map(|c| astral_quant::f16_to_f32(u16::from_le_bytes(*c))).collect(),
            d => return Err(bad(format!("{}: dtype {d} is not a float type", t.name))),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::validate_shard_filename;

    #[test]
    fn validates_plain_shard_filenames() {
        assert!(validate_shard_filename("model.safetensors"));
        assert!(validate_shard_filename("model-00001-of-00004.safetensors"));
        assert!(!validate_shard_filename(""));
        assert!(!validate_shard_filename("."));
        assert!(!validate_shard_filename(".."));
        assert!(!validate_shard_filename(".hidden.safetensors"));
        assert!(!validate_shard_filename("../outside.safetensors"));
        assert!(!validate_shard_filename("..\\outside.safetensors"));
        assert!(!validate_shard_filename("sub/shard.safetensors"));
        assert!(!validate_shard_filename("sub\\shard.safetensors"));
        assert!(!validate_shard_filename("/etc/passwd"));
    }

    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    struct TempFile(PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn write_raw(name: &str, header: &[u8], body: &[u8]) -> TempFile {
        let p = std::env::temp_dir().join(format!("astral-st-{name}-{}.safetensors", std::process::id()));
        let mut f = File::create(&p).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header).unwrap();
        f.write_all(body).unwrap();
        TempFile(p)
    }

    fn assert_invalid(err: AstralError) {
        assert!(matches!(err, AstralError::Invalid(_)), "expected AstralError::Invalid, got {err:?}");
        assert!(err.to_string().contains("safetensors:"), "unexpected error message: {err}");
    }

    #[test]
    fn rejects_base_plus_end_wraparound() {
        // Construct a header where base + b wraps u64 to 0: b = 2^64 - base.
        // Compute exact header length by fixing the decimal width of b.
        let probe = serde_json::json!({"t": {"dtype": "U8", "shape": [u64::MAX], "data_offsets": [0, u64::MAX]}}).to_string();
        let base = 8u64 + probe.len() as u64;
        let b = 0u64.wrapping_sub(base);
        let hdr = serde_json::json!({"t": {"dtype": "U8", "shape": [b], "data_offsets": [0, b]}}).to_string();
        assert_eq!(8u64 + hdr.len() as u64, base);
        assert_eq!(base.wrapping_add(b), 0);

        let f = write_raw("wrap-end", hdr.as_bytes(), &[]);
        assert_invalid(Safetensors::open(&f.0).err().expect("open must fail"));
    }

    #[test]
    fn rejects_base_plus_start_overflow() {
        let hdr = serde_json::json!({"t": {"dtype": "U8", "shape": [0], "data_offsets": [u64::MAX, u64::MAX]}}).to_string();
        let f = write_raw("wrap-start", hdr.as_bytes(), &[]);
        assert_invalid(Safetensors::open(&f.0).err().expect("open must fail"));
    }

    #[test]
    fn rejects_shape_product_overflow() {
        let hdr = serde_json::json!({"t": {"dtype": "U8", "shape": [4_294_967_296u64, 4_294_967_296u64], "data_offsets": [0, 0]}}).to_string();
        let f = write_raw("shape-overflow", hdr.as_bytes(), &[]);
        assert_invalid(Safetensors::open(&f.0).err().expect("open must fail"));
    }

    #[test]
    fn rejects_byte_size_overflow() {
        // 2^62 elements of F32 (4 bytes each) overflows u64 byte length.
        let hdr = serde_json::json!({"t": {"dtype": "F32", "shape": [1u64 << 62], "data_offsets": [0, 0]}}).to_string();
        let f = write_raw("bytes-overflow", hdr.as_bytes(), &[]);
        assert_invalid(Safetensors::open(&f.0).err().expect("open must fail"));
    }

    #[test]
    fn reads_metadata_and_names_a_bad_entry() {
        let hdr = r#"{"__metadata__":{"format":"pt"},"t":{"dtype":"U8","shape":[2],"data_offsets":[0,2],"more":[1]}}"#;
        let f = write_raw("metadata", hdr.as_bytes(), &[1, 2]);
        let st = Safetensors::open(&f.0).unwrap();
        assert_eq!((st.metadata["format"].as_str(), st.tensor("t").unwrap().shape.as_slice()), ("pt", &[2u64][..]));
        for (i, hdr) in [r#"{"aDEL":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}}"#, r#"{"aDEL":{"shape":[1],"data_offsets":[0,1]}}"#, "[]"].iter().enumerate() {
            let f = write_raw(&format!("bad-entry-{i}"), hdr.replace("DEL", "\x7f").as_bytes(), &[1]);
            let e = Safetensors::open(&f.0).err().expect("open must fail");
            assert!(!e.to_string().contains('\x7f'), "{e}");
            assert_invalid(e);
        }
    }

    #[test]
    fn rejects_a_header_past_the_limit() {
        let t = TempFile(std::env::temp_dir().join(format!("astral-st-long-{}.safetensors", std::process::id())));
        let f = File::create(&t.0).unwrap();
        // A sparse file: nothing of it may be read into memory.
        f.set_len(MAX_HEADER + 100).unwrap();
        f.write_all_at(&(MAX_HEADER + 1).to_le_bytes(), 0).unwrap();
        assert_invalid(Safetensors::open(&t.0).err().expect("open must fail"));
        assert_invalid(read_index(&t.0).err().expect("an index of that size"));
    }

    #[test]
    fn rejects_unknown_dtype() {
        let hdr = serde_json::json!({"t": {"dtype": "F128", "shape": [1], "data_offsets": [0, 0]}}).to_string();
        let f = write_raw("unknown-dtype", hdr.as_bytes(), &[]);
        let err = Safetensors::open(&f.0).err().expect("open must fail");
        assert!(err.to_string().contains("unsupported dtype F128"), "unexpected error: {err}");
        assert_invalid(err);
    }

    #[test]
    fn st_tensor_n_elements_checked() {
        let ok = StTensor { name: "ok".into(), dtype: "U8".into(), shape: vec![3, 4], offset: 0, len: 12 };
        assert_eq!(ok.n_elements(), Some(12));

        let scalar = StTensor { name: "s".into(), dtype: "F32".into(), shape: vec![], offset: 0, len: 4 };
        assert_eq!(scalar.n_elements(), Some(1));

        let empty = StTensor { name: "z".into(), dtype: "U8".into(), shape: vec![0, 4], offset: 0, len: 0 };
        assert_eq!(empty.n_elements(), Some(0));

        let overflow = StTensor { name: "ov".into(), dtype: "U8".into(), shape: vec![4_294_967_296, 4_294_967_296], offset: 0, len: 0 };
        assert_eq!(overflow.n_elements(), None);
    }

    #[test]
    fn read_range_into_rejects_offset_overflow() {
        let hdr = serde_json::json!({"t": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).to_string();
        let f = write_raw("read-offset-overflow", hdr.as_bytes(), &[1, 2, 3, 4]);
        let st = Safetensors::open(&f.0).unwrap();
        let crafted = StTensor { name: "crafted".into(), dtype: "U8".into(), shape: vec![4], offset: u64::MAX, len: 4 };
        let mut out = [0u8; 1];
        assert_invalid(st.read_range_into(&crafted, 1, &mut out).err().expect("read must fail"));
    }

    #[test]
    fn accepts_zero_element_scalar_and_all_supported_dtypes() {
        let cases: &[(&str, usize)] = &[
            ("F32", 4),
            ("I32", 4),
            ("U32", 4),
            ("F16", 2),
            ("BF16", 2),
            ("I16", 2),
            ("U16", 2),
            ("U8", 1),
            ("I8", 1),
            ("F8_E4M3", 1),
            ("F8_E5M2", 1),
            ("BOOL", 1),
            ("F64", 8),
            ("I64", 8),
            ("U64", 8),
        ];
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for &(dt, sz) in cases {
            let start = body.len();
            body.resize(start + sz, 0);
            // Scalar tensor (shape: []) has n = 1 element.
            header.insert(format!("scalar_{dt}"), serde_json::json!({"dtype": dt, "shape": [], "data_offsets": [start, start + sz]}));
        }
        // Zero-element tensors.
        let end = body.len();
        header.insert("empty_1d".into(), serde_json::json!({"dtype": "U8", "shape": [0], "data_offsets": [end, end]}));
        header.insert("empty_2d".into(), serde_json::json!({"dtype": "F32", "shape": [0, 4], "data_offsets": [end, end]}));

        let hdr = serde_json::to_vec(&header).unwrap();
        let f = write_raw("valid-edge-cases", &hdr, &body);
        let st = Safetensors::open(&f.0).unwrap();
        for &(dt, sz) in cases {
            let t = st.tensor(&format!("scalar_{dt}")).unwrap();
            assert_eq!(t.n_elements(), Some(1));
            assert_eq!(t.len, sz as u64);
        }
        assert_eq!(st.tensor("empty_1d").unwrap().n_elements(), Some(0));
        assert_eq!(st.tensor("empty_2d").unwrap().n_elements(), Some(0));
    }
}
