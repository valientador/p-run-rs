//! Universal PRK v1 (.prk, Pi + Rock) binary model container reader.
//!
//! Self-describing, 64-byte-aligned, zero-copy weight container designed to
//! support multiple neural TTS architectures.

use crate::format::Kind;
use crate::{Error, Result};
use std::collections::HashMap;
use std::ops::Range;

pub(crate) const PRK_MAGIC: &[u8; 4] = b"PRK\0";
#[allow(dead_code)]
pub(crate) const PRK_AUTHOR: &[u8; 7] = b"314rock";

#[allow(dead_code)]
pub(crate) const ARCH_HOLOS_V1: u32 = 1;
#[allow(dead_code)]
pub(crate) const ARCH_SUPERTONIC_V3: u32 = 2;

const SEC_MODEL_CONFIG: u32 = 1;
const SEC_TOKENIZER: u32 = 2;
const SEC_VOICES: u32 = 3;
const SEC_TENSOR_DIR: u32 = 4;
const SEC_TENSOR_DATA: u32 = 5;
const SEC_QUANT_META: u32 = 6;
const SEC_SUPERTONIC_GRAPHS: u32 = 7;
const SEC_AUTHOR: u32 = 8;

#[allow(dead_code)]
pub(crate) const TENSOR_FLAG_K_PADDED_32: u16 = 1 << 0;

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct PrkTensor {
    pub(crate) name: String,
    pub(crate) kind: Kind,
    pub(crate) flags: u16,
    pub(crate) shape: Vec<usize>,
    pub(crate) stored_rows: usize,
    pub(crate) stored_width: usize,
    pub(crate) range: Range<usize>,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct PrkVoice {
    pub(crate) name: String,
    pub(crate) embedding: Vec<f32>,
}

#[allow(dead_code)]
pub(crate) struct PrkPackage {
    pub(crate) arch_id: u32,
    pub(crate) sample_rate: u32,
    pub(crate) config_json: String,
    pub(crate) quant_meta_json: Option<String>,
    pub(crate) author: Option<Vec<u8>>,
    pub(crate) tokenizer_mode: u32,
    pub(crate) vocab: Vec<String>,
    pub(crate) voices: Vec<PrkVoice>,
    pub(crate) voice_dim: usize,
    pub(crate) supertonic_graphs_range: Option<Range<usize>>,
    pub(crate) tensors: Vec<PrkTensor>,
    tensor_index: HashMap<String, usize>,
    pub(crate) bytes: Vec<u8>,
}

impl PrkPackage {
    pub(crate) fn peek_arch(bytes: &[u8]) -> Result<u32> {
        let mut r = Reader::new(bytes);
        if r.bytes(4)? != PRK_MAGIC {
            return Err(Error::new("expected PRK container header"));
        }
        let version_major = r.u16()?;
        let _version_minor = r.u16()?;
        if version_major != 1 {
            return Err(Error::new(format!(
                "unsupported PRK major version {version_major}"
            )));
        }
        r.u32()
    }

    pub(crate) fn read(bytes: Vec<u8>) -> Result<Self> {
        let mut r = Reader::new(&bytes);
        let magic = r.bytes(4)?;
        if magic != PRK_MAGIC {
            return Err(Error::new("expected PRK container header"));
        }
        let version_major = r.u16()?;
        let _version_minor = r.u16()?;
        if version_major != 1 {
            return Err(Error::new(format!(
                "unsupported PRK major version {version_major}"
            )));
        }
        let arch_id = r.u32()?;
        let _flags = r.u32()?;
        let sample_rate = r.u32()?;
        let section_count = r.u32()? as usize;
        let _reserved = r.u64()?;
        if section_count == 0 || section_count > 64 {
            return Err(Error::new("invalid PRK section count"));
        }

        let mut sections: HashMap<u32, Range<usize>> = HashMap::with_capacity(section_count);
        for _ in 0..section_count {
            let sec_id = r.u32()?;
            let _sec_flags = r.u32()?;
            let offset = usize::try_from(r.u64()?)
                .map_err(|_| Error::new("PRK section offset overflows usize"))?;
            let length = usize::try_from(r.u64()?)
                .map_err(|_| Error::new("PRK section length overflows usize"))?;
            let end = offset
                .checked_add(length)
                .ok_or_else(|| Error::new("PRK section range overflow"))?;
            if end > bytes.len() {
                return Err(Error::new("PRK section extends past end of file"));
            }
            if sections.insert(sec_id, offset..end).is_some() {
                return Err(Error::new(format!("duplicate PRK section id {sec_id}")));
            }
        }

        let config_range = sections
            .get(&SEC_MODEL_CONFIG)
            .ok_or_else(|| Error::new("PRK missing MODEL_CONFIG section"))?;
        let config_json = std::str::from_utf8(&bytes[config_range.clone()])
            .map_err(|_| Error::new("PRK MODEL_CONFIG is not valid UTF-8"))?
            .to_string();

        let quant_meta_json = match sections.get(&SEC_QUANT_META) {
            Some(range) => Some(
                std::str::from_utf8(&bytes[range.clone()])
                    .map_err(|_| Error::new("PRK QUANT_META is not valid UTF-8"))?
                    .to_string(),
            ),
            None => None,
        };

        let author = sections.get(&SEC_AUTHOR).map(|range| bytes[range.clone()].to_vec());
        let supertonic_graphs_range = sections.get(&SEC_SUPERTONIC_GRAPHS).cloned();

        let (tokenizer_mode, vocab) = if let Some(range) = sections.get(&SEC_TOKENIZER) {
            let mut tr = Reader::new(&bytes[range.clone()]);
            let mode = tr.u32()?;
            let count = tr.u32()? as usize;
            if count > 262_144 {
                return Err(Error::new("PRK vocabulary size exceeds limit"));
            }
            let mut vocab = Vec::with_capacity(count);
            for _ in 0..count {
                vocab.push(tr.string()?);
            }
            (mode, vocab)
        } else if arch_id == ARCH_HOLOS_V1 {
            return Err(Error::new("PRK missing TOKENIZER section"));
        } else {
            (0, Vec::new())
        };

        let (voices, voice_dim) = if let Some(range) = sections.get(&SEC_VOICES) {
            let mut vr = Reader::new(&bytes[range.clone()]);
            let count = vr.u32()? as usize;
            let dim = vr.u32()? as usize;
            if count > 4096 || dim > 4096 {
                return Err(Error::new("PRK voices header out of bounds"));
            }
            let mut voices = Vec::with_capacity(count);
            for _ in 0..count {
                let name = vr.string()?;
                let raw = vr.bytes(dim.checked_mul(4).ok_or_else(|| Error::new("voice overflow"))?)?;
                let mut emb = Vec::with_capacity(dim);
                for chunk in raw.chunks_exact(4) {
                    emb.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                voices.push(PrkVoice {
                    name,
                    embedding: emb,
                });
            }
            (voices, dim)
        } else if arch_id == ARCH_HOLOS_V1 {
            return Err(Error::new("PRK missing VOICES section"));
        } else {
            (Vec::new(), 0)
        };

        let data_range = sections
            .get(&SEC_TENSOR_DATA)
            .ok_or_else(|| Error::new("PRK missing TENSOR_DATA section"))?
            .clone();

        let (tensors, tensor_index) = {
            let dir_range = sections
                .get(&SEC_TENSOR_DIR)
                .ok_or_else(|| Error::new("PRK missing TENSOR_DIR section"))?;
            let mut dr = Reader::new(&bytes[dir_range.clone()]);
            let count = dr.u32()? as usize;
            if count > 65_536 {
                return Err(Error::new("PRK tensor count exceeds limit"));
            }
            let mut tensors = Vec::with_capacity(count);
            let mut index = HashMap::with_capacity(count);
            for i in 0..count {
                let name = dr.string()?;
                let kind_tag = dr.u8()?;
                let kind = match kind_tag {
                    0 => Kind::F32,
                    1 => Kind::I64,
                    2 => Kind::F16,
                    3 => Kind::Q4,
                    4 => Kind::Q8,
                    _ => {
                        return Err(Error::new(format!(
                            "unsupported PRK tensor kind {kind_tag} for {name}"
                        )))
                    }
                };
                let ndim = dr.u8()? as usize;
                let flags = dr.u16()?;
                if ndim > 12 {
                    return Err(Error::new(format!("invalid ndim {ndim} for {name}")));
                }
                let mut shape = Vec::with_capacity(ndim);
                for _ in 0..ndim {
                    shape.push(dr.u32()? as usize);
                }
                let stored_rows = dr.u32()? as usize;
                let stored_width = dr.u32()? as usize;
                let rel_offset = usize::try_from(dr.u64()?)
                    .map_err(|_| Error::new("PRK tensor offset overflows usize"))?;
                let data_len = usize::try_from(dr.u64()?)
                    .map_err(|_| Error::new("PRK tensor length overflows usize"))?;
                let abs_start = data_range
                    .start
                    .checked_add(rel_offset)
                    .ok_or_else(|| Error::new("PRK tensor start overflow"))?;
                let abs_end = abs_start
                    .checked_add(data_len)
                    .ok_or_else(|| Error::new("PRK tensor end overflow"))?;
                if abs_end > data_range.end {
                    return Err(Error::new(format!(
                        "PRK tensor {name} extends past TENSOR_DATA"
                    )));
                }
                let expected_len = stored_rows
                    .checked_mul(kind.row_bytes(stored_width))
                    .ok_or_else(|| Error::new("PRK tensor size overflow"))?;
                if data_len != expected_len {
                    return Err(Error::new(format!(
                        "PRK tensor {name} length {data_len} != expected {expected_len}"
                    )));
                }
                if index.insert(name.clone(), i).is_some() {
                    return Err(Error::new(format!("duplicate PRK tensor {name}")));
                }
                tensors.push(PrkTensor {
                    name,
                    kind,
                    flags,
                    shape,
                    stored_rows,
                    stored_width,
                    range: abs_start..abs_end,
                });
            }
            (tensors, index)
        };

        Ok(Self {
            arch_id,
            sample_rate,
            config_json,
            quant_meta_json,
            author,
            tokenizer_mode,
            vocab,
            voices,
            voice_dim,
            supertonic_graphs_range,
            tensors,
            tensor_index,
            bytes,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn tensor_id(&self, name: &str) -> Result<usize> {
        self.tensor_index
            .get(name)
            .copied()
            .ok_or_else(|| Error::new(format!("missing PRK tensor {name:?}")))
    }

    #[allow(dead_code)]
    pub(crate) fn payload(&self, id: usize) -> &[u8] {
        &self.bytes[self.tensors[id].range.clone()]
    }

    /// Borrow an F32 tensor zero-copy when aligned (always true on little-endian
    /// for 64-byte-aligned PRK payloads), or decode F16/F32 into a `Vec<f32>`.
    #[allow(dead_code)]
    pub(crate) fn read_f32_vec(&self, id: usize) -> Result<Vec<f32>> {
        let t = &self.tensors[id];
        let raw = self.payload(id);
        match t.kind {
            Kind::F32 => {
                let mut out = Vec::with_capacity(raw.len() / 4);
                for c in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Ok(out)
            }
            Kind::F16 => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for c in raw.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                }
                Ok(out)
            }
            other => Err(Error::new(format!(
                "tensor {} has kind {:?}, expected F32/F16",
                t.name, other
            ))),
        }
    }

    /// Borrow an aligned little-endian F32 slice directly out of the PRK buffer.
    #[allow(dead_code)]
    pub(crate) fn f32_slice(&self, id: usize) -> Result<&[f32]> {
        let t = &self.tensors[id];
        if t.kind != Kind::F32 {
            return Err(Error::new(format!(
                "tensor {} has kind {:?}, expected F32",
                t.name, t.kind
            )));
        }
        let raw = self.payload(id);
        let (prefix, values, suffix) = unsafe { raw.align_to::<f32>() };
        if cfg!(target_endian = "little") && prefix.is_empty() && suffix.is_empty() {
            Ok(values)
        } else {
            Err(Error::new(format!(
                "PRK tensor {} is not 4-byte aligned",
                t.name
            )))
        }
    }
}

#[allow(dead_code)]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    let fbits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(fbits)
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| Error::new("PRK read overflow"))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| Error::new("unexpected EOF in PRK container"))?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u16()? as usize;
        let raw = self.bytes(len)?;
        std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|_| Error::new("invalid UTF-8 string in PRK container"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prk_author_tag_is_exact_7_ascii_bytes_without_nul() {
        assert_eq!(PRK_AUTHOR.len(), 7);
        assert_eq!(PRK_AUTHOR, &[0x33, 0x31, 0x34, 0x72, 0x6F, 0x63, 0x6B]);
        assert_eq!(PRK_AUTHOR, b"314rock");
        assert!(!PRK_AUTHOR.contains(&0));
    }

    #[test]
    fn prk_reader_parses_supertonic_container_and_exact_author_section() {
        // Construct a minimal valid PRK v1 container for ARCH_SUPERTONIC_V3 with a 0-D scalar tensor and SEC_AUTHOR.
        let cfg = br#"{"arch":"supertonic-3","license":"bigscience-openrail-m"}"#;
        let mut tdir = Vec::new();
        tdir.extend_from_slice(&1u32.to_le_bytes()); // tensor_count = 1
        let name = b"scalar_zero";
        tdir.extend_from_slice(&(name.len() as u16).to_le_bytes());
        tdir.extend_from_slice(name);
        tdir.push(Kind::F32 as u8);
        tdir.push(0); // ndim = 0 (0-D scalar)
        tdir.extend_from_slice(&0u16.to_le_bytes()); // flags
        tdir.extend_from_slice(&1u32.to_le_bytes()); // stored_rows = 1
        tdir.extend_from_slice(&1u32.to_le_bytes()); // stored_width = 1
        tdir.extend_from_slice(&0u64.to_le_bytes()); // data_offset = 0
        tdir.extend_from_slice(&4u64.to_le_bytes()); // data_len = 4
        let tdata = 1.5_f32.to_le_bytes().to_vec();
        let supertonic_graphs = vec![0u8; 8];
        let sections: Vec<(u32, &[u8])> = vec![
            (SEC_MODEL_CONFIG, cfg),
            (SEC_TENSOR_DIR, &tdir),
            (SEC_TENSOR_DATA, &tdata),
            (SEC_SUPERTONIC_GRAPHS, &supertonic_graphs),
            (SEC_AUTHOR, PRK_AUTHOR),
        ];

        let mut buf = Vec::new();
        buf.extend_from_slice(PRK_MAGIC);
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&ARCH_SUPERTONIC_V3.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&44_100u32.to_le_bytes());
        buf.extend_from_slice(&(sections.len() as u32).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        let toc_pos = buf.len();
        buf.resize(toc_pos + sections.len() * 24, 0);

        let mut entries = Vec::new();
        for (sid, payload) in &sections {
            while buf.len() % 64 != 0 {
                buf.push(0);
            }
            let off = buf.len() as u64;
            buf.extend_from_slice(payload);
            entries.push((*sid, off, payload.len() as u64));
        }
        for (i, (sid, off, len)) in entries.into_iter().enumerate() {
            let p = toc_pos + i * 24;
            buf[p..p + 4].copy_from_slice(&sid.to_le_bytes());
            buf[p + 8..p + 16].copy_from_slice(&off.to_le_bytes());
            buf[p + 16..p + 24].copy_from_slice(&len.to_le_bytes());
        }

        assert_eq!(PrkPackage::peek_arch(&buf).unwrap(), ARCH_SUPERTONIC_V3);
        let pkg = PrkPackage::read(buf).unwrap();
        assert_eq!(pkg.arch_id, ARCH_SUPERTONIC_V3);
        assert_eq!(pkg.sample_rate, 44_100);
        assert_eq!(pkg.author.as_deref(), Some(PRK_AUTHOR.as_slice()));
        assert_eq!(pkg.tensors.len(), 1);
        assert_eq!(pkg.tensors[0].shape, Vec::<usize>::new());
        assert_eq!(pkg.f32_slice(0).unwrap(), &[1.5_f32]);
    }
}
