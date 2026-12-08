#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    F32,
    I64,
    F16,
    Q4,
    Q8,
}

impl Kind {
    pub(crate) fn row_bytes(self, width: usize) -> usize {
        match self {
            Self::F32 => width * 4,
            Self::I64 => width * 8,
            Self::F16 => width * 2,
            Self::Q4 => width.div_ceil(32) * 18,
            Self::Q8 => width.div_ceil(32) * 34,
        }
    }
}

#[cfg(feature = "supertonic")]
mod supertonic {
use super::Kind;
use crate::{Error, Result};
use std::ops::Range;

pub(crate) const NONE: usize = u32::MAX as usize;
pub(crate) const MAX_ELEMENTS: usize = 32 * 1024 * 1024;

pub(crate) struct Blob {
    pub(crate) kind: Kind,
    pub(crate) shape: Vec<usize>,
    range: Range<usize>,
}

pub(crate) enum Attr {
    Int(i64),
    Float(f32),
    Text(String),
    Ints(Vec<i64>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    Add,
    BatchNormalization,
    Cast,
    Clip,
    Concat,
    ConstantOfShape,
    Conv,
    Cos,
    Div,
    Equal,
    Erf,
    Exp,
    Expand,
    Gather,
    Gemm,
    LayerNormalization,
    MatMul,
    Mul,
    Pad,
    PRelu,
    Pow,
    Reciprocal,
    ReduceSum,
    Relu,
    Reshape,
    Shape,
    Sin,
    Slice,
    Softmax,
    Softplus,
    Split,
    Squeeze,
    Sub,
    Tanh,
    Tile,
    Transpose,
    Unsqueeze,
    Where,
    PackedMatMul,
    PackedGemm,
    Gelu,
    ChannelNorm,
}

impl Op {
    // Serialized order shared with scripts/export_supertonic.py for PRK v1.
    const TABLE: [Self; 40] = {
        use Op::*;
        [
            Add,
            BatchNormalization,
            Cast,
            Clip,
            Concat,
            ConstantOfShape,
            Conv,
            Cos,
            Div,
            Equal,
            Erf,
            Exp,
            Expand,
            Gather,
            Gemm,
            LayerNormalization,
            MatMul,
            Mul,
            Pad,
            PRelu,
            Pow,
            Reciprocal,
            ReduceSum,
            Relu,
            Reshape,
            Shape,
            Sin,
            Slice,
            Softmax,
            Softplus,
            Split,
            Squeeze,
            Sub,
            Tanh,
            Tile,
            Transpose,
            Unsqueeze,
            Where,
            PackedMatMul,
            PackedGemm,
        ]
    };
}

pub(crate) struct Node {
    pub(crate) op: Op,
    pub(crate) name: String,
    pub(crate) inputs: Vec<usize>,
    pub(crate) outputs: Vec<usize>,
    attrs: Vec<(String, Attr)>,
}

impl Node {
    fn attr(&self, key: &str) -> Option<&Attr> {
        self.attrs
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    pub(crate) fn int(&self, key: &str, default: i64) -> i64 {
        match self.attr(key) {
            Some(Attr::Int(value)) => *value,
            _ => default,
        }
    }

    pub(crate) fn float(&self, key: &str, default: f32) -> f32 {
        match self.attr(key) {
            Some(Attr::Float(value)) => *value,
            _ => default,
        }
    }

    pub(crate) fn ints<'a>(&'a self, key: &str, default: &'a [i64]) -> &'a [i64] {
        match self.attr(key) {
            Some(Attr::Ints(value)) => value,
            _ => default,
        }
    }

    pub(crate) fn text<'a>(&'a self, key: &str, default: &'a str) -> &'a str {
        match self.attr(key) {
            Some(Attr::Text(value)) => value,
            _ => default,
        }
    }

    pub(crate) fn int_fill(&self) -> Option<i64> {
        match self.attr("fill") {
            Some(Attr::Int(value)) => Some(*value),
            _ => None,
        }
    }
}

pub(crate) struct Graph {
    pub(crate) inputs: Vec<(String, usize)>,
    pub(crate) bindings: Vec<(usize, usize)>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) outputs: Vec<usize>,
    pub(crate) uses: Vec<usize>,
    pub(crate) steps: Option<StepPlan>,
}

pub(crate) struct StepPlan {
    pub(crate) varying: Vec<bool>,
    pub(crate) keep: Vec<bool>,
    pub(crate) uses: Vec<usize>,
}

impl Graph {
    fn fuse_channel_norm(&mut self) {
        let mut producers = vec![None; self.uses.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            if let &[slot] = node.outputs.as_slice() {
                if slot != NONE {
                    producers[slot] = Some(i);
                }
            }
        }
        let parent = |slot: usize| {
            (self.uses.get(slot) == Some(&1))
                .then(|| producers[slot])
                .flatten()
        };
        let is_swap = |node: &Node| node.op == Op::Transpose && node.ints("perm", &[]) == [0, 2, 1];
        let fusions: Vec<_> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, after)| {
                if !is_swap(after) || after.inputs.len() != 1 {
                    return None;
                }
                let norm = parent(after.inputs[0])?;
                let node = &self.nodes[norm];
                if node.op != Op::LayerNormalization
                    || !matches!(node.int("axis", -1), -1 | 2)
                    || !(2..=3).contains(&node.inputs.len())
                {
                    return None;
                }
                let before = parent(node.inputs[0])?;
                let first = &self.nodes[before];
                (is_swap(first) && first.inputs.len() == 1 && first.inputs[0] != NONE)
                    .then_some((i, norm, before))
            })
            .collect();
        if fusions.is_empty() {
            return;
        }
        let mut removed = vec![false; self.nodes.len()];
        for (after, norm, before) in fusions {
            if self.nodes[before].op != Op::Transpose {
                continue;
            }
            let mut inputs = std::mem::take(&mut self.nodes[norm].inputs);
            inputs[0] = self.nodes[before].inputs[0];
            self.nodes[after].op = Op::ChannelNorm;
            self.nodes[after].inputs = inputs;
            self.nodes[after].attrs = std::mem::take(&mut self.nodes[norm].attrs);
            removed[norm] = true;
            removed[before] = true;
        }
        self.drop_fused_nodes(removed);
    }

    fn plan_steps(&mut self, variable_inputs: &[usize]) {
        let mut variable = vec![false; self.uses.len()];
        for &index in variable_inputs {
            variable[self.inputs[index].1] = true;
        }
        let mut varying = vec![false; self.nodes.len()];
        let mut produced = vec![false; self.uses.len()];
        let mut uses = vec![0; self.uses.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            let changing = node
                .inputs
                .iter()
                .any(|&slot| slot != NONE && variable[slot]);
            varying[i] = changing;
            for &slot in node.outputs.iter().filter(|&&slot| slot != NONE) {
                variable[slot] = changing;
                produced[slot] = true;
            }
            if changing {
                for &slot in node.inputs.iter().filter(|&&slot| slot != NONE) {
                    uses[slot] += 1;
                }
            }
        }
        for &slot in &self.outputs {
            uses[slot] += 1;
        }
        let keep = uses
            .iter()
            .zip(variable)
            .zip(produced)
            .map(|((&uses, variable), produced)| uses > 0 && !variable && produced)
            .collect();
        self.steps = Some(StepPlan {
            varying,
            keep,
            uses,
        });
    }

    fn fuse_gelu(&mut self, blobs: &[Blob], bytes: &[u8]) {
        let mut producers = vec![None; self.uses.len()];
        let mut constants = vec![None; self.uses.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            if let &[slot] = node.outputs.as_slice() {
                if slot != NONE {
                    producers[slot] = Some(i);
                }
            }
        }
        for &(slot, id) in &self.bindings {
            let blob = &blobs[id];
            if blob.kind == Kind::F32 && blob.shape.is_empty() {
                constants[slot] = Some(f32::from_le_bytes(
                    bytes[blob.range.clone()].try_into().unwrap(),
                ));
            }
        }
        let constant = |slot: usize| constants.get(slot).copied().flatten();
        let producer = |slot: usize, op: Op| {
            if self.uses.get(slot) != Some(&1) {
                return None;
            }
            let index = producers[slot]?;
            (self.nodes[index].op == op).then_some(index)
        };
        let match_gelu = |last: &Node| {
            let &[scaled, half] = last.inputs.as_slice() else {
                return None;
            };
            if constant(half) != Some(0.5) {
                return None;
            }
            let mul = producer(scaled, Op::Mul)?;
            let &[x, sum] = self.nodes[mul].inputs.as_slice() else {
                return None;
            };
            let add = producer(sum, Op::Add)?;
            let &[value, one] = self.nodes[add].inputs.as_slice() else {
                return None;
            };
            if constant(one) != Some(1.0) {
                return None;
            }
            let erf = producer(value, Op::Erf)?;
            let &[arg] = self.nodes[erf].inputs.as_slice() else {
                return None;
            };
            let div = producer(arg, Op::Div)?;
            let &[input, divisor] = self.nodes[div].inputs.as_slice() else {
                return None;
            };
            (input == x && constant(divisor) == Some(std::f32::consts::SQRT_2))
                .then_some((input, [mul, add, erf, div]))
        };
        let fusions: Vec<_> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, node)| {
                if node.op != Op::Mul {
                    return None;
                }
                let (input, dead) = match_gelu(node)?;
                Some((i, input, dead))
            })
            .collect();
        if fusions.is_empty() {
            return;
        }
        let mut removed = vec![false; self.nodes.len()];
        for (node, input, dead) in fusions {
            self.nodes[node].op = Op::Gelu;
            self.nodes[node].inputs = vec![input];
            for i in dead {
                removed[i] = true;
            }
        }
        self.drop_fused_nodes(removed);
    }

    fn drop_fused_nodes(&mut self, removed: Vec<bool>) {
        let mut remove = removed.into_iter();
        self.nodes.retain(|_| !remove.next().unwrap());
        self.uses.fill(0);
        for slot in self
            .nodes
            .iter()
            .flat_map(|node| &node.inputs)
            .chain(&self.outputs)
        {
            if *slot != NONE {
                self.uses[*slot] += 1;
            }
        }
        self.bindings.retain(|(slot, _)| self.uses[*slot] > 0);
    }
}

pub(crate) struct Voice {
    pub(crate) name: String,
    pub(crate) ttl: usize,
    pub(crate) dp: usize,
}

pub(crate) struct Unicode {
    pub(crate) index: Vec<i16>,
    pub(crate) decompositions: Vec<(u32, Vec<u32>)>,
    pub(crate) combining: Vec<(u32, u8)>,
}

pub(crate) struct Package {
    bytes: Vec<u8>,
    pub(crate) blobs: Vec<Blob>,
    pub(crate) graphs: [Graph; 4],
    pub(crate) voices: Vec<Voice>,
    pub(crate) unicode: Unicode,
    pub(crate) sample_rate: u32,
    pub(crate) hop: usize,
    pub(crate) channels: usize,
    pub(crate) author: Option<Vec<u8>>,
}

pub(crate) fn elements(shape: &[usize]) -> Result<usize> {
    if shape.len() > 12 || shape.iter().any(|&n| n > MAX_ELEMENTS) {
        return Err(Error::new("unsupported tensor shape"));
    }
    shape.iter().try_fold(1usize, |len, &dim| {
        len.checked_mul(dim)
            .filter(|&n| n <= MAX_ELEMENTS)
            .ok_or_else(|| Error::new("tensor exceeds size limit"))
    })
}

pub(crate) fn dimension(axis: i64, rank: usize) -> Result<usize> {
    let axis = if axis < 0 { axis + rank as i64 } else { axis };
    usize::try_from(axis)
        .ok()
        .filter(|&i| i < rank)
        .ok_or_else(|| Error::new("axis is outside tensor rank"))
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(count).ok_or_else(self.invalid())?;
        let bytes = self.bytes.get(self.pos..end).ok_or_else(self.invalid())?;
        self.pos = end;
        Ok(bytes)
    }

    fn invalid(&self) -> impl FnOnce() -> Error + use<> {
        let pos = self.pos;
        move || Error::new(format!("invalid or truncated Supertonic 3 graph data at byte {pos}"))
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn usize(&mut self) -> Result<usize> {
        Ok(self.u32()? as usize)
    }

    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn count(&mut self, limit: usize) -> Result<usize> {
        let n = self.usize()?;
        if n > limit || n > self.bytes.len() - self.pos {
            return Err(self.invalid()());
        }
        Ok(n)
    }

    fn string(&mut self) -> Result<String> {
        let n = u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as usize;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| self.invalid()())
    }

    fn list<T>(
        &mut self,
        limit: usize,
        mut read: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<Vec<T>> {
        let n = self.count(limit)?;
        (0..n).map(|_| read(self)).collect()
    }

    fn node(&mut self) -> Result<Node> {
        let op = *Op::TABLE
            .get(usize::from(self.u8()?))
            .ok_or_else(self.invalid())?;
        let name = self.string()?;
        let inputs = self.list(256, Self::usize)?;
        let outputs = self.list(32, Self::usize)?;
        let attrs = self.list(32, |reader| {
            let key = reader.string()?;
            let value = match reader.u8()? {
                0 => Attr::Int(reader.i64()?),
                1 => Attr::Float(f32::from_bits(reader.u32()?)),
                2 => Attr::Text(reader.string()?),
                3 => Attr::Ints(reader.list(64, Self::i64)?),
                _ => return Err(reader.invalid()()),
            };
            Ok((key, value))
        })?;
        Ok(Node {
            op,
            name,
            inputs,
            outputs,
            attrs,
        })
    }

    fn graph(&mut self, blobs: usize, expected_inputs: &[&str]) -> Result<Graph> {
        let slots = self.count(20_000)?;
        let inputs = self.list(16, |reader| Ok((reader.string()?, reader.usize()?)))?;
        if inputs
            .iter()
            .map(|(name, _)| name.as_str())
            .ne(expected_inputs.iter().copied())
        {
            return Err(Error::new("unexpected Supertonic 3 graph inputs"));
        }
        let bindings = self.list(20_000, |reader| Ok((reader.usize()?, reader.usize()?)))?;
        let nodes = self.list(20_000, Self::node)?;
        let outputs = self.list(16, Self::usize)?;
        let mut defined = vec![false; slots];
        let mut define = |slot: usize| {
            let item = defined
                .get_mut(slot)
                .ok_or_else(|| Error::new("invalid Supertonic 3 graph slot"))?;
            if std::mem::replace(item, true) {
                return Err(Error::new("redefined Supertonic 3 graph slot"));
            }
            Ok(())
        };
        for (_, slot) in &inputs {
            define(*slot)?;
        }
        for &(slot, blob) in &bindings {
            if blob >= blobs {
                return Err(self.invalid()());
            }
            define(slot)?;
        }
        let mut uses = vec![0; slots];
        for node in &nodes {
            if node.outputs.is_empty() {
                return Err(self.invalid()());
            }
            for &slot in node.inputs.iter().filter(|&&slot| slot != NONE) {
                if defined.get(slot) != Some(&true) {
                    return Err(self.invalid()());
                }
                uses[slot] += 1;
            }
            for &slot in &node.outputs {
                if slot != NONE {
                    let item = defined.get_mut(slot).ok_or_else(self.invalid())?;
                    if std::mem::replace(item, true) {
                        return Err(self.invalid()());
                    }
                }
            }
        }
        if outputs.len() != 1 || outputs.iter().any(|&slot| defined.get(slot) != Some(&true)) {
            return Err(self.invalid()());
        }
        for &slot in &outputs {
            uses[slot] += 1;
        }
        Ok(Graph {
            inputs,
            bindings,
            nodes,
            outputs,
            uses,
            steps: None,
        })
    }
}

impl Package {
    /// Zero-copy load of a Supertonic 3 model packaged in a PRK v1 container (`ARCH_SUPERTONIC_V3`).
    pub(crate) fn from_prk(prk: crate::prk::PrkPackage) -> Result<Self> {
        if prk.arch_id != crate::prk::ARCH_SUPERTONIC_V3 {
            return Err(Error::new(format!(
                "unsupported PRK arch_id {} for Supertonic 3",
                prk.arch_id
            )));
        }
        let graphs_range = prk
            .supertonic_graphs_range
            .clone()
            .ok_or_else(|| Error::new("PRK Supertonic 3 package missing SUPERTONIC_GRAPHS section"))?;
        let mut blobs = Vec::with_capacity(prk.tensors.len());
        for t in &prk.tensors {
            let n = elements(&t.shape)?;
            let expected = match t.kind {
                Kind::Q4 | Kind::Q8 if t.shape.len() >= 2 => {
                    t.shape[0] * t.kind.row_bytes(elements(&t.shape[1..])?)
                }
                Kind::Q4 | Kind::Q8 => {
                    return Err(Error::new("invalid quantized Supertonic 3 tensor rank"))
                }
                _ => t.kind.row_bytes(n),
            };
            if t.range.len() != expected {
                return Err(Error::new(format!(
                    "PRK Supertonic 3 tensor {} length {} != expected {}",
                    t.name,
                    t.range.len(),
                    expected
                )));
            }
            blobs.push(Blob {
                kind: t.kind,
                shape: t.shape.clone(),
                range: t.range.clone(),
            });
        }
        let author = prk.author;
        let bytes = prk.bytes;
        let (graphs, voices, unicode, sample_rate, hop, channels) = {
            let tail = &bytes[graphs_range];
            let mut r = Reader {
                bytes: tail,
                pos: 0,
            };
            Self::parse_tail(&mut r, &blobs, &bytes)?
        };
        Ok(Self {
            bytes,
            blobs,
            graphs,
            voices,
            unicode,
            sample_rate,
            hop,
            channels,
            author,
        })
    }

    fn parse_tail(
        r: &mut Reader<'_>,
        blobs: &[Blob],
        all_bytes: &[u8],
    ) -> Result<([Graph; 4], Vec<Voice>, Unicode, u32, usize, usize)> {
        let sample_rate = r.u32()?;
        let hop = r.usize()?;
        let compression = r.usize()?;
        let channels = r.usize()?;
        if (sample_rate, hop, compression, channels) != (44100, 512, 6, 24) {
            return Err(Error::new("unsupported Supertonic 3 audio configuration"));
        }
        let mut graphs = [
            r.graph(blobs.len(), &["text_ids", "style_dp", "text_mask"])?,
            r.graph(blobs.len(), &["text_ids", "style_ttl", "text_mask"])?,
            r.graph(
                blobs.len(),
                &[
                    "noisy_latent",
                    "text_emb",
                    "style_ttl",
                    "latent_mask",
                    "text_mask",
                    "current_step",
                    "total_step",
                ],
            )?,
            r.graph(blobs.len(), &["latent"])?,
        ];
        for graph in &mut graphs {
            graph.fuse_gelu(blobs, all_bytes);
            if cfg!(any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                all(target_arch = "wasm32", target_feature = "simd128")
            )) {
                graph.fuse_channel_norm();
            }
        }
        // Only the noisy latent and current step change within one denoising loop.
        graphs[2].plan_steps(&[0, 5]);
        let voices = r.list(256, |r| {
            let name = r.string()?;
            let ttl = r.usize()?;
            let dp = r.usize()?;
            for (id, dims) in [(ttl, [1, 50, 256]), (dp, [1, 8, 16])] {
                let blob = blobs.get(id).ok_or_else(r.invalid())?;
                if blob.kind != Kind::F32 || blob.shape != dims {
                    return Err(r.invalid()());
                }
            }
            Ok(Voice { name, ttl, dp })
        })?;
        let index = r.list(65536, |r| {
            Ok(i16::from_le_bytes(r.take(2)?.try_into().unwrap()))
        })?;
        let decompositions = r.list(32768, |r| Ok((r.u32()?, r.list(64, Reader::u32)?)))?;
        let combining = r.list(32768, |r| Ok((r.u32()?, r.u8()?)))?;
        if voices.is_empty() || index.len() != 65536 || r.pos != r.bytes.len() {
            return Err(r.invalid()());
        }
        Ok((
            graphs,
            voices,
            Unicode {
                index,
                decompositions,
                combining,
            },
            sample_rate,
            hop * compression,
            channels * compression,
        ))
    }

    pub(crate) fn payload(&self, blob: usize) -> &[u8] {
        &self.bytes[self.blobs[blob].range.clone()]
    }
}
}

#[cfg(feature = "supertonic")]
pub(crate) use supertonic::*;
