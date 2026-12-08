#[cfg(all(feature = "supertonic", feature = "wasm-kernel-tests"))]
pub(crate) mod activation;
#[cfg(all(feature = "supertonic", not(feature = "wasm-kernel-tests")))]
mod activation;
#[cfg(feature = "supertonic")]
mod arena;
#[cfg(all(
    feature = "supertonic",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
mod conv;
pub(crate) mod dot;
#[cfg(all(
    feature = "supertonic",
    feature = "wasm-kernel-tests",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
pub(crate) mod integer;
#[cfg(all(
    feature = "supertonic",
    not(feature = "wasm-kernel-tests"),
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
mod integer;
#[cfg(feature = "supertonic")]
mod layers;
#[cfg(feature = "supertonic")]
mod metadata;
pub(crate) mod pool;
#[cfg(all(feature = "supertonic", feature = "wasm-kernel-tests"))]
pub(crate) mod shape;
#[cfg(all(feature = "supertonic", not(feature = "wasm-kernel-tests")))]
mod shape;
#[cfg(all(
    feature = "supertonic",
    any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
mod simd4;

use dot::Kernels;
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub(crate) use pool::{wasm_worker_handle_free, wasm_worker_run, WasmShared};

#[cfg(feature = "supertonic")]
use crate::format::{elements, Graph, Kind, Node, Op, Package, NONE};
#[cfg(feature = "supertonic")]
use crate::{Error, Result};
#[cfg(feature = "supertonic")]
pub(crate) use metadata::Shape;
#[cfg(feature = "supertonic")]
use std::borrow::Cow;
#[cfg(feature = "supertonic")]
use std::ops::{Deref, DerefMut};
#[cfg(feature = "supertonic")]
use std::rc::Rc;

#[cfg(feature = "supertonic")]
#[derive(Clone)]
pub(crate) struct Buffer<T>(Rc<Storage<T>>);

#[cfg(feature = "supertonic")]
enum Storage<T> {
    Owned(Vec<T>),
    Arena(arena::Region<T>),
}

#[cfg(feature = "supertonic")]
impl<T> Storage<T> {
    fn slice_mut(&mut self) -> &mut [T] {
        match self {
            Self::Owned(values) => values,
            Self::Arena(values) => values.samples_mut(),
        }
    }
}

#[cfg(feature = "supertonic")]
impl<T> From<Vec<T>> for Buffer<T> {
    fn from(values: Vec<T>) -> Self {
        Self(Rc::new(Storage::Owned(values)))
    }
}

#[cfg(feature = "supertonic")]
impl<T> Deref for Buffer<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match &*self.0 {
            Storage::Owned(values) => values,
            Storage::Arena(values) => values.samples(),
        }
    }
}

#[cfg(feature = "supertonic")]
impl<T> DerefMut for Buffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        Rc::get_mut(&mut self.0)
            .expect("a writable scratch buffer has one owner")
            .slice_mut()
    }
}

#[cfg(feature = "supertonic")]
impl<T> Buffer<T> {
    fn owned(&mut self) -> &mut Vec<T> {
        match Rc::get_mut(&mut self.0).unwrap() {
            Storage::Owned(values) => values,
            Storage::Arena(_) => unreachable!(),
        }
    }

    fn capacity(&self) -> usize {
        match &*self.0 {
            Storage::Owned(values) => values.capacity(),
            Storage::Arena(_) => unreachable!(),
        }
    }
}

#[cfg(feature = "supertonic")]
#[derive(Clone)]
enum Data {
    Float(Buffer<f32>),
    Int(Buffer<i64>),
    Blob(usize),
}

#[cfg(feature = "supertonic")]
#[derive(Clone)]
pub(crate) struct Tensor {
    pub(crate) shape: Shape,
    data: Data,
}

#[cfg(feature = "supertonic")]
impl Tensor {
    pub(crate) fn floats(shape: Shape, values: Buffer<f32>) -> Self {
        Self {
            shape,
            data: Data::Float(values),
        }
    }

    pub(crate) fn ints(shape: Shape, values: Buffer<i64>) -> Self {
        Self {
            shape,
            data: Data::Int(values),
        }
    }

    pub(crate) fn blob(package: &Package, id: usize) -> Self {
        Self {
            shape: package.blobs[id].shape.iter().copied().collect(),
            data: Data::Blob(id),
        }
    }

    fn kind(&self, model: &Package) -> Kind {
        match self.data {
            Data::Float(_) => Kind::F32,
            Data::Int(_) => Kind::I64,
            Data::Blob(id) => model.blobs[id].kind,
        }
    }

    fn storage<'a>(&self, model: &'a Package) -> Result<(Kind, &'a [u8])> {
        match self.data {
            Data::Blob(id) => Ok((model.blobs[id].kind, model.payload(id))),
            _ => Err(Error::new("expected a packed weight tensor")),
        }
    }

    pub(crate) fn float<'a>(&'a self, model: &'a Package) -> Result<Cow<'a, [f32]>> {
        match &self.data {
            Data::Float(data) => Ok(Cow::Borrowed(data)),
            Data::Blob(id) if model.blobs[*id].kind == Kind::F32 => {
                let bytes = model.payload(*id);
                // All f32 bit patterns are valid. align_to checks the pointer alignment.
                let (prefix, values, suffix) = unsafe { bytes.align_to::<f32>() };
                if cfg!(target_endian = "little") && prefix.is_empty() && suffix.is_empty() {
                    Ok(Cow::Borrowed(values))
                } else {
                    Ok(Cow::Owned(
                        bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(f32::from_le_bytes)
                            .collect(),
                    ))
                }
            }
            _ => Err(Error::new("expected a float tensor")),
        }
    }

    fn int<'a>(&'a self, model: &'a Package) -> Result<Cow<'a, [i64]>> {
        match &self.data {
            Data::Int(data) => Ok(Cow::Borrowed(data)),
            Data::Blob(id) if model.blobs[*id].kind == Kind::I64 => {
                let bytes = model.payload(*id);
                // All i64 bit patterns are valid and the slice bounds are checked on load.
                let (prefix, values, suffix) = unsafe { bytes.align_to::<i64>() };
                if cfg!(target_endian = "little") && prefix.is_empty() && suffix.is_empty() {
                    Ok(Cow::Borrowed(values))
                } else {
                    Ok(Cow::Owned(
                        bytes
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .copied()
                            .map(i64::from_le_bytes)
                            .collect(),
                    ))
                }
            }
            _ => Err(Error::new("expected an integer tensor")),
        }
    }

    fn reshape(&self, shape: Shape) -> Result<Self> {
        if elements(&shape)? != elements(&self.shape)? {
            return Err(Error::new("reshape changes the element count"));
        }
        Ok(Self {
            shape,
            data: self.data.clone(),
        })
    }
}

#[cfg(feature = "supertonic")]
#[derive(Default)]
struct Buffers<T> {
    arena: Option<Rc<arena::Arena<T>>>,
    handles: Vec<Buffer<T>>,
    small: Vec<Buffer<T>>,
    large: Vec<Buffer<T>>,
    bytes: usize,
}

#[cfg(feature = "supertonic")]
impl<T: Copy + Default> Buffers<T> {
    fn take(&mut self, len: usize) -> Buffer<T> {
        self.take_with_zero(len, true)
    }

    fn take_dirty(&mut self, len: usize) -> Buffer<T> {
        self.take_with_zero(len, false)
    }

    fn take_with_zero(&mut self, len: usize, zero: bool) -> Buffer<T> {
        if let Some(region) = self.arena.as_ref().and_then(|arena| {
            if zero {
                arena.take(len)
            } else {
                arena.take_dirty(len)
            }
        }) {
            let mut buffer = self.handles.pop().unwrap_or_else(|| Vec::new().into());
            *Rc::get_mut(&mut buffer.0).unwrap() = Storage::Arena(region);
            return buffer;
        }
        let list = if len < 256 {
            &mut self.small
        } else {
            &mut self.large
        };
        let best = list
            .iter()
            .enumerate()
            .filter(|(_, buf)| (len..=len.saturating_mul(4).max(16)).contains(&buf.capacity()))
            .min_by_key(|(_, buf)| buf.capacity())
            .map(|(i, _)| i);
        let mut buffer = if let Some(i) = best {
            let buffer = list.remove(i);
            self.bytes -= buffer.capacity() * std::mem::size_of::<T>();
            buffer
        } else {
            Vec::new().into()
        };
        let values = buffer.owned();
        if values.capacity() < len {
            values.reserve_exact(len);
        }
        values.resize(len, T::default());
        buffer
    }

    fn put(&mut self, mut buffer: Buffer<T>, byte_limit: usize) {
        if Rc::strong_count(&buffer.0) != 1 {
            return;
        }
        let storage = Rc::get_mut(&mut buffer.0).unwrap();
        if matches!(storage, Storage::Arena(_)) {
            *storage = Storage::Owned(Vec::new());
            if self.handles.len() < 512 {
                self.handles.push(buffer);
            }
            return;
        }
        let capacity = buffer.capacity();
        let bytes = capacity * std::mem::size_of::<T>();
        if bytes > byte_limit {
            return;
        }
        while self.bytes + bytes > byte_limit {
            let victims = if self.large.is_empty() {
                &mut self.small
            } else {
                &mut self.large
            };
            let oldest = victims.remove(0);
            self.bytes -= oldest.capacity() * std::mem::size_of::<T>();
        }
        let list = if capacity < 256 {
            &mut self.small
        } else {
            &mut self.large
        };
        if list.len() == 48 {
            let oldest = list.remove(0);
            self.bytes -= oldest.capacity() * std::mem::size_of::<T>();
        }
        buffer.owned().clear();
        list.push(buffer);
        self.bytes += bytes;
    }
}

#[cfg(feature = "supertonic")]
#[derive(Default)]
pub(crate) struct Scratch {
    floats: Buffers<f32>,
    ints: Buffers<i64>,
    slots: Vec<Option<Tensor>>,
    uses: Vec<usize>,
    node_outputs: Vec<Tensor>,
    step_values: Vec<Option<Tensor>>,
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    integer: integer::Workspace,
}

#[cfg(feature = "supertonic")]
impl Scratch {
    pub(crate) fn floats(&mut self, len: usize) -> Buffer<f32> {
        self.floats.take(len)
    }

    pub(crate) fn floats_dirty(&mut self, len: usize) -> Buffer<f32> {
        self.floats.take_dirty(len)
    }

    pub(crate) fn ints(&mut self, len: usize) -> Buffer<i64> {
        self.ints.take(len)
    }

    fn recycle_ints(&mut self, buffer: Buffer<i64>) {
        self.ints.put(buffer, 1024 * 1024);
    }

    fn recycle_floats(&mut self, buffer: Buffer<f32>) {
        self.floats.put(buffer, 7 * 1024 * 1024);
    }

    fn int_tensor(
        &mut self,
        shape: Shape,
        len: usize,
        values: impl IntoIterator<Item = i64>,
    ) -> Tensor {
        let mut out = self.ints(len);
        for (dst, value) in out.iter_mut().zip(values) {
            *dst = value;
        }
        Tensor::ints(shape, out)
    }

    pub(crate) fn recycle(&mut self, tensor: Tensor) {
        match tensor.data {
            Data::Float(data) => self.recycle_floats(data),
            Data::Int(data) => self.recycle_ints(data),
            Data::Blob(_) => {}
        }
    }
}

pub(crate) struct RuntimeState {
    #[cfg(feature = "supertonic")]
    scratch: Scratch,
    kernels: Kernels,
    backend: crate::Backend,
}

impl RuntimeState {
    pub(crate) fn new(threads: usize) -> Self {
        Self {
            #[cfg(feature = "supertonic")]
            scratch: Scratch::default(),
            kernels: Kernels::new(threads),
            backend: crate::Backend::Float,
        }
    }

    pub(crate) fn persistent(threads: usize, backend: crate::Backend) -> Self {
        let mut state = Self::new(threads);
        state.backend = backend;
        // Reuse a bounded slab. Larger live sets fall back to owned buffers.
        #[cfg(feature = "supertonic")]
        {
            state.scratch.floats.arena = Some(arena::Arena::new(10 * 1024 * 1024 / size_of::<f32>()));
        }
        state
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    pub(crate) fn worker_handle(&self) -> *const WasmShared {
        self.kernels.pool.worker_handle()
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    pub(crate) fn ready_workers(&self) -> u32 {
        self.kernels.pool.ready_workers()
    }

    #[allow(dead_code)]
    pub(crate) fn kernels_mut(&mut self) -> &mut Kernels {
        &mut self.kernels
    }

    #[allow(dead_code)]
    pub(crate) fn backend(&self) -> crate::Backend {
        self.backend
    }

    pub(crate) fn supports_integer() -> bool {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        return dot::Dot::new().supports_tiles();
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        return false;
    }
}

#[cfg(feature = "supertonic")]
pub(crate) struct Runtime<'a> {
    model: &'a Package,
    pub(crate) scratch: &'a mut Scratch,
    kernels: &'a mut Kernels,
    backend: crate::Backend,
    integer_graph: bool,
    #[cfg(feature = "profiling")]
    pub(crate) profile: Option<&'a mut [crate::profiling::GraphProfile; 4]>,
}

#[cfg(feature = "supertonic")]
#[derive(Default)]
pub(crate) struct StepCache {
    ready: bool,
    values: Vec<Option<Tensor>>,
}

#[cfg(feature = "supertonic")]
impl<'a> Runtime<'a> {
    pub(crate) fn new(model: &'a Package, state: &'a mut RuntimeState) -> Self {
        Self {
            model,
            scratch: &mut state.scratch,
            kernels: &mut state.kernels,
            backend: state.backend,
            integer_graph: false,
            #[cfg(feature = "profiling")]
            profile: None,
        }
    }

    pub(crate) fn run<const N: usize>(
        &mut self,
        graph: usize,
        inputs: [Tensor; N],
    ) -> Result<Tensor> {
        self.evaluate(graph, &mut inputs.into_iter(), None)
    }

    pub(crate) fn step<const N: usize>(
        &mut self,
        graph: usize,
        inputs: [Tensor; N],
        cache: &mut StepCache,
    ) -> Result<Tensor> {
        self.evaluate(graph, &mut inputs.into_iter(), Some(cache))
    }

    pub(crate) fn step_cache(&mut self) -> StepCache {
        StepCache {
            ready: false,
            values: std::mem::take(&mut self.scratch.step_values),
        }
    }

    pub(crate) fn recycle_steps(&mut self, mut cache: StepCache) {
        for value in cache.values.drain(..).flatten() {
            self.scratch.recycle(value);
        }
        self.scratch.step_values = cache.values;
    }

    fn evaluate(
        &mut self,
        graph: usize,
        inputs: &mut dyn ExactSizeIterator<Item = Tensor>,
        cache: Option<&mut StepCache>,
    ) -> Result<Tensor> {
        let definition = &self.model.graphs[graph];
        self.integer_graph = graph == 2 && self.backend != crate::Backend::Float;
        #[cfg(feature = "profiling")]
        if let Some(profile) = self.profile.take() {
            let report = &mut profile[graph];
            let result = {
                let _span = report.metrics.measure(crate::profiling::Level::Graph);
                self.evaluate_nodes(definition, inputs, cache, Some(&mut report.nodes))
            };
            self.profile = Some(profile);
            return result;
        }
        self.evaluate_nodes(
            definition,
            inputs,
            cache,
            #[cfg(feature = "profiling")]
            None,
        )
    }

    fn evaluate_nodes(
        &mut self,
        graph: &Graph,
        inputs: &mut dyn ExactSizeIterator<Item = Tensor>,
        mut cache: Option<&mut StepCache>,
        #[cfg(feature = "profiling")] mut profile: Option<&mut [crate::profiling::Metrics]>,
    ) -> Result<Tensor> {
        if inputs.len() != graph.inputs.len() {
            return Err(Error::new("incorrect graph input count"));
        }
        let step_plan = cache.as_ref().and(graph.steps.as_ref());
        let reuse = step_plan.is_some() && cache.as_ref().is_some_and(|cache| cache.ready);
        let mut slots = std::mem::take(&mut self.scratch.slots);
        let mut uses = std::mem::take(&mut self.scratch.uses);
        let mut outputs = std::mem::take(&mut self.scratch.node_outputs);
        if reuse {
            slots.clone_from(&cache.as_ref().unwrap().values);
            uses.extend_from_slice(&step_plan.unwrap().uses);
        } else {
            slots.resize_with(graph.uses.len(), || None);
            uses.extend_from_slice(&graph.uses);
            if let Some(cache) = cache.as_mut() {
                cache.values.resize_with(graph.uses.len(), || None);
            }
        }
        let evaluated = (|| {
            for ((_, slot), input) in graph.inputs.iter().zip(inputs) {
                if uses[*slot] > 0 {
                    slots[*slot] = Some(input);
                } else {
                    self.scratch.recycle(input);
                }
            }
            for &(slot, blob) in &graph.bindings {
                if uses[slot] > 0 {
                    slots[slot] = Some(Tensor::blob(self.model, blob));
                }
            }
            for (i, node) in graph.nodes.iter().enumerate() {
                if reuse && !step_plan.unwrap().varying[i] {
                    continue;
                }
                #[cfg(feature = "profiling")]
                let _span = profile
                    .as_deref_mut()
                    .map(|nodes| nodes[i].measure(crate::profiling::Level::Node));
                let in_place = match (node.op, node.inputs.as_slice()) {
                    (Op::Gelu, [input]) if uses.get(*input) == Some(&1) => slots[*input]
                        .as_mut()
                        .and_then(|tensor| self.gelu_in_place(tensor)),
                    _ => None,
                };
                let result = if let Some(tensor) = in_place {
                    outputs.push(tensor);
                    Ok(())
                } else {
                    let args = Args {
                        node,
                        slots: &slots,
                    };
                    if node.op == Op::Split {
                        self.split(&args, &mut outputs)
                    } else {
                        self.exec(&args).map(|tensor| outputs.push(tensor))
                    }
                };
                result.map_err(|e| Error::new(format!("{:?} {}: {e}", node.op, node.name)))?;
                if outputs.len() != node.outputs.len() {
                    return Err(Error::new("incorrect graph output count"));
                }
                for &slot in node.inputs.iter().filter(|&&slot| slot != NONE) {
                    uses[slot] -= 1;
                    if uses[slot] == 0 {
                        self.scratch.recycle(slots[slot].take().unwrap());
                    }
                }
                for (&slot, tensor) in node.outputs.iter().zip(outputs.drain(..)) {
                    if slot != NONE && uses[slot] > 0 {
                        if !reuse && step_plan.is_some_and(|plan| plan.keep[slot]) {
                            cache.as_mut().unwrap().values[slot] = Some(tensor.clone());
                        }
                        slots[slot] = Some(tensor);
                    } else {
                        self.scratch.recycle(tensor);
                    }
                }
            }
            let result = slots[graph.outputs[0]]
                .take()
                .ok_or_else(|| Error::new("missing graph output"))?;
            if let Some(cache) = cache {
                cache.ready = true;
            }
            Ok(result)
        })();
        for tensor in slots.drain(..).flatten().chain(outputs.drain(..)) {
            self.scratch.recycle(tensor);
        }
        uses.clear();
        self.scratch.slots = slots;
        self.scratch.uses = uses;
        self.scratch.node_outputs = outputs;
        evaluated
    }

    fn gelu_in_place(&mut self, tensor: &mut Tensor) -> Option<Tensor> {
        let Data::Float(values) = &mut tensor.data else {
            return None;
        };
        let values = Rc::get_mut(&mut values.0)?.slice_mut();
        let dot = self.kernels.dot;
        let work = values.len().saturating_mul(8);
        self.kernels.pool.chunks(values, 4096, work, |_, values| {
            activation::gelu_in_place(dot, values);
        });
        Some(tensor.clone())
    }
}

#[cfg(feature = "supertonic")]
struct Args<'a> {
    node: &'a Node,
    slots: &'a [Option<Tensor>],
}

#[cfg(feature = "supertonic")]
impl<'a> Args<'a> {
    fn get(&self, i: usize) -> Option<&'a Tensor> {
        self.node
            .inputs
            .get(i)
            .and_then(|&slot| self.slots.get(slot))
            .and_then(Option::as_ref)
    }

    fn at(&self, i: usize) -> Result<&'a Tensor> {
        self.get(i)
            .ok_or_else(|| Error::new(format!("missing input {i}")))
    }
}
