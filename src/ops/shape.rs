use super::{dot, metadata::Small, Args, Runtime, Shape, Tensor};
use crate::format::{dimension, elements, Kind, Op::*};
use crate::{Error, Result};

pub(super) fn dims(values: &[i64]) -> Result<Shape> {
    values
        .iter()
        .map(|&value| {
            usize::try_from(value).map_err(|_| Error::new("negative or oversized dimension"))
        })
        .collect()
}

pub(super) fn strides(shape: &[usize]) -> Shape {
    let mut stride = 1usize;
    let mut result = Small::repeated(0, shape.len());
    for (i, &dim) in shape.iter().enumerate().rev() {
        result[i] = stride;
        stride = stride.saturating_mul(dim);
    }
    result
}

pub(super) fn broadcast(shapes: &[&[usize]]) -> Result<Shape> {
    let rank = shapes.iter().map(|shape| shape.len()).max().unwrap_or(0);
    let mut output = Small::repeated(1, rank);
    for shape in shapes {
        for (i, &dim) in shape.iter().enumerate() {
            let out = &mut output[rank - shape.len() + i];
            if *out != dim && *out != 1 && dim != 1 {
                return Err(Error::new("incompatible broadcast shapes"));
            }
            if *out == 1 {
                *out = dim;
            }
        }
    }
    elements(&output)?;
    Ok(output)
}

fn project(mut flat: usize, layout: &[usize], steps: &[usize]) -> usize {
    let mut offset = 0;
    for (&stride, &step) in layout.iter().zip(steps) {
        let coordinate = flat / stride;
        offset += coordinate * step;
        flat %= stride;
    }
    offset
}

pub(super) struct View {
    steps: Shape,
    repeat: Option<usize>,
}

impl View {
    pub(super) fn new(input: &[usize], output: &[usize]) -> Self {
        let mut steps = Small::repeated(0, output.len());
        let start = output.len() - input.len();
        for (i, (&size, stride)) in input.iter().zip(strides(input).iter().copied()).enumerate() {
            if size != 1 {
                steps[start + i] = stride;
            }
        }
        // For scalar, identical and suffix shapes the index is a single remainder.
        let repeat = if input.iter().product::<usize>() == 1 {
            Some(1)
        } else if output.ends_with(input) {
            Some(input.iter().product())
        } else {
            None
        };
        Self { steps, repeat }
    }

    #[inline]
    pub(super) fn index(&self, flat: usize, layout: &[usize]) -> usize {
        match self.repeat {
            Some(1) => 0,
            Some(n) if flat < n => flat,
            Some(n) => flat % n,
            None => project(flat, layout, &self.steps),
        }
    }
}

pub(super) fn broadcast_rows<const N: usize>(
    shape: &[usize],
    views: [&View; N],
) -> (usize, [bool; N]) {
    let mut axes = shape.iter().enumerate().rev().filter(|&(_, &dim)| dim > 1);
    let Some((axis, &inner)) = axes.next() else {
        return (1, [false; N]);
    };
    let mut width = inner;
    let contiguous = views.map(|v| v.steps[axis] != 0);
    for (axis, &dim) in axes {
        if views
            .iter()
            .zip(contiguous)
            .any(|(v, step)| v.steps[axis] != width * usize::from(step))
        {
            break;
        }
        width *= dim;
    }
    (width, contiguous)
}

impl Runtime<'_> {
    fn remap(
        &mut self,
        x: &Tensor,
        shape: Shape,
        mut get: impl FnMut(usize) -> usize,
    ) -> Result<Tensor> {
        let count = elements(&shape)?;
        if x.kind(self.model) == Kind::I64 {
            let src = x.int(self.model)?;
            return Ok(self
                .scratch
                .int_tensor(shape, count, (0..count).map(|i| src[get(i)])));
        }
        let src = x.float(self.model)?;
        let mut out = self.scratch.floats_dirty(count);
        for (i, y) in out.iter_mut().enumerate() {
            *y = src[get(i)];
        }
        Ok(Tensor::floats(shape, out))
    }

    pub(super) fn shape_op(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        let rank = x.shape.len();
        match a.node.op {
            Concat => self.concat(a),
            ConstantOfShape => {
                let shape = dims(&x.int(self.model)?)?;
                let count = elements(&shape)?;
                if let Some(value) = a.node.int_fill() {
                    let mut out = self.scratch.ints(count);
                    out.fill(value);
                    Ok(Tensor::ints(shape, out))
                } else {
                    let mut out = self.scratch.floats(count);
                    out.fill(a.node.float("fill", 0.0));
                    Ok(Tensor::floats(shape, out))
                }
            }
            Expand => {
                let target = dims(&a.at(1)?.int(self.model)?)?;
                let shape = broadcast(&[&x.shape, &target])?;
                let layout = strides(&shape);
                let view = View::new(&x.shape, &shape);
                self.remap(x, shape, |i| view.index(i, &layout))
            }
            Gather => self.gather(a),
            Pad => self.pad(a),
            Reshape => {
                let mut shape = Shape::repeated(0, 0);
                let mut missing = None;
                for (i, &value) in a.at(1)?.int(self.model)?.iter().enumerate() {
                    let dim = match value {
                        -1 if missing.is_none() => {
                            missing = Some(i);
                            1
                        }
                        0 if a.node.int("allowzero", 0) == 0 => *x
                            .shape
                            .get(i)
                            .ok_or_else(|| Error::new("reshape zero has no source axis"))?,
                        value => usize::try_from(value)
                            .map_err(|_| Error::new("invalid reshape dimension"))?,
                    };
                    shape.push(dim);
                }
                if let Some(index) = missing {
                    let known = elements(&shape)?;
                    if known == 0 {
                        return Err(Error::new("cannot infer an empty reshape dimension"));
                    }
                    shape[index] = elements(&x.shape)? / known;
                }
                x.reshape(shape)
            }
            Shape => {
                let limit = |value: i64| {
                    (if value < 0 {
                        value + rank as i64
                    } else {
                        value
                    })
                    .clamp(0, rank as i64) as usize
                };
                let start = limit(a.node.int("start", 0));
                let end = limit(a.node.int("end", rank as i64)).max(start);
                let values = x.shape[start..end].iter().map(|&dim| dim as i64);
                Ok(self
                    .scratch
                    .int_tensor([end - start].into(), end - start, values))
            }
            Slice => self.slice(a),
            Squeeze | Unsqueeze => {
                let supplied = a.get(1).map(|t| t.int(self.model)).transpose()?;
                let input_axes = supplied.as_deref().unwrap_or(&[]);
                if a.node.op == Squeeze && supplied.is_none() {
                    return x.reshape(x.shape.iter().copied().filter(|&d| d != 1).collect());
                }
                let axes_rank = rank
                    + if a.node.op == Unsqueeze {
                        input_axes.len()
                    } else {
                        0
                    };
                if axes_rank > 12 {
                    return Err(Error::new("squeeze or unsqueeze rank exceeds limit"));
                }
                let mut axes = Small::repeated(false, axes_rank);
                for &axis in input_axes {
                    let i = dimension(axis, axes_rank)?;
                    if std::mem::replace(&mut axes[i], true) {
                        return Err(Error::new("duplicate squeeze or unsqueeze axis"));
                    }
                }
                if a.node.op == Squeeze {
                    if x.shape
                        .iter()
                        .zip(axes.iter())
                        .any(|(&d, &remove)| remove && d != 1)
                    {
                        return Err(Error::new("squeeze axis has more than one element"));
                    }
                    x.reshape(
                        x.shape
                            .iter()
                            .zip(axes.iter().copied())
                            .filter_map(|(&d, remove)| (!remove).then_some(d))
                            .collect(),
                    )
                } else {
                    let mut original = x.shape.iter().copied();
                    x.reshape(
                        axes.iter()
                            .copied()
                            .map(|insert| if insert { 1 } else { original.next().unwrap() })
                            .collect(),
                    )
                }
            }
            Tile => {
                let repeat = dims(&a.at(1)?.int(self.model)?)?;
                if repeat.len() != rank {
                    return Err(Error::new("tile repeats must match input rank"));
                }
                let shape: Shape = x
                    .shape
                    .iter()
                    .zip(repeat.iter().copied())
                    .map(|(dim, n)| dim.saturating_mul(n))
                    .collect();
                let layout = strides(&shape);
                let source = strides(&x.shape);
                self.remap(x, shape, |mut i| {
                    let mut offset = 0;
                    for (d, &stride) in layout.iter().enumerate() {
                        offset += ((i / stride) % x.shape[d]) * source[d];
                        i %= stride;
                    }
                    offset
                })
            }
            Transpose => {
                let default: Small<_> = (0..rank as i64).rev().collect();
                let axes = dims(a.node.ints("perm", &default))?;
                let mut ordered = axes.clone();
                ordered.sort_unstable();
                if !ordered.iter().copied().eq(0..rank) {
                    return Err(Error::new("invalid transpose permutation"));
                }
                let shape: Shape = axes.iter().map(|&i| x.shape[i]).collect();
                if axes.iter().enumerate().all(|(i, &j)| i == j)
                    || x.shape.iter().filter(|&&d| d != 1).count() <= 1
                {
                    return x.reshape(shape);
                }
                let layout = strides(&shape);
                let original = strides(&x.shape);
                let steps: Shape = axes.iter().map(|&i| original[i]).collect();
                if x.kind(self.model) == Kind::I64 {
                    return self.remap(x, shape, |i| project(i, &layout, &steps));
                }
                let src = x.float(self.model)?;
                let mut out = self.scratch.floats_dirty(src.len());
                if !out.is_empty() {
                    transpose_float(&mut self.kernels.pool, &mut out, &src, &shape, &layout, &steps);
                }
                Ok(Tensor::floats(shape, out))
            }
            _ => unreachable!(),
        }
    }

    fn concat(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let first = a.at(0)?;
        let axis = dimension(a.node.int("axis", 0), first.shape.len())?;
        let inputs = || (0..a.node.inputs.len()).map(|i| a.at(i));
        let mut shape = first.shape.clone();
        shape[axis] = 0;
        for t in inputs() {
            let t = t?;
            if t.shape.len() != shape.len()
                || t.kind(self.model) != first.kind(self.model)
                || (0..shape.len()).any(|d| d != axis && t.shape[d] != shape[d])
            {
                return Err(Error::new("incompatible concat inputs"));
            }
            shape[axis] = shape[axis].saturating_add(t.shape[axis]);
        }
        let len = elements(&shape)?;
        let outer = elements(&shape[..axis])?;
        let inner = elements(&shape[axis + 1..])?;
        let width = shape[axis] * inner;
        fn copy<T: Copy>(
            dst: &mut [T],
            src: &[T],
            offset: usize,
            size: usize,
            width: usize,
            outer: usize,
        ) {
            for row in 0..outer {
                let start = row * width + offset;
                dst[start..start + size].copy_from_slice(&src[row * size..(row + 1) * size]);
            }
        }
        let mut offset = 0;
        if first.kind(self.model) == Kind::I64 {
            let mut out = self.scratch.ints(len);
            for x in inputs() {
                let x = x?;
                let size = x.shape[axis] * inner;
                copy(&mut out, &x.int(self.model)?, offset, size, width, outer);
                offset += size;
            }
            Ok(Tensor::ints(shape, out))
        } else {
            let mut out = self.scratch.floats_dirty(len);
            for x in inputs() {
                let x = x?;
                let size = x.shape[axis] * inner;
                copy(&mut out, &x.float(self.model)?, offset, size, width, outer);
                offset += size;
            }
            Ok(Tensor::floats(shape, out))
        }
    }

    fn gather(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let data = a.at(0)?;
        let ids = a.at(1)?;
        let axis = dimension(a.node.int("axis", 0), data.shape.len())?;
        let dim = data.shape[axis] as i64;
        let raw_ids = ids.int(self.model)?;
        let mut ids_data = self.scratch.ints(raw_ids.len());
        for (out, &id) in ids_data.iter_mut().zip(raw_ids.iter()) {
            *out = dimension(id, dim as usize)
                .map_err(|_| Error::new("gather index outside tensor"))? as i64;
        }
        let shape: Shape = data.shape[..axis]
            .iter()
            .chain(ids.shape.iter())
            .chain(&data.shape[axis + 1..])
            .copied()
            .collect();
        let len = elements(&shape)?;
        let inner = elements(&data.shape[axis + 1..])?;
        if matches!(data.kind(self.model), Kind::Q4 | Kind::Q8 | Kind::F16) {
            if axis != 0 {
                return Err(Error::new("packed gather requires axis zero"));
            }
            let (kind, bytes) = data.storage(self.model)?;
            let bw = kind.row_bytes(inner);
            let mut out = self.scratch.floats(len);
            for (&id, dest) in ids_data.iter().zip(out.chunks_mut(inner)) {
                let id = id as usize;
                dot::unpack(kind, &bytes[id * bw..(id + 1) * bw], dest);
            }
            self.scratch.recycle_ints(ids_data);
            return Ok(Tensor::floats(shape, out));
        }
        let result = self.remap(data, shape, |i| {
            let outer = i / inner / ids_data.len();
            let id = ids_data[i / inner % ids_data.len()] as usize;
            (outer * dim as usize + id) * inner + i % inner
        });
        self.scratch.recycle_ints(ids_data);
        result
    }

    fn slice(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        let starts = a.at(1)?.int(self.model)?;
        let ends = a.at(2)?.int(self.model)?;
        let axes = a.get(3).map(|t| t.int(self.model)).transpose()?;
        let steps = a.get(4).map(|t| t.int(self.model)).transpose()?;
        if starts.len() != ends.len()
            || axes.as_ref().is_some_and(|v| v.len() != starts.len())
            || steps.as_ref().is_some_and(|v| v.len() != starts.len())
        {
            return Err(Error::new("slice arrays differ in length"));
        }
        let mut shape = x.shape.clone();
        let mut origin = Small::repeated(0, shape.len());
        let mut skips = Small::repeated(1, shape.len());
        for (i, (&start, &end)) in starts.iter().zip(ends.iter()).enumerate() {
            let axis = dimension(axes.as_ref().map_or(i as i64, |axes| axes[i]), shape.len())?;
            let step = steps.as_ref().map_or(1, |steps| steps[i]);
            let dim = x.shape[axis] as i64;
            let limit = |value: i64| {
                if value < 0 {
                    value.saturating_add(dim)
                } else {
                    value
                }
            };
            let (start, end) = match (step, dim) {
                (0, _) => return Err(Error::new("zero slice step")),
                (_, 0) => (0, 0),
                (1.., _) => (limit(start).clamp(0, dim), limit(end).clamp(0, dim)),
                _ => (
                    limit(start).clamp(0, dim - 1),
                    limit(end).clamp(-1, dim - 1),
                ),
            };
            let distance = if step > 0 { end - start } else { start - end };
            shape[axis] = (distance.max(0) as u64).div_ceil(step.unsigned_abs()) as usize;
            origin[axis] = start;
            skips[axis] = step;
        }
        if shape == x.shape && origin.iter().all(|&i| i == 0) && skips.iter().all(|&i| i == 1) {
            return x.reshape(shape);
        }
        let layout = strides(&shape);
        let source = strides(&x.shape);
        let index = |mut i: usize| {
            let mut index = 0;
            for (d, &stride) in layout.iter().enumerate() {
                index += (origin[d] + (i / stride) as i64 * skips[d]) as usize * source[d];
                i %= stride;
            }
            index
        };
        if x.kind(self.model) == Kind::I64 {
            return self.remap(x, shape, index);
        }
        let count = elements(&shape)?;
        let src = x.float(self.model)?;
        let mut out = self.scratch.floats_dirty(count);
        if count > 0 {
            let width = *shape.last().unwrap_or(&1);
            let step = *skips.last().unwrap_or(&1);
            for (row, dst) in out.chunks_exact_mut(width).enumerate() {
                let start = index(row * width);
                if step == 1 {
                    dst.copy_from_slice(&src[start..start + width]);
                } else {
                    for (col, value) in dst.iter_mut().enumerate() {
                        *value = src[(start as i64 + step * col as i64) as usize];
                    }
                }
            }
        }
        Ok(Tensor::floats(shape, out))
    }

    fn pad(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        let pads = a.at(1)?.int(self.model)?;
        let rank = x.shape.len();
        if pads.len() != rank * 2 || a.get(3).is_some() {
            return Err(Error::new("unsupported pad axes"));
        }
        if pads.iter().all(|&n| n == 0) {
            return Ok(x.clone());
        }
        let shape = (0..rank)
            .map(|i| {
                let n = (x.shape[i] as i64)
                    .checked_add(pads[i])
                    .and_then(|n| n.checked_add(pads[i + rank]));
                n.and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| Error::new("invalid pad size"))
            })
            .collect::<Result<Shape>>()?;
        let count = elements(&shape)?;
        let edge = match a.node.text("mode", "constant") {
            "constant" => false,
            "edge" if !x.shape.contains(&0) => true,
            _ => return Err(Error::new("unsupported pad mode or empty edge")),
        };
        let layout = strides(&shape);
        let source = strides(&x.shape);
        let index = |mut i: usize| {
            let mut offset = 0;
            for (d, &stride) in layout.iter().enumerate() {
                let position = (i / stride) as i64;
                let location = position.saturating_sub(pads[d]);
                let end = x.shape[d] as i64;
                if !edge && !(0..end).contains(&location) {
                    return None;
                }
                offset += location.clamp(0, end - 1) as usize * source[d];
                i %= stride;
            }
            Some(offset)
        };
        if x.kind(self.model) == Kind::I64 {
            let src = x.int(self.model)?;
            let fill = a
                .get(2)
                .map(|v| v.int(self.model))
                .transpose()?
                .map_or(0, |v| v[0]);
            let data = (0..count).map(|i| index(i).map_or(fill, |j| src[j]));
            Ok(self.scratch.int_tensor(shape, count, data))
        } else {
            let src = x.float(self.model)?;
            let fill = a
                .get(2)
                .map(|v| v.float(self.model))
                .transpose()?
                .map_or(0.0, |v| v[0]);
            let mut out = self.scratch.floats_dirty(count);
            let last = rank - 1;
            let src_width = x.shape[last];
            let dst_width = shape[last];
            if src_width > 0
                && dst_width > 0
                && pads[..last]
                    .iter()
                    .chain(&pads[rank..rank + last])
                    .all(|&p| p == 0)
            {
                let leading = (pads[last].max(0) as u64).min(dst_width as u64) as usize;
                let first =
                    (pads[last].saturating_neg().max(0) as u64).min(src_width as u64) as usize;
                let copy = (src_width - first).min(dst_width - leading);
                let src_s = src.as_ref();
                let rows_per_chunk = (4096 / dst_width).max(1);
                let chunk_size = rows_per_chunk * dst_width;
                self.kernels
                    .pool
                    .chunks(&mut out, chunk_size, count.saturating_mul(8), |chunk_idx, chunk| {
                        let base_row = chunk_idx * rows_per_chunk;
                        for (local_row, dst) in chunk.chunks_exact_mut(dst_width).enumerate() {
                            let row = &src_s[(base_row + local_row) * src_width..][..src_width];
                            dst[..leading].fill(if edge { row[0] } else { fill });
                            dst[leading..leading + copy].copy_from_slice(&row[first..first + copy]);
                            dst[leading + copy..].fill(if edge { row[src_width - 1] } else { fill });
                        }
                    });
                return Ok(Tensor::floats(shape, out));
            }
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = index(i).map_or(fill, |j| src[j]);
            }
            Ok(Tensor::floats(shape, out))
        }
    }

    pub(super) fn split(&mut self, a: &Args<'_>, outputs: &mut Vec<Tensor>) -> Result<()> {
        let x = a.at(0)?;
        let axis = dimension(a.node.int("axis", 0), x.shape.len())?;
        let sizes = dims(&a.at(1)?.int(self.model)?)?;
        if sizes.len() != a.node.outputs.len()
            || sizes.iter().try_fold(0usize, |a, b| a.checked_add(*b)) != Some(x.shape[axis])
        {
            return Err(Error::new("split sizes do not match dimension"));
        }
        let inner = elements(&x.shape[axis + 1..])?;
        let total = x.shape[axis] * inner;
        let is_int = x.kind(self.model) == Kind::I64;
        let mut offset = 0;
        for &dim in sizes.iter() {
            let mut shape = x.shape.clone();
            shape[axis] = dim;
            let width = dim * inner;
            if is_int {
                outputs.push(self.remap(x, shape, |i| (i / width) * total + offset + i % width)?);
            } else {
                let count = elements(&shape)?;
                let src = x.float(self.model)?;
                let mut out = self.scratch.floats_dirty(count);
                if width > 0 {
                    for (r, dst) in out.chunks_exact_mut(width).enumerate() {
                        let start = r * total + offset;
                        dst.copy_from_slice(&src[start..start + width]);
                    }
                }
                outputs.push(Tensor::floats(shape, out));
            }
            offset += width;
        }
        Ok(())
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) unsafe fn transpose_2d_rows_wasm_simd128(
    src: *const f32,
    dst: *mut f32,
    total_dst_rows: usize,
    r_start: usize,
    row_count: usize,
    dst_cols: usize,
) {
    use std::arch::wasm32::*;
    let r_vec = row_count / 4 * 4;
    let c_vec = dst_cols / 4 * 4;
    let mut c0 = 0;
    while c0 < c_vec {
        let c1 = (c0 + 16).min(c_vec);
        let mut r0 = 0;
        while r0 < r_vec {
            let r1 = (r0 + 16).min(r_vec);
            let mut c = c0;
            while c < c1 {
                let mut r = r0;
                while r < r1 {
                    let sr = r_start + r;
                    let s0 = v128_load(src.add(c * total_dst_rows + sr).cast());
                    let s1 = v128_load(src.add((c + 1) * total_dst_rows + sr).cast());
                    let s2 = v128_load(src.add((c + 2) * total_dst_rows + sr).cast());
                    let s3 = v128_load(src.add((c + 3) * total_dst_rows + sr).cast());
                    let t0 = i32x4_shuffle::<0, 4, 1, 5>(s0, s1);
                    let t1 = i32x4_shuffle::<2, 6, 3, 7>(s0, s1);
                    let t2 = i32x4_shuffle::<0, 4, 1, 5>(s2, s3);
                    let t3 = i32x4_shuffle::<2, 6, 3, 7>(s2, s3);
                    v128_store(dst.add(r * dst_cols + c).cast(), i32x4_shuffle::<0, 1, 4, 5>(t0, t2));
                    v128_store(
                        dst.add((r + 1) * dst_cols + c).cast(),
                        i32x4_shuffle::<2, 3, 6, 7>(t0, t2),
                    );
                    v128_store(
                        dst.add((r + 2) * dst_cols + c).cast(),
                        i32x4_shuffle::<0, 1, 4, 5>(t1, t3),
                    );
                    v128_store(
                        dst.add((r + 3) * dst_cols + c).cast(),
                        i32x4_shuffle::<2, 3, 6, 7>(t1, t3),
                    );
                    r += 4;
                }
                c += 4;
            }
            r0 = r1;
        }
        c0 = c1;
    }
    for c in c_vec..dst_cols {
        for r in 0..r_vec {
            *dst.add(r * dst_cols + c) = *src.add(c * total_dst_rows + r_start + r);
        }
    }
    for r in r_vec..row_count {
        for c in 0..dst_cols {
            *dst.add(r * dst_cols + c) = *src.add(c * total_dst_rows + r_start + r);
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(super) unsafe fn transpose_2d_wasm_simd128(
    src: *const f32,
    dst: *mut f32,
    dst_rows: usize,
    dst_cols: usize,
) {
    transpose_2d_rows_wasm_simd128(src, dst, dst_rows, 0, dst_rows, dst_cols);
}

#[cfg(all(
    feature = "wasm-kernel-tests",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
pub(crate) fn verify_wasm_transpose() -> std::result::Result<(), u32> {
    for &(rows, cols) in &[
        (1usize, 1usize),
        (3, 5),
        (4, 4),
        (7, 11),
        (16, 16),
        (19, 37),
        (64, 8),
        (57, 64),
    ] {
        let src: Vec<f32> = (0..cols * rows).map(|i| (i as f32) * 0.25 - 7.5).collect();
        let mut dst = vec![f32::NAN; rows * cols];
        unsafe { transpose_2d_wasm_simd128(src.as_ptr(), dst.as_mut_ptr(), rows, cols) };
        for r in 0..rows {
            for c in 0..cols {
                if dst[r * cols + c].to_bits() != src[c * rows + r].to_bits() {
                    return Err(305);
                }
            }
        }
    }
    Ok(())
}

fn transpose_float(
    pool: &mut super::pool::Pool,
    out: &mut [f32],
    src: &[f32],
    shape: &[usize],
    layout: &[usize],
    steps: &[usize],
) {
    // Tile the common NCL <-> NLC transpose so both source and destination stay local.
    let rank = shape.len();
    let rows = shape[rank - 2];
    let cols = shape[rank - 1];
    if steps[rank - 2] == 1 && steps[rank - 1] == rows {
        let plane = rows * cols;
        let planes = out.len() / plane;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if planes >= 4 {
                pool.chunks(out, plane, out.len().saturating_mul(8), |p, dest| {
                    let origin = project(p * plane, layout, steps);
                    unsafe {
                        transpose_2d_wasm_simd128(
                            src.as_ptr().add(origin),
                            dest.as_mut_ptr(),
                            rows,
                            cols,
                        );
                    }
                });
            } else {
                let row_chunk = (32usize).min(rows).max(1);
                let chunk_elems = row_chunk * cols;
                for p in 0..planes {
                    let origin = project(p * plane, layout, steps);
                    let src_p = &src[origin..origin + plane];
                    let dest_p = &mut out[p * plane..(p + 1) * plane];
                    pool.chunks(dest_p, chunk_elems, plane.saturating_mul(8), |ci, dest_slice| {
                        let r0 = ci * row_chunk;
                        let r_count = dest_slice.len() / cols;
                        unsafe {
                            transpose_2d_rows_wasm_simd128(
                                src_p.as_ptr(),
                                dest_slice.as_mut_ptr(),
                                rows,
                                r0,
                                r_count,
                                cols,
                            );
                        }
                    });
                }
            }
            return;
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            if planes >= 4 {
                pool.chunks(out, plane, out.len().saturating_mul(8), |i, dest| {
                    let origin = project(i * plane, layout, steps);
                    let src_p = &src[origin..origin + plane];
                    for first_column in (0..cols).step_by(16) {
                        let end = (first_column + 16).min(cols);
                        for (row, dest_row) in dest.chunks_exact_mut(cols).enumerate() {
                            for (j, value) in dest_row[first_column..end].iter_mut().enumerate() {
                                *value = src_p[(first_column + j) * rows + row];
                            }
                        }
                    }
                });
            } else {
                let row_chunk = (32usize).min(rows).max(1);
                let chunk_elems = row_chunk * cols;
                for p in 0..planes {
                    let origin = project(p * plane, layout, steps);
                    let src_p = &src[origin..origin + plane];
                    let dest_p = &mut out[p * plane..(p + 1) * plane];
                    pool.chunks(dest_p, chunk_elems, plane.saturating_mul(8), |ci, dest_slice| {
                        let r0 = ci * row_chunk;
                        for first_column in (0..cols).step_by(16) {
                            let end = (first_column + 16).min(cols);
                            for (dr, dest_row) in dest_slice.chunks_exact_mut(cols).enumerate() {
                                let row = r0 + dr;
                                for (j, value) in dest_row[first_column..end].iter_mut().enumerate() {
                                    *value = src_p[(first_column + j) * rows + row];
                                }
                            }
                        }
                    });
                }
            }
            return;
        }
    }
    let step = steps[rank - 1];
    let mut width = cols;
    for axis in (0..rank - 1).rev() {
        if shape[axis] == 1 {
            continue;
        }
        if steps[axis] != width * step {
            break;
        }
        width *= shape[axis];
    }
    let rows_per_chunk = (4096 / width).max(1);
    let chunk_size = rows_per_chunk * width;
    pool.chunks(out, chunk_size, out.len().saturating_mul(8), |chunk_idx, chunk| {
        let base_row = chunk_idx * rows_per_chunk;
        for (local_row, dst) in chunk.chunks_exact_mut(width).enumerate() {
            let start = project((base_row + local_row) * width, layout, steps);
            if step == 1 {
                dst.copy_from_slice(&src[start..start + width]);
            } else {
                for (i, value) in dst.iter_mut().enumerate() {
                    *value = src[start + i * step];
                }
            }
        }
    });
}
