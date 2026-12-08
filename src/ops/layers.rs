use super::shape::{broadcast, broadcast_rows, strides, View};
use super::{activation, metadata::Small, Shape};
use super::{Args, Runtime, Tensor};
use crate::format::{dimension, elements, Kind, Op::*};
use crate::{Error, Result};

fn scalar<T: Copy>(values: &[T]) -> Result<T> {
    if let [value] = values {
        Ok(*value)
    } else {
        Err(Error::new("expected a scalar tensor"))
    }
}

fn binary_floats(
    pool: &mut super::pool::Pool,
    out: &mut [f32],
    x: (&[f32], &View),
    y: (&[f32], &View),
    shape: &[usize],
    layout: &[usize],
    apply: impl Fn(f32, f32) -> f32 + Sync,
) {
    if out.is_empty() {
        return;
    }
    let (width, [move_x, move_y]) = broadcast_rows(shape, [x.1, y.1]);
    let rows_per_chunk = (4096 / width).max(1);
    let chunk_size = rows_per_chunk * width;
    pool.chunks(out, chunk_size, out.len().saturating_mul(8), |chunk_idx, chunk| {
        let base_row = chunk_idx * rows_per_chunk;
        for (local_row, dst) in chunk.chunks_exact_mut(width).enumerate() {
            let offset = (base_row + local_row) * width;
            let bx = x.1.index(offset, layout);
            let by = y.1.index(offset, layout);
            match (move_x, move_y) {
                (true, true) => {
                    for ((o, &x), &y) in dst
                        .iter_mut()
                        .zip(&x.0[bx..bx + width])
                        .zip(&y.0[by..by + width])
                    {
                        *o = apply(x, y);
                    }
                }
                (true, false) => {
                    let scalar = y.0[by];
                    for (o, &x) in dst.iter_mut().zip(&x.0[bx..bx + width]) {
                        *o = apply(x, scalar);
                    }
                }
                (false, true) => {
                    let scalar = x.0[bx];
                    for (o, &y) in dst.iter_mut().zip(&y.0[by..by + width]) {
                        *o = apply(scalar, y);
                    }
                }
                (false, false) => dst.fill(apply(x.0[bx], y.0[by])),
            }
        }
    });
}

impl Runtime<'_> {
    pub(super) fn exec(&mut self, a: &Args<'_>) -> Result<Tensor> {
        match a.node.op {
            Add | Div | Equal | Mul | PRelu | Pow | Sub => self.binary(a),
            BatchNormalization => self.batch_norm(a),
            Cast => self.cast(a),
            Clip => self.clip(a),
            Concat | ConstantOfShape | Expand | Gather | Pad | Reshape | Shape | Slice
            | Squeeze | Tile | Transpose | Unsqueeze => self.shape_op(a),
            Conv => self.conv(a),
            Gelu => {
                let x = a.at(0)?;
                let input = x.float(self.model)?;
                let mut out = self.scratch.floats_dirty(input.len());
                let dot = self.kernels.dot;
                const ROW: usize = 4096;
                self.kernels
                    .pool
                    .chunks(&mut out, ROW, input.len().saturating_mul(8), |i, dst| {
                        activation::gelu(dot, &input[i * ROW..i * ROW + dst.len()], dst);
                    });
                Ok(Tensor::floats(x.shape.clone(), out))
            }
            Cos | Erf | Exp | Reciprocal | Relu | Sin | Softplus | Tanh => {
                let x = a.at(0)?;
                let input = x.float(self.model)?;
                let f: fn(f32) -> f32 = match a.node.op {
                    Cos => f32::cos,
                    Erf => activation::erf,
                    Exp => f32::exp,
                    Reciprocal => f32::recip,
                    Relu => |x| x.max(0.0),
                    Sin => f32::sin,
                    Softplus => |x| x.max(0.0) + (-x.abs()).exp().ln_1p(),
                    Tanh => f32::tanh,
                    _ => unreachable!(),
                };
                let mut out = self.scratch.floats_dirty(input.len());
                for (y, &v) in out.iter_mut().zip(input.iter()) {
                    *y = f(v);
                }
                Ok(Tensor::floats(x.shape.clone(), out))
            }
            Gemm => Err(Error::new("the Supertonic Gemm weights must be packed")),
            LayerNormalization | ChannelNorm => self.layer_norm(a),
            MatMul => self.matmul(a),
            ReduceSum => self.reduce_sum(a),
            Softmax => self.softmax(a),
            Where => self.where_select(a),
            PackedMatMul | PackedGemm => self.packed_matmul(a),
            Split => unreachable!(),
        }
    }

    fn binary(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        let y = a.at(1)?;
        let shape = broadcast(&[&x.shape, &y.shape])?;
        let count = elements(&shape)?;
        let layout = strides(&shape);
        let vx = View::new(&x.shape, &shape);
        let vy = View::new(&y.shape, &shape);
        if x.kind(self.model) == Kind::I64 {
            let x = x.int(self.model)?;
            let y = y.int(self.model)?;
            let f: fn(i64, i64) -> i64 = match a.node.op {
                Add => i64::wrapping_add,
                Div => |x, y| x.checked_div(y).unwrap_or(0),
                Equal => |x, y| i64::from(x == y),
                Mul => i64::wrapping_mul,
                Pow => |x, y| x.wrapping_pow(y as u32),
                Sub => i64::wrapping_sub,
                _ => return Err(Error::new("unsupported integer operation")),
            };
            let values = (0..count).map(|i| f(x[vx.index(i, &layout)], y[vy.index(i, &layout)]));
            return Ok(self.scratch.int_tensor(shape, count, values));
        }
        let a_values = x.float(self.model)?;
        let b_values = y.float(self.model)?;
        if a.node.op == Mul {
            let all_ones = |v: &[f32]| v.len() <= 1024 && v.iter().all(|&x| x == 1.0);
            if shape == x.shape && all_ones(&b_values) {
                return Ok(x.clone());
            }
            if shape == y.shape && all_ones(&a_values) {
                return Ok(y.clone());
            }
        }
        let (x, y) = (a_values, b_values);
        if a.node.op == Equal {
            let values =
                (0..count).map(|i| i64::from(x[vx.index(i, &layout)] == y[vy.index(i, &layout)]));
            return Ok(self.scratch.int_tensor(shape, count, values));
        }
        let mut out = self.scratch.floats_dirty(count);
        let x = (x.as_ref(), &vx);
        let y = (y.as_ref(), &vy);
        let pool = &mut self.kernels.pool;
        match a.node.op {
            Add => binary_floats(pool, &mut out, x, y, &shape, &layout, |x, y| x + y),
            Div => {
                let inv = if let [denominator] = y.0 { denominator.recip() } else { f32::NAN };
                if inv.is_normal() {
                    binary_floats(pool, &mut out, x, y, &shape, &layout, move |x, _| x * inv);
                } else {
                    binary_floats(pool, &mut out, x, y, &shape, &layout, |x, y| x / y);
                }
            }
            Mul => binary_floats(pool, &mut out, x, y, &shape, &layout, |x, y| x * y),
            PRelu => binary_floats(pool, &mut out, x, y, &shape, &layout, |x, slope| {
                if x < 0.0 {
                    x * slope
                } else {
                    x
                }
            }),
            Pow => binary_floats(pool, &mut out, x, y, &shape, &layout, f32::powf),
            Sub => binary_floats(pool, &mut out, x, y, &shape, &layout, |x, y| x - y),
            _ => unreachable!(),
        }
        Ok(Tensor::floats(shape, out))
    }

    fn cast(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        let is_int = x.kind(self.model) == Kind::I64;
        let shape = x.shape.clone();
        match (a.node.int("to", 0), is_int) {
            (1, false) | (7, true) => Ok(x.clone()),
            (1, true) => {
                let source = x.int(self.model)?;
                let mut out = self.scratch.floats_dirty(source.len());
                for (value, &v) in out.iter_mut().zip(source.iter()) {
                    *value = v as f32;
                }
                Ok(Tensor::floats(shape, out))
            }
            (7, false) => {
                let data = x.float(self.model)?;
                Ok(self
                    .scratch
                    .int_tensor(shape, data.len(), data.iter().map(|&v| v as i64)))
            }
            (9, true) => {
                let data = x.int(self.model)?;
                Ok(self.scratch.int_tensor(
                    shape,
                    data.len(),
                    data.iter().map(|&v| i64::from(v != 0)),
                ))
            }
            (9, false) => {
                let data = x.float(self.model)?;
                Ok(self.scratch.int_tensor(
                    shape,
                    data.len(),
                    data.iter().map(|&v| i64::from(v != 0.0)),
                ))
            }
            _ => Err(Error::new("unsupported cast target")),
        }
    }

    fn clip(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        if x.kind(self.model) == Kind::I64 {
            let bound = |i, default| match a.get(i) {
                Some(t) => scalar(&t.int(self.model)?),
                None => Ok(default),
            };
            let lo = bound(1, i64::MIN)?;
            let hi = bound(2, i64::MAX)?;
            let data = x.int(self.model)?;
            return Ok(self.scratch.int_tensor(
                x.shape.clone(),
                data.len(),
                data.iter().map(|&v| v.max(lo).min(hi)),
            ));
        }
        let bound = |i, default| match a.get(i) {
            Some(t) => scalar(&t.float(self.model)?),
            None => Ok(default),
        };
        let lo = bound(1, f32::NEG_INFINITY)?;
        let hi = bound(2, f32::INFINITY)?;
        let values = x.float(self.model)?;
        let mut out = self.scratch.floats_dirty(values.len());
        for (o, &v) in out.iter_mut().zip(values.iter()) {
            *o = v.max(lo).min(hi);
        }
        Ok(Tensor::floats(x.shape.clone(), out))
    }

    fn where_select(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let test = a.at(0)?;
        let yes = a.at(1)?;
        let no = a.at(2)?;
        let shape = broadcast(&[&test.shape, &yes.shape, &no.shape])?;
        let count = elements(&shape)?;
        let layout = strides(&shape);
        let cond = test.int(self.model)?;
        let test = View::new(&test.shape, &shape);
        let yi = View::new(&yes.shape, &shape);
        let ni = View::new(&no.shape, &shape);
        let choose = |i| cond[test.index(i, &layout)] != 0;
        if yes.kind(self.model) == Kind::I64 {
            let yes = yes.int(self.model)?;
            let no = no.int(self.model)?;
            return Ok(self.scratch.int_tensor(
                shape,
                count,
                (0..count).map(|i| {
                    if choose(i) {
                        yes[yi.index(i, &layout)]
                    } else {
                        no[ni.index(i, &layout)]
                    }
                }),
            ));
        }
        let yes = yes.float(self.model)?;
        let no = no.float(self.model)?;
        let mut out = self.scratch.floats_dirty(count);
        if out.is_empty() {
            return Ok(Tensor::floats(shape, out));
        }
        let (width, steps) = broadcast_rows(&shape, [&test, &yi, &ni]);
        let [cstep, ystep, nstep] = steps.map(usize::from);
        let cond_s = cond.as_ref();
        let yes_s = yes.as_ref();
        let no_s = no.as_ref();
        let rows_per_chunk = (4096 / width).max(1);
        let chunk_size = rows_per_chunk * width;
        self.kernels
            .pool
            .chunks(&mut out, chunk_size, count.saturating_mul(8), |chunk_idx, chunk| {
                let base_row = chunk_idx * rows_per_chunk;
                for (local_row, dst) in chunk.chunks_exact_mut(width).enumerate() {
                    let first = (base_row + local_row) * width;
                    let c = test.index(first, &layout);
                    let y = yi.index(first, &layout);
                    let n = ni.index(first, &layout);
                    match (cstep, ystep, nstep) {
                        (1, 1, 0) => {
                            let nval = no_s[n];
                            for ((d, &cv), &yv) in dst.iter_mut().zip(&cond_s[c..c + width]).zip(&yes_s[y..y + width]) {
                                *d = if cv != 0 { yv } else { nval };
                            }
                        }
                        (1, 0, 1) => {
                            let yval = yes_s[y];
                            for ((d, &cv), &nv) in dst.iter_mut().zip(&cond_s[c..c + width]).zip(&no_s[n..n + width]) {
                                *d = if cv != 0 { yval } else { nv };
                            }
                        }
                        (1, 1, 1) => {
                            for (((d, &cv), &yv), &nv) in dst
                                .iter_mut()
                                .zip(&cond_s[c..c + width])
                                .zip(&yes_s[y..y + width])
                                .zip(&no_s[n..n + width])
                            {
                                *d = if cv != 0 { yv } else { nv };
                            }
                        }
                        (0, 1, 1) => {
                            if cond_s[c] != 0 {
                                dst.copy_from_slice(&yes_s[y..y + width]);
                            } else {
                                dst.copy_from_slice(&no_s[n..n + width]);
                            }
                        }
                        (0, 1, 0) => {
                            if cond_s[c] != 0 {
                                dst.copy_from_slice(&yes_s[y..y + width]);
                            } else {
                                dst.fill(no_s[n]);
                            }
                        }
                        (0, 0, 1) => {
                            if cond_s[c] != 0 {
                                dst.fill(yes_s[y]);
                            } else {
                                dst.copy_from_slice(&no_s[n..n + width]);
                            }
                        }
                        _ => {
                            for (i, dst) in dst.iter_mut().enumerate() {
                                *dst = if cond_s[c + i * cstep] != 0 {
                                    yes_s[y + i * ystep]
                                } else {
                                    no_s[n + i * nstep]
                                };
                            }
                        }
                    }
                }
            });
        Ok(Tensor::floats(shape, out))
    }

    fn packed_matmul(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        let weight = a.at(1)?;
        let (kind, bytes) = weight.storage(self.model)?;
        let [cols, width] = weight.shape.as_slice() else {
            return Err(Error::new("packed MatMul weights must be a matrix"));
        };
        let (cols, width) = (*cols, *width);
        if kind == Kind::I64 || x.shape.last() != Some(&width) || width == 0 || cols == 0 {
            return Err(Error::new("packed MatMul dimensions do not match"));
        }
        let mut shape = x.shape.clone();
        *shape.last_mut().unwrap() = cols;
        let len = elements(&shape)?;
        let src = x.float(self.model)?;
        let bias = a.get(2).map(|b| b.float(self.model)).transpose()?;
        if bias
            .as_ref()
            .is_some_and(|b| b.len() != cols && b.len() != 1)
        {
            return Err(Error::new("packed Gemm bias does not match"));
        }
        let alpha = a.node.float("alpha", 1.0);
        let beta = a.node.float("beta", 1.0);
        let mut out = self.scratch.floats_dirty(len);
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        if a.node.op == PackedMatMul
            && bias.is_none()
            && alpha == 1.0
            && super::conv::tiled_matmul(self, &src, width, cols, (kind, bytes), &mut out)
        {
            return Ok(Tensor::floats(shape, out));
        }
        let bw = kind.row_bytes(width);
        let grain = if cols % 32 == 0 { 32 } else { cols };
        let dot = self.kernels.dot;
        self.kernels
            .pool
            .chunks(&mut out, grain, len.saturating_mul(width), |i, out| {
                let offset = i * grain;
                let row = offset / cols;
                let col = offset % cols;
                for (k, dst) in out.iter_mut().enumerate() {
                    let c = col + k;
                    let value = dot.packed(
                        &src[row * width..(row + 1) * width],
                        &bytes[c * bw..(c + 1) * bw],
                        kind,
                    );
                    *dst = alpha * value + bias.as_ref().map_or(0.0, |b| beta * b[c % b.len()]);
                }
            });
        Ok(Tensor::floats(shape, out))
    }

    fn matmul(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        let y = a.at(1)?;
        let xr = x.shape.len();
        let yr = y.shape.len();
        if xr < 2 || yr < 2 {
            return Err(Error::new("dynamic MatMul requires matrix operands"));
        }
        let [m, k] = [x.shape[xr - 2], x.shape[xr - 1]];
        let n = y.shape[yr - 1];
        if y.shape[yr - 2] != k {
            return Err(Error::new("dynamic MatMul dimensions do not match"));
        }
        let xshape = &x.shape[..xr - 2];
        let yshape = &y.shape[..yr - 2];
        let batch = broadcast(&[xshape, yshape])?;
        let layout = strides(&batch);
        let vx = View::new(xshape, &batch);
        let vy = View::new(yshape, &batch);
        let mut shape = batch;
        shape.extend([m, n]);
        let len = elements(&shape)?;
        let mut out = self.scratch.floats_dirty(len);
        if len == 0 || k == 0 {
            out.fill(0.0);
            return Ok(Tensor::floats(shape, out));
        }
        let x = x.float(self.model)?;
        let y = y.float(self.model)?;
        #[cfg(target_arch = "x86_64")]
        if self.kernels.dot.supports_avx2() {
            let x_s = x.as_ref();
            let y_s = y.as_ref();
            let batches = len / (m * n);
            let plane = m * n;
            let work = len.saturating_mul(k).saturating_mul(2);
            if batches >= 4 {
                self.kernels.pool.chunks(&mut out, plane, work, |batch, dst| {
                    let x_off = vx.index(batch, &layout) * m * k;
                    let y_off = vy.index(batch, &layout) * k * n;
                    unsafe {
                        super::conv::gemm_f32_avx2(
                            x_s.as_ptr().add(x_off),
                            y_s.as_ptr().add(y_off),
                            dst.as_mut_ptr(),
                            m,
                            k,
                            n,
                        );
                    }
                });
            } else {
                let row_chunk = (16usize).min(m).max(1);
                for batch in 0..batches {
                    let x_off = vx.index(batch, &layout) * m * k;
                    let y_off = vy.index(batch, &layout) * k * n;
                    let dst_b = &mut out[batch * plane..(batch + 1) * plane];
                    self.kernels.pool.chunks(dst_b, row_chunk * n, plane.saturating_mul(k).saturating_mul(2), |ci, dst| {
                        let r0 = ci * row_chunk;
                        let rows = dst.len() / n;
                        unsafe {
                            super::conv::gemm_f32_avx2(
                                x_s.as_ptr().add(x_off + r0 * k),
                                y_s.as_ptr().add(y_off),
                                dst.as_mut_ptr(),
                                rows,
                                k,
                                n,
                            );
                        }
                    });
                }
            }
            return Ok(Tensor::floats(shape, out));
        }
        let mut rhs = self.scratch.floats_dirty(y.len());
        for (src, dst) in y.chunks_exact(k * n).zip(rhs.chunks_exact_mut(k * n)) {
            for (i, row) in src.chunks_exact(n).enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    dst[j * k + i] = value;
                }
            }
        }
        let dot = self.kernels.dot;
        let weights: &[f32] = &rhs;
        self.kernels
            .pool
            .chunks(&mut out, n, len.saturating_mul(k), |i, dst| {
                let batch = i / m;
                let x_offset = (vx.index(batch, &layout) * m + i % m) * k;
                let lhs = &x[x_offset..x_offset + k];
                let y_offset = vy.index(batch, &layout) * k * n;
                let rhs = &weights[y_offset..y_offset + k * n];
                for (value, w) in dst.iter_mut().zip(rhs.chunks_exact(k)) {
                    *value = dot.floats(lhs, w);
                }
            });
        self.scratch.recycle_floats(rhs);
        Ok(Tensor::floats(shape, out))
    }

    fn conv(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        let w = a.at(1)?;
        let (kind, bytes) = w.storage(self.model)?;
        let [b, c, len] = x.shape.as_slice() else {
            return Err(Error::new("Conv expects NCL input"));
        };
        let (b, c, len) = (*b, *c, *len);
        let [n, channels, kernel] = w.shape.as_slice() else {
            return Err(Error::new("Conv expects (out, in/group, kernel) weights"));
        };
        let (n, channels, kernel) = (*n, *channels, *kernel);
        let params = || {
            let group = usize::try_from(a.node.int("group", 1)).ok()?;
            let [stride] = *a.node.ints("strides", &[1]) else {
                return None;
            };
            let [dilation] = *a.node.ints("dilations", &[1]) else {
                return None;
            };
            let [lpad, rpad] = *a.node.ints("pads", &[0, 0]) else {
                return None;
            };
            let [stride, dilation, lpad, rpad] = [
                usize::try_from(stride).ok()?,
                usize::try_from(dilation).ok()?,
                usize::try_from(lpad).ok()?,
                usize::try_from(rpad).ok()?,
            ];
            Some((group, stride, dilation, lpad, rpad))
        };
        let (group, stride, dilation, lpad, rpad) =
            params().ok_or_else(|| Error::new("unsupported Conv attributes"))?;
        if kind == Kind::I64
            || group == 0
            || channels == 0
            || group.checked_mul(channels) != Some(c)
            || n % group != 0
            || kernel == 0
            || stride == 0
            || dilation == 0
            || [stride, dilation, lpad, rpad]
                .iter()
                .any(|&v| v > 1_000_000)
        {
            return Err(Error::new("invalid Conv geometry"));
        }
        let span = dilation.saturating_mul(kernel - 1).saturating_add(1);
        let total = len + lpad + rpad;
        let frames = if total >= span {
            (total - span) / stride + 1
        } else {
            0
        };
        let shape = Shape::from([b, n, frames]);
        let count = elements(&shape)?;
        let mut out = self.scratch.floats_dirty(count);
        if count == 0 {
            return Ok(Tensor::floats(shape, out));
        }
        let src = x.float(self.model)?;
        let bias = a.get(2).map(|b| b.float(self.model)).transpose()?;
        if bias.as_ref().is_some_and(|b| b.len() != n) {
            return Err(Error::new("Conv bias does not match output channels"));
        }
        let bias_at = |ch| bias.as_ref().map_or(0.0, |v| v[ch]);
        let width = channels * kernel;
        let bw = kind.row_bytes(width);
        let outputs_per_group = n / group;
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        if group == 1 {
            let geometry = super::conv::Geometry {
                batches: b,
                channels,
                source_len: len,
                outputs: n,
                frames,
                kernel,
                stride,
                dilation,
                left_pad: lpad,
            };
            if self.integer_graph
                && kind == Kind::Q4
                && kernel == 1
                && stride == 1
                && lpad == 0
                && rpad == 0
                && (a.node.name.ends_with("/pwconv1/Conv")
                    || a.node.name.ends_with("/pwconv2/Conv"))
                && super::integer::pointwise(
                    self,
                    &geometry,
                    &src,
                    bytes,
                    bias.as_deref(),
                    &mut out,
                )
            {
                return Ok(Tensor::floats(shape, out));
            }
            if super::conv::tiled(
                self,
                geometry,
                &src,
                (kind, bytes),
                bias.as_deref(),
                &mut out,
            ) {
                return Ok(Tensor::floats(shape, out));
            }
        }
        if channels == 1 && kind == Kind::F32 {
            let src_s = src.as_ref();
            let bias_s = bias.as_deref();
            self.kernels.pool.chunks(
                &mut out,
                frames,
                count.saturating_mul(kernel * 8),
                |i, row| {
                    let ch = i % n;
                    let batch = i / n;
                    let input = &src_s[(batch * c + ch / outputs_per_group) * len..][..len];
                    let w = &bytes[ch * bw..(ch + 1) * bw];
                    row.fill(bias_s.map_or(0.0, |v| v[ch]));
                    for (k, &coefficient) in w.as_chunks::<4>().0.iter().enumerate() {
                        let coefficient = f32::from_le_bytes(coefficient);
                        let start = k * dilation;
                        if stride == 1 {
                            let skip = lpad.saturating_sub(start).min(frames);
                            let offset = start.saturating_sub(lpad).min(input.len());
                            let count = (frames - skip).min(input.len() - offset);
                            for (sample, &x) in row[skip..skip + count]
                                .iter_mut()
                                .zip(&input[offset..offset + count])
                            {
                                *sample += x * coefficient;
                            }
                        } else {
                            for (t, sample) in row.iter_mut().enumerate() {
                                let pos = (t * stride + start).wrapping_sub(lpad);
                                if let Some(&x) = input.get(pos) {
                                    *sample += x * coefficient;
                                }
                            }
                        }
                    }
                },
            );
        } else {
            let patch_len = elements(&[b, group, frames, width])?;
            let mut patches = self.scratch.floats_dirty(patch_len);
            for (i, patch) in patches.chunks_exact_mut(width).enumerate() {
                let t = i % frames;
                let input = &src[(i / frames) * channels * len..][..channels * len];
                if len == 0 {
                    patch.fill(0.0);
                } else if kernel == 1 && lpad == 0 && rpad == 0 {
                    for (dst, inp) in patch.iter_mut().zip(input.chunks_exact(len)) {
                        *dst = inp[t * stride];
                    }
                } else {
                    for (dst, inp) in patch.chunks_exact_mut(kernel).zip(input.chunks_exact(len)) {
                        for (k, dst) in dst.iter_mut().enumerate() {
                            let pos = (t * stride + k * dilation).wrapping_sub(lpad);
                            *dst = inp.get(pos).copied().unwrap_or(0.0);
                        }
                    }
                }
            }
            let dot = self.kernels.dot;
            let activations: &[f32] = &patches;
            self.kernels
                .pool
                .chunks(&mut out, frames, count.saturating_mul(width), |i, row| {
                    let ch = i % n;
                    let batch = i / n;
                    let offset = (batch * group + ch / outputs_per_group) * frames * width;
                    let patches = &activations[offset..offset + frames * width];
                    let w = &bytes[ch * bw..(ch + 1) * bw];
                    let bias = bias_at(ch);
                    dot.packed_rows(row, patches, width, w, kind, bias);
                });
            self.scratch.recycle_floats(patches);
        }
        Ok(Tensor::floats(shape, out))
    }

    fn layer_norm(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        let frames = if a.node.op == ChannelNorm {
            let [_, _, frames] = x.shape.as_slice() else {
                return Err(Error::new("channel LayerNormalization expects NCL"));
            };
            Some(*frames)
        } else {
            None
        };
        let width = if frames.is_some() {
            x.shape[1]
        } else {
            let axis = dimension(a.node.int("axis", -1), x.shape.len())?;
            elements(&x.shape[axis..])?
        };
        let values = x.float(self.model)?;
        let scale = a.at(1)?.float(self.model)?;
        let bias = a.get(2).map(|b| b.float(self.model)).transpose()?;
        if width == 0 || scale.len() != width || bias.as_ref().is_some_and(|v| v.len() != width) {
            return Err(Error::new("LayerNormalization weights do not match input"));
        }
        let eps = a.node.float("epsilon", 1e-5);
        let mut out = self.scratch.floats_dirty(values.len());
        if let Some(frames) = frames {
            #[cfg(target_arch = "x86_64")]
            activation::channel_norm_parallel(
                &mut self.kernels.pool,
                self.kernels.dot,
                &values,
                &mut out,
                frames,
                &scale,
                bias.as_deref(),
                eps,
            );
            #[cfg(not(target_arch = "x86_64"))]
            activation::channel_norm(
                self.kernels.dot,
                &values,
                &mut out,
                frames,
                &scale,
                bias.as_deref(),
                eps,
            );
        } else {
            activation::layer_norm(
                self.kernels.dot,
                &values,
                &mut out,
                &scale,
                bias.as_deref(),
                eps,
            );
        }
        Ok(Tensor::floats(x.shape.clone(), out))
    }

    fn batch_norm(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        let values = x.float(self.model)?;
        let channels = *x
            .shape
            .get(1)
            .ok_or_else(|| Error::new("invalid BatchNormalization input"))?;
        let plane = elements(&x.shape[2..])?;
        let scale = a.at(1)?.float(self.model)?;
        let bias = a.at(2)?.float(self.model)?;
        let mean = a.at(3)?.float(self.model)?;
        let var = a.at(4)?.float(self.model)?;
        if [scale.len(), bias.len(), mean.len(), var.len()]
            .iter()
            .any(|&n| n != channels)
            || plane == 0
        {
            return Err(Error::new("BatchNormalization weights do not match input"));
        }
        let mut out = self.scratch.floats_dirty(values.len());
        let eps = a.node.float("epsilon", 1e-5);
        for (i, (dst, src)) in out
            .chunks_exact_mut(plane)
            .zip(values.chunks_exact(plane))
            .enumerate()
        {
            let c = i % channels;
            let gain = scale[c] / (var[c] + eps).sqrt();
            for (dst, &x) in dst.iter_mut().zip(src) {
                *dst = (x - mean[c]) * gain + bias[c];
            }
        }
        Ok(Tensor::floats(x.shape.clone(), out))
    }

    fn softmax(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        let axis = dimension(a.node.int("axis", -1), x.shape.len())?;
        let width = x.shape[axis];
        let inner = elements(&x.shape[axis + 1..])?;
        let values = x.float(self.model)?;
        let mut out = self.scratch.floats_dirty(values.len());
        if out.is_empty() {
            return Ok(Tensor::floats(x.shape.clone(), out));
        }
        if inner == 1 {
            let dot = self.kernels.dot;
            let src_s = values.as_ref();
            let rows_per_chunk = (4096 / width).max(1);
            let chunk_size = rows_per_chunk * width;
            self.kernels
                .pool
                .chunks(&mut out, chunk_size, values.len().saturating_mul(16), |chunk_idx, dst| {
                    let start = chunk_idx * chunk_size;
                    activation::softmax_rows(dot, &src_s[start..start + dst.len()], dst, width);
                });
            return Ok(Tensor::floats(x.shape.clone(), out));
        }
        for (dst, src) in out
            .chunks_exact_mut(width * inner)
            .zip(values.chunks_exact(width * inner))
        {
            for pos in 0..inner {
                let src = || src[pos..].iter().step_by(inner).copied();
                let max = src().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0.0;
                for (dst, x) in dst[pos..].iter_mut().step_by(inner).zip(src()) {
                    *dst = (x - max).exp();
                    total += *dst;
                }
                let inverse = total.recip();
                for dst in dst[pos..].iter_mut().step_by(inner) {
                    *dst *= inverse;
                }
            }
        }
        Ok(Tensor::floats(x.shape.clone(), out))
    }

    fn reduce_sum(&mut self, a: &Args<'_>) -> Result<Tensor> {
        let x = a.at(0)?;
        let rank = x.shape.len();
        let axes = a.get(1).map(|t| t.int(self.model)).transpose()?;
        let axes = axes.as_deref().unwrap_or(&[]);
        let mut reduce = Small::repeated(false, rank);
        if axes.is_empty() {
            if a.node.int("noop_with_empty_axes", 0) == 1 {
                return Ok(x.clone());
            }
            reduce.fill(true);
        }
        for &axis in axes {
            reduce[dimension(axis, rank)?] = true;
        }
        let keep = a.node.int("keepdims", 1) != 0;
        let kept_shape: Shape = (0..rank)
            .map(|i| if reduce[i] { 1 } else { x.shape[i] })
            .collect();
        let values = x.float(self.model)?;
        let view = View::new(&kept_shape, &x.shape);
        let layout = strides(&x.shape);
        let mut out = self.scratch.floats(elements(&kept_shape)?);
        for (i, &value) in values.iter().enumerate() {
            out[view.index(i, &layout)] += value;
        }
        let shape = if keep {
            kept_shape
        } else {
            kept_shape
                .iter()
                .copied()
                .zip(reduce.iter().copied())
                .filter_map(|(d, r)| (!r).then_some(d))
                .collect()
        };
        Ok(Tensor::floats(shape, out))
    }
}
