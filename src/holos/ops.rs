//! Core channels-last (`[T, C]`) compute kernels for HolosTTS built on top of
//! P-Run's shared SIMD `Dot` and multi-threaded `Pool` primitives.

use crate::format::Kind;
use crate::ops::dot::Kernels;
use crate::prk::PrkPackage;
use crate::{Error, Result};

/// Compact descriptor pointing to a weight tensor stored in a `PrkPackage`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WeightRef {
    pub(crate) id: usize,
    pub(crate) rows: usize,
    pub(crate) logical_width: usize,
    pub(crate) stored_width: usize,
    pub(crate) kind: Kind,
    pub(crate) row_bytes: usize,
}

impl WeightRef {
    pub(crate) fn load(pkg: &PrkPackage, name: &str, expected_rows: usize, expected_width: usize) -> Result<Self> {
        let id = pkg.tensor_id(name)?;
        let t = &pkg.tensors[id];
        let logical_width: usize = if t.shape.len() <= 1 {
            t.shape[0]
        } else {
            t.shape[1..].iter().product()
        };
        if t.stored_rows != expected_rows || logical_width != expected_width {
            return Err(Error::new(format!(
                "tensor {name} shape {:?} (rows={}, width={logical_width}), expected ({expected_rows}, {expected_width})",
                t.shape, t.stored_rows
            )));
        }
        Ok(Self {
            id,
            rows: t.stored_rows,
            logical_width,
            stored_width: t.stored_width,
            kind: t.kind,
            row_bytes: t.kind.row_bytes(t.stored_width),
        })
    }
}

/// Linear projection: `x [T, in_c]` -> `out [T, out_c]`.
/// Weight is stored as `[out_c, in_c]` (with optional zero-padding to `stored_width`).
pub(crate) fn linear(
    pkg: &PrkPackage,
    kernels: &mut Kernels,
    w: WeightRef,
    bias: Option<&[f32]>,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
) {
    let in_c = w.logical_width;
    let out_c = w.rows;
    debug_assert_eq!(x.len(), t_len * in_c);
    debug_assert_eq!(out.len(), t_len * out_c);
    if kernels.holos_integer
        && super::integer::conv1d_tiled_integer(
            pkg, kernels, w, bias, x, t_len, in_c, 1, 1, 0, 1, t_len, out,
        )
    {
        return;
    }
    if super::simd::conv1d_tiled_float(pkg, kernels, w, bias, x, t_len, in_c, 1, 1, 0, 1, t_len, out) {
        return;
    }
    let payload = pkg.payload(w.id);
    let dot = kernels.dot;
    let padded = w.stored_width;
    let row_bytes = w.row_bytes;
    let kind = w.kind;
    let work = t_len.saturating_mul(out_c).saturating_mul(in_c);

    if padded == in_c {
        kernels.pool.chunks(out, out_c, work, |t, dst| {
            let src = &x[t * in_c..(t + 1) * in_c];
            for o in 0..out_c {
                let row = &payload[o * row_bytes..(o + 1) * row_bytes];
                let mut acc = dot.packed(src, row, kind);
                if let Some(b) = bias {
                    acc += b[o];
                }
                dst[o] = acc;
            }
        });
    } else {
        kernels.pool.chunks(out, out_c, work, |t, dst| {
            let mut pad_buf = vec![0.0f32; padded];
            pad_buf[..in_c].copy_from_slice(&x[t * in_c..(t + 1) * in_c]);
            for o in 0..out_c {
                let row = &payload[o * row_bytes..(o + 1) * row_bytes];
                let mut acc = dot.packed(&pad_buf, row, kind);
                if let Some(b) = bias {
                    acc += b[o];
                }
                dst[o] = acc;
            }
        });
    }
}

/// Linear projection for a single vector (`T = 1`, e.g. style conditioning).
pub(crate) fn linear_vec(
    pkg: &PrkPackage,
    kernels: &Kernels,
    w: WeightRef,
    bias: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
) {
    let in_c = w.logical_width;
    let out_c = w.rows;
    let payload = pkg.payload(w.id);
    let dot = kernels.dot;
    let row_bytes = w.row_bytes;
    let kind = w.kind;
    if w.stored_width == in_c {
        for o in 0..out_c {
            let row = &payload[o * row_bytes..(o + 1) * row_bytes];
            let mut acc = dot.packed(x, row, kind);
            if let Some(b) = bias {
                acc += b[o];
            }
            out[o] = acc;
        }
    } else {
        let mut pad_buf = vec![0.0f32; w.stored_width];
        pad_buf[..in_c].copy_from_slice(x);
        for o in 0..out_c {
            let row = &payload[o * row_bytes..(o + 1) * row_bytes];
            let mut acc = dot.packed(&pad_buf, row, kind);
            if let Some(b) = bias {
                acc += b[o];
            }
            out[o] = acc;
        }
    }
}

/// Dense 1D convolution (`groups = 1`), channels-last `[T, in_c]` -> `[T_out, out_c]`.
/// Weight is stored in MLX layout `[out_c, k, in_c]` (flattened row width = `k * in_c`).
/// Uses per-frame streaming im2col on thread-local stack/scratch memory (O(1) RAM).
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d(
    pkg: &PrkPackage,
    kernels: &mut Kernels,
    w: WeightRef,
    bias: Option<&[f32]>,
    x: &[f32],
    t_in: usize,
    in_c: usize,
    k: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    out: &mut [f32],
) {
    let out_c = w.rows;
    let eff_k = (k - 1) * dilation + 1;
    let t_out = (t_in + 2 * padding - eff_k) / stride + 1;
    debug_assert_eq!(x.len(), t_in * in_c);
    debug_assert_eq!(out.len(), t_out * out_c);
    debug_assert_eq!(w.logical_width, k * in_c);

    if k == 1 && stride == 1 && padding == 0 {
        linear(pkg, kernels, w, bias, x, t_in, out);
        return;
    }
    if kernels.holos_integer
        && super::integer::conv1d_tiled_integer(
            pkg, kernels, w, bias, x, t_in, in_c, k, stride, padding, dilation, t_out, out,
        )
    {
        return;
    }
    if super::simd::conv1d_tiled_float(
        pkg, kernels, w, bias, x, t_in, in_c, k, stride, padding, dilation, t_out, out,
    ) {
        return;
    }

    let payload = pkg.payload(w.id);
    let dot = kernels.dot;
    let padded = w.stored_width;
    let row_bytes = w.row_bytes;
    let kind = w.kind;
    let work = t_out.saturating_mul(out_c).saturating_mul(k * in_c);

    // Process frames in small chunks of 4 per task to amortize patch buffer allocation
    // while keeping thread-local working set tiny (~16 KB, hot in L1).
    let chunk_frames = 4usize;
    let chunk_elems = chunk_frames * out_c;

    kernels.pool.chunks(out, chunk_elems, work, |chunk_idx, dst_chunk| {
        let t_start = chunk_idx * chunk_frames;
        let frames_here = dst_chunk.len() / out_c;
        let mut patch = vec![0.0f32; padded];
        for f in 0..frames_here {
            let t = t_start + f;
            let base = (t * stride) as isize - padding as isize;
            for j in 0..k {
                let src_t = base + (j * dilation) as isize;
                let dst_slice = &mut patch[j * in_c..(j + 1) * in_c];
                if src_t >= 0 && (src_t as usize) < t_in {
                    let st = src_t as usize;
                    dst_slice.copy_from_slice(&x[st * in_c..(st + 1) * in_c]);
                } else {
                    dst_slice.fill(0.0);
                }
            }
            let dst = &mut dst_chunk[f * out_c..(f + 1) * out_c];
            for o in 0..out_c {
                let row = &payload[o * row_bytes..(o + 1) * row_bytes];
                let mut acc = dot.packed(&patch, row, kind);
                if let Some(b) = bias {
                    acc += b[o];
                }
                dst[o] = acc;
            }
        }
    });
}

/// Depthwise 1D convolution (`groups = in_c`, `out_c = mult * in_c` where `mult` is 1 or 2).
/// Weight is stored in MLX layout `[out_c, k, 1]` -> flattened `[out_c, k]` (F32 or F16).
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d_depthwise(
    weights: &[f32],
    bias: Option<&[f32]>,
    x: &[f32],
    t_in: usize,
    in_c: usize,
    out_c: usize,
    k: usize,
    padding: usize,
    out: &mut [f32],
) {
    let mult = out_c / in_c;
    debug_assert_eq!(out_c, in_c * mult);
    let t_out = t_in + 2 * padding - k + 1;
    debug_assert_eq!(out.len(), t_out * out_c);
    for t in 0..t_out {
        let base = t as isize - padding as isize;
        let dst = &mut out[t * out_c..(t + 1) * out_c];
        if let Some(b) = bias {
            dst.copy_from_slice(b);
        } else {
            dst.fill(0.0);
        }
        for j in 0..k {
            let src_t = base + j as isize;
            if src_t < 0 || (src_t as usize) >= t_in {
                continue;
            }
            let src = &x[(src_t as usize) * in_c..(src_t as usize + 1) * in_c];
            if mult == 1 {
                for c in 0..in_c {
                    dst[c] += src[c] * weights[c * k + j];
                }
            } else {
                for c in 0..in_c {
                    let xv = src[c];
                    for m in 0..mult {
                        let o = c * mult + m;
                        dst[o] += xv * weights[o * k + j];
                    }
                }
            }
        }
    }
}

/// 1D transposed convolution, channels-last `[T_in, in_c]` -> `[T_out, out_c]`.
/// Weight is stored in MLX layout `[out_c, k, in_c]` (exact match to PyTorch
/// `ConvTranspose1d` after `transpose(1, 2, 0)` — NO kernel reversal!).
/// Computed in gather form per output frame so it parallelizes cleanly across `Pool`
/// without write contention and supports `F32`/`F16`/`Q8`/`Q4` weights seamlessly!
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_transpose1d(
    pkg: &PrkPackage,
    kernels: &mut Kernels,
    w: WeightRef,
    bias: Option<&[f32]>,
    x: &[f32],
    t_in: usize,
    in_c: usize,
    k: usize,
    stride: usize,
    padding: usize,
    out: &mut [f32],
) {
    let out_c = w.rows;
    let t_out = (t_in - 1) * stride + k - 2 * padding;
    debug_assert_eq!(x.len(), t_in * in_c);
    debug_assert_eq!(out.len(), t_out * out_c);
    debug_assert_eq!(w.logical_width, k * in_c);

    if super::simd::conv_transpose1d_tiled_float(
        pkg, kernels, w, bias, x, t_in, in_c, k, stride, padding, t_out, out,
    ) {
        return;
    }

    // Gather equivalence:
    // Scatter: out[t_in * stride + j - padding, o] += sum_i x[t_in, i] * W[o, j, i]
    // Gather for fixed t_out: j in 0..k such that (t_out + padding - j) % stride == 0
    // and ti = (t_out + padding - j) / stride in 0..t_in!
    // Every output frame t_out touches at most ceil(k / stride) = 2 kernel tap positions j!
    // Even better: if we assemble the sparse patch `[k, in_c]` (only 2 taps nonzero, rest 0)
    // OR dot only active tap slices (for F32/F16 exact sub-slice, or full patch for Q4/Q8),
    // notice `k * in_c` is aligned and `W[o, j, 0..in_c]` is contiguous per tap `j` when `in_c % 32 == 0`!
    let payload = pkg.payload(w.id);
    let dot = kernels.dot;
    let row_bytes = w.row_bytes;
    let kind = w.kind;
    let tap_bytes = kind.row_bytes(in_c);
    let can_slice_taps = in_c % 32 == 0 && tap_bytes * k == row_bytes;
    let work = t_out.saturating_mul(out_c).saturating_mul(in_c * 2);

    if can_slice_taps {
        kernels.pool.chunks(out, out_c, work, |t_out_idx, dst| {
            let num = t_out_idx + padding;
            let mut active: [(usize, usize); 4] = [(0, 0); 4];
            let mut n_active = 0usize;
            for j in 0..k {
                if num >= j {
                    let rem = num - j;
                    if rem % stride == 0 {
                        let ti = rem / stride;
                        if ti < t_in {
                            active[n_active] = (ti, j);
                            n_active += 1;
                        }
                    }
                }
            }
            for o in 0..out_c {
                let row = &payload[o * row_bytes..(o + 1) * row_bytes];
                let mut acc = bias.map_or(0.0, |b| b[o]);
                for &(ti, j) in &active[..n_active] {
                    let src = &x[ti * in_c..(ti + 1) * in_c];
                    let w_tap = &row[j * tap_bytes..(j + 1) * tap_bytes];
                    acc += dot.packed(src, w_tap, kind);
                }
                dst[o] = acc;
            }
        });
    } else {
        let padded = w.stored_width;
        kernels.pool.chunks(out, out_c, work, |t_out_idx, dst| {
            let mut patch = vec![0.0f32; padded];
            let num = t_out_idx + padding;
            for j in 0..k {
                if num >= j {
                    let rem = num - j;
                    if rem % stride == 0 {
                        let ti = rem / stride;
                        if ti < t_in {
                            patch[j * in_c..(j + 1) * in_c]
                                .copy_from_slice(&x[ti * in_c..(ti + 1) * in_c]);
                        }
                    }
                }
            }
            for o in 0..out_c {
                let row = &payload[o * row_bytes..(o + 1) * row_bytes];
                let mut acc = dot.packed(&patch, row, kind);
                if let Some(b) = bias {
                    acc += b[o];
                }
                dst[o] = acc;
            }
        });
    }
}

/// LayerNorm over the last axis (`channels`) in-place, `eps = 1e-5`.
pub(crate) fn layer_norm_in_place(
    x: &mut [f32],
    channels: usize,
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    eps: f32,
) {
    let inv_c = 1.0f64 / channels as f64;
    for row in x.chunks_exact_mut(channels) {
        let mut sum = 0.0f64;
        for &v in row.iter() {
            sum += v as f64;
        }
        let mean = sum * inv_c;
        let mut var = 0.0f64;
        for &v in row.iter() {
            let d = v as f64 - mean;
            var += d * d;
        }
        let inv_std = (1.0 / (var * inv_c + eps as f64).sqrt()) as f32;
        let mean_f32 = mean as f32;
        match (gamma, beta) {
            (Some(g), Some(b)) => {
                for i in 0..channels {
                    row[i] = (row[i] - mean_f32) * inv_std * g[i] + b[i];
                }
            }
            (Some(g), None) => {
                for i in 0..channels {
                    row[i] = (row[i] - mean_f32) * inv_std * g[i];
                }
            }
            (None, Some(b)) => {
                for i in 0..channels {
                    row[i] = (row[i] - mean_f32) * inv_std + b[i];
                }
            }
            (None, None) => {
                for v in row.iter_mut() {
                    *v = (*v - mean_f32) * inv_std;
                }
            }
        }
    }
}

/// AdaLN1d: `(1 + gamma) * LN_unweighted(x, 1e-5) + beta` writing into `out`.
pub(crate) fn adaln_1d(
    x: &[f32],
    channels: usize,
    gamma: &[f32],
    beta: &[f32],
    out: &mut [f32],
) {
    let inv_c = 1.0f64 / channels as f64;
    for (src, dst) in x.chunks_exact(channels).zip(out.chunks_exact_mut(channels)) {
        let mut sum = 0.0f64;
        for &v in src {
            sum += v as f64;
        }
        let mean = sum * inv_c;
        let mut var = 0.0f64;
        for &v in src {
            let d = v as f64 - mean;
            var += d * d;
        }
        let inv_std = (1.0 / (var * inv_c + 1e-5f64).sqrt()) as f32;
        let mean_f32 = mean as f32;
        for c in 0..channels {
            let norm = (src[c] - mean_f32) * inv_std;
            dst[c] = (1.0 + gamma[c]) * norm + beta[c];
        }
    }
}

#[inline]
pub(crate) fn leaky_relu_in_place(x: &mut [f32], slope: f32) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v *= slope;
        }
    }
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Interleaved (traditional) RoPE on `[seq_len, nhead * head_dim]` in-place,
/// rotating pairs `(2i, 2i+1)` for `i in 0..rope_dims/2` of every head.
pub(crate) fn apply_rope_interleaved(
    buf: &mut [f32],
    seq_len: usize,
    nhead: usize,
    head_dim: usize,
    rope_dims: usize,
) {
    if rope_dims == 0 {
        return;
    }
    let half = rope_dims / 2;
    let d_model = nhead * head_dim;
    let mut inv_freq = vec![0.0f64; half];
    for i in 0..half {
        inv_freq[i] = 10000.0f64.powf(-((2 * i) as f64) / rope_dims as f64);
    }
    for pos in 0..seq_len {
        let p = pos as f64;
        let mut cos_t = [0.0f32; 64];
        let mut sin_t = [0.0f32; 64];
        debug_assert!(half <= 64);
        for i in 0..half {
            let angle = p * inv_freq[i];
            let (s, c) = angle.sin_cos();
            sin_t[i] = s as f32;
            cos_t[i] = c as f32;
        }
        let frame = &mut buf[pos * d_model..(pos + 1) * d_model];
        for h in 0..nhead {
            let head = &mut frame[h * head_dim..(h + 1) * head_dim];
            for i in 0..half {
                let x0 = head[2 * i];
                let x1 = head[2 * i + 1];
                let c = cos_t[i];
                let s = sin_t[i];
                head[2 * i] = x0 * c - x1 * s;
                head[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

/// Scaled dot-product attention over `[seq_len, nhead * head_dim]` (channels-last).
pub(crate) fn sdpa(
    kernels: &Kernels,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    nhead: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let d_model = nhead * head_dim;
    let scale = (head_dim as f32).sqrt().recip();
    let dot = kernels.dot;
    let mut scores = vec![0.0f32; seq_len];
    out.fill(0.0);

    for h in 0..nhead {
        let h_off = h * head_dim;
        for qi in 0..seq_len {
            let qv = &q[qi * d_model + h_off..qi * d_model + h_off + head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..seq_len {
                let kv = &k[ki * d_model + h_off..ki * d_model + h_off + head_dim];
                let s = dot.floats(qv, kv) * scale;
                scores[ki] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for s in scores.iter_mut() {
                let e = (*s - max_s).exp();
                *s = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;
            let dst = &mut out[qi * d_model + h_off..qi * d_model + h_off + head_dim];
            for ki in 0..seq_len {
                let w = scores[ki] * inv_sum;
                let vv = &v[ki * d_model + h_off..ki * d_model + h_off + head_dim];
                for d in 0..head_dim {
                    dst[d] += w * vv[d];
                }
            }
        }
    }
}

/// Fused FiLM + Snake activation in a single pass over `[T, C]` (parallel SIMD):
/// `y = (1 + gamma[c]) * x[t, c] + beta[c]`
/// `out[t, c] = y + sin(alpha[c] * y)^2 / alpha[c]`
pub(crate) fn fused_film_snake(
    kernels: &mut Kernels,
    x: &[f32],
    channels: usize,
    gamma: &[f32],
    beta: &[f32],
    alpha: &[f32],
    out: &mut [f32],
) {
    super::simd::fused_film_snake_parallel(kernels, x, channels, gamma, beta, alpha, out);
}
