use super::{pool::Pool, Runtime};
use crate::format::{elements, Kind};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
const FRAMES: usize = 16;
#[cfg(target_arch = "x86_64")]
const OUTPUTS: usize = 4;
#[cfg(not(target_arch = "x86_64"))]
use super::simd4::{OUTPUTS, PANEL as FRAMES};
const BLOCK: usize = 32;
const MAX_WIDTH: usize = 2048;
pub(super) struct Geometry {
    pub(super) batches: usize,
    pub(super) channels: usize,
    pub(super) source_len: usize,
    pub(super) outputs: usize,
    pub(super) frames: usize,
    pub(super) kernel: usize,
    pub(super) stride: usize,
    pub(super) dilation: usize,
    pub(super) left_pad: usize,
}

#[derive(Clone, Copy)]
struct Matrix {
    frames: usize,
    width: usize,
    outputs: usize,
}

impl Matrix {
    fn supports(self, runtime: &Runtime<'_>) -> bool {
        runtime.kernels.dot.supports_tiles()
            && (64..=MAX_WIDTH).contains(&self.width)
            && self.width.is_multiple_of(BLOCK)
            && self.outputs.is_multiple_of(OUTPUTS)
            && self.frames >= 8
    }
}

pub(super) fn tiled(
    runtime: &mut Runtime<'_>,
    g: Geometry,
    source: &[f32],
    weights: (Kind, &[u8]),
    bias: Option<&[f32]>,
    output: &mut [f32],
) -> bool {
    let width = g.channels * g.kernel;
    let matrix = Matrix {
        frames: g.frames,
        width,
        outputs: g.outputs,
    };
    if !matrix.supports(runtime) {
        return false;
    }
    let panels = g.frames.div_ceil(FRAMES);
    let Ok(len) = elements(&[g.batches, panels, width, FRAMES]) else {
        return false;
    };
    let mut patches = runtime.scratch.floats_dirty(len);
    pack(&mut runtime.kernels.pool, &mut patches, source, &g, panels, width);
    multiply(
        &mut runtime.kernels.pool,
        matrix,
        &patches,
        weights,
        bias,
        output,
    );
    runtime.scratch.recycle_floats(patches);
    true
}

pub(super) fn tiled_matmul(
    runtime: &mut Runtime<'_>,
    source: &[f32],
    width: usize,
    outputs: usize,
    weights: (Kind, &[u8]),
    output: &mut [f32],
) -> bool {
    let frames = source.len() / width;
    let matrix = Matrix {
        frames,
        width,
        outputs,
    };
    if !matrix.supports(runtime) {
        return false;
    }
    let Ok(len) = elements(&[frames.div_ceil(FRAMES), width, FRAMES]) else {
        return false;
    };
    let mut packed = runtime.scratch.floats_dirty(len);
    runtime.kernels.pool.chunks(
        &mut packed,
        width * FRAMES,
        len.saturating_mul(8),
        |p_idx, panel| {
            let start = p_idx * width * FRAMES;
            let end = (start + width * FRAMES).min(source.len());
            let rows = &source[start..end];
            let n_rows = rows.len() / width;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if n_rows == FRAMES {
                unsafe {
                    super::shape::transpose_2d_wasm_simd128(
                        rows.as_ptr(),
                        panel.as_mut_ptr(),
                        width,
                        FRAMES,
                    );
                }
                return;
            }
            for (i, row) in rows.chunks_exact(width).enumerate() {
                for (dst, &value) in panel.as_chunks_mut::<FRAMES>().0.iter_mut().zip(row) {
                    dst[i] = value;
                }
            }
            if n_rows < FRAMES {
                for dst in panel.as_chunks_mut::<FRAMES>().0.iter_mut() {
                    dst[n_rows..].fill(0.0);
                }
            }
        },
    );
    let mut transposed = runtime.scratch.floats_dirty(output.len());
    multiply(
        &mut runtime.kernels.pool,
        matrix,
        &packed,
        weights,
        None,
        &mut transposed,
    );
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let t_slice: &[f32] = &transposed;
        let rows_per_chunk = (32usize).min(frames).max(1);
        runtime.kernels.pool.chunks(
            output,
            rows_per_chunk * outputs,
            output.len().saturating_mul(8),
            |chunk_idx, out_chunk| {
                let f0 = chunk_idx * rows_per_chunk;
                let r_count = out_chunk.len() / outputs;
                unsafe {
                    super::shape::transpose_2d_rows_wasm_simd128(
                        t_slice.as_ptr(),
                        out_chunk.as_mut_ptr(),
                        frames,
                        f0,
                        r_count,
                        outputs,
                    );
                }
            },
        );
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let t_slice: &[f32] = &transposed;
        let rows_per_chunk = (32usize).min(frames).max(1);
        runtime.kernels.pool.chunks(
            output,
            rows_per_chunk * outputs,
            output.len().saturating_mul(8),
            |chunk_idx, out_chunk| {
                let f0 = chunk_idx * rows_per_chunk;
                for c0 in (0..outputs).step_by(16) {
                    let c1 = (c0 + 16).min(outputs);
                    for (df, dst_row) in out_chunk.chunks_exact_mut(outputs).enumerate() {
                        let frame = f0 + df;
                        for c in c0..c1 {
                            dst_row[c] = t_slice[c * frames + frame];
                        }
                    }
                }
            },
        );
    }
    runtime.scratch.recycle_floats(packed);
    runtime.scratch.recycle_floats(transposed);
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gemm_f32_avx2(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m_rows: usize,
    k: usize,
    n: usize,
) {
    let mut r = 0;
    while r + 4 <= m_rows {
        let a0 = a.add(r * k);
        let a1 = a.add((r + 1) * k);
        let a2 = a.add((r + 2) * k);
        let a3 = a.add((r + 3) * k);
        let c0 = c.add(r * n);
        let c1 = c.add((r + 1) * n);
        let c2 = c.add((r + 2) * n);
        let c3 = c.add((r + 3) * n);
        let mut j = 0;
        while j + 16 <= n {
            let z = _mm256_setzero_ps();
            let (mut v00, mut v01) = (z, z);
            let (mut v10, mut v11) = (z, z);
            let (mut v20, mut v21) = (z, z);
            let (mut v30, mut v31) = (z, z);
            for p in 0..k {
                let bp = b.add(p * n + j);
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));
                let av0 = _mm256_set1_ps(*a0.add(p));
                v00 = _mm256_fmadd_ps(av0, b0, v00);
                v01 = _mm256_fmadd_ps(av0, b1, v01);
                let av1 = _mm256_set1_ps(*a1.add(p));
                v10 = _mm256_fmadd_ps(av1, b0, v10);
                v11 = _mm256_fmadd_ps(av1, b1, v11);
                let av2 = _mm256_set1_ps(*a2.add(p));
                v20 = _mm256_fmadd_ps(av2, b0, v20);
                v21 = _mm256_fmadd_ps(av2, b1, v21);
                let av3 = _mm256_set1_ps(*a3.add(p));
                v30 = _mm256_fmadd_ps(av3, b0, v30);
                v31 = _mm256_fmadd_ps(av3, b1, v31);
            }
            _mm256_storeu_ps(c0.add(j), v00);
            _mm256_storeu_ps(c0.add(j + 8), v01);
            _mm256_storeu_ps(c1.add(j), v10);
            _mm256_storeu_ps(c1.add(j + 8), v11);
            _mm256_storeu_ps(c2.add(j), v20);
            _mm256_storeu_ps(c2.add(j + 8), v21);
            _mm256_storeu_ps(c3.add(j), v30);
            _mm256_storeu_ps(c3.add(j + 8), v31);
            j += 16;
        }
        if j + 8 <= n {
            let z = _mm256_setzero_ps();
            let (mut v0, mut v1, mut v2, mut v3) = (z, z, z, z);
            for p in 0..k {
                let b0 = _mm256_loadu_ps(b.add(p * n + j));
                v0 = _mm256_fmadd_ps(_mm256_set1_ps(*a0.add(p)), b0, v0);
                v1 = _mm256_fmadd_ps(_mm256_set1_ps(*a1.add(p)), b0, v1);
                v2 = _mm256_fmadd_ps(_mm256_set1_ps(*a2.add(p)), b0, v2);
                v3 = _mm256_fmadd_ps(_mm256_set1_ps(*a3.add(p)), b0, v3);
            }
            _mm256_storeu_ps(c0.add(j), v0);
            _mm256_storeu_ps(c1.add(j), v1);
            _mm256_storeu_ps(c2.add(j), v2);
            _mm256_storeu_ps(c3.add(j), v3);
            j += 8;
        }
        for col in j..n {
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for p in 0..k {
                let bv = *b.add(p * n + col);
                s0 += *a0.add(p) * bv;
                s1 += *a1.add(p) * bv;
                s2 += *a2.add(p) * bv;
                s3 += *a3.add(p) * bv;
            }
            *c0.add(col) = s0;
            *c1.add(col) = s1;
            *c2.add(col) = s2;
            *c3.add(col) = s3;
        }
        r += 4;
    }
    while r < m_rows {
        let ar = a.add(r * k);
        let cr = c.add(r * n);
        let mut j = 0;
        while j + 16 <= n {
            let mut v0 = _mm256_setzero_ps();
            let mut v1 = _mm256_setzero_ps();
            for p in 0..k {
                let bp = b.add(p * n + j);
                let av = _mm256_set1_ps(*ar.add(p));
                v0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bp), v0);
                v1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bp.add(8)), v1);
            }
            _mm256_storeu_ps(cr.add(j), v0);
            _mm256_storeu_ps(cr.add(j + 8), v1);
            j += 16;
        }
        if j + 8 <= n {
            let mut v0 = _mm256_setzero_ps();
            for p in 0..k {
                let av = _mm256_set1_ps(*ar.add(p));
                v0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b.add(p * n + j)), v0);
            }
            _mm256_storeu_ps(cr.add(j), v0);
            j += 8;
        }
        for col in j..n {
            let mut s = 0.0f32;
            for p in 0..k {
                s += *ar.add(p) * *b.add(p * n + col);
            }
            *cr.add(col) = s;
        }
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
fn multiply(
    pool: &mut Pool,
    matrix: Matrix,
    patches: &[f32],
    weights: (Kind, &[u8]),
    bias: Option<&[f32]>,
    output: &mut [f32],
) {
    let (kind, weights) = weights;
    let Matrix {
        frames: row_stride,
        width,
        outputs,
    } = matrix;
    let panels = row_stride.div_ceil(FRAMES);
    let panels_per_batch = panels * width * FRAMES;
    let row_bytes = kind.row_bytes(width);
    let groups = outputs / OUTPUTS;
    let batches = output.len() / (outputs * row_stride);
    let work = output.len().saturating_mul(width);
    let out_base = output.as_mut_ptr() as usize;
    let panel_bytes = width * FRAMES * std::mem::size_of::<f32>();
    let panel_block = (256 * 1024 / panel_bytes.max(1)).max(2).min(panels.max(1));

    // Each worker owns a disjoint contiguous range of (batch, output-channel) groups and
    // tiles panel blocks in L2 cache using 6x16 + 4x16 AVX2 FMA micro-kernels.
    pool.parallel_ranges(batches * groups, work, |i_start, i_end| {
        let mut cur = i_start;
        while cur < i_end {
            let batch = cur / groups;
            let g_start = cur % groups;
            let batch_end = ((batch + 1) * groups).min(i_end);
            let g_end = g_start + (batch_end - cur);
            let data = &patches[batch * panels_per_batch..(batch + 1) * panels_per_batch];
            let batch_out = unsafe { (out_base as *mut f32).add(batch * outputs * row_stride) };
            let ch_start = g_start * OUTPUTS;
            let ch_end = g_end * OUTPUTS;
            unsafe {
                match kind {
                    Kind::F32 => convolute_f32_tiled(
                        batch_out,
                        data,
                        weights,
                        bias,
                        row_stride,
                        width,
                        row_bytes,
                        ch_start,
                        ch_end,
                        panels,
                        panel_block,
                    ),
                    Kind::F16 => convolute_packed_tiled::<1>(
                        batch_out,
                        data,
                        weights,
                        bias,
                        row_stride,
                        width,
                        row_bytes,
                        ch_start,
                        ch_end,
                        panels,
                        panel_block,
                    ),
                    Kind::Q4 => convolute_packed_tiled::<2>(
                        batch_out,
                        data,
                        weights,
                        bias,
                        row_stride,
                        width,
                        row_bytes,
                        ch_start,
                        ch_end,
                        panels,
                        panel_block,
                    ),
                    Kind::Q8 => convolute_packed_tiled::<3>(
                        batch_out,
                        data,
                        weights,
                        bias,
                        row_stride,
                        width,
                        row_bytes,
                        ch_start,
                        ch_end,
                        panels,
                        panel_block,
                    ),
                    Kind::I64 => unreachable!(),
                }
            }
            cur = batch_end;
        }
    });
}

#[cfg(not(target_arch = "x86_64"))]
fn multiply(
    pool: &mut Pool,
    matrix: Matrix,
    patches: &[f32],
    weights: (Kind, &[u8]),
    bias: Option<&[f32]>,
    output: &mut [f32],
) {
    let (kind, weights) = weights;
    let Matrix {
        frames: row_stride,
        width,
        outputs,
    } = matrix;
    let panels_per_batch = row_stride.div_ceil(FRAMES) * width * FRAMES;
    let row_bytes = kind.row_bytes(width);
    let groups = outputs / OUTPUTS;
    let work = output.len().saturating_mul(width);
    pool.chunks(output, OUTPUTS * row_stride, work, |i, out| {
        let channel = i % groups * OUTPUTS;
        let batch = i / groups;
        let first = batch * panels_per_batch;
        let data = &patches[first..first + panels_per_batch];
        let offset = channel * row_bytes;
        let rows = &weights[offset..offset + OUTPUTS * row_bytes];
        let bias = bias.map_or([0.0; OUTPUTS], |bias| {
            bias[channel..channel + OUTPUTS].try_into().unwrap()
        });
        // Each panel has FRAMES initialized floats per coefficient. The four output
        // channels are exclusive to this job, including the final short panel.
        unsafe {
            match kind {
                Kind::F32 => convolute::<0>(out, data, rows, row_stride, width, bias),
                Kind::F16 => convolute::<1>(out, data, rows, row_stride, width, bias),
                Kind::Q4 => convolute::<2>(out, data, rows, row_stride, width, bias),
                Kind::Q8 => convolute::<3>(out, data, rows, row_stride, width, bias),
                Kind::I64 => unreachable!(),
            }
        }
    });
}

fn pack(pool: &mut Pool, patches: &mut [f32], source: &[f32], g: &Geometry, panels: usize, width: usize) {
    pool.chunks(
        patches,
        width * FRAMES,
        patches.len().saturating_mul(8),
        |i, panel| {
            let batch = i / panels;
            let start = i % panels * FRAMES;
            let lanes = FRAMES.min(g.frames - start);
            if g.kernel == 1 && g.stride == 1 && g.left_pad == 0 && g.frames == g.source_len {
                let original =
                    &source[batch * g.channels * g.source_len..][..g.channels * g.source_len];
                if lanes == FRAMES {
                    for (dst, src) in panel
                        .as_chunks_mut::<FRAMES>()
                        .0
                        .iter_mut()
                        .zip(original.chunks_exact(g.source_len))
                    {
                        dst.copy_from_slice(&src[start..start + FRAMES]);
                    }
                } else {
                    for (dst, src) in panel
                        .as_chunks_mut::<FRAMES>()
                        .0
                        .iter_mut()
                        .zip(original.chunks_exact(g.source_len))
                    {
                        dst[..lanes].copy_from_slice(&src[start..start + lanes]);
                        dst[lanes..].fill(0.0);
                    }
                }
                return;
            }
            for (k, dst) in panel.as_chunks_mut::<FRAMES>().0.iter_mut().enumerate() {
                let c = k / g.kernel;
                let tap = k % g.kernel;
                let offset = (batch * g.channels + c) * g.source_len;
                let row = &source[offset..offset + g.source_len];
                let first = start * g.stride + tap * g.dilation;
                if g.stride == 1 {
                    let skipped = g.left_pad.saturating_sub(first).min(lanes);
                    let pos = first.saturating_sub(g.left_pad);
                    let count = (lanes - skipped).min(g.source_len.saturating_sub(pos));
                    if skipped > 0 {
                        dst[..skipped].fill(0.0);
                    }
                    if count > 0 {
                        dst[skipped..skipped + count].copy_from_slice(&row[pos..pos + count]);
                    }
                    if skipped + count < FRAMES {
                        dst[skipped + count..].fill(0.0);
                    }
                } else {
                    for (lane, dst_val) in dst[..lanes].iter_mut().enumerate() {
                        let pos = (first + lane * g.stride).wrapping_sub(g.left_pad);
                        *dst_val = row.get(pos).copied().unwrap_or(0.0);
                    }
                    if lanes < FRAMES {
                        dst[lanes..].fill(0.0);
                    }
                }
            }
        },
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn unpack<const MODE: usize>(p: *const u8, values: *mut f32) {
    if MODE == 1 {
        for v in 0..4 {
            let h = _mm_loadu_si128(p.add(v * 16).cast());
            _mm256_storeu_ps(values.add(v * 8), _mm256_cvtph_ps(h));
        }
        return;
    }

    let packed = _mm_loadu_si128(p.add(2).cast());
    let (q0, q1) = if MODE == 2 {
        let mask = _mm_set1_epi8(15);
        let zero = _mm_set1_epi8(8);
        (
            _mm_sub_epi8(_mm_and_si128(packed, mask), zero),
            _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(packed), mask), zero),
        )
    } else {
        (packed, _mm_loadu_si128(p.add(18).cast()))
    };
    let scale = _mm256_cvtph_ps(_mm_set1_epi16(std::ptr::read_unaligned(p.cast())));
    for (v, q) in [q0, _mm_srli_si128::<8>(q0), q1, _mm_srli_si128::<8>(q1)]
        .into_iter()
        .enumerate()
    {
        let codes = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
        _mm256_storeu_ps(values.add(v * 8), _mm256_mul_ps(codes, scale));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn store_rows_16<const N: usize>(
    dst_base: *mut f32,
    frames: usize,
    first: usize,
    lanes: usize,
    lo: [__m256; N],
    hi: [__m256; N],
    bias: [f32; N],
) {
    if lanes == FRAMES {
        for c in 0..N {
            let out = dst_base.add(c * frames + first);
            let b = _mm256_set1_ps(bias[c]);
            _mm256_storeu_ps(out, _mm256_add_ps(lo[c], b));
            _mm256_storeu_ps(out.add(8), _mm256_add_ps(hi[c], b));
        }
        return;
    }
    for c in 0..N {
        let out = dst_base.add(c * frames + first);
        let b = _mm256_set1_ps(bias[c]);
        let vectors = [_mm256_add_ps(lo[c], b), _mm256_add_ps(hi[c], b)];
        for (i, v) in vectors.into_iter().enumerate() {
            let count = lanes.saturating_sub(i * 8).min(8);
            if count == 8 {
                _mm256_storeu_ps(out.add(i * 8), v);
            } else if count > 0 {
                let mut tail = [0.0; 8];
                _mm256_storeu_ps(tail.as_mut_ptr(), v);
                std::ptr::copy_nonoverlapping(tail.as_ptr(), out.add(i * 8), count);
            }
        }
    }
}

/// 6x16 AVX2 FMA micro-kernel (12 accumulators + 2 input loads + 1 broadcast = 15 YMM regs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolute_panels_6x16(
    dst: *mut f32,
    src: *const f32,
    w: [*const f32; 6],
    frames: usize,
    width: usize,
    bias: [f32; 6],
    p_start: usize,
    p_end: usize,
) {
    let (w0, w1, w2, w3, w4, w5) = (w[0], w[1], w[2], w[3], w[4], w[5]);
    for panel in p_start..p_end {
        let first = panel * FRAMES;
        let start = src.add(first * width);
        let z = _mm256_setzero_ps();
        let (mut l0, mut h0) = (z, z);
        let (mut l1, mut h1) = (z, z);
        let (mut l2, mut h2) = (z, z);
        let (mut l3, mut h3) = (z, z);
        let (mut l4, mut h4) = (z, z);
        let (mut l5, mut h5) = (z, z);
        for k in 0..width {
            let x = start.add(k * FRAMES);
            let x0 = _mm256_loadu_ps(x);
            let x1 = _mm256_loadu_ps(x.add(8));
            let c0 = _mm256_set1_ps(std::ptr::read_unaligned(w0.add(k)));
            l0 = _mm256_fmadd_ps(c0, x0, l0);
            h0 = _mm256_fmadd_ps(c0, x1, h0);
            let c1 = _mm256_set1_ps(std::ptr::read_unaligned(w1.add(k)));
            l1 = _mm256_fmadd_ps(c1, x0, l1);
            h1 = _mm256_fmadd_ps(c1, x1, h1);
            let c2 = _mm256_set1_ps(std::ptr::read_unaligned(w2.add(k)));
            l2 = _mm256_fmadd_ps(c2, x0, l2);
            h2 = _mm256_fmadd_ps(c2, x1, h2);
            let c3 = _mm256_set1_ps(std::ptr::read_unaligned(w3.add(k)));
            l3 = _mm256_fmadd_ps(c3, x0, l3);
            h3 = _mm256_fmadd_ps(c3, x1, h3);
            let c4 = _mm256_set1_ps(std::ptr::read_unaligned(w4.add(k)));
            l4 = _mm256_fmadd_ps(c4, x0, l4);
            h4 = _mm256_fmadd_ps(c4, x1, h4);
            let c5 = _mm256_set1_ps(std::ptr::read_unaligned(w5.add(k)));
            l5 = _mm256_fmadd_ps(c5, x0, l5);
            h5 = _mm256_fmadd_ps(c5, x1, h5);
        }
        let lanes = FRAMES.min(frames - first);
        store_rows_16(
            dst,
            frames,
            first,
            lanes,
            [l0, l1, l2, l3, l4, l5],
            [h0, h1, h2, h3, h4, h5],
            bias,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolute_panels_4x16(
    dst: *mut f32,
    src: *const f32,
    w: [*const f32; 4],
    frames: usize,
    width: usize,
    bias: [f32; 4],
    p_start: usize,
    p_end: usize,
) {
    let (w0, w1, w2, w3) = (w[0], w[1], w[2], w[3]);
    for panel in p_start..p_end {
        let first = panel * FRAMES;
        let start = src.add(first * width);
        let z = _mm256_setzero_ps();
        let (mut l0, mut h0) = (z, z);
        let (mut l1, mut h1) = (z, z);
        let (mut l2, mut h2) = (z, z);
        let (mut l3, mut h3) = (z, z);
        for k in 0..width {
            let x = start.add(k * FRAMES);
            let x0 = _mm256_loadu_ps(x);
            let x1 = _mm256_loadu_ps(x.add(8));
            let c0 = _mm256_set1_ps(std::ptr::read_unaligned(w0.add(k)));
            l0 = _mm256_fmadd_ps(c0, x0, l0);
            h0 = _mm256_fmadd_ps(c0, x1, h0);
            let c1 = _mm256_set1_ps(std::ptr::read_unaligned(w1.add(k)));
            l1 = _mm256_fmadd_ps(c1, x0, l1);
            h1 = _mm256_fmadd_ps(c1, x1, h1);
            let c2 = _mm256_set1_ps(std::ptr::read_unaligned(w2.add(k)));
            l2 = _mm256_fmadd_ps(c2, x0, l2);
            h2 = _mm256_fmadd_ps(c2, x1, h2);
            let c3 = _mm256_set1_ps(std::ptr::read_unaligned(w3.add(k)));
            l3 = _mm256_fmadd_ps(c3, x0, l3);
            h3 = _mm256_fmadd_ps(c3, x1, h3);
        }
        let lanes = FRAMES.min(frames - first);
        store_rows_16(dst, frames, first, lanes, [l0, l1, l2, l3], [h0, h1, h2, h3], bias);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn split_6_4_count(n: usize) -> usize {
    debug_assert!(n >= 4 && n % 4 == 0);
    match n % 6 {
        0 => n,
        4 => n - 4,
        2 => n - 8,
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolute_f32_tiled(
    batch_out: *mut f32,
    input: &[f32],
    weights: &[u8],
    bias: Option<&[f32]>,
    frames: usize,
    width: usize,
    row_bytes: usize,
    ch_start: usize,
    ch_end: usize,
    panels: usize,
    panel_block: usize,
) {
    let src = input.as_ptr();
    let w_base = weights.as_ptr();
    let n = ch_end - ch_start;
    let ch6_end = ch_start + split_6_4_count(n);

    let mut p_start = 0;
    while p_start < panels {
        let p_end = (p_start + panel_block).min(panels);
        let mut ch = ch_start;
        while ch < ch6_end {
            let w = [
                w_base.add(ch * row_bytes).cast::<f32>(),
                w_base.add((ch + 1) * row_bytes).cast::<f32>(),
                w_base.add((ch + 2) * row_bytes).cast::<f32>(),
                w_base.add((ch + 3) * row_bytes).cast::<f32>(),
                w_base.add((ch + 4) * row_bytes).cast::<f32>(),
                w_base.add((ch + 5) * row_bytes).cast::<f32>(),
            ];
            let b = bias.map_or([0.0; 6], |v| v[ch..ch + 6].try_into().unwrap());
            convolute_panels_6x16(
                batch_out.add(ch * frames),
                src,
                w,
                frames,
                width,
                b,
                p_start,
                p_end,
            );
            ch += 6;
        }
        while ch < ch_end {
            let w = [
                w_base.add(ch * row_bytes).cast::<f32>(),
                w_base.add((ch + 1) * row_bytes).cast::<f32>(),
                w_base.add((ch + 2) * row_bytes).cast::<f32>(),
                w_base.add((ch + 3) * row_bytes).cast::<f32>(),
            ];
            let b = bias.map_or([0.0; 4], |v| v[ch..ch + 4].try_into().unwrap());
            convolute_panels_4x16(
                batch_out.add(ch * frames),
                src,
                w,
                frames,
                width,
                b,
                p_start,
                p_end,
            );
            ch += 4;
        }
        p_start = p_end;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn convolute_packed_tiled<const MODE: usize>(
    batch_out: *mut f32,
    input: &[f32],
    weights: &[u8],
    bias: Option<&[f32]>,
    frames: usize,
    width: usize,
    row_bytes: usize,
    ch_start: usize,
    ch_end: usize,
    panels: usize,
    panel_block: usize,
) {
    const DECODED_FLOATS: usize = 16 * 1024;
    let blocks = width / BLOCK;
    let bytes = [128, 64, 18, 34][MODE];
    let src = input.as_ptr();
    let w_base = weights.as_ptr();
    let mut decoded = std::mem::MaybeUninit::<[f32; DECODED_FLOATS]>::uninit();
    let dec_ptr = decoded.as_mut_ptr().cast::<f32>();
    // 36 is divisible by both 4 and 6; max_rows is always a multiple of 4 in [4..=36].
    let max_rows = ((DECODED_FLOATS / width).min(36) / 4).max(1) * 4;

    let mut tile_ch = ch_start;
    while tile_ch < ch_end {
        let tile_rows = (ch_end - tile_ch).min(max_rows);
        for r in 0..tile_rows {
            let row = w_base.add((tile_ch + r) * row_bytes);
            let dst_row = dec_ptr.add(r * width);
            for b in 0..blocks {
                unpack::<MODE>(row.add(b * bytes), dst_row.add(b * BLOCK));
            }
        }
        let n6 = split_6_4_count(tile_rows);
        let mut p_start = 0;
        while p_start < panels {
            let p_end = (p_start + panel_block).min(panels);
            let mut r = 0;
            while r < n6 {
                let ch = tile_ch + r;
                let w = [
                    dec_ptr.add(r * width).cast_const(),
                    dec_ptr.add((r + 1) * width).cast_const(),
                    dec_ptr.add((r + 2) * width).cast_const(),
                    dec_ptr.add((r + 3) * width).cast_const(),
                    dec_ptr.add((r + 4) * width).cast_const(),
                    dec_ptr.add((r + 5) * width).cast_const(),
                ];
                let b = bias.map_or([0.0; 6], |v| v[ch..ch + 6].try_into().unwrap());
                convolute_panels_6x16(
                    batch_out.add(ch * frames),
                    src,
                    w,
                    frames,
                    width,
                    b,
                    p_start,
                    p_end,
                );
                r += 6;
            }
            while r < tile_rows {
                let ch = tile_ch + r;
                let w = [
                    dec_ptr.add(r * width).cast_const(),
                    dec_ptr.add((r + 1) * width).cast_const(),
                    dec_ptr.add((r + 2) * width).cast_const(),
                    dec_ptr.add((r + 3) * width).cast_const(),
                ];
                let b = bias.map_or([0.0; 4], |v| v[ch..ch + 4].try_into().unwrap());
                convolute_panels_4x16(
                    batch_out.add(ch * frames),
                    src,
                    w,
                    frames,
                    width,
                    b,
                    p_start,
                    p_end,
                );
                r += 4;
            }
            p_start = p_end;
        }
        tile_ch += tile_rows;
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn convolute<const MODE: usize>(
    output: &mut [f32],
    input: &[f32],
    weights: &[u8],
    frames: usize,
    width: usize,
    bias: [f32; OUTPUTS],
) {
    let blocks = width / BLOCK;
    let bytes = [128, 64, 18, 34][MODE];
    let row_bytes = blocks * bytes;
    let panels = frames.div_ceil(FRAMES);
    if MODE == 0 {
        convolute_f32_tiled(
            output.as_mut_ptr(),
            input,
            weights,
            Some(&bias),
            frames,
            width,
            row_bytes,
            0,
            OUTPUTS,
            panels,
            panels,
        );
    } else {
        convolute_packed_tiled::<MODE>(
            output.as_mut_ptr(),
            input,
            weights,
            Some(&bias),
            frames,
            width,
            row_bytes,
            0,
            OUTPUTS,
            panels,
            panels,
        );
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn convolute<const MODE: usize>(
    output: &mut [f32],
    input: &[f32],
    weights: &[u8],
    frames: usize,
    width: usize,
    bias: [f32; OUTPUTS],
) {
    let kind = [Kind::F32, Kind::F16, Kind::Q4, Kind::Q8][MODE];
    let row_bytes = kind.row_bytes(width);
    // Uninitialized stack buffer: unpack_uninit writes every slot 0..width before simd4::panel reads it.
    let mut decoded = std::mem::MaybeUninit::<[f32; OUTPUTS * MAX_WIDTH]>::uninit();
    let coeffs: [*const f32; OUTPUTS] = if cfg!(target_endian = "little")
        && MODE == 0
        && (weights.as_ptr().addr() & 3) == 0
        && row_bytes.is_multiple_of(4)
    {
        std::array::from_fn(|i| weights.as_ptr().add(i * row_bytes).cast::<f32>())
    } else {
        let base = decoded.as_mut_ptr().cast::<std::mem::MaybeUninit<f32>>();
        for (i, bytes) in weights.chunks_exact(row_bytes).take(OUTPUTS).enumerate() {
            let row = std::slice::from_raw_parts_mut(base.add(i * width), width);
            super::dot::unpack_uninit(kind, bytes, row);
        }
        let base = decoded.as_ptr().cast::<f32>();
        std::array::from_fn(|i| base.add(i * width))
    };
    for (p, src) in input.chunks_exact(width * FRAMES).enumerate() {
        // The caller schedules this kernel on NEON/SIMD128 and packs full panels.
        super::simd4::panel(output, src, coeffs, frames, p * FRAMES, bias);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::dot::{unpack as decode, Dot};

    #[test]
    fn tiled_convolution_handles_dilation_stride_padding_and_a_short_panel() {
        if !Dot::new().supports_tiles() {
            return;
        }
        let g = Geometry {
            batches: 1,
            channels: 32,
            source_len: 35,
            outputs: OUTPUTS,
            frames: 19,
            kernel: 2,
            stride: 2,
            dilation: 2,
            left_pad: 3,
        };
        let width = g.channels * g.kernel;
        let panels = g.frames.div_ceil(FRAMES);
        let source: Vec<_> = (0..g.channels * g.source_len)
            .map(|i| (i as f32 % 13.0 - 6.0) * 0.125)
            .collect();
        let mut packed = vec![f32::NAN; panels * width * FRAMES];
        let mut pool = Pool::new(1);
        pack(&mut pool, &mut packed, &source, &g, panels, width);
        let tail = &packed[(panels - 1) * width * FRAMES..];
        for row in tail.chunks_exact(FRAMES) {
            assert!(row[g.frames % FRAMES..].iter().all(|&v| v == 0.0));
        }
        let bias = [0.0, 0.125, 0.25, 0.5];
        for kind in [Kind::F32, Kind::F16, Kind::Q4, Kind::Q8] {
            let size = kind.row_bytes(width);
            let mut weights = vec![0u8; size * g.outputs];
            for (c, row) in weights.chunks_exact_mut(size).enumerate() {
                match kind {
                    Kind::F32 => {
                        for (i, x) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                            *x = ((i as f32 % 17.0 - c as f32) * 0.0625).to_le_bytes();
                        }
                    }
                    Kind::F16 => {
                        for (i, x) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                            *x = (if (i + c) % 3 == 0 { 0xb400u16 } else { 0x3400 }).to_le_bytes();
                        }
                    }
                    Kind::Q4 | Kind::Q8 => {
                        for (i, block) in row.chunks_exact_mut(kind.row_bytes(BLOCK)).enumerate() {
                            let bits = if i == 0 { 0x2400u16 } else { 0xa400 };
                            block[..2].copy_from_slice(&bits.to_le_bytes());
                            for (j, v) in block[2..].iter_mut().enumerate() {
                                *v = (j * 17 + c) as u8;
                            }
                        }
                    }
                    Kind::I64 => unreachable!(),
                }
            }
            let mut results = vec![0.0; g.frames * g.outputs];
            unsafe {
                match kind {
                    Kind::F32 => {
                        convolute::<0>(&mut results, &packed, &weights, g.frames, width, bias)
                    }
                    Kind::F16 => {
                        convolute::<1>(&mut results, &packed, &weights, g.frames, width, bias)
                    }
                    Kind::Q4 => {
                        convolute::<2>(&mut results, &packed, &weights, g.frames, width, bias)
                    }
                    Kind::Q8 => {
                        convolute::<3>(&mut results, &packed, &weights, g.frames, width, bias)
                    }
                    Kind::I64 => unreachable!(),
                }
            }
            for (c, coeffs) in weights.chunks_exact(size).enumerate() {
                let mut w = vec![0.0; width];
                decode(kind, coeffs, &mut w);
                for t in 0..g.frames {
                    let expected = w
                        .iter()
                        .enumerate()
                        .map(|(k, &w)| {
                            let channel = k / g.kernel;
                            let tap = k % g.kernel;
                            let row = &source[channel * g.source_len..][..g.source_len];
                            let pos = (t * g.stride + tap * g.dilation).wrapping_sub(g.left_pad);
                            row.get(pos).copied().unwrap_or(0.0) * w
                        })
                        .sum::<f32>()
                        + bias[c];
                    assert!(
                        (results[c * g.frames + t] - expected).abs() < 1e-5,
                        "{kind:?} channel {c}, frame {t}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gemm_f32_avx2_matches_scalar_all_tails() {
        if !Dot::new().supports_avx2() {
            return;
        }
        for &(m, k, n) in &[(1, 1, 1), (3, 7, 9), (4, 16, 16), (7, 64, 27), (19, 35, 43)] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i * 17) % 29) as f32 * 0.125 - 1.5).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i * 13) % 23) as f32 * 0.125 - 1.2).collect();
            let mut got = vec![f32::NAN; m * n];
            unsafe { gemm_f32_avx2(a.as_ptr(), b.as_ptr(), got.as_mut_ptr(), m, k, n) };
            for r in 0..m {
                for c in 0..n {
                    let expected: f32 = (0..k).map(|p| a[r * k + p] * b[p * n + c]).sum();
                    assert!(
                        (got[r * n + c] - expected).abs() < 1e-4,
                        "m={m} k={k} n={n} ({r},{c}): got={} expected={expected}",
                        got[r * n + c]
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn multiply_l2_tiled_6x16_and_4x16_matches_scalar_all_output_mods() {
        if !Dot::new().supports_tiles() {
            return;
        }
        let width = 64usize;
        let frames = 53usize;
        let batches = 2usize;
        let panels = frames.div_ceil(FRAMES);
        let source: Vec<f32> = (0..batches * width * frames)
            .map(|i| ((i * 19) % 31) as f32 * 0.0625 - 0.9)
            .collect();
        let mut packed = vec![0.0f32; batches * panels * width * FRAMES];
        let mut pool4 = Pool::new(4);
        let g = Geometry {
            batches,
            channels: width,
            source_len: frames,
            outputs: 4,
            frames,
            kernel: 1,
            stride: 1,
            dilation: 1,
            left_pad: 0,
        };
        pack(&mut pool4, &mut packed, &source, &g, panels, width);
        for &outputs in &[4usize, 8, 12, 16, 20, 24] {
            let bias: Vec<f32> = (0..outputs).map(|c| c as f32 * 0.05 - 0.3).collect();
            for kind in [Kind::F32, Kind::F16, Kind::Q4, Kind::Q8] {
                let row_bytes = kind.row_bytes(width);
                let mut weights = vec![0u8; outputs * row_bytes];
                for (c, row) in weights.chunks_exact_mut(row_bytes).enumerate() {
                    match kind {
                        Kind::F32 => {
                            for (i, x) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                                *x = (((i + c * 3) % 19) as f32 * 0.0625 - 0.5).to_le_bytes();
                            }
                        }
                        Kind::F16 => {
                            for (i, x) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                                *x = (if (i + c) % 3 == 0 { 0xb400u16 } else { 0x3400 })
                                    .to_le_bytes();
                            }
                        }
                        Kind::Q4 | Kind::Q8 => {
                            for (i, block) in row.chunks_exact_mut(kind.row_bytes(BLOCK)).enumerate()
                            {
                                let bits = if (i + c) % 2 == 0 { 0x2400u16 } else { 0xa400 };
                                block[..2].copy_from_slice(&bits.to_le_bytes());
                                for (j, v) in block[2..].iter_mut().enumerate() {
                                    *v = ((j * 17 + c * 7 + i) & 0xff) as u8;
                                }
                            }
                        }
                        Kind::I64 => unreachable!(),
                    }
                }
                let mut out = vec![f32::NAN; batches * outputs * frames];
                multiply(
                    &mut pool4,
                    Matrix {
                        frames,
                        width,
                        outputs,
                    },
                    &packed,
                    (kind, &weights),
                    Some(&bias),
                    &mut out,
                );
                let mut decoded_w = vec![0.0f32; width];
                for c in 0..outputs {
                    decode(kind, &weights[c * row_bytes..(c + 1) * row_bytes], &mut decoded_w);
                    for b in 0..batches {
                        for t in 0..frames {
                            let expected: f32 = (0..width)
                                .map(|k| source[(b * width + k) * frames + t] * decoded_w[k])
                                .sum::<f32>()
                                + bias[c];
                            let actual = out[(b * outputs + c) * frames + t];
                            assert!(
                                (actual - expected).abs() < 1e-4,
                                "kind={kind:?} outputs={outputs} b={b} c={c} t={t}: got={actual} expected={expected}"
                            );
                        }
                    }
                }
            }
        }
    }
}
