//! High-throughput SIMD kernels for HolosTTS (channels-last `[T, C]`):
//! - Per-panel L2-tiled streaming `conv1d` / `linear` (`F32`, `F16`, `Q8A32`, `Q4A32`)
//!   with O(1) bounded scratch memory (no global `im2col` matrix allocation).
//! - Parallel vectorized `FiLM + Snake` (`y + sin²(α·y)/α`) using exact signless
//!   Cody-Waite range reduction and minimax polynomial `sin²(r)` (`< 2e-7` error).

use super::ops::WeightRef;
use crate::format::Kind;
use crate::ops::dot::Kernels;
use crate::prk::PrkPackage;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use std::arch::wasm32::*;

/// Dispatch tiled streaming `conv1d` (also handles `linear` when `k=1, stride=1, pad=0`).
/// Returns `true` if the tiled SIMD fast path handled the call.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv1d_tiled_float(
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
    t_out: usize,
    out: &mut [f32],
) -> bool {
    let out_c = w.rows;
    if t_out < 4 || out_c < 4 {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !kernels.dot.supports_tiles() {
            return false;
        }
        let payload = pkg.payload(w.id);
        avx2::conv1d_tiled_f32(
            &mut kernels.pool,
            payload,
            w,
            bias,
            x,
            t_in,
            in_c,
            k,
            stride,
            padding,
            dilation,
            t_out,
            out,
        );
        return true;
    }
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        if !kernels.dot.supports_tiles() {
            return false;
        }
        let payload = pkg.payload(w.id);
        simd4::conv1d_tiled_4x8(
            &mut kernels.pool,
            payload,
            w,
            bias,
            x,
            t_in,
            in_c,
            k,
            stride,
            padding,
            dilation,
            t_out,
            out,
        );
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// Dispatch tiled streaming `conv_transpose1d` for `k == 2 * stride` and `in_c % 32 == 0`
/// (exact HolosTTS `ups.0` and `ups.1` geometry). Returns `true` if handled.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_transpose1d_tiled_float(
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
    t_out: usize,
    out: &mut [f32],
) -> bool {
    let tap_bytes = w.kind.row_bytes(in_c);
    if k != 2 * stride
        || stride == 0
        || stride > 16
        || in_c % 32 != 0
        || tap_bytes * k != w.row_bytes
        || t_out < stride
    {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !kernels.dot.supports_tiles() {
            return false;
        }
        let payload = pkg.payload(w.id);
        avx2::conv_transpose1d_2tap_f32(
            &mut kernels.pool,
            payload,
            w,
            bias,
            x,
            t_in,
            in_c,
            stride,
            padding,
            t_out,
            out,
        );
        return true;
    }
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        if !kernels.dot.supports_tiles() {
            return false;
        }
        let payload = pkg.payload(w.id);
        simd4::conv_transpose1d_2tap_4x8(
            &mut kernels.pool,
            payload,
            w,
            bias,
            x,
            t_in,
            in_c,
            stride,
            padding,
            t_out,
            out,
        );
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// Parallel vectorized `FiLM + Snake` in a single pass over `[t_len, channels]`:
/// `y = (1 + gamma[c]) * x[t, c] + beta[c]`
/// `out[t, c] = y + sin²(alpha[c] * y) / alpha[c]`
pub(crate) fn fused_film_snake_parallel(
    kernels: &mut Kernels,
    x: &[f32],
    channels: usize,
    gamma: &[f32],
    beta: &[f32],
    alpha: &[f32],
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), out.len());
    debug_assert!(channels <= 512);
    let mut g1 = [0.0f32; 512];
    let mut inv_alpha = [0.0f32; 512];
    for c in 0..channels {
        g1[c] = 1.0 + gamma[c];
        inv_alpha[c] = 1.0 / alpha[c];
    }
    let g1_slice = &g1[..channels];
    let inv_slice = &inv_alpha[..channels];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = kernels.dot.supports_avx2() && channels >= 8;

    let frames_per_chunk = 64usize;
    let chunk_elems = frames_per_chunk * channels;
    let work = out.len().saturating_mul(16);

    kernels.pool.chunks(out, chunk_elems, work, |chunk_idx, dst_chunk| {
        let base = chunk_idx * chunk_elems;
        let src_chunk = &x[base..base + dst_chunk.len()];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                avx2::film_snake_chunk_avx2(src_chunk, dst_chunk, channels, g1_slice, beta, alpha, inv_slice);
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if channels >= 4 {
            unsafe {
                simd4::film_snake_chunk_neon(src_chunk, dst_chunk, channels, g1_slice, beta, alpha, inv_slice);
            }
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if channels >= 4 {
            unsafe {
                simd4::film_snake_chunk_wasm(src_chunk, dst_chunk, channels, g1_slice, beta, alpha, inv_slice);
            }
            return;
        }
        for (src, dst) in src_chunk.chunks_exact(channels).zip(dst_chunk.chunks_exact_mut(channels)) {
            for c in 0..channels {
                let y = g1_slice[c] * src[c] + beta[c];
                let s = (alpha[c] * y).sin();
                dst[c] = y + (s * s) * inv_slice[c];
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::ops::pool::Pool;
    use std::cell::RefCell;

    const PANEL: usize = 16;

    #[derive(Default)]
    struct FloatScratch {
        panels: Vec<f32>,
        weights: Vec<f32>,
        tmp_out: Vec<f32>,
    }

    thread_local! {
        static FLOAT_SCRATCH: RefCell<FloatScratch> = RefCell::new(FloatScratch::default());
    }

    /// Unpack one weight row (`padded` floats) from `F16`, `Q4`, or `Q8` using AVX2+F16C.
    #[target_feature(enable = "avx2,f16c")]
    #[inline]
    unsafe fn unpack_row_avx2(kind: Kind, src: *const u8, padded: usize, dst: *mut f32) {
        match kind {
            Kind::F32 => {
                std::ptr::copy_nonoverlapping(src.cast::<f32>(), dst, padded);
            }
            Kind::F16 => {
                let mut i = 0;
                while i + 8 <= padded {
                    let h = _mm_loadu_si128(src.add(i * 2).cast());
                    _mm256_storeu_ps(dst.add(i), _mm256_cvtph_ps(h));
                    i += 8;
                }
                while i < padded {
                    let bits = u16::from_le_bytes([*src.add(i * 2), *src.add(i * 2 + 1)]);
                    *dst.add(i) = crate::ops::dot::half(bits);
                    i += 1;
                }
            }
            Kind::Q4 => {
                let blocks = padded / 32;
                let mask = _mm_set1_epi8(15);
                let eight = _mm_set1_epi8(8);
                for b in 0..blocks {
                    let p = src.add(b * 18);
                    let scale = _mm256_cvtph_ps(_mm_set1_epi16(std::ptr::read_unaligned(p.cast())));
                    let packed = _mm_loadu_si128(p.add(2).cast());
                    let q0 = _mm_sub_epi8(_mm_and_si128(packed, mask), eight);
                    let q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(packed), mask), eight);
                    let out_b = dst.add(b * 32);
                    _mm256_storeu_ps(out_b, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), scale));
                    _mm256_storeu_ps(out_b.add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q0))), scale));
                    _mm256_storeu_ps(out_b.add(16), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), scale));
                    _mm256_storeu_ps(out_b.add(24), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q1))), scale));
                }
            }
            Kind::Q8 => {
                let blocks = padded / 32;
                for b in 0..blocks {
                    let p = src.add(b * 34);
                    let scale = _mm256_cvtph_ps(_mm_set1_epi16(std::ptr::read_unaligned(p.cast())));
                    let q0 = _mm_loadu_si128(p.add(2).cast());
                    let q1 = _mm_loadu_si128(p.add(18).cast());
                    let out_b = dst.add(b * 32);
                    _mm256_storeu_ps(out_b, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), scale));
                    _mm256_storeu_ps(out_b.add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q0))), scale));
                    _mm256_storeu_ps(out_b.add(16), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), scale));
                    _mm256_storeu_ps(out_b.add(24), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q1))), scale));
                }
            }
            Kind::I64 => unreachable!(),
        }
    }

    /// Transpose 8 rows x 8 cols in AVX2 registers and write into `[8][16]` at offset `lane_off` (0 or 8).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_8x8_into_panel16(
        r: [__m256; 8],
        dst: *mut f32,
        lane_off: usize,
    ) {
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);

        let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

        let o0 = _mm256_permute2f128_ps::<0x20>(s0, s4);
        let o1 = _mm256_permute2f128_ps::<0x20>(s1, s5);
        let o2 = _mm256_permute2f128_ps::<0x20>(s2, s6);
        let o3 = _mm256_permute2f128_ps::<0x20>(s3, s7);
        let o4 = _mm256_permute2f128_ps::<0x31>(s0, s4);
        let o5 = _mm256_permute2f128_ps::<0x31>(s1, s5);
        let o6 = _mm256_permute2f128_ps::<0x31>(s2, s6);
        let o7 = _mm256_permute2f128_ps::<0x31>(s3, s7);

        _mm256_storeu_ps(dst.add(lane_off), o0);
        _mm256_storeu_ps(dst.add(16 + lane_off), o1);
        _mm256_storeu_ps(dst.add(32 + lane_off), o2);
        _mm256_storeu_ps(dst.add(48 + lane_off), o3);
        _mm256_storeu_ps(dst.add(64 + lane_off), o4);
        _mm256_storeu_ps(dst.add(80 + lane_off), o5);
        _mm256_storeu_ps(dst.add(96 + lane_off), o6);
        _mm256_storeu_ps(dst.add(112 + lane_off), o7);
    }

    /// Pack one 16-frame panel (`t_start..t_start+lanes`) into `[padded, 16]`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pack_panel16_avx2(
        x: &[f32],
        t_in: usize,
        in_c: usize,
        k: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        padded: usize,
        t_start: usize,
        lanes: usize,
        dst: *mut f32,
    ) {
        let zero = _mm256_setzero_ps();
        let x_ptr = x.as_ptr();
        let logical = k * in_c;

        for tap in 0..k {
            let mut ptrs: [*const f32; PANEL] = [std::ptr::null(); PANEL];
            for lane in 0..lanes {
                let src_t = ((t_start + lane) * stride) as isize + (tap * dilation) as isize - padding as isize;
                if src_t >= 0 && (src_t as usize) < t_in {
                    ptrs[lane] = x_ptr.add(src_t as usize * in_c);
                }
            }
            let tap_dst = dst.add(tap * in_c * PANEL);
            let mut c = 0usize;
            while c + 8 <= in_c {
                let mut r_lo = [zero; 8];
                let mut r_hi = [zero; 8];
                for lane in 0..8 {
                    if !ptrs[lane].is_null() {
                        r_lo[lane] = _mm256_loadu_ps(ptrs[lane].add(c));
                    }
                }
                for lane in 0..8 {
                    if !ptrs[8 + lane].is_null() {
                        r_hi[lane] = _mm256_loadu_ps(ptrs[8 + lane].add(c));
                    }
                }
                let cdst = tap_dst.add(c * PANEL);
                transpose_8x8_into_panel16(r_lo, cdst, 0);
                transpose_8x8_into_panel16(r_hi, cdst, 8);
                c += 8;
            }
            while c < in_c {
                let cdst = tap_dst.add(c * PANEL);
                for lane in 0..PANEL {
                    *cdst.add(lane) = if !ptrs[lane].is_null() {
                        *ptrs[lane].add(c)
                    } else {
                        0.0
                    };
                }
                c += 1;
            }
        }
        if padded > logical {
            std::ptr::write_bytes(dst.add(logical * PANEL), 0, (padded - logical) * PANEL);
        }
    }

    /// 6x16 AVX2 FMA micro-kernel: computes 6 output channels x 16 frames (channels-last store).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn micro_6x16(
        panel: *const f32,
        w0: *const f32,
        w1: *const f32,
        w2: *const f32,
        w3: *const f32,
        w4: *const f32,
        w5: *const f32,
        width: usize,
        bias: [f32; 6],
        out_base: *mut f32,
        out_c: usize,
        ch_off: usize,
        lanes: usize,
    ) {
        let mut l0 = _mm256_set1_ps(bias[0]);
        let mut h0 = l0;
        let mut l1 = _mm256_set1_ps(bias[1]);
        let mut h1 = l1;
        let mut l2 = _mm256_set1_ps(bias[2]);
        let mut h2 = l2;
        let mut l3 = _mm256_set1_ps(bias[3]);
        let mut h3 = l3;
        let mut l4 = _mm256_set1_ps(bias[4]);
        let mut h4 = l4;
        let mut l5 = _mm256_set1_ps(bias[5]);
        let mut h5 = l5;

        for k in 0..width {
            let xp = panel.add(k * PANEL);
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let c0 = _mm256_set1_ps(*w0.add(k));
            l0 = _mm256_fmadd_ps(c0, x0, l0);
            h0 = _mm256_fmadd_ps(c0, x1, h0);
            let c1 = _mm256_set1_ps(*w1.add(k));
            l1 = _mm256_fmadd_ps(c1, x0, l1);
            h1 = _mm256_fmadd_ps(c1, x1, h1);
            let c2 = _mm256_set1_ps(*w2.add(k));
            l2 = _mm256_fmadd_ps(c2, x0, l2);
            h2 = _mm256_fmadd_ps(c2, x1, h2);
            let c3 = _mm256_set1_ps(*w3.add(k));
            l3 = _mm256_fmadd_ps(c3, x0, l3);
            h3 = _mm256_fmadd_ps(c3, x1, h3);
            let c4 = _mm256_set1_ps(*w4.add(k));
            l4 = _mm256_fmadd_ps(c4, x0, l4);
            h4 = _mm256_fmadd_ps(c4, x1, h4);
            let c5 = _mm256_set1_ps(*w5.add(k));
            l5 = _mm256_fmadd_ps(c5, x0, l5);
            h5 = _mm256_fmadd_ps(c5, x1, h5);
        }

        let mut tmp = [[0.0f32; PANEL]; 6];
        _mm256_storeu_ps(tmp[0].as_mut_ptr(), l0);
        _mm256_storeu_ps(tmp[0].as_mut_ptr().add(8), h0);
        _mm256_storeu_ps(tmp[1].as_mut_ptr(), l1);
        _mm256_storeu_ps(tmp[1].as_mut_ptr().add(8), h1);
        _mm256_storeu_ps(tmp[2].as_mut_ptr(), l2);
        _mm256_storeu_ps(tmp[2].as_mut_ptr().add(8), h2);
        _mm256_storeu_ps(tmp[3].as_mut_ptr(), l3);
        _mm256_storeu_ps(tmp[3].as_mut_ptr().add(8), h3);
        _mm256_storeu_ps(tmp[4].as_mut_ptr(), l4);
        _mm256_storeu_ps(tmp[4].as_mut_ptr().add(8), h4);
        _mm256_storeu_ps(tmp[5].as_mut_ptr(), l5);
        _mm256_storeu_ps(tmp[5].as_mut_ptr().add(8), h5);

        for lane in 0..lanes {
            let dst = out_base.add(lane * out_c + ch_off);
            *dst = tmp[0][lane];
            *dst.add(1) = tmp[1][lane];
            *dst.add(2) = tmp[2][lane];
            *dst.add(3) = tmp[3][lane];
            *dst.add(4) = tmp[4][lane];
            *dst.add(5) = tmp[5][lane];
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn micro_1x16(
        panel: *const f32,
        w0: *const f32,
        width: usize,
        bias: f32,
        out_base: *mut f32,
        out_c: usize,
        ch_off: usize,
        lanes: usize,
    ) {
        let mut l0 = _mm256_set1_ps(bias);
        let mut h0 = l0;
        for k in 0..width {
            let xp = panel.add(k * PANEL);
            let c0 = _mm256_set1_ps(*w0.add(k));
            l0 = _mm256_fmadd_ps(c0, _mm256_loadu_ps(xp), l0);
            h0 = _mm256_fmadd_ps(c0, _mm256_loadu_ps(xp.add(8)), h0);
        }
        let mut tmp = [0.0f32; PANEL];
        _mm256_storeu_ps(tmp.as_mut_ptr(), l0);
        _mm256_storeu_ps(tmp.as_mut_ptr().add(8), h0);
        for lane in 0..lanes {
            *out_base.add(lane * out_c + ch_off) = tmp[lane];
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_panel_block(
        payload: &[u8],
        w: WeightRef,
        bias: Option<&[f32]>,
        panels_buf: &[f32],
        bp: usize,
        lanes_arr: &[usize; 4],
        out_block_base: *mut f32,
        ch_start: usize,
        ch_end: usize,
        w_scratch: &mut [f32],
    ) {
        let out_c = w.rows;
        let padded = w.stored_width;
        let logical = w.logical_width;
        let width_used = if w.kind == Kind::F32 { logical } else { padded };
        let row_bytes = w.row_bytes;
        let p_ptr = payload.as_ptr();
        let w_ptr = w_scratch.as_mut_ptr();

        let mut ch = ch_start;
        while ch + 6 <= ch_end {
            let w_rows: [*const f32; 6] = if w.kind == Kind::F32 {
                [
                    p_ptr.add(ch * row_bytes).cast(),
                    p_ptr.add((ch + 1) * row_bytes).cast(),
                    p_ptr.add((ch + 2) * row_bytes).cast(),
                    p_ptr.add((ch + 3) * row_bytes).cast(),
                    p_ptr.add((ch + 4) * row_bytes).cast(),
                    p_ptr.add((ch + 5) * row_bytes).cast(),
                ]
            } else {
                for r in 0..6 {
                    unpack_row_avx2(
                        w.kind,
                        p_ptr.add((ch + r) * row_bytes),
                        padded,
                        w_ptr.add(r * padded),
                    );
                }
                [
                    w_ptr,
                    w_ptr.add(padded),
                    w_ptr.add(2 * padded),
                    w_ptr.add(3 * padded),
                    w_ptr.add(4 * padded),
                    w_ptr.add(5 * padded),
                ]
            };
            let b6 = match bias {
                Some(b) => [b[ch], b[ch + 1], b[ch + 2], b[ch + 3], b[ch + 4], b[ch + 5]],
                None => [0.0; 6],
            };
            for p in 0..bp {
                micro_6x16(
                    panels_buf.as_ptr().add(p * padded * PANEL),
                    w_rows[0],
                    w_rows[1],
                    w_rows[2],
                    w_rows[3],
                    w_rows[4],
                    w_rows[5],
                    width_used,
                    b6,
                    out_block_base.add(p * PANEL * out_c),
                    out_c,
                    ch,
                    lanes_arr[p],
                );
            }
            ch += 6;
        }
        while ch < ch_end {
            let wr: *const f32 = if w.kind == Kind::F32 {
                p_ptr.add(ch * row_bytes).cast()
            } else {
                unpack_row_avx2(w.kind, p_ptr.add(ch * row_bytes), padded, w_ptr);
                w_ptr
            };
            let b0 = bias.map_or(0.0, |b| b[ch]);
            for p in 0..bp {
                micro_1x16(
                    panels_buf.as_ptr().add(p * padded * PANEL),
                    wr,
                    width_used,
                    b0,
                    out_block_base.add(p * PANEL * out_c),
                    out_c,
                    ch,
                    lanes_arr[p],
                );
            }
            ch += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv1d_tiled_f32(
        pool: &mut Pool,
        payload: &[u8],
        w: WeightRef,
        bias: Option<&[f32]>,
        x: &[f32],
        t_in: usize,
        in_c: usize,
        k: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        t_out: usize,
        out: &mut [f32],
    ) {
        let out_c = w.rows;
        let padded = w.stored_width;
        let n_panels = t_out.div_ceil(PANEL);
        let work = t_out.saturating_mul(out_c).saturating_mul(w.logical_width);
        let out_ptr_usize = out.as_mut_ptr() as usize;
        let panel_bytes = padded * PANEL * std::mem::size_of::<f32>();

        // Short/medium sequences (<= 12 panels = <= 192 frames AND packed buffer <= 384 KiB, L2-hot):
        // pack panels once, then parallelize across 6-row output channel blocks so
        // every weight row is unpacked ONCE TOTAL across all threads!
        if n_panels <= 12 && n_panels * panel_bytes <= 384 * 1024 && out_c >= 24 {
            let mut all_panels = vec![0.0f32; n_panels * padded * PANEL];
            let mut lanes_all = [0usize; 12];
            for p in 0..n_panels {
                lanes_all[p] = PANEL.min(t_out - p * PANEL);
            }
            if n_panels * padded >= 16_384 {
                let panels_ptr_usize = all_panels.as_mut_ptr() as usize;
                let pack_work = n_panels.saturating_mul(padded).saturating_mul(PANEL).saturating_mul(4);
                pool.parallel_ranges(n_panels, pack_work, |p_start, p_end| {
                    for p in p_start..p_end {
                        let t_start = p * PANEL;
                        let lanes = lanes_all[p];
                        unsafe {
                            pack_panel16_avx2(
                                x,
                                t_in,
                                in_c,
                                k,
                                stride,
                                padding,
                                dilation,
                                padded,
                                t_start,
                                lanes,
                                (panels_ptr_usize as *mut f32).add(p * padded * PANEL),
                            );
                        }
                    }
                });
            } else {
                for p in 0..n_panels {
                    let t_start = p * PANEL;
                    let lanes = lanes_all[p];
                    unsafe {
                        pack_panel16_avx2(
                            x,
                            t_in,
                            in_c,
                            k,
                            stride,
                            padding,
                            dilation,
                            padded,
                            t_start,
                            lanes,
                            all_panels.as_mut_ptr().add(p * padded * PANEL),
                        );
                    }
                }
            }

            let ch_groups = out_c.div_ceil(6);
            let logical = w.logical_width;
            let width_used = if w.kind == Kind::F32 { logical } else { padded };
            let row_bytes = w.row_bytes;
            pool.parallel_ranges(ch_groups, work, |g_start, g_end| {
                let ch_start = g_start * 6;
                let ch_end = (g_end * 6).min(out_c);
                FLOAT_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    if w.kind != Kind::F32 && sc.weights.len() < 6 * padded {
                        sc.weights.resize(6 * padded, 0.0);
                    }
                    let p_ptr = payload.as_ptr();
                    let w_ptr = sc.weights.as_mut_ptr();
                    let mut ch = ch_start;
                    unsafe {
                        while ch + 6 <= ch_end {
                            let w_rows: [*const f32; 6] = if w.kind == Kind::F32 {
                                [
                                    p_ptr.add(ch * row_bytes).cast(),
                                    p_ptr.add((ch + 1) * row_bytes).cast(),
                                    p_ptr.add((ch + 2) * row_bytes).cast(),
                                    p_ptr.add((ch + 3) * row_bytes).cast(),
                                    p_ptr.add((ch + 4) * row_bytes).cast(),
                                    p_ptr.add((ch + 5) * row_bytes).cast(),
                                ]
                            } else {
                                for r in 0..6 {
                                    unpack_row_avx2(
                                        w.kind,
                                        p_ptr.add((ch + r) * row_bytes),
                                        padded,
                                        w_ptr.add(r * padded),
                                    );
                                }
                                [
                                    w_ptr,
                                    w_ptr.add(padded),
                                    w_ptr.add(2 * padded),
                                    w_ptr.add(3 * padded),
                                    w_ptr.add(4 * padded),
                                    w_ptr.add(5 * padded),
                                ]
                            };
                            let b6 = match bias {
                                Some(b) => [b[ch], b[ch + 1], b[ch + 2], b[ch + 3], b[ch + 4], b[ch + 5]],
                                None => [0.0; 6],
                            };
                            for p in 0..n_panels {
                                micro_6x16(
                                    all_panels.as_ptr().add(p * padded * PANEL),
                                    w_rows[0],
                                    w_rows[1],
                                    w_rows[2],
                                    w_rows[3],
                                    w_rows[4],
                                    w_rows[5],
                                    width_used,
                                    b6,
                                    (out_ptr_usize as *mut f32).add(p * PANEL * out_c),
                                    out_c,
                                    ch,
                                    lanes_all[p],
                                );
                            }
                            ch += 6;
                        }
                        while ch < ch_end {
                            let wr: *const f32 = if w.kind == Kind::F32 {
                                p_ptr.add(ch * row_bytes).cast()
                            } else {
                                unpack_row_avx2(w.kind, p_ptr.add(ch * row_bytes), padded, w_ptr);
                                w_ptr
                            };
                            let b0 = bias.map_or(0.0, |b| b[ch]);
                            for p in 0..n_panels {
                                micro_1x16(
                                    all_panels.as_ptr().add(p * padded * PANEL),
                                    wr,
                                    width_used,
                                    b0,
                                    (out_ptr_usize as *mut f32).add(p * PANEL * out_c),
                                    out_c,
                                    ch,
                                    lanes_all[p],
                                );
                            }
                            ch += 1;
                        }
                    }
                });
            });
            return;
        }

        // Long sequences: divide `0..n_panels` evenly across threads, streaming L2-hot blocks!
        let block_panels = (256 * 1024 / panel_bytes.max(1)).clamp(1, 4);

        pool.parallel_ranges(n_panels, work, |p_start, p_end| {
            let max_bp = block_panels.min(p_end - p_start);
            FLOAT_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let need_p = max_bp * padded * PANEL;
                if sc.panels.len() < need_p {
                    sc.panels.resize(need_p, 0.0);
                }
                if w.kind != Kind::F32 && sc.weights.len() < 6 * padded {
                    sc.weights.resize(6 * padded, 0.0);
                }
                let FloatScratch { panels, weights, .. } = &mut *sc;
                let mut p0 = p_start;
                while p0 < p_end {
                    let bp = (p_end - p0).min(block_panels);
                    let mut l4 = [0usize; 4];
                    for p in 0..bp {
                        let t_start = (p0 + p) * PANEL;
                        let lanes = PANEL.min(t_out - t_start);
                        l4[p] = lanes;
                        unsafe {
                            pack_panel16_avx2(
                                x,
                                t_in,
                                in_c,
                                k,
                                stride,
                                padding,
                                dilation,
                                padded,
                                t_start,
                                lanes,
                                panels.as_mut_ptr().add(p * padded * PANEL),
                            );
                        }
                    }
                    unsafe {
                        run_panel_block(
                            payload,
                            w,
                            bias,
                            panels,
                            bp,
                            &l4,
                            (out_ptr_usize as *mut f32).add(p0 * PANEL * out_c),
                            0,
                            out_c,
                            weights,
                        );
                    }
                    p0 += bp;
                }
            });
        });
    }

    /// Tiled 6x16 AVX2 `conv_transpose1d` for `k == 2 * stride` and `in_c % 32 == 0`
    /// (HolosTTS `ups.0` and `ups.1`). Processes each output phase `ph in 0..stride`
    /// using only its 2 active kernel taps (`ph` and `ph + stride`), writing strided outputs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv_transpose1d_2tap_f32(
        pool: &mut Pool,
        payload: &[u8],
        w: WeightRef,
        bias: Option<&[f32]>,
        x: &[f32],
        t_in: usize,
        in_c: usize,
        stride: usize,
        padding: usize,
        t_out: usize,
        out: &mut [f32],
    ) {
        let out_c = w.rows;
        let width2 = 2 * in_c;
        let tap_bytes = w.kind.row_bytes(in_c);
        let row_bytes = w.row_bytes;
        let out_ptr_usize = out.as_mut_ptr() as usize;
        let work = t_out.saturating_mul(out_c).saturating_mul(width2);

        // Compute total phase-panels across all `stride` phases for uniform work division!
        // Max phases in HolosTTS is 6 (ups.0: 6, ups.1: 5).
        let mut phase_info = [(0usize, 0usize, 0usize); 16]; // (first_t_out, m_count, n_panels)
        let mut total_panels = 0usize;
        for ph in 0..stride {
            let first_t_out = (ph + stride - (padding % stride)) % stride;
            let m_count = if first_t_out < t_out {
                (t_out - 1 - first_t_out) / stride + 1
            } else {
                0
            };
            let np = m_count.div_ceil(PANEL);
            phase_info[ph] = (first_t_out, m_count, np);
            total_panels += np;
        }
        if total_panels == 0 {
            return;
        }

        // Parallelize across `0..total_panels`, processing in phase-contiguous L2 blocks!
        pool.parallel_ranges(total_panels, work, |gp_start, gp_end| {
            FLOAT_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let need_p = 4 * width2 * PANEL;
                let need_w = 6 * width2;
                let need_o = 4 * PANEL * out_c;
                if sc.panels.len() < need_p { sc.panels.resize(need_p, 0.0); }
                if sc.weights.len() < need_w { sc.weights.resize(need_w, 0.0); }
                if sc.tmp_out.len() < need_o { sc.tmp_out.resize(need_o, 0.0); }
                let FloatScratch { panels: panels_buf, weights: w_scratch, tmp_out } = &mut *sc;

                let mut cur_gp = gp_start;
                while cur_gp < gp_end {
                    let mut acc = 0usize;
                    let mut ph = 0usize;
                    let mut local_p = 0usize;
                    for p in 0..stride {
                        let np = phase_info[p].2;
                        if cur_gp < acc + np {
                            ph = p;
                            local_p = cur_gp - acc;
                            break;
                        }
                        acc += np;
                    }
                    let (first_t_out, m_count, np) = phase_info[ph];
                    let avail_in_phase = (np - local_p).min(gp_end - cur_gp);
                    let bp = avail_in_phase.min(4);
                    let mut l4 = [0usize; 4];
                    for p in 0..bp {
                        let m_start = (local_p + p) * PANEL;
                        let lanes = PANEL.min(m_count - m_start);
                        l4[p] = lanes;
                        unsafe {
                            pack_2tap_panel16(
                                x,
                                t_in,
                                in_c,
                                stride,
                                padding,
                                first_t_out,
                                m_start,
                                lanes,
                                panels_buf.as_mut_ptr().add(p * width2 * PANEL),
                            );
                        }
                    }
                    unsafe {
                        let j0 = ph;
                        let j1 = ph + stride;
                        let p_ptr = payload.as_ptr();
                        let w_ptr = w_scratch.as_mut_ptr();
                        let mut ch = 0usize;
                        while ch + 6 <= out_c {
                            for r in 0..6 {
                                let row = p_ptr.add((ch + r) * row_bytes);
                                let dst_r = w_ptr.add(r * width2);
                                if w.kind == Kind::F32 {
                                    std::ptr::copy_nonoverlapping(row.add(j0 * tap_bytes).cast::<f32>(), dst_r, in_c);
                                    std::ptr::copy_nonoverlapping(row.add(j1 * tap_bytes).cast::<f32>(), dst_r.add(in_c), in_c);
                                } else {
                                    unpack_row_avx2(w.kind, row.add(j0 * tap_bytes), in_c, dst_r);
                                    unpack_row_avx2(w.kind, row.add(j1 * tap_bytes), in_c, dst_r.add(in_c));
                                }
                            }
                            let b6 = match bias {
                                Some(b) => [b[ch], b[ch + 1], b[ch + 2], b[ch + 3], b[ch + 4], b[ch + 5]],
                                None => [0.0; 6],
                            };
                            for p in 0..bp {
                                micro_6x16(
                                    panels_buf.as_ptr().add(p * width2 * PANEL),
                                    w_ptr,
                                    w_ptr.add(width2),
                                    w_ptr.add(2 * width2),
                                    w_ptr.add(3 * width2),
                                    w_ptr.add(4 * width2),
                                    w_ptr.add(5 * width2),
                                    width2,
                                    b6,
                                    tmp_out.as_mut_ptr().add(p * PANEL * out_c),
                                    out_c,
                                    ch,
                                    l4[p],
                                );
                            }
                            ch += 6;
                        }
                        while ch < out_c {
                            let row = p_ptr.add(ch * row_bytes);
                            if w.kind == Kind::F32 {
                                std::ptr::copy_nonoverlapping(row.add(j0 * tap_bytes).cast::<f32>(), w_ptr, in_c);
                                std::ptr::copy_nonoverlapping(row.add(j1 * tap_bytes).cast::<f32>(), w_ptr.add(in_c), in_c);
                            } else {
                                unpack_row_avx2(w.kind, row.add(j0 * tap_bytes), in_c, w_ptr);
                                unpack_row_avx2(w.kind, row.add(j1 * tap_bytes), in_c, w_ptr.add(in_c));
                            }
                            let b0 = bias.map_or(0.0, |b| b[ch]);
                            for p in 0..bp {
                                micro_1x16(
                                    panels_buf.as_ptr().add(p * width2 * PANEL),
                                    w_ptr,
                                    width2,
                                    b0,
                                    tmp_out.as_mut_ptr().add(p * PANEL * out_c),
                                    out_c,
                                    ch,
                                    l4[p],
                                );
                            }
                            ch += 1;
                        }
                        let out_base = out_ptr_usize as *mut f32;
                        for p in 0..bp {
                            let m_start = (local_p + p) * PANEL;
                            let lanes = l4[p];
                            let src_p = tmp_out.as_ptr().add(p * PANEL * out_c);
                            for lane in 0..lanes {
                                let t_dst = first_t_out + (m_start + lane) * stride;
                                std::ptr::copy_nonoverlapping(
                                    src_p.add(lane * out_c),
                                    out_base.add(t_dst * out_c),
                                    out_c,
                                );
                            }
                        }
                    }
                    cur_gp += bp;
                }
            });
        });
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pack_2tap_panel16(
        x: &[f32],
        t_in: usize,
        in_c: usize,
        stride: usize,
        padding: usize,
        first_t_out: usize,
        m_start: usize,
        lanes: usize,
        dst: *mut f32,
    ) {
        let zero = _mm256_setzero_ps();
        let x_ptr = x.as_ptr();
        for tap_idx in 0..2 {
            let mut ptrs: [*const f32; PANEL] = [std::ptr::null(); PANEL];
            for lane in 0..lanes {
                let t_dst = first_t_out + (m_start + lane) * stride;
                let q = ((t_dst + padding) / stride) as isize - tap_idx as isize;
                if q >= 0 && (q as usize) < t_in {
                    ptrs[lane] = x_ptr.add(q as usize * in_c);
                }
            }
            let tap_dst = dst.add(tap_idx * in_c * PANEL);
            let mut c = 0usize;
            while c + 8 <= in_c {
                let mut r_lo = [zero; 8];
                let mut r_hi = [zero; 8];
                for lane in 0..8 {
                    if !ptrs[lane].is_null() {
                        r_lo[lane] = _mm256_loadu_ps(ptrs[lane].add(c));
                    }
                }
                for lane in 0..8 {
                    if !ptrs[8 + lane].is_null() {
                        r_hi[lane] = _mm256_loadu_ps(ptrs[8 + lane].add(c));
                    }
                }
                let cdst = tap_dst.add(c * PANEL);
                transpose_8x8_into_panel16(r_lo, cdst, 0);
                transpose_8x8_into_panel16(r_hi, cdst, 8);
                c += 8;
            }
        }
    }

    /// Vectorized AVX2+FMA `FiLM + Snake`: `y = g1*x + beta`, `out = y + sin²(alpha*y)*inv_alpha`.
    /// Uses signless Cody-Waite reduction mod π + degree-11 minimax polynomial (`< 2e-7` error).
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn film_snake_chunk_avx2(
        src_chunk: &[f32],
        dst_chunk: &mut [f32],
        channels: usize,
        g1: &[f32],
        beta: &[f32],
        alpha: &[f32],
        inv_alpha: &[f32],
    ) {
        let inv_pi = _mm256_set1_ps(std::f32::consts::FRAC_1_PI);
        // Exact 3-part Cody-Waite split of π: 3.140625 + 9.675026e-4 + 1.509958e-7 = π
        let pi_hi = _mm256_set1_ps(3.140625f32);
        let pi_mid = _mm256_set1_ps(9.675026e-4f32);
        let pi_lo = _mm256_set1_ps(1.509958e-7f32);
        let one = _mm256_set1_ps(1.0f32);
        let c3 = _mm256_set1_ps(-1.6666667e-1f32);
        let c5 = _mm256_set1_ps(8.333333e-3f32);
        let c7 = _mm256_set1_ps(-1.984127e-4f32);
        let c9 = _mm256_set1_ps(2.755732e-6f32);
        let c11 = _mm256_set1_ps(-2.505211e-8f32);

        let frames = dst_chunk.len() / channels;
        for f in 0..frames {
            let sp = src_chunk.as_ptr().add(f * channels);
            let dp = dst_chunk.as_mut_ptr().add(f * channels);
            let mut c = 0usize;
            while c + 8 <= channels {
                let xv = _mm256_loadu_ps(sp.add(c));
                let gv = _mm256_loadu_ps(g1.as_ptr().add(c));
                let bv = _mm256_loadu_ps(beta.as_ptr().add(c));
                let av = _mm256_loadu_ps(alpha.as_ptr().add(c));
                let iav = _mm256_loadu_ps(inv_alpha.as_ptr().add(c));

                let y = _mm256_fmadd_ps(gv, xv, bv);
                let z = _mm256_mul_ps(av, y);
                // Signless reduction to [-π/2, π/2] (since sin²(-r) == sin²(r)!)
                let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm256_mul_ps(z, inv_pi),
                );
                let mut r = _mm256_fnmadd_ps(k, pi_hi, z);
                r = _mm256_fnmadd_ps(k, pi_mid, r);
                r = _mm256_fnmadd_ps(k, pi_lo, r);

                let r2 = _mm256_mul_ps(r, r);
                let mut poly = _mm256_fmadd_ps(c11, r2, c9);
                poly = _mm256_fmadd_ps(poly, r2, c7);
                poly = _mm256_fmadd_ps(poly, r2, c5);
                poly = _mm256_fmadd_ps(poly, r2, c3);
                poly = _mm256_fmadd_ps(poly, r2, one);
                let s = _mm256_mul_ps(r, poly);
                let s2 = _mm256_mul_ps(s, s);
                let out_v = _mm256_fmadd_ps(s2, iav, y);
                _mm256_storeu_ps(dp.add(c), out_v);
                c += 8;
            }
            while c < channels {
                let y = g1[c] * *sp.add(c) + beta[c];
                let s = (alpha[c] * y).sin();
                *dp.add(c) = y + (s * s) * inv_alpha[c];
                c += 1;
            }
        }
    }
}

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod simd4 {
    use super::*;
    use crate::ops::pool::Pool;

    const PANEL: usize = 8;

    #[inline]
    unsafe fn load4(p: *const f32) -> [f32; 4] {
        [
            *p,
            *p.add(1),
            *p.add(2),
            *p.add(3),
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_panel8(
        x: &[f32],
        t_in: usize,
        in_c: usize,
        k: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        padded: usize,
        t_start: usize,
        lanes: usize,
        dst: &mut [f32],
    ) {
        let logical = k * in_c;
        for tap in 0..k {
            let mut offsets = [usize::MAX; PANEL];
            for lane in 0..lanes {
                let src_t = ((t_start + lane) * stride) as isize + (tap * dilation) as isize - padding as isize;
                if src_t >= 0 && (src_t as usize) < t_in {
                    offsets[lane] = src_t as usize * in_c;
                }
            }
            let base = tap * in_c * PANEL;
            for c in 0..in_c {
                let cdst = &mut dst[base + c * PANEL..base + (c + 1) * PANEL];
                for lane in 0..PANEL {
                    let off = offsets[lane];
                    cdst[lane] = if off != usize::MAX { x[off + c] } else { 0.0 };
                }
            }
        }
        if padded > logical {
            dst[logical * PANEL..padded * PANEL].fill(0.0);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn micro_4x8(
        panel: *const f32,
        w: [*const f32; 4],
        width: usize,
        bias: [f32; 4],
        out_base: *mut f32,
        out_c: usize,
        ch_off: usize,
        lanes: usize,
    ) {
        let mut l0 = vdupq_n_f32(bias[0]);
        let mut h0 = l0;
        let mut l1 = vdupq_n_f32(bias[1]);
        let mut h1 = l1;
        let mut l2 = vdupq_n_f32(bias[2]);
        let mut h2 = l2;
        let mut l3 = vdupq_n_f32(bias[3]);
        let mut h3 = l3;
        for k in 0..width {
            let xp = panel.add(k * PANEL);
            let x0 = vld1q_f32(xp);
            let x1 = vld1q_f32(xp.add(4));
            let c0 = vdupq_n_f32(*w[0].add(k));
            l0 = vfmaq_f32(l0, c0, x0);
            h0 = vfmaq_f32(h0, c0, x1);
            let c1 = vdupq_n_f32(*w[1].add(k));
            l1 = vfmaq_f32(l1, c1, x0);
            h1 = vfmaq_f32(h1, c1, x1);
            let c2 = vdupq_n_f32(*w[2].add(k));
            l2 = vfmaq_f32(l2, c2, x0);
            h2 = vfmaq_f32(h2, c2, x1);
            let c3 = vdupq_n_f32(*w[3].add(k));
            l3 = vfmaq_f32(l3, c3, x0);
            h3 = vfmaq_f32(h3, c3, x1);
        }
        let mut tmp = [[0.0f32; PANEL]; 4];
        vst1q_f32(tmp[0].as_mut_ptr(), l0);
        vst1q_f32(tmp[0].as_mut_ptr().add(4), h0);
        vst1q_f32(tmp[1].as_mut_ptr(), l1);
        vst1q_f32(tmp[1].as_mut_ptr().add(4), h1);
        vst1q_f32(tmp[2].as_mut_ptr(), l2);
        vst1q_f32(tmp[2].as_mut_ptr().add(4), h2);
        vst1q_f32(tmp[3].as_mut_ptr(), l3);
        vst1q_f32(tmp[3].as_mut_ptr().add(4), h3);
        for lane in 0..lanes {
            let dst = out_base.add(lane * out_c + ch_off);
            *dst = tmp[0][lane];
            *dst.add(1) = tmp[1][lane];
            *dst.add(2) = tmp[2][lane];
            *dst.add(3) = tmp[3][lane];
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    unsafe fn f32x4_madd(a: v128, b: v128, c: v128) -> v128 {
        #[cfg(target_feature = "relaxed-simd")]
        {
            f32x4_relaxed_madd(a, b, c)
        }
        #[cfg(not(target_feature = "relaxed-simd"))]
        {
            f32x4_add(c, f32x4_mul(a, b))
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[allow(clippy::too_many_arguments)]
    unsafe fn micro_4x8(
        panel: *const f32,
        w: [*const f32; 4],
        width: usize,
        bias: [f32; 4],
        out_base: *mut f32,
        out_c: usize,
        ch_off: usize,
        lanes: usize,
    ) {
        let mut l0 = f32x4_splat(bias[0]);
        let mut h0 = l0;
        let mut l1 = f32x4_splat(bias[1]);
        let mut h1 = l1;
        let mut l2 = f32x4_splat(bias[2]);
        let mut h2 = l2;
        let mut l3 = f32x4_splat(bias[3]);
        let mut h3 = l3;
        for k in 0..width {
            let xp = panel.add(k * PANEL);
            let x0 = v128_load(xp.cast());
            let x1 = v128_load(xp.add(4).cast());
            let c0 = f32x4_splat(*w[0].add(k));
            l0 = f32x4_madd(c0, x0, l0);
            h0 = f32x4_madd(c0, x1, h0);
            let c1 = f32x4_splat(*w[1].add(k));
            l1 = f32x4_madd(c1, x0, l1);
            h1 = f32x4_madd(c1, x1, h1);
            let c2 = f32x4_splat(*w[2].add(k));
            l2 = f32x4_madd(c2, x0, l2);
            h2 = f32x4_madd(c2, x1, h2);
            let c3 = f32x4_splat(*w[3].add(k));
            l3 = f32x4_madd(c3, x0, l3);
            h3 = f32x4_madd(c3, x1, h3);
        }
        let mut tmp = [[0.0f32; PANEL]; 4];
        v128_store(tmp[0].as_mut_ptr().cast(), l0);
        v128_store(tmp[0].as_mut_ptr().add(4).cast(), h0);
        v128_store(tmp[1].as_mut_ptr().cast(), l1);
        v128_store(tmp[1].as_mut_ptr().add(4).cast(), h1);
        v128_store(tmp[2].as_mut_ptr().cast(), l2);
        v128_store(tmp[2].as_mut_ptr().add(4).cast(), h2);
        v128_store(tmp[3].as_mut_ptr().cast(), l3);
        v128_store(tmp[3].as_mut_ptr().add(4).cast(), h3);
        for lane in 0..lanes {
            let dst = out_base.add(lane * out_c + ch_off);
            *dst = tmp[0][lane];
            *dst.add(1) = tmp[1][lane];
            *dst.add(2) = tmp[2][lane];
            *dst.add(3) = tmp[3][lane];
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv1d_tiled_4x8(
        pool: &mut Pool,
        payload: &[u8],
        w: WeightRef,
        bias: Option<&[f32]>,
        x: &[f32],
        t_in: usize,
        in_c: usize,
        k: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        t_out: usize,
        out: &mut [f32],
    ) {
        let _ = load4;
        let out_c = w.rows;
        let padded = w.stored_width;
        let width_used = if w.kind == Kind::F32 { w.logical_width } else { padded };
        let row_bytes = w.row_bytes;
        let n_panels = t_out.div_ceil(PANEL);
        let panel_bytes = padded * PANEL * std::mem::size_of::<f32>();
        let block_panels = (192 * 1024 / panel_bytes.max(1)).clamp(1, 4);
        let work = t_out.saturating_mul(out_c).saturating_mul(w.logical_width);
        let out_ptr_usize = out.as_mut_ptr() as usize;

        pool.parallel_ranges(n_panels, work, |p_start, p_end| {
            let max_bp = block_panels.min(p_end - p_start);
            let mut panels_buf = vec![0.0f32; max_bp * padded * PANEL];
            let mut w_scratch = vec![0.0f32; 4 * padded];
            let mut p0 = p_start;
            while p0 < p_end {
                let bp = (p_end - p0).min(block_panels);
                let mut lanes_arr = [0usize; 4];
                for p in 0..bp {
                    let t_start = (p0 + p) * PANEL;
                    let lanes = PANEL.min(t_out - t_start);
                    lanes_arr[p] = lanes;
                    pack_panel8(
                        x,
                        t_in,
                        in_c,
                        k,
                        stride,
                        padding,
                        dilation,
                        padded,
                        t_start,
                        lanes,
                        &mut panels_buf[p * padded * PANEL..(p + 1) * padded * PANEL],
                    );
                }
                let out_blk = unsafe { (out_ptr_usize as *mut f32).add(p0 * PANEL * out_c) };
                let mut ch = 0usize;
                while ch + 4 <= out_c {
                    for r in 0..4 {
                        let row_slice = &payload[(ch + r) * row_bytes..(ch + r + 1) * row_bytes];
                        crate::ops::dot::unpack(w.kind, row_slice, &mut w_scratch[r * padded..(r + 1) * padded]);
                    }
                    let wp = [
                        w_scratch.as_ptr(),
                        unsafe { w_scratch.as_ptr().add(padded) },
                        unsafe { w_scratch.as_ptr().add(2 * padded) },
                        unsafe { w_scratch.as_ptr().add(3 * padded) },
                    ];
                    let b4 = match bias {
                        Some(b) => [b[ch], b[ch + 1], b[ch + 2], b[ch + 3]],
                        None => [0.0; 4],
                    };
                    for p in 0..bp {
                        unsafe {
                            micro_4x8(
                                panels_buf.as_ptr().add(p * padded * PANEL),
                                wp,
                                width_used,
                                b4,
                                out_blk.add(p * PANEL * out_c),
                                out_c,
                                ch,
                                lanes_arr[p],
                            );
                        }
                    }
                    ch += 4;
                }
                while ch < out_c {
                    let row_slice = &payload[ch * row_bytes..(ch + 1) * row_bytes];
                    crate::ops::dot::unpack(w.kind, row_slice, &mut w_scratch[..padded]);
                    let b0 = bias.map_or(0.0, |b| b[ch]);
                    for p in 0..bp {
                        let pan = &panels_buf[p * padded * PANEL..(p + 1) * padded * PANEL];
                        for lane in 0..lanes_arr[p] {
                            let mut acc = b0;
                            for kk in 0..width_used {
                                acc += w_scratch[kk] * pan[kk * PANEL + lane];
                            }
                            unsafe { *out_blk.add((p * PANEL + lane) * out_c + ch) = acc };
                        }
                    }
                    ch += 1;
                }
                p0 += bp;
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv_transpose1d_2tap_4x8(
        pool: &mut Pool,
        payload: &[u8],
        w: WeightRef,
        bias: Option<&[f32]>,
        x: &[f32],
        t_in: usize,
        in_c: usize,
        stride: usize,
        padding: usize,
        t_out: usize,
        out: &mut [f32],
    ) {
        let out_c = w.rows;
        let width2 = 2 * in_c;
        let tap_bytes = w.kind.row_bytes(in_c);
        let row_bytes = w.row_bytes;
        let out_ptr_usize = out.as_mut_ptr() as usize;
        let work = t_out.saturating_mul(out_c).saturating_mul(width2);

        let mut phase_info = [(0usize, 0usize, 0usize); 16];
        let mut total_panels = 0usize;
        for ph in 0..stride {
            let first_t_out = (ph + stride - (padding % stride)) % stride;
            let m_count = if first_t_out < t_out {
                (t_out - 1 - first_t_out) / stride + 1
            } else {
                0
            };
            let np = m_count.div_ceil(PANEL);
            phase_info[ph] = (first_t_out, m_count, np);
            total_panels += np;
        }
        if total_panels == 0 {
            return;
        }

        pool.parallel_ranges(total_panels, work, |gp_start, gp_end| {
            let mut panels_buf = vec![0.0f32; 4 * width2 * PANEL];
            let mut w_scratch = vec![0.0f32; 4 * width2];
            let mut tmp_out = vec![0.0f32; 4 * PANEL * out_c];

            let mut cur_gp = gp_start;
            while cur_gp < gp_end {
                let mut acc = 0usize;
                let mut ph = 0usize;
                let mut local_p = 0usize;
                for p in 0..stride {
                    let np = phase_info[p].2;
                    if cur_gp < acc + np {
                        ph = p;
                        local_p = cur_gp - acc;
                        break;
                    }
                    acc += np;
                }
                let (first_t_out, m_count, np) = phase_info[ph];
                let bp = (np - local_p).min(gp_end - cur_gp).min(4);
                let mut l4 = [0usize; 4];
                for p in 0..bp {
                    let m_start = (local_p + p) * PANEL;
                    let lanes = PANEL.min(m_count - m_start);
                    l4[p] = lanes;
                    let dst = &mut panels_buf[p * width2 * PANEL..(p + 1) * width2 * PANEL];
                    for tap_idx in 0..2 {
                        let tap_off = tap_idx * in_c * PANEL;
                        for lane in 0..PANEL {
                            if lane < lanes {
                                let t_dst = first_t_out + (m_start + lane) * stride;
                                let q = ((t_dst + padding) / stride) as isize - tap_idx as isize;
                                if q >= 0 && (q as usize) < t_in {
                                    let src = &x[(q as usize) * in_c..(q as usize + 1) * in_c];
                                    for c in 0..in_c {
                                        dst[tap_off + c * PANEL + lane] = src[c];
                                    }
                                } else {
                                    for c in 0..in_c {
                                        dst[tap_off + c * PANEL + lane] = 0.0;
                                    }
                                }
                            } else {
                                for c in 0..in_c {
                                    dst[tap_off + c * PANEL + lane] = 0.0;
                                }
                            }
                        }
                    }
                }
                let j0 = ph;
                let j1 = ph + stride;
                let mut ch = 0usize;
                while ch + 4 <= out_c {
                    for r in 0..4 {
                        let base = (ch + r) * row_bytes;
                        crate::ops::dot::unpack(
                            w.kind,
                            &payload[base + j0 * tap_bytes..base + (j0 + 1) * tap_bytes],
                            &mut w_scratch[r * width2..r * width2 + in_c],
                        );
                        crate::ops::dot::unpack(
                            w.kind,
                            &payload[base + j1 * tap_bytes..base + (j1 + 1) * tap_bytes],
                            &mut w_scratch[r * width2 + in_c..(r + 1) * width2],
                        );
                    }
                    let wp = [
                        w_scratch.as_ptr(),
                        unsafe { w_scratch.as_ptr().add(width2) },
                        unsafe { w_scratch.as_ptr().add(2 * width2) },
                        unsafe { w_scratch.as_ptr().add(3 * width2) },
                    ];
                    let b4 = match bias {
                        Some(b) => [b[ch], b[ch + 1], b[ch + 2], b[ch + 3]],
                        None => [0.0; 4],
                    };
                    for p in 0..bp {
                        unsafe {
                            micro_4x8(
                                panels_buf.as_ptr().add(p * width2 * PANEL),
                                wp,
                                width2,
                                b4,
                                tmp_out.as_mut_ptr().add(p * PANEL * out_c),
                                out_c,
                                ch,
                                l4[p],
                            );
                        }
                    }
                    ch += 4;
                }
                while ch < out_c {
                    let base = ch * row_bytes;
                    crate::ops::dot::unpack(
                        w.kind,
                        &payload[base + j0 * tap_bytes..base + (j0 + 1) * tap_bytes],
                        &mut w_scratch[..in_c],
                    );
                    crate::ops::dot::unpack(
                        w.kind,
                        &payload[base + j1 * tap_bytes..base + (j1 + 1) * tap_bytes],
                        &mut w_scratch[in_c..width2],
                    );
                    let b0 = bias.map_or(0.0, |b| b[ch]);
                    for p in 0..bp {
                        let pan = &panels_buf[p * width2 * PANEL..(p + 1) * width2 * PANEL];
                        for lane in 0..l4[p] {
                            let mut acc = b0;
                            for kk in 0..width2 {
                                acc += w_scratch[kk] * pan[kk * PANEL + lane];
                            }
                            tmp_out[(p * PANEL + lane) * out_c + ch] = acc;
                        }
                    }
                    ch += 1;
                }
                unsafe {
                    let out_base = out_ptr_usize as *mut f32;
                    for p in 0..bp {
                        let m_start = (local_p + p) * PANEL;
                        let lanes = l4[p];
                        let src_p = tmp_out.as_ptr().add(p * PANEL * out_c);
                        for lane in 0..lanes {
                            let t_dst = first_t_out + (m_start + lane) * stride;
                            std::ptr::copy_nonoverlapping(
                                src_p.add(lane * out_c),
                                out_base.add(t_dst * out_c),
                                out_c,
                            );
                        }
                    }
                }
                cur_gp += bp;
            }
        });
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn film_snake_chunk_neon(
        src_chunk: &[f32],
        dst_chunk: &mut [f32],
        channels: usize,
        g1: &[f32],
        beta: &[f32],
        alpha: &[f32],
        inv_alpha: &[f32],
    ) {
        let inv_pi = vdupq_n_f32(std::f32::consts::FRAC_1_PI);
        let pi_hi = vdupq_n_f32(3.140625f32);
        let pi_mid = vdupq_n_f32(9.675026e-4f32);
        let pi_lo = vdupq_n_f32(1.509958e-7f32);
        let one = vdupq_n_f32(1.0f32);
        let c3 = vdupq_n_f32(-1.6666667e-1f32);
        let c5 = vdupq_n_f32(8.333333e-3f32);
        let c7 = vdupq_n_f32(-1.984127e-4f32);
        let c9 = vdupq_n_f32(2.755732e-6f32);
        let c11 = vdupq_n_f32(-2.505211e-8f32);
        let frames = dst_chunk.len() / channels;
        for f in 0..frames {
            let sp = src_chunk.as_ptr().add(f * channels);
            let dp = dst_chunk.as_mut_ptr().add(f * channels);
            let mut c = 0usize;
            while c + 4 <= channels {
                let y = vfmaq_f32(vld1q_f32(beta.as_ptr().add(c)), vld1q_f32(g1.as_ptr().add(c)), vld1q_f32(sp.add(c)));
                let z = vmulq_f32(vld1q_f32(alpha.as_ptr().add(c)), y);
                let k = vrndnq_f32(vmulq_f32(z, inv_pi));
                let r = vfmsq_f32(vfmsq_f32(vfmsq_f32(z, k, pi_hi), k, pi_mid), k, pi_lo);
                let r2 = vmulq_f32(r, r);
                let p = vfmaq_f32(one, r2, vfmaq_f32(c3, r2, vfmaq_f32(c5, r2, vfmaq_f32(c7, r2, vfmaq_f32(c9, r2, c11)))));
                let s = vmulq_f32(r, p);
                vst1q_f32(dp.add(c), vfmaq_f32(y, vmulq_f32(s, s), vld1q_f32(inv_alpha.as_ptr().add(c))));
                c += 4;
            }
            while c < channels {
                let y = g1[c] * *sp.add(c) + beta[c];
                let s = (alpha[c] * y).sin();
                *dp.add(c) = y + (s * s) * inv_alpha[c];
                c += 1;
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub(super) unsafe fn film_snake_chunk_wasm(
        src_chunk: &[f32],
        dst_chunk: &mut [f32],
        channels: usize,
        g1: &[f32],
        beta: &[f32],
        alpha: &[f32],
        inv_alpha: &[f32],
    ) {
        let inv_pi = f32x4_splat(std::f32::consts::FRAC_1_PI);
        let pi_hi = f32x4_splat(3.140625f32);
        let pi_mid = f32x4_splat(9.675026e-4f32);
        let pi_lo = f32x4_splat(1.509958e-7f32);
        let one = f32x4_splat(1.0f32);
        let c3 = f32x4_splat(-1.6666667e-1f32);
        let c5 = f32x4_splat(8.333333e-3f32);
        let c7 = f32x4_splat(-1.984127e-4f32);
        let c9 = f32x4_splat(2.755732e-6f32);
        let c11 = f32x4_splat(-2.505211e-8f32);
        let frames = dst_chunk.len() / channels;
        for f in 0..frames {
            let sp = src_chunk.as_ptr().add(f * channels);
            let dp = dst_chunk.as_mut_ptr().add(f * channels);
            let mut c = 0usize;
            while c + 4 <= channels {
                let y = f32x4_madd(v128_load(g1.as_ptr().add(c).cast()), v128_load(sp.add(c).cast()), v128_load(beta.as_ptr().add(c).cast()));
                let z = f32x4_mul(v128_load(alpha.as_ptr().add(c).cast()), y);
                let k = f32x4_nearest(f32x4_mul(z, inv_pi));
                let mut r = f32x4_sub(z, f32x4_mul(k, pi_hi));
                r = f32x4_sub(r, f32x4_mul(k, pi_mid));
                r = f32x4_sub(r, f32x4_mul(k, pi_lo));
                let r2 = f32x4_mul(r, r);
                let mut p = f32x4_madd(c11, r2, c9);
                p = f32x4_madd(p, r2, c7);
                p = f32x4_madd(p, r2, c5);
                p = f32x4_madd(p, r2, c3);
                p = f32x4_madd(p, r2, one);
                let s = f32x4_mul(r, p);
                v128_store(dp.add(c).cast(), f32x4_madd(f32x4_mul(s, s), v128_load(inv_alpha.as_ptr().add(c).cast()), y));
                c += 4;
            }
            while c < channels {
                let y = g1[c] * *sp.add(c) + beta[c];
                let s = (alpha[c] * y).sin();
                *dp.add(c) = y + (s * s) * inv_alpha[c];
                c += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn film_snake_simd_matches_scalar_libm_across_wide_range() {
        let mut kernels = Kernels::new(4);
        let channels = 131; // non-multiple of 8 to cover SIMD + tail
        let frames = 200;
        let mut x = vec![0.0f32; frames * channels];
        let mut gamma = vec![0.0f32; channels];
        let mut beta = vec![0.0f32; channels];
        let mut alpha = vec![0.0f32; channels];
        for c in 0..channels {
            gamma[c] = ((c as f32 * 0.13).sin()) * 0.5;
            beta[c] = ((c as f32 * 0.27).cos()) * 0.3;
            alpha[c] = 0.2 + ((c % 17) as f32) * 0.7;
        }
        for i in 0..x.len() {
            x[i] = ((i as f32 * 0.037).sin()) * 40.0; // |alpha*y| up to ~500
        }
        let mut got = vec![0.0f32; x.len()];
        fused_film_snake_parallel(&mut kernels, &x, channels, &gamma, &beta, &alpha, &mut got);

        let mut max_err = 0.0f32;
        for f in 0..frames {
            for c in 0..channels {
                let idx = f * channels + c;
                let y = (1.0 + gamma[c]) * x[idx] + beta[c];
                let s = (alpha[c] * y).sin();
                let exp = y + (s * s) / alpha[c];
                max_err = max_err.max((got[idx] - exp).abs());
            }
        }
        assert!(max_err < 2e-5, "max_err = {max_err}");
    }
}
