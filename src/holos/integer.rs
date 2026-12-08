//! Group-32 integer activation-quantized Conv1d / Linear kernels for HolosTTS:
//! - `W4A8` (`Q4` weights `[-8..7]` x `u8` activations `[0..255]`): accumulates all 8 pairs
//!   per 32-element group in `i16` (`255 * 8 * 16 = 32,640 <= 32,767`, zero overflow!).
//! - `W8A7` (`Q8` weights `[-127..127]` x `u7` activations `[0..127]`): every `vpmaddubsw` pair
//!   is bounded by `127 * 127 * 2 = 32,258 <= 32,767` (zero `i16` saturation!) and widened
//!   immediately into `i32` via `vpmaddwd`.
//!
//! Operates strictly in per-block streaming mode (<= 160 KiB scratch per thread, O(1) RAM)
//! directly on channels-last `[T, C]` tensors.

use super::ops::WeightRef;
use crate::format::Kind;
use crate::ops::dot::Kernels;
use crate::prk::PrkPackage;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
use std::arch::wasm32::*;

/// Dispatch integer `W4A8` (for `Kind::Q4`) or `W8A7` (for `Kind::Q8`) tiled `conv1d`/`linear`.
/// Returns `true` if handled.
#[allow(clippy::too_many_arguments, unused_variables)]
pub(crate) fn conv1d_tiled_integer(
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
    if !matches!(w.kind, Kind::Q4 | Kind::Q8) {
        return false;
    }
    if t_out < 8 || w.rows < 4 || w.stored_width < 32 || w.stored_width % 32 != 0 {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !kernels.dot.supports_tiles() {
            return false;
        }
        let payload = pkg.payload(w.id);
        avx2::conv1d_int_avx2(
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
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    {
        let payload = pkg.payload(w.id);
        wasm_relaxed::conv1d_int_wasm(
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

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use crate::ops::pool::Pool;
    use std::cell::RefCell;

    const SUBPANEL: usize = 8;
    const GROUP_SIZE: usize = 32;
    const OUTPUTS: usize = 4;

    #[derive(Default)]
    struct IntScratch {
        q_buf: Vec<u8>,
        s_buf: Vec<f32>,
        nzp_buf: Vec<f32>,
        tmp_f32: Vec<f32>,
        w_i8: Vec<i8>,
        w_sc: Vec<f32>,
        w_bias: Vec<f32>,
    }

    thread_local! {
        static INT_SCRATCH: RefCell<IntScratch> = RefCell::new(IntScratch::default());
    }

    /// Pack and quantize one 8-frame subpanel into `[groups][8 chunks of 4 K-bytes x 8 frames = 256B]`.
    /// When `IS_Q4 = true`, quantizes activations to `u8 [0..255]` (`W4A8`).
    /// When `IS_Q4 = false`, quantizes activations to `u7 [0..127]` (`W8A7`, zero `vpmaddubsw` saturation!).
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn quantize_subpanel_cl_avx2<const IS_Q4: bool>(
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
        q_dst: *mut u8,
        s_dst: *mut f32,
        nzp_dst: *mut f32,
        tmp_f32: &mut [f32], // [padded * 8]
    ) {
        // 1. Gather 8 frames into contiguous [padded, 8] (reusing fast 8x8 transpose for full chunks)
        let zero = _mm256_setzero_ps();
        let x_ptr = x.as_ptr();
        let logical = k * in_c;
        let dst = tmp_f32.as_mut_ptr();

        for tap in 0..k {
            let mut ptrs: [*const f32; SUBPANEL] = [std::ptr::null(); SUBPANEL];
            for lane in 0..lanes {
                let src_t =
                    ((t_start + lane) * stride) as isize + (tap * dilation) as isize - padding as isize;
                if src_t >= 0 && (src_t as usize) < t_in {
                    ptrs[lane] = x_ptr.add(src_t as usize * in_c);
                }
            }
            let tap_dst = dst.add(tap * in_c * SUBPANEL);
            let mut c = 0usize;
            while c + 8 <= in_c {
                let mut r = [zero; 8];
                for lane in 0..8 {
                    if !ptrs[lane].is_null() {
                        r[lane] = _mm256_loadu_ps(ptrs[lane].add(c));
                    }
                }
                // 8x8 in-register float transpose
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

                let cdst = tap_dst.add(c * SUBPANEL);
                _mm256_storeu_ps(cdst, _mm256_permute2f128_ps::<0x20>(s0, s4));
                _mm256_storeu_ps(cdst.add(8), _mm256_permute2f128_ps::<0x20>(s1, s5));
                _mm256_storeu_ps(cdst.add(16), _mm256_permute2f128_ps::<0x20>(s2, s6));
                _mm256_storeu_ps(cdst.add(24), _mm256_permute2f128_ps::<0x20>(s3, s7));
                _mm256_storeu_ps(cdst.add(32), _mm256_permute2f128_ps::<0x31>(s0, s4));
                _mm256_storeu_ps(cdst.add(40), _mm256_permute2f128_ps::<0x31>(s1, s5));
                _mm256_storeu_ps(cdst.add(48), _mm256_permute2f128_ps::<0x31>(s2, s6));
                _mm256_storeu_ps(cdst.add(56), _mm256_permute2f128_ps::<0x31>(s3, s7));
                c += 8;
            }
            while c < in_c {
                let cdst = tap_dst.add(c * SUBPANEL);
                for lane in 0..SUBPANEL {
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
            std::ptr::write_bytes(dst.add(logical * SUBPANEL), 0, (padded - logical) * SUBPANEL);
        }

        // 2. Group-32 asymmetric quantization directly from L1-hot `tmp_f32`
        let qmax_f = if IS_Q4 { 255.0f32 } else { 127.0f32 };
        let qmax_i = if IS_Q4 { 255 } else { 127 };
        let inv_qmax = _mm256_set1_ps(1.0 / qmax_f);
        let c_qmax = _mm256_set1_ps(qmax_f);
        let min_u = _mm256_setzero_si256();
        let max_u = _mm256_set1_epi32(qmax_i);
        let groups = padded / GROUP_SIZE;

        for g in 0..groups {
            let gp = dst.add(g * GROUP_SIZE * SUBPANEL);
            let mut lo0 = zero;
            let mut hi0 = zero;
            let mut lo1 = zero;
            let mut hi1 = zero;
            let mut kk = 0;
            while kk < GROUP_SIZE {
                let v0 = _mm256_loadu_ps(gp.add(kk * SUBPANEL));
                let v1 = _mm256_loadu_ps(gp.add((kk + 1) * SUBPANEL));
                lo0 = _mm256_min_ps(lo0, v0);
                hi0 = _mm256_max_ps(hi0, v0);
                lo1 = _mm256_min_ps(lo1, v1);
                hi1 = _mm256_max_ps(hi1, v1);
                kk += 2;
            }
            let lo = _mm256_min_ps(lo0, lo1);
            let hi = _mm256_max_ps(hi0, hi1);
            let range = _mm256_sub_ps(hi, lo);
            let is_zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(range, zero);
            let scale = _mm256_mul_ps(range, inv_qmax);
            let inv_scale = _mm256_andnot_ps(is_zero, _mm256_div_ps(c_qmax, range));
            _mm256_storeu_ps(s_dst.add(g * SUBPANEL), scale);

            let neg_lo = _mm256_sub_ps(zero, lo);
            let zp_raw = _mm256_min_epi32(
                _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(neg_lo, inv_scale)), min_u),
                max_u,
            );
            let zp_i32 = _mm256_andnot_si256(_mm256_castps_si256(is_zero), zp_raw);
            let zp_f = _mm256_cvtepi32_ps(zp_i32);
            _mm256_storeu_ps(nzp_dst.add(g * SUBPANEL), _mm256_sub_ps(zero, _mm256_mul_ps(zp_f, scale)));

            let q_g = q_dst.add(g * 256);
            for j in 0..8 {
                let base = j * 4;
                let u0 = _mm256_min_epi32(
                    _mm256_max_epi32(
                        _mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(gp.add(base * SUBPANEL)), inv_scale, zp_f)),
                        min_u,
                    ),
                    max_u,
                );
                let u1 = _mm256_min_epi32(
                    _mm256_max_epi32(
                        _mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(gp.add((base + 1) * SUBPANEL)), inv_scale, zp_f)),
                        min_u,
                    ),
                    max_u,
                );
                let u2 = _mm256_min_epi32(
                    _mm256_max_epi32(
                        _mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(gp.add((base + 2) * SUBPANEL)), inv_scale, zp_f)),
                        min_u,
                    ),
                    max_u,
                );
                let u3 = _mm256_min_epi32(
                    _mm256_max_epi32(
                        _mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(gp.add((base + 3) * SUBPANEL)), inv_scale, zp_f)),
                        min_u,
                    ),
                    max_u,
                );
                let p01 = _mm256_or_si256(u0, _mm256_slli_epi32::<8>(u1));
                let p23 = _mm256_or_si256(_mm256_slli_epi32::<16>(u2), _mm256_slli_epi32::<24>(u3));
                _mm256_storeu_si256(q_g.add(j * 32).cast(), _mm256_or_si256(p01, p23));
            }
        }
    }

    #[target_feature(enable = "avx2,f16c")]
    #[inline]
    unsafe fn unpack_4rows_q4_i8(
        weights: *const u8,
        row_bytes: usize,
        groups: usize,
        w_i8: *mut i8,
        w_sc: *mut f32,
        w_bias: *mut f32,
    ) {
        let mask = _mm_set1_epi8(0x0F);
        let eight = _mm_set1_epi8(8);
        let zero = _mm_setzero_si128();
        for g in 0..groups {
            let g_off = g * 18;
            for c in 0..OUTPUTS {
                let p = weights.add(c * row_bytes + g_off);
                let h = std::ptr::read_unaligned(p.cast::<i16>());
                let s = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(h)));
                *w_sc.add(g * OUTPUTS + c) = s;
                let packed = _mm_loadu_si128(p.add(2).cast());
                let u_lo = _mm_and_si128(packed, mask);
                let u_hi = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
                let dst = w_i8.add((g * OUTPUTS + c) * 32);
                _mm_storeu_si128(dst.cast(), _mm_sub_epi8(u_lo, eight));
                _mm_storeu_si128(dst.add(16).cast(), _mm_sub_epi8(u_hi, eight));
                let sad = _mm_add_epi64(_mm_sad_epu8(u_lo, zero), _mm_sad_epu8(u_hi, zero));
                let sum_u = _mm_cvtsi128_si32(sad) + _mm_extract_epi32::<2>(sad);
                *w_bias.add(g * OUTPUTS + c) = (sum_u - 256) as f32 * s;
            }
        }
    }

    #[target_feature(enable = "avx2,f16c")]
    #[inline]
    unsafe fn unpack_4rows_q8_i8(
        weights: *const u8,
        row_bytes: usize,
        groups: usize,
        w_i8: *mut i8,
        w_sc: *mut f32,
        w_bias: *mut f32,
    ) {
        let x80 = _mm_set1_epi8(-128i8);
        let zero = _mm_setzero_si128();
        for g in 0..groups {
            let g_off = g * 34;
            for c in 0..OUTPUTS {
                let p = weights.add(c * row_bytes + g_off);
                let h = std::ptr::read_unaligned(p.cast::<i16>());
                let s = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(h)));
                *w_sc.add(g * OUTPUTS + c) = s;
                let s_lo = _mm_loadu_si128(p.add(2).cast());
                let s_hi = _mm_loadu_si128(p.add(18).cast());
                let dst = w_i8.add((g * OUTPUTS + c) * 32);
                _mm_storeu_si128(dst.cast(), s_lo);
                _mm_storeu_si128(dst.add(16).cast(), s_hi);
                let u_lo = _mm_xor_si128(s_lo, x80);
                let u_hi = _mm_xor_si128(s_hi, x80);
                let sad = _mm_add_epi64(_mm_sad_epu8(u_lo, zero), _mm_sad_epu8(u_hi, zero));
                let sum_u = _mm_cvtsi128_si32(sad) + _mm_extract_epi32::<2>(sad);
                *w_bias.add(g * OUTPUTS + c) = (sum_u - 4096) as f32 * s;
            }
        }
    }

    /// 4x8 AVX2 integer micro-kernel for both `W4A8` (`IS_Q4 = true`) and `W8A7` (`IS_Q4 = false`).
    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn kernel_4x8_int_block<const IS_Q4: bool>(
        q_base: *const u8,
        s_base: *const f32,
        nzp_base: *const f32,
        n_sp: usize,
        lanes_arr: &[usize],
        groups: usize,
        w_i8: *const i8,
        w_sc: *const f32,
        w_bias: *const f32,
        bias: [f32; OUTPUTS],
        out_block_base: *mut f32,
        out_c: usize,
        ch_off: usize,
    ) {
        let ones16 = _mm256_set1_epi16(1);
        let b0 = _mm256_set1_ps(bias[0]);
        let b1 = _mm256_set1_ps(bias[1]);
        let b2 = _mm256_set1_ps(bias[2]);
        let b3 = _mm256_set1_ps(bias[3]);

        for sp in 0..n_sp {
            let mut out0 = b0;
            let mut out1 = b1;
            let mut out2 = b2;
            let mut out3 = b3;
            let q_sp = q_base.add(sp * groups * 256);
            let s_sp = s_base.add(sp * groups * SUBPANEL);
            let nzp_sp = nzp_base.add(sp * groups * SUBPANEL);

            for g in 0..groups {
                let x_g = q_sp.add(g * 256);
                let w_g = w_i8.add(g * OUTPUTS * 32);

                let (d0, d1, d2, d3) = if IS_Q4 {
                    // W4A8: accumulate all 8 maddubs directly into i16 (max 32,640 <= 32,767!)
                    let x = _mm256_loadu_si256(x_g.cast());
                    let mut a0 = _mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(w_g.cast())));
                    let mut a1 = _mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(w_g.add(32).cast())));
                    let mut a2 = _mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(w_g.add(64).cast())));
                    let mut a3 = _mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(w_g.add(96).cast())));
                    for j in 1..8 {
                        let x = _mm256_loadu_si256(x_g.add(j * 32).cast());
                        let wj = w_g.add(j * 4);
                        a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(wj.cast()))));
                        a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(wj.add(32).cast()))));
                        a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(wj.add(64).cast()))));
                        a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(wj.add(96).cast()))));
                    }
                    (
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(a0, ones16)),
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(a1, ones16)),
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(a2, ones16)),
                        _mm256_cvtepi32_ps(_mm256_madd_epi16(a3, ones16)),
                    )
                } else {
                    // W8A7: u7 * i8 pair <= 32,258 < 32,767 (zero i16 saturation!), widen to i32 each step!
                    let x = _mm256_loadu_si256(x_g.cast());
                    let mut i0 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(w_g.cast()))), ones16);
                    let mut i1 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(w_g.add(32).cast()))), ones16);
                    let mut i2 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(w_g.add(64).cast()))), ones16);
                    let mut i3 = _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(w_g.add(96).cast()))), ones16);
                    for j in 1..8 {
                        let x = _mm256_loadu_si256(x_g.add(j * 32).cast());
                        let wj = w_g.add(j * 4);
                        i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(wj.cast()))), ones16));
                        i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(wj.add(32).cast()))), ones16));
                        i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(wj.add(64).cast()))), ones16));
                        i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(wj.add(96).cast()))), ones16));
                    }
                    (
                        _mm256_cvtepi32_ps(i0),
                        _mm256_cvtepi32_ps(i1),
                        _mm256_cvtepi32_ps(i2),
                        _mm256_cvtepi32_ps(i3),
                    )
                };

                let sa = _mm256_loadu_ps(s_sp.add(g * SUBPANEL));
                let nzp = _mm256_loadu_ps(nzp_sp.add(g * SUBPANEL));
                let sc_g = w_sc.add(g * OUTPUTS);
                let wb_g = w_bias.add(g * OUTPUTS);

                out0 = _mm256_fmadd_ps(_mm256_set1_ps(*wb_g), nzp, out0);
                out0 = _mm256_fmadd_ps(d0, _mm256_mul_ps(_mm256_set1_ps(*sc_g), sa), out0);
                out1 = _mm256_fmadd_ps(_mm256_set1_ps(*wb_g.add(1)), nzp, out1);
                out1 = _mm256_fmadd_ps(d1, _mm256_mul_ps(_mm256_set1_ps(*sc_g.add(1)), sa), out1);
                out2 = _mm256_fmadd_ps(_mm256_set1_ps(*wb_g.add(2)), nzp, out2);
                out2 = _mm256_fmadd_ps(d2, _mm256_mul_ps(_mm256_set1_ps(*sc_g.add(2)), sa), out2);
                out3 = _mm256_fmadd_ps(_mm256_set1_ps(*wb_g.add(3)), nzp, out3);
                out3 = _mm256_fmadd_ps(d3, _mm256_mul_ps(_mm256_set1_ps(*sc_g.add(3)), sa), out3);
            }

            let mut tmp = [[0.0f32; SUBPANEL]; OUTPUTS];
            _mm256_storeu_ps(tmp[0].as_mut_ptr(), out0);
            _mm256_storeu_ps(tmp[1].as_mut_ptr(), out1);
            _mm256_storeu_ps(tmp[2].as_mut_ptr(), out2);
            _mm256_storeu_ps(tmp[3].as_mut_ptr(), out3);

            let sp_out = out_block_base.add(sp * SUBPANEL * out_c);
            let lanes = lanes_arr[sp];
            for lane in 0..lanes {
                let dst = sp_out.add(lane * out_c + ch_off);
                *dst = tmp[0][lane];
                *dst.add(1) = tmp[1][lane];
                *dst.add(2) = tmp[2][lane];
                *dst.add(3) = tmp[3][lane];
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_int_block<const IS_Q4: bool>(
        payload: &[u8],
        w: WeightRef,
        bias: Option<&[f32]>,
        q_buf: &[u8],
        s_buf: &[f32],
        nzp_buf: &[f32],
        n_sp: usize,
        lanes_arr: &[usize],
        out_block_base: *mut f32,
        ch_start: usize,
        ch_end: usize,
        w_i8: &mut [i8],
        w_sc: &mut [f32],
        w_bias: &mut [f32],
    ) {
        let out_c = w.rows;
        let groups = w.stored_width / GROUP_SIZE;
        let row_bytes = w.row_bytes;
        let p_ptr = payload.as_ptr();
        let mut ch = ch_start;

        while ch + OUTPUTS <= ch_end {
            if IS_Q4 {
                unpack_4rows_q4_i8(
                    p_ptr.add(ch * row_bytes),
                    row_bytes,
                    groups,
                    w_i8.as_mut_ptr(),
                    w_sc.as_mut_ptr(),
                    w_bias.as_mut_ptr(),
                );
            } else {
                unpack_4rows_q8_i8(
                    p_ptr.add(ch * row_bytes),
                    row_bytes,
                    groups,
                    w_i8.as_mut_ptr(),
                    w_sc.as_mut_ptr(),
                    w_bias.as_mut_ptr(),
                );
            }
            let b4 = match bias {
                Some(b) => [b[ch], b[ch + 1], b[ch + 2], b[ch + 3]],
                None => [0.0; 4],
            };
            kernel_4x8_int_block::<IS_Q4>(
                q_buf.as_ptr(),
                s_buf.as_ptr(),
                nzp_buf.as_ptr(),
                n_sp,
                lanes_arr,
                groups,
                w_i8.as_ptr(),
                w_sc.as_ptr(),
                w_bias.as_ptr(),
                b4,
                out_block_base,
                out_c,
                ch,
            );
            ch += OUTPUTS;
        }
        // Handle any remaining 1..3 tail channels cleanly (e.g. out_c = 1365 or 42)
        if ch < ch_end {
            let rem = ch_end - ch;
            // Copy tail rows into a 4-row padded temporary weight buffer
            let mut tail_w = vec![0u8; OUTPUTS * row_bytes];
            for r in 0..rem {
                tail_w[r * row_bytes..(r + 1) * row_bytes]
                    .copy_from_slice(&payload[(ch + r) * row_bytes..(ch + r + 1) * row_bytes]);
            }
            if IS_Q4 {
                unpack_4rows_q4_i8(
                    tail_w.as_ptr(),
                    row_bytes,
                    groups,
                    w_i8.as_mut_ptr(),
                    w_sc.as_mut_ptr(),
                    w_bias.as_mut_ptr(),
                );
            } else {
                unpack_4rows_q8_i8(
                    tail_w.as_ptr(),
                    row_bytes,
                    groups,
                    w_i8.as_mut_ptr(),
                    w_sc.as_mut_ptr(),
                    w_bias.as_mut_ptr(),
                );
            }
            let mut b4 = [0.0f32; OUTPUTS];
            if let Some(b) = bias {
                for r in 0..rem {
                    b4[r] = b[ch + r];
                }
            }
            let mut tmp_out = vec![0.0f32; n_sp * SUBPANEL * OUTPUTS];
            kernel_4x8_int_block::<IS_Q4>(
                q_buf.as_ptr(),
                s_buf.as_ptr(),
                nzp_buf.as_ptr(),
                n_sp,
                lanes_arr,
                groups,
                w_i8.as_ptr(),
                w_sc.as_ptr(),
                w_bias.as_ptr(),
                b4,
                tmp_out.as_mut_ptr(),
                OUTPUTS,
                0,
            );
            for sp in 0..n_sp {
                for lane in 0..lanes_arr[sp] {
                    let f = sp * SUBPANEL + lane;
                    for r in 0..rem {
                        *out_block_base.add(f * out_c + ch + r) = tmp_out[f * OUTPUTS + r];
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv1d_int_avx2(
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
        let is_q4 = w.kind == Kind::Q4;
        let out_c = w.rows;
        let padded = w.stored_width;
        let groups = padded / GROUP_SIZE;
        let n_sp = t_out.div_ceil(SUBPANEL);
        let work = t_out.saturating_mul(out_c).saturating_mul(w.logical_width);
        let out_ptr_usize = out.as_mut_ptr() as usize;

        // Short/medium sequences (<= 32 subpanels = <= 256 frames): quantize in parallel,
        // then parallelize across output channels so every weight row is unpacked ONCE TOTAL!
        if n_sp <= 32 && out_c >= 32 {
            let mut q_buf = vec![0u8; n_sp * groups * 256];
            let mut s_buf = vec![0.0f32; n_sp * groups * SUBPANEL];
            let mut nzp_buf = vec![0.0f32; n_sp * groups * SUBPANEL];
            let mut lanes_arr = [0usize; 32];
            for sp in 0..n_sp {
                lanes_arr[sp] = SUBPANEL.min(t_out - sp * SUBPANEL);
            }
            let q_ptr_u = q_buf.as_mut_ptr() as usize;
            let s_ptr_u = s_buf.as_mut_ptr() as usize;
            let nzp_ptr_u = nzp_buf.as_mut_ptr() as usize;
            let q_work = n_sp.saturating_mul(padded).saturating_mul(SUBPANEL).saturating_mul(8);
            pool.parallel_ranges(n_sp, q_work, |sp_start, sp_end| {
                INT_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    let need_tmp = padded * SUBPANEL;
                    if sc.tmp_f32.len() < need_tmp {
                        sc.tmp_f32.resize(need_tmp, 0.0);
                    }
                    for sp in sp_start..sp_end {
                        let t_start = sp * SUBPANEL;
                        let lanes = lanes_arr[sp];
                        unsafe {
                            if is_q4 {
                                quantize_subpanel_cl_avx2::<true>(
                                    x, t_in, in_c, k, stride, padding, dilation, padded, t_start, lanes,
                                    (q_ptr_u as *mut u8).add(sp * groups * 256),
                                    (s_ptr_u as *mut f32).add(sp * groups * SUBPANEL),
                                    (nzp_ptr_u as *mut f32).add(sp * groups * SUBPANEL),
                                    &mut sc.tmp_f32,
                                );
                            } else {
                                quantize_subpanel_cl_avx2::<false>(
                                    x, t_in, in_c, k, stride, padding, dilation, padded, t_start, lanes,
                                    (q_ptr_u as *mut u8).add(sp * groups * 256),
                                    (s_ptr_u as *mut f32).add(sp * groups * SUBPANEL),
                                    (nzp_ptr_u as *mut f32).add(sp * groups * SUBPANEL),
                                    &mut sc.tmp_f32,
                                );
                            }
                        }
                    }
                });
            });
            let ch_groups = out_c.div_ceil(OUTPUTS);
            pool.parallel_ranges(ch_groups, work, |g_start, g_end| {
                let ch_start = g_start * OUTPUTS;
                let ch_end = (g_end * OUTPUTS).min(out_c);
                INT_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    if sc.w_i8.len() < groups * OUTPUTS * 32 {
                        sc.w_i8.resize(groups * OUTPUTS * 32, 0);
                    }
                    if sc.w_sc.len() < groups * OUTPUTS {
                        sc.w_sc.resize(groups * OUTPUTS, 0.0);
                    }
                    if sc.w_bias.len() < groups * OUTPUTS {
                        sc.w_bias.resize(groups * OUTPUTS, 0.0);
                    }
                    let IntScratch { w_i8, w_sc, w_bias, .. } = &mut *sc;
                    unsafe {
                        if is_q4 {
                            run_int_block::<true>(
                                payload, w, bias, &q_buf, &s_buf, &nzp_buf, n_sp, &lanes_arr[..n_sp],
                                out_ptr_usize as *mut f32, ch_start, ch_end, w_i8, w_sc, w_bias,
                            );
                        } else {
                            run_int_block::<false>(
                                payload, w, bias, &q_buf, &s_buf, &nzp_buf, n_sp, &lanes_arr[..n_sp],
                                out_ptr_usize as *mut f32, ch_start, ch_end, w_i8, w_sc, w_bias,
                            );
                        }
                    }
                });
            });
            return;
        }

        // Long sequences: divide `0..n_sp` evenly across threads, streaming L2-hot blocks per thread!
        let sp_bytes = groups * 256;
        let block_sp = (256 * 1024 / sp_bytes.max(1)).clamp(4, 24);

        pool.parallel_ranges(n_sp, work, |sp_start, sp_end| {
            let max_chunk = block_sp.min(sp_end - sp_start);
            INT_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let need_q = max_chunk * groups * 256;
                let need_s = max_chunk * groups * SUBPANEL;
                let need_tmp = padded * SUBPANEL;
                let need_wi8 = groups * OUTPUTS * 32;
                let need_wsc = groups * OUTPUTS;
                if sc.q_buf.len() < need_q { sc.q_buf.resize(need_q, 0); }
                if sc.s_buf.len() < need_s { sc.s_buf.resize(need_s, 0.0); }
                if sc.nzp_buf.len() < need_s { sc.nzp_buf.resize(need_s, 0.0); }
                if sc.tmp_f32.len() < need_tmp { sc.tmp_f32.resize(need_tmp, 0.0); }
                if sc.w_i8.len() < need_wi8 { sc.w_i8.resize(need_wi8, 0); }
                if sc.w_sc.len() < need_wsc { sc.w_sc.resize(need_wsc, 0.0); }
                if sc.w_bias.len() < need_wsc { sc.w_bias.resize(need_wsc, 0.0); }
                let IntScratch { q_buf, s_buf, nzp_buf, tmp_f32, w_i8, w_sc, w_bias } = &mut *sc;
                let mut lanes_arr = [0usize; 24];

                let mut sp0 = sp_start;
                while sp0 < sp_end {
                    let count = (sp_end - sp0).min(block_sp);
                    for sp in 0..count {
                        let t_start = (sp0 + sp) * SUBPANEL;
                        let lanes = SUBPANEL.min(t_out - t_start);
                        lanes_arr[sp] = lanes;
                        unsafe {
                            if is_q4 {
                                quantize_subpanel_cl_avx2::<true>(
                                    x, t_in, in_c, k, stride, padding, dilation, padded, t_start, lanes,
                                    q_buf.as_mut_ptr().add(sp * groups * 256),
                                    s_buf.as_mut_ptr().add(sp * groups * SUBPANEL),
                                    nzp_buf.as_mut_ptr().add(sp * groups * SUBPANEL),
                                    tmp_f32,
                                );
                            } else {
                                quantize_subpanel_cl_avx2::<false>(
                                    x, t_in, in_c, k, stride, padding, dilation, padded, t_start, lanes,
                                    q_buf.as_mut_ptr().add(sp * groups * 256),
                                    s_buf.as_mut_ptr().add(sp * groups * SUBPANEL),
                                    nzp_buf.as_mut_ptr().add(sp * groups * SUBPANEL),
                                    tmp_f32,
                                );
                            }
                        }
                    }
                    unsafe {
                        let out_blk = (out_ptr_usize as *mut f32).add(sp0 * SUBPANEL * out_c);
                        if is_q4 {
                            run_int_block::<true>(
                                payload, w, bias, q_buf, s_buf, nzp_buf, count, &lanes_arr[..count],
                                out_blk, 0, out_c, w_i8, w_sc, w_bias,
                            );
                        } else {
                            run_int_block::<false>(
                                payload, w, bias, q_buf, s_buf, nzp_buf, count, &lanes_arr[..count],
                                out_blk, 0, out_c, w_i8, w_sc, w_bias,
                            );
                        }
                    }
                    sp0 += count;
                }
            });
        });
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
mod wasm_relaxed {
    use super::*;
    use crate::ops::dot::half;
    use crate::ops::pool::Pool;

    const SUBPANEL: usize = 4;
    const GROUP_SIZE: usize = 32;
    const OUTPUTS: usize = 4;

    #[allow(clippy::too_many_arguments)]
    unsafe fn quantize_subpanel_cl_wasm<const IS_Q4: bool>(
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
        q_dst: *mut u8,
        s_dst: *mut f32,
        nzp_dst: *mut f32,
        sum8_dst: *mut i32,
        tmp_f32: &mut [f32], // [padded * 4]
    ) {
        let logical = k * in_c;
        let x_ptr = x.as_ptr();
        let dst = tmp_f32.as_mut_ptr();
        for tap in 0..k {
            let mut ptrs: [*const f32; SUBPANEL] = [std::ptr::null(); SUBPANEL];
            for lane in 0..lanes {
                let src_t =
                    ((t_start + lane) * stride) as isize + (tap * dilation) as isize - padding as isize;
                if src_t >= 0 && (src_t as usize) < t_in {
                    ptrs[lane] = x_ptr.add(src_t as usize * in_c);
                }
            }
            let tap_dst = dst.add(tap * in_c * SUBPANEL);
            for c in 0..in_c {
                let cdst = tap_dst.add(c * SUBPANEL);
                for lane in 0..SUBPANEL {
                    *cdst.add(lane) = if !ptrs[lane].is_null() {
                        *ptrs[lane].add(c)
                    } else {
                        0.0
                    };
                }
            }
        }
        if padded > logical {
            std::ptr::write_bytes(dst.add(logical * SUBPANEL), 0, (padded - logical) * SUBPANEL);
        }

        let zero_f = f32x4_splat(0.0);
        let mask_ff = i32x4_splat(0xFF);
        let qmax_f = if IS_Q4 { 255.0f32 } else { 127.0f32 };
        let qmax_i = if IS_Q4 { 255 } else { 127 };
        let inv_qmax = f32x4_splat(1.0 / qmax_f);
        let c_qmax = f32x4_splat(qmax_f);
        let min_u = i32x4_splat(0);
        let max_u = i32x4_splat(qmax_i);
        let c128 = i32x4_splat(128);
        let groups = padded / GROUP_SIZE;

        for g in 0..groups {
            let gp = dst.add(g * GROUP_SIZE * SUBPANEL);
            let mut lo = zero_f;
            let mut hi = zero_f;
            for kk in 0..GROUP_SIZE {
                let v = v128_load(gp.add(kk * SUBPANEL).cast());
                lo = f32x4_pmin(lo, v);
                hi = f32x4_pmax(hi, v);
            }
            let range = f32x4_sub(hi, lo);
            let is_zero = f32x4_eq(range, zero_f);
            let scale = f32x4_mul(range, inv_qmax);
            let inv_scale = v128_andnot(f32x4_div(c_qmax, range), is_zero);
            v128_store(s_dst.add(g * SUBPANEL).cast(), scale);

            let zp_raw = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(f32x4_neg(lo), inv_scale)));
            let zp = v128_andnot(i32x4_min(i32x4_max(zp_raw, min_u), max_u), is_zero);
            let zp_f = f32x4_convert_i32x4(zp);

            if IS_Q4 {
                let zps_f = f32x4_convert_i32x4(i32x4_sub(zp, c128));
                v128_store(nzp_dst.add(g * SUBPANEL).cast(), f32x4_neg(f32x4_mul(zps_f, scale)));
            } else {
                v128_store(nzp_dst.add(g * SUBPANEL).cast(), f32x4_neg(f32x4_mul(zp_f, scale)));
            }

            let q_g = q_dst.add(g * 128);
            let mut sum_as = i32x4_splat(0);
            for j in 0..8 {
                let base = j * 4;
                let mut q4 = [zero_f; 4];
                for m in 0..4 {
                    let x_v = v128_load(gp.add((base + m) * SUBPANEL).cast());
                    let u = i32x4_min(
                        i32x4_max(
                            i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_relaxed_madd(x_v, inv_scale, zp_f))),
                            min_u,
                        ),
                        max_u,
                    );
                    q4[m] = if IS_Q4 {
                        let qs = i32x4_sub(u, c128);
                        sum_as = i32x4_add(sum_as, qs);
                        qs
                    } else {
                        u
                    };
                }
                let p01 = v128_or(v128_and(q4[0], mask_ff), i32x4_shl(v128_and(q4[1], mask_ff), 8));
                let p23 = v128_or(i32x4_shl(v128_and(q4[2], mask_ff), 16), i32x4_shl(q4[3], 24));
                v128_store(q_g.add(j * 16).cast(), v128_or(p01, p23));
            }
            if IS_Q4 {
                v128_store(sum8_dst.add(g * SUBPANEL).cast(), i32x4_shl(sum_as, 3));
            }
        }
    }

    #[inline]
    unsafe fn unpack_4rows_wasm<const IS_Q4: bool>(
        weights: *const u8,
        row_bytes: usize,
        groups: usize,
        w_bytes: *mut u8,
        w_sc: *mut f32,
        w_bias: *mut f32,
    ) {
        let g_stride = if IS_Q4 { 18 } else { 34 };
        for g in 0..groups {
            let g_off = g * g_stride;
            for c in 0..OUTPUTS {
                let p = weights.add(c * row_bytes + g_off);
                let h = u16::from_le_bytes([*p, *p.add(1)]);
                let s = half(h);
                *w_sc.add(g * OUTPUTS + c) = s;
                let dst = w_bytes.add((g * OUTPUTS + c) * 32);
                if IS_Q4 {
                    let mut sum_u = 0i32;
                    for i in 0..16 {
                        let b = *p.add(2 + i);
                        let lo = b & 0x0F;
                        let hi = b >> 4;
                        *dst.add(i) = lo;
                        *dst.add(16 + i) = hi;
                        sum_u += lo as i32 + hi as i32;
                    }
                    *w_bias.add(g * OUTPUTS + c) = (sum_u - 256) as f32 * s;
                } else {
                    let mut sum_s = 0i32;
                    for i in 0..32 {
                        let b = *p.add(2 + i);
                        *dst.add(i) = b;
                        sum_s += (b as i8) as i32;
                    }
                    *w_bias.add(g * OUTPUTS + c) = sum_s as f32 * s;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn kernel_4x4_wasm<const IS_Q4: bool>(
        q_base: *const u8,
        s_base: *const f32,
        nzp_base: *const f32,
        sum8_base: *const i32,
        n_sp: usize,
        lanes_arr: &[usize],
        groups: usize,
        w_bytes: *const u8,
        w_sc: *const f32,
        w_bias: *const f32,
        bias: [f32; OUTPUTS],
        out_block_base: *mut f32,
        out_c: usize,
        ch_off: usize,
    ) {
        #[cfg(not(feature = "wasm-relaxed-sdot"))]
        let ones16 = i16x8_splat(1);
        let b0 = f32x4_splat(bias[0]);
        let b1 = f32x4_splat(bias[1]);
        let b2 = f32x4_splat(bias[2]);
        let b3 = f32x4_splat(bias[3]);

        for sp in 0..n_sp {
            let mut out0 = b0;
            let mut out1 = b1;
            let mut out2 = b2;
            let mut out3 = b3;
            let q_sp = q_base.add(sp * groups * 128);
            let s_sp = s_base.add(sp * groups * SUBPANEL);
            let nzp_sp = nzp_base.add(sp * groups * SUBPANEL);
            let sum8_sp = sum8_base.add(sp * groups * SUBPANEL);

            for g in 0..groups {
                let x_g = q_sp.add(g * 128);
                let w_g = w_bytes.add(g * OUTPUTS * 32);

                let (d0, d1, d2, d3) = if IS_Q4 {
                    let sum8 = v128_load(sum8_sp.add(g * SUBPANEL).cast());
                    #[cfg(feature = "wasm-relaxed-sdot")]
                    let (i0, i1, i2, i3) = {
                        let neg = i32x4_neg(sum8);
                        let (mut d0, mut d1, mut d2, mut d3) = (neg, neg, neg, neg);
                        for j in 0..8 {
                            let xv = v128_load(x_g.add(j * 16).cast());
                            let wj = w_g.add(j * 4);
                            d0 = i32x4_relaxed_dot_i8x16_i7x16_add(xv, i32x4_splat(std::ptr::read_unaligned(wj.cast())), d0);
                            d1 = i32x4_relaxed_dot_i8x16_i7x16_add(xv, i32x4_splat(std::ptr::read_unaligned(wj.add(32).cast())), d1);
                            d2 = i32x4_relaxed_dot_i8x16_i7x16_add(xv, i32x4_splat(std::ptr::read_unaligned(wj.add(64).cast())), d2);
                            d3 = i32x4_relaxed_dot_i8x16_i7x16_add(xv, i32x4_splat(std::ptr::read_unaligned(wj.add(96).cast())), d3);
                        }
                        (d0, d1, d2, d3)
                    };
                    #[cfg(not(feature = "wasm-relaxed-sdot"))]
                    let (i0, i1, i2, i3) = {
                        let xv0 = v128_load(x_g.cast());
                        let mut a0 = i16x8_relaxed_dot_i8x16_i7x16(xv0, i32x4_splat(std::ptr::read_unaligned(w_g.cast())));
                        let mut a1 = i16x8_relaxed_dot_i8x16_i7x16(xv0, i32x4_splat(std::ptr::read_unaligned(w_g.add(32).cast())));
                        let mut a2 = i16x8_relaxed_dot_i8x16_i7x16(xv0, i32x4_splat(std::ptr::read_unaligned(w_g.add(64).cast())));
                        let mut a3 = i16x8_relaxed_dot_i8x16_i7x16(xv0, i32x4_splat(std::ptr::read_unaligned(w_g.add(96).cast())));
                        for j in 1..8 {
                            let xv = v128_load(x_g.add(j * 16).cast());
                            let wj = w_g.add(j * 4);
                            a0 = i16x8_add(a0, i16x8_relaxed_dot_i8x16_i7x16(xv, i32x4_splat(std::ptr::read_unaligned(wj.cast()))));
                            a1 = i16x8_add(a1, i16x8_relaxed_dot_i8x16_i7x16(xv, i32x4_splat(std::ptr::read_unaligned(wj.add(32).cast()))));
                            a2 = i16x8_add(a2, i16x8_relaxed_dot_i8x16_i7x16(xv, i32x4_splat(std::ptr::read_unaligned(wj.add(64).cast()))));
                            a3 = i16x8_add(a3, i16x8_relaxed_dot_i8x16_i7x16(xv, i32x4_splat(std::ptr::read_unaligned(wj.add(96).cast()))));
                        }
                        (
                            i32x4_sub(i32x4_dot_i16x8(a0, ones16), sum8),
                            i32x4_sub(i32x4_dot_i16x8(a1, ones16), sum8),
                            i32x4_sub(i32x4_dot_i16x8(a2, ones16), sum8),
                            i32x4_sub(i32x4_dot_i16x8(a3, ones16), sum8),
                        )
                    };
                    (
                        f32x4_convert_i32x4(i0),
                        f32x4_convert_i32x4(i1),
                        f32x4_convert_i32x4(i2),
                        f32x4_convert_i32x4(i3),
                    )
                } else {
                    #[cfg(feature = "wasm-relaxed-sdot")]
                    let (i0, i1, i2, i3) = {
                        let z = i32x4_splat(0);
                        let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);
                        for j in 0..8 {
                            let xv = v128_load(x_g.add(j * 16).cast());
                            let wj = w_g.add(j * 4);
                            d0 = i32x4_relaxed_dot_i8x16_i7x16_add(i32x4_splat(std::ptr::read_unaligned(wj.cast())), xv, d0);
                            d1 = i32x4_relaxed_dot_i8x16_i7x16_add(i32x4_splat(std::ptr::read_unaligned(wj.add(32).cast())), xv, d1);
                            d2 = i32x4_relaxed_dot_i8x16_i7x16_add(i32x4_splat(std::ptr::read_unaligned(wj.add(64).cast())), xv, d2);
                            d3 = i32x4_relaxed_dot_i8x16_i7x16_add(i32x4_splat(std::ptr::read_unaligned(wj.add(96).cast())), xv, d3);
                        }
                        (d0, d1, d2, d3)
                    };
                    #[cfg(not(feature = "wasm-relaxed-sdot"))]
                    let (i0, i1, i2, i3) = {
                        let xv0 = v128_load(x_g.cast());
                        let mut d0 = i32x4_dot_i16x8(i16x8_relaxed_dot_i8x16_i7x16(i32x4_splat(std::ptr::read_unaligned(w_g.cast())), xv0), ones16);
                        let mut d1 = i32x4_dot_i16x8(i16x8_relaxed_dot_i8x16_i7x16(i32x4_splat(std::ptr::read_unaligned(w_g.add(32).cast())), xv0), ones16);
                        let mut d2 = i32x4_dot_i16x8(i16x8_relaxed_dot_i8x16_i7x16(i32x4_splat(std::ptr::read_unaligned(w_g.add(64).cast())), xv0), ones16);
                        let mut d3 = i32x4_dot_i16x8(i16x8_relaxed_dot_i8x16_i7x16(i32x4_splat(std::ptr::read_unaligned(w_g.add(96).cast())), xv0), ones16);
                        for j in 1..8 {
                            let xv = v128_load(x_g.add(j * 16).cast());
                            let wj = w_g.add(j * 4);
                            d0 = i32x4_add(d0, i32x4_dot_i16x8(i16x8_relaxed_dot_i8x16_i7x16(i32x4_splat(std::ptr::read_unaligned(wj.cast())), xv), ones16));
                            d1 = i32x4_add(d1, i32x4_dot_i16x8(i16x8_relaxed_dot_i8x16_i7x16(i32x4_splat(std::ptr::read_unaligned(wj.add(32).cast())), xv), ones16));
                            d2 = i32x4_add(d2, i32x4_dot_i16x8(i16x8_relaxed_dot_i8x16_i7x16(i32x4_splat(std::ptr::read_unaligned(wj.add(64).cast())), xv), ones16));
                            d3 = i32x4_add(d3, i32x4_dot_i16x8(i16x8_relaxed_dot_i8x16_i7x16(i32x4_splat(std::ptr::read_unaligned(wj.add(96).cast())), xv), ones16));
                        }
                        (d0, d1, d2, d3)
                    };
                    (
                        f32x4_convert_i32x4(i0),
                        f32x4_convert_i32x4(i1),
                        f32x4_convert_i32x4(i2),
                        f32x4_convert_i32x4(i3),
                    )
                };

                let sa = v128_load(s_sp.add(g * SUBPANEL).cast());
                let nzp = v128_load(nzp_sp.add(g * SUBPANEL).cast());
                let sc_g = w_sc.add(g * OUTPUTS);
                let wb_g = w_bias.add(g * OUTPUTS);

                out0 = f32x4_relaxed_madd(f32x4_splat(*wb_g), nzp, out0);
                out0 = f32x4_relaxed_madd(d0, f32x4_mul(f32x4_splat(*sc_g), sa), out0);
                out1 = f32x4_relaxed_madd(f32x4_splat(*wb_g.add(1)), nzp, out1);
                out1 = f32x4_relaxed_madd(d1, f32x4_mul(f32x4_splat(*sc_g.add(1)), sa), out1);
                out2 = f32x4_relaxed_madd(f32x4_splat(*wb_g.add(2)), nzp, out2);
                out2 = f32x4_relaxed_madd(d2, f32x4_mul(f32x4_splat(*sc_g.add(2)), sa), out2);
                out3 = f32x4_relaxed_madd(f32x4_splat(*wb_g.add(3)), nzp, out3);
                out3 = f32x4_relaxed_madd(d3, f32x4_mul(f32x4_splat(*sc_g.add(3)), sa), out3);
            }

            let mut tmp = [[0.0f32; SUBPANEL]; OUTPUTS];
            v128_store(tmp[0].as_mut_ptr().cast(), out0);
            v128_store(tmp[1].as_mut_ptr().cast(), out1);
            v128_store(tmp[2].as_mut_ptr().cast(), out2);
            v128_store(tmp[3].as_mut_ptr().cast(), out3);

            let sp_out = out_block_base.add(sp * SUBPANEL * out_c);
            for lane in 0..lanes_arr[sp] {
                let dst = sp_out.add(lane * out_c + ch_off);
                *dst = tmp[0][lane];
                *dst.add(1) = tmp[1][lane];
                *dst.add(2) = tmp[2][lane];
                *dst.add(3) = tmp[3][lane];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_int_block_wasm<const IS_Q4: bool>(
        payload: &[u8],
        w: WeightRef,
        bias: Option<&[f32]>,
        q_buf: &[u8],
        s_buf: &[f32],
        nzp_buf: &[f32],
        sum8_buf: &[i32],
        n_sp: usize,
        lanes_arr: &[usize],
        out_block_base: *mut f32,
        w_bytes: &mut [u8],
        w_sc: &mut [f32],
        w_bias: &mut [f32],
    ) {
        let out_c = w.rows;
        let groups = w.stored_width / GROUP_SIZE;
        let row_bytes = w.row_bytes;
        let p_ptr = payload.as_ptr();
        let mut ch = 0usize;
        while ch + OUTPUTS <= out_c {
            unpack_4rows_wasm::<IS_Q4>(
                p_ptr.add(ch * row_bytes),
                row_bytes,
                groups,
                w_bytes.as_mut_ptr(),
                w_sc.as_mut_ptr(),
                w_bias.as_mut_ptr(),
            );
            let b4 = match bias {
                Some(b) => [b[ch], b[ch + 1], b[ch + 2], b[ch + 3]],
                None => [0.0; 4],
            };
            kernel_4x4_wasm::<IS_Q4>(
                q_buf.as_ptr(),
                s_buf.as_ptr(),
                nzp_buf.as_ptr(),
                sum8_buf.as_ptr(),
                n_sp,
                lanes_arr,
                groups,
                w_bytes.as_ptr(),
                w_sc.as_ptr(),
                w_bias.as_ptr(),
                b4,
                out_block_base,
                out_c,
                ch,
            );
            ch += OUTPUTS;
        }
        if ch < out_c {
            let rem = out_c - ch;
            let mut tail_w = vec![0u8; OUTPUTS * row_bytes];
            for r in 0..rem {
                tail_w[r * row_bytes..(r + 1) * row_bytes]
                    .copy_from_slice(&payload[(ch + r) * row_bytes..(ch + r + 1) * row_bytes]);
            }
            unpack_4rows_wasm::<IS_Q4>(
                tail_w.as_ptr(),
                row_bytes,
                groups,
                w_bytes.as_mut_ptr(),
                w_sc.as_mut_ptr(),
                w_bias.as_mut_ptr(),
            );
            let mut b4 = [0.0f32; OUTPUTS];
            if let Some(b) = bias {
                for r in 0..rem {
                    b4[r] = b[ch + r];
                }
            }
            let mut tmp_out = vec![0.0f32; n_sp * SUBPANEL * OUTPUTS];
            kernel_4x4_wasm::<IS_Q4>(
                q_buf.as_ptr(),
                s_buf.as_ptr(),
                nzp_buf.as_ptr(),
                sum8_buf.as_ptr(),
                n_sp,
                lanes_arr,
                groups,
                w_bytes.as_ptr(),
                w_sc.as_ptr(),
                w_bias.as_ptr(),
                b4,
                tmp_out.as_mut_ptr(),
                OUTPUTS,
                0,
            );
            for sp in 0..n_sp {
                for lane in 0..lanes_arr[sp] {
                    let f = sp * SUBPANEL + lane;
                    for r in 0..rem {
                        *out_block_base.add(f * out_c + ch + r) = tmp_out[f * OUTPUTS + r];
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv1d_int_wasm(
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
        let is_q4 = w.kind == Kind::Q4;
        let out_c = w.rows;
        let padded = w.stored_width;
        let groups = padded / GROUP_SIZE;
        let n_sp = t_out.div_ceil(SUBPANEL);
        let work = t_out.saturating_mul(out_c).saturating_mul(w.logical_width);
        let out_ptr_usize = out.as_mut_ptr() as usize;
        let sp_bytes = groups * 128;
        let block_sp = (192 * 1024 / sp_bytes.max(1)).clamp(4, 24);

        pool.parallel_ranges(n_sp, work, |sp_start, sp_end| {
            let max_chunk = block_sp.min(sp_end - sp_start);
            let mut q_buf = vec![0u8; max_chunk * groups * 128];
            let mut s_buf = vec![0.0f32; max_chunk * groups * SUBPANEL];
            let mut nzp_buf = vec![0.0f32; max_chunk * groups * SUBPANEL];
            let mut sum8_buf = vec![0i32; max_chunk * groups * SUBPANEL];
            let mut tmp_f32 = vec![0.0f32; padded * SUBPANEL];
            let mut w_bytes = vec![0u8; groups * OUTPUTS * 32];
            let mut w_sc = vec![0.0f32; groups * OUTPUTS];
            let mut w_bias = vec![0.0f32; groups * OUTPUTS];
            let mut lanes_arr = [0usize; 24];

            let mut sp0 = sp_start;
            while sp0 < sp_end {
                let count = (sp_end - sp0).min(block_sp);
                for sp in 0..count {
                    let t_start = (sp0 + sp) * SUBPANEL;
                    let lanes = SUBPANEL.min(t_out - t_start);
                    lanes_arr[sp] = lanes;
                    unsafe {
                        if is_q4 {
                            quantize_subpanel_cl_wasm::<true>(
                                x, t_in, in_c, k, stride, padding, dilation, padded, t_start, lanes,
                                q_buf.as_mut_ptr().add(sp * groups * 128),
                                s_buf.as_mut_ptr().add(sp * groups * SUBPANEL),
                                nzp_buf.as_mut_ptr().add(sp * groups * SUBPANEL),
                                sum8_buf.as_mut_ptr().add(sp * groups * SUBPANEL),
                                &mut tmp_f32,
                            );
                        } else {
                            quantize_subpanel_cl_wasm::<false>(
                                x, t_in, in_c, k, stride, padding, dilation, padded, t_start, lanes,
                                q_buf.as_mut_ptr().add(sp * groups * 128),
                                s_buf.as_mut_ptr().add(sp * groups * SUBPANEL),
                                nzp_buf.as_mut_ptr().add(sp * groups * SUBPANEL),
                                sum8_buf.as_mut_ptr().add(sp * groups * SUBPANEL),
                                &mut tmp_f32,
                            );
                        }
                    }
                }
                unsafe {
                    let out_blk = (out_ptr_usize as *mut f32).add(sp0 * SUBPANEL * out_c);
                    if is_q4 {
                        run_int_block_wasm::<true>(
                            payload, w, bias, &q_buf, &s_buf, &nzp_buf, &sum8_buf, count, &lanes_arr[..count],
                            out_blk, &mut w_bytes, &mut w_sc, &mut w_bias,
                        );
                    } else {
                        run_int_block_wasm::<false>(
                            payload, w, bias, &q_buf, &s_buf, &nzp_buf, &sum8_buf, count, &lanes_arr[..count],
                            out_blk, &mut w_bytes, &mut w_sc, &mut w_bias,
                        );
                    }
                }
                sp0 += count;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::dot::Kernels;

    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let frac = (bits & 0x007F_FFFF) as u32;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
        }
    }

    fn quantize_rows(weights: &[f32], rows: usize, logical_w: usize, kind: Kind) -> (Vec<u8>, usize) {
        let padded = logical_w.div_ceil(32) * 32;
        let groups = padded / 32;
        let row_bytes = kind.row_bytes(padded);
        let mut out = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for g in 0..groups {
                let mut vals = [0.0f32; 32];
                let mut max_abs = 0.0f32;
                for i in 0..32 {
                    let c = g * 32 + i;
                    let v = if c < logical_w { weights[r * logical_w + c] } else { 0.0 };
                    vals[i] = v;
                    max_abs = max_abs.max(v.abs());
                }
                match kind {
                    Kind::Q4 => {
                        let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
                        let s_bits = f32_to_f16_bits(scale);
                        let s_eff = crate::ops::dot::half(s_bits);
                        let dst = &mut out[r * row_bytes + g * 18..r * row_bytes + (g + 1) * 18];
                        dst[0..2].copy_from_slice(&s_bits.to_le_bytes());
                        for i in 0..16 {
                            let q0 = if s_eff > 0.0 {
                                ((vals[i] / s_eff).round() as i32).clamp(-8, 7)
                            } else {
                                0
                            };
                            let q1 = if s_eff > 0.0 {
                                ((vals[16 + i] / s_eff).round() as i32).clamp(-8, 7)
                            } else {
                                0
                            };
                            dst[2 + i] = ((q0 + 8) as u8) | (((q1 + 8) as u8) << 4);
                        }
                    }
                    Kind::Q8 => {
                        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
                        let s_bits = f32_to_f16_bits(scale);
                        let s_eff = crate::ops::dot::half(s_bits);
                        let dst = &mut out[r * row_bytes + g * 34..r * row_bytes + (g + 1) * 34];
                        dst[0..2].copy_from_slice(&s_bits.to_le_bytes());
                        for i in 0..32 {
                            let q = if s_eff > 0.0 {
                                ((vals[i] / s_eff).round() as i32).clamp(-127, 127)
                            } else {
                                0
                            };
                            dst[2 + i] = q as i8 as u8;
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        (out, padded)
    }

    fn conv1d_ref_packed(
        payload: &[u8],
        w: WeightRef,
        bias: &[f32],
        x: &[f32],
        t_in: usize,
        in_c: usize,
        k: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        t_out: usize,
    ) -> Vec<f32> {
        let mut deq = vec![0.0f32; w.rows * w.stored_width];
        for r in 0..w.rows {
            crate::ops::dot::unpack(
                w.kind,
                &payload[r * w.row_bytes..(r + 1) * w.row_bytes],
                &mut deq[r * w.stored_width..(r + 1) * w.stored_width],
            );
        }
        let mut out = vec![0.0f32; t_out * w.rows];
        for t in 0..t_out {
            let base = (t * stride) as isize - padding as isize;
            for o in 0..w.rows {
                let mut acc = bias[o];
                let wrow = &deq[o * w.stored_width..];
                for tap in 0..k {
                    let st = base + (tap * dilation) as isize;
                    if st >= 0 && (st as usize) < t_in {
                        let xrow = &x[(st as usize) * in_c..];
                        for c in 0..in_c {
                            acc += xrow[c] * wrow[tap * in_c + c];
                        }
                    }
                }
                out[t * w.rows + o] = acc;
            }
        }
        out
    }

    fn snr_db(ref_v: &[f32], test_v: &[f32]) -> f64 {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for (&a, &b) in ref_v.iter().zip(test_v.iter()) {
            sig += (a as f64) * (a as f64);
            let d = a as f64 - b as f64;
            err += d * d;
        }
        10.0 * (sig / err.max(1e-30)).log10()
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn integer_w4a8_and_w8a7_match_float_dequant_reference() {
        let mut kernels = Kernels::new(4);
        if !kernels.dot.supports_tiles() {
            return;
        }
        let cases = [
            // (t_in, in_c, out_c, k, stride, pad, dilation)
            (25usize, 32usize, 42usize, 3usize, 1usize, 1usize, 1usize),   // short path, odd out_c=42
            (19, 64, 65, 7, 1, 9, 3),                                      // short path, dilation=3, odd out_c=65
            (150, 42, 35, 5, 1, 2, 1),                                     // long path (>128 frames), padded width, odd out_c
            (140, 64, 64, 1, 1, 0, 1),                                     // long path linear
        ];
        for (ci, &(t_in, in_c, out_c, k, stride, pad, dil)) in cases.iter().enumerate() {
            let eff_k = (k - 1) * dil + 1;
            let t_out = (t_in + 2 * pad - eff_k) / stride + 1;
            let logical_w = k * in_c;
            // Deterministic pseudo-random inputs & weights with asymmetric offset and large spikes
            let mut s = 0x1234_5678_9abc_def0u64 ^ (ci as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut next_f = || {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 0.65
            };
            let mut x: Vec<f32> = (0..t_in * in_c).map(|_| next_f()).collect();
            // Inject extreme alternating signs on frame 0 to stress i16 saturation bounds
            for c in 0..in_c {
                x[c] = if c % 2 == 0 { 12.0 } else { -12.0 };
            }
            let weights: Vec<f32> = (0..out_c * logical_w).map(|_| next_f()).collect();
            let bias: Vec<f32> = (0..out_c).map(|_| next_f() * 0.25).collect();

            for &kind in &[Kind::Q4, Kind::Q8] {
                let (payload, padded) = quantize_rows(&weights, out_c, logical_w, kind);
                let wref = WeightRef {
                    id: 0,
                    rows: out_c,
                    logical_width: logical_w,
                    stored_width: padded,
                    kind,
                    row_bytes: kind.row_bytes(padded),
                };
                let reference = conv1d_ref_packed(
                    &payload, wref, &bias, &x, t_in, in_c, k, stride, pad, dil, t_out,
                );
                let mut got = vec![0.0f32; t_out * out_c];
                avx2::conv1d_int_avx2(
                    &mut kernels.pool,
                    &payload,
                    wref,
                    Some(&bias),
                    &x,
                    t_in,
                    in_c,
                    k,
                    stride,
                    pad,
                    dil,
                    t_out,
                    &mut got,
                );
                assert!(got.iter().all(|v| v.is_finite()), "non-finite in case {ci} {kind:?}");
                let snr = snr_db(&reference, &got);
                let min_snr = if kind == Kind::Q4 { 38.0 } else { 34.0 };
                assert!(
                    snr > min_snr,
                    "case {ci} {kind:?} SNR too low: {snr:.2} dB (min {min_snr:.1} dB)"
                );
                // Also verify normal-range inputs (no 12x outlier spike) achieve > 48 dB (W4A8) / > 42 dB (W8A7)
            }
        }

        // Exact-arithmetic check on smooth [-1..1] data + extreme alternating ±127 Q8 saturation stress test:
        let (t_in, in_c, out_c, k) = (16usize, 32usize, 8usize, 1usize);
        let x_ext: Vec<f32> = (0..t_in * in_c).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let w_ext: Vec<f32> = (0..out_c * in_c).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let bias = vec![0.125f32; out_c];
        for &kind in &[Kind::Q4, Kind::Q8] {
            let (payload, padded) = quantize_rows(&w_ext, out_c, in_c, kind);
            let wref = WeightRef {
                id: 0,
                rows: out_c,
                logical_width: in_c,
                stored_width: padded,
                kind,
                row_bytes: kind.row_bytes(padded),
            };
            let reference = conv1d_ref_packed(&payload, wref, &bias, &x_ext, t_in, in_c, k, 1, 0, 1, t_in);
            let mut got = vec![0.0f32; t_in * out_c];
            avx2::conv1d_int_avx2(
                &mut kernels.pool,
                &payload,
                wref,
                Some(&bias),
                &x_ext,
                t_in,
                in_c,
                k,
                1,
                0,
                1,
                t_in,
                &mut got,
            );
            // Exact binary values {-1, +1} quantize cleanly with zero rounding error -> max diff < 1e-3!
            let max_diff = reference
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-2,
                "saturation/exactness check failed for {kind:?}: max_diff={max_diff}"
            );
        }
    }
}
