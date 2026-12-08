//! AVX2 group-32 asymmetric W4A8, adapted from 88a95ac.
//! An unsigned activation times a signed Q4 weight is at most 255 * 8
//! in magnitude. The 16 products in each i16 lane sum to at most 32,640.
use super::{Geometry, GROUP_SIZE, MAX_GROUPS};
use crate::ops::pool::Pool;
use std::arch::x86_64::*;

const SUBPANEL: usize = 8;
const PANEL: usize = 16;
const OUTPUTS: usize = 4;

#[derive(Default)]
pub(super) struct Workspace {
    packed_q: Vec<u8>,
    scales: Vec<f32>,
    neg_zp_scale: Vec<f32>,
    total_frames: usize,
    groups: usize,
    subpanels: usize,
}

/// The caller validates geometry, slice lengths and CPU features.
pub(super) unsafe fn pointwise(
    pool: &mut Pool,
    ws: &mut Workspace,
    g: &Geometry,
    src: &[f32],
    weights: &[u8],
    bias: Option<&[f32]>,
    output: &mut [f32],
) {
    let Geometry {
        batches,
        channels,
        frames,
        outputs,
    } = *g;
    let total_frames = batches * frames;
    let groups = channels / GROUP_SIZE;
    debug_assert_eq!(groups * GROUP_SIZE, channels);
    debug_assert!(groups <= MAX_GROUPS);
    let subpanels = total_frames.div_ceil(SUBPANEL);
    let panels = total_frames.div_ceil(PANEL);
    ws.total_frames = total_frames;
    ws.groups = groups;
    ws.subpanels = subpanels;

    // Monotone high-water sizing avoids shrinking on pwconv1 and re-zeroing on pwconv2.
    let q_need = subpanels * groups * 256;
    let m_need = subpanels * groups * SUBPANEL;
    if ws.packed_q.len() < q_need {
        ws.packed_q.resize(q_need, 0);
    }
    if ws.scales.len() < m_need {
        ws.scales.resize(m_need, 0.0);
    }
    if ws.neg_zp_scale.len() < m_need {
        ws.neg_zp_scale.resize(m_need, 0.0);
    }

    let q = ws.packed_q.as_mut_ptr() as usize;
    let scale = ws.scales.as_mut_ptr() as usize;
    let offset = ws.neg_zp_scale.as_mut_ptr() as usize;
    // Each job writes only the packed data and scales of its own panel (1-2 subpanels).
    // Multiply work by 8 so pwconv1 (512 * frames) saturates all 4 workers cleanly.
    pool.parallel_for(panels, src.len().saturating_mul(8), |panel| unsafe {
        quantize_panel_ncl_avx2(
            panel,
            subpanels,
            src,
            batches,
            channels,
            frames,
            groups,
            q as *mut u8,
            scale as *mut f32,
            offset as *mut f32,
        );
    });

    let row_bytes = groups * 18;
    let dst = output.as_mut_ptr() as usize;
    // Each job owns four output channels across all subpanels.
    pool.parallel_for(
        outputs / OUTPUTS,
        output.len().saturating_mul(channels),
        |group| {
            let channel = group * OUTPUTS;
            let rows = &weights[channel * row_bytes..][..OUTPUTS * row_bytes];
            let bias = bias.map_or([0.0; OUTPUTS], |b| {
                b[channel..channel + OUTPUTS].try_into().unwrap()
            });
            unsafe {
                kernel_w4a8_4x8_asym_u8_ncl(
                    dst as *mut f32,
                    batches,
                    outputs,
                    frames,
                    channel,
                    ws,
                    rows,
                    row_bytes,
                    bias,
                )
            };
        },
    );
}

#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_panel_ncl_avx2(
    panel: usize,
    subpanels: usize,
    src: &[f32],
    batches: usize,
    channels: usize,
    frames: usize,
    groups: usize,
    q_ptr: *mut u8,
    s_ptr: *mut f32,
    nzp_ptr: *mut f32,
) {
    let total_frames = batches * frames;
    let tf0 = panel * PANEL;
    let b0 = tf0 / frames;
    let t0 = tf0 % frames;
    if tf0 + PANEL <= total_frames && t0 + PANEL <= frames {
        quantize_panel_16_contiguous_avx2(
            panel * 2,
            src.as_ptr().add(b0 * channels * frames + t0),
            frames,
            groups,
            q_ptr,
            s_ptr,
            nzp_ptr,
        );
        return;
    }
    let sp0 = panel * 2;
    quantize_subpanel_ncl_avx2(
        sp0, src, batches, channels, frames, groups, q_ptr, s_ptr, nzp_ptr,
    );
    if sp0 + 1 < subpanels {
        quantize_subpanel_ncl_avx2(
            sp0 + 1, src, batches, channels, frames, groups, q_ptr, s_ptr, nzp_ptr,
        );
    }
}

/// Fused 16-frame contiguous quantizer: touches each 64-byte source cache line once per group
/// and emits two contiguous 256-byte subpanels `[sp][g][j=0..8][32B]`.
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_panel_16_contiguous_avx2(
    sp0: usize,
    batch_col_base: *const f32,
    frames: usize,
    groups: usize,
    q_ptr: *mut u8,
    s_ptr: *mut f32,
    nzp_ptr: *mut f32,
) {
    let sp1 = sp0 + 1;
    let zero_f = _mm256_setzero_ps();
    let inv_255 = _mm256_set1_ps(1.0 / 255.0);
    let c255 = _mm256_set1_ps(255.0);
    let min_u = _mm256_setzero_si256();
    let max_u = _mm256_set1_epi32(255);

    let mut buf0 = std::mem::MaybeUninit::<[__m256; GROUP_SIZE]>::uninit();
    let mut buf1 = std::mem::MaybeUninit::<[__m256; GROUP_SIZE]>::uninit();
    let b0_ptr = buf0.as_mut_ptr().cast::<__m256>();
    let b1_ptr = buf1.as_mut_ptr().cast::<__m256>();

    for g in 0..groups {
        let mut lo0a = zero_f;
        let mut hi0a = zero_f;
        let mut lo0b = zero_f;
        let mut hi0b = zero_f;
        let mut lo1a = zero_f;
        let mut hi1a = zero_f;
        let mut lo1b = zero_f;
        let mut hi1b = zero_f;

        let mut p = batch_col_base.add(g * GROUP_SIZE * frames);
        let mut k = 0;
        while k < GROUP_SIZE {
            let x0a = _mm256_loadu_ps(p);
            let x1a = _mm256_loadu_ps(p.add(SUBPANEL));
            p = p.add(frames);
            let x0b = _mm256_loadu_ps(p);
            let x1b = _mm256_loadu_ps(p.add(SUBPANEL));
            p = p.add(frames);

            b0_ptr.add(k).write(x0a);
            b0_ptr.add(k + 1).write(x0b);
            b1_ptr.add(k).write(x1a);
            b1_ptr.add(k + 1).write(x1b);

            lo0a = _mm256_min_ps(lo0a, x0a);
            hi0a = _mm256_max_ps(hi0a, x0a);
            lo0b = _mm256_min_ps(lo0b, x0b);
            hi0b = _mm256_max_ps(hi0b, x0b);

            lo1a = _mm256_min_ps(lo1a, x1a);
            hi1a = _mm256_max_ps(hi1a, x1a);
            lo1b = _mm256_min_ps(lo1b, x1b);
            hi1b = _mm256_max_ps(hi1b, x1b);
            k += 2;
        }

        // Subpanel 0 (frames 0..8)
        {
            let q_dst = q_ptr.add((sp0 * groups + g) * 256);
            let m_off = (sp0 * groups + g) * SUBPANEL;
            let lo = _mm256_min_ps(lo0a, lo0b);
            let hi = _mm256_max_ps(hi0a, hi0b);
            let range = _mm256_sub_ps(hi, lo);
            let is_zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(range, zero_f);
            let scale = _mm256_mul_ps(range, inv_255);
            let inv_scale = _mm256_andnot_ps(is_zero, _mm256_div_ps(c255, range));
            _mm256_storeu_ps(s_ptr.add(m_off), scale);

            let neg_lo = _mm256_sub_ps(zero_f, lo);
            let zp_i32 = _mm256_min_epi32(
                _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(neg_lo, inv_scale)), min_u),
                max_u,
            );
            let zp_i32 = _mm256_andnot_si256(_mm256_castps_si256(is_zero), zp_i32);
            let zp_f = _mm256_cvtepi32_ps(zp_i32);
            _mm256_storeu_ps(
                nzp_ptr.add(m_off),
                _mm256_sub_ps(zero_f, _mm256_mul_ps(zp_f, scale)),
            );

            for j in 0..8 {
                let base = j * 4;
                let q0 = _mm256_cvtps_epi32(_mm256_fmadd_ps(*b0_ptr.add(base), inv_scale, zp_f));
                let u0 = _mm256_min_epi32(_mm256_max_epi32(q0, min_u), max_u);
                let q1 =
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(*b0_ptr.add(base + 1), inv_scale, zp_f));
                let u1 = _mm256_min_epi32(_mm256_max_epi32(q1, min_u), max_u);
                let q2 =
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(*b0_ptr.add(base + 2), inv_scale, zp_f));
                let u2 = _mm256_min_epi32(_mm256_max_epi32(q2, min_u), max_u);
                let q3 =
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(*b0_ptr.add(base + 3), inv_scale, zp_f));
                let u3 = _mm256_min_epi32(_mm256_max_epi32(q3, min_u), max_u);
                let p01 = _mm256_or_si256(u0, _mm256_slli_epi32::<8>(u1));
                let p23 = _mm256_or_si256(_mm256_slli_epi32::<16>(u2), _mm256_slli_epi32::<24>(u3));
                _mm256_storeu_si256(q_dst.add(j * 32).cast(), _mm256_or_si256(p01, p23));
            }
        }

        // Subpanel 1 (frames 8..16)
        {
            let q_dst = q_ptr.add((sp1 * groups + g) * 256);
            let m_off = (sp1 * groups + g) * SUBPANEL;
            let lo = _mm256_min_ps(lo1a, lo1b);
            let hi = _mm256_max_ps(hi1a, hi1b);
            let range = _mm256_sub_ps(hi, lo);
            let is_zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(range, zero_f);
            let scale = _mm256_mul_ps(range, inv_255);
            let inv_scale = _mm256_andnot_ps(is_zero, _mm256_div_ps(c255, range));
            _mm256_storeu_ps(s_ptr.add(m_off), scale);

            let neg_lo = _mm256_sub_ps(zero_f, lo);
            let zp_i32 = _mm256_min_epi32(
                _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(neg_lo, inv_scale)), min_u),
                max_u,
            );
            let zp_i32 = _mm256_andnot_si256(_mm256_castps_si256(is_zero), zp_i32);
            let zp_f = _mm256_cvtepi32_ps(zp_i32);
            _mm256_storeu_ps(
                nzp_ptr.add(m_off),
                _mm256_sub_ps(zero_f, _mm256_mul_ps(zp_f, scale)),
            );

            for j in 0..8 {
                let base = j * 4;
                let q0 = _mm256_cvtps_epi32(_mm256_fmadd_ps(*b1_ptr.add(base), inv_scale, zp_f));
                let u0 = _mm256_min_epi32(_mm256_max_epi32(q0, min_u), max_u);
                let q1 =
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(*b1_ptr.add(base + 1), inv_scale, zp_f));
                let u1 = _mm256_min_epi32(_mm256_max_epi32(q1, min_u), max_u);
                let q2 =
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(*b1_ptr.add(base + 2), inv_scale, zp_f));
                let u2 = _mm256_min_epi32(_mm256_max_epi32(q2, min_u), max_u);
                let q3 =
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(*b1_ptr.add(base + 3), inv_scale, zp_f));
                let u3 = _mm256_min_epi32(_mm256_max_epi32(q3, min_u), max_u);
                let p01 = _mm256_or_si256(u0, _mm256_slli_epi32::<8>(u1));
                let p23 = _mm256_or_si256(_mm256_slli_epi32::<16>(u2), _mm256_slli_epi32::<24>(u3));
                _mm256_storeu_si256(q_dst.add(j * 32).cast(), _mm256_or_si256(p01, p23));
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_subpanel_ncl_avx2(
    sp: usize,
    src: &[f32],
    batches: usize,
    channels: usize,
    frames: usize,
    groups: usize,
    q_ptr: *mut u8,
    s_ptr: *mut f32,
    nzp_ptr: *mut f32,
) {
    let total_frames = batches * frames;
    let tf_start = sp * SUBPANEL;

    if tf_start >= total_frames {
        for g in 0..groups {
            let q_base = q_ptr.add((sp * groups + g) * 256);
            std::ptr::write_bytes(q_base, 0, 256);
            let m_off = (sp * groups + g) * SUBPANEL;
            for i in 0..SUBPANEL {
                *s_ptr.add(m_off + i) = 0.0;
                *nzp_ptr.add(m_off + i) = 0.0;
            }
        }
        return;
    }

    let mut stage = std::mem::MaybeUninit::<[[f32; SUBPANEL]; GROUP_SIZE]>::uninit();
    let stage_ptr = stage.as_mut_ptr().cast::<[f32; SUBPANEL]>();

    let valid_lanes = SUBPANEL.min(total_frames - tf_start);
    let b0 = tf_start / frames;
    let t0 = tf_start % frames;
    let fast_contiguous = valid_lanes == SUBPANEL && t0 + SUBPANEL <= frames;

    for g in 0..groups {
        let c_start = g * GROUP_SIZE;
        let q_dst = q_ptr.add((sp * groups + g) * 256);
        let m_off = (sp * groups + g) * SUBPANEL;
        let s_dst = s_ptr.add(m_off);

        let ptrs: [*const f32; 32] = if fast_contiguous {
            let base = src.as_ptr().add((b0 * channels + c_start) * frames + t0);
            std::array::from_fn(|k| base.add(k * frames))
        } else {
            for k in 0..GROUP_SIZE {
                let c = c_start + k;
                let row = stage_ptr.add(k).cast::<f32>();
                for lane in 0..valid_lanes {
                    let tf = tf_start + lane;
                    let b = tf / frames;
                    let t = tf % frames;
                    *row.add(lane) = src[(b * channels + c) * frames + t];
                }
                for lane in valid_lanes..SUBPANEL {
                    *row.add(lane) = 0.0;
                }
            }
            std::array::from_fn(|k| stage_ptr.add(k).cast::<f32>().cast_const())
        };

        quantize_block_32x8_asym_u8_interleaved(ptrs, q_dst, s_dst, nzp_ptr.add(m_off));
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn quantize_block_32x8_asym_u8_interleaved(
    ch_ptrs: [*const f32; 32],
    q_dst: *mut u8,
    scale_dst: *mut f32,
    neg_zp_scale_dst: *mut f32,
) {
    let zero_f = _mm256_setzero_ps();
    let mut lo0 = zero_f;
    let mut hi0 = zero_f;
    let mut lo1 = zero_f;
    let mut hi1 = zero_f;
    let mut k = 0;
    while k < GROUP_SIZE {
        let x0 = _mm256_loadu_ps(ch_ptrs[k]);
        let x1 = _mm256_loadu_ps(ch_ptrs[k + 1]);
        lo0 = _mm256_min_ps(lo0, x0);
        hi0 = _mm256_max_ps(hi0, x0);
        lo1 = _mm256_min_ps(lo1, x1);
        hi1 = _mm256_max_ps(hi1, x1);
        k += 2;
    }
    let lo = _mm256_min_ps(lo0, lo1);
    let hi = _mm256_max_ps(hi0, hi1);
    let range = _mm256_sub_ps(hi, lo);
    let is_zero = _mm256_cmp_ps::<_CMP_EQ_OQ>(range, zero_f);
    let scale = _mm256_mul_ps(range, _mm256_set1_ps(1.0 / 255.0));
    let inv_scale = _mm256_andnot_ps(is_zero, _mm256_div_ps(_mm256_set1_ps(255.0), range));
    _mm256_storeu_ps(scale_dst, scale);

    let min_u = _mm256_setzero_si256();
    let max_u = _mm256_set1_epi32(255);
    let neg_lo = _mm256_sub_ps(zero_f, lo);
    let zp_i32 = _mm256_min_epi32(
        _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(neg_lo, inv_scale)), min_u),
        max_u,
    );
    let zp_i32 = _mm256_andnot_si256(_mm256_castps_si256(is_zero), zp_i32);
    let zp_f = _mm256_cvtepi32_ps(zp_i32);
    let neg_zp_sc = _mm256_sub_ps(zero_f, _mm256_mul_ps(zp_f, scale));
    _mm256_storeu_ps(neg_zp_scale_dst, neg_zp_sc);

    for j in 0..8 {
        let base = j * 4;
        let load_u = |idx: usize| -> __m256i {
            let x = _mm256_loadu_ps(ch_ptrs[idx]);
            let q = _mm256_cvtps_epi32(_mm256_fmadd_ps(x, inv_scale, zp_f));
            _mm256_min_epi32(_mm256_max_epi32(q, min_u), max_u)
        };
        let u0 = load_u(base);
        let u1 = load_u(base + 1);
        let u2 = load_u(base + 2);
        let u3 = load_u(base + 3);
        let p01 = _mm256_or_si256(u0, _mm256_slli_epi32::<8>(u1));
        let p23 = _mm256_or_si256(_mm256_slli_epi32::<16>(u2), _mm256_slli_epi32::<24>(u3));
        _mm256_storeu_si256(q_dst.add(j * 32).cast(), _mm256_or_si256(p01, p23));
    }
}

#[target_feature(enable = "avx2,f16c")]
#[inline]
unsafe fn unpack_4rows_q4_i8_bias(
    weights: *const u8,
    row_bytes: usize,
    blocks: usize,
    w_i8_out: *mut i8,
    w_bias_out: *mut f32,
    scales_out: *mut f32,
) {
    let mask = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);
    let zero = _mm_setzero_si128();
    for g in 0..blocks {
        let g_off = g * 18;
        for c in 0..OUTPUTS {
            let p = weights.add(c * row_bytes + g_off);
            let h = std::ptr::read_unaligned(p.cast::<i16>());
            let s = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(h)));
            *scales_out.add(g * OUTPUTS + c) = s;
            let packed = _mm_loadu_si128(p.add(2).cast());
            let u_lo = _mm_and_si128(packed, mask);
            let u_hi = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
            let s_lo = _mm_sub_epi8(u_lo, eight);
            let s_hi = _mm_sub_epi8(u_hi, eight);
            let dst = w_i8_out.add((g * OUTPUTS + c) * 32);
            _mm_storeu_si128(dst.cast(), s_lo);
            _mm_storeu_si128(dst.add(16).cast(), s_hi);
            let sad = _mm_add_epi64(_mm_sad_epu8(u_lo, zero), _mm_sad_epu8(u_hi, zero));
            let sum_u = _mm_cvtsi128_si32(sad) + _mm_extract_epi32::<2>(sad);
            *w_bias_out.add(g * OUTPUTS + c) = (sum_u - 256) as f32 * s;
        }
    }
}

/// Zero-spill 4x8 AVX2 W4A8 kernel: keeps 4 float accumulators (`out0..out3`),
/// 4 i16 accumulators (`a0..a3`), `x`, `w`, `ones16`, `sa`, `nzp` = 13 YMM registers
/// strictly inside the 16-YMM register file (eliminating all stack spills).
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn kernel_w4a8_4x8_asym_u8_ncl(
    out_base: *mut f32,
    batches: usize,
    outputs: usize,
    frames_per_batch: usize,
    ch_base: usize,
    ws: &Workspace,
    weights_4rows: &[u8],
    row_bytes: usize,
    bias: [f32; OUTPUTS],
) {
    let groups = ws.groups;
    debug_assert!(groups <= MAX_GROUPS);
    let mut w_i8 = std::mem::MaybeUninit::<[i8; MAX_GROUPS * OUTPUTS * 32]>::uninit();
    let mut w_bias = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
    let mut w_scales = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
    let w_i8_ptr = w_i8.as_mut_ptr().cast::<i8>();
    let w_bias_ptr = w_bias.as_mut_ptr().cast::<f32>();
    let w_sc_ptr = w_scales.as_mut_ptr().cast::<f32>();

    unpack_4rows_q4_i8_bias(
        weights_4rows.as_ptr(),
        row_bytes,
        groups,
        w_i8_ptr,
        w_bias_ptr,
        w_sc_ptr,
    );

    let q_base = ws.packed_q.as_ptr();
    let s_base = ws.scales.as_ptr();
    let nzp_base = ws.neg_zp_scale.as_ptr();
    let ones16 = _mm256_set1_epi16(1);
    let total_frames = ws.total_frames;

    for sp in 0..ws.subpanels {
        let mut out0 = _mm256_setzero_ps();
        let mut out1 = _mm256_setzero_ps();
        let mut out2 = _mm256_setzero_ps();
        let mut out3 = _mm256_setzero_ps();
        let q_sp = q_base.add(sp * groups * 256);
        let s_sp = s_base.add(sp * groups * SUBPANEL);
        let nzp_sp = nzp_base.add(sp * groups * SUBPANEL);

        for g in 0..groups {
            let x_g = q_sp.add(g * 256);
            let w_g = w_i8_ptr.add(g * OUTPUTS * 32);

            let x = _mm256_loadu_si256(x_g.cast());
            let mut a0 =
                _mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(w_g.cast())));
            let mut a1 = _mm256_maddubs_epi16(
                x,
                _mm256_set1_epi32(std::ptr::read_unaligned(w_g.add(32).cast())),
            );
            let mut a2 = _mm256_maddubs_epi16(
                x,
                _mm256_set1_epi32(std::ptr::read_unaligned(w_g.add(64).cast())),
            );
            let mut a3 = _mm256_maddubs_epi16(
                x,
                _mm256_set1_epi32(std::ptr::read_unaligned(w_g.add(96).cast())),
            );

            for j in 1..8 {
                let x = _mm256_loadu_si256(x_g.add(j * 32).cast());
                let wj = w_g.add(j * 4);
                a0 = _mm256_add_epi16(
                    a0,
                    _mm256_maddubs_epi16(x, _mm256_set1_epi32(std::ptr::read_unaligned(wj.cast()))),
                );
                a1 = _mm256_add_epi16(
                    a1,
                    _mm256_maddubs_epi16(
                        x,
                        _mm256_set1_epi32(std::ptr::read_unaligned(wj.add(32).cast())),
                    ),
                );
                a2 = _mm256_add_epi16(
                    a2,
                    _mm256_maddubs_epi16(
                        x,
                        _mm256_set1_epi32(std::ptr::read_unaligned(wj.add(64).cast())),
                    ),
                );
                a3 = _mm256_add_epi16(
                    a3,
                    _mm256_maddubs_epi16(
                        x,
                        _mm256_set1_epi32(std::ptr::read_unaligned(wj.add(96).cast())),
                    ),
                );
            }

            let sa = _mm256_loadu_ps(s_sp.add(g * SUBPANEL));
            let nzp = _mm256_loadu_ps(nzp_sp.add(g * SUBPANEL));
            let sc_g = w_sc_ptr.add(g * OUTPUTS);
            let wb_g = w_bias_ptr.add(g * OUTPUTS);

            let d0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(a0, ones16));
            out0 = _mm256_fmadd_ps(_mm256_set1_ps(*wb_g), nzp, out0);
            out0 = _mm256_fmadd_ps(d0, _mm256_mul_ps(_mm256_set1_ps(*sc_g), sa), out0);

            let d1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(a1, ones16));
            out1 = _mm256_fmadd_ps(_mm256_set1_ps(*wb_g.add(1)), nzp, out1);
            out1 = _mm256_fmadd_ps(d1, _mm256_mul_ps(_mm256_set1_ps(*sc_g.add(1)), sa), out1);

            let d2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(a2, ones16));
            out2 = _mm256_fmadd_ps(_mm256_set1_ps(*wb_g.add(2)), nzp, out2);
            out2 = _mm256_fmadd_ps(d2, _mm256_mul_ps(_mm256_set1_ps(*sc_g.add(2)), sa), out2);

            let d3 = _mm256_cvtepi32_ps(_mm256_madd_epi16(a3, ones16));
            out3 = _mm256_fmadd_ps(_mm256_set1_ps(*wb_g.add(3)), nzp, out3);
            out3 = _mm256_fmadd_ps(d3, _mm256_mul_ps(_mm256_set1_ps(*sc_g.add(3)), sa), out3);
        }

        store_subpanel_8_ncl(
            out_base,
            batches,
            outputs,
            frames_per_batch,
            total_frames,
            ch_base,
            sp * SUBPANEL,
            [out0, out1, out2, out3],
            bias,
        );
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_subpanel_8_ncl(
    out_base: *mut f32,
    batches: usize,
    outputs: usize,
    frames_per_batch: usize,
    total_frames: usize,
    ch_base: usize,
    first: usize,
    out_v: [__m256; OUTPUTS],
    bias: [f32; OUTPUTS],
) {
    if batches == 1 && first + SUBPANEL <= frames_per_batch {
        for c in 0..OUTPUTS {
            let v = _mm256_add_ps(out_v[c], _mm256_set1_ps(bias[c]));
            _mm256_storeu_ps(out_base.add((ch_base + c) * frames_per_batch + first), v);
        }
        return;
    }
    let lanes = SUBPANEL.min(total_frames.saturating_sub(first));
    if lanes == 0 {
        return;
    }
    let b0 = first / frames_per_batch;
    let t0 = first % frames_per_batch;
    let fast = lanes == SUBPANEL && t0 + SUBPANEL <= frames_per_batch;

    for c in 0..OUTPUTS {
        let v = _mm256_add_ps(out_v[c], _mm256_set1_ps(bias[c]));
        let ch = ch_base + c;
        if fast {
            let dst = out_base.add((b0 * outputs + ch) * frames_per_batch + t0);
            _mm256_storeu_ps(dst, v);
        } else {
            let mut tmp = [0.0f32; SUBPANEL];
            _mm256_storeu_ps(tmp.as_mut_ptr(), v);
            for lane in 0..lanes {
                let tf = first + lane;
                let b = tf / frames_per_batch;
                let t = tf % frames_per_batch;
                *out_base.add((b * outputs + ch) * frames_per_batch + t) = tmp[lane];
            }
        }
    }
}
