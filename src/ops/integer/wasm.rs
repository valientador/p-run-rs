//! WASM SIMD128 and Relaxed SIMD group-32 W4A8, adapted from 88a95ac.
use super::{Geometry, GROUP_SIZE, MAX_GROUPS};
use crate::format::Kind;
use crate::ops::dot::half;
use crate::ops::pool::Pool;
use std::arch::wasm32::*;

const OUTPUTS: usize = 4;

#[derive(Default)]
pub(super) struct Workspace {
    packed_q: Vec<u8>,
    scales: Vec<f32>,
    #[cfg(target_feature = "relaxed-simd")]
    sums8: Vec<i32>,
    neg_zp_scale: Vec<f32>,
}

pub(super) fn pointwise<const ASYM: bool>(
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
    // The caller checks the dimensions and slices for both kernels.
    unsafe {
        #[cfg(target_feature = "relaxed-simd")]
        pointwise_conv1d_q4_wasm_relaxed::<ASYM>(
            pool, ws, src, batches, channels, frames, weights, outputs, bias, output,
        );
        #[cfg(not(target_feature = "relaxed-simd"))]
        pointwise_conv1d_wasm_simd128_dot16::<ASYM>(
            pool, ws, src, batches, channels, frames, weights, outputs, bias, output,
        );
    }
}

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

#[cfg(target_feature = "relaxed-simd")]
#[inline]
unsafe fn quantize_block_32x4_i8_relaxed<const ASYM: bool>(
    ch_ptrs: [*const f32; 32],
    valid_ch: usize,
    q_dst: *mut u8,
    scale_dst: *mut f32,
    sum8_dst: *mut i32,
    nzp_dst: *mut f32,
) {
    let zero_f = f32x4_splat(0.0);
    let mask_ff = i32x4_splat(0xFF);

    if ASYM {
        let mut lo = zero_f;
        let mut hi = zero_f;
        for k in 0..valid_ch {
            let x = v128_load(ch_ptrs[k].cast());
            lo = f32x4_pmin(lo, x);
            hi = f32x4_pmax(hi, x);
        }
        let range = f32x4_sub(hi, lo);
        let is_zero = f32x4_eq(range, zero_f);
        let scale = f32x4_mul(range, f32x4_splat(1.0 / 255.0));
        let inv_scale = v128_andnot(f32x4_div(f32x4_splat(255.0), range), is_zero);
        v128_store(scale_dst.cast(), scale);

        let min_u = i32x4_splat(0);
        let max_u = i32x4_splat(255);
        let c128 = i32x4_splat(128);
        let zp_raw = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(f32x4_neg(lo), inv_scale)));
        let zp = v128_andnot(i32x4_min(i32x4_max(zp_raw, min_u), max_u), is_zero);
        let zp_f = f32x4_convert_i32x4(zp);
        // Shift u_a in [0, 255] by -128 -> a_s in [-128, 127], zp_s = zp - 128.
        let zps_f = f32x4_convert_i32x4(i32x4_sub(zp, c128));
        v128_store(nzp_dst.cast(), f32x4_neg(f32x4_mul(zps_f, scale)));
        let zp_shifted = i32x4_sub(zp, c128);

        let mut sum_as = i32x4_splat(0);
        for j in 0..8 {
            let base = j * 4;
            let load_a = |idx: usize| -> v128 {
                if idx < valid_ch {
                    let x = v128_load(ch_ptrs[idx].cast());
                    let u = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_madd(x, inv_scale, zp_f)));
                    let u = i32x4_min(i32x4_max(u, min_u), max_u);
                    i32x4_sub(u, c128)
                } else {
                    zp_shifted
                }
            };
            let q0 = load_a(base);
            let q1 = load_a(base + 1);
            let q2 = load_a(base + 2);
            let q3 = load_a(base + 3);
            sum_as = i32x4_add(sum_as, i32x4_add(i32x4_add(q0, q1), i32x4_add(q2, q3)));

            let p01 = v128_or(v128_and(q0, mask_ff), i32x4_shl(v128_and(q1, mask_ff), 8));
            let p23 = v128_or(i32x4_shl(v128_and(q2, mask_ff), 16), i32x4_shl(q3, 24));
            v128_store(q_dst.add(j * 32).cast(), v128_or(p01, p23));
        }
        v128_store(sum8_dst.cast(), i32x4_shl(sum_as, 3));
    } else {
        let mut max_v = zero_f;
        for k in 0..valid_ch {
            let x = v128_load(ch_ptrs[k].cast());
            max_v = f32x4_pmax(max_v, f32x4_abs(x));
        }
        let is_zero = f32x4_eq(max_v, zero_f);
        let scale = f32x4_mul(max_v, f32x4_splat(1.0 / 127.0));
        let inv_scale = v128_andnot(f32x4_div(f32x4_splat(127.0), max_v), is_zero);
        v128_store(scale_dst.cast(), scale);

        let min_q = i32x4_splat(-127);
        let max_q = i32x4_splat(127);
        let mut sum_a = i32x4_splat(0);
        for j in 0..8 {
            let base = j * 4;
            let load_q = |idx: usize| -> v128 {
                if idx < valid_ch {
                    let x = v128_load(ch_ptrs[idx].cast());
                    let q = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(x, inv_scale)));
                    i32x4_min(i32x4_max(q, min_q), max_q)
                } else {
                    i32x4_splat(0)
                }
            };
            let q0 = load_q(base);
            let q1 = load_q(base + 1);
            let q2 = load_q(base + 2);
            let q3 = load_q(base + 3);
            sum_a = i32x4_add(sum_a, i32x4_add(i32x4_add(q0, q1), i32x4_add(q2, q3)));

            let p01 = v128_or(v128_and(q0, mask_ff), i32x4_shl(v128_and(q1, mask_ff), 8));
            let p23 = v128_or(i32x4_shl(v128_and(q2, mask_ff), 16), i32x4_shl(q3, 24));
            v128_store(q_dst.add(j * 32).cast(), v128_or(p01, p23));
        }
        v128_store(sum8_dst.cast(), i32x4_shl(sum_a, 3));
    }
}

#[cfg(target_feature = "relaxed-simd")]
#[inline]
unsafe fn unpack_4rows_q4_wasm_relaxed(
    weights: *const u8,
    row_bytes: usize,
    blocks: usize,
    need_bias: bool,
    w_u4_out: *mut u8,
    w_sc_out: *mut f32,
    w_bias_out: *mut f32,
) {
    let mask = i8x16_splat(0x0F);
    for g in 0..blocks {
        let g_off = g * 18;
        for c in 0..OUTPUTS {
            let p = weights.add(c * row_bytes + g_off);
            let s = half(u16::from_le_bytes([*p, *p.add(1)]));
            *w_sc_out.add(g * OUTPUTS + c) = s;
            let packed = v128_load(p.add(2).cast());
            let lo = v128_and(packed, mask);
            let hi = u8x16_shr(packed, 4);
            let dst = w_u4_out.add((g * OUTPUTS + c) * 32);
            v128_store(dst.cast(), lo);
            v128_store(dst.add(16).cast(), hi);
            if need_bias {
                let s16 = i16x8_add(
                    u16x8_extadd_pairwise_u8x16(lo),
                    u16x8_extadd_pairwise_u8x16(hi),
                );
                let s32 = i32x4_extadd_pairwise_i16x8(s16);
                let sum_u = i32x4_extract_lane::<0>(s32)
                    + i32x4_extract_lane::<1>(s32)
                    + i32x4_extract_lane::<2>(s32)
                    + i32x4_extract_lane::<3>(s32);
                *w_bias_out.add(g * OUTPUTS + c) = (sum_u - 256) as f32 * s;
            }
        }
    }
}

#[cfg(target_feature = "relaxed-simd")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn quantize_subpanel_relaxed<const ASYM: bool>(
    sp: usize,
    src: &[f32],
    channels: usize,
    frames: usize,
    total_frames: usize,
    groups: usize,
    q_ptr: *mut u8,
    s_ptr: *mut f32,
    sum8_ptr: *mut i32,
    nzp_ptr: *mut f32,
    stage_ptr: *mut [f32; 4],
) {
    const SUB: usize = 4;
    const PAN: usize = 8;
    let is_asym = ASYM;
    let panel = sp / 2;
    let half = sp & 1;
    let tf_start = sp * SUB;
    if tf_start >= total_frames {
        for g in 0..groups {
            let qb = q_ptr.add((panel * groups + g) * 256 + half * 16);
            for j in 0..8 {
                std::ptr::write_bytes(qb.add(j * 32), 0, 16);
            }
            let mo = (panel * groups + g) * PAN + half * SUB;
            for i in 0..SUB {
                *s_ptr.add(mo + i) = 0.0;
                *sum8_ptr.add(mo + i) = 0;
                if is_asym {
                    *nzp_ptr.add(mo + i) = 0.0;
                }
            }
        }
        return;
    }
    let valid_lanes = SUB.min(total_frames - tf_start);
    let b0 = tf_start / frames;
    let t0 = tf_start % frames;
    let fast = valid_lanes == SUB && t0 + SUB <= frames;

    for g in 0..groups {
        let c_start = g * GROUP_SIZE;
        let valid_ch = GROUP_SIZE.min(channels - c_start);
        let q_dst = q_ptr.add((panel * groups + g) * 256 + half * 16);
        let mo = (panel * groups + g) * PAN + half * SUB;

        let ptrs: [*const f32; 32] = if fast {
            let base = src.as_ptr().add((b0 * channels + c_start) * frames + t0);
            std::array::from_fn(|k| {
                if k < valid_ch {
                    base.add(k * frames)
                } else {
                    stage_ptr.cast::<f32>().cast_const()
                }
            })
        } else {
            for k in 0..valid_ch {
                let c = c_start + k;
                let row = stage_ptr.add(k).cast::<f32>();
                for lane in 0..valid_lanes {
                    let tf = tf_start + lane;
                    row.add(lane)
                        .write(src[((tf / frames) * channels + c) * frames + (tf % frames)]);
                }
                for lane in valid_lanes..SUB {
                    row.add(lane).write(0.0);
                }
            }
            std::array::from_fn(|k| stage_ptr.add(k).cast::<f32>().cast_const())
        };
        quantize_block_32x4_i8_relaxed::<ASYM>(
            ptrs,
            valid_ch,
            q_dst,
            s_ptr.add(mo),
            sum8_ptr.add(mo),
            if is_asym {
                nzp_ptr.add(mo)
            } else {
                s_ptr.add(mo)
            },
        );
    }
}

#[cfg(target_feature = "relaxed-simd")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_4rows_relaxed<const ASYM: bool>(
    ch_base: usize,
    weights: &[u8],
    row_bytes: usize,
    groups: usize,
    panels: usize,
    outputs: usize,
    frames: usize,
    total_frames: usize,
    bias: Option<&[f32]>,
    packed_q: &[u8],
    scales: &[f32],
    sums8: &[i32],
    neg_zp_scale: &[f32],
    w_u4_ptr: *mut u8,
    w_sc_ptr: *mut f32,
    w_bias_ptr: *mut f32,
    out_base: *mut f32,
) {
    const SUB: usize = 4;
    const PAN: usize = 8;
    let is_asym = ASYM;

    unpack_4rows_q4_wasm_relaxed(
        weights.as_ptr().add(ch_base * row_bytes),
        row_bytes,
        groups,
        is_asym,
        w_u4_ptr,
        w_sc_ptr,
        w_bias_ptr,
    );
    let b4: [f32; OUTPUTS] = bias.map_or([0.0; OUTPUTS], |b| {
        b[ch_base..ch_base + OUTPUTS].try_into().unwrap()
    });

    for panel in 0..panels {
        let mut out0 = [f32x4_splat(0.0); OUTPUTS];
        let mut out1 = [f32x4_splat(0.0); OUTPUTS];
        let q_panel = packed_q.as_ptr().add(panel * groups * 256);
        let s_panel = scales.as_ptr().add(panel * groups * PAN);
        let sum_panel = sums8.as_ptr().add(panel * groups * PAN);
        let nzp_panel = if is_asym {
            neg_zp_scale.as_ptr().add(panel * groups * PAN)
        } else {
            std::ptr::null()
        };

        for g in 0..groups {
            let x_g = q_panel.add(g * 256);
            let w_g = w_u4_ptr.add(g * OUTPUTS * 32);

            let mo = g * PAN;
            let sa0 = v128_load(s_panel.add(mo).cast());
            let sa1 = v128_load(s_panel.add(mo + SUB).cast());
            let sum8_0 = v128_load(sum_panel.add(mo).cast());
            let sum8_1 = v128_load(sum_panel.add(mo + SUB).cast());

            #[cfg(feature = "wasm-relaxed-sdot")]
            let accs = {
                // ARM64-friendly path: maps directly to single-instruction NEON SDOT
                // (`i32x4.relaxed_dot_i8x16_i7x16_add_s`). Initializing accumulators to
                // `-sum8` folds the signed-offset subtraction into the dot loop bit-exactly.
                let neg0 = i32x4_neg(sum8_0);
                let neg1 = i32x4_neg(sum8_1);
                let (mut d0_0, mut d0_1) = (neg0, neg1);
                let (mut d1_0, mut d1_1) = (neg0, neg1);
                let (mut d2_0, mut d2_1) = (neg0, neg1);
                let (mut d3_0, mut d3_1) = (neg0, neg1);
                for j in 0..8 {
                    let xj = x_g.add(j * 32);
                    let x0 = v128_load(xj.cast());
                    let x1 = v128_load(xj.add(16).cast());
                    let wj = w_g.add(j * 4);
                    let w0 = i32x4_splat(std::ptr::read_unaligned(wj.cast()));
                    d0_0 = i32x4_relaxed_dot_i8x16_i7x16_add(x0, w0, d0_0);
                    d0_1 = i32x4_relaxed_dot_i8x16_i7x16_add(x1, w0, d0_1);
                    let w1 = i32x4_splat(std::ptr::read_unaligned(wj.add(32).cast()));
                    d1_0 = i32x4_relaxed_dot_i8x16_i7x16_add(x0, w1, d1_0);
                    d1_1 = i32x4_relaxed_dot_i8x16_i7x16_add(x1, w1, d1_1);
                    let w2 = i32x4_splat(std::ptr::read_unaligned(wj.add(64).cast()));
                    d2_0 = i32x4_relaxed_dot_i8x16_i7x16_add(x0, w2, d2_0);
                    d2_1 = i32x4_relaxed_dot_i8x16_i7x16_add(x1, w2, d2_1);
                    let w3 = i32x4_splat(std::ptr::read_unaligned(wj.add(96).cast()));
                    d3_0 = i32x4_relaxed_dot_i8x16_i7x16_add(x0, w3, d3_0);
                    d3_1 = i32x4_relaxed_dot_i8x16_i7x16_add(x1, w3, d3_1);
                }
                [(d0_0, d0_1), (d1_0, d1_1), (d2_0, d2_1), (d3_0, d3_1)]
            };

            #[cfg(not(feature = "wasm-relaxed-sdot"))]
            let accs = {
                // Use i16x8_relaxed_dot_i8x16_i7x16 + 8-way i16x8_add + single i32x4_dot_i16x8(ones)!
                // Exact saturation-free bound: 8 * 2 * 128 * 15 = 30,720 <= 32,767!
                // On x86 without VNNI (Zen 3), cuts multiply uops by 1.78x vs i32x4_relaxed_dot_add!
                let x0 = v128_load(x_g.cast());
                let x1 = v128_load(x_g.add(16).cast());
                let w0 = i32x4_splat(std::ptr::read_unaligned(w_g.cast()));
                let mut a0_0 = i16x8_relaxed_dot_i8x16_i7x16(x0, w0);
                let mut a0_1 = i16x8_relaxed_dot_i8x16_i7x16(x1, w0);
                let w1 = i32x4_splat(std::ptr::read_unaligned(w_g.add(32).cast()));
                let mut a1_0 = i16x8_relaxed_dot_i8x16_i7x16(x0, w1);
                let mut a1_1 = i16x8_relaxed_dot_i8x16_i7x16(x1, w1);
                let w2 = i32x4_splat(std::ptr::read_unaligned(w_g.add(64).cast()));
                let mut a2_0 = i16x8_relaxed_dot_i8x16_i7x16(x0, w2);
                let mut a2_1 = i16x8_relaxed_dot_i8x16_i7x16(x1, w2);
                let w3 = i32x4_splat(std::ptr::read_unaligned(w_g.add(96).cast()));
                let mut a3_0 = i16x8_relaxed_dot_i8x16_i7x16(x0, w3);
                let mut a3_1 = i16x8_relaxed_dot_i8x16_i7x16(x1, w3);
                for j in 1..8 {
                    let xj = x_g.add(j * 32);
                    let x0 = v128_load(xj.cast());
                    let x1 = v128_load(xj.add(16).cast());
                    let wj = w_g.add(j * 4);
                    let w0 = i32x4_splat(std::ptr::read_unaligned(wj.cast()));
                    a0_0 = i16x8_add(a0_0, i16x8_relaxed_dot_i8x16_i7x16(x0, w0));
                    a0_1 = i16x8_add(a0_1, i16x8_relaxed_dot_i8x16_i7x16(x1, w0));
                    let w1 = i32x4_splat(std::ptr::read_unaligned(wj.add(32).cast()));
                    a1_0 = i16x8_add(a1_0, i16x8_relaxed_dot_i8x16_i7x16(x0, w1));
                    a1_1 = i16x8_add(a1_1, i16x8_relaxed_dot_i8x16_i7x16(x1, w1));
                    let w2 = i32x4_splat(std::ptr::read_unaligned(wj.add(64).cast()));
                    a2_0 = i16x8_add(a2_0, i16x8_relaxed_dot_i8x16_i7x16(x0, w2));
                    a2_1 = i16x8_add(a2_1, i16x8_relaxed_dot_i8x16_i7x16(x1, w2));
                    let w3 = i32x4_splat(std::ptr::read_unaligned(wj.add(96).cast()));
                    a3_0 = i16x8_add(a3_0, i16x8_relaxed_dot_i8x16_i7x16(x0, w3));
                    a3_1 = i16x8_add(a3_1, i16x8_relaxed_dot_i8x16_i7x16(x1, w3));
                }
                let ones = i16x8_splat(1);
                [
                    (
                        i32x4_sub(i32x4_dot_i16x8(a0_0, ones), sum8_0),
                        i32x4_sub(i32x4_dot_i16x8(a0_1, ones), sum8_1),
                    ),
                    (
                        i32x4_sub(i32x4_dot_i16x8(a1_0, ones), sum8_0),
                        i32x4_sub(i32x4_dot_i16x8(a1_1, ones), sum8_1),
                    ),
                    (
                        i32x4_sub(i32x4_dot_i16x8(a2_0, ones), sum8_0),
                        i32x4_sub(i32x4_dot_i16x8(a2_1, ones), sum8_1),
                    ),
                    (
                        i32x4_sub(i32x4_dot_i16x8(a3_0, ones), sum8_0),
                        i32x4_sub(i32x4_dot_i16x8(a3_1, ones), sum8_1),
                    ),
                ]
            };

            if is_asym {
                let nzp0 = v128_load(nzp_panel.add(mo).cast());
                let nzp1 = v128_load(nzp_panel.add(mo + SUB).cast());
                for c in 0..OUTPUTS {
                    let sw = f32x4_splat(*w_sc_ptr.add(g * OUTPUTS + c));
                    let wb = f32x4_splat(*w_bias_ptr.add(g * OUTPUTS + c));
                    let d0 = f32x4_convert_i32x4(accs[c].0);
                    let d1 = f32x4_convert_i32x4(accs[c].1);
                    let c0 = f32x4_madd(d0, f32x4_mul(sw, sa0), f32x4_mul(wb, nzp0));
                    let c1 = f32x4_madd(d1, f32x4_mul(sw, sa1), f32x4_mul(wb, nzp1));
                    out0[c] = f32x4_add(out0[c], c0);
                    out1[c] = f32x4_add(out1[c], c1);
                }
            } else {
                for c in 0..OUTPUTS {
                    let sw = f32x4_splat(*w_sc_ptr.add(g * OUTPUTS + c));
                    let d0 = f32x4_convert_i32x4(accs[c].0);
                    let d1 = f32x4_convert_i32x4(accs[c].1);
                    out0[c] = f32x4_madd(d0, f32x4_mul(sw, sa0), out0[c]);
                    out1[c] = f32x4_madd(d1, f32x4_mul(sw, sa1), out1[c]);
                }
            }
        }

        store_panel_8_ncl_wasm(
            out_base,
            outputs,
            frames,
            total_frames,
            ch_base,
            panel * PAN,
            out0,
            out1,
            b4,
        );
    }
}

#[cfg(target_feature = "relaxed-simd")]
unsafe fn pointwise_conv1d_q4_wasm_relaxed<const ASYM: bool>(
    pool: &mut Pool,
    ws: &mut Workspace,
    src: &[f32],
    batches: usize,
    channels: usize,
    frames: usize,
    weights: &[u8],
    outputs: usize,
    bias: Option<&[f32]>,
    output: &mut [f32],
) -> bool {
    const SUB: usize = 4;
    const PAN: usize = 8;
    let groups = channels.div_ceil(GROUP_SIZE);
    if outputs == 0
        || !outputs.is_multiple_of(OUTPUTS)
        || groups == 0
        || groups > MAX_GROUPS
        || batches == 0
        || frames == 0
    {
        return false;
    }
    let total_frames = batches * frames;
    let panels = total_frames.div_ceil(PAN);
    let is_asym = ASYM;

    let q_need = panels * groups * 256;
    if ws.packed_q.len() < q_need {
        ws.packed_q.resize(q_need, 0);
    }
    let m_need = panels * groups * PAN;
    if ws.scales.len() < m_need {
        ws.scales.resize(m_need, 0.0);
    }
    if ws.sums8.len() < m_need {
        ws.sums8.resize(m_need, 0);
    }
    if is_asym && ws.neg_zp_scale.len() < m_need {
        ws.neg_zp_scale.resize(m_need, 0.0);
    }

    #[cfg(not(target_feature = "atomics"))]
    {
        let _ = pool;
        let q_ptr = ws.packed_q.as_mut_ptr();
        let s_ptr = ws.scales.as_mut_ptr();
        let sum8_ptr = ws.sums8.as_mut_ptr();
        let nzp_ptr = ws.neg_zp_scale.as_mut_ptr();
        let mut stage = std::mem::MaybeUninit::<[[f32; SUB]; GROUP_SIZE]>::uninit();
        let stage_ptr = stage.as_mut_ptr().cast::<[f32; SUB]>();
        let subpanels = panels * 2;
        for sp in 0..subpanels {
            quantize_subpanel_relaxed::<ASYM>(
                sp,
                src,
                channels,
                frames,
                total_frames,
                groups,
                q_ptr,
                s_ptr,
                sum8_ptr,
                nzp_ptr,
                stage_ptr,
            );
        }

        let row_bytes = Kind::Q4.row_bytes(channels);
        let mut w_u4 = std::mem::MaybeUninit::<[u8; MAX_GROUPS * OUTPUTS * 32]>::uninit();
        let mut w_sc = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
        let mut w_bias = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
        let w_u4_ptr = w_u4.as_mut_ptr().cast::<u8>();
        let w_sc_ptr = w_sc.as_mut_ptr().cast::<f32>();
        let w_bias_ptr = w_bias.as_mut_ptr().cast::<f32>();
        let out_base = output.as_mut_ptr();
        for ch_base in (0..outputs).step_by(OUTPUTS) {
            gemm_4rows_relaxed::<ASYM>(
                ch_base,
                weights,
                row_bytes,
                groups,
                panels,
                outputs,
                frames,
                total_frames,
                bias,
                &ws.packed_q,
                &ws.scales,
                &ws.sums8,
                &ws.neg_zp_scale,
                w_u4_ptr,
                w_sc_ptr,
                w_bias_ptr,
                out_base,
            );
        }
    }

    #[cfg(target_feature = "atomics")]
    {
        let q_addr = ws.packed_q.as_mut_ptr() as usize;
        let s_addr = ws.scales.as_mut_ptr() as usize;
        let sum8_addr = ws.sums8.as_mut_ptr() as usize;
        let nzp_addr = ws.neg_zp_scale.as_mut_ptr() as usize;

        pool.parallel_for(panels, src.len().saturating_mul(8), |panel| unsafe {
            let mut stage = std::mem::MaybeUninit::<[[f32; SUB]; GROUP_SIZE]>::uninit();
            let stage_ptr = stage.as_mut_ptr().cast::<[f32; SUB]>();
            for half in 0..2 {
                quantize_subpanel_relaxed::<ASYM>(
                    panel * 2 + half,
                    src,
                    channels,
                    frames,
                    total_frames,
                    groups,
                    q_addr as *mut u8,
                    s_addr as *mut f32,
                    sum8_addr as *mut i32,
                    nzp_addr as *mut f32,
                    stage_ptr,
                );
            }
        });

        let row_bytes = Kind::Q4.row_bytes(channels);
        let out_base_addr = output.as_mut_ptr() as usize;
        let out_groups = outputs / OUTPUTS;
        let packed_q = ws.packed_q.as_slice();
        let scales = ws.scales.as_slice();
        let sums8 = ws.sums8.as_slice();
        let neg_zp_scale = ws.neg_zp_scale.as_slice();

        pool.parallel_for(out_groups, output.len().saturating_mul(channels), |grp| unsafe {
            let mut w_u4 = std::mem::MaybeUninit::<[u8; MAX_GROUPS * OUTPUTS * 32]>::uninit();
            let mut w_sc = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
            let mut w_bias = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
            gemm_4rows_relaxed::<ASYM>(
                grp * OUTPUTS,
                weights,
                row_bytes,
                groups,
                panels,
                outputs,
                frames,
                total_frames,
                bias,
                packed_q,
                scales,
                sums8,
                neg_zp_scale,
                w_u4.as_mut_ptr().cast::<u8>(),
                w_sc.as_mut_ptr().cast::<f32>(),
                w_bias.as_mut_ptr().cast::<f32>(),
                out_base_addr as *mut f32,
            );
        });
    }
    true
}

#[cfg(not(target_feature = "relaxed-simd"))]
#[inline]
unsafe fn quantize_block_32x4_i16_dot<const ASYM: bool>(
    ch_ptrs: [*const f32; 32],
    valid_ch: usize,
    q_dst: *mut u8,
    scale_dst: *mut f32,
    nzp_dst: *mut f32,
) {
    let zero_f = f32x4_splat(0.0);
    let mask_ffff = i32x4_splat(0xFFFF);

    if ASYM {
        let mut lo = zero_f;
        let mut hi = zero_f;
        for k in 0..valid_ch {
            let x = v128_load(ch_ptrs[k].cast());
            lo = f32x4_pmin(lo, x);
            hi = f32x4_pmax(hi, x);
        }
        let range = f32x4_sub(hi, lo);
        let is_zero = f32x4_eq(range, zero_f);
        let scale = f32x4_mul(range, f32x4_splat(1.0 / 255.0));
        let inv_scale = v128_andnot(f32x4_div(f32x4_splat(255.0), range), is_zero);
        v128_store(scale_dst.cast(), scale);

        let min_u = i32x4_splat(0);
        let max_u = i32x4_splat(255);
        let zp_raw = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(f32x4_neg(lo), inv_scale)));
        let zp = v128_andnot(i32x4_min(i32x4_max(zp_raw, min_u), max_u), is_zero);
        let zp_f = f32x4_convert_i32x4(zp);
        v128_store(nzp_dst.cast(), f32x4_neg(f32x4_mul(zp_f, scale)));

        // Store u_a directly as i16 in [0, 255] (zero shift needed since i16 holds [0, 255]!).
        for j in 0..16 {
            let base = j * 2;
            let load_u = |idx: usize| -> v128 {
                if idx < valid_ch {
                    let x = v128_load(ch_ptrs[idx].cast());
                    let u = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_madd(x, inv_scale, zp_f)));
                    i32x4_min(i32x4_max(u, min_u), max_u)
                } else {
                    zp
                }
            };
            let u0 = load_u(base);
            let u1 = load_u(base + 1);
            let packed = v128_or(v128_and(u0, mask_ffff), i32x4_shl(u1, 16));
            v128_store(q_dst.add(j * 32).cast(), packed);
        }
    } else {
        let mut max_v = zero_f;
        for k in 0..valid_ch {
            let x = v128_load(ch_ptrs[k].cast());
            max_v = f32x4_pmax(max_v, f32x4_abs(x));
        }
        let is_zero = f32x4_eq(max_v, zero_f);
        let scale = f32x4_mul(max_v, f32x4_splat(1.0 / 127.0));
        let inv_scale = v128_andnot(f32x4_div(f32x4_splat(127.0), max_v), is_zero);
        v128_store(scale_dst.cast(), scale);

        let min_q = i32x4_splat(-127);
        let max_q = i32x4_splat(127);
        for j in 0..16 {
            let base = j * 2;
            let load_q = |idx: usize| -> v128 {
                if idx < valid_ch {
                    let x = v128_load(ch_ptrs[idx].cast());
                    let q = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(x, inv_scale)));
                    i32x4_min(i32x4_max(q, min_q), max_q)
                } else {
                    i32x4_splat(0)
                }
            };
            let q0 = load_q(base);
            let q1 = load_q(base + 1);
            let packed = v128_or(v128_and(q0, mask_ffff), i32x4_shl(q1, 16));
            v128_store(q_dst.add(j * 32).cast(), packed);
        }
    }
}

#[cfg(not(target_feature = "relaxed-simd"))]
#[inline]
unsafe fn unpack_4rows_to_i16_wasm(
    weights: *const u8,
    row_bytes: usize,
    blocks: usize,
    need_bias: bool,
    w_i16_out: *mut i16,
    w_sc_out: *mut f32,
    w_bias_out: *mut f32,
) {
    let block_bytes = Kind::Q4.row_bytes(GROUP_SIZE);
    let mask = i8x16_splat(0x0F);
    let eight = i8x16_splat(8);
    for g in 0..blocks {
        let g_off = g * block_bytes;
        for c in 0..OUTPUTS {
            let p = weights.add(c * row_bytes + g_off);
            let s = half(u16::from_le_bytes([*p, *p.add(1)]));
            *w_sc_out.add(g * OUTPUTS + c) = s;
            let (s_lo, s_hi) = {
                let packed = v128_load(p.add(2).cast());
                let u_lo = v128_and(packed, mask);
                let u_hi = u8x16_shr(packed, 4);
                (i8x16_sub(u_lo, eight), i8x16_sub(u_hi, eight))
            };
            let dst = w_i16_out.add((g * OUTPUTS + c) * 32);
            let w0 = i16x8_extend_low_i8x16(s_lo);
            let w1 = i16x8_extend_high_i8x16(s_lo);
            let w2 = i16x8_extend_low_i8x16(s_hi);
            let w3 = i16x8_extend_high_i8x16(s_hi);
            v128_store(dst.cast(), w0);
            v128_store(dst.add(8).cast(), w1);
            v128_store(dst.add(16).cast(), w2);
            v128_store(dst.add(24).cast(), w3);
            if need_bias {
                let sum16 = i16x8_add(i16x8_add(w0, w1), i16x8_add(w2, w3));
                let sum32 = i32x4_extadd_pairwise_i16x8(sum16);
                let sum_w = i32x4_extract_lane::<0>(sum32)
                    + i32x4_extract_lane::<1>(sum32)
                    + i32x4_extract_lane::<2>(sum32)
                    + i32x4_extract_lane::<3>(sum32);
                *w_bias_out.add(g * OUTPUTS + c) = sum_w as f32 * s;
            }
        }
    }
}

#[cfg(not(target_feature = "relaxed-simd"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn quantize_subpanel_dot16<const ASYM: bool>(
    sp: usize,
    src: &[f32],
    channels: usize,
    frames: usize,
    total_frames: usize,
    groups: usize,
    q_ptr: *mut u8,
    s_ptr: *mut f32,
    nzp_ptr: *mut f32,
    stage_ptr: *mut [f32; 4],
) {
    const SUB: usize = 4;
    const PAN: usize = 8;
    let is_asym = ASYM;
    let panel = sp / 2;
    let half = sp & 1;
    let tf_start = sp * SUB;
    if tf_start >= total_frames {
        for g in 0..groups {
            let qb = q_ptr.add((panel * groups + g) * 512 + half * 16);
            for j in 0..16 {
                std::ptr::write_bytes(qb.add(j * 32), 0, 16);
            }
            let mo = (panel * groups + g) * PAN + half * SUB;
            for i in 0..SUB {
                *s_ptr.add(mo + i) = 0.0;
                if is_asym {
                    *nzp_ptr.add(mo + i) = 0.0;
                }
            }
        }
        return;
    }
    let valid_lanes = SUB.min(total_frames - tf_start);
    let b0 = tf_start / frames;
    let t0 = tf_start % frames;
    let fast = valid_lanes == SUB && t0 + SUB <= frames;

    for g in 0..groups {
        let c_start = g * GROUP_SIZE;
        let valid_ch = GROUP_SIZE.min(channels - c_start);
        let q_dst = q_ptr.add((panel * groups + g) * 512 + half * 16);
        let mo = (panel * groups + g) * PAN + half * SUB;

        let ptrs: [*const f32; 32] = if fast {
            let base = src.as_ptr().add((b0 * channels + c_start) * frames + t0);
            std::array::from_fn(|k| {
                if k < valid_ch {
                    base.add(k * frames)
                } else {
                    stage_ptr.cast::<f32>().cast_const()
                }
            })
        } else {
            for k in 0..valid_ch {
                let c = c_start + k;
                let row = stage_ptr.add(k).cast::<f32>();
                for lane in 0..valid_lanes {
                    let tf = tf_start + lane;
                    row.add(lane)
                        .write(src[((tf / frames) * channels + c) * frames + (tf % frames)]);
                }
                for lane in valid_lanes..SUB {
                    row.add(lane).write(0.0);
                }
            }
            std::array::from_fn(|k| stage_ptr.add(k).cast::<f32>().cast_const())
        };
        quantize_block_32x4_i16_dot::<ASYM>(
            ptrs,
            valid_ch,
            q_dst,
            s_ptr.add(mo),
            if is_asym {
                nzp_ptr.add(mo)
            } else {
                s_ptr.add(mo)
            },
        );
    }
}

#[cfg(not(target_feature = "relaxed-simd"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_4rows_dot16<const ASYM: bool>(
    ch_base: usize,
    w_bytes: &[u8],
    row_bytes: usize,
    groups: usize,
    panels: usize,
    outputs: usize,
    frames: usize,
    total_frames: usize,
    bias: Option<&[f32]>,
    packed_q: &[u8],
    scales: &[f32],
    neg_zp_scale: &[f32],
    w_i16_ptr: *mut i16,
    w_sc_ptr: *mut f32,
    w_bias_ptr: *mut f32,
    out_base: *mut f32,
) {
    const SUB: usize = 4;
    const PAN: usize = 8;
    let is_asym = ASYM;

    unpack_4rows_to_i16_wasm(
        w_bytes.as_ptr().add(ch_base * row_bytes),
        row_bytes,
        groups,
        is_asym,
        w_i16_ptr,
        w_sc_ptr,
        w_bias_ptr,
    );
    let b4: [f32; OUTPUTS] = bias.map_or([0.0; OUTPUTS], |b| {
        b[ch_base..ch_base + OUTPUTS].try_into().unwrap()
    });

    for panel in 0..panels {
        let mut out0 = [f32x4_splat(0.0); OUTPUTS];
        let mut out1 = [f32x4_splat(0.0); OUTPUTS];
        let q_panel = packed_q.as_ptr().add(panel * groups * 512);
        let s_panel = scales.as_ptr().add(panel * groups * PAN);
        let nzp_panel = if is_asym {
            neg_zp_scale.as_ptr().add(panel * groups * PAN)
        } else {
            std::ptr::null()
        };

        for g in 0..groups {
            let x_g = q_panel.add(g * 512);
            let w_g = w_i16_ptr.add(g * OUTPUTS * 32);

            let z = i32x4_splat(0);
            let mut a0_0 = z;
            let mut a0_1 = z;
            let mut a1_0 = z;
            let mut a1_1 = z;
            let mut a2_0 = z;
            let mut a2_1 = z;
            let mut a3_0 = z;
            let mut a3_1 = z;

            for j in 0..16 {
                let xj = x_g.add(j * 32);
                let x0 = v128_load(xj.cast());
                let x1 = v128_load(xj.add(16).cast());
                let wj = w_g.add(j * 2);
                let w0 = i32x4_splat(std::ptr::read_unaligned(wj.cast()));
                a0_0 = i32x4_add(a0_0, i32x4_dot_i16x8(x0, w0));
                a0_1 = i32x4_add(a0_1, i32x4_dot_i16x8(x1, w0));
                let w1 = i32x4_splat(std::ptr::read_unaligned(wj.add(32).cast()));
                a1_0 = i32x4_add(a1_0, i32x4_dot_i16x8(x0, w1));
                a1_1 = i32x4_add(a1_1, i32x4_dot_i16x8(x1, w1));
                let w2 = i32x4_splat(std::ptr::read_unaligned(wj.add(64).cast()));
                a2_0 = i32x4_add(a2_0, i32x4_dot_i16x8(x0, w2));
                a2_1 = i32x4_add(a2_1, i32x4_dot_i16x8(x1, w2));
                let w3 = i32x4_splat(std::ptr::read_unaligned(wj.add(96).cast()));
                a3_0 = i32x4_add(a3_0, i32x4_dot_i16x8(x0, w3));
                a3_1 = i32x4_add(a3_1, i32x4_dot_i16x8(x1, w3));
            }

            let mo = g * PAN;
            let sa0 = v128_load(s_panel.add(mo).cast());
            let sa1 = v128_load(s_panel.add(mo + SUB).cast());
            let accs = [(a0_0, a0_1), (a1_0, a1_1), (a2_0, a2_1), (a3_0, a3_1)];

            if is_asym {
                let nzp0 = v128_load(nzp_panel.add(mo).cast());
                let nzp1 = v128_load(nzp_panel.add(mo + SUB).cast());
                for c in 0..OUTPUTS {
                    let sw = f32x4_splat(*w_sc_ptr.add(g * OUTPUTS + c));
                    let wb = f32x4_splat(*w_bias_ptr.add(g * OUTPUTS + c));
                    let d0 = f32x4_convert_i32x4(accs[c].0);
                    let d1 = f32x4_convert_i32x4(accs[c].1);
                    let c0 = f32x4_madd(d0, f32x4_mul(sw, sa0), f32x4_mul(wb, nzp0));
                    let c1 = f32x4_madd(d1, f32x4_mul(sw, sa1), f32x4_mul(wb, nzp1));
                    out0[c] = f32x4_add(out0[c], c0);
                    out1[c] = f32x4_add(out1[c], c1);
                }
            } else {
                for c in 0..OUTPUTS {
                    let sw = f32x4_splat(*w_sc_ptr.add(g * OUTPUTS + c));
                    let d0 = f32x4_convert_i32x4(accs[c].0);
                    let d1 = f32x4_convert_i32x4(accs[c].1);
                    out0[c] = f32x4_madd(d0, f32x4_mul(sw, sa0), out0[c]);
                    out1[c] = f32x4_madd(d1, f32x4_mul(sw, sa1), out1[c]);
                }
            }
        }

        store_panel_8_ncl_wasm(
            out_base,
            outputs,
            frames,
            total_frames,
            ch_base,
            panel * PAN,
            out0,
            out1,
            b4,
        );
    }
}

#[cfg(not(target_feature = "relaxed-simd"))]
unsafe fn pointwise_conv1d_wasm_simd128_dot16<const ASYM: bool>(
    pool: &mut Pool,
    ws: &mut Workspace,
    src: &[f32],
    batches: usize,
    channels: usize,
    frames: usize,
    weights: &[u8],
    outputs: usize,
    bias: Option<&[f32]>,
    output: &mut [f32],
) -> bool {
    const SUB: usize = 4;
    const PAN: usize = 8;
    let w_bytes = weights;
    let groups = channels.div_ceil(GROUP_SIZE);
    if outputs == 0
        || !outputs.is_multiple_of(OUTPUTS)
        || groups == 0
        || groups > MAX_GROUPS
        || batches == 0
        || frames == 0
    {
        return false;
    }
    let total_frames = batches * frames;
    let panels = total_frames.div_ceil(PAN);
    let is_asym = ASYM;

    let q_need = panels * groups * 512;
    if ws.packed_q.len() < q_need {
        ws.packed_q.resize(q_need, 0);
    }
    let m_need = panels * groups * PAN;
    if ws.scales.len() < m_need {
        ws.scales.resize(m_need, 0.0);
    }
    if is_asym && ws.neg_zp_scale.len() < m_need {
        ws.neg_zp_scale.resize(m_need, 0.0);
    }

    #[cfg(not(target_feature = "atomics"))]
    {
        let _ = pool;
        let q_ptr = ws.packed_q.as_mut_ptr();
        let s_ptr = ws.scales.as_mut_ptr();
        let nzp_ptr = ws.neg_zp_scale.as_mut_ptr();
        let mut stage = std::mem::MaybeUninit::<[[f32; SUB]; GROUP_SIZE]>::uninit();
        let stage_ptr = stage.as_mut_ptr().cast::<[f32; SUB]>();
        let subpanels = panels * 2;
        for sp in 0..subpanels {
            quantize_subpanel_dot16::<ASYM>(
                sp,
                src,
                channels,
                frames,
                total_frames,
                groups,
                q_ptr,
                s_ptr,
                nzp_ptr,
                stage_ptr,
            );
        }

        let row_bytes = Kind::Q4.row_bytes(channels);
        let mut w_i16 = std::mem::MaybeUninit::<[i16; MAX_GROUPS * OUTPUTS * 32]>::uninit();
        let mut w_sc = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
        let mut w_bias = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
        let w_i16_ptr = w_i16.as_mut_ptr().cast::<i16>();
        let w_sc_ptr = w_sc.as_mut_ptr().cast::<f32>();
        let w_bias_ptr = w_bias.as_mut_ptr().cast::<f32>();
        let out_base = output.as_mut_ptr();
        for ch_base in (0..outputs).step_by(OUTPUTS) {
            gemm_4rows_dot16::<ASYM>(
                ch_base,
                w_bytes,
                row_bytes,
                groups,
                panels,
                outputs,
                frames,
                total_frames,
                bias,
                &ws.packed_q,
                &ws.scales,
                &ws.neg_zp_scale,
                w_i16_ptr,
                w_sc_ptr,
                w_bias_ptr,
                out_base,
            );
        }
    }

    #[cfg(target_feature = "atomics")]
    {
        let q_addr = ws.packed_q.as_mut_ptr() as usize;
        let s_addr = ws.scales.as_mut_ptr() as usize;
        let nzp_addr = ws.neg_zp_scale.as_mut_ptr() as usize;

        pool.parallel_for(panels, src.len().saturating_mul(8), |panel| unsafe {
            let mut stage = std::mem::MaybeUninit::<[[f32; SUB]; GROUP_SIZE]>::uninit();
            let stage_ptr = stage.as_mut_ptr().cast::<[f32; SUB]>();
            for half in 0..2 {
                quantize_subpanel_dot16::<ASYM>(
                    panel * 2 + half,
                    src,
                    channels,
                    frames,
                    total_frames,
                    groups,
                    q_addr as *mut u8,
                    s_addr as *mut f32,
                    nzp_addr as *mut f32,
                    stage_ptr,
                );
            }
        });

        let row_bytes = Kind::Q4.row_bytes(channels);
        let out_base_addr = output.as_mut_ptr() as usize;
        let out_groups = outputs / OUTPUTS;
        let packed_q = ws.packed_q.as_slice();
        let scales = ws.scales.as_slice();
        let neg_zp_scale = ws.neg_zp_scale.as_slice();

        pool.parallel_for(out_groups, output.len().saturating_mul(channels), |grp| unsafe {
            let mut w_i16 = std::mem::MaybeUninit::<[i16; MAX_GROUPS * OUTPUTS * 32]>::uninit();
            let mut w_sc = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
            let mut w_bias = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
            gemm_4rows_dot16::<ASYM>(
                grp * OUTPUTS,
                w_bytes,
                row_bytes,
                groups,
                panels,
                outputs,
                frames,
                total_frames,
                bias,
                packed_q,
                scales,
                neg_zp_scale,
                w_i16.as_mut_ptr().cast::<i16>(),
                w_sc.as_mut_ptr().cast::<f32>(),
                w_bias.as_mut_ptr().cast::<f32>(),
                out_base_addr as *mut f32,
            );
        });
    }
    true
}

#[inline]
unsafe fn store_sub4_ncl_wasm(
    out_base: *mut f32,
    outputs: usize,
    frames_per_batch: usize,
    total_frames: usize,
    ch_base: usize,
    first: usize,
    out_v: [v128; OUTPUTS],
    bias: [f32; OUTPUTS],
) {
    let lanes = 4.min(total_frames.saturating_sub(first));
    if lanes == 0 {
        return;
    }
    let b0 = first / frames_per_batch;
    let t0 = first % frames_per_batch;
    let fast = lanes == 4 && t0 + 4 <= frames_per_batch;
    for c in 0..OUTPUTS {
        let v = f32x4_add(out_v[c], f32x4_splat(bias[c]));
        let ch = ch_base + c;
        if fast {
            v128_store(
                out_base
                    .add((b0 * outputs + ch) * frames_per_batch + t0)
                    .cast(),
                v,
            );
        } else {
            let mut tmp = [0.0f32; 4];
            v128_store(tmp.as_mut_ptr().cast(), v);
            for lane in 0..lanes {
                let tf = first + lane;
                *out_base.add(
                    ((tf / frames_per_batch) * outputs + ch) * frames_per_batch
                        + (tf % frames_per_batch),
                ) = tmp[lane];
            }
        }
    }
}

#[inline]
unsafe fn store_panel_8_ncl_wasm(
    out_base: *mut f32,
    outputs: usize,
    frames_per_batch: usize,
    total_frames: usize,
    ch_base: usize,
    first: usize,
    out0: [v128; OUTPUTS],
    out1: [v128; OUTPUTS],
    bias: [f32; OUTPUTS],
) {
    store_sub4_ncl_wasm(
        out_base,
        outputs,
        frames_per_batch,
        total_frames,
        ch_base,
        first,
        out0,
        bias,
    );
    if first + 4 < total_frames {
        store_sub4_ncl_wasm(
            out_base,
            outputs,
            frames_per_batch,
            total_frames,
            ch_base,
            first + 4,
            out1,
            bias,
        );
    }
}
