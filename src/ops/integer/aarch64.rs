//! AArch64 group-32 asymmetric W4A8, adapted from 88a95ac.
use super::{Geometry, GROUP_SIZE, MAX_GROUPS};
use crate::format::Kind;
use crate::ops::dot::half;
use crate::ops::pool::Pool;
use std::arch::aarch64::*;

const OUTPUTS: usize = 4;

#[derive(Default)]
pub(super) struct Workspace {
    packed_q: Vec<u8>,
    scales: Vec<f32>,
    neg_zp_scale: Vec<f32>,
    total_frames: usize,
    groups: usize,
    panels: usize,
}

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
    pointwise_conv1d_ncl_aarch64(
        pool, ws, src, batches, channels, frames, weights, outputs, bias, output,
    );
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn quantize_block_32x4_i8_neon(
    ch_ptrs: [*const f32; 32],
    valid_ch: usize,
    q_dst: *mut u8,
    scale_dst: *mut f32,
    nzp_dst: *mut f32,
) {
    let zero_f = vdupq_n_f32(0.0);
    let mask_ff = vdupq_n_u32(0xFF);

    let mut lo = zero_f;
    let mut hi = zero_f;
    for k in 0..valid_ch {
        let x = vld1q_f32(ch_ptrs[k]);
        lo = vminq_f32(lo, x);
        hi = vmaxq_f32(hi, x);
    }
    let range = vsubq_f32(hi, lo);
    let is_zero = vceqq_f32(range, zero_f);
    let scale = vmulq_f32(range, vdupq_n_f32(1.0 / 255.0));
    let inv_raw = vdivq_f32(vdupq_n_f32(255.0), range);
    let inv_scale = vbslq_f32(is_zero, zero_f, inv_raw);
    vst1q_f32(scale_dst, scale);

    let min_u = vdupq_n_s32(0);
    let max_u = vdupq_n_s32(255);
    let c128 = vdupq_n_s32(128);
    let zp_raw = vcvtnq_s32_f32(vmulq_f32(vnegq_f32(lo), inv_scale));
    let zp_clamped = vminq_s32(vmaxq_s32(zp_raw, min_u), max_u);
    let zp = vbslq_s32(is_zero, min_u, zp_clamped);
    let zp_f = vcvtq_f32_s32(zp);
    let zp_shifted = vsubq_s32(zp, c128);
    vst1q_f32(
        nzp_dst,
        vnegq_f32(vmulq_f32(vcvtq_f32_s32(zp_shifted), scale)),
    );

    for j in 0..8 {
        let base = j * 4;
        let load_a = |idx: usize| -> uint32x4_t {
            let v = if idx < valid_ch {
                let x = vld1q_f32(ch_ptrs[idx]);
                let u = vcvtnq_s32_f32(vfmaq_f32(zp_f, x, inv_scale));
                vsubq_s32(vminq_s32(vmaxq_s32(u, min_u), max_u), c128)
            } else {
                zp_shifted
            };
            vreinterpretq_u32_s32(v)
        };
        let q0 = vandq_u32(load_a(base), mask_ff);
        let q1 = vshlq_n_u32::<8>(vandq_u32(load_a(base + 1), mask_ff));
        let q2 = vshlq_n_u32::<16>(vandq_u32(load_a(base + 2), mask_ff));
        let q3 = vshlq_n_u32::<24>(load_a(base + 3));
        let packed = vorrq_u32(vorrq_u32(q0, q1), vorrq_u32(q2, q3));
        vst1q_u32(q_dst.add(j * 32).cast(), packed);
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn unpack_4rows_signed_i8_neon(
    weights: *const u8,
    row_bytes: usize,
    blocks: usize,
    w_i8_out: *mut i8,
    w_sc_out: *mut f32,
    w_bias_out: *mut f32,
) {
    let block_bytes = Kind::Q4.row_bytes(GROUP_SIZE);
    let mask = vdupq_n_u8(0x0F);
    let eight = vdupq_n_s8(8);
    for g in 0..blocks {
        let g_off = g * block_bytes;
        for c in 0..OUTPUTS {
            let p = weights.add(c * row_bytes + g_off);
            let s = half(u16::from_le_bytes([*p, *p.add(1)]));
            *w_sc_out.add(g * OUTPUTS + c) = s;
            let (s_lo, s_hi) = {
                let packed = vld1q_u8(p.add(2));
                let u_lo = vandq_u8(packed, mask);
                let u_hi = vshrq_n_u8::<4>(packed);
                (
                    vsubq_s8(vreinterpretq_s8_u8(u_lo), eight),
                    vsubq_s8(vreinterpretq_s8_u8(u_hi), eight),
                )
            };
            let dst = w_i8_out.add((g * OUTPUTS + c) * 32);
            vst1q_s8(dst, s_lo);
            vst1q_s8(dst.add(16), s_hi);

            let sum_w = i32::from(vaddlvq_s8(s_lo)) + i32::from(vaddlvq_s8(s_hi));
            *w_bias_out.add(g * OUTPUTS + c) = sum_w as f32 * s;
        }
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // Keep the SDOT path available on Rust 1.88, before vdotq_s32 stabilized.
    std::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn kernel_sdot_4x8_ncl(
    out_base: *mut f32,
    outputs: usize,
    frames_per_batch: usize,
    ch_base: usize,
    ws: &Workspace,
    weights_4rows: &[u8],
    row_bytes: usize,
    bias: [f32; OUTPUTS],
) {
    const SUB: usize = 4;
    const PAN: usize = 8;
    let groups = ws.groups;
    let mut w_i8 = std::mem::MaybeUninit::<[i8; MAX_GROUPS * OUTPUTS * 32]>::uninit();
    let mut w_sc = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
    let mut w_bias = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
    let w_i8_ptr = w_i8.as_mut_ptr().cast::<i8>();
    let w_sc_ptr = w_sc.as_mut_ptr().cast::<f32>();
    let w_bias_ptr = w_bias.as_mut_ptr().cast::<f32>();

    unpack_4rows_signed_i8_neon(
        weights_4rows.as_ptr(),
        row_bytes,
        groups,
        w_i8_ptr,
        w_sc_ptr,
        w_bias_ptr,
    );

    let q_base = ws.packed_q.as_ptr();
    let s_base = ws.scales.as_ptr();
    let nzp_base = ws.neg_zp_scale.as_ptr();
    let total_frames = ws.total_frames;

    for panel in 0..ws.panels {
        let mut out0 = [vdupq_n_f32(0.0); OUTPUTS];
        let mut out1 = [vdupq_n_f32(0.0); OUTPUTS];
        let q_panel = q_base.add(panel * groups * 256);
        let s_panel = s_base.add(panel * groups * PAN);
        let nzp_panel = nzp_base.add(panel * groups * PAN);

        for g in 0..groups {
            let x_g = q_panel.add(g * 256);
            let w_g = w_i8_ptr.add(g * OUTPUTS * 32);

            let z = vdupq_n_s32(0);
            let (mut a0_0, mut a0_1) = (z, z);
            let (mut a1_0, mut a1_1) = (z, z);
            let (mut a2_0, mut a2_1) = (z, z);
            let (mut a3_0, mut a3_1) = (z, z);

            for j in 0..8 {
                let xj = x_g.add(j * 32);
                let x0 = vld1q_s8(xj.cast());
                let x1 = vld1q_s8(xj.add(16).cast());
                let wj = w_g.add(j * 4);
                let w0 = vreinterpretq_s8_s32(vdupq_n_s32(std::ptr::read_unaligned(wj.cast())));
                a0_0 = sdot(a0_0, x0, w0);
                a0_1 = sdot(a0_1, x1, w0);
                let w1 =
                    vreinterpretq_s8_s32(vdupq_n_s32(std::ptr::read_unaligned(wj.add(32).cast())));
                a1_0 = sdot(a1_0, x0, w1);
                a1_1 = sdot(a1_1, x1, w1);
                let w2 =
                    vreinterpretq_s8_s32(vdupq_n_s32(std::ptr::read_unaligned(wj.add(64).cast())));
                a2_0 = sdot(a2_0, x0, w2);
                a2_1 = sdot(a2_1, x1, w2);
                let w3 =
                    vreinterpretq_s8_s32(vdupq_n_s32(std::ptr::read_unaligned(wj.add(96).cast())));
                a3_0 = sdot(a3_0, x0, w3);
                a3_1 = sdot(a3_1, x1, w3);
            }

            let mo = g * PAN;
            let sa0 = vld1q_f32(s_panel.add(mo));
            let sa1 = vld1q_f32(s_panel.add(mo + SUB));
            let accs = [(a0_0, a0_1), (a1_0, a1_1), (a2_0, a2_1), (a3_0, a3_1)];

            let nzp0 = vld1q_f32(nzp_panel.add(mo));
            let nzp1 = vld1q_f32(nzp_panel.add(mo + SUB));
            for c in 0..OUTPUTS {
                let sw = vdupq_n_f32(*w_sc_ptr.add(g * OUTPUTS + c));
                let wb = vdupq_n_f32(*w_bias_ptr.add(g * OUTPUTS + c));
                let c0 = vfmaq_f32(
                    vmulq_f32(wb, nzp0),
                    vcvtq_f32_s32(accs[c].0),
                    vmulq_f32(sw, sa0),
                );
                let c1 = vfmaq_f32(
                    vmulq_f32(wb, nzp1),
                    vcvtq_f32_s32(accs[c].1),
                    vmulq_f32(sw, sa1),
                );
                out0[c] = vaddq_f32(out0[c], c0);
                out1[c] = vaddq_f32(out1[c], c1);
            }
        }

        store_panel_8_ncl_neon(
            out_base,
            outputs,
            frames_per_batch,
            total_frames,
            ch_base,
            panel * PAN,
            out0,
            out1,
            bias,
        );
    }
}

#[target_feature(enable = "neon")]
unsafe fn kernel_neon_vmlal_4x8_ncl(
    out_base: *mut f32,
    outputs: usize,
    frames_per_batch: usize,
    ch_base: usize,
    ws: &Workspace,
    weights_4rows: &[u8],
    row_bytes: usize,
    bias: [f32; OUTPUTS],
) {
    const SUB: usize = 4;
    const PAN: usize = 8;
    let groups = ws.groups;
    let mut w_i8 = std::mem::MaybeUninit::<[i8; MAX_GROUPS * OUTPUTS * 32]>::uninit();
    let mut w_sc = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
    let mut w_bias = std::mem::MaybeUninit::<[f32; MAX_GROUPS * OUTPUTS]>::uninit();
    let w_i8_ptr = w_i8.as_mut_ptr().cast::<i8>();
    let w_sc_ptr = w_sc.as_mut_ptr().cast::<f32>();
    let w_bias_ptr = w_bias.as_mut_ptr().cast::<f32>();

    unpack_4rows_signed_i8_neon(
        weights_4rows.as_ptr(),
        row_bytes,
        groups,
        w_i8_ptr,
        w_sc_ptr,
        w_bias_ptr,
    );

    let q_base = ws.packed_q.as_ptr();
    let s_base = ws.scales.as_ptr();
    let nzp_base = ws.neg_zp_scale.as_ptr();
    let total_frames = ws.total_frames;

    #[inline(always)]
    unsafe fn dot4_neon_fallback(acc: int32x4_t, x: int8x16_t, w: int8x16_t) -> int32x4_t {
        let p_lo = vmull_s8(vget_low_s8(x), vget_low_s8(w));
        let p_hi = vmull_s8(vget_high_s8(x), vget_high_s8(w));
        // Pairwise add i16 -> i32 for frames 0,1 and frames 2,3, then combine adjacent pairs.
        let s_lo = vpaddlq_s16(p_lo);
        let s_hi = vpaddlq_s16(p_hi);
        vaddq_s32(acc, vpaddq_s32(s_lo, s_hi))
    }

    for panel in 0..ws.panels {
        let mut out0 = [vdupq_n_f32(0.0); OUTPUTS];
        let mut out1 = [vdupq_n_f32(0.0); OUTPUTS];
        let q_panel = q_base.add(panel * groups * 256);
        let s_panel = s_base.add(panel * groups * PAN);
        let nzp_panel = nzp_base.add(panel * groups * PAN);

        for g in 0..groups {
            let x_g = q_panel.add(g * 256);
            let w_g = w_i8_ptr.add(g * OUTPUTS * 32);

            let z = vdupq_n_s32(0);
            let (mut a0_0, mut a0_1) = (z, z);
            let (mut a1_0, mut a1_1) = (z, z);
            let (mut a2_0, mut a2_1) = (z, z);
            let (mut a3_0, mut a3_1) = (z, z);

            for j in 0..8 {
                let xj = x_g.add(j * 32);
                let x0 = vld1q_s8(xj.cast());
                let x1 = vld1q_s8(xj.add(16).cast());
                let wj = w_g.add(j * 4);
                let w0 = vreinterpretq_s8_s32(vdupq_n_s32(std::ptr::read_unaligned(wj.cast())));
                a0_0 = dot4_neon_fallback(a0_0, x0, w0);
                a0_1 = dot4_neon_fallback(a0_1, x1, w0);
                let w1 =
                    vreinterpretq_s8_s32(vdupq_n_s32(std::ptr::read_unaligned(wj.add(32).cast())));
                a1_0 = dot4_neon_fallback(a1_0, x0, w1);
                a1_1 = dot4_neon_fallback(a1_1, x1, w1);
                let w2 =
                    vreinterpretq_s8_s32(vdupq_n_s32(std::ptr::read_unaligned(wj.add(64).cast())));
                a2_0 = dot4_neon_fallback(a2_0, x0, w2);
                a2_1 = dot4_neon_fallback(a2_1, x1, w2);
                let w3 =
                    vreinterpretq_s8_s32(vdupq_n_s32(std::ptr::read_unaligned(wj.add(96).cast())));
                a3_0 = dot4_neon_fallback(a3_0, x0, w3);
                a3_1 = dot4_neon_fallback(a3_1, x1, w3);
            }

            let mo = g * PAN;
            let sa0 = vld1q_f32(s_panel.add(mo));
            let sa1 = vld1q_f32(s_panel.add(mo + SUB));
            let accs = [(a0_0, a0_1), (a1_0, a1_1), (a2_0, a2_1), (a3_0, a3_1)];

            let nzp0 = vld1q_f32(nzp_panel.add(mo));
            let nzp1 = vld1q_f32(nzp_panel.add(mo + SUB));
            for c in 0..OUTPUTS {
                let sw = vdupq_n_f32(*w_sc_ptr.add(g * OUTPUTS + c));
                let wb = vdupq_n_f32(*w_bias_ptr.add(g * OUTPUTS + c));
                let c0 = vfmaq_f32(
                    vmulq_f32(wb, nzp0),
                    vcvtq_f32_s32(accs[c].0),
                    vmulq_f32(sw, sa0),
                );
                let c1 = vfmaq_f32(
                    vmulq_f32(wb, nzp1),
                    vcvtq_f32_s32(accs[c].1),
                    vmulq_f32(sw, sa1),
                );
                out0[c] = vaddq_f32(out0[c], c0);
                out1[c] = vaddq_f32(out1[c], c1);
            }
        }

        store_panel_8_ncl_neon(
            out_base,
            outputs,
            frames_per_batch,
            total_frames,
            ch_base,
            panel * PAN,
            out0,
            out1,
            bias,
        );
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn store_sub4_ncl_neon(
    out_base: *mut f32,
    outputs: usize,
    frames_per_batch: usize,
    total_frames: usize,
    ch_base: usize,
    first: usize,
    out_v: [float32x4_t; OUTPUTS],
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
        let v = vaddq_f32(out_v[c], vdupq_n_f32(bias[c]));
        let ch = ch_base + c;
        if fast {
            vst1q_f32(out_base.add((b0 * outputs + ch) * frames_per_batch + t0), v);
        } else {
            let mut tmp = [0.0f32; 4];
            vst1q_f32(tmp.as_mut_ptr(), v);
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

#[target_feature(enable = "neon")]
#[inline]
unsafe fn store_panel_8_ncl_neon(
    out_base: *mut f32,
    outputs: usize,
    frames_per_batch: usize,
    total_frames: usize,
    ch_base: usize,
    first: usize,
    out0: [float32x4_t; OUTPUTS],
    out1: [float32x4_t; OUTPUTS],
    bias: [f32; OUTPUTS],
) {
    store_sub4_ncl_neon(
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
        store_sub4_ncl_neon(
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

fn pointwise_conv1d_ncl_aarch64(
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
    ws.total_frames = total_frames;
    ws.groups = groups;
    ws.panels = panels;
    ws.packed_q.resize(panels * groups * 256, 0);
    ws.scales.resize(panels * groups * PAN, 0.0);

    ws.neg_zp_scale.resize(panels * groups * PAN, 0.0);

    let q_addr = ws.packed_q.as_mut_ptr() as usize;
    let s_addr = ws.scales.as_mut_ptr() as usize;
    let nzp_addr = ws.neg_zp_scale.as_mut_ptr() as usize;
    let q_work = (total_frames * channels).saturating_mul(4);

    pool.parallel_for(panels, q_work, |panel| unsafe {
        let q_ptr = q_addr as *mut u8;
        let s_ptr = s_addr as *mut f32;
        let nzp_ptr = nzp_addr as *mut f32;
        let mut stage = [[0.0f32; SUB]; GROUP_SIZE];

        for half in 0..2 {
            let sp = panel * 2 + half;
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

                        *nzp_ptr.add(mo + i) = 0.0;
                    }
                }
                continue;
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
                            stage[0].as_ptr()
                        }
                    })
                } else {
                    for k in 0..valid_ch {
                        let c = c_start + k;
                        for lane in 0..valid_lanes {
                            let tf = tf_start + lane;
                            stage[k][lane] =
                                src[((tf / frames) * channels + c) * frames + (tf % frames)];
                        }
                        for lane in valid_lanes..SUB {
                            stage[k][lane] = 0.0;
                        }
                    }
                    std::array::from_fn(|k| stage[k].as_ptr())
                };
                quantize_block_32x4_i8_neon(ptrs, valid_ch, q_dst, s_ptr.add(mo), {
                    nzp_ptr.add(mo)
                });
            }
        }
    });

    let row_bytes = Kind::Q4.row_bytes(channels);
    let out_groups = outputs / OUTPUTS;
    let work = output.len().saturating_mul(channels);
    let out_ptr = output.as_mut_ptr() as usize;
    let use_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

    pool.parallel_for(out_groups, work, |og| {
        let ch_base = og * OUTPUTS;
        let w_off = ch_base * row_bytes;
        let w_4rows = &w_bytes[w_off..w_off + OUTPUTS * row_bytes];
        let b4 = bias.map_or([0.0; OUTPUTS], |b| {
            b[ch_base..ch_base + OUTPUTS].try_into().unwrap()
        });
        unsafe {
            let ptr = out_ptr as *mut f32;
            if use_dotprod {
                kernel_sdot_4x8_ncl(ptr, outputs, frames, ch_base, ws, w_4rows, row_bytes, b4);
            } else {
                kernel_neon_vmlal_4x8_ncl(
                    ptr, outputs, frames, ch_base, ws, w_4rows, row_bytes, b4,
                );
            }
        }
    });
    true
}
