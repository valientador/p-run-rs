use super::{scalar, scalar_unpack_uninit, scale, Kind};
use std::arch::aarch64::*;
use std::mem::MaybeUninit;

#[target_feature(enable = "neon")]
#[inline]
fn f16x4_to_f32x4(h: uint32x4_t) -> float32x4_t {
    let sign = vshlq_n_u32::<16>(vandq_u32(h, vdupq_n_u32(0x8000)));
    let mant = vandq_u32(h, vdupq_n_u32(0x03ff));
    let exp = vshrq_n_u32::<10>(vandq_u32(h, vdupq_n_u32(0x7c00)));

    let normal = vorrq_u32(
        vshlq_n_u32::<23>(vaddq_u32(exp, vdupq_n_u32(112))),
        vshlq_n_u32::<13>(mant),
    );
    let subnorm = vreinterpretq_u32_f32(vmulq_f32(
        vcvtq_f32_u32(mant),
        vdupq_n_f32(1.0 / 16_777_216.0),
    ));
    let inf_nan = vorrq_u32(vdupq_n_u32(0x7f80_0000), vshlq_n_u32::<13>(mant));

    let is_zero = vceqq_u32(exp, vdupq_n_u32(0));
    let is_inf = vceqq_u32(exp, vdupq_n_u32(31));
    let mag = vbslq_u32(is_zero, subnorm, normal);
    let mag = vbslq_u32(is_inf, inf_nan, mag);
    vreinterpretq_f32_u32(vorrq_u32(sign, mag))
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn float(input: &[f32], w: *const u8) -> f32 {
    let mut accum = [vdupq_n_f32(0.0); 4];
    let n = input.len() / 16 * 16;
    for j in (0..n).step_by(16) {
        for (lane, total) in accum.iter_mut().enumerate() {
            let i = j + 4 * lane;
            let x = vld1q_f32(input.as_ptr().add(i));
            let y = vld1q_f32(w.add(i * 4).cast());
            *total = vfmaq_f32(*total, x, y);
        }
    }
    let mut result = vaddvq_f32(vaddq_f32(
        vaddq_f32(accum[0], accum[1]),
        vaddq_f32(accum[2], accum[3]),
    ));
    for (i, &x) in input.iter().enumerate().skip(n) {
        result += x * std::ptr::read_unaligned(w.add(i * 4).cast::<f32>());
    }
    result
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn fp16(input: &[f32], w: &[u8]) -> f32 {
    let mut accum = [vdupq_n_f32(0.0); 4];
    let n = input.len() / 16 * 16;
    let wp = w.as_ptr();
    let ip = input.as_ptr();
    for j in (0..n).step_by(16) {
        let raw0 = vreinterpretq_u16_u8(vld1q_u8(wp.add(j * 2)));
        let raw1 = vreinterpretq_u16_u8(vld1q_u8(wp.add(j * 2 + 16)));
        let b0 = f16x4_to_f32x4(vmovl_u16(vget_low_u16(raw0)));
        let b1 = f16x4_to_f32x4(vmovl_u16(vget_high_u16(raw0)));
        let b2 = f16x4_to_f32x4(vmovl_u16(vget_low_u16(raw1)));
        let b3 = f16x4_to_f32x4(vmovl_u16(vget_high_u16(raw1)));
        accum[0] = vfmaq_f32(accum[0], vld1q_f32(ip.add(j)), b0);
        accum[1] = vfmaq_f32(accum[1], vld1q_f32(ip.add(j + 4)), b1);
        accum[2] = vfmaq_f32(accum[2], vld1q_f32(ip.add(j + 8)), b2);
        accum[3] = vfmaq_f32(accum[3], vld1q_f32(ip.add(j + 12)), b3);
    }
    vaddvq_f32(vaddq_f32(
        vaddq_f32(accum[0], accum[1]),
        vaddq_f32(accum[2], accum[3]),
    )) + scalar(&input[n..], &w[n * 2..], Kind::F16)
}

#[target_feature(enable = "neon")]
fn expand(value: int8x16_t) -> [float32x4_t; 4] {
    let lo = vmovl_s8(vget_low_s8(value));
    let hi = vmovl_s8(vget_high_s8(value));
    [
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))),
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))),
    ]
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn quant<const FOUR: bool>(input: &[f32], w: &[u8]) -> f32 {
    let bytes = if FOUR { 18 } else { 34 };
    let blocks = input.len() / 32;
    let mut acc = vdupq_n_f32(0.0);
    let mask = vdupq_n_u8(15);
    let zero = vdupq_n_u8(8);
    for b in 0..blocks {
        let weight = &w[b * bytes..];
        let values = weight.as_ptr().add(2);
        let packed = vld1q_u8(values);
        let (lo, hi) = if FOUR {
            (
                vreinterpretq_s8_u8(vsubq_u8(vandq_u8(packed, mask), zero)),
                vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8::<4>(packed), zero)),
            )
        } else {
            (vreinterpretq_s8_u8(packed), vld1q_s8(values.add(16).cast()))
        };
        let mut part = vdupq_n_f32(0.0);
        for (i, weights) in expand(lo).into_iter().chain(expand(hi)).enumerate() {
            let x = vld1q_f32(input.as_ptr().add(b * 32 + i * 4));
            part = vfmaq_f32(part, x, weights);
        }
        acc = vfmaq_n_f32(acc, part, scale(weight));
    }
    vaddvq_f32(acc)
        + scalar(
            &input[blocks * 32..],
            &w[blocks * bytes..],
            if FOUR { Kind::Q4 } else { Kind::Q8 },
        )
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn unpack_ptr(kind: Kind, bytes: &[u8], dst: *mut f32, len: usize) {
    let src = bytes.as_ptr();
    match kind {
        Kind::F32 => {
            std::ptr::copy_nonoverlapping(src, dst.cast::<u8>(), len * 4);
        }
        Kind::F16 => {
            let full = len / 8 * 8;
            for i in (0..full).step_by(8) {
                let raw = vreinterpretq_u16_u8(vld1q_u8(src.add(i * 2)));
                let lo = f16x4_to_f32x4(vmovl_u16(vget_low_u16(raw)));
                let hi = f16x4_to_f32x4(vmovl_u16(vget_high_u16(raw)));
                vst1q_f32(dst.add(i), lo);
                vst1q_f32(dst.add(i + 4), hi);
            }
            if full < len {
                let tail = std::slice::from_raw_parts_mut(dst.add(full).cast::<MaybeUninit<f32>>(), len - full);
                scalar_unpack_uninit(Kind::F16, &bytes[full * 2..], tail);
            }
        }
        Kind::Q4 => {
            let blocks = len / 32;
            let mask = vdupq_n_u8(15);
            let zero = vdupq_n_u8(8);
            for b in 0..blocks {
                let block = &bytes[b * 18..];
                let mult = vdupq_n_f32(scale(block));
                let packed = vld1q_u8(block.as_ptr().add(2));
                let lo = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(packed, mask), zero));
                let hi = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8::<4>(packed), zero));
                let out_b = dst.add(b * 32);
                let e0 = expand(lo);
                let e1 = expand(hi);
                vst1q_f32(out_b, vmulq_f32(e0[0], mult));
                vst1q_f32(out_b.add(4), vmulq_f32(e0[1], mult));
                vst1q_f32(out_b.add(8), vmulq_f32(e0[2], mult));
                vst1q_f32(out_b.add(12), vmulq_f32(e0[3], mult));
                vst1q_f32(out_b.add(16), vmulq_f32(e1[0], mult));
                vst1q_f32(out_b.add(20), vmulq_f32(e1[1], mult));
                vst1q_f32(out_b.add(24), vmulq_f32(e1[2], mult));
                vst1q_f32(out_b.add(28), vmulq_f32(e1[3], mult));
            }
            let done = blocks * 32;
            if done < len {
                let tail = std::slice::from_raw_parts_mut(dst.add(done).cast::<MaybeUninit<f32>>(), len - done);
                scalar_unpack_uninit(Kind::Q4, &bytes[blocks * 18..], tail);
            }
        }
        Kind::Q8 => {
            let blocks = len / 32;
            for b in 0..blocks {
                let block = &bytes[b * 34..];
                let mult = vdupq_n_f32(scale(block));
                let lo = vld1q_s8(block.as_ptr().add(2).cast());
                let hi = vld1q_s8(block.as_ptr().add(18).cast());
                let out_b = dst.add(b * 32);
                let e0 = expand(lo);
                let e1 = expand(hi);
                vst1q_f32(out_b, vmulq_f32(e0[0], mult));
                vst1q_f32(out_b.add(4), vmulq_f32(e0[1], mult));
                vst1q_f32(out_b.add(8), vmulq_f32(e0[2], mult));
                vst1q_f32(out_b.add(12), vmulq_f32(e0[3], mult));
                vst1q_f32(out_b.add(16), vmulq_f32(e1[0], mult));
                vst1q_f32(out_b.add(20), vmulq_f32(e1[1], mult));
                vst1q_f32(out_b.add(24), vmulq_f32(e1[2], mult));
                vst1q_f32(out_b.add(28), vmulq_f32(e1[3], mult));
            }
            let done = blocks * 32;
            if done < len {
                let tail = std::slice::from_raw_parts_mut(dst.add(done).cast::<MaybeUninit<f32>>(), len - done);
                scalar_unpack_uninit(Kind::Q8, &bytes[blocks * 34..], tail);
            }
        }
        Kind::I64 => unreachable!(),
    }
}
