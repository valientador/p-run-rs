use super::{scalar, scalar_unpack_uninit, scale, Kind};
use std::arch::wasm32::*;
use std::mem::MaybeUninit;

fn sum(v: v128) -> f32 {
    (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
        + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
}

#[inline]
fn f16x4_to_f32x4(h: v128) -> v128 {
    let sign = i32x4_shl(v128_and(h, i32x4_splat(0x8000)), 16);
    let mant = v128_and(h, i32x4_splat(0x03ff));
    let exp = u32x4_shr(v128_and(h, i32x4_splat(0x7c00)), 10);

    let normal = v128_or(
        i32x4_shl(i32x4_add(exp, i32x4_splat(112)), 23),
        i32x4_shl(mant, 13),
    );
    let subnorm = f32x4_mul(
        f32x4_convert_i32x4(mant),
        f32x4_splat(1.0 / 16_777_216.0),
    );
    let inf_nan = v128_or(
        i32x4_splat(0x7f80_0000_u32 as i32),
        i32x4_shl(mant, 13),
    );

    let is_zero = i32x4_eq(exp, i32x4_splat(0));
    let is_inf = i32x4_eq(exp, i32x4_splat(31));
    let mag = v128_bitselect(subnorm, normal, is_zero);
    let mag = v128_bitselect(inf_nan, mag, is_inf);
    v128_or(sign, mag)
}

pub(super) unsafe fn float(input: &[f32], w: *const u8) -> f32 {
    let mut accum = [f32x4_splat(0.0); 4];
    let n = input.len() / 16 * 16;
    for j in (0..n).step_by(16) {
        for (lane, total) in accum.iter_mut().enumerate() {
            let i = j + 4 * lane;
            let x = v128_load(input.as_ptr().add(i).cast());
            let y = v128_load(w.add(i * 4).cast());
            *total = f32x4_add(*total, f32x4_mul(x, y));
        }
    }
    let mut result = sum(f32x4_add(
        f32x4_add(accum[0], accum[1]),
        f32x4_add(accum[2], accum[3]),
    ));
    for (i, &x) in input.iter().enumerate().skip(n) {
        result += x * std::ptr::read_unaligned(w.add(i * 4).cast::<f32>());
    }
    result
}

pub(super) unsafe fn fp16(input: &[f32], w: &[u8]) -> f32 {
    let mut accum = [f32x4_splat(0.0); 4];
    let n = input.len() / 16 * 16;
    let wp = w.as_ptr();
    let ip = input.as_ptr();
    for j in (0..n).step_by(16) {
        let raw0 = v128_load(wp.add(j * 2).cast());
        let raw1 = v128_load(wp.add(j * 2 + 16).cast());
        let b0 = f16x4_to_f32x4(u32x4_extend_low_u16x8(raw0));
        let b1 = f16x4_to_f32x4(u32x4_extend_high_u16x8(raw0));
        let b2 = f16x4_to_f32x4(u32x4_extend_low_u16x8(raw1));
        let b3 = f16x4_to_f32x4(u32x4_extend_high_u16x8(raw1));
        accum[0] = f32x4_add(accum[0], f32x4_mul(v128_load(ip.add(j).cast()), b0));
        accum[1] = f32x4_add(accum[1], f32x4_mul(v128_load(ip.add(j + 4).cast()), b1));
        accum[2] = f32x4_add(accum[2], f32x4_mul(v128_load(ip.add(j + 8).cast()), b2));
        accum[3] = f32x4_add(accum[3], f32x4_mul(v128_load(ip.add(j + 12).cast()), b3));
    }
    sum(f32x4_add(
        f32x4_add(accum[0], accum[1]),
        f32x4_add(accum[2], accum[3]),
    )) + scalar(&input[n..], &w[n * 2..], Kind::F16)
}

#[inline]
fn expand(value: v128) -> [v128; 4] {
    let lo = i16x8_extend_low_i8x16(value);
    let hi = i16x8_extend_high_i8x16(value);
    [
        f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo)),
        f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo)),
        f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi)),
        f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi)),
    ]
}

pub(super) unsafe fn quant<const FOUR: bool>(input: &[f32], w: &[u8]) -> f32 {
    let bytes = if FOUR { 18 } else { 34 };
    let blocks = input.len() / 32;
    let mut acc = f32x4_splat(0.0);
    let mask = i8x16_splat(15);
    let zero = i8x16_splat(8);
    for b in 0..blocks {
        let weight = &w[b * bytes..];
        let values = weight.as_ptr().add(2);
        let packed = v128_load(values.cast());
        let (lo, hi) = if FOUR {
            (
                i8x16_sub(v128_and(packed, mask), zero),
                i8x16_sub(u8x16_shr(packed, 4), zero),
            )
        } else {
            (packed, v128_load(values.add(16).cast()))
        };
        let mut part = f32x4_splat(0.0);
        for (i, weights) in expand(lo).into_iter().chain(expand(hi)).enumerate() {
            let x = v128_load(input.as_ptr().add(b * 32 + i * 4).cast());
            part = f32x4_add(part, f32x4_mul(x, weights));
        }
        acc = f32x4_add(acc, f32x4_mul(part, f32x4_splat(scale(weight))));
    }
    sum(acc)
        + scalar(
            &input[blocks * 32..],
            &w[blocks * bytes..],
            if FOUR { Kind::Q4 } else { Kind::Q8 },
        )
}

#[inline]
pub(super) unsafe fn unpack_ptr(kind: Kind, bytes: &[u8], dst: *mut f32, len: usize) {
    let src = bytes.as_ptr();
    match kind {
        Kind::F32 => {
            std::ptr::copy_nonoverlapping(src, dst.cast::<u8>(), len * 4);
        }
        Kind::F16 => {
            let full = len / 8 * 8;
            for i in (0..full).step_by(8) {
                let raw = v128_load(src.add(i * 2).cast());
                let lo = f16x4_to_f32x4(u32x4_extend_low_u16x8(raw));
                let hi = f16x4_to_f32x4(u32x4_extend_high_u16x8(raw));
                v128_store(dst.add(i).cast(), lo);
                v128_store(dst.add(i + 4).cast(), hi);
            }
            if full < len {
                let tail = std::slice::from_raw_parts_mut(dst.add(full).cast::<MaybeUninit<f32>>(), len - full);
                scalar_unpack_uninit(Kind::F16, &bytes[full * 2..], tail);
            }
        }
        Kind::Q4 => {
            let blocks = len / 32;
            let mask = i8x16_splat(15);
            let zero = i8x16_splat(8);
            for b in 0..blocks {
                let block = &bytes[b * 18..];
                let mult = f32x4_splat(scale(block));
                let packed = v128_load(block.as_ptr().add(2).cast());
                let lo = i8x16_sub(v128_and(packed, mask), zero);
                let hi = i8x16_sub(u8x16_shr(packed, 4), zero);
                let out_b = dst.add(b * 32);
                let e0 = expand(lo);
                let e1 = expand(hi);
                v128_store(out_b.cast(), f32x4_mul(e0[0], mult));
                v128_store(out_b.add(4).cast(), f32x4_mul(e0[1], mult));
                v128_store(out_b.add(8).cast(), f32x4_mul(e0[2], mult));
                v128_store(out_b.add(12).cast(), f32x4_mul(e0[3], mult));
                v128_store(out_b.add(16).cast(), f32x4_mul(e1[0], mult));
                v128_store(out_b.add(20).cast(), f32x4_mul(e1[1], mult));
                v128_store(out_b.add(24).cast(), f32x4_mul(e1[2], mult));
                v128_store(out_b.add(28).cast(), f32x4_mul(e1[3], mult));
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
                let mult = f32x4_splat(scale(block));
                let lo = v128_load(block.as_ptr().add(2).cast());
                let hi = v128_load(block.as_ptr().add(18).cast());
                let out_b = dst.add(b * 32);
                let e0 = expand(lo);
                let e1 = expand(hi);
                v128_store(out_b.cast(), f32x4_mul(e0[0], mult));
                v128_store(out_b.add(4).cast(), f32x4_mul(e0[1], mult));
                v128_store(out_b.add(8).cast(), f32x4_mul(e0[2], mult));
                v128_store(out_b.add(12).cast(), f32x4_mul(e0[3], mult));
                v128_store(out_b.add(16).cast(), f32x4_mul(e1[0], mult));
                v128_store(out_b.add(20).cast(), f32x4_mul(e1[1], mult));
                v128_store(out_b.add(24).cast(), f32x4_mul(e1[2], mult));
                v128_store(out_b.add(28).cast(), f32x4_mul(e1[3], mult));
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

pub(super) unsafe fn four<const MODE: u8>(input: &[f32], width: usize, w: &[u8]) -> [f32; 4] {
    let bases: [*const f32; 4] = std::array::from_fn(|i| input.as_ptr().add(i * width));
    let mut acc = [f32x4_splat(0.0); 4];
    let block_len = width / 32;
    let bytes = [128, 64, 18, 34][MODE as usize];
    let mask = i8x16_splat(15);
    let zero = i8x16_splat(8);

    for block in 0..block_len {
        let input_offset = block * 32;
        let wp = w.as_ptr().add(block * bytes);
        let weights: [v128; 8] = match MODE {
            0 => [
                v128_load(wp.cast()),
                v128_load(wp.add(16).cast()),
                v128_load(wp.add(32).cast()),
                v128_load(wp.add(48).cast()),
                v128_load(wp.add(64).cast()),
                v128_load(wp.add(80).cast()),
                v128_load(wp.add(96).cast()),
                v128_load(wp.add(112).cast()),
            ],
            1 => {
                let r0 = v128_load(wp.cast());
                let r1 = v128_load(wp.add(16).cast());
                let r2 = v128_load(wp.add(32).cast());
                let r3 = v128_load(wp.add(48).cast());
                [
                    f16x4_to_f32x4(u32x4_extend_low_u16x8(r0)),
                    f16x4_to_f32x4(u32x4_extend_high_u16x8(r0)),
                    f16x4_to_f32x4(u32x4_extend_low_u16x8(r1)),
                    f16x4_to_f32x4(u32x4_extend_high_u16x8(r1)),
                    f16x4_to_f32x4(u32x4_extend_low_u16x8(r2)),
                    f16x4_to_f32x4(u32x4_extend_high_u16x8(r2)),
                    f16x4_to_f32x4(u32x4_extend_low_u16x8(r3)),
                    f16x4_to_f32x4(u32x4_extend_high_u16x8(r3)),
                ]
            }
            2 => {
                let packed = v128_load(wp.add(2).cast());
                let lo = i8x16_sub(v128_and(packed, mask), zero);
                let hi = i8x16_sub(u8x16_shr(packed, 4), zero);
                let e0 = expand(lo);
                let e1 = expand(hi);
                [e0[0], e0[1], e0[2], e0[3], e1[0], e1[1], e1[2], e1[3]]
            }
            _ => {
                let lo = v128_load(wp.add(2).cast());
                let hi = v128_load(wp.add(18).cast());
                let e0 = expand(lo);
                let e1 = expand(hi);
                [e0[0], e0[1], e0[2], e0[3], e1[0], e1[1], e1[2], e1[3]]
            }
        };

        let mut partial = if MODE < 2 { acc } else { [f32x4_splat(0.0); 4] };
        for (lane, wv) in weights.into_iter().enumerate() {
            let off = input_offset + lane * 4;
            for j in 0..4 {
                let xv = v128_load(bases[j].add(off).cast());
                partial[j] = f32x4_add(partial[j], f32x4_mul(xv, wv));
            }
        }
        if MODE >= 2 {
            let sc = f32x4_splat(scale(&w[block * bytes..]));
            for j in 0..4 {
                acc[j] = f32x4_add(acc[j], f32x4_mul(partial[j], sc));
            }
        } else {
            acc = partial;
        }
    }

    let kind = [Kind::F32, Kind::F16, Kind::Q4, Kind::Q8][MODE as usize];
    std::array::from_fn(|i| {
        sum(acc[i])
            + scalar(
                &input[i * width + block_len * 32..(i + 1) * width],
                &w[block_len * bytes..],
                kind,
            )
    })
}
