#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{
    float32x4_t as V, vaddq_f32 as add, vdivq_f32 as div, vdupq_n_f32 as splat, vfmaq_f32 as fused,
    vld1q_f32, vmulq_f32 as mul, vsqrtq_f32 as sqrt, vst1q_f32, vsubq_f32 as sub,
};
#[cfg(target_arch = "wasm32")]
use std::arch::wasm32::{
    f32x4_add as add, f32x4_div as div, f32x4_mul as mul, f32x4_splat as splat, f32x4_sqrt as sqrt,
    f32x4_sub as sub, v128 as V, v128_load, v128_store,
};

#[inline]
unsafe fn load(src: *const f32) -> V {
    #[cfg(target_arch = "aarch64")]
    return vld1q_f32(src);
    #[cfg(target_arch = "wasm32")]
    return v128_load(src.cast());
}

#[inline]
unsafe fn store(dst: *mut f32, value: V) {
    #[cfg(target_arch = "aarch64")]
    vst1q_f32(dst, value);
    #[cfg(target_arch = "wasm32")]
    v128_store(dst.cast(), value);
}

#[inline]
unsafe fn madd(acc: V, a: V, b: V) -> V {
    #[cfg(target_arch = "aarch64")]
    return fused(acc, a, b);
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    return std::arch::wasm32::f32x4_relaxed_madd(a, b, acc);
    #[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
    return add(acc, mul(a, b));
}

#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub(super) unsafe fn channel_norm(
    input: &[f32],
    output: &mut [f32],
    frames: usize,
    scale: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
) {
    let channels = scale.len();
    let inv = splat((channels as f32).recip());
    let eps = splat(eps);
    let one = splat(1.0);
    let zero = splat(0.0);
    for frame in (0..frames / 4 * 4).step_by(4) {
        let x = |c| load(input.as_ptr().add(c * frames + frame));
        let sum = |v: [V; 4]| add(add(v[0], v[1]), add(v[2], v[3]));
        let mut total = [zero; 4];
        for c in 0..channels {
            total[c & 3] = add(total[c & 3], x(c));
        }
        let mean = mul(sum(total), inv);
        let mut variance = [zero; 4];
        for c in 0..channels {
            let d = sub(x(c), mean);
            variance[c & 3] = madd(variance[c & 3], d, d);
        }
        let gain = div(one, sqrt(add(mul(sum(variance), inv), eps)));
        for (c, &s) in scale.iter().enumerate() {
            let value = mul(sub(x(c), mean), gain);
            let value = add(mul(value, splat(s)), splat(bias.map_or(0.0, |b| b[c])));
            store(output.as_mut_ptr().add(c * frames + frame), value);
        }
    }
}

pub(super) const PANEL: usize = 8;
pub(super) const OUTPUTS: usize = 4;

#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub(super) unsafe fn panel(
    output: &mut [f32],
    input: &[f32],
    coeffs: [*const f32; OUTPUTS],
    frames: usize,
    first: usize,
    bias: [f32; OUTPUTS],
) {
    let zero = splat(0.0);
    let mut sum0 = [zero; OUTPUTS];
    let mut sum1 = sum0;
    for (k, src) in input.as_chunks::<PANEL>().0.iter().enumerate() {
        let x0 = load(src.as_ptr());
        let x1 = load(src.as_ptr().add(4));
        for c in 0..OUTPUTS {
            // All coefficient rows are 4-byte aligned and cover the full reduction dimension.
            let w = splat(*coeffs[c].add(k));
            sum0[c] = madd(sum0[c], x0, w);
            sum1[c] = madd(sum1[c], x1, w);
        }
    }
    let lanes = PANEL.min(frames - first);
    for c in 0..OUTPUTS {
        let out = &mut output[c * frames + first..][..lanes];
        let bias = splat(bias[c]);
        let values = [add(sum0[c], bias), add(sum1[c], bias)];
        for (d, v) in out.chunks_mut(4).zip(values) {
            if d.len() == 4 {
                store(d.as_mut_ptr(), v);
            } else {
                let mut tail = [0.0; 4];
                store(tail.as_mut_ptr(), v);
                d.copy_from_slice(&tail[..d.len()]);
            }
        }
    }
}
