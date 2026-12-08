use super::dot::Dot;

pub(super) fn erf(x: f32) -> f32 {
    let a = x.abs();
    let t = (1.0 + 0.327_591_1 * a).recip();
    let p =
        (((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_72) * t + 0.254_829_6;
    (1.0 - p * t * (-a * a).exp()).copysign(x)
}

#[inline]
fn gelu_scalar(x: f32) -> f32 {
    x * (1.0 + erf(x / std::f32::consts::SQRT_2)) * 0.5
}

pub(super) fn gelu(_dot: Dot, input: &[f32], out: &mut [f32]) {
    assert_eq!(input.len(), out.len());
    let start = {
        #[cfg(target_arch = "x86_64")]
        if _dot.supports_avx2() {
            let n = input.len() / 8 * 8;
            // Both slices have the same length, and the prefix contains whole vectors.
            unsafe { x86::gelu(input.as_ptr(), out.as_mut_ptr(), n) };
            n
        } else {
            0
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let n = input.len() / 4 * 4;
            // Both slices have the same length, and the prefix contains whole vectors.
            unsafe { wasm::gelu(input.as_ptr(), out.as_mut_ptr(), n) };
            n
        }
        #[cfg(target_arch = "aarch64")]
        if _dot.supports_tiles() {
            let n = input.len() / 4 * 4;
            // Both slices have the same length, and the prefix contains whole vectors.
            unsafe { aarch64::gelu(input.as_ptr(), out.as_mut_ptr(), n) };
            n
        } else {
            0
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            0
        }
    };
    for (o, &x) in out[start..].iter_mut().zip(&input[start..]) {
        *o = gelu_scalar(x);
    }
}

pub(super) fn gelu_in_place(_dot: Dot, values: &mut [f32]) {
    let start = {
        #[cfg(target_arch = "x86_64")]
        if _dot.supports_avx2() {
            let n = values.len() / 8 * 8;
            let data = values.as_mut_ptr();
            // The kernel loads each complete vector before storing it to the same location.
            unsafe { x86::gelu(data, data, n) };
            n
        } else {
            0
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let n = values.len() / 4 * 4;
            let data = values.as_mut_ptr();
            // The kernel loads each complete vector before storing it to the same location.
            unsafe { wasm::gelu(data, data, n) };
            n
        }
        #[cfg(target_arch = "aarch64")]
        if _dot.supports_tiles() {
            let n = values.len() / 4 * 4;
            let data = values.as_mut_ptr();
            // The kernel loads each complete vector before storing it to the same location.
            unsafe { aarch64::gelu(data, data, n) };
            n
        } else {
            0
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            0
        }
    };
    for value in &mut values[start..] {
        *value = gelu_scalar(*value);
    }
}

pub(super) fn layer_norm(
    _dot: Dot,
    input: &[f32],
    out: &mut [f32],
    scale: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if _dot.supports_avx2() && scale.len() >= 32 && scale.len().is_multiple_of(8) {
        // The caller verifies the shared width and each vector covers a full eight lanes.
        unsafe { x86::layer_norm(input, out, scale, bias, eps) };
        return;
    }
    let width = scale.len();
    for (dst, row) in out.chunks_exact_mut(width).zip(input.chunks_exact(width)) {
        let mean = row.iter().sum::<f32>() / width as f32;
        let var = row.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / width as f32;
        let gain = (var + eps).sqrt().recip();
        for (i, y) in dst.iter_mut().enumerate() {
            *y = (row[i] - mean) * gain * scale[i] + bias.map_or(0.0, |v| v[i]);
        }
    }
}

pub(super) fn softmax_rows(_dot: Dot, input: &[f32], out: &mut [f32], width: usize) {
    debug_assert_eq!(input.len(), out.len());
    debug_assert!(width > 0 && input.len().is_multiple_of(width));
    #[cfg(target_arch = "x86_64")]
    if _dot.supports_avx2() && width >= 8 {
        unsafe { x86::softmax_rows(input, out, width) };
        return;
    }
    for (dst, src) in out.chunks_exact_mut(width).zip(input.chunks_exact(width)) {
        let max = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0f32;
        for (d, &x) in dst.iter_mut().zip(src) {
            *d = (x - max).exp();
            total += *d;
        }
        let inv = total.recip();
        for d in dst.iter_mut() {
            *d *= inv;
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) fn channel_norm_parallel(
    pool: &mut super::pool::Pool,
    dot: Dot,
    input: &[f32],
    out: &mut [f32],
    frames: usize,
    scale: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
) {
    if frames == 0 || !dot.supports_avx2() {
        channel_norm(dot, input, out, frames, scale, bias, eps);
        return;
    }
    let channels = scale.len();
    let plane = frames * channels;
    let batches = input.len() / plane;
    const TILE: usize = 32;
    let tiles_per_batch = frames.div_ceil(TILE);
    let total_tiles = batches * tiles_per_batch;
    let src_addr = input.as_ptr() as usize;
    let dst_addr = out.as_mut_ptr() as usize;
    pool.parallel_for(total_tiles, input.len().saturating_mul(8), |job| {
        let b = job / tiles_per_batch;
        let f0 = (job % tiles_per_batch) * TILE;
        let f1 = (f0 + TILE).min(frames);
        let in_plane = unsafe { std::slice::from_raw_parts((src_addr as *const f32).add(b * plane), plane) };
        let out_ptr = unsafe { (dst_addr as *mut f32).add(b * plane) };
        let vec_end = f0 + ((f1 - f0) / 8) * 8;
        if vec_end > f0 {
            unsafe { x86::channel_norm_range(in_plane.as_ptr(), out_ptr, frames, f0, vec_end, scale, bias, eps) };
        }
        for f in vec_end..f1 {
            let mut sum = 0.0f32;
            for c in 0..channels {
                sum += in_plane[c * frames + f];
            }
            let mean = sum / channels as f32;
            let mut var = 0.0f32;
            for c in 0..channels {
                let d = in_plane[c * frames + f] - mean;
                var += d * d;
            }
            let gain = (var / channels as f32 + eps).sqrt().recip();
            for c in 0..channels {
                let b_val = bias.map_or(0.0, |v| v[c]);
                unsafe {
                    *out_ptr.add(c * frames + f) = (in_plane[c * frames + f] - mean) * gain * scale[c] + b_val;
                }
            }
        }
    });
}

pub(super) fn channel_norm(
    _dot: Dot,
    input: &[f32],
    out: &mut [f32],
    frames: usize,
    scale: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
) {
    if frames == 0 {
        return;
    }
    let plane = frames * scale.len();
    for (input, out) in input.chunks_exact(plane).zip(out.chunks_exact_mut(plane)) {
        #[allow(unused_mut)]
        let mut start = 0;
        #[cfg(target_arch = "x86_64")]
        if _dot.supports_avx2() {
            start = frames / 8 * 8;
            // NCL dimension checks and whole eight-lane frame vectors are guaranteed.
            unsafe { x86::channel_norm(input, out, frames, scale, bias, eps) };
        }
        #[cfg(any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        if _dot.supports_tiles() {
            start = frames / 4 * 4;
            // The caller checks each plane and the platform provides four-lane SIMD.
            unsafe { super::simd4::channel_norm(input, out, frames, scale, bias, eps) };
        }
        for f in start..frames {
            let row = || input[f..].iter().step_by(frames).copied();
            let mean = row().sum::<f32>() / scale.len() as f32;
            let var = row().map(|x| (x - mean) * (x - mean)).sum::<f32>() / scale.len() as f32;
            let gain = (var + eps).sqrt().recip();
            for (c, dst) in out[f..].iter_mut().step_by(frames).enumerate() {
                *dst =
                    (input[c * frames + f] - mean) * gain * scale[c] + bias.map_or(0.0, |v| v[c]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    // Range reduction puts the polynomial argument in [-ln(2)/2, ln(2)/2]
    // using Cody-Waite high/low LN2 split for sub-ULP accuracy over [-87, 0].
    #[target_feature(enable = "avx2,fma")]
    fn exp(x: __m256) -> __m256 {
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)),
        );
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_145_75_f32), x);
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428_606_8e-6_f32), r);
        let mut p = _mm256_set1_ps(1.0 / 720.0);
        for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
        }
        let exponent = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127));
        _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(exponent)))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn gelu(input: *const f32, out: *mut f32, len: usize) {
        let one = _mm256_set1_ps(1.0);
        let half = _mm256_set1_ps(0.5);
        let sqrt2 = _mm256_set1_ps(std::f32::consts::SQRT_2);
        let sign = _mm256_set1_ps(-0.0);
        for i in (0..len).step_by(8) {
            let x = _mm256_loadu_ps(input.add(i));
            let a = _mm256_min_ps(
                _mm256_div_ps(_mm256_andnot_ps(sign, x), sqrt2),
                _mm256_set1_ps(4.0),
            );
            let t = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_set1_ps(0.327_591_1), a, one));
            let mut p = _mm256_set1_ps(1.061_405_4);
            for c in [-1.453_152_1, 1.421_413_8, -0.284_496_72, 0.254_829_6] {
                p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(c));
            }
            let z = _mm256_mul_ps(_mm256_sub_ps(_mm256_setzero_ps(), a), a);
            let mag = _mm256_fnmadd_ps(_mm256_mul_ps(p, t), exp(z), one);
            let erf = _mm256_or_ps(_mm256_andnot_ps(sign, mag), _mm256_and_ps(sign, x));
            let y = _mm256_mul_ps(_mm256_mul_ps(x, _mm256_add_ps(one, erf)), half);
            _mm256_storeu_ps(out.add(i), y);
        }
    }

    #[target_feature(enable = "avx2")]
    fn sum(input: __m256) -> f32 {
        let lanes = _mm_add_ps(
            _mm256_castps256_ps128(input),
            _mm256_extractf128_ps::<1>(input),
        );
        let lanes = _mm_hadd_ps(lanes, lanes);
        _mm_cvtss_f32(_mm_hadd_ps(lanes, lanes))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn layer_norm(
        input: &[f32],
        out: &mut [f32],
        scale: &[f32],
        bias: Option<&[f32]>,
        eps: f32,
    ) {
        let width = scale.len();
        let inv_width = (width as f32).recip();
        let scale = scale.as_chunks::<8>().0;
        let bias = bias.map(|x| x.as_chunks::<8>().0);
        for (out, row) in out.chunks_exact_mut(width).zip(input.chunks_exact(width)) {
            let x = row.as_chunks::<8>().0;
            let total = x.iter().fold(_mm256_setzero_ps(), |total, values| {
                _mm256_add_ps(total, _mm256_loadu_ps(values.as_ptr()))
            });
            let mean = _mm256_set1_ps(sum(total) * inv_width);
            let squares = x.iter().fold(_mm256_setzero_ps(), |total, values| {
                let delta = _mm256_sub_ps(_mm256_loadu_ps(values.as_ptr()), mean);
                _mm256_fmadd_ps(delta, delta, total)
            });
            let gain = _mm256_set1_ps((sum(squares) * inv_width + eps).sqrt().recip());
            let out = out.as_chunks_mut::<8>().0;
            for (i, ((out, x), scale)) in out.iter_mut().zip(x).zip(scale).enumerate() {
                let d = _mm256_sub_ps(_mm256_loadu_ps(x.as_ptr()), mean);
                let d = _mm256_mul_ps(d, gain);
                let s = _mm256_loadu_ps(scale.as_ptr());
                let b = bias.map_or(_mm256_setzero_ps(), |b| _mm256_loadu_ps(b[i].as_ptr()));
                _mm256_storeu_ps(out.as_mut_ptr(), _mm256_add_ps(_mm256_mul_ps(d, s), b));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    fn hmax(input: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(input);
        let m = _mm_max_ps(_mm256_castps256_ps128(input), hi);
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let m = _mm_max_ss(m, _mm_shuffle_ps::<1>(m, m));
        _mm_cvtss_f32(m)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn softmax_rows(input: &[f32], out: &mut [f32], width: usize) {
        let min_d = _mm256_set1_ps(-88.0);
        let n_vec = width / 8 * 8;
        for (dst, src) in out.chunks_exact_mut(width).zip(input.chunks_exact(width)) {
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let mut mv = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut i = 0;
            while i < n_vec {
                mv = _mm256_max_ps(mv, _mm256_loadu_ps(sp.add(i)));
                i += 8;
            }
            let mut max_val = hmax(mv);
            while i < width {
                let x = *sp.add(i);
                if x > max_val {
                    max_val = x;
                }
                i += 1;
            }
            let max_v = _mm256_set1_ps(max_val);
            let mut sum_v = _mm256_setzero_ps();
            let mut unordered = _mm256_setzero_ps();
            i = 0;
            while i < n_vec {
                let d = _mm256_sub_ps(_mm256_loadu_ps(sp.add(i)), max_v);
                unordered = _mm256_or_ps(unordered, _mm256_cmp_ps::<_CMP_UNORD_Q>(d, d));
                let mask = _mm256_cmp_ps::<_CMP_GE_OQ>(d, min_d);
                let e = _mm256_and_ps(mask, exp(_mm256_max_ps(d, min_d)));
                _mm256_storeu_ps(dp.add(i), e);
                sum_v = _mm256_add_ps(sum_v, e);
                i += 8;
            }
            if _mm256_movemask_ps(unordered) != 0 {
                dst.fill(f32::NAN);
                continue;
            }
            let mut total = sum(sum_v);
            while i < width {
                let e = (*sp.add(i) - max_val).exp();
                *dp.add(i) = e;
                total += e;
                i += 1;
            }
            let inv = total.recip();
            let inv_v = _mm256_set1_ps(inv);
            i = 0;
            while i < n_vec {
                _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_loadu_ps(dp.add(i)), inv_v));
                i += 8;
            }
            while i < width {
                *dp.add(i) *= inv;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn channel_norm_range(
        input: *const f32,
        out: *mut f32,
        frames: usize,
        f_start: usize,
        f_end: usize,
        scale: &[f32],
        bias: Option<&[f32]>,
        eps: f32,
    ) {
        let channels = scale.len();
        let inv = _mm256_set1_ps((channels as f32).recip());
        let eps = _mm256_set1_ps(eps);
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        for f in (f_start..f_end).step_by(8) {
            let x = |c| _mm256_loadu_ps(input.add(c * frames + f));
            let mut total = [zero; 4];
            let mut squares = [zero; 4];
            for c in (0..channels / 4 * 4).step_by(4) {
                for (i, sum) in total.iter_mut().enumerate() {
                    *sum = _mm256_add_ps(*sum, x(c + i));
                }
            }
            for c in channels / 4 * 4..channels {
                total[0] = _mm256_add_ps(total[0], x(c));
            }
            let sum4 = |s: [__m256; 4]| {
                _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]))
            };
            let mean = _mm256_mul_ps(sum4(total), inv);
            for c in (0..channels / 4 * 4).step_by(4) {
                for (i, sum) in squares.iter_mut().enumerate() {
                    let d = _mm256_sub_ps(x(c + i), mean);
                    *sum = _mm256_fmadd_ps(d, d, *sum);
                }
            }
            for c in channels / 4 * 4..channels {
                let d = _mm256_sub_ps(x(c), mean);
                squares[0] = _mm256_fmadd_ps(d, d, squares[0]);
            }
            let gain = _mm256_div_ps(one, _mm256_sqrt_ps(_mm256_fmadd_ps(sum4(squares), inv, eps)));
            for (c, &scale) in scale.iter().enumerate() {
                let d = _mm256_mul_ps(_mm256_sub_ps(x(c), mean), gain);
                let d = _mm256_mul_ps(d, _mm256_set1_ps(scale));
                let b = bias.map_or(zero, |bias| _mm256_set1_ps(bias[c]));
                _mm256_storeu_ps(out.add(c * frames + f), _mm256_add_ps(d, b));
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn channel_norm(
        input: &[f32],
        out: &mut [f32],
        frames: usize,
        scale: &[f32],
        bias: Option<&[f32]>,
        eps: f32,
    ) {
        channel_norm_range(
            input.as_ptr(),
            out.as_mut_ptr(),
            frames,
            0,
            frames / 8 * 8,
            scale,
            bias,
            eps,
        );
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use std::arch::wasm32::*;

    #[inline(always)]
    unsafe fn fmadd(a: v128, b: v128, c: v128) -> v128 {
        #[cfg(target_feature = "relaxed-simd")]
        {
            f32x4_relaxed_madd(a, b, c)
        }
        #[cfg(not(target_feature = "relaxed-simd"))]
        {
            f32x4_add(f32x4_mul(a, b), c)
        }
    }

    #[inline(always)]
    unsafe fn fnmadd(a: v128, b: v128, c: v128) -> v128 {
        #[cfg(target_feature = "relaxed-simd")]
        {
            f32x4_relaxed_nmadd(a, b, c)
        }
        #[cfg(not(target_feature = "relaxed-simd"))]
        {
            f32x4_sub(c, f32x4_mul(a, b))
        }
    }

    // Range reduction puts the polynomial argument in [-ln(2)/2, ln(2)/2].
    // Matches x86::exp (degree-6 Taylor polynomial) for inputs in [-16, 0].
    #[inline(always)]
    unsafe fn exp(x: v128) -> v128 {
        let n = f32x4_nearest(f32x4_mul(x, f32x4_splat(std::f32::consts::LOG2_E)));
        let r = fnmadd(n, f32x4_splat(std::f32::consts::LN_2), x);
        let mut p = f32x4_splat(1.0 / 720.0);
        for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
            p = fmadd(p, r, f32x4_splat(c));
        }
        let exponent = i32x4_add(i32x4_trunc_sat_f32x4(n), i32x4_splat(127));
        f32x4_mul(p, i32x4_shl(exponent, 23))
    }

    #[inline(always)]
    unsafe fn gelu_vec(x: v128) -> v128 {
        let one = f32x4_splat(1.0);
        let half = f32x4_splat(0.5);
        let inv_sqrt2 = f32x4_splat(std::f32::consts::FRAC_1_SQRT_2);
        let four = f32x4_splat(4.0);
        let sign_mask = f32x4_splat(-0.0);

        // f32x4_pmin(four, v) returns (v < four ? v : four), clamping NaN to 4.0
        // so exp(z) stays in [-16, 0] while the final multiply by x preserves NaN.
        let a = f32x4_pmin(four, f32x4_mul(f32x4_abs(x), inv_sqrt2));
        let t = f32x4_div(one, fmadd(f32x4_splat(0.327_591_1), a, one));
        let mut p = f32x4_splat(1.061_405_4);
        for c in [-1.453_152_1, 1.421_413_8, -0.284_496_72, 0.254_829_6] {
            p = fmadd(p, t, f32x4_splat(c));
        }
        let z = f32x4_neg(f32x4_mul(a, a));
        let mag = fnmadd(f32x4_mul(p, t), exp(z), one);
        let erf = v128_bitselect(x, mag, sign_mask);
        f32x4_mul(f32x4_mul(x, f32x4_add(one, erf)), half)
    }

    pub(super) unsafe fn gelu(input: *const f32, out: *mut f32, len: usize) {
        let mut i = 0;
        let len8 = len / 8 * 8;
        while i < len8 {
            let x0 = v128_load(input.add(i).cast());
            let x1 = v128_load(input.add(i + 4).cast());
            let y0 = gelu_vec(x0);
            let y1 = gelu_vec(x1);
            v128_store(out.add(i).cast(), y0);
            v128_store(out.add(i + 4).cast(), y1);
            i += 8;
        }
        while i < len {
            let x = v128_load(input.add(i).cast());
            v128_store(out.add(i).cast(), gelu_vec(x));
            i += 4;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::*;

    // Range reduction puts the polynomial argument in [-ln(2)/2, ln(2)/2].
    // Matches x86::exp (degree-6 Taylor polynomial) for inputs in [-16, 0].
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn exp(x: float32x4_t) -> float32x4_t {
        let n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(std::f32::consts::LOG2_E)));
        let r = vfmsq_f32(x, n, vdupq_n_f32(std::f32::consts::LN_2));
        let mut p = vdupq_n_f32(1.0 / 720.0);
        for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
            p = vfmaq_f32(vdupq_n_f32(c), p, r);
        }
        let exponent = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
        vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32::<23>(exponent)))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn gelu_vec(x: float32x4_t) -> float32x4_t {
        let one = vdupq_n_f32(1.0);
        let half = vdupq_n_f32(0.5);
        let inv_sqrt2 = vdupq_n_f32(std::f32::consts::FRAC_1_SQRT_2);
        let four = vdupq_n_f32(4.0);
        let sign_mask = vdupq_n_u32(0x8000_0000);

        // vminnmq_f32 returns 4.0 if the lane is NaN so exp(z) stays in [-16, 0],
        // while the final multiplication by x propagates NaN cleanly.
        let a = vminnmq_f32(vmulq_f32(vabsq_f32(x), inv_sqrt2), four);
        let t = vdivq_f32(one, vfmaq_f32(one, vdupq_n_f32(0.327_591_1), a));
        let mut p = vdupq_n_f32(1.061_405_4);
        for c in [-1.453_152_1, 1.421_413_8, -0.284_496_72, 0.254_829_6] {
            p = vfmaq_f32(vdupq_n_f32(c), p, t);
        }
        let z = vnegq_f32(vmulq_f32(a, a));
        let mag = vfmsq_f32(one, vmulq_f32(p, t), exp(z));
        let erf = vbslq_f32(sign_mask, x, mag);
        vmulq_f32(vmulq_f32(x, vaddq_f32(one, erf)), half)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn gelu(input: *const f32, out: *mut f32, len: usize) {
        let mut i = 0;
        let len8 = len / 8 * 8;
        while i < len8 {
            let x0 = vld1q_f32(input.add(i));
            let x1 = vld1q_f32(input.add(i + 4));
            let y0 = gelu_vec(x0);
            let y1 = gelu_vec(x1);
            vst1q_f32(out.add(i), y0);
            vst1q_f32(out.add(i + 4), y1);
            i += 8;
        }
        while i < len {
            let x = vld1q_f32(input.add(i));
            vst1q_f32(out.add(i), gelu_vec(x));
            i += 4;
        }
    }
}

#[cfg(any(test, feature = "wasm-kernel-tests"))]
pub(crate) mod verify {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct GeluReport {
        pub max_abs_err: f32,
        pub max_rel_err: f32,
        pub mean_abs_err: f32,
        pub max_ulp: u32,
        pub p99_ulp: u32,
        pub tested: u32,
    }

    fn ulp_distance(a: f32, b: f32) -> u32 {
        fn ordered(v: f32) -> i32 {
            let bits = v.to_bits() as i32;
            if bits < 0 {
                i32::MIN - bits
            } else {
                bits
            }
        }
        ordered(a).abs_diff(ordered(b))
    }

    pub(crate) fn run_gelu_verification() -> Result<GeluReport, (GeluReport, u32)> {
        let dot = Dot::new();

        // 1. Dense sweep [-20.0, 20.0] (20,001 points = non-multiple of 4 and 8).
        let x: Vec<f32> = (-10_000..=10_000).map(|i| i as f32 * 0.002).collect();
        let mut y = vec![f32::NAN; x.len()];
        gelu(dot, &x, &mut y);
        let mut in_place = x.clone();
        gelu_in_place(dot, &mut in_place);
        for (a, b) in y.iter().zip(&in_place) {
            if a.to_bits() != b.to_bits() {
                return Err((GeluReport::default(), 101));
            }
        }

        let mut max_abs_err = 0.0_f32;
        let mut max_rel_err = 0.0_f32;
        let mut sum_abs_err = 0.0_f64;
        let mut ulps = Vec::with_capacity(x.len());

        for (&xi, &yi) in x.iter().zip(&y) {
            if !yi.is_finite() {
                return Err((GeluReport::default(), 102));
            }
            let r = gelu_scalar(xi);
            let abs = (yi - r).abs();
            if abs > max_abs_err {
                max_abs_err = abs;
            }
            sum_abs_err += abs as f64;
            // Relative error and ULP are meaningful where 1 + erf(x/sqrt(2))
            // is not dominated by catastrophic cancellation (|y_ref| >= 0.01).
            if r.abs() >= 1e-2 {
                let rel = abs / r.abs();
                if rel > max_rel_err {
                    max_rel_err = rel;
                }
                ulps.push(ulp_distance(yi, r));
            }
        }
        ulps.sort_unstable();
        let max_ulp = ulps.last().copied().unwrap_or(0);
        let p99_ulp = ulps
            .get(ulps.len().saturating_mul(99) / 100)
            .copied()
            .unwrap_or(0);

        let report = GeluReport {
            max_abs_err,
            max_rel_err,
            mean_abs_err: (sum_abs_err / x.len() as f64) as f32,
            max_ulp,
            p99_ulp,
            tested: x.len() as u32,
        };
        if max_abs_err >= 1.5e-6 {
            return Err((report, 103));
        }
        if max_rel_err >= 5e-5 {
            return Err((report, 113));
        }
        if p99_ulp > 8 {
            return Err((report, 123));
        }
        if max_ulp > 128 {
            return Err((report, 133));
        }

        // 2. Non-multiple lengths (empty, sub-vector, 1x4, 2x4, tails).
        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 1123] {
            let src: Vec<f32> = (0..len)
                .map(|i| ((i as f32) * 0.37).sin() * 6.5 - 0.5)
                .collect();
            let mut dst = vec![0.0_f32; len];
            gelu(dot, &src, &mut dst);
            let mut ip = src.clone();
            gelu_in_place(dot, &mut ip);
            for i in 0..len {
                if dst[i].to_bits() != ip[i].to_bits() {
                    return Err((report, 104));
                }
                if (dst[i] - gelu_scalar(src[i])).abs() >= 1.5e-6 {
                    return Err((report, 105));
                }
            }
        }

        // 3. Edge values, extremes, subnormals, and NaN propagation.
        let boundary = 4.0 * std::f32::consts::SQRT_2;
        let edges = [
            0.0_f32,
            -0.0,
            1e-38,
            -1e-38,
            1e-20,
            -1e-20,
            1e-6,
            -1e-6,
            0.5,
            -0.5,
            boundary,
            -boundary,
            boundary + 1e-3,
            -(boundary + 1e-3),
            10.0,
            -10.0,
            88.0,
            -88.0,
            1000.0,
            -1000.0,
            f32::NAN,
            -f32::NAN,
            1.25,
            -1.25,
        ];
        let mut edge_out = vec![0.0_f32; edges.len()];
        gelu(dot, &edges, &mut edge_out);
        let mut edge_ip = edges.to_vec();
        gelu_in_place(dot, &mut edge_ip);
        for (i, (&xi, &yi)) in edges.iter().zip(&edge_out).enumerate() {
            if xi.is_nan() {
                if !yi.is_nan() || !edge_ip[i].is_nan() {
                    return Err((report, 106));
                }
                continue;
            }
            if !yi.is_finite() || yi.to_bits() != edge_ip[i].to_bits() {
                return Err((report, 107));
            }
            if xi == 1000.0 && (yi - 1000.0).abs() > 1e-4 {
                return Err((report, 108));
            }
            if xi == -1000.0 && yi.abs() > 1e-6 {
                return Err((report, 109));
            }
            let r = gelu_scalar(xi);
            if r.is_finite() && (yi - r).abs() >= 2e-6 {
                return Err((report, 110));
            }
        }

        Ok(report)
    }

    #[cfg(feature = "wasm-kernel-tests")]
    pub(crate) fn gelu_buffer_in_place(values: &mut [f32]) {
        gelu_in_place(Dot::new(), values);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_gelu_matches_scalar_formula_across_ranges_and_tail() {
        let x: Vec<_> = (-561..=561).map(|i| i as f32 / 31.0).collect();
        let mut y = vec![0.0; x.len()];
        gelu(Dot::new(), &x, &mut y);
        let mut in_place = x.clone();
        gelu_in_place(Dot::new(), &mut in_place);
        assert_eq!(in_place, y);
        for (x, y) in x.into_iter().zip(y) {
            assert!((y - gelu_scalar(x)).abs() < 1e-6, "x={x}: y={y}");
        }
    }

    #[test]
    fn gelu_comprehensive_ulp_relative_and_edge_cases() {
        let report = verify::run_gelu_verification().expect("GELU verification failed");
        eprintln!("Native GELU accuracy report: {report:?}");
        assert!(report.max_abs_err < 1.5e-6, "{report:?}");
        assert!(report.max_rel_err < 5e-5, "{report:?}");
        assert!(report.p99_ulp <= 8, "{report:?}");
        assert!(report.max_ulp <= 64, "{report:?}");
    }

    #[test]
    fn channel_norm_matches_frame_major_reference_with_a_short_tail() {
        let channels = 37;
        let frames = 13;
        let mut input = vec![0.0; 2 * channels * frames];
        for (i, x) in input.iter_mut().enumerate() {
            *x = ((i % 23) as f32 - 11.0) * 0.125;
        }
        let scale: Vec<_> = (0..channels).map(|c| c as f32 / 16.0).collect();
        let bias: Vec<_> = (0..channels).map(|c| c as f32 / 32.0).collect();
        let mut out = vec![0.0; input.len()];
        channel_norm(
            Dot::new(),
            &input,
            &mut out,
            frames,
            &scale,
            Some(&bias),
            1e-5,
        );
        for (input, out) in input
            .chunks_exact(channels * frames)
            .zip(out.chunks_exact(channels * frames))
        {
            for f in 0..frames {
                let row: Vec<_> = input[f..].iter().step_by(frames).copied().collect();
                let mut expected = vec![0.0; channels];
                layer_norm(Dot::new(), &row, &mut expected, &scale, Some(&bias), 1e-5);
                for (c, y) in expected.into_iter().enumerate() {
                    assert!((out[c * frames + f] - y).abs() < 2e-6);
                }
            }
        }
    }

    #[test]
    fn softmax_rows_matches_scalar_with_masked_logits() {
        for &width in &[7usize, 8, 13, 64, 259, 289] {
            let rows = 5;
            let mut input = vec![0.0f32; rows * width];
            for r in 0..rows {
                for c in 0..width {
                    input[r * width + c] = if c + r >= width {
                        -1e9
                    } else {
                        ((r * 31 + c * 17) % 97) as f32 * 0.125 - 6.0
                    };
                }
            }
            let mut got = vec![f32::NAN; input.len()];
            softmax_rows(Dot::new(), &input, &mut got, width);
            for r in 0..rows {
                let src = &input[r * width..(r + 1) * width];
                let dst = &got[r * width..(r + 1) * width];
                let max = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = src.iter().map(|&x| (x - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (c, (&g, &e)) in dst.iter().zip(&exps).enumerate() {
                    let expected = e / sum;
                    assert!(
                        (g - expected).abs() < 1e-6,
                        "width={width} row={r} col={c}: got={g} expected={expected}"
                    );
                }
            }
        }
        for exceptional in [f32::NAN, f32::INFINITY] {
            let mut input = [0.0; 16];
            input[3] = exceptional;
            let mut output = [0.0; 16];
            softmax_rows(Dot::new(), &input, &mut output, input.len());
            assert!(output.iter().all(|value| value.is_nan()));
        }
    }
}
