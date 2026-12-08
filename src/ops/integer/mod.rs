//! Opt-in group-32 W4A8 for the denoiser's two pointwise convolutions.

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "aarch64")]
use aarch64 as simd;
#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
use avx2 as simd;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use wasm as simd;

use super::{conv::Geometry as ConvGeometry, Runtime};

const GROUP_SIZE: usize = 32;
const MAX_GROUPS: usize = 64;

#[derive(Clone, Copy)]
struct Geometry {
    batches: usize,
    channels: usize,
    frames: usize,
    outputs: usize,
}

#[derive(Default)]
pub(super) struct Workspace(simd::Workspace);

pub(super) fn pointwise(
    runtime: &mut Runtime<'_>,
    g: &ConvGeometry,
    source: &[f32],
    weights: &[u8],
    bias: Option<&[f32]>,
    output: &mut [f32],
) -> bool {
    let ConvGeometry {
        batches,
        channels,
        source_len,
        outputs,
        frames,
        ..
    } = *g;
    if !runtime.kernels.dot.supports_tiles()
        || !matches!((channels, outputs), (512, 2048) | (2048, 512))
        || batches == 0
        || frames == 0
        || source_len != frames
        || source.len() != batches * channels * frames
        || weights.len() != outputs * (channels / GROUP_SIZE) * 18
        || output.len() != batches * outputs * frames
        || bias.is_some_and(|b| b.len() != outputs)
    {
        return false;
    }
    let g = Geometry {
        batches,
        channels,
        frames,
        outputs,
    };
    let workspace = &mut runtime.scratch.integer.0;
    // Geometry and CPU feature checks cover the packed loads and stores.
    #[cfg(not(target_arch = "wasm32"))]
    unsafe {
        simd::pointwise(
            &mut runtime.kernels.pool,
            workspace,
            &g,
            source,
            weights,
            bias,
            output,
        )
    };
    #[cfg(target_arch = "wasm32")]
    if runtime.backend == crate::Backend::IntegerSymmetricExperimental {
        simd::pointwise::<false>(
            &mut runtime.kernels.pool,
            workspace,
            &g,
            source,
            weights,
            bias,
            output,
        );
    } else {
        simd::pointwise::<true>(
            &mut runtime.kernels.pool,
            workspace,
            &g,
            source,
            weights,
            bias,
            output,
        );
    }
    true
}

#[cfg(any(test, feature = "wasm-kernel-tests"))]
pub(crate) mod verify {
    use super::*;
    use crate::ops::dot::half;
    use crate::ops::pool::Pool;
    #[cfg(not(target_arch = "wasm32"))]
    use crate::ops::RuntimeState;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct W4a8Report {
        pub cases_passed: u32,
        pub max_exact_err: f32,
        pub max_continuous_rel_l2: f32,
        pub asym_checked: u32,
        pub sym_checked: u32,
    }

    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn f32_signed(&mut self) -> f32 {
            (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
        }
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        // Simple encoder sufficient for finite test scales (powers/fractions in [2^-14, 16]).
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x03ff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    }

    fn make_q4_weights(outputs: usize, channels: usize, seed: u64) -> Vec<u8> {
        let groups = channels / GROUP_SIZE;
        let mut rng = Rng(seed);
        let mut out = vec![0u8; outputs * groups * 18];
        for chunk in out.chunks_exact_mut(18) {
            let scale = 0.0625 + (rng.next_u32() % 8) as f32 * 0.03125;
            chunk[..2].copy_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
            for byte in &mut chunk[2..] {
                let lo = (rng.next_u32() & 0x0f) as u8;
                let hi = (rng.next_u32() & 0x0f) as u8;
                *byte = lo | (hi << 4);
            }
        }
        out
    }

    fn decode_q4_block(block: &[u8]) -> (f32, [i32; GROUP_SIZE]) {
        let s = half(u16::from_le_bytes([block[0], block[1]]));
        let mut q = [0i32; GROUP_SIZE];
        for i in 0..16 {
            let b = block[2 + i];
            q[i] = (b & 0x0f) as i32 - 8;
            q[i + 16] = (b >> 4) as i32 - 8;
        }
        (s, q)
    }

    fn scalar_w4a8_ncl(
        asym: bool,
        g: &Geometry,
        src: &[f32],
        weights: &[u8],
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        let groups = g.channels / GROUP_SIZE;
        let row_bytes = groups * 18;
        let mut out = vec![0.0_f32; g.batches * g.outputs * g.frames];
        for b in 0..g.batches {
            for t in 0..g.frames {
                let mut q_a = vec![[0i32; GROUP_SIZE]; groups];
                let mut s_a = vec![0.0_f32; groups];
                let mut z_a = vec![0i32; groups];
                for grp in 0..groups {
                    let c0 = grp * GROUP_SIZE;
                    if asym {
                        let mut lo = 0.0_f32;
                        let mut hi = 0.0_f32;
                        for k in 0..GROUP_SIZE {
                            let x = src[(b * g.channels + c0 + k) * g.frames + t];
                            if x < lo {
                                lo = x;
                            }
                            if x > hi {
                                hi = x;
                            }
                        }
                        let range = hi - lo;
                        if range > 0.0 {
                            let scale = range / 255.0;
                            let inv = 255.0 / range;
                            let zp = ((-lo * inv).round_ties_even() as i32).clamp(0, 255);
                            s_a[grp] = scale;
                            z_a[grp] = zp;
                            for k in 0..GROUP_SIZE {
                                let x = src[(b * g.channels + c0 + k) * g.frames + t];
                                q_a[grp][k] =
                                    ((x * inv + zp as f32).round_ties_even() as i32).clamp(0, 255);
                            }
                        }
                    } else {
                        let mut amax = 0.0_f32;
                        for k in 0..GROUP_SIZE {
                            let x = src[(b * g.channels + c0 + k) * g.frames + t].abs();
                            if x > amax {
                                amax = x;
                            }
                        }
                        if amax > 0.0 {
                            let scale = amax / 127.0;
                            let inv = 127.0 / amax;
                            s_a[grp] = scale;
                            for k in 0..GROUP_SIZE {
                                let x = src[(b * g.channels + c0 + k) * g.frames + t];
                                q_a[grp][k] =
                                    ((x * inv).round_ties_even() as i32).clamp(-127, 127);
                            }
                        }
                    }
                }
                for o in 0..g.outputs {
                    let mut acc = 0.0_f64;
                    for grp in 0..groups {
                        let (sw, qw) = decode_q4_block(&weights[o * row_bytes + grp * 18..][..18]);
                        let mut dot = 0i64;
                        for k in 0..GROUP_SIZE {
                            let a_val = if asym {
                                q_a[grp][k] - z_a[grp]
                            } else {
                                q_a[grp][k]
                            };
                            dot += i64::from(a_val) * i64::from(qw[k]);
                        }
                        acc += (dot as f64) * (sw as f64) * (s_a[grp] as f64);
                    }
                    let bv = bias.map_or(0.0, |v| v[o]) as f64;
                    out[(b * g.outputs + o) * g.frames + t] = (acc + bv) as f32;
                }
            }
        }
        out
    }

    fn scalar_fp32_q4_ncl(
        g: &Geometry,
        src: &[f32],
        weights: &[u8],
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        let groups = g.channels / GROUP_SIZE;
        let row_bytes = groups * 18;
        let mut out = vec![0.0_f32; g.batches * g.outputs * g.frames];
        for b in 0..g.batches {
            for o in 0..g.outputs {
                let bv = bias.map_or(0.0, |v| v[o]) as f64;
                for t in 0..g.frames {
                    let mut acc = 0.0_f64;
                    for grp in 0..groups {
                        let (sw, qw) = decode_q4_block(&weights[o * row_bytes + grp * 18..][..18]);
                        let c0 = grp * GROUP_SIZE;
                        let mut gsum = 0.0_f64;
                        for k in 0..GROUP_SIZE {
                            let x = src[(b * g.channels + c0 + k) * g.frames + t] as f64;
                            gsum += x * (qw[k] as f64);
                        }
                        acc += gsum * (sw as f64);
                    }
                    out[(b * g.outputs + o) * g.frames + t] = (acc + bv) as f32;
                }
            }
        }
        out
    }

    fn run_simd_pointwise(
        asym: bool,
        threads: usize,
        g: &Geometry,
        src: &[f32],
        weights: &[u8],
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        let mut ws = simd::Workspace::default();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = asym;
            let mut pool = Pool::new(threads);
            unsafe { simd::pointwise(&mut pool, &mut ws, g, src, weights, bias, out) };
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut pool = Pool::new(threads);
            if asym {
                simd::pointwise::<true>(&mut pool, &mut ws, g, src, weights, bias, out);
            } else {
                simd::pointwise::<false>(&mut pool, &mut ws, g, src, weights, bias, out);
            }
        }
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&x, &y) in a.iter().zip(b) {
            let d = (x - y) as f64;
            num += d * d;
            den += (y as f64) * (y as f64);
        }
        if den == 0.0 {
            num.sqrt() as f32
        } else {
            (num / den).sqrt() as f32
        }
    }

    pub(crate) fn check_asymmetric_extrema() -> Result<f32, u32> {
        let g = Geometry {
            batches: 2,
            channels: 2 * GROUP_SIZE,
            frames: 11,
            outputs: 8,
        };
        let activation = |batch, group, frame| {
            let value = ((batch * g.frames + frame) % 4) as f32;
            if group == 0 {
                value
            } else {
                -value
            }
        };
        let mut source = vec![0.0; g.batches * g.channels * g.frames];
        for (i, sample) in source.iter_mut().enumerate() {
            let channel = i / g.frames;
            *sample = activation(
                channel / g.channels,
                channel % g.channels / GROUP_SIZE,
                i % g.frames,
            );
        }
        let mut weights = vec![0; g.outputs * 2 * 18];
        for (i, group) in weights.chunks_exact_mut(18).enumerate() {
            group[..2].copy_from_slice(&0x3400_u16.to_le_bytes()); // f16 scale 0.25
            group[2..].fill(if i / 2 % 2 == 0 { 0x00 } else { 0xff });
        }
        let bias: Vec<_> = (0..g.outputs).map(|i| i as f32 * 0.5).collect();
        let mut output = vec![f32::NAN; g.batches * g.outputs * g.frames];
        let mut max_err = 0.0_f32;
        for reverse_signs in [false, true] {
            if reverse_signs {
                for value in &mut source {
                    *value = -*value;
                }
                for group in weights.chunks_exact_mut(36) {
                    for byte in &mut group[20..] {
                        *byte ^= 0xff;
                    }
                }
            }
            run_simd_pointwise(true, 4, &g, &source, &weights, Some(&bias), &mut output);
            for (i, &actual) in output.iter().enumerate() {
                let batch = i / (g.outputs * g.frames);
                let channel = i / g.frames % g.outputs;
                let value = activation(batch, 0, i % g.frames);
                let w0 = if channel % 2 == 0 { -8.0 } else { 7.0 };
                let w1 = if reverse_signs { -1.0 - w0 } else { w0 };
                let delta = if reverse_signs { -value } else { value };
                let expected = (w0 - w1) * (GROUP_SIZE as f32 * 0.25) * delta + bias[channel];
                let err = (actual - expected).abs();
                if !actual.is_finite() || err >= 1e-4 {
                    return Err(201);
                }
                max_err = max_err.max(err);
            }
        }
        Ok(max_err)
    }

    pub(crate) fn check_i16_saturation_boundaries(asym: bool) -> Result<f32, u32> {
        // Worst-case i16 accumulation:
        // - AsymU8: u_a = 255 on all 32 lanes, q_w = -8 (0x00) -> 16 * 255 * -8 = -32,640 (|.| <= 32,767)
        //   and q_w = +7 (0xff) -> 16 * 255 * 7 = +28,560.
        // - Sym: a = ±127 on all 32 lanes, u_w = 15 (q_w = +7) -> 16 * 127 * 15 = 30,480 <= 32,767.
        let g = Geometry {
            batches: 2,
            channels: 4 * GROUP_SIZE,
            frames: 17,
            outputs: 8,
        };
        let mut src = vec![0.0_f32; g.batches * g.channels * g.frames];
        for b in 0..g.batches {
            for grp in 0..4 {
                for k in 0..GROUP_SIZE {
                    for t in 0..g.frames {
                        // Force all lanes onto exact integer quantization grid (no .5 FMA ties):
                        // grp 0: all +255 or all -255 -> u_a = 255 / 0 across all 32 lanes (hits 32,640!)
                        // grp 1/2: 0 and ±255 -> exact endpoints with zp = 0 / 255
                        // grp 3: -128 and +127 (range = 255, scale = 1.0, zp = 128) -> exact 0 / 255
                        let val = match (grp, (b + t) & 1) {
                            (0, 0) => 255.0_f32,
                            (0, _) => -255.0_f32,
                            (1, _) => if k == 0 { 0.0 } else { 255.0 },
                            (2, _) => if k == 0 { 0.0 } else { -255.0 },
                            _ => if k & 1 == 0 { 127.0 } else { -128.0 },
                        };
                        src[(b * g.channels + grp * GROUP_SIZE + k) * g.frames + t] = val;
                    }
                }
            }
        }
        let mut weights = vec![0u8; g.outputs * 4 * 18];
        for o in 0..g.outputs {
            for grp in 0..4 {
                let blk = &mut weights[(o * 4 + grp) * 18..][..18];
                blk[..2].copy_from_slice(&0x3c00_u16.to_le_bytes()); // f16 scale 1.0
                // Alternate all -8 (0x00) and all +7 (0xff) to hammer both i16 endpoints.
                blk[2..].fill(if (o + grp) & 1 == 0 { 0x00 } else { 0xff });
            }
        }
        let bias: Vec<f32> = (0..g.outputs).map(|i| -3.0 + i as f32).collect();
        let expected = scalar_w4a8_ncl(asym, &g, &src, &weights, Some(&bias));
        let mut actual = vec![f32::NAN; expected.len()];
        run_simd_pointwise(asym, 4, &g, &src, &weights, Some(&bias), &mut actual);

        let mut max_err = 0.0_f32;
        for (&a, &e) in actual.iter().zip(&expected) {
            if !a.is_finite() {
                return Err(202);
            }
            let err = (a - e).abs();
            // Output magnitudes reach ~250,000, so allow FP32 rounding (~1e-2 relative to 2.5e5 is 4e-8!).
            let tol = e.abs() * 1e-5 + 1e-3;
            if err > tol {
                return Err(203);
            }
            max_err = max_err.max(err / (e.abs() + 1.0));
        }
        Ok(max_err)
    }

    pub(crate) fn check_zero_constant_and_extreme_groups(asym: bool) -> Result<f32, u32> {
        let g = Geometry {
            batches: 2,
            channels: 6 * GROUP_SIZE,
            frames: 9,
            outputs: 4,
        };
        let mut src = vec![0.0_f32; g.batches * g.channels * g.frames];
        for b in 0..g.batches {
            for t in 0..g.frames {
                for k in 0..GROUP_SIZE {
                    // grp 0: all zeros (range == 0)
                    // grp 1: constant positive (+3.75)
                    // grp 2: constant negative (-5.25)
                    // grp 3: tiny magnitude (1.27e-20 / -1.28e-20 -> exact grid, no .5 tie)
                    // grp 4: large magnitude (+1270.0 / -1280.0 -> range 2550, exact grid)
                    // grp 5: single-channel outlier + zeros
                    src[(b * g.channels + GROUP_SIZE + k) * g.frames + t] = 3.75;
                    src[(b * g.channels + 2 * GROUP_SIZE + k) * g.frames + t] = -5.25;
                    src[(b * g.channels + 3 * GROUP_SIZE + k) * g.frames + t] =
                        if k & 1 == 0 { 1.27e-20 } else { -1.28e-20 };
                    src[(b * g.channels + 4 * GROUP_SIZE + k) * g.frames + t] =
                        if k < 16 { 1270.0 } else { -1280.0 };
                    src[(b * g.channels + 5 * GROUP_SIZE + k) * g.frames + t] =
                        if k == (t % GROUP_SIZE) { 12.75 } else { 0.0 };
                }
            }
        }
        let weights = make_q4_weights(g.outputs, g.channels, 0xCAFE_BABE);
        let expected = scalar_w4a8_ncl(asym, &g, &src, &weights, None);
        let mut actual = vec![f32::NAN; expected.len()];
        run_simd_pointwise(asym, 2, &g, &src, &weights, None, &mut actual);

        let mut max_rel = 0.0_f32;
        for (&a, &e) in actual.iter().zip(&expected) {
            if !a.is_finite() {
                return Err(204);
            }
            let tol = e.abs() * 1e-4 + 1e-3;
            if (a - e).abs() > tol {
                return Err(205);
            }
            max_rel = max_rel.max((a - e).abs() / (e.abs() + 1.0));
        }
        Ok(max_rel)
    }

    pub(crate) fn check_shapes_tails_batches_and_accuracy(asym: bool) -> Result<f32, u32> {
        let cases: &[(usize, usize, usize, usize, bool)] = &[
            (1, 32, 1, 4, false),
            (1, 32, 3, 4, true),
            (2, 64, 4, 8, true),
            (2, 64, 5, 8, false),
            (1, 64, 7, 4, true),
            (2, 64, 8, 8, true),
            (3, 64, 9, 4, true),
            (2, 64, 15, 8, true),
            (2, 64, 16, 8, false),
            (2, 64, 17, 12, true),
            (2, 512, 19, 8, true),
            (1, 128, 31, 8, true),
            (2, 512, 57, 4, true),
        ];
        let mut rng = Rng(0x1234_5678_9ABC_DEF0 ^ (asym as u64));
        let mut max_rel_l2 = 0.0_f32;
        for &(batches, channels, frames, outputs, has_bias) in cases {
            let g = Geometry {
                batches,
                channels,
                frames,
                outputs,
            };
            // Skewed post-GELU-like distribution with positive outliers to stress AsymU8 & Sym.
            let mut src = vec![0.0_f32; batches * channels * frames];
            for (idx, v) in src.iter_mut().enumerate() {
                let raw = rng.f32_signed();
                *v = if idx % 29 == 0 {
                    raw.abs() * 8.0 - 0.15
                } else {
                    raw * 1.5 + 0.4
                };
            }
            let weights = make_q4_weights(outputs, channels, 0xDEAD_BEEF + channels as u64 + frames as u64);
            let bias_vec: Vec<f32> = (0..outputs).map(|i| rng.f32_signed() * 0.5 + i as f32 * 0.01).collect();
            let bias = has_bias.then_some(bias_vec.as_slice());

            let ref_int = scalar_w4a8_ncl(asym, &g, &src, &weights, bias);
            let ref_fp32 = scalar_fp32_q4_ncl(&g, &src, &weights, bias);
            let mut actual = vec![f32::NAN; ref_int.len()];
            run_simd_pointwise(asym, 4, &g, &src, &weights, bias, &mut actual);

            if actual.iter().any(|x| !x.is_finite()) {
                return Err(206);
            }
            let err_int = rel_l2(&actual, &ref_int);
            let err_fp32 = rel_l2(&actual, &ref_fp32);
            if err_int > 2e-3 {
                return Err(207);
            }
            // Group-32 8-bit quantization accuracy bound against FP32.
            if err_fp32 > 0.03 {
                return Err(208);
            }
            max_rel_l2 = max_rel_l2.max(err_int);
        }
        Ok(max_rel_l2)
    }

    pub(crate) fn run_all_w4a8_checks() -> Result<W4a8Report, u32> {
        #[cfg(not(target_arch = "wasm32"))]
        if !RuntimeState::supports_integer() {
            return Ok(W4a8Report::default());
        }

        let mut report = W4a8Report::default();
        let e0 = check_asymmetric_extrema()?;
        report.max_exact_err = report.max_exact_err.max(e0);
        report.cases_passed += 1;

        #[cfg(target_arch = "wasm32")]
        let modes: &[bool] = &[true, false];
        #[cfg(not(target_arch = "wasm32"))]
        let modes: &[bool] = &[true];

        for &asym in modes {
            let e_sat = check_i16_saturation_boundaries(asym)?;
            let e_ext = check_zero_constant_and_extreme_groups(asym)?;
            let e_cont = check_shapes_tails_batches_and_accuracy(asym)?;
            report.max_exact_err = report.max_exact_err.max(e_sat).max(e_ext);
            report.max_continuous_rel_l2 = report.max_continuous_rel_l2.max(e_cont);
            report.cases_passed += 3;
            if asym {
                report.asym_checked = 1;
            } else {
                report.sym_checked = 1;
            }
        }
        Ok(report)
    }
}

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod tests {
    use super::*;
    use crate::ops::RuntimeState;

    #[test]
    fn asymmetric_extrema_across_panels_and_batches() {
        if !RuntimeState::supports_integer() {
            return;
        }
        verify::check_asymmetric_extrema().expect("asymmetric extrema check failed");
    }

    #[test]
    fn i16_saturation_boundaries_never_overflow() {
        if !RuntimeState::supports_integer() {
            return;
        }
        verify::check_i16_saturation_boundaries(true).expect("i16 saturation boundary check failed");
    }

    #[test]
    fn zero_constant_and_extreme_groups_never_produce_nan() {
        if !RuntimeState::supports_integer() {
            return;
        }
        verify::check_zero_constant_and_extreme_groups(true)
            .expect("zero/constant/extreme group check failed");
    }

    #[test]
    fn shapes_group_boundaries_tails_and_batches_match_scalar() {
        if !RuntimeState::supports_integer() {
            return;
        }
        let report = verify::run_all_w4a8_checks().expect("W4A8 verification suite failed");
        eprintln!("Native W4A8 report: {report:?}");
        assert!(report.cases_passed >= 4);
    }

    #[test]
    fn multithreaded_4_threads_matches_1_thread_bit_exact_on_real_shapes() {
        if !RuntimeState::supports_integer() {
            return;
        }
        for (channels, outputs) in [(512usize, 2048usize), (2048, 512)] {
            let g = Geometry {
                batches: 2,
                channels,
                frames: 19,
                outputs,
            };
            let src: Vec<f32> = (0..g.batches * g.channels * g.frames)
                .map(|i| ((i as f32) * 0.13).sin() * 2.5 + 0.3)
                .collect();
            let groups = channels / GROUP_SIZE;
            let mut weights = vec![0u8; outputs * groups * 18];
            for (idx, blk) in weights.chunks_exact_mut(18).enumerate() {
                blk[..2].copy_from_slice(&0x3400_u16.to_le_bytes()); // 0.25
                for (j, byte) in blk[2..].iter_mut().enumerate() {
                    let lo = ((idx + j * 3) & 0x0f) as u8;
                    let hi = ((idx * 5 + j) & 0x0f) as u8;
                    *byte = lo | (hi << 4);
                }
            }
            let bias: Vec<f32> = (0..outputs).map(|i| (i as f32) * 0.001 - 0.5).collect();
            let mut out1 = vec![0.0_f32; g.batches * g.outputs * g.frames];
            let mut out4 = vec![0.0_f32; g.batches * g.outputs * g.frames];
            let mut ws1 = simd::Workspace::default();
            let mut ws4 = simd::Workspace::default();
            let mut pool1 = crate::ops::pool::Pool::new(1);
            let mut pool4 = crate::ops::pool::Pool::new(4);
            unsafe {
                simd::pointwise(&mut pool1, &mut ws1, &g, &src, &weights, Some(&bias), &mut out1);
                simd::pointwise(&mut pool4, &mut ws4, &g, &src, &weights, Some(&bias), &mut out4);
            }
            for (i, (&a, &b)) in out1.iter().zip(&out4).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "shape ({channels}->{outputs}) sample {i} differed: 1t={a} vs 4t={b}"
                );
            }
        }
    }
}
