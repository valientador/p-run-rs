use super::pool::Pool;
use crate::format::Kind;

#[cfg(target_arch = "aarch64")]
#[path = "neon.rs"]
mod neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[path = "wasm_simd.rs"]
mod wasm;

pub(crate) struct Kernels {
    pub(crate) pool: Pool,
    pub(crate) dot: Dot,
    #[cfg(feature = "holos")]
    pub(crate) holos_integer: bool,
}

impl Kernels {
    pub(crate) fn new(threads: usize) -> Self {
        Self {
            pool: Pool::new(threads),
            dot: Dot::new(),
            #[cfg(feature = "holos")]
            holos_integer: false,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Dot {
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
    #[cfg(target_arch = "x86_64")]
    f16c: bool,
    #[cfg(target_arch = "aarch64")]
    neon: bool,
}

pub(crate) fn half(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let mantissa = u32::from(bits & 0x03ff);
    let exponent = u32::from((bits >> 10) & 31);
    match exponent {
        0 => {
            let value = mantissa as f32 * 2.0f32.powi(-24);
            f32::from_bits(sign | value.to_bits())
        }
        31 => f32::from_bits(sign | 0x7f800000 | mantissa << 13),
        _ => f32::from_bits(sign | (exponent + 112) << 23 | mantissa << 13),
    }
}

fn scale(bytes: &[u8]) -> f32 {
    half(u16::from_le_bytes([bytes[0], bytes[1]]))
}

#[allow(dead_code)]
pub(super) fn scalar_unpack_uninit(
    kind: Kind,
    bytes: &[u8],
    output: &mut [std::mem::MaybeUninit<f32>],
) {
    match kind {
        Kind::F32 => output
            .iter_mut()
            .zip(bytes.as_chunks::<4>().0)
            .for_each(|(o, b)| {
                o.write(f32::from_le_bytes(*b));
            }),
        Kind::F16 => output
            .iter_mut()
            .zip(bytes.as_chunks::<2>().0)
            .for_each(|(o, b)| {
                o.write(scale(b));
            }),
        Kind::Q4 | Kind::Q8 => {
            for (values, block) in output
                .chunks_mut(32)
                .zip(bytes.chunks_exact(kind.row_bytes(32)))
            {
                let multiplier = scale(block);
                for (i, value) in values.iter_mut().enumerate() {
                    value.write(quant_value(kind, block, i) * multiplier);
                }
            }
        }
        Kind::I64 => unreachable!(),
    }
}

#[cfg(any(test, feature = "wasm-kernel-tests"))]
pub(super) fn scalar_unpack(kind: Kind, bytes: &[u8], output: &mut [f32]) {
    let uninit = unsafe {
        std::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<std::mem::MaybeUninit<f32>>(), output.len())
    };
    scalar_unpack_uninit(kind, bytes, uninit);
}

/// Unpack `bytes` into `output`, writing every element `0..output.len()` without reading prior contents.
#[allow(dead_code)]
pub(super) fn unpack_uninit(kind: Kind, bytes: &[u8], output: &mut [std::mem::MaybeUninit<f32>]) {
    debug_assert_eq!(bytes.len(), kind.row_bytes(output.len()));
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { wasm::unpack_ptr(kind, bytes, output.as_mut_ptr().cast::<f32>(), output.len()) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if cfg!(target_endian = "little") && std::arch::is_aarch64_feature_detected!("neon") {
        unsafe { neon::unpack_ptr(kind, bytes, output.as_mut_ptr().cast::<f32>(), output.len()) };
        return;
    }
    #[allow(unreachable_code)]
    scalar_unpack_uninit(kind, bytes, output);
}

#[allow(dead_code)]
pub(crate) fn unpack(kind: Kind, bytes: &[u8], output: &mut [f32]) {
    let uninit = unsafe {
        std::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<std::mem::MaybeUninit<f32>>(), output.len())
    };
    unpack_uninit(kind, bytes, uninit);
}

fn quant_value(kind: Kind, block: &[u8], i: usize) -> f32 {
    if kind == Kind::Q8 {
        return (block[2 + i] as i8) as f32;
    }
    let packed = block[2 + (i & 15)];
    let code = if i < 16 { packed & 15 } else { packed >> 4 };
    f32::from(code) - 8.0
}

impl Dot {
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn supports_avx2(self) -> bool {
        self.avx2
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) fn supports_tiles(self) -> bool {
        self.avx2 && self.f16c
    }

    #[cfg(target_arch = "aarch64")]
    pub(crate) fn supports_tiles(self) -> bool {
        self.neon
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub(crate) fn supports_tiles(self) -> bool {
        true
    }

    pub(super) fn new() -> Self {
        Self {
            #[cfg(target_arch = "x86_64")]
            avx2: std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"),
            #[cfg(target_arch = "x86_64")]
            f16c: std::is_x86_feature_detected!("f16c"),
            #[cfg(target_arch = "aarch64")]
            neon: std::arch::is_aarch64_feature_detected!("neon"),
        }
    }

    #[inline]
    pub(crate) fn floats(self, a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        #[cfg(target_arch = "x86_64")]
        if self.avx2 && a.len() >= 32 {
            // The runtime feature check gates the SIMD implementation.
            return unsafe { x86::float(a, b.as_ptr().cast()) };
        }
        #[cfg(target_arch = "aarch64")]
        if self.neon && a.len() >= 32 {
            return unsafe { neon::float(a, b.as_ptr().cast()) };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if a.len() >= 32 {
            return unsafe { wasm::float(a, b.as_ptr().cast()) };
        }
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[inline]
    pub(crate) fn packed(self, input: &[f32], weight: &[u8], kind: Kind) -> f32 {
        debug_assert_eq!(weight.len(), kind.row_bytes(input.len()));
        #[cfg(target_arch = "x86_64")]
        if self.avx2 && input.len() >= 32 {
            // Weight rows contain all bytes required for the specified layout.
            unsafe {
                match kind {
                    Kind::F32 => return x86::float(input, weight.as_ptr()),
                    Kind::F16 if self.f16c => return x86::fp16(input, weight),
                    Kind::Q4 => return x86::quant::<true>(input, weight),
                    Kind::Q8 => return x86::quant::<false>(input, weight),
                    _ => {}
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        if cfg!(target_endian = "little") && self.neon && input.len() >= 16 {
            unsafe {
                match kind {
                    Kind::F32 => return neon::float(input, weight.as_ptr()),
                    Kind::F16 => return neon::fp16(input, weight),
                    Kind::Q4 if input.len() >= 32 => return neon::quant::<true>(input, weight),
                    Kind::Q8 if input.len() >= 32 => return neon::quant::<false>(input, weight),
                    _ => {}
                }
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if input.len() >= 16 {
            unsafe {
                match kind {
                    Kind::F32 => return wasm::float(input, weight.as_ptr()),
                    Kind::F16 => return wasm::fp16(input, weight),
                    Kind::Q4 if input.len() >= 32 => return wasm::quant::<true>(input, weight),
                    Kind::Q8 if input.len() >= 32 => return wasm::quant::<false>(input, weight),
                    _ => {}
                }
            }
        }
        scalar(input, weight, kind)
    }

    #[allow(dead_code)]
    pub(super) fn packed_rows(
        self,
        output: &mut [f32],
        input: &[f32],
        width: usize,
        weight: &[u8],
        kind: Kind,
        bias: f32,
    ) {
        #[allow(unused_mut)]
        let mut start = 0;
        #[cfg(target_arch = "x86_64")]
        if self.avx2 && self.f16c && width >= 32 {
            let end = output.len() / 4 * 4;
            for (dst, rows) in output[..end]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(input.chunks_exact(width * 4))
            {
                // Four consecutive input rows share the same packed weight row.
                let values = unsafe {
                    match kind {
                        Kind::F32 => x86::four::<0>(rows, width, weight),
                        Kind::F16 => x86::four::<1>(rows, width, weight),
                        Kind::Q4 => x86::four::<2>(rows, width, weight),
                        Kind::Q8 => x86::four::<3>(rows, width, weight),
                        Kind::I64 => unreachable!(),
                    }
                };
                for (d, v) in dst.iter_mut().zip(values) {
                    *d = v + bias;
                }
            }
            start = end;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if width >= 32 {
            let end = output.len() / 4 * 4;
            for (dst, rows) in output[..end]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(input.chunks_exact(width * 4))
            {
                let values = unsafe {
                    match kind {
                        Kind::F32 => wasm::four::<0>(rows, width, weight),
                        Kind::F16 => wasm::four::<1>(rows, width, weight),
                        Kind::Q4 => wasm::four::<2>(rows, width, weight),
                        Kind::Q8 => wasm::four::<3>(rows, width, weight),
                        Kind::I64 => unreachable!(),
                    }
                };
                for (d, v) in dst.iter_mut().zip(values) {
                    *d = v + bias;
                }
            }
            start = end;
        }
        for (dst, row) in output[start..]
            .iter_mut()
            .zip(input[start * width..].chunks_exact(width))
        {
            *dst = self.packed(row, weight, kind) + bias;
        }
    }
}

fn scalar(input: &[f32], weight: &[u8], kind: Kind) -> f32 {
    match kind {
        Kind::F32 => input
            .iter()
            .zip(weight.as_chunks::<4>().0)
            .map(|(a, b)| a * f32::from_le_bytes(*b))
            .sum(),
        Kind::F16 => input
            .iter()
            .zip(weight.as_chunks::<2>().0)
            .map(|(a, b)| a * scale(b))
            .sum(),
        Kind::Q4 | Kind::Q8 => input
            .chunks(32)
            .zip(weight.chunks_exact(kind.row_bytes(32)))
            .map(|(values, block)| {
                values
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v * quant_value(kind, block, i))
                    .sum::<f32>()
                    * scale(block)
            })
            .sum(),
        Kind::I64 => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{scalar, scale, Kind};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    fn sum(v: __m256) -> f32 {
        let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let b = _mm_hadd_ps(a, a);
        _mm_cvtss_f32(_mm_hadd_ps(b, b))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn float(input: &[f32], weights: *const u8) -> f32 {
        let mut accumulators = [_mm256_setzero_ps(); 4];
        let block_len = input.len() / 32 * 32;
        for i in (0..block_len).step_by(32) {
            for (j, acc) in accumulators.iter_mut().enumerate() {
                let k = i + j * 8;
                let a = _mm256_loadu_ps(input.as_ptr().add(k));
                let b = _mm256_loadu_ps(weights.add(k * 4).cast());
                *acc = _mm256_fmadd_ps(a, b, *acc);
            }
        }
        let mut out = sum(_mm256_add_ps(
            _mm256_add_ps(accumulators[0], accumulators[1]),
            _mm256_add_ps(accumulators[2], accumulators[3]),
        ));
        for (i, x) in input.iter().enumerate().skip(block_len) {
            let bits = std::ptr::read_unaligned(weights.add(i * 4).cast::<u32>());
            out += x * f32::from_bits(u32::from_le(bits));
        }
        out
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn fp16(input: &[f32], weights: &[u8]) -> f32 {
        let mut accumulators = [_mm256_setzero_ps(); 4];
        let block_len = input.len() / 32 * 32;
        for i in (0..block_len).step_by(32) {
            for (j, acc) in accumulators.iter_mut().enumerate() {
                let k = i + j * 8;
                let a = _mm256_loadu_ps(input.as_ptr().add(k));
                let b = _mm256_cvtph_ps(_mm_loadu_si128(weights.as_ptr().add(k * 2).cast()));
                *acc = _mm256_fmadd_ps(a, b, *acc);
            }
        }
        sum(_mm256_add_ps(
            _mm256_add_ps(accumulators[0], accumulators[1]),
            _mm256_add_ps(accumulators[2], accumulators[3]),
        )) + scalar(&input[block_len..], &weights[block_len * 2..], Kind::F16)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn quant<const FOUR: bool>(input: &[f32], weights: &[u8]) -> f32 {
        let bytes = if FOUR { 18 } else { 34 };
        let mut acc = _mm256_setzero_ps();
        let mask = _mm_set1_epi8(15);
        let zero = _mm_set1_epi8(8);
        let block_count = input.len() / 32;
        for i in 0..block_count {
            let j = i * bytes;
            let w = weights.as_ptr().add(j + 2);
            let first = _mm_loadu_si128(w.cast());
            let (lo, hi) = if FOUR {
                (
                    _mm_sub_epi8(_mm_and_si128(first, mask), zero),
                    _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(first), mask), zero),
                )
            } else {
                (first, _mm_loadu_si128(w.add(16).cast()))
            };
            let mut partial = _mm256_setzero_ps();
            for (k, q) in [lo, _mm_srli_si128::<8>(lo), hi, _mm_srli_si128::<8>(hi)]
                .into_iter()
                .enumerate()
            {
                let x = _mm256_loadu_ps(input.as_ptr().add(i * 32 + k * 8));
                let q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
                partial = _mm256_fmadd_ps(x, q, partial);
            }
            acc = _mm256_fmadd_ps(partial, _mm256_set1_ps(scale(&weights[j..])), acc);
        }
        sum(acc)
            + scalar(
                &input[block_count * 32..],
                &weights[block_count * bytes..],
                if FOUR { Kind::Q4 } else { Kind::Q8 },
            )
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(dead_code)]
    pub(super) unsafe fn four<const MODE: u8>(input: &[f32], width: usize, w: &[u8]) -> [f32; 4] {
        let bases: [*const f32; 4] = std::array::from_fn(|i| input.as_ptr().add(i * width));
        let mut acc = [_mm256_setzero_ps(); 4];
        let block_len = width / 32;
        let bytes = [128, 64, 18, 34][MODE as usize];
        let mask = _mm_set1_epi8(15);
        let zero = _mm_set1_epi8(8);
        for block in 0..block_len {
            let input_offset = block * 32;
            let weight = w.as_ptr().add(block * bytes);
            let packed = if MODE >= 2 {
                let first = _mm_loadu_si128(weight.add(2).cast());
                let (lo, hi) = if MODE == 2 {
                    (
                        _mm_sub_epi8(_mm_and_si128(first, mask), zero),
                        _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(first), mask), zero),
                    )
                } else {
                    (first, _mm_loadu_si128(weight.add(18).cast()))
                };
                [lo, _mm_srli_si128::<8>(lo), hi, _mm_srli_si128::<8>(hi)]
            } else {
                [_mm_setzero_si128(); 4]
            };
            let mut partial = if MODE < 2 {
                acc
            } else {
                [_mm256_setzero_ps(); 4]
            };
            for (lane, codes) in packed.into_iter().enumerate() {
                let weight = match MODE {
                    0 => _mm256_loadu_ps(weight.add(lane * 32).cast()),
                    1 => _mm256_cvtph_ps(_mm_loadu_si128(weight.add(lane * 16).cast())),
                    _ => _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes)),
                };
                for j in 0..4 {
                    let x = _mm256_loadu_ps(bases[j].add(input_offset + lane * 8));
                    partial[j] = _mm256_fmadd_ps(x, weight, partial[j]);
                }
            }
            if MODE >= 2 {
                let bits = std::ptr::read_unaligned(weight.cast::<u16>());
                let scale = _mm256_cvtph_ps(_mm_set1_epi16(bits as i16));
                for j in 0..4 {
                    acc[j] = _mm256_fmadd_ps(partial[j], scale, acc[j]);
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
}

#[cfg(any(test, feature = "wasm-kernel-tests"))]
pub(crate) mod verify {
    use super::*;

    pub(crate) fn run_unpack_and_dot_checks() -> Result<u32, u32> {
        let mut checks = 0_u32;

        // 1. Exhaustive bit-exact check across ALL 65,536 IEEE 754 binary16 patterns
        // (including +0/-0, all 2,046 subnormals, min/max normals, +Inf/-Inf, and all NaN payloads).
        let mut all_f16_bytes = Vec::with_capacity(65536 * 2 + 3);
        all_f16_bytes.extend_from_slice(&[0xaa, 0xbb, 0xcc]); // Deliberate unaligned +3 offset!
        for bits in 0_u32..=65535 {
            all_f16_bytes.extend_from_slice(&(bits as u16).to_le_bytes());
        }
        let mut got_f16 = vec![0.0_f32; 65536];
        unpack(Kind::F16, &all_f16_bytes[3..], &mut got_f16);
        for (bits, &actual) in got_f16.iter().enumerate() {
            let expected = half(bits as u16);
            if actual.to_bits() != expected.to_bits() {
                return Err(10);
            }
        }
        checks += 1;

        // 2. Unpack Q4, Q8, F16, F32 across full blocks, incomplete groups, tails, and unaligned offsets.
        let lengths = [0_usize, 1, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 67, 128];
        let scales: [u16; 6] = [
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // smallest subnormal
            0x3c00, // +1.0
            0xbc00, // -1.0
            0x7bff, // max finite f16 (65504)
        ];
        for &len in &lengths {
            for kind in [Kind::F32, Kind::F16, Kind::Q4, Kind::Q8] {
                let raw_len = kind.row_bytes(len);
                for align_off in [0_usize, 1, 3] {
                    let mut buf = vec![0x5a_u8; align_off + raw_len];
                    let slice = &mut buf[align_off..];
                    match kind {
                        Kind::F32 => {
                            for i in 0..len {
                                let v = ((i as i32 % 19) - 9) as f32 * 0.375;
                                slice[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                        Kind::F16 => {
                            for i in 0..len {
                                let bits = scales[i % scales.len()] ^ ((i as u16).wrapping_mul(257) & 0x03ff);
                                slice[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                            }
                        }
                        Kind::Q4 => {
                            let blocks = len.div_ceil(32);
                            for b in 0..blocks {
                                let blk = &mut slice[b * 18..(b + 1) * 18];
                                blk[..2].copy_from_slice(&scales[b % scales.len()].to_le_bytes());
                                for j in 0..16 {
                                    // Include extreme nibbles 0 (-8) and 15 (+7).
                                    let lo = ((b * 7 + j) % 16) as u8;
                                    let hi = (15 - ((b * 5 + j) % 16)) as u8;
                                    blk[2 + j] = lo | (hi << 4);
                                }
                            }
                        }
                        Kind::Q8 => {
                            let blocks = len.div_ceil(32);
                            for b in 0..blocks {
                                let blk = &mut slice[b * 34..(b + 1) * 34];
                                blk[..2].copy_from_slice(&scales[b % scales.len()].to_le_bytes());
                                for j in 0..32 {
                                    // Include extreme i8 values -128 and +127.
                                    let val = match j {
                                        0 => i8::MIN,
                                        1 => i8::MAX,
                                        2 => 0,
                                        _ => ((b * 13 + j * 17) % 256) as u8 as i8,
                                    };
                                    blk[2 + j] = val as u8;
                                }
                            }
                        }
                        Kind::I64 => unreachable!(),
                    }
                    let mut expected = vec![0.0_f32; len];
                    let mut actual = vec![0.0_f32; len];
                    scalar_unpack(kind, slice, &mut expected);
                    unpack(kind, slice, &mut actual);
                    for i in 0..len {
                        if actual[i].to_bits() != expected[i].to_bits() {
                            return Err(20);
                        }
                    }
                    checks += 1;
                }
            }
        }

        // 3. Dot::packed & Dot::packed_rows across F32, F16, Q4, Q8 (full blocks + tails + unaligned).
        let dot = Dot::new();
        for &width in &[16_usize, 23, 32, 37, 64, 71] {
            let input: Vec<f32> = (0..width * 5)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.125)
                .collect();
            for kind in [Kind::F32, Kind::F16, Kind::Q4, Kind::Q8] {
                let raw_len = kind.row_bytes(width);
                let mut padded = vec![0_u8; 3 + raw_len];
                let w = &mut padded[3..];
                match kind {
                    Kind::F32 => {
                        for i in 0..width {
                            let v = ((i % 11) as f32 - 5.0) * 0.25;
                            w[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    Kind::F16 => {
                        for i in 0..width {
                            let bits = match i % 5 {
                                0 => 0x3c00_u16, // 1.0
                                1 => 0xbc00_u16, // -1.0
                                2 => 0x0001_u16, // subnormal
                                3 => 0x3400_u16, // 0.25
                                _ => 0xb800_u16, // -0.5
                            };
                            w[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                        }
                    }
                    Kind::Q4 | Kind::Q8 => {
                        let bsz = kind.row_bytes(32);
                        for (b, blk) in w.chunks_exact_mut(bsz).enumerate() {
                            let sc = if b % 2 == 0 { 0x3400_u16 } else { 0xb000_u16 };
                            blk[..2].copy_from_slice(&sc.to_le_bytes());
                            for (j, byte) in blk[2..].iter_mut().enumerate() {
                                *byte = (j.wrapping_mul(17).wrapping_add(b * 9 + 5)) as u8;
                            }
                        }
                    }
                    Kind::I64 => unreachable!(),
                }
                let mut out = [0.0_f32; 5];
                let bias = 0.25_f32;
                dot.packed_rows(&mut out, &input, width, w, kind, bias);
                for (r, &actual) in out.iter().enumerate() {
                    let row = &input[r * width..(r + 1) * width];
                    let expected_dot = scalar(row, w, kind);
                    let single_dot = dot.packed(row, w, kind);
                    let tol = 1e-4_f32 * expected_dot.abs().max(1.0);
                    if !single_dot.is_finite() || (single_dot - expected_dot).abs() > tol {
                        return Err(30);
                    }
                    if !actual.is_finite() || (actual - (expected_dot + bias)).abs() > tol {
                        return Err(31);
                    }
                }
                checks += 1;
            }
        }
        Ok(checks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_and_dot_exhaustive_checks_match_scalar() {
        let passed = verify::run_unpack_and_dot_checks().expect("unpack/dot checks failed");
        assert!(passed >= 150);
    }

    #[test]
    fn packed_rows_match_scalar_for_full_blocks_and_tails() {
        let width = 37;
        let input: Vec<_> = (0..width * 5)
            .map(|i| (i as f32 % 17.0 - 8.0) * 0.125)
            .collect();
        for kind in [Kind::F32, Kind::F16, Kind::Q4, Kind::Q8] {
            let mut weight = Vec::new();
            match kind {
                Kind::F32 => {
                    for i in 0..width {
                        weight.extend(((i as f32 % 9.0 - 4.0) * 0.25).to_le_bytes());
                    }
                }
                Kind::F16 => {
                    for i in 0..width {
                        weight
                            .extend((if i % 3 == 0 { 0xb400u16 } else { 0x3400u16 }).to_le_bytes());
                    }
                }
                Kind::Q4 | Kind::Q8 => {
                    for bits in [0xb400u16, 0x3000u16] {
                        weight.extend(bits.to_le_bytes());
                        let bytes = kind.row_bytes(32) - 2;
                        weight.extend((0..bytes).map(|i| (i * 17 + 8) as u8));
                    }
                }
                Kind::I64 => unreachable!(),
            }
            let mut got = [0.0; 5];
            let bias = 0.25;
            Dot::new().packed_rows(&mut got, &input, width, &weight, kind, bias);
            for (actual, x) in got.into_iter().zip(input.chunks_exact(width)) {
                assert!(
                    (actual - (scalar(x, &weight, kind) + bias)).abs() < 1e-5,
                    "mismatch for {kind:?}"
                );
            }
        }
    }
}
