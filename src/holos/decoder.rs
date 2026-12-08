//! HolosTTS waveform decoder (iSTFTNet + HnNSF, channels-last `[T, C]`).
//! Exact mirror of `holos_mlx/src/holos_mlx/decoder.py`.

use super::layers::{AdainResBlk1d, Conv1dLayer, LinearLayer};
use super::ops::{conv_transpose1d, fused_film_snake, leaky_relu_in_place, WeightRef};
use crate::ops::dot::Kernels;
use crate::prk::PrkPackage;
use crate::Result;

#[cfg(not(target_family = "wasm"))]
#[inline]
fn now_opt(enabled: bool) -> Option<std::time::Instant> {
    if enabled {
        Some(std::time::Instant::now())
    } else {
        None
    }
}

#[cfg(target_family = "wasm")]
#[inline]
fn now_opt(_enabled: bool) -> Option<()> {
    None
}

#[cfg(not(target_family = "wasm"))]
#[inline]
fn elapsed_ms(t: Option<std::time::Instant>) -> f64 {
    t.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0)
}

#[cfg(target_family = "wasm")]
#[inline]
fn elapsed_ms(_t: Option<()>) -> f64 {
    0.0
}

/// Stage-by-stage millisecond breakdown for profiling HolosTTS inference.
#[derive(Clone, Copy, Debug, Default)]
pub struct HolosBreakdown {
    pub encode_ms: f64,
    pub pros_enc_ms: f64,
    pub dur_pred_ms: f64,
    pub pros_pred_ms: f64,
    pub acou_enc_ms: f64,
    pub source_ms: f64,
    pub dec_feat_ms: f64,
    pub stft_ms: f64,
    pub ups_ms: f64,
    pub noise_conv_ms: f64,
    pub noise_res_ms: f64,
    pub resblocks_ms: f64,
    pub post_istft_ms: f64,
    pub total_ms: f64,
}

const SAMPLE_RATE: f32 = 24000.0;
const HARMONICS: usize = 9;
const SINE_AMP: f32 = 0.1;
const NOISE_STD: f32 = 0.003;
const VOICED_THRESHOLD: f32 = 10.0;
const UPSAMPLE_TOTAL: usize = 300; // 6 * 5 * 10
const N_FFT: usize = 40;
const HOP: usize = 10;
const BINS: usize = N_FFT / 2 + 1; // 21

/// Polynomial `atan2` matching PyTorch/MLX `CustomSTFT` (max error ~1.2e-5 rad).
#[inline]
fn atan2_approx(imag: f32, real: f32) -> f32 {
    let abs_real = real.abs();
    let abs_imag = imag.abs();
    let high = abs_real.max(abs_imag);
    if high == 0.0 {
        return 0.0;
    }
    let low = abs_real.min(abs_imag);
    let ratio = low / high;
    let sq = ratio * ratio;
    let mut angle = ratio
        * (0.9998660
            + sq * (-0.3302995 + sq * (0.1801410 + sq * (-0.0851330 + sq * 0.0208351))));
    if abs_imag > abs_real {
        angle = std::f32::consts::FRAC_PI_2 - angle;
    }
    if real < 0.0 {
        angle = std::f32::consts::PI - angle;
    }
    if imag < 0.0 {
        angle = -angle;
    }
    angle
}

/// Precomputed basis tables for `CustomSTFT(n_fft=40, hop=10)`.
struct Stft40 {
    /// Analysis basis `[2 * BINS, N_FFT]` (row-major for fast dot products per bin).
    dft_rows: [[f32; N_FFT]; 2 * BINS],
    /// Synthesis basis `[N_FFT, 2 * BINS]` (row-major per time sample `t in 0..N_FFT`).
    idft_rows: [[f32; 2 * BINS]; N_FFT],
    window_sq: [f32; N_FFT],
}

impl Stft40 {
    fn new() -> Self {
        let mut window = [0.0f32; N_FFT];
        for t in 0..N_FFT {
            let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * t as f64 / N_FFT as f64).cos();
            window[t] = w as f32;
        }
        let mut dft_rows = [[0.0f32; N_FFT]; 2 * BINS];
        let mut idft_rows = [[0.0f32; 2 * BINS]; N_FFT];
        let mut window_sq = [0.0f32; N_FFT];
        for t in 0..N_FFT {
            window_sq[t] = window[t] * window[t];
        }
        let two_pi = 2.0f32 * std::f32::consts::PI;
        for k in 0..BINS {
            let scale = if k == 0 || k == BINS - 1 {
                1.0 / N_FFT as f32
            } else {
                2.0 / N_FFT as f32
            };
            for t in 0..N_FFT {
                let angle = two_pi * (k as f32) * (t as f32) / (N_FFT as f32);
                let c = angle.cos();
                let s = angle.sin();
                dft_rows[k][t] = c * window[t];
                dft_rows[BINS + k][t] = -s * window[t];
                idft_rows[t][k] = c * scale * window[t];
                idft_rows[t][BINS + k] = -s * scale * window[t];
            }
        }
        Self {
            dft_rows,
            idft_rows,
            window_sq,
        }
    }

    /// `[L]` -> concatenated `[magnitude, phase]` of shape `[L / 10 + 1, 42]`.
    fn transform_concat(&self, kernels: &mut Kernels, signal: &[f32]) -> (Vec<f32>, usize) {
        let pad = N_FFT / 2; // 20
        let l = signal.len();
        let mut padded = Vec::with_capacity(l + 2 * pad);
        for i in (1..=pad).rev() {
            padded.push(signal[i]);
        }
        padded.extend_from_slice(signal);
        for i in (l - pad - 1..l - 1).rev() {
            padded.push(signal[i]);
        }

        let frames = (padded.len() - N_FFT) / HOP + 1;
        let stride_out = 2 * BINS;
        let mut out = vec![0.0f32; frames * stride_out];
        let dft_rows = &self.dft_rows;
        let padded_ref = &padded;
        let chunk_frames = 64usize;
        let work = frames.saturating_mul(BINS * N_FFT * 4);
        kernels
            .pool
            .chunks(&mut out, chunk_frames * stride_out, work, |chunk_idx, dst_chunk| {
                let f0 = chunk_idx * chunk_frames;
                let n = dst_chunk.len() / stride_out;
                for local_f in 0..n {
                    let f = f0 + local_f;
                    let win = &padded_ref[f * HOP..f * HOP + N_FFT];
                    let dst = &mut dst_chunk[local_f * stride_out..(local_f + 1) * stride_out];
                    for k in 0..BINS {
                        let r_row = &dft_rows[k];
                        let i_row = &dft_rows[BINS + k];
                        let mut re = 0.0f32;
                        let mut im = 0.0f32;
                        for t in 0..N_FFT {
                            let xv = win[t];
                            re += xv * r_row[t];
                            im += xv * i_row[t];
                        }
                        dst[k] = (re * re + im * im + 1e-8).sqrt();
                        dst[BINS + k] = if k == 0 {
                            if re < 0.0 {
                                std::f32::consts::PI
                            } else {
                                0.0
                            }
                        } else {
                            atan2_approx(im, re)
                        };
                    }
                }
            });
        (out, frames)
    }

    /// `mag [frames, 21]`, `phase [frames, 21]` -> waveform `[(frames - 1) * hop]`.
    fn inverse(&self, kernels: &mut Kernels, mag: &[f32], phase: &[f32], frames: usize) -> Vec<f32> {
        let parts = N_FFT / HOP; // 4
        let raw_len = (frames + parts - 1) * HOP;
        let mut frame_time = vec![0.0f32; frames * N_FFT];
        let idft_rows = &self.idft_rows;
        let chunk_frames = 64usize;
        let work = frames.saturating_mul(N_FFT * BINS * 4);
        kernels
            .pool
            .chunks(&mut frame_time, chunk_frames * N_FFT, work, |chunk_idx, dst_chunk| {
                let f0 = chunk_idx * chunk_frames;
                let n = dst_chunk.len() / N_FFT;
                let mut spec = [0.0f32; 2 * BINS];
                for local_f in 0..n {
                    let f = f0 + local_f;
                    let m = &mag[f * BINS..(f + 1) * BINS];
                    let p = &phase[f * BINS..(f + 1) * BINS];
                    for k in 0..BINS {
                        let (s, c) = p[k].sin_cos();
                        spec[k] = m[k] * c;
                        spec[BINS + k] = m[k] * s;
                    }
                    let dst = &mut dst_chunk[local_f * N_FFT..(local_f + 1) * N_FFT];
                    for t in 0..N_FFT {
                        let row = &idft_rows[t];
                        let mut acc = 0.0f32;
                        for j in 0..2 * BINS {
                            acc += spec[j] * row[j];
                        }
                        dst[t] = acc;
                    }
                }
            });

        let mut out = vec![0.0f32; raw_len];
        let mut win_sum = vec![0.0f32; raw_len];
        for f in 0..frames {
            let base = f * HOP;
            let ft = &frame_time[f * N_FFT..(f + 1) * N_FFT];
            for t in 0..N_FFT {
                out[base + t] += ft[t];
                win_sum[base + t] += self.window_sq[t];
            }
        }
        let cut = N_FFT / 2;
        let valid = raw_len - 2 * cut;
        let mut wav = Vec::with_capacity(valid);
        for i in cut..raw_len - cut {
            let denom = win_sum[i].max(1e-8);
            wav.push(out[i] / denom);
        }
        wav
    }
}

struct ConvTranspose1dLayer {
    weight: WeightRef,
    bias: Vec<f32>,
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    padding: usize,
}

impl ConvTranspose1dLayer {
    fn load(
        pkg: &PrkPackage,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        k: usize,
        stride: usize,
        padding: usize,
    ) -> Result<Self> {
        let weight = WeightRef::load(pkg, &format!("{prefix}.weight"), out_c, k * in_c)?;
        let bias = pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.bias"))?)?;
        Ok(Self {
            weight,
            bias,
            in_c,
            out_c,
            k,
            stride,
            padding,
        })
    }

    fn run(&self, pkg: &PrkPackage, kernels: &mut Kernels, x: &[f32], t_in: usize) -> (Vec<f32>, usize) {
        let t_out = (t_in - 1) * self.stride + self.k - 2 * self.padding;
        let mut out = vec![0.0f32; t_out * self.out_c];
        conv_transpose1d(
            pkg,
            kernels,
            self.weight,
            Some(&self.bias),
            x,
            t_in,
            self.in_c,
            self.k,
            self.stride,
            self.padding,
            &mut out,
        );
        (out, t_out)
    }
}

struct FiLM1d {
    fc: LinearLayer,
    channels: usize,
}

impl FiLM1d {
    fn load(pkg: &PrkPackage, prefix: &str, style_dim: usize, channels: usize) -> Result<Self> {
        let fc = LinearLayer::load(pkg, &format!("{prefix}.fc"), style_dim, channels * 2, true)?;
        Ok(Self { fc, channels })
    }

    fn eval(&self, pkg: &PrkPackage, kernels: &Kernels, style: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut gb = vec![0.0f32; self.channels * 2];
        self.fc.run_vec(pkg, kernels, style, &mut gb);
        let beta = gb.split_off(self.channels);
        (gb, beta)
    }
}

struct FiLMResBlock1 {
    channels: usize,
    convs1: Vec<Conv1dLayer>,
    convs2: Vec<Conv1dLayer>,
    film1: Vec<FiLM1d>,
    film2: Vec<FiLM1d>,
    alpha1: Vec<Vec<f32>>,
    alpha2: Vec<Vec<f32>>,
}

impl FiLMResBlock1 {
    fn load(
        pkg: &PrkPackage,
        prefix: &str,
        channels: usize,
        k: usize,
        dilations: &[usize],
        style_dim: usize,
    ) -> Result<Self> {
        let n = dilations.len();
        let mut convs1 = Vec::with_capacity(n);
        let mut convs2 = Vec::with_capacity(n);
        let mut film1 = Vec::with_capacity(n);
        let mut film2 = Vec::with_capacity(n);
        let mut alpha1 = Vec::with_capacity(n);
        let mut alpha2 = Vec::with_capacity(n);
        for (i, &d) in dilations.iter().enumerate() {
            convs1.push(Conv1dLayer::load(
                pkg,
                &format!("{prefix}.convs1.{i}"),
                channels,
                channels,
                k,
                1,
                (k - 1) * d / 2,
                d,
                true,
            )?);
            convs2.push(Conv1dLayer::load(
                pkg,
                &format!("{prefix}.convs2.{i}"),
                channels,
                channels,
                k,
                1,
                (k - 1) / 2,
                1,
                true,
            )?);
            film1.push(FiLM1d::load(pkg, &format!("{prefix}.film1.{i}"), style_dim, channels)?);
            film2.push(FiLM1d::load(pkg, &format!("{prefix}.film2.{i}"), style_dim, channels)?);
            alpha1.push(pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.alpha1.{i}"))?)?);
            alpha2.push(pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.alpha2.{i}"))?)?);
        }
        Ok(Self {
            channels,
            convs1,
            convs2,
            film1,
            film2,
            alpha1,
            alpha2,
        })
    }

    fn run_in_place(
        &self,
        pkg: &PrkPackage,
        kernels: &mut Kernels,
        x: &mut [f32],
        t_len: usize,
        style: &[f32],
        buf_a: &mut Vec<f32>,
        buf_b: &mut Vec<f32>,
    ) {
        let needed = t_len * self.channels;
        if buf_a.len() != needed {
            buf_a.resize(needed, 0.0);
        }
        if buf_b.len() != needed {
            buf_b.resize(needed, 0.0);
        }
        for i in 0..self.convs1.len() {
            let (g1, b1) = self.film1[i].eval(pkg, kernels, style);
            fused_film_snake(kernels, x, self.channels, &g1, &b1, &self.alpha1[i], buf_a);
            self.convs1[i].run(pkg, kernels, buf_a, t_len, buf_b);

            let (g2, b2) = self.film2[i].eval(pkg, kernels, style);
            fused_film_snake(kernels, buf_b, self.channels, &g2, &b2, &self.alpha2[i], buf_a);
            self.convs2[i].run(pkg, kernels, buf_a, t_len, buf_b);

            for (dst, &r) in x.iter_mut().zip(buf_b.iter()) {
                *dst += r;
            }
        }
    }
}

pub(crate) struct Generator {
    source_weight: Vec<f32>, // [9]
    source_bias: f32,
    source_weight_norm: f32,
    ups: Vec<ConvTranspose1dLayer>,
    noise_convs: Vec<Conv1dLayer>,
    noise_res: Vec<FiLMResBlock1>,
    resblocks: Vec<FiLMResBlock1>,
    conv_post: Conv1dLayer,
    stft: Stft40,
}

impl Generator {
    fn load(pkg: &PrkPackage, prefix: &str, style_dim: usize) -> Result<Self> {
        let source_weight = pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.m_source.l_linear.weight"))?)?;
        let source_bias = pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.m_source.l_linear.bias"))?)?[0];
        let source_weight_norm = source_weight.iter().map(|&w| w * w).sum::<f32>().sqrt();

        let ups_rates = [6usize, 5];
        let ups_kernels = [12usize, 10];
        let res_kernels = [3usize, 7, 11];
        let dilations = [1usize, 3, 5];

        let mut ups = Vec::with_capacity(2);
        let mut noise_convs = Vec::with_capacity(2);
        let mut noise_res = Vec::with_capacity(2);
        let mut resblocks = Vec::with_capacity(6);

        let mut in_c = 512usize;
        for i in 0..2 {
            let out_c = in_c / 2;
            let rate = ups_rates[i];
            let k = ups_kernels[i];
            ups.push(ConvTranspose1dLayer::load(
                pkg,
                &format!("{prefix}.ups.{i}"),
                in_c,
                out_c,
                k,
                rate,
                (k - rate) / 2,
            )?);
            for (j, &rk) in res_kernels.iter().enumerate() {
                resblocks.push(FiLMResBlock1::load(
                    pkg,
                    &format!("{prefix}.resblocks.{}", i * res_kernels.len() + j),
                    out_c,
                    rk,
                    &dilations,
                    style_dim,
                )?);
            }
            if i == 0 {
                let stride = ups_rates[1]; // 5
                noise_convs.push(Conv1dLayer::load(
                    pkg,
                    &format!("{prefix}.noise_convs.0"),
                    N_FFT + 2,
                    out_c,
                    stride * 2,
                    stride,
                    (stride + 1) / 2,
                    1,
                    true,
                )?);
                noise_res.push(FiLMResBlock1::load(
                    pkg,
                    &format!("{prefix}.noise_res.0"),
                    out_c,
                    7,
                    &dilations,
                    style_dim,
                )?);
            } else {
                noise_convs.push(Conv1dLayer::load(
                    pkg,
                    &format!("{prefix}.noise_convs.1"),
                    N_FFT + 2,
                    out_c,
                    1,
                    1,
                    0,
                    1,
                    true,
                )?);
                noise_res.push(FiLMResBlock1::load(
                    pkg,
                    &format!("{prefix}.noise_res.1"),
                    out_c,
                    11,
                    &dilations,
                    style_dim,
                )?);
            }
            in_c = out_c;
        }
        let conv_post = Conv1dLayer::load(pkg, &format!("{prefix}.conv_post"), in_c, N_FFT + 2, 7, 1, 3, 1, true)?;

        Ok(Self {
            source_weight,
            source_bias,
            source_weight_norm,
            ups,
            noise_convs,
            noise_res,
            resblocks,
            conv_post,
            stft: Stft40::new(),
        })
    }

    /// Generate harmonic+noise excitation `[2F * 300]` from `f0 [2F]`.
    /// When `noise_gen` is `None`, runs deterministic zero-noise mode for golden parity testing.
    pub(crate) fn source(
        &self,
        kernels: &mut Kernels,
        f0: &[f32],
        noise_gen: Option<&mut dyn FnMut() -> f32>,
    ) -> Vec<f32> {
        let f2 = f0.len();
        let total = f2 * UPSAMPLE_TOTAL;
        let mut out = vec![0.0f32; total];
        let mut cum = [0.0f64; HARMONICS];
        let two_pi = 2.0 * std::f32::consts::PI;

        let mut frame_params = Vec::with_capacity(f2);
        for &f0_val in f0 {
            let voiced = f0_val > VOICED_THRESHOLD;
            let mut rad = [0.0f32; HARMONICS];
            let mut start = [0.0f32; HARMONICS];
            for h in 0..HARMONICS {
                let r = (f0_val * (h + 1) as f32 / SAMPLE_RATE).rem_euclid(1.0);
                rad[h] = r;
                start[h] = cum[h] as f32;
                let block = ((r as f64) * (UPSAMPLE_TOTAL as f64)).rem_euclid(1.0);
                cum[h] = (cum[h] + block).rem_euclid(1.0);
            }
            let v_f = if voiced { 1.0f32 } else { 0.0f32 };
            let amp_noise = (v_f * NOISE_STD + (1.0 - v_f) * (SINE_AMP / 3.0)) * self.source_weight_norm;
            frame_params.push((voiced, rad, start, amp_noise));
        }

        let has_noise = if let Some(rng) = noise_gen {
            for (t, &(_, _, _, amp_noise)) in frame_params.iter().enumerate() {
                let dst = &mut out[t * UPSAMPLE_TOTAL..(t + 1) * UPSAMPLE_TOTAL];
                for v in dst.iter_mut() {
                    *v = amp_noise * rng();
                }
            }
            true
        } else {
            false
        };

        let source_bias = self.source_bias;
        let mut scaled_w = [0.0f32; HARMONICS];
        for h in 0..HARMONICS {
            scaled_w[h] = SINE_AMP * self.source_weight[h];
        }
        let params_ref = &frame_params;
        let work = total.saturating_mul(24);
        kernels
            .pool
            .chunks(&mut out, UPSAMPLE_TOTAL * 4, work, |chunk_idx, dst_chunk| {
                let t0 = chunk_idx * 4;
                let n_frames = dst_chunk.len() / UPSAMPLE_TOTAL;
                for local_t in 0..n_frames {
                    let (voiced, rad, start, _) = params_ref[t0 + local_t];
                    let dst = &mut dst_chunk[local_t * UPSAMPLE_TOTAL..(local_t + 1) * UPSAMPLE_TOTAL];
                    if voiced {
                        for step in 0..UPSAMPLE_TOTAL {
                            let s_f = (step + 1) as f32;
                            let mut merged = source_bias + if has_noise { dst[step] } else { 0.0 };
                            for h in 0..HARMONICS {
                                let cyc = (start[h] + s_f * rad[h]).rem_euclid(1.0);
                                merged += (cyc * two_pi).sin() * scaled_w[h];
                            }
                            dst[step] = merged.tanh();
                        }
                    } else if has_noise {
                        for v in dst.iter_mut() {
                            *v = (source_bias + *v).tanh();
                        }
                    } else {
                        dst.fill(source_bias.tanh());
                    }
                }
            });
        out
    }

    fn run(
        &self,
        pkg: &PrkPackage,
        kernels: &mut Kernels,
        mut x: Vec<f32>,
        mut t_len: usize,
        style: &[f32],
        source: &[f32],
        mut bd: Option<&mut HolosBreakdown>,
    ) -> Vec<f32> {
        let t_stft = now_opt(bd.is_some());
        let (harmonic, har_frames) = self.stft.transform_concat(kernels, source);
        if let Some(b) = bd.as_deref_mut() {
            b.stft_ms += elapsed_ms(t_stft);
        }
        let num_kernels = 3usize;

        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();
        for i in 0..self.ups.len() {
            let t_up = now_opt(bd.is_some());
            leaky_relu_in_place(&mut x, 0.1);
            let (mut up_x, mut up_t) = self.ups[i].run(pkg, kernels, &x, t_len);
            let c = self.ups[i].out_c;
            if i == self.ups.len() - 1 {
                // ReflectionPad1d((1, 0)): prepend frame 1 before frame 0
                let mut padded = Vec::with_capacity((up_t + 1) * c);
                padded.extend_from_slice(&up_x[c..2 * c]);
                padded.extend_from_slice(&up_x);
                up_x = padded;
                up_t += 1;
            }
            if let Some(b) = bd.as_deref_mut() {
                b.ups_ms += elapsed_ms(t_up);
            }

            let t_nc = now_opt(bd.is_some());
            let exc_t = self.noise_convs[i].out_len(har_frames);
            let mut exc = vec![0.0f32; exc_t * c];
            self.noise_convs[i].run(pkg, kernels, &harmonic, har_frames, &mut exc);
            if let Some(b) = bd.as_deref_mut() {
                b.noise_conv_ms += elapsed_ms(t_nc);
            }

            let min_t = up_t.min(exc_t);
            up_x.truncate(min_t * c);
            exc.truncate(min_t * c);

            let t_nr = now_opt(bd.is_some());
            self.noise_res[i].run_in_place(pkg, kernels, &mut exc, min_t, style, &mut buf_a, &mut buf_b);
            for (dst, &e) in up_x.iter_mut().zip(exc.iter()) {
                *dst += e;
            }
            if let Some(b) = bd.as_deref_mut() {
                b.noise_res_ms += elapsed_ms(t_nr);
            }

            let t_rb = now_opt(bd.is_some());
            let mut acc = vec![0.0f32; min_t * c];
            let mut branch = vec![0.0f32; min_t * c];
            for j in 0..num_kernels {
                branch.copy_from_slice(&up_x);
                self.resblocks[i * num_kernels + j].run_in_place(
                    pkg,
                    kernels,
                    &mut branch,
                    min_t,
                    style,
                    &mut buf_a,
                    &mut buf_b,
                );
                for (a, &b) in acc.iter_mut().zip(branch.iter()) {
                    *a += b;
                }
            }
            let inv_k = 1.0 / num_kernels as f32;
            for a in acc.iter_mut() {
                *a *= inv_k;
            }
            if let Some(b) = bd.as_deref_mut() {
                b.resblocks_ms += elapsed_ms(t_rb);
            }
            x = acc;
            t_len = min_t;
        }

        let t_post = now_opt(bd.is_some());
        leaky_relu_in_place(&mut x, 0.01);
        let mut post = vec![0.0f32; t_len * (N_FFT + 2)];
        self.conv_post.run(pkg, kernels, &x, t_len, &mut post);

        let mut mag = vec![0.0f32; t_len * BINS];
        let mut phase = vec![0.0f32; t_len * BINS];
        for t in 0..t_len {
            let src = &post[t * (N_FFT + 2)..(t + 1) * (N_FFT + 2)];
            let m = &mut mag[t * BINS..(t + 1) * BINS];
            let p = &mut phase[t * BINS..(t + 1) * BINS];
            for k in 0..BINS {
                m[k] = src[k].exp();
                p[k] = src[BINS + k].sin();
            }
        }
        let wav = self.stft.inverse(kernels, &mag, &phase, t_len);
        if let Some(b) = bd.as_deref_mut() {
            b.post_istft_ms += elapsed_ms(t_post);
        }
        wav
    }
}

pub(crate) struct Decoder {
    encode: AdainResBlk1d,
    decode: Vec<AdainResBlk1d>,
    f0_conv: Conv1dLayer,
    n_conv: Conv1dLayer,
    asr_res: Conv1dLayer,
    pub(crate) generator: Generator,
}

impl Decoder {
    pub(crate) fn load(pkg: &PrkPackage, prefix: &str) -> Result<Self> {
        let dim_in = 512;
        let style_dim = 128;
        let encode = AdainResBlk1d::load(pkg, &format!("{prefix}.encode"), dim_in + 2, 1024, style_dim, false)?;
        let decode = vec![
            AdainResBlk1d::load(pkg, &format!("{prefix}.decode.0"), 1090, 1024, style_dim, false)?,
            AdainResBlk1d::load(pkg, &format!("{prefix}.decode.1"), 1090, 1024, style_dim, false)?,
            AdainResBlk1d::load(pkg, &format!("{prefix}.decode.2"), 1090, 1024, style_dim, false)?,
            AdainResBlk1d::load(pkg, &format!("{prefix}.decode.3"), 1090, 512, style_dim, true)?,
        ];
        let f0_conv = Conv1dLayer::load(pkg, &format!("{prefix}.F0_conv"), 1, 1, 3, 2, 1, 1, true)?;
        let n_conv = Conv1dLayer::load(pkg, &format!("{prefix}.N_conv"), 1, 1, 3, 2, 1, 1, true)?;
        let asr_res = Conv1dLayer::load(pkg, &format!("{prefix}.asr_res"), dim_in, 64, 1, 1, 0, 1, true)?;
        let generator = Generator::load(pkg, &format!("{prefix}.generator"), style_dim)?;
        Ok(Self {
            encode,
            decode,
            f0_conv,
            n_conv,
            asr_res,
            generator,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &self,
        pkg: &PrkPackage,
        kernels: &mut Kernels,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        energy: &[f32],
        voice_style: &[f32],
        source: &[f32],
        mut bd: Option<&mut HolosBreakdown>,
    ) -> Vec<f32> {
        let t_feat = now_opt(bd.is_some());
        let f2 = f0.len();
        debug_assert_eq!(f2, n_frames * 2);
        let mut f0_d = vec![0.0f32; n_frames];
        let mut n_d = vec![0.0f32; n_frames];
        self.f0_conv.run(pkg, kernels, f0, f2, &mut f0_d);
        self.n_conv.run(pkg, kernels, energy, f2, &mut n_d);

        // concat([asr(512), f0_d(1), n_d(1)]) -> [F, 514]
        let mut enc_in = vec![0.0f32; n_frames * 514];
        for t in 0..n_frames {
            let dst = &mut enc_in[t * 514..(t + 1) * 514];
            dst[..512].copy_from_slice(&asr[t * 512..(t + 1) * 512]);
            dst[512] = f0_d[t];
            dst[513] = n_d[t];
        }
        let (mut x, mut t_cur) = self.encode.run(pkg, kernels, &enc_in, n_frames, voice_style);

        let mut asr_r = vec![0.0f32; n_frames * 64];
        self.asr_res.run(pkg, kernels, asr, n_frames, &mut asr_r);

        let mut cat = vec![0.0f32; n_frames * 1090];
        for blk in &self.decode {
            for t in 0..n_frames {
                let dst = &mut cat[t * 1090..(t + 1) * 1090];
                dst[..1024].copy_from_slice(&x[t * 1024..(t + 1) * 1024]);
                dst[1024..1088].copy_from_slice(&asr_r[t * 64..(t + 1) * 64]);
                dst[1088] = f0_d[t];
                dst[1089] = n_d[t];
            }
            let (next_x, next_t) = blk.run(pkg, kernels, &cat, n_frames, voice_style);
            x = next_x;
            t_cur = next_t;
        }
        if let Some(b) = bd.as_deref_mut() {
            b.dec_feat_ms += elapsed_ms(t_feat);
        }

        self.generator.run(pkg, kernels, x, t_cur, voice_style, source, bd)
    }
}
