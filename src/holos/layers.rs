//! HolosTTS front-end modules (channels-last `[T, C]`):
//! `TextEncoder`, `DurationPredictor`, `ProsodyPredictor`, `AdainResBlk1d`.
//! Exact mirror of `holos_mlx/src/holos_mlx/layers.py`.

use super::ops::{
    adaln_1d, apply_rope_interleaved, conv1d, conv1d_depthwise, layer_norm_in_place,
    leaky_relu_in_place, linear, linear_vec, sdpa, sigmoid, silu, softplus, WeightRef,
};
use crate::ops::dot::Kernels;
use crate::prk::PrkPackage;
use crate::Result;

pub(crate) struct LinearLayer {
    weight: WeightRef,
    bias: Option<Vec<f32>>,
}

impl LinearLayer {
    pub(crate) fn load(pkg: &PrkPackage, prefix: &str, in_c: usize, out_c: usize, has_bias: bool) -> Result<Self> {
        let weight = WeightRef::load(pkg, &format!("{prefix}.weight"), out_c, in_c)?;
        let bias = if has_bias {
            Some(pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.bias"))?)?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    pub(crate) fn run(&self, pkg: &PrkPackage, kernels: &mut Kernels, x: &[f32], t_len: usize, out: &mut [f32]) {
        linear(pkg, kernels, self.weight, self.bias.as_deref(), x, t_len, out);
    }

    pub(crate) fn run_vec(&self, pkg: &PrkPackage, kernels: &Kernels, x: &[f32], out: &mut [f32]) {
        linear_vec(pkg, kernels, self.weight, self.bias.as_deref(), x, out);
    }
}

pub(crate) struct Conv1dLayer {
    weight: WeightRef,
    bias: Option<Vec<f32>>,
    in_c: usize,
    pub(crate) out_c: usize,
    k: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
}

impl Conv1dLayer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load(
        pkg: &PrkPackage,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        k: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        has_bias: bool,
    ) -> Result<Self> {
        let weight = WeightRef::load(pkg, &format!("{prefix}.weight"), out_c, k * in_c)?;
        let bias = if has_bias {
            Some(pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.bias"))?)?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_c,
            out_c,
            k,
            stride,
            padding,
            dilation,
        })
    }

    pub(crate) fn out_len(&self, t_in: usize) -> usize {
        let eff_k = (self.k - 1) * self.dilation + 1;
        (t_in + 2 * self.padding - eff_k) / self.stride + 1
    }

    pub(crate) fn run(&self, pkg: &PrkPackage, kernels: &mut Kernels, x: &[f32], t_in: usize, out: &mut [f32]) {
        conv1d(
            pkg,
            kernels,
            self.weight,
            self.bias.as_deref(),
            x,
            t_in,
            self.in_c,
            self.k,
            self.stride,
            self.padding,
            self.dilation,
            out,
        );
    }
}

struct DepthwiseConv1d {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    in_c: usize,
    out_c: usize,
    k: usize,
    padding: usize,
}

impl DepthwiseConv1d {
    fn load(
        pkg: &PrkPackage,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        k: usize,
        padding: usize,
        has_bias: bool,
    ) -> Result<Self> {
        let w_id = pkg.tensor_id(&format!("{prefix}.weight"))?;
        let weight = pkg.read_f32_vec(w_id)?;
        let bias = if has_bias {
            Some(pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.bias"))?)?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_c,
            out_c,
            k,
            padding,
        })
    }

    fn run(&self, x: &[f32], t_in: usize, out: &mut [f32]) {
        conv1d_depthwise(
            &self.weight,
            self.bias.as_deref(),
            x,
            t_in,
            self.in_c,
            self.out_c,
            self.k,
            self.padding,
            out,
        );
    }
}

struct ConvNormBlock {
    conv: Conv1dLayer,
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

impl ConvNormBlock {
    fn load(pkg: &PrkPackage, prefix: &str, channels: usize, k: usize) -> Result<Self> {
        let conv = Conv1dLayer::load(
            pkg,
            &format!("{prefix}.conv"),
            channels,
            channels,
            k,
            1,
            (k - 1) / 2,
            1,
            true,
        )?;
        let gamma = pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.norm.gamma"))?)?;
        let beta = pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.norm.beta"))?)?;
        Ok(Self { conv, gamma, beta })
    }

    fn run(&self, pkg: &PrkPackage, kernels: &mut Kernels, x: &[f32], t_len: usize, out: &mut [f32]) {
        self.conv.run(pkg, kernels, x, t_len, out);
        layer_norm_in_place(out, self.conv.out_c, Some(&self.gamma), Some(&self.beta), 1e-5);
        leaky_relu_in_place(out, 0.2);
    }
}

struct MultiScaleConvPE {
    convs: Vec<DepthwiseConv1d>,
    /// Pre-softmaxed gate weights: `[n_scales][channels]`.
    weights: Vec<Vec<f32>>,
    channels: usize,
}

impl MultiScaleConvPE {
    fn load(pkg: &PrkPackage, prefix: &str, channels: usize) -> Result<Self> {
        let ks = [3usize, 7, 15, 31];
        let mut convs = Vec::with_capacity(ks.len());
        for (i, &k) in ks.iter().enumerate() {
            convs.push(DepthwiseConv1d::load(
                pkg,
                &format!("{prefix}.convs.{i}"),
                channels,
                channels,
                k,
                k / 2,
                true,
            )?);
        }
        let gate = pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.gate"))?)?;
        let n = ks.len();
        let mut weights = vec![vec![0.0f32; channels]; n];
        for c in 0..channels {
            let mut max_g = f32::NEG_INFINITY;
            for i in 0..n {
                max_g = max_g.max(gate[i * channels + c]);
            }
            let mut sum = 0.0f32;
            for i in 0..n {
                let e = (gate[i * channels + c] - max_g).exp();
                weights[i][c] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for i in 0..n {
                weights[i][c] *= inv;
            }
        }
        Ok(Self {
            convs,
            weights,
            channels,
        })
    }

    /// Computes `x = x + conv_pe(x)` in-place.
    fn add_in_place(&self, x: &mut [f32], t_len: usize) {
        let mut acc = vec![0.0f32; t_len * self.channels];
        let mut tmp = vec![0.0f32; t_len * self.channels];
        for (i, conv) in self.convs.iter().enumerate() {
            conv.run(x, t_len, &mut tmp);
            let w = &self.weights[i];
            for (dst_row, src_row) in acc.chunks_exact_mut(self.channels).zip(tmp.chunks_exact(self.channels)) {
                for c in 0..self.channels {
                    dst_row[c] += src_row[c] * w[c];
                }
            }
        }
        for (dst, &a) in x.iter_mut().zip(acc.iter()) {
            *dst += a;
        }
    }
}

struct EncoderLayer {
    d_model: usize,
    nhead: usize,
    head_dim: usize,
    dim_ff: usize,
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
    out_proj: LinearLayer,
    gate_proj: LinearLayer,
    up_proj: LinearLayer,
    down_proj: LinearLayer,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
}

impl EncoderLayer {
    fn load(pkg: &PrkPackage, prefix: &str, d_model: usize, nhead: usize, dim_ff: usize) -> Result<Self> {
        Ok(Self {
            d_model,
            nhead,
            head_dim: d_model / nhead,
            dim_ff,
            q_proj: LinearLayer::load(pkg, &format!("{prefix}.q_proj"), d_model, d_model, true)?,
            k_proj: LinearLayer::load(pkg, &format!("{prefix}.k_proj"), d_model, d_model, true)?,
            v_proj: LinearLayer::load(pkg, &format!("{prefix}.v_proj"), d_model, d_model, true)?,
            out_proj: LinearLayer::load(pkg, &format!("{prefix}.out_proj"), d_model, d_model, true)?,
            gate_proj: LinearLayer::load(pkg, &format!("{prefix}.gate_proj"), d_model, dim_ff, true)?,
            up_proj: LinearLayer::load(pkg, &format!("{prefix}.up_proj"), d_model, dim_ff, true)?,
            down_proj: LinearLayer::load(pkg, &format!("{prefix}.down_proj"), dim_ff, d_model, true)?,
            norm1_w: pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.norm1.weight"))?)?,
            norm1_b: pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.norm1.bias"))?)?,
            norm2_w: pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.norm2.weight"))?)?,
            norm2_b: pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.norm2.bias"))?)?,
        })
    }

    fn run_in_place(
        &self,
        pkg: &PrkPackage,
        kernels: &mut Kernels,
        x: &mut [f32],
        t_len: usize,
        rope_dims: usize,
    ) {
        let n = t_len * self.d_model;
        let mut q = vec![0.0f32; n];
        let mut k = vec![0.0f32; n];
        let mut v = vec![0.0f32; n];
        self.q_proj.run(pkg, kernels, x, t_len, &mut q);
        self.k_proj.run(pkg, kernels, x, t_len, &mut k);
        self.v_proj.run(pkg, kernels, x, t_len, &mut v);

        if rope_dims > 0 {
            apply_rope_interleaved(&mut q, t_len, self.nhead, self.head_dim, rope_dims);
            apply_rope_interleaved(&mut k, t_len, self.nhead, self.head_dim, rope_dims);
        }

        let mut ctx = vec![0.0f32; n];
        sdpa(kernels, &q, &k, &v, t_len, self.nhead, self.head_dim, &mut ctx);
        let mut proj = vec![0.0f32; n];
        self.out_proj.run(pkg, kernels, &ctx, t_len, &mut proj);
        for (dst, &p) in x.iter_mut().zip(proj.iter()) {
            *dst += p;
        }
        layer_norm_in_place(x, self.d_model, Some(&self.norm1_w), Some(&self.norm1_b), 1e-5);

        let ff_n = t_len * self.dim_ff;
        let mut gate = vec![0.0f32; ff_n];
        let mut up = vec![0.0f32; ff_n];
        self.gate_proj.run(pkg, kernels, x, t_len, &mut gate);
        self.up_proj.run(pkg, kernels, x, t_len, &mut up);
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            *g = silu(*g) * u;
        }
        self.down_proj.run(pkg, kernels, &gate, t_len, &mut proj);
        for (dst, &p) in x.iter_mut().zip(proj.iter()) {
            *dst += p;
        }
        layer_norm_in_place(x, self.d_model, Some(&self.norm2_w), Some(&self.norm2_b), 1e-5);
    }
}

pub(crate) struct TextEncoder {
    embedding: Vec<f32>,
    n_symbols: usize,
    channels: usize,
    cnn: Vec<ConvNormBlock>,
    conv_pe: Option<MultiScaleConvPE>,
    layers: Vec<EncoderLayer>,
    rope_dims: usize,
}

impl TextEncoder {
    pub(crate) fn load(
        pkg: &PrkPackage,
        prefix: &str,
        n_symbols: usize,
        n_layers: usize,
        has_conv_pe: bool,
    ) -> Result<Self> {
        let channels = 512;
        let nhead = 4;
        let dim_ff = (channels * 8) / 3; // 1365
        let embedding = pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.embedding.weight"))?)?;
        let mut cnn = Vec::with_capacity(3);
        for i in 0..3 {
            cnn.push(ConvNormBlock::load(pkg, &format!("{prefix}.cnn.{i}"), channels, 5)?);
        }
        let conv_pe = if has_conv_pe {
            Some(MultiScaleConvPE::load(pkg, &format!("{prefix}.conv_pe"), channels)?)
        } else {
            None
        };
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            layers.push(EncoderLayer::load(
                pkg,
                &format!("{prefix}.layers.{i}"),
                channels,
                nhead,
                dim_ff,
            )?);
        }
        Ok(Self {
            embedding,
            n_symbols,
            channels,
            cnn,
            conv_pe,
            layers,
            rope_dims: channels / nhead / 2, // 64
        })
    }

    pub(crate) fn run(&self, pkg: &PrkPackage, kernels: &mut Kernels, tokens: &[usize]) -> Vec<f32> {
        let t_len = tokens.len();
        let mut x = vec![0.0f32; t_len * self.channels];
        for (t, &tok) in tokens.iter().enumerate() {
            let idx = tok.min(self.n_symbols - 1);
            x[t * self.channels..(t + 1) * self.channels]
                .copy_from_slice(&self.embedding[idx * self.channels..(idx + 1) * self.channels]);
        }
        let mut tmp = vec![0.0f32; t_len * self.channels];
        for block in &self.cnn {
            block.run(pkg, kernels, &x, t_len, &mut tmp);
            std::mem::swap(&mut x, &mut tmp);
        }
        if let Some(pe) = &self.conv_pe {
            pe.add_in_place(&mut x, t_len);
        }
        for layer in &self.layers {
            layer.run_in_place(pkg, kernels, &mut x, t_len, self.rope_dims);
        }
        x
    }
}

struct FiLM {
    gamma: LinearLayer,
    beta: LinearLayer,
    weight_blend: f32,
    channels: usize,
}

impl FiLM {
    fn load(pkg: &PrkPackage, prefix: &str, channels: usize, style_dim: usize) -> Result<Self> {
        let gamma = LinearLayer::load(pkg, &format!("{prefix}.gamma"), style_dim, channels, true)?;
        let beta = LinearLayer::load(pkg, &format!("{prefix}.beta"), style_dim, channels, true)?;
        let sw = pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.style_weight"))?)?;
        Ok(Self {
            gamma,
            beta,
            weight_blend: sigmoid(sw[0]),
            channels,
        })
    }

    fn apply_in_place(&self, pkg: &PrkPackage, kernels: &Kernels, x: &mut [f32], style: &[f32]) {
        let mut g = vec![0.0f32; self.channels];
        let mut b = vec![0.0f32; self.channels];
        self.gamma.run_vec(pkg, kernels, style, &mut g);
        self.beta.run_vec(pkg, kernels, style, &mut b);
        let w = self.weight_blend;
        let one_minus_w = 1.0 - w;
        for row in x.chunks_exact_mut(self.channels) {
            for c in 0..self.channels {
                let modulated = g[c] * row[c] + b[c];
                row[c] = one_minus_w * row[c] + w * modulated;
            }
        }
    }
}

pub(crate) struct DurationPredictor {
    film: FiLM,
    conv_pe: MultiScaleConvPE,
    layers: Vec<EncoderLayer>,
    films: Vec<FiLM>,
    ordinal_score: LinearLayer,
    thresholds: Vec<f32>,
}

impl DurationPredictor {
    pub(crate) fn load(pkg: &PrkPackage, prefix: &str) -> Result<Self> {
        let channels = 512;
        let style_dim = 128;
        let n_layers = 6;
        let film = FiLM::load(pkg, &format!("{prefix}.film"), channels, style_dim)?;
        let conv_pe = MultiScaleConvPE::load(pkg, &format!("{prefix}.conv_pe"), channels)?;
        let mut layers = Vec::with_capacity(n_layers);
        let mut films = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            layers.push(EncoderLayer::load(
                pkg,
                &format!("{prefix}.layers.{i}"),
                channels,
                8,
                channels * 4,
            )?);
            films.push(FiLM::load(
                pkg,
                &format!("{prefix}.films.{i}"),
                channels,
                style_dim,
            )?);
        }
        let ordinal_score = LinearLayer::load(pkg, &format!("{prefix}.ordinal_score"), channels, 1, true)?;
        let gaps = pkg.read_f32_vec(pkg.tensor_id(&format!("{prefix}.ordinal_threshold_gaps"))?)?;
        let mut thresholds = Vec::with_capacity(gaps.len() + 1);
        thresholds.push(0.0);
        let mut acc = 0.0f32;
        for &g in &gaps {
            acc += softplus(g) + 1e-4;
            thresholds.push(acc);
        }
        Ok(Self {
            film,
            conv_pe,
            layers,
            films,
            ordinal_score,
            thresholds,
        })
    }

    pub(crate) fn run(
        &self,
        pkg: &PrkPackage,
        kernels: &mut Kernels,
        prosodic: &[f32],
        t_len: usize,
        style: &[f32],
    ) -> Vec<f32> {
        let mut x = prosodic.to_vec();
        self.film.apply_in_place(pkg, kernels, &mut x, style);
        self.conv_pe.add_in_place(&mut x, t_len);
        for (layer, film) in self.layers.iter().zip(self.films.iter()) {
            film.apply_in_place(pkg, kernels, &mut x, style);
            layer.run_in_place(pkg, kernels, &mut x, t_len, 0);
        }
        let mut scores = vec![0.0f32; t_len];
        self.ordinal_score.run(pkg, kernels, &x, t_len, &mut scores);
        let mut expected = vec![0.0f32; t_len];
        for (dst, &s) in expected.iter_mut().zip(scores.iter()) {
            let mut sum = 0.0f32;
            for &th in &self.thresholds {
                sum += sigmoid(s - th);
            }
            *dst = sum;
        }
        expected
    }
}

pub(crate) struct AdaLN1d {
    fc: LinearLayer,
    channels: usize,
}

impl AdaLN1d {
    pub(crate) fn load(pkg: &PrkPackage, prefix: &str, style_dim: usize, channels: usize) -> Result<Self> {
        let fc = LinearLayer::load(pkg, &format!("{prefix}.fc"), style_dim, channels * 2, true)?;
        Ok(Self { fc, channels })
    }

    pub(crate) fn run(&self, pkg: &PrkPackage, kernels: &Kernels, x: &[f32], style: &[f32], out: &mut [f32]) {
        let mut gb = vec![0.0f32; self.channels * 2];
        self.fc.run_vec(pkg, kernels, style, &mut gb);
        let (gamma, beta) = gb.split_at(self.channels);
        adaln_1d(x, self.channels, gamma, beta, out);
    }
}

pub(crate) struct AdainResBlk1d {
    pub(crate) dim_in: usize,
    pub(crate) dim_out: usize,
    pub(crate) upsample: bool,
    conv1: Conv1dLayer,
    conv2: Conv1dLayer,
    norm1: AdaLN1d,
    norm2: AdaLN1d,
    conv1x1: Option<Conv1dLayer>,
    pool: Option<DepthwiseConv1d>,
}

impl AdainResBlk1d {
    pub(crate) fn load(
        pkg: &PrkPackage,
        prefix: &str,
        dim_in: usize,
        dim_out: usize,
        style_dim: usize,
        upsample: bool,
    ) -> Result<Self> {
        let conv1 = Conv1dLayer::load(pkg, &format!("{prefix}.conv1"), dim_in, dim_out, 3, 1, 1, 1, true)?;
        let conv2 = Conv1dLayer::load(pkg, &format!("{prefix}.conv2"), dim_out, dim_out, 3, 1, 1, 1, true)?;
        let norm1 = AdaLN1d::load(pkg, &format!("{prefix}.norm1"), style_dim, dim_in)?;
        let norm2 = AdaLN1d::load(pkg, &format!("{prefix}.norm2"), style_dim, dim_out)?;
        let conv1x1 = if dim_in != dim_out {
            Some(Conv1dLayer::load(
                pkg,
                &format!("{prefix}.conv1x1"),
                dim_in,
                dim_out,
                1,
                1,
                0,
                1,
                false,
            )?)
        } else {
            None
        };
        let pool = if upsample {
            Some(DepthwiseConv1d::load(
                pkg,
                &format!("{prefix}.pool"),
                dim_in,
                dim_in * 2,
                3,
                1,
                true,
            )?)
        } else {
            None
        };
        Ok(Self {
            dim_in,
            dim_out,
            upsample,
            conv1,
            conv2,
            norm1,
            norm2,
            conv1x1,
            pool,
        })
    }

    pub(crate) fn run(
        &self,
        pkg: &PrkPackage,
        kernels: &mut Kernels,
        x: &[f32],
        t_in: usize,
        style: &[f32],
    ) -> (Vec<f32>, usize) {
        let mut r = vec![0.0f32; t_in * self.dim_in];
        self.norm1.run(pkg, kernels, x, style, &mut r);
        leaky_relu_in_place(&mut r, 0.2);

        let t_out = if self.upsample { t_in * 2 } else { t_in };
        let r_up = if let Some(pool) = &self.pool {
            let mut pooled = vec![0.0f32; t_in * self.dim_in * 2];
            pool.run(&r, t_in, &mut pooled);
            // PixelShuffle1D(factor=2): [t, c * 2 + j] -> [2*t + j, c]
            let mut shuffled = vec![0.0f32; t_out * self.dim_in];
            for t in 0..t_in {
                let src = &pooled[t * self.dim_in * 2..(t + 1) * self.dim_in * 2];
                let d0 = &mut shuffled[(2 * t) * self.dim_in..(2 * t + 1) * self.dim_in];
                for c in 0..self.dim_in {
                    d0[c] = src[2 * c];
                }
                let d1 = &mut shuffled[(2 * t + 1) * self.dim_in..(2 * t + 2) * self.dim_in];
                for c in 0..self.dim_in {
                    d1[c] = src[2 * c + 1];
                }
            }
            shuffled
        } else {
            r
        };

        let mut h1 = vec![0.0f32; t_out * self.dim_out];
        self.conv1.run(pkg, kernels, &r_up, t_out, &mut h1);
        let mut h2 = vec![0.0f32; t_out * self.dim_out];
        self.norm2.run(pkg, kernels, &h1, style, &mut h2);
        leaky_relu_in_place(&mut h2, 0.2);
        self.conv2.run(pkg, kernels, &h2, t_out, &mut h1);

        // Shortcut: repeat_time_2x(x) if upsample, then optional conv1x1
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        if let Some(c1x1) = &self.conv1x1 {
            let mut sc = vec![0.0f32; t_out * self.dim_out];
            if self.upsample {
                // Compute conv1x1 at t_in then repeat 2x (identical and 2x faster!)
                let mut sc_half = vec![0.0f32; t_in * self.dim_out];
                c1x1.run(pkg, kernels, x, t_in, &mut sc_half);
                for t in 0..t_in {
                    let s = &sc_half[t * self.dim_out..(t + 1) * self.dim_out];
                    sc[(2 * t) * self.dim_out..(2 * t + 1) * self.dim_out].copy_from_slice(s);
                    sc[(2 * t + 1) * self.dim_out..(2 * t + 2) * self.dim_out].copy_from_slice(s);
                }
            } else {
                c1x1.run(pkg, kernels, x, t_in, &mut sc);
            }
            for (dst, &s) in h1.iter_mut().zip(sc.iter()) {
                *dst = (*dst + s) * inv_sqrt2;
            }
        } else if self.upsample {
            for t in 0..t_in {
                let s = &x[t * self.dim_in..(t + 1) * self.dim_in];
                for j in 0..2 {
                    let d = &mut h1[(2 * t + j) * self.dim_out..(2 * t + j + 1) * self.dim_out];
                    for c in 0..self.dim_out {
                        d[c] = (d[c] + s[c]) * inv_sqrt2;
                    }
                }
            }
        } else {
            for (dst, &s) in h1.iter_mut().zip(x.iter()) {
                *dst = (*dst + s) * inv_sqrt2;
            }
        }

        (h1, t_out)
    }
}

pub(crate) struct ProsodyPredictor {
    input_proj: LinearLayer,
    film: FiLM,
    conv_pe: MultiScaleConvPE,
    layers: Vec<EncoderLayer>,
    rope_dims: usize,
    f0_blocks: Vec<AdainResBlk1d>,
    n_blocks: Vec<AdainResBlk1d>,
    f0_proj: Conv1dLayer,
    n_proj: Conv1dLayer,
}

impl ProsodyPredictor {
    pub(crate) fn load(pkg: &PrkPackage, prefix: &str) -> Result<Self> {
        let channels = 512;
        let half = 256;
        let style_dim = 128;
        let nhead = 4;
        let dim_ff = (channels * 8) / 3; // 1365
        let input_proj = LinearLayer::load(pkg, &format!("{prefix}.input_proj"), channels, channels, true)?;
        let film = FiLM::load(pkg, &format!("{prefix}.film"), channels, style_dim)?;
        let conv_pe = MultiScaleConvPE::load(pkg, &format!("{prefix}.conv_pe"), channels)?;
        let mut layers = Vec::with_capacity(3);
        for i in 0..3 {
            layers.push(EncoderLayer::load(
                pkg,
                &format!("{prefix}.layers.{i}"),
                channels,
                nhead,
                dim_ff,
            )?);
        }
        let f0_blocks = vec![
            AdainResBlk1d::load(pkg, &format!("{prefix}.F0.0"), channels, channels, style_dim, false)?,
            AdainResBlk1d::load(pkg, &format!("{prefix}.F0.1"), channels, half, style_dim, true)?,
            AdainResBlk1d::load(pkg, &format!("{prefix}.F0.2"), half, half, style_dim, false)?,
        ];
        let n_blocks = vec![
            AdainResBlk1d::load(pkg, &format!("{prefix}.N.0"), channels, channels, style_dim, false)?,
            AdainResBlk1d::load(pkg, &format!("{prefix}.N.1"), channels, half, style_dim, true)?,
            AdainResBlk1d::load(pkg, &format!("{prefix}.N.2"), half, half, style_dim, false)?,
        ];
        let f0_proj = Conv1dLayer::load(pkg, &format!("{prefix}.F0_proj"), half, 1, 1, 1, 0, 1, true)?;
        let n_proj = Conv1dLayer::load(pkg, &format!("{prefix}.N_proj"), half, 1, 1, 1, 0, 1, true)?;
        Ok(Self {
            input_proj,
            film,
            conv_pe,
            layers,
            rope_dims: channels / nhead, // 128 (full head)
            f0_blocks,
            n_blocks,
            f0_proj,
            n_proj,
        })
    }

    pub(crate) fn run(
        &self,
        pkg: &PrkPackage,
        kernels: &mut Kernels,
        aligned_prosodic: &[f32],
        n_frames: usize,
        style: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let mut x = vec![0.0f32; n_frames * 512];
        self.input_proj.run(pkg, kernels, aligned_prosodic, n_frames, &mut x);
        self.film.apply_in_place(pkg, kernels, &mut x, style);
        self.conv_pe.add_in_place(&mut x, n_frames);
        for layer in &self.layers {
            layer.run_in_place(pkg, kernels, &mut x, n_frames, self.rope_dims);
        }

        let mut f0_h = x.clone();
        let mut f0_t = n_frames;
        for blk in &self.f0_blocks {
            let (next, nt) = blk.run(pkg, kernels, &f0_h, f0_t, style);
            f0_h = next;
            f0_t = nt;
        }
        let mut f0 = vec![0.0f32; f0_t];
        self.f0_proj.run(pkg, kernels, &f0_h, f0_t, &mut f0);

        let mut n_h = x;
        let mut n_t = n_frames;
        for blk in &self.n_blocks {
            let (next, nt) = blk.run(pkg, kernels, &n_h, n_t, style);
            n_h = next;
            n_t = nt;
        }
        let mut energy = vec![0.0f32; n_t];
        self.n_proj.run(pkg, kernels, &n_h, n_t, &mut energy);

        (f0, energy)
    }
}
