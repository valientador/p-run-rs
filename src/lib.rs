//! P-Run — lightweight, dependency-free neural inference in Rust and WebAssembly.
//! Ships with PRK v1 runtimes for Supertonic 3 and HolosTTS.

#![cfg_attr(
    all(target_arch = "wasm32", target_feature = "atomics"),
    feature(stdarch_wasm_atomic_wait)
)]

#[cfg(not(any(feature = "supertonic", feature = "holos")))]
compile_error!("p-run requires at least one architecture feature: 'supertonic' or 'holos'");

#[cfg(feature = "c-api")]
mod c_api;
mod format;
#[cfg(feature = "holos")]
pub mod holos;
mod ops;
mod prk;
#[cfg(feature = "profiling")]
pub mod profiling;
#[cfg(feature = "supertonic")]
mod text;
pub mod wav;

#[cfg(feature = "supertonic")]
use format::Package;
#[cfg(feature = "supertonic")]
use ops::{Runtime, Tensor};
use ops::RuntimeState;
use std::collections::VecDeque;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug)]
pub struct Error(String);

impl Error {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(value: std::io::Error) -> Self {
        Self(value.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Synthesis parameters. A fixed seed makes runs suitable for comparison.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub steps: u32,
    pub speed: f32,
    pub seed: u64,
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            steps: 8,
            speed: 1.05,
            seed: 42,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get().min(6)),
        }
    }
}

/// Mono floating-point PCM.
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

#[derive(Clone)]
enum ModelInner {
    #[cfg(feature = "supertonic")]
    Supertonic(Arc<Package>),
    #[cfg(feature = "holos")]
    Holos(Arc<holos::HolosModel>),
}

/// A loaded TTS model in PRK v1 (`.prk`) format.
pub struct Model {
    inner: ModelInner,
}

/// Reuses the worker pool, graph state and audio buffer between requests.
pub struct Session {
    pub(crate) model: Model,
    state: RuntimeState,
    audio: Audio,
    threads: usize,
    #[cfg(feature = "c-api")]
    pub(crate) streaming: bool,
}

/// Control decision returned by a streaming chunk callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamControl {
    Continue,
    Stop,
}

/// One synthesized streaming audio chunk borrowed from the session until the next pull.
pub struct StreamChunk<'a> {
    pub samples: &'a [f32],
    pub sample_rate: u32,
    pub index: usize,
    pub is_last: bool,
    pub pause_ms: u32,
    pub text: &'a str,
}

/// Pull-based streaming synthesis handle borrowing a persistent [`Session`].
pub struct AudioStream<'a> {
    session: &'a mut Session,
    core: StreamCore,
}

struct QueuePiece {
    text: String,
    pause_ms: u32,
}

pub(crate) struct StreamCore {
    pieces: VecDeque<QueuePiece>,
    current_text: String,
    next_index: usize,
    rng: Noise,
    options: Options,
    voice_index: usize,
    #[allow(dead_code)]
    language: String,
    finished: bool,
    cancelled: bool,
    #[allow(dead_code)]
    single_chunk: bool,
    #[cfg(feature = "holos")]
    holos_active: Option<HolosStreamState>,
}

#[cfg(feature = "holos")]
struct HolosStreamState {
    encoded: holos::HolosEncoded,
    source: Vec<f32>,
    next_frame: usize,
    chunk_frames: usize,
    skip_samples: usize,
    fade_samples: usize,
    faded: usize,
    piece_pause_ms: u32,
}

/// Computation used by a synthesis session. All modes use the same PRK weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    #[default]
    Float,
    /// Quantizes activations in the denoiser's Q4 pointwise convolutions.
    /// Output is approximate relative to the floating-point backend.
    IntegerExperimental,
    /// Uses symmetric group-32 quantization on the WASM SIMD kernels.
    IntegerSymmetricExperimental,
}

type Trace<'a> = dyn FnMut(usize, &str, &[f32]) -> Result<()> + 'a;

impl Model {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(std::fs::read(path)?)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        match prk::PrkPackage::peek_arch(&bytes)? {
            prk::ARCH_HOLOS_V1 => {
                #[cfg(feature = "holos")]
                {
                    let pkg = prk::PrkPackage::read(bytes)?;
                    let holos = holos::HolosModel::from_prk(pkg)?;
                    Ok(Self {
                        inner: ModelInner::Holos(Arc::new(holos)),
                    })
                }
                #[cfg(not(feature = "holos"))]
                Err(Error::new(
                    "HolosTTS PRK model requires a build with the 'holos' Cargo feature enabled",
                ))
            }
            prk::ARCH_SUPERTONIC_V3 => {
                #[cfg(feature = "supertonic")]
                {
                    let pkg = prk::PrkPackage::read(bytes)?;
                    let supertonic = Package::from_prk(pkg)?;
                    Ok(Self {
                        inner: ModelInner::Supertonic(Arc::new(supertonic)),
                    })
                }
                #[cfg(not(feature = "supertonic"))]
                Err(Error::new(
                    "Supertonic 3 PRK model requires a build with the 'supertonic' Cargo feature enabled",
                ))
            }
            other => Err(Error::new(format!("unsupported PRK arch_id {other}"))),
        }
    }

    /// Model architecture identifier (`"supertonic-3"` or `"holos-v1"`).
    pub fn architecture(&self) -> &'static str {
        match &self.inner {
            #[cfg(feature = "supertonic")]
            ModelInner::Supertonic(_) => "supertonic-3",
            #[cfg(feature = "holos")]
            ModelInner::Holos(_) => "holos-v1",
        }
    }

    /// Raw author metadata bytes from the PRK container (e.g. `b"314rock"`), if present.
    pub fn author(&self) -> Option<&[u8]> {
        match &self.inner {
            #[cfg(feature = "supertonic")]
            ModelInner::Supertonic(pkg) => pkg.author.as_deref(),
            #[cfg(feature = "holos")]
            ModelInner::Holos(m) => m.pkg.author.as_deref(),
        }
    }

    pub fn sample_rate(&self) -> u32 {
        match &self.inner {
            #[cfg(feature = "supertonic")]
            ModelInner::Supertonic(pkg) => pkg.sample_rate,
            #[cfg(feature = "holos")]
            ModelInner::Holos(m) => m.sample_rate(),
        }
    }

    pub fn voices(&self) -> impl Iterator<Item = &str> {
        let list: Vec<&str> = match &self.inner {
            #[cfg(feature = "supertonic")]
            ModelInner::Supertonic(pkg) => pkg.voices.iter().map(|v| v.name.as_str()).collect(),
            #[cfg(feature = "holos")]
            ModelInner::Holos(m) => m.voices().collect(),
        };
        list.into_iter()
    }

    /// Reports whether this model contains Q4/Q8 weights accelerated by integer kernels.
    pub fn supports_w4a8(&self) -> bool {
        match &self.inner {
            #[cfg(feature = "holos")]
            ModelInner::Holos(holos) => holos.supports_integer(),
            #[cfg(feature = "supertonic")]
            ModelInner::Supertonic(package) => {
                let graph = &package.graphs[2];
                let mut slot_blob = vec![None; graph.uses.len()];
                for &(slot, blob) in &graph.bindings {
                    if let Some(entry) = slot_blob.get_mut(slot) {
                        *entry = Some(blob);
                    }
                }
                graph.nodes.iter().any(|node| {
                    node.op == format::Op::Conv
                        && (node.name.ends_with("/pwconv1/Conv") || node.name.ends_with("/pwconv2/Conv"))
                        && node
                            .inputs
                            .get(1)
                            .and_then(|&slot| slot_blob.get(slot).copied().flatten())
                            .is_some_and(|blob| package.blobs[blob].kind == format::Kind::Q4)
                })
            }
        }
    }

    /// Deterministic HolosTTS inspection helper for Gate 1/2/3 parity and ablation benchmarks.
    #[cfg(feature = "holos")]
    #[doc(hidden)]
    pub fn holos_inspect(
        &self,
        text: &str,
        voice: &str,
        speed: f32,
        threads: usize,
        chunk_frames: usize,
    ) -> Result<(holos::HolosEncoded, Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.holos_inspect_backend(text, voice, speed, threads, chunk_frames, Backend::Float, false)
    }

    /// Deterministic HolosTTS inspection helper with explicit backend selection.
    #[cfg(feature = "holos")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn holos_inspect_backend(
        &self,
        text: &str,
        voice: &str,
        speed: f32,
        threads: usize,
        chunk_frames: usize,
        backend: Backend,
        encode_integer: bool,
    ) -> Result<(holos::HolosEncoded, Vec<f32>, Vec<f32>, Vec<f32>)> {
        #[allow(irrefutable_let_patterns)]
        let ModelInner::Holos(model) = &self.inner else {
            return Err(Error::new("holos_inspect requires a HolosTTS PRK model"));
        };
        let voice_index = model.voice_index(voice)?;
        let use_int = backend != Backend::Float;
        let mut state = RuntimeState::persistent(threads, backend);
        let kernels = state.kernels_mut();
        kernels.holos_integer = use_int && encode_integer;
        let encoded = model.encode(kernels, text, voice_index, speed)?;
        let source_det = model.compute_source(kernels, &encoded, None);
        kernels.holos_integer = use_int;
        let wav_full = model.decode_whole(kernels, &encoded, &source_det)?;
        let wav_stream = if chunk_frames > 0 {
            model.decode_stream_all(kernels, &encoded, &source_det, chunk_frames, false)?
        } else {
            Vec::new()
        };
        kernels.holos_integer = false;
        Ok((encoded, source_det, wav_full, wav_stream))
    }

    /// Stage-by-stage timing breakdown for HolosTTS optimization and benchmarking.
    #[cfg(all(feature = "holos", not(target_family = "wasm")))]
    #[doc(hidden)]
    pub fn holos_breakdown(
        &self,
        text: &str,
        voice: &str,
        speed: f32,
        threads: usize,
        backend: Backend,
        encode_integer: bool,
    ) -> Result<(Vec<f32>, holos::HolosBreakdown)> {
        #[allow(irrefutable_let_patterns)]
        let ModelInner::Holos(model) = &self.inner else {
            return Err(Error::new("holos_breakdown requires a HolosTTS PRK model"));
        };
        let voice_index = model.voice_index(voice)?;
        let use_int = backend != Backend::Float;
        let mut state = RuntimeState::persistent(threads, backend);
        let kernels = state.kernels_mut();
        let mut bd = holos::HolosBreakdown::default();
        let t_all = std::time::Instant::now();
        kernels.holos_integer = use_int && encode_integer;
        let t0 = std::time::Instant::now();
        let encoded = model.encode_with_breakdown(kernels, text, voice_index, speed, Some(&mut bd))?;
        bd.encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = std::time::Instant::now();
        let source_det = model.compute_source(kernels, &encoded, None);
        bd.source_ms = t1.elapsed().as_secs_f64() * 1000.0;
        kernels.holos_integer = use_int;
        let wav = model.decode_window_with_breakdown(
            kernels,
            &encoded,
            &source_det,
            0,
            encoded.frame_count,
            0,
            encoded.frame_count,
            Some(&mut bd),
        )?;
        kernels.holos_integer = false;
        bd.total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        Ok((wav, bd))
    }

    /// Streaming window benchmark helper returning `(ttfa_ms, total_ms, wav_stream, wav_whole)`
    /// using an explicit `chunk_frames` window on a persistent session pool.
    #[cfg(all(feature = "holos", not(target_family = "wasm")))]
    #[doc(hidden)]
    pub fn holos_bench_stream_window(
        &self,
        text: &str,
        voice: &str,
        speed: f32,
        threads: usize,
        backend: Backend,
        chunk_frames: usize,
    ) -> Result<(f64, f64, Vec<f32>, Vec<f32>)> {
        #[allow(irrefutable_let_patterns)]
        let ModelInner::Holos(model) = &self.inner else {
            return Err(Error::new("holos_bench_stream_window requires HolosTTS"));
        };
        let voice_index = model.voice_index(voice)?;
        let use_int = backend != Backend::Float;
        let mut state = RuntimeState::persistent(threads, backend);
        let kernels = state.kernels_mut();
        // Whole reference (deterministic zero-noise for exact Stream vs Whole SNR!)
        kernels.holos_integer = false;
        let enc_ref = model.encode(kernels, text, voice_index, speed)?;
        let src_ref = model.compute_source(kernels, &enc_ref, None);
        kernels.holos_integer = use_int;
        let wav_whole = model.decode_whole(kernels, &enc_ref, &src_ref)?;

        // Timed streaming run (warmed pool!)
        let t_start = std::time::Instant::now();
        kernels.holos_integer = false;
        let enc = model.encode(kernels, text, voice_index, speed)?;
        let src = model.compute_source(kernels, &enc, None);
        kernels.holos_integer = use_int;
        let total = enc.frame_count;
        let mut wav_stream = Vec::with_capacity(total * holos::SAMPLES_PER_FRAME);
        let mut ttfa_ms = 0.0f64;
        let mut start = 0usize;
        while start < total {
            let end = (start + chunk_frames).min(total);
            let ws = start.saturating_sub(holos::CONTEXT_FRAMES);
            let we = (end + holos::CONTEXT_FRAMES).min(total);
            let chunk = model.decode_window(kernels, &enc, &src, start, end, ws, we)?;
            if start == 0 {
                ttfa_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            }
            wav_stream.extend_from_slice(&chunk);
            start = end;
        }
        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        kernels.holos_integer = false;
        Ok((ttfa_ms, total_ms, wav_stream, wav_whole))
    }

    /// Create an independent session sharing the model weights. The thread count
    /// is fixed for the session's lifetime.
    pub fn session(&self, threads: usize) -> Result<Session> {
        self.session_with_backend(threads, Backend::Float)
    }

    /// Create a session with an explicit backend. Integer execution requires
    /// AVX2, FMA and F16C on x86-64, NEON on ARM64, or SIMD128 on WASM.
    pub fn session_with_backend(&self, threads: usize, backend: Backend) -> Result<Session> {
        if !(1..=64).contains(&threads) {
            return Err(Error::new("expected 1–64 threads"));
        }
        if backend != Backend::Float && !RuntimeState::supports_integer() {
            return Err(Error::new(
                "integer backend requires supported SIMD instructions",
            ));
        }
        if backend == Backend::IntegerSymmetricExperimental
            && !cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
        {
            return Err(Error::new(
                "symmetric integer backend requires WASM SIMD128",
            ));
        }
        Ok(Session {
            model: Self {
                inner: self.inner.clone(),
            },
            state: RuntimeState::persistent(threads, backend),
            audio: Audio {
                samples: Vec::new(),
                sample_rate: self.sample_rate(),
            },
            threads,
            #[cfg(feature = "c-api")]
            streaming: false,
        })
    }

    pub fn synthesize(
        &self,
        text: &str,
        language: &str,
        voice: &str,
        options: Options,
    ) -> Result<Audio> {
        self.synthesize_once(
            text,
            language,
            voice,
            options,
            None,
            #[cfg(all(feature = "profiling", feature = "supertonic"))]
            None,
        )
    }

    /// Report each chunk's intermediate f32 tensors for numerical verification.
    pub fn synthesize_with_trace(
        &self,
        text: &str,
        language: &str,
        voice: &str,
        options: Options,
        mut report: impl FnMut(usize, &str, &[f32]) -> Result<()>,
    ) -> Result<Audio> {
        self.synthesize_once(
            text,
            language,
            voice,
            options,
            Some(&mut report),
            #[cfg(all(feature = "profiling", feature = "supertonic"))]
            None,
        )
    }

    /// Measure model loading with [`profiling::CountingAllocator`] installed.
    #[cfg(feature = "profiling")]
    pub fn load_profiled(path: impl AsRef<Path>) -> Result<(Self, profiling::Metrics)> {
        let _session = profiling::Session::begin()?;
        let mut metrics = profiling::Metrics::default();
        let model = {
            let _span = metrics.measure(profiling::Level::Phase);
            Self::load(path)?
        };
        Ok((model, metrics))
    }

    /// Measure synthesis and the executed nodes of all four graphs.
    #[cfg(all(feature = "profiling", feature = "supertonic"))]
    pub fn synthesize_profiled(
        &self,
        text: &str,
        language: &str,
        voice: &str,
        options: Options,
    ) -> Result<(Audio, profiling::Profile<'_>)> {
        #[allow(irrefutable_let_patterns)]
        let ModelInner::Supertonic(package) = &self.inner else {
            return Err(Error::new(
                "graph profiling is currently only supported for Supertonic 3 models",
            ));
        };
        let _session = profiling::Session::begin()?;
        let mut profile = profiling::Profile::new(package);
        let audio = {
            let _span = profile.total.measure(profiling::Level::Phase);
            self.synthesize_once(
                text,
                language,
                voice,
                options,
                None,
                Some(&mut profile.graphs),
            )?
        };
        Ok((audio, profile))
    }

    fn synthesize_once(
        &self,
        text: &str,
        language: &str,
        voice: &str,
        options: Options,
        report: Option<&mut Trace<'_>>,
        #[cfg(all(feature = "profiling", feature = "supertonic"))] profile: Option<
            &mut [profiling::GraphProfile; 4],
        >,
    ) -> Result<Audio> {
        options.validate()?;
        let mut state = RuntimeState::new(options.threads);
        let mut samples = Vec::new();
        self.synthesize_impl(
            text,
            language,
            voice,
            options,
            &mut state,
            &mut samples,
            report,
            #[cfg(all(feature = "profiling", feature = "supertonic"))]
            profile,
        )?;
        Ok(Audio {
            samples,
            sample_rate: self.sample_rate(),
        })
    }

    #[cfg(feature = "supertonic")]
    fn synthesize_chunk_into(
        model: &Package,
        chunk: &str,
        language: &str,
        voice_index: usize,
        options: Options,
        rng: &mut Noise,
        runtime: &mut Runtime<'_>,
        chunk_index: usize,
        mut report: Option<&mut Trace<'_>>,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let voice = &model.voices[voice_index];
        let ttl = Tensor::blob(model, voice.ttl);
        let dp = Tensor::blob(model, voice.dp);
        let tokens = text::tokenize(chunk, language, &model.unicode)?;
        let len = tokens.len();
        if let Some(report) = report.as_mut() {
            let token_trace: Vec<_> = tokens.iter().map(|&id| id as f32).collect();
            report(chunk_index, "text_ids", &token_trace)?;
        }
        let ids = Tensor::ints([1, len].into(), tokens.into());
        let mut mask = runtime.scratch.floats(len);
        mask.fill(1.0);
        let mask = Tensor::floats([1, 1, len].into(), mask);
        let dur = runtime.run(0, [ids.clone(), dp, mask.clone()])?;
        let values = dur.float(model)?;
        if let Some(report) = report.as_mut() {
            report(chunk_index, "duration", &values)?;
        }
        let [seconds] = &*values else {
            return Err(Error::new(
                "duration predictor returned an unexpected shape",
            ));
        };
        let samples_f32 = *seconds / options.speed * model.sample_rate as f32;
        drop(values);
        runtime.scratch.recycle(dur);
        if !samples_f32.is_finite()
            || samples_f32 < 1.0
            || samples_f32 > model.sample_rate as f32 * 120.0
        {
            return Err(Error::new(
                "predicted duration is outside the supported range",
            ));
        }
        let wav_len = samples_f32 as usize;
        let frames = wav_len.div_ceil(model.hop);
        let embedding = runtime.run(1, [ids, ttl.clone(), mask.clone()])?;
        if let Some(report) = report.as_mut() {
            report(chunk_index, "text_emb", &embedding.float(model)?)?;
        }
        let mut latent_mask = runtime.scratch.floats(frames);
        latent_mask.fill(1.0);
        let latent_mask = Tensor::floats([1, 1, frames].into(), latent_mask);
        let mut noise = runtime.scratch.floats(model.channels * frames);
        for pair in noise.chunks_mut(2) {
            pair.copy_from_slice(&rng.pair()[..pair.len()]);
        }
        if let Some(report) = report.as_mut() {
            report(chunk_index, "noise", &noise)?;
        }
        let mut latent = Tensor::floats([1, model.channels, frames].into(), noise);
        let mut total = runtime.scratch.floats(1);
        total[0] = options.steps as f32;
        let total = Tensor::floats([1].into(), total);
        let mut cache = runtime.step_cache();
        for step in 0..options.steps {
            let mut current = runtime.scratch.floats(1);
            current[0] = step as f32;
            latent = runtime.step(
                2,
                [
                    latent,
                    embedding.clone(),
                    ttl.clone(),
                    latent_mask.clone(),
                    mask.clone(),
                    Tensor::floats([1].into(), current),
                    total.clone(),
                ],
                &mut cache,
            )?;
            if let Some(report) = report.as_mut() {
                report(chunk_index, &format!("latent_{step}"), &latent.float(model)?)?;
            }
        }
        runtime.recycle_steps(cache);
        for tensor in [embedding, latent_mask, mask, total] {
            runtime.scratch.recycle(tensor);
        }
        let wav = runtime.run(3, [latent])?;
        let values = wav.float(model)?;
        if let Some(report) = report.as_mut() {
            report(chunk_index, "wav", &values)?;
        }
        let pcm = values
            .get(..wav_len)
            .ok_or_else(|| Error::new("vocoder output is too short"))?;
        if pcm.iter().any(|x| !x.is_finite()) {
            return Err(Error::new("vocoder returned non-finite PCM"));
        }
        out.extend_from_slice(pcm);
        drop(values);
        runtime.scratch.recycle(wav);
        Ok(())
    }

    #[allow(unused_variables, unused_mut)]
    fn synthesize_impl(
        &self,
        text: &str,
        language: &str,
        voice: &str,
        options: Options,
        state: &mut RuntimeState,
        samples: &mut Vec<f32>,
        mut report: Option<&mut Trace<'_>>,
        #[cfg(all(feature = "profiling", feature = "supertonic"))] profile: Option<
            &mut [profiling::GraphProfile; 4],
        >,
    ) -> Result<()> {
        match &self.inner {
            #[cfg(feature = "holos")]
            ModelInner::Holos(holos) => {
                let voice_index = holos.voice_index(voice)?;
                let use_int = state.backend() != Backend::Float;
                holos.synthesize(
                    state.kernels_mut(),
                    text,
                    voice_index,
                    options.speed,
                    options.seed,
                    use_int,
                    samples,
                )
            }
            #[cfg(feature = "supertonic")]
            ModelInner::Supertonic(model) => {
                let voice_index = model
                    .voices
                    .iter()
                    .position(|style| voice == style.name)
                    .ok_or_else(|| Error::new(format!("unknown voice {voice:?}")))?;
                let chunks = text::chunks(text, language)?;
                let mut rng = Noise(options.seed);
                let mut runtime = Runtime::new(model, state);
                #[cfg(feature = "profiling")]
                {
                    runtime.profile = profile;
                }
                samples.clear();
                for (i, chunk) in chunks.iter().enumerate() {
                    if i > 0 {
                        samples.resize(samples.len() + model.sample_rate as usize * 3 / 10, 0.0);
                    }
                    Self::synthesize_chunk_into(
                        model,
                        chunk,
                        language,
                        voice_index,
                        options,
                        &mut rng,
                        &mut runtime,
                        i,
                        report.as_deref_mut(),
                        samples,
                    )?;
                }
                Ok(())
            }
        }
    }
}

#[cfg(feature = "supertonic")]
fn apply_edge_taper(samples: &mut [f32], sample_rate: u32, fade_in: bool, fade_out: bool) {
    let fade = ((sample_rate as usize * 3) / 1000).min(samples.len() / 8);
    if fade < 2 {
        return;
    }
    let inv = std::f32::consts::PI / (fade as f32);
    if fade_in {
        for (i, sample) in samples[..fade].iter_mut().enumerate() {
            let gain = 0.5 * (1.0 - (i as f32 * inv).cos());
            *sample *= gain;
        }
    }
    if fade_out {
        let start = samples.len() - fade;
        for (i, sample) in samples[start..].iter_mut().enumerate() {
            let gain = 0.5 * (1.0 + ((i + 1) as f32 * inv).cos());
            *sample *= gain;
        }
    }
}

impl StreamCore {
    pub(crate) fn new(
        model: &Model,
        text: Option<&str>,
        language: &str,
        voice: &str,
        options: Options,
    ) -> Result<Self> {
        let voice_index = match &model.inner {
            #[cfg(feature = "supertonic")]
            ModelInner::Supertonic(pkg) => pkg
                .voices
                .iter()
                .position(|style| voice == style.name)
                .ok_or_else(|| Error::new(format!("unknown voice {voice:?}")))?,
            #[cfg(feature = "holos")]
            ModelInner::Holos(holos) => holos.voice_index(voice)?,
        };
        let (pieces, finished, single_chunk) = match text {
            Some(text) => {
                let list: Vec<QueuePiece> = match &model.inner {
                    #[cfg(feature = "supertonic")]
                    ModelInner::Supertonic(_) => text::stream_chunks(text, language)?
                        .into_iter()
                        .map(|p| QueuePiece {
                            text: p.text,
                            pause_ms: p.pause_ms,
                        })
                        .collect(),
                    #[cfg(feature = "holos")]
                    ModelInner::Holos(_) => vec![QueuePiece {
                        text: text.to_string(),
                        pause_ms: 0,
                    }],
                };
                let is_single = list.len() == 1;
                (VecDeque::from(list), true, is_single)
            }
            None => {
                #[cfg(feature = "supertonic")]
                if matches!(model.inner, ModelInner::Supertonic(_)) {
                    // Validate language eagerly even before the first incremental push.
                    let _ = text::stream_chunks("a", language)?;
                }
                (VecDeque::new(), false, false)
            }
        };
        Ok(Self {
            pieces,
            current_text: String::new(),
            next_index: 0,
            rng: Noise(options.seed),
            options,
            voice_index,
            language: language.to_string(),
            finished,
            cancelled: false,
            single_chunk,
            #[cfg(feature = "holos")]
            holos_active: None,
        })
    }

    pub(crate) fn push_text(&mut self, text: &str) -> Result<()> {
        if self.cancelled {
            return Err(Error::new("stream was cancelled"));
        }
        if self.finished {
            return Err(Error::new("stream input is already finished"));
        }
        #[cfg(feature = "supertonic")]
        let mut added: Vec<QueuePiece> = text::stream_chunks(text, &self.language)?
            .into_iter()
            .map(|p| QueuePiece {
                text: p.text,
                pause_ms: p.pause_ms,
            })
            .collect();
        #[cfg(not(feature = "supertonic"))]
        let mut added: Vec<QueuePiece> = {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err(Error::new("text must not be empty"));
            }
            vec![QueuePiece {
                text: trimmed.to_string(),
                pause_ms: 0,
            }]
        };
        // Incremental chunks may be followed by more text; keep a natural sentence pause
        // on the last pushed piece until finish() is called.
        if let Some(last) = added.last_mut() {
            if last.pause_ms == 0 {
                last.pause_ms = 220;
            }
        }
        self.pieces.extend(added);
        Ok(())
    }

    pub(crate) fn finish(&mut self) {
        self.finished = true;
        if let Some(last) = self.pieces.back_mut() {
            last.pause_ms = 0;
        }
    }

    pub(crate) fn cancel(&mut self) {
        self.cancelled = true;
        self.pieces.clear();
        #[cfg(feature = "holos")]
        {
            self.holos_active = None;
        }
    }

    pub(crate) fn next_chunk<'a>(
        &'a mut self,
        session: &'a mut Session,
    ) -> Result<Option<StreamChunk<'a>>> {
        if self.cancelled {
            return Ok(None);
        }
        match &session.model.inner {
            #[cfg(feature = "holos")]
            ModelInner::Holos(holos) => {
                loop {
                    if self.holos_active.is_none() {
                        let Some(piece) = self.pieces.pop_front() else {
                            return Ok(None);
                        };
                        self.current_text = piece.text;
                        let kernels = session.state.kernels_mut();
                        kernels.holos_integer = false;
                        let encoded = holos.encode(
                            kernels,
                            &self.current_text,
                            self.voice_index,
                            self.options.speed,
                        )?;
                        let mut pair = [0.0f32; 2];
                        let mut has_second = false;
                        let mut next_gauss = || {
                            if has_second {
                                has_second = false;
                                pair[1]
                            } else {
                                pair = self.rng.pair();
                                has_second = true;
                                pair[0]
                            }
                        };
                        let source = holos.compute_source(kernels, &encoded, Some(&mut next_gauss));
                        let silence = encoded.durations[0].max(0) as usize * holos::SAMPLES_PER_FRAME;
                        let margin = (0.010f32 * holos.sample_rate() as f32).round() as usize;
                        let skip_samples = silence.saturating_sub(margin);
                        let fade_samples = if skip_samples > 0 { 120 } else { 0 };
                        self.holos_active = Some(HolosStreamState {
                            encoded,
                            source,
                            next_frame: 0,
                            chunk_frames: 40,
                            skip_samples,
                            fade_samples,
                            faded: 0,
                            piece_pause_ms: piece.pause_ms,
                        });
                    }
                    let state = self.holos_active.as_mut().unwrap();
                    let total = state.encoded.frame_count;
                    let start = state.next_frame;
                    let end = (start + state.chunk_frames).min(total);
                    let ws = start.saturating_sub(holos::CONTEXT_FRAMES);
                    let we = (end + holos::CONTEXT_FRAMES).min(total);
                    let use_int = session.state.backend() != Backend::Float;
                    let kernels = session.state.kernels_mut();
                    kernels.holos_integer = use_int;
                    let mut chunk = holos.decode_window(
                        kernels,
                        &state.encoded,
                        &state.source,
                        start,
                        end,
                        ws,
                        we,
                    )?;
                    session.state.kernels_mut().holos_integer = false;
                    state.next_frame = end;
                    let mut slice = &mut chunk[..];
                    if state.skip_samples > 0 {
                        let drop = state.skip_samples.min(slice.len());
                        slice = &mut slice[drop..];
                        state.skip_samples -= drop;
                    }
                    if state.faded < state.fade_samples && !slice.is_empty() {
                        let count = (state.fade_samples - state.faded).min(slice.len());
                        for i in 0..count {
                            slice[i] *= (state.faded + i + 1) as f32 / state.fade_samples as f32;
                        }
                        state.faded += count;
                    }
                    let piece_done = state.next_frame >= total;
                    let piece_pause = state.piece_pause_ms;
                    if piece_done {
                        self.holos_active = None;
                    }
                    if slice.is_empty() {
                        continue;
                    }
                    let index = self.next_index;
                    self.next_index += 1;
                    let is_last = piece_done && self.finished && self.pieces.is_empty();
                    let pause_ms = if !piece_done || is_last { 0 } else { piece_pause };
                    session.audio.samples.clear();
                    session.audio.samples.extend_from_slice(slice);
                    return Ok(Some(StreamChunk {
                        samples: &session.audio.samples,
                        sample_rate: session.audio.sample_rate,
                        index,
                        is_last,
                        pause_ms,
                        text: &self.current_text,
                    }));
                }
            }
            #[cfg(feature = "supertonic")]
            ModelInner::Supertonic(pkg) => {
                let Some(piece) = self.pieces.pop_front() else {
                    return Ok(None);
                };
                let index = self.next_index;
                self.next_index += 1;
                let is_last = self.finished && self.pieces.is_empty();
                let pause_ms = if is_last { 0 } else { piece.pause_ms };
                self.current_text = piece.text;

                session.audio.samples.clear();
                let mut runtime = Runtime::new(pkg, &mut session.state);
                Model::synthesize_chunk_into(
                    pkg,
                    &self.current_text,
                    &self.language,
                    self.voice_index,
                    self.options,
                    &mut self.rng,
                    &mut runtime,
                    index,
                    None,
                    &mut session.audio.samples,
                )?;
                if !self.single_chunk {
                    apply_edge_taper(
                        &mut session.audio.samples,
                        session.audio.sample_rate,
                        index > 0,
                        !is_last,
                    );
                }
                Ok(Some(StreamChunk {
                    samples: &session.audio.samples,
                    sample_rate: session.audio.sample_rate,
                    index,
                    is_last,
                    pause_ms,
                    text: &self.current_text,
                }))
            }
        }
    }
}

impl AudioStream<'_> {
    /// Push an additional text segment into an incremental stream.
    pub fn push_text(&mut self, text: &str) -> Result<()> {
        self.core.push_text(text)
    }

    /// Signal that no more text segments will be pushed into this stream.
    pub fn finish(&mut self) {
        self.core.finish();
    }

    /// Cancel all remaining chunks immediately.
    pub fn cancel(&mut self) {
        self.core.cancel();
    }

    /// Returns whether this stream was cancelled.
    pub fn is_cancelled(&self) -> bool {
        self.core.cancelled
    }

    /// Number of queued text segments waiting to be synthesized.
    pub fn remaining_chunks(&self) -> usize {
        self.core.pieces.len()
    }

    /// Synthesize the next available chunk. Returns `Ok(None)` when the queue is
    /// empty (end of stream, or waiting for the next `push_text` on an open stream).
    pub fn next_chunk(&mut self) -> Result<Option<StreamChunk<'_>>> {
        self.core.next_chunk(self.session)
    }
}

impl Options {
    fn validate(self) -> Result<()> {
        if !(1..=100).contains(&self.steps)
            || !self.speed.is_finite()
            || self.speed <= 0.0
            || !(1..=64).contains(&self.threads)
        {
            return Err(Error::new(
                "expected 1–100 steps, positive speed and 1–64 threads",
            ));
        }
        Ok(())
    }
}

impl Session {
    /// Synthesize with the retained state. The result borrows this session until
    /// the next call. Set `options.threads` to the session's configured count.
    pub fn synthesize(
        &mut self,
        text: &str,
        language: &str,
        voice: &str,
        options: Options,
    ) -> Result<&Audio> {
        self.validate(options)?;
        self.model.synthesize_impl(
            text,
            language,
            voice,
            options,
            &mut self.state,
            &mut self.audio.samples,
            None,
            #[cfg(all(feature = "profiling", feature = "supertonic"))]
            None,
        )?;
        Ok(&self.audio)
    }

    /// Synthesize a HolosTTS utterance using an external 256-float speaker embedding
    /// (e.g. from a `.npy` voice vector) while reusing this session's worker pool and buffers.
    #[cfg(feature = "holos")]
    pub fn synthesize_with_embedding(
        &mut self,
        text: &str,
        embedding: &[f32],
        options: Options,
    ) -> Result<&Audio> {
        self.validate(options)?;
        #[allow(irrefutable_let_patterns)]
        let ModelInner::Holos(holos) = &self.model.inner else {
            return Err(Error::new(
                "synthesize_with_embedding requires a HolosTTS PRK model",
            ));
        };
        let use_int = self.state.backend() != Backend::Float;
        holos.synthesize_with_embedding(
            self.state.kernels_mut(),
            text,
            embedding,
            options.speed,
            options.seed,
            use_int,
            &mut self.audio.samples,
        )?;
        Ok(&self.audio)
    }

    /// Windowed streaming HolosTTS synthesis using an external 256-float speaker embedding.
    /// Return [`StreamControl::Stop`] from `on_chunk` to cancel remaining windows early.
    #[cfg(feature = "holos")]
    pub fn synthesize_stream_with_embedding(
        &mut self,
        text: &str,
        embedding: &[f32],
        options: Options,
        chunk_frames: usize,
        on_chunk: impl FnMut(&[f32]) -> Result<StreamControl>,
    ) -> Result<()> {
        self.validate(options)?;
        #[allow(irrefutable_let_patterns)]
        let ModelInner::Holos(holos) = &self.model.inner else {
            return Err(Error::new(
                "synthesize_stream_with_embedding requires a HolosTTS PRK model",
            ));
        };
        let use_int = self.state.backend() != Backend::Float;
        holos.synthesize_stream_with_embedding(
            self.state.kernels_mut(),
            text,
            embedding,
            options.speed,
            options.seed,
            use_int,
            chunk_frames,
            on_chunk,
        )
    }

    /// Measure an inference request in this session, including the reused state.
    #[cfg(all(feature = "profiling", feature = "supertonic"))]
    pub fn synthesize_profiled(
        &mut self,
        text: &str,
        language: &str,
        voice: &str,
        options: Options,
    ) -> Result<(&Audio, profiling::Profile<'_>)> {
        #[allow(irrefutable_let_patterns)]
        let ModelInner::Supertonic(package) = &self.model.inner else {
            return Err(Error::new(
                "graph profiling is currently only supported for Supertonic 3 models",
            ));
        };
        self.validate(options)?;
        let _session = profiling::Session::begin()?;
        let mut profile = profiling::Profile::new(package);
        {
            let _span = profile.total.measure(profiling::Level::Phase);
            self.model.synthesize_impl(
                text,
                language,
                voice,
                options,
                &mut self.state,
                &mut self.audio.samples,
                None,
                Some(&mut profile.graphs),
            )?;
        }
        Ok((&self.audio, profile))
    }

    /// Start a pull-based streaming synthesis over sentence-aware chunks.
    pub fn stream(
        &mut self,
        text: &str,
        language: &str,
        voice: &str,
        options: Options,
    ) -> Result<AudioStream<'_>> {
        self.validate(options)?;
        let core = StreamCore::new(&self.model, Some(text), language, voice, options)?;
        Ok(AudioStream {
            session: self,
            core,
        })
    }

    /// Start an open incremental stream for feeding phrases from an LLM token stream
    /// while preserving a single continuous RNG state across chunks.
    pub fn incremental_stream(
        &mut self,
        language: &str,
        voice: &str,
        options: Options,
    ) -> Result<AudioStream<'_>> {
        self.validate(options)?;
        let core = StreamCore::new(&self.model, None, language, voice, options)?;
        Ok(AudioStream {
            session: self,
            core,
        })
    }

    /// Push-style streaming synthesis delivering each chunk to `on_chunk`.
    /// Return [`StreamControl::Stop`] to cancel remaining chunks early.
    pub fn synthesize_stream(
        &mut self,
        text: &str,
        language: &str,
        voice: &str,
        options: Options,
        mut on_chunk: impl FnMut(StreamChunk<'_>) -> Result<StreamControl>,
    ) -> Result<()> {
        let mut stream = self.stream(text, language, voice, options)?;
        while let Some(chunk) = stream.next_chunk()? {
            if on_chunk(chunk)? == StreamControl::Stop {
                stream.cancel();
                break;
            }
        }
        Ok(())
    }

    pub(crate) fn validate(&self, options: Options) -> Result<()> {
        #[cfg(feature = "c-api")]
        if self.streaming {
            return Err(Error::new("session already has an active stream"));
        }
        options.validate()?;
        if options.threads != self.threads {
            return Err(Error::new(
                "options.threads must match the session's thread count",
            ));
        }
        Ok(())
    }

    #[cfg(all(feature = "c-api", target_arch = "wasm32", target_feature = "atomics"))]
    pub(crate) fn worker_handle(&self) -> *const ops::WasmShared {
        self.state.worker_handle()
    }

    #[cfg(all(feature = "c-api", target_arch = "wasm32", target_feature = "atomics"))]
    pub(crate) fn ready_workers(&self) -> u32 {
        self.state.ready_workers()
    }
}

struct Noise(u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 12) as f64 + 0.5) / (1_u64 << 52) as f64
    }

    fn pair(&mut self) -> [f32; 2] {
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        let (sin, cos) = (std::f64::consts::TAU * self.uniform()).sin_cos();
        [(radius * cos) as f32, (radius * sin) as f32]
    }
}

#[cfg(test)]
#[test]
fn model_rejects_non_prk_header() {
    let retired_header = vec![84, 73, 78, 89, 83, 84, 51, 0, 1, 0, 0, 0];
    let error = Model::from_bytes(retired_header).err().unwrap();
    assert_eq!(error.to_string(), "expected PRK container header");
}

#[cfg(all(test, feature = "supertonic"))]
mod graph_tests {
    use super::*;

    #[test]
    #[ignore = "requires a Compact PRK model via PRUN_TEST_MODEL"]
    fn graph_intermediate_tensors_remain_finite_and_bounded_across_steps() {
        let path = std::env::var_os("PRUN_TEST_MODEL").expect("set PRUN_TEST_MODEL to supertonic-3-compact.prk");
        let model = Model::load(Path::new(&path)).expect("load Supertonic 3 Compact");
        let opts = Options {
            steps: 8,
            speed: 1.05,
            seed: 42,
            threads: 4,
        };
        let mut traces: Vec<(String, Vec<f32>)> = Vec::new();
        let audio = model
            .synthesize_with_trace(
                "Привіт, світе! Сьогодні чудовий день.",
                "uk",
                "M1",
                opts,
                |chunk, name, vals| {
                    assert_eq!(chunk, 0);
                    assert!(!vals.is_empty(), "empty trace tensor {name}");
                    assert!(
                        vals.iter().all(|x| x.is_finite()),
                        "non-finite value in trace tensor {name}"
                    );
                    traces.push((name.to_string(), vals.to_vec()));
                    Ok(())
                },
            )
            .expect("synthesize_with_trace");

        assert_eq!(audio.sample_rate, 44_100);
        assert_eq!(audio.samples.len(), 173_262);
        let names: Vec<&str> = traces.iter().map(|(n, _)| n.as_str()).collect();
        for expected in [
            "text_ids", "duration", "text_emb", "noise", "latent_0", "latent_3", "latent_7", "wav",
        ] {
            assert!(names.contains(&expected), "missing trace tensor {expected}");
        }

        // Verify persistent Float and IntegerExperimental match Float audio geometry & stability.
        if RuntimeState::supports_integer() {
            let mut s_float = model.session_with_backend(4, Backend::Float).unwrap();
            let mut s_int = model
                .session_with_backend(4, Backend::IntegerExperimental)
                .unwrap();
            let a_float = s_float
                .synthesize("Привіт, світе! Сьогодні чудовий день.", "uk", "M1", opts)
                .unwrap();
            assert_eq!(a_float.samples, audio.samples);
            let a_int = s_int
                .synthesize("Привіт, світе! Сьогодні чудовий день.", "uk", "M1", opts)
                .unwrap();
            assert_eq!(a_int.samples.len(), a_float.samples.len());
            assert_eq!(a_int.sample_rate, a_float.sample_rate);
            assert!(a_int.samples.iter().all(|x| x.is_finite()));
            assert!(
                a_int.samples.iter().all(|x| x.abs() <= 1.0),
                "unexpected clipping in W4A8 output"
            );
        }
    }

    #[test]
    fn edge_taper_smoothly_zeroes_interior_chunk_boundaries() {
        let mut pcm = vec![1.0_f32; 2048];
        apply_edge_taper(&mut pcm, 44_100, true, true);
        assert_eq!(pcm[0], 0.0);
        assert!(pcm[pcm.len() - 1].abs() < 1e-6);
        assert!((pcm[1024] - 1.0).abs() < 1e-6);
    }

    #[test]
    #[ignore = "requires a Compact PRK model via PRUN_TEST_MODEL"]
    fn streaming_preserves_rng_single_chunk_exactness_and_cancellation() {
        let path = std::env::var_os("PRUN_TEST_MODEL")
            .expect("set PRUN_TEST_MODEL to supertonic-3-compact.prk");
        let model = Model::load(Path::new(&path)).expect("load model");
        assert!(model.supports_w4a8(), "compact model should report supports_w4a8=true");
        let opts = Options {
            steps: 5,
            speed: 1.05,
            seed: 42,
            threads: 4,
        };
        let mut session = model.session_with_backend(4, Backend::Float).unwrap();

        // 1. Single-sentence stream must match batch Session::synthesize bit-for-bit.
        let batch = session
            .synthesize("Привіт, світе!", "uk", "M1", opts)
            .unwrap()
            .samples
            .clone();
        let mut stream_single = Vec::new();
        let mut count = 0;
        session
            .synthesize_stream("Привіт, світе!", "uk", "M1", opts, |chunk| {
                assert_eq!(chunk.index, 0);
                assert!(chunk.is_last);
                assert_eq!(chunk.pause_ms, 0);
                assert_eq!(chunk.sample_rate, 44_100);
                stream_single.extend_from_slice(chunk.samples);
                count += 1;
                Ok(StreamControl::Continue)
            })
            .unwrap();
        assert_eq!(count, 1);
        assert_eq!(stream_single, batch);

        // 2. Multi-sentence stream vs incremental push_text must produce identical chunks
        // (proving continuous RNG state across incremental pushes without resetting seed).
        let mut batch_stream_chunks: Vec<(Vec<f32>, u32, bool)> = Vec::new();
        session
            .synthesize_stream(
                "Привіт, світе! Сьогодні чудовий день. Як справи?",
                "uk",
                "M1",
                opts,
                |chunk| {
                    assert!(chunk.samples.iter().all(|x| x.is_finite()));
                    batch_stream_chunks.push((
                        chunk.samples.to_vec(),
                        chunk.pause_ms,
                        chunk.is_last,
                    ));
                    Ok(StreamControl::Continue)
                },
            )
            .unwrap();
        assert_eq!(batch_stream_chunks.len(), 3);
        assert_eq!(batch_stream_chunks[0].1, 220);
        assert!(!batch_stream_chunks[0].2);
        assert_eq!(batch_stream_chunks[2].1, 0);
        assert!(batch_stream_chunks[2].2);

        let mut inc_chunks: Vec<Vec<f32>> = Vec::new();
        {
            let mut inc = session.incremental_stream("uk", "M1", opts).unwrap();
            inc.push_text("Привіт, світе!").unwrap();
            let c0 = inc.next_chunk().unwrap().unwrap();
            inc_chunks.push(c0.samples.to_vec());
            assert!(inc.next_chunk().unwrap().is_none()); // open stream waiting for push

            inc.push_text("Сьогодні чудовий день.").unwrap();
            let c1 = inc.next_chunk().unwrap().unwrap();
            inc_chunks.push(c1.samples.to_vec());

            inc.push_text("Як справи?").unwrap();
            inc.finish();
            let c2 = inc.next_chunk().unwrap().unwrap();
            assert!(c2.is_last);
            assert_eq!(c2.pause_ms, 0);
            inc_chunks.push(c2.samples.to_vec());
            assert!(inc.next_chunk().unwrap().is_none());
        }
        assert_eq!(inc_chunks.len(), 3);
        for (i, (a, (b, _, _))) in inc_chunks.iter().zip(&batch_stream_chunks).enumerate() {
            assert_eq!(a, b, "incremental chunk {i} differed from batch stream chunk");
        }

        // 3. Early cancellation stops after chunk 0 and leaves session reusable.
        let mut delivered = 0;
        session
            .synthesize_stream(
                "Привіт, світе! Сьогодні чудовий день. Як справи?",
                "uk",
                "M1",
                opts,
                |chunk| {
                    delivered += 1;
                    assert_eq!(chunk.index, 0);
                    Ok(StreamControl::Stop)
                },
            )
            .unwrap();
        assert_eq!(delivered, 1);

        // Session must still work cleanly after cancellation.
        let after = session.synthesize("Привіт, світе!", "uk", "M1", opts).unwrap();
        assert_eq!(after.samples, batch);
    }

    #[test]
    #[ignore = "requires the published PRK profiles via PRUN_MODELS_DIR"]
    fn published_prk_profiles_synthesize() {
        let models = std::env::var_os("PRUN_MODELS_DIR").expect("set PRUN_MODELS_DIR");
        let models = Path::new(&models);
        let opts = Options {
            steps: 8,
            speed: 1.05,
            seed: 42,
            threads: 4,
        };
        let phrase = "Привіт, світе! Сьогодні чудовий день.";
        let expected_author = b"314rock".as_slice();

        for (profile, w4a8) in [
            ("small", true),
            ("compact", true),
            ("balanced", true),
            ("int8", false),
            ("fp32", false),
        ] {
            let path = models.join(format!("supertonic-3-{profile}.prk"));
            let model = Model::load(&path).unwrap();
            assert_eq!(model.architecture(), "supertonic-3");
            assert_eq!(model.author(), Some(expected_author));
            assert_eq!(model.sample_rate(), 44_100);
            assert_eq!(model.voices().count(), 10);
            assert_eq!(model.supports_w4a8(), w4a8);
            let audio = model.synthesize(phrase, "uk", "M1", opts).unwrap();
            assert_eq!(audio.sample_rate, 44_100);
            assert!(audio.samples.iter().all(|sample| sample.is_finite()));
            assert!(audio.samples.iter().any(|sample| sample.abs() > 0.01));

            if w4a8 && RuntimeState::supports_integer() {
                let mut session = model
                    .session_with_backend(4, Backend::IntegerExperimental)
                    .unwrap();
                let integer = session.synthesize(phrase, "uk", "M1", opts).unwrap();
                assert_eq!(integer.samples.len(), audio.samples.len());
                assert!(integer.samples.iter().all(|sample| sample.is_finite()));
                assert!(integer.samples.iter().any(|sample| sample.abs() > 0.01));
            }
        }

        #[cfg(feature = "holos")]
        for profile in ["quality", "balanced", "compact", "small", "mini", "nano"] {
            let prk_path = models.join(format!("holostts-{profile}.prk"));
            let m = Model::load(&prk_path).expect("load holos prk");
            assert_eq!(m.architecture(), "holos-v1");
            assert_eq!(m.author(), Some(expected_author));
            assert_eq!(m.sample_rate(), 24_000);
            assert!(m.supports_w4a8());
            assert_eq!(m.voices().count(), 27);
            let h_opts = Options {
                steps: 1,
                speed: 1.0,
                seed: 42,
                threads: 4,
            };
            let af = m.synthesize("Привіт, світе!", "uk", "Speaker_0", h_opts).unwrap();
            assert_eq!(af.sample_rate, 24_000);
            assert!(af.samples.len() > 10_000);
            assert!(af.samples.iter().all(|x| x.is_finite()));
            let rms_f = (af.samples.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
                / af.samples.len() as f64)
                .sqrt();
            assert!(rms_f > 0.01, "holostts-{profile} float RMS too low: {rms_f}");

            if RuntimeState::supports_integer() {
                let mut si = m
                    .session_with_backend(4, Backend::IntegerExperimental)
                    .unwrap();
                let ai = si
                    .synthesize("Привіт, світе!", "uk", "Speaker_0", h_opts)
                    .unwrap();
                assert_eq!(ai.sample_rate, 24_000);
                assert_eq!(ai.samples.len(), af.samples.len());
                assert!(ai.samples.iter().all(|x| x.is_finite()));
            }
            eprintln!("HOLOS OK: holostts-{profile}: samples={}, rms={rms_f:.4}, voices=27, author=314rock", af.samples.len());
        }
    }
}
