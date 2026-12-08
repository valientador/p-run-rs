//! Native zero-dependency Rust runtime for HolosTTS loaded from a PRK v1 container.

pub(crate) mod decoder;
pub(crate) mod integer;
pub mod ipa_uk;
pub(crate) mod layers;
pub(crate) mod ops;
pub(crate) mod simd;

pub use self::decoder::HolosBreakdown;
use self::decoder::Decoder;
use self::layers::{DurationPredictor, ProsodyPredictor, TextEncoder};
use crate::ops::dot::Kernels;
use crate::prk::{PrkPackage, ARCH_HOLOS_V1};
use crate::{Error, Result};
use std::collections::HashMap;

pub(crate) const SAMPLES_PER_FRAME: usize = 600;
pub(crate) const CONTEXT_FRAMES: usize = 20;
const SILENCE_MARGIN_SECONDS: f32 = 0.010;
const FADE_IN_SAMPLES: usize = 120; // 5 ms at 24 kHz

/// Intermediate outputs from encoding + duration + prosody stages, used both for
/// whole-utterance decoding, windowed streaming decoding, and Gate 1/2 parity verification.
pub struct HolosEncoded {
    pub tokens: Vec<usize>,
    pub acoustic_tokens: Vec<f32>,
    pub prosodic_tokens: Vec<f32>,
    pub durations: Vec<i64>,
    pub f0: Vec<f32>,
    pub energy: Vec<f32>,
    pub aligned_acoustic: Vec<f32>,
    pub voice_style: Vec<f32>, // voice[0..128]
    pub frame_count: usize,
}

pub(crate) struct HolosModel {
    pub(crate) pkg: PrkPackage,
    token_to_id: HashMap<char, usize>,
    n_symbols: usize,
    text_encoder: TextEncoder,
    prosodic_text_encoder: TextEncoder,
    duration_predictor: DurationPredictor,
    prosodic_predictor: ProsodyPredictor,
    decoder: Decoder,
}

impl HolosModel {
    pub(crate) fn from_prk(pkg: PrkPackage) -> Result<Self> {
        if pkg.arch_id != ARCH_HOLOS_V1 {
            return Err(Error::new(format!(
                "unsupported PRK arch_id {} for HolosTTS",
                pkg.arch_id
            )));
        }
        let n_symbols = pkg.vocab.len();
        let mut token_to_id = HashMap::with_capacity(n_symbols);
        for (i, sym) in pkg.vocab.iter().enumerate() {
            let mut chars = sym.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                token_to_id.insert(ch, i);
            }
        }
        let text_encoder = TextEncoder::load(&pkg, "text_encoder", n_symbols, 4, false)?;
        let prosodic_text_encoder =
            TextEncoder::load(&pkg, "prosodic_text_encoder", n_symbols, 6, true)?;
        let duration_predictor = DurationPredictor::load(&pkg, "duration_predictor")?;
        let prosodic_predictor = ProsodyPredictor::load(&pkg, "prosodic_predictor")?;
        let decoder = Decoder::load(&pkg, "decoder")?;

        Ok(Self {
            pkg,
            token_to_id,
            n_symbols,
            text_encoder,
            prosodic_text_encoder,
            duration_predictor,
            prosodic_predictor,
            decoder,
        })
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        self.pkg.sample_rate
    }

    pub(crate) fn supports_integer(&self) -> bool {
        self.pkg
            .tensors
            .iter()
            .any(|t| matches!(t.kind, crate::format::Kind::Q4 | crate::format::Kind::Q8))
    }

    pub(crate) fn voices(&self) -> impl Iterator<Item = &str> {
        self.pkg.voices.iter().map(|v| v.name.as_str())
    }

    pub(crate) fn voice_index(&self, voice: &str) -> Result<usize> {
        self.pkg
            .voices
            .iter()
            .position(|v| v.name == voice)
            .ok_or_else(|| Error::new(format!("unknown voice {voice:?}")))
    }

    /// Encode text into boundary-wrapped Holos token IDs (`[0, ..., 0]`).
    /// If input contains Cyrillic characters, converts it to IPA via built-in `ipa_uk` first.
    pub(crate) fn tokenize(&self, text: &str) -> Vec<usize> {
        let ipa_owned;
        let phonemes = if ipa_uk::contains_cyrillic(text) {
            ipa_owned = ipa_uk::ipa(text);
            ipa_owned.as_str()
        } else {
            text
        };
        let mut ids = Vec::with_capacity(phonemes.chars().count() + 2);
        ids.push(0);
        for ch in phonemes.chars() {
            if let Some(&id) = self.token_to_id.get(&ch) {
                if id < self.n_symbols {
                    ids.push(id);
                }
            }
        }
        ids.push(0);
        ids
    }

    pub(crate) fn encode(
        &self,
        kernels: &mut Kernels,
        text: &str,
        voice_index: usize,
        speed: f32,
    ) -> Result<HolosEncoded> {
        self.encode_with_breakdown(kernels, text, voice_index, speed, None)
    }

    pub(crate) fn encode_with_breakdown(
        &self,
        kernels: &mut Kernels,
        text: &str,
        voice_index: usize,
        speed: f32,
        bd: Option<&mut HolosBreakdown>,
    ) -> Result<HolosEncoded> {
        let voice = &self.pkg.voices[voice_index].embedding;
        self.encode_with_embedding(kernels, text, voice, speed, bd)
    }

    pub(crate) fn encode_with_embedding(
        &self,
        kernels: &mut Kernels,
        text: &str,
        voice: &[f32],
        speed: f32,
        mut bd: Option<&mut HolosBreakdown>,
    ) -> Result<HolosEncoded> {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(Error::new("speed must be positive and finite"));
        }
        #[cfg(not(target_family = "wasm"))]
        let t_now = |en: bool| if en { Some(std::time::Instant::now()) } else { None };
        #[cfg(not(target_family = "wasm"))]
        let t_ms = |t: Option<std::time::Instant>| t.map_or(0.0, |x| x.elapsed().as_secs_f64() * 1000.0);

        let tokens = self.tokenize(text);
        if voice.len() != 256 {
            return Err(Error::new("expected 256-dim Holos voice embedding"));
        }
        let style = &voice[128..256];
        let voice_style = voice[0..128].to_vec();

        #[cfg(not(target_family = "wasm"))]
        let t0 = t_now(bd.is_some());
        let prosodic_tokens = self.prosodic_text_encoder.run(&self.pkg, kernels, &tokens);
        #[cfg(not(target_family = "wasm"))]
        if let Some(b) = bd.as_deref_mut() {
            b.pros_enc_ms += t_ms(t0);
        }

        #[cfg(not(target_family = "wasm"))]
        let t1 = t_now(bd.is_some());
        let expected = self
            .duration_predictor
            .run(&self.pkg, kernels, &prosodic_tokens, tokens.len(), style);
        #[cfg(not(target_family = "wasm"))]
        if let Some(b) = bd.as_deref_mut() {
            b.dur_pred_ms += t_ms(t1);
        }

        // Host rounding half-to-even (matches torch.round and np.round!)
        let mut durations = Vec::with_capacity(expected.len());
        let mut frame_count = 0usize;
        for &e in &expected {
            let d = ((e / speed).round_ties_even() as i64).max(0);
            durations.push(d);
            frame_count += d as usize;
        }
        if frame_count == 0 {
            return Err(Error::new("HolosTTS predicted zero frames"));
        }

        let mut aligned_prosodic = vec![0.0f32; frame_count * 512];
        let mut pos = 0usize;
        for (tok_i, &dur) in durations.iter().enumerate() {
            let src = &prosodic_tokens[tok_i * 512..(tok_i + 1) * 512];
            for _ in 0..dur as usize {
                aligned_prosodic[pos * 512..(pos + 1) * 512].copy_from_slice(src);
                pos += 1;
            }
        }

        #[cfg(not(target_family = "wasm"))]
        let t2 = t_now(bd.is_some());
        let (f0, energy) = self.prosodic_predictor.run(
            &self.pkg,
            kernels,
            &aligned_prosodic,
            frame_count,
            style,
        );
        #[cfg(not(target_family = "wasm"))]
        if let Some(b) = bd.as_deref_mut() {
            b.pros_pred_ms += t_ms(t2);
        }

        #[cfg(not(target_family = "wasm"))]
        let t3 = t_now(bd.is_some());
        let acoustic_tokens = self.text_encoder.run(&self.pkg, kernels, &tokens);
        #[cfg(not(target_family = "wasm"))]
        if let Some(b) = bd.as_deref_mut() {
            b.acou_enc_ms += t_ms(t3);
        }
        #[cfg(target_family = "wasm")]
        let _ = &mut bd;
        let mut aligned_acoustic = vec![0.0f32; frame_count * 512];
        pos = 0;
        for (tok_i, &dur) in durations.iter().enumerate() {
            let src = &acoustic_tokens[tok_i * 512..(tok_i + 1) * 512];
            for _ in 0..dur as usize {
                aligned_acoustic[pos * 512..(pos + 1) * 512].copy_from_slice(src);
                pos += 1;
            }
        }

        Ok(HolosEncoded {
            tokens,
            acoustic_tokens,
            prosodic_tokens,
            durations,
            f0,
            energy,
            aligned_acoustic,
            voice_style,
            frame_count,
        })
    }

    pub(crate) fn compute_source(
        &self,
        kernels: &mut Kernels,
        encoded: &HolosEncoded,
        noise_gen: Option<&mut dyn FnMut() -> f32>,
    ) -> Vec<f32> {
        self.decoder.generator.source(kernels, &encoded.f0, noise_gen)
    }

    /// Decode a window `[window_start..window_end]` and slice out `[start..end]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_window_with_breakdown(
        &self,
        kernels: &mut Kernels,
        encoded: &HolosEncoded,
        source: &[f32],
        start: usize,
        end: usize,
        window_start: usize,
        window_end: usize,
        bd: Option<&mut HolosBreakdown>,
    ) -> Result<Vec<f32>> {
        let win_frames = window_end - window_start;
        let wav = self.decoder.run(
            &self.pkg,
            kernels,
            &encoded.aligned_acoustic[window_start * 512..window_end * 512],
            win_frames,
            &encoded.f0[window_start * 2..window_end * 2],
            &encoded.energy[window_start * 2..window_end * 2],
            &encoded.voice_style,
            &source[window_start * SAMPLES_PER_FRAME..window_end * SAMPLES_PER_FRAME],
            bd,
        );
        let offset = start - window_start;
        let lo = offset * SAMPLES_PER_FRAME;
        let hi = (offset + (end - start)) * SAMPLES_PER_FRAME;
        let slice = wav
            .get(lo..hi)
            .ok_or_else(|| Error::new("HolosTTS decoder output shorter than expected"))?;
        if slice.iter().any(|x| !x.is_finite()) {
            return Err(Error::new("HolosTTS decoder produced non-finite PCM"));
        }
        Ok(slice.to_vec())
    }

    pub(crate) fn decode_window(
        &self,
        kernels: &mut Kernels,
        encoded: &HolosEncoded,
        source: &[f32],
        start: usize,
        end: usize,
        window_start: usize,
        window_end: usize,
    ) -> Result<Vec<f32>> {
        self.decode_window_with_breakdown(
            kernels,
            encoded,
            source,
            start,
            end,
            window_start,
            window_end,
            None,
        )
    }

    /// Decode whole utterance in one pass (matching MLX `generate()`).
    pub(crate) fn decode_whole(
        &self,
        kernels: &mut Kernels,
        encoded: &HolosEncoded,
        source: &[f32],
    ) -> Result<Vec<f32>> {
        self.decode_window(
            kernels,
            encoded,
            source,
            0,
            encoded.frame_count,
            0,
            encoded.frame_count,
        )
    }

    /// Decode utterance in overlapping windows (`chunk_frames`, `context_frames = 20`)
    /// matching `holos_mlx` / `holos_onnx` streaming semantics.
    pub(crate) fn decode_stream_all(
        &self,
        kernels: &mut Kernels,
        encoded: &HolosEncoded,
        source: &[f32],
        chunk_frames: usize,
        trim_silence: bool,
    ) -> Result<Vec<f32>> {
        let total = encoded.frame_count;
        let mut out = Vec::with_capacity(total * SAMPLES_PER_FRAME);
        let mut skip = if trim_silence {
            let silence = encoded.durations[0].max(0) as usize * SAMPLES_PER_FRAME;
            let margin = (SILENCE_MARGIN_SECONDS * self.sample_rate() as f32).round() as usize;
            silence.saturating_sub(margin)
        } else {
            0
        };
        let fade = if skip > 0 { FADE_IN_SAMPLES } else { 0 };
        let mut faded = 0usize;

        let mut start = 0usize;
        while start < total {
            let end = (start + chunk_frames).min(total);
            let ws = start.saturating_sub(CONTEXT_FRAMES);
            let we = (end + CONTEXT_FRAMES).min(total);
            let mut chunk = self.decode_window(kernels, encoded, source, start, end, ws, we)?;
            let mut slice = &mut chunk[..];
            if skip > 0 {
                let drop = skip.min(slice.len());
                slice = &mut slice[drop..];
                skip -= drop;
            }
            if faded < fade && !slice.is_empty() {
                let count = (fade - faded).min(slice.len());
                for i in 0..count {
                    slice[i] *= (faded + i + 1) as f32 / fade as f32;
                }
                faded += count;
            }
            out.extend_from_slice(slice);
            start = end;
        }
        Ok(out)
    }

    /// Full synthesis (whole-utterance) using a seeded deterministic Gaussian RNG.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn synthesize(
        &self,
        kernels: &mut Kernels,
        text: &str,
        voice_index: usize,
        speed: f32,
        seed: u64,
        use_integer: bool,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let voice = &self.pkg.voices[voice_index].embedding;
        self.synthesize_with_embedding(kernels, text, voice, speed, seed, use_integer, out)
    }

    /// Full synthesis (whole-utterance) using an external 256-float speaker embedding.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn synthesize_with_embedding(
        &self,
        kernels: &mut Kernels,
        text: &str,
        voice: &[f32],
        speed: f32,
        seed: u64,
        use_integer: bool,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        kernels.holos_integer = false;
        let encoded = self.encode_with_embedding(kernels, text, voice, speed, None)?;
        let mut rng = crate::Noise(seed);
        let mut pair = [0.0f32; 2];
        let mut has_second = false;
        let mut next_gauss = || {
            if has_second {
                has_second = false;
                pair[1]
            } else {
                pair = rng.pair();
                has_second = true;
                pair[0]
            }
        };
        let source = self.compute_source(kernels, &encoded, Some(&mut next_gauss));
        kernels.holos_integer = use_integer;
        let wav = self.decode_whole(kernels, &encoded, &source)?;
        kernels.holos_integer = false;
        out.clear();
        out.extend_from_slice(&wav);
        Ok(())
    }

    /// Windowed streaming synthesis using an external 256-float speaker embedding.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn synthesize_stream_with_embedding(
        &self,
        kernels: &mut Kernels,
        text: &str,
        voice: &[f32],
        speed: f32,
        seed: u64,
        use_integer: bool,
        chunk_frames: usize,
        mut on_chunk: impl FnMut(&[f32]) -> Result<crate::StreamControl>,
    ) -> Result<()> {
        let cf = chunk_frames.max(1);
        kernels.holos_integer = false;
        let encoded = self.encode_with_embedding(kernels, text, voice, speed, None)?;
        let mut rng = crate::Noise(seed);
        let mut pair = [0.0f32; 2];
        let mut has_second = false;
        let mut next_gauss = || {
            if has_second {
                has_second = false;
                pair[1]
            } else {
                pair = rng.pair();
                has_second = true;
                pair[0]
            }
        };
        let source = self.compute_source(kernels, &encoded, Some(&mut next_gauss));

        let total = encoded.frame_count;
        let mut skip = {
            let silence = encoded.durations[0].max(0) as usize * SAMPLES_PER_FRAME;
            let margin = (SILENCE_MARGIN_SECONDS * self.sample_rate() as f32).round() as usize;
            silence.saturating_sub(margin)
        };
        let fade = if skip > 0 { FADE_IN_SAMPLES } else { 0 };
        let mut faded = 0usize;

        kernels.holos_integer = use_integer;
        let mut start = 0usize;
        let mut result = Ok(());
        while start < total {
            let end = (start + cf).min(total);
            let ws = start.saturating_sub(CONTEXT_FRAMES);
            let we = (end + CONTEXT_FRAMES).min(total);
            let mut chunk = match self.decode_window(kernels, &encoded, &source, start, end, ws, we)
            {
                Ok(c) => c,
                Err(e) => {
                    result = Err(e);
                    break;
                }
            };
            let mut slice = &mut chunk[..];
            if skip > 0 {
                let drop = skip.min(slice.len());
                slice = &mut slice[drop..];
                skip -= drop;
            }
            if faded < fade && !slice.is_empty() {
                let count = (fade - faded).min(slice.len());
                for (i, sample) in slice.iter_mut().take(count).enumerate() {
                    *sample *= (faded + i + 1) as f32 / fade as f32;
                }
                faded += count;
            }
            if !slice.is_empty() {
                match on_chunk(slice) {
                    Ok(crate::StreamControl::Continue) => {}
                    Ok(crate::StreamControl::Stop) => break,
                    Err(e) => {
                        result = Err(e);
                        break;
                    }
                }
            }
            start = end;
        }
        kernels.holos_integer = false;
        result
    }
}
