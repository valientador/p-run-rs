//! Stage 1/2/3 verification & benchmark runner for HolosTTS PRK models.
//!
//! Compares native Rust HolosTTS outputs stage-by-stage against the ONNX FP32
//! golden reference (`.local/holos-golden/onnx_fp32`), verifies `ipa_uk` exact
//! parity, checks Gate 1 criteria, and optionally saves WAVs for listening/metrics.

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use p_run::holos::ipa_uk;
use p_run::{wav, Audio, Backend, Model, Options};

const SENTENCES: &[(&str, &str)] = &[
    (
        "s0_rain",
        "sʲɔˈɦɔdʲnʲi ˈwranʲt͡sʲi ˈnad ˈmʲistɔm prɔi̯ˈʃɔu̯ ˈsɪlʲnɪi̯ ˈdɔʃt͡ʃ, ˈi ˈwuɫɪt͡sʲi ˈʃt͡ʃɛ ˈdɔu̯ɦɔ zɐɫɪˈʃaɫɪsʲɐ ˈmɔkrɪmɪ.",
    ),
    (
        "s1_call",
        "ˈbudʲ ˈɫaskɐ, zɐteɫefoˈnui̯te meˈnʲi ˈzau̯trɐ ˈpʲisʲlʲɐ oˈbʲidʊ, kɔˈɫɪ ˈmatɪmete ˈʋʲilʲnʊ xʋɪˈɫɪnkʊ.",
    ),
    (
        "s2_conf",
        "nɐʊˈkɔʋɐ kɔnfeˈrɛnʲt͡sʲijɐ ʋʲidˈbudet͡sʲːɐ nɐˈstupnɔɦɔ ˈtɪʒnʲɐ ˈu ʋeˈɫɪkʲii̯ ˈzalʲi ʊnʲiʋersɪˈtɛtʊ, ˈi ˈkɔʒen ɔˈxɔt͡ʃɪi̯ ˈzmɔʒe posˈɫuxɐtɪ ˈdɔpɔʋʲidʲi prɔʋʲidˈnɪx dosʲˈlʲidnɪkʲiu̯ z ˈrʲiznɪx krɐˈjin ˈsʲʋʲitʊ.",
    ),
    (
        "s3_short",
        "prɪˈʋʲit! t͡sɛ ʊkrɐˈjinʲsʲkɪi̯ ˈsɪntez ˈmɔu̯ɫenʲːɐ.",
    ),
    ("s4_tiny", "ˈdʲakʊju."),
];

fn read_f32s(path: &Path) -> Vec<f32> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i64s(path: &Path) -> Vec<i64> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    raw.chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn rel_max_err(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    let mut max_diff = 0.0f32;
    let mut max_exp = 0.0f32;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        max_diff = max_diff.max((a - e).abs());
        max_exp = max_exp.max(e.abs());
    }
    if max_exp == 0.0 {
        max_diff
    } else {
        max_diff / max_exp
    }
}

fn snr_db(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "audio length mismatch");
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let e64 = e as f64;
        let d64 = a as f64 - e64;
        sig += e64 * e64;
        err += d64 * d64;
    }
    10.0 * (sig / err.max(1e-20)).log10()
}

fn rmse(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let sum: f64 = actual
        .iter()
        .zip(expected.iter())
        .map(|(&a, &e)| {
            let d = a as f64 - e as f64;
            d * d
        })
        .sum();
    (sum / actual.len().max(1) as f64).sqrt()
}

fn write_f32s(path: &Path, vals: &[f32]) {
    let f = fs::File::create(path).unwrap_or_else(|e| panic!("create {}: {e}", path.display()));
    let mut w = BufWriter::new(f);
    for &v in vals {
        w.write_all(&v.to_le_bytes()).expect("write f32");
    }
    w.flush().expect("flush");
}

fn write_i64s(path: &Path, vals: &[i64]) {
    let f = fs::File::create(path).unwrap_or_else(|e| panic!("create {}: {e}", path.display()));
    let mut w = BufWriter::new(f);
    for &v in vals {
        w.write_all(&v.to_le_bytes()).expect("write i64");
    }
    w.flush().expect("flush");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage: {} <model.prk> <golden_dir> [--threads N] [--chunk-frames F] [--out-dir DIR] [--ipa-tsv FILE] [--dump-only] [--synth-wavs]",
            args[0]
        );
        std::process::exit(2);
    }
    let prk_path = PathBuf::from(&args[1]);
    let golden_dir = PathBuf::from(&args[2]);
    let mut threads = 4usize;
    let mut chunk_frames = 40usize;
    let mut out_dir: Option<PathBuf> = None;
    let mut ipa_tsv: Option<PathBuf> = None;
    let mut dump_only = false;
    let mut synth_wavs = false;
    let mut backend = Backend::Float;
    let mut encode_integer = false;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                threads = args[i].parse().expect("threads");
            }
            "--chunk-frames" => {
                i += 1;
                chunk_frames = args[i].parse().expect("chunk-frames");
            }
            "--out-dir" => {
                i += 1;
                out_dir = Some(PathBuf::from(&args[i]));
            }
            "--ipa-tsv" => {
                i += 1;
                ipa_tsv = Some(PathBuf::from(&args[i]));
            }
            "--dump-only" => {
                dump_only = true;
            }
            "--synth-wavs" => {
                synth_wavs = true;
            }
            "--backend" => {
                i += 1;
                match args[i].as_str() {
                    "float" => {
                        backend = Backend::Float;
                        encode_integer = false;
                    }
                    "integer" => {
                        backend = Backend::IntegerExperimental;
                        encode_integer = false;
                    }
                    "integer-all" => {
                        backend = Backend::IntegerExperimental;
                        encode_integer = true;
                    }
                    other => {
                        eprintln!("unknown backend {other} (expected float|integer|integer-all)");
                        std::process::exit(2);
                    }
                }
            }
            other => {
                eprintln!("unknown arg {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if let Some(tsv_path) = &ipa_tsv {
        let content = fs::read_to_string(tsv_path).expect("read ipa tsv");
        let mut total = 0usize;
        let mut failed = 0usize;
        for line in content.lines() {
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            let input = parts[0];
            let exp_def = parts[1];
            let got_def = ipa_uk::ipa(input);
            total += 1;
            if got_def != exp_def {
                eprintln!("IPA MISMATCH (default):\n  in:  {input}\n  exp: {exp_def}\n  got: {got_def}");
                failed += 1;
            }
            if parts.len() >= 3 && !parts[2].is_empty() {
                let exp_mono = parts[2];
                let got_mono = ipa_uk::ipa_with_options(input, true);
                total += 1;
                if got_mono != exp_mono {
                    eprintln!("IPA MISMATCH (mono):\n  in:  {input}\n  exp: {exp_mono}\n  got: {got_mono}");
                    failed += 1;
                }
            }
        }
        println!("ipa_uk parity: {}/{} passed", total - failed, total);
        if failed > 0 {
            std::process::exit(1);
        }
    }

    let t_load = Instant::now();
    let model = Model::load(&prk_path).expect("load .prk model");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let voices: Vec<&str> = model.voices().collect();
    let voice = voices[0].to_string();
    println!(
        "Loaded {} in {:.1} ms (sr={}, voices={}, default={:?}, threads={threads}, chunk_frames={chunk_frames})",
        prk_path.display(),
        load_ms,
        model.sample_rate(),
        voices.len(),
        voice
    );

    if let Some(dir) = &out_dir {
        fs::create_dir_all(dir).expect("create out_dir");
    }

    let mut all_pass = true;
    for &(sid, text) in SENTENCES {
        let t0 = Instant::now();
        let (enc, src_det, wav_full, wav_stream) = model
            .holos_inspect_backend(
                text,
                &voice,
                1.0,
                threads,
                if dump_only { 0 } else { chunk_frames },
                backend,
                encode_integer,
            )
            .expect("holos_inspect_backend");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if let Some(dir) = &out_dir {
            write_i64s(&dir.join(format!("{sid}_durations.i64")), &enc.durations);
            write_f32s(&dir.join(format!("{sid}_f0.f32")), &enc.f0);
            write_f32s(&dir.join(format!("{sid}_energy.f32")), &enc.energy);
            write_f32s(&dir.join(format!("{sid}_audio_det_full.f32")), &wav_full);
            let f = fs::File::create(dir.join(format!("{sid}_det.wav"))).expect("create wav");
            let audio = Audio {
                samples: wav_full.clone(),
                sample_rate: 24000,
            };
            wav::write_pcm16(BufWriter::new(f), &audio).expect("write wav");
            if synth_wavs {
                let opts = Options {
                    steps: 8,
                    speed: 1.0,
                    seed: 42,
                    threads,
                };
                let mut sess = model
                    .session_with_backend(threads, backend)
                    .expect("session_with_backend");
                let synth_audio = sess.synthesize(text, "uk", &voice, opts).expect("synthesize");
                let sf = fs::File::create(dir.join(format!("{sid}_synth.wav")))
                    .expect("create synth wav");
                wav::write_pcm16(BufWriter::new(sf), synth_audio).expect("write synth wav");
            }
        }
        if dump_only {
            let sec = wav_full.len() as f64 / 24000.0;
            println!(
                "[{sid:8}] DUMP | frames={:3} ({:4.2}s) | {:6.0}ms (RTF={:.4})",
                enc.frame_count,
                sec,
                elapsed_ms,
                (elapsed_ms / 1000.0) / sec
            );
            continue;
        }

        let exp_tokens = read_i64s(&golden_dir.join(format!("{sid}_tokens.i64")));
        let exp_durs = read_i64s(&golden_dir.join(format!("{sid}_durations.i64")));
        let exp_pros = read_f32s(&golden_dir.join(format!("{sid}_prosodic_tokens.f32")));
        let exp_acou = read_f32s(&golden_dir.join(format!("{sid}_acoustic_tokens.f32")));
        let exp_f0 = read_f32s(&golden_dir.join(format!("{sid}_f0.f32")));
        let exp_energy = read_f32s(&golden_dir.join(format!("{sid}_energy.f32")));
        let exp_source = read_f32s(&golden_dir.join(format!("{sid}_source_det.f32")));
        let exp_wav = read_f32s(&golden_dir.join(format!("{sid}_audio_det_full.f32")));

        let got_tokens: Vec<i64> = enc.tokens.iter().map(|&t| t as i64).collect();
        let tok_ok = got_tokens == exp_tokens;
        let dur_ok = enc.durations == exp_durs;

        // ONNX stores acoustic_tokens as [1, 512, L] (channels-first) and prosodic_tokens as [1, L, 512] (channels-last).
        let l = enc.tokens.len();
        let mut exp_acou_cl = vec![0.0f32; l * 512];
        for c in 0..512 {
            for t in 0..l {
                exp_acou_cl[t * 512 + c] = exp_acou[c * l + t];
            }
        }
        let pros_rel = rel_max_err(&enc.prosodic_tokens, &exp_pros);
        let acou_rel = rel_max_err(&enc.acoustic_tokens, &exp_acou_cl);

        if !dur_ok {
            println!(
                "[{sid}] DURATION MISMATCH! got sum={} vs exp sum={}",
                enc.durations.iter().sum::<i64>(),
                exp_durs.iter().sum::<i64>()
            );
            all_pass = false;
            continue;
        }

        let f0_rel = rel_max_err(&enc.f0, &exp_f0);
        let f0_rmse = rmse(&enc.f0, &exp_f0);
        let en_rel = rel_max_err(&enc.energy, &exp_energy);
        let src_snr = snr_db(&src_det, &exp_source);
        let wav_snr = snr_db(&wav_full, &exp_wav);
        let str_snr = snr_db(&wav_stream, &wav_full);
        let sec = wav_full.len() as f64 / 24000.0;

        let pass = tok_ok && dur_ok && f0_rel < 1e-3 && en_rel < 1e-3 && wav_snr > 40.0 && str_snr > 40.0;
        if !pass {
            all_pass = false;
        }

        println!(
            "[{sid:8}] {} | tok={} dur={} ({:3}f/{:4.2}s) | pros={:.2e} acou={:.2e} | f0_rel={:.2e} ({:.3}Hz) en_rel={:.2e} | src={:5.1}dB wav={:5.1}dB stream={:5.1}dB | {:6.0}ms",
            if pass { "PASS" } else { "FAIL" },
            if tok_ok { "OK" } else { "NO" },
            if dur_ok { "OK" } else { "NO" },
            enc.frame_count,
            sec,
            pros_rel,
            acou_rel,
            f0_rel,
            f0_rmse,
            en_rel,
            src_snr,
            wav_snr,
            str_snr,
            elapsed_ms,
        );
    }

    if !dump_only && !all_pass {
        eprintln!("GATE 1 FAILED");
        std::process::exit(1);
    }
    if !dump_only {
        println!("GATE 1 PASSED ON ALL SENTENCES!");
    }
}
