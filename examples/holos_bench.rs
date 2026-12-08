//! Stage 3 benchmark & profiler for HolosTTS PRK models.
//! Measures warmed-up medians (Float vs IntegerExperimental), stage breakdown,
//! and streaming overlapping window cost (`chunk_frames = 10, 20, 40, 80`).

use std::path::PathBuf;
use std::time::Instant;
use p_run::{Backend, Model, Options};

const BENCH_SENTENCES: &[(&str, &str)] = &[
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
];

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn snr_db(a: &[f32], b: &[f32]) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let y64 = y as f64;
        let d = x as f64 - y64;
        sig += y64 * y64;
        err += d * d;
    }
    10.0 * (sig / err.max(1e-24)).log10()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: {} <model.prk> [--threads 1,4,8] [--runs 3] [--backend float|integer|both] [--breakdown] [--stream]",
            args[0]
        );
        std::process::exit(2);
    }
    let prk_path = PathBuf::from(&args[1]);
    let mut thread_list: Vec<usize> = vec![4];
    let mut runs = 3usize;
    let mut mode = "both".to_string();
    let mut do_breakdown = false;
    let mut do_stream = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                thread_list = args[i]
                    .split(',')
                    .map(|s| s.parse().expect("thread count"))
                    .collect();
            }
            "--runs" => {
                i += 1;
                runs = args[i].parse().expect("runs");
            }
            "--backend" => {
                i += 1;
                mode = args[i].clone();
            }
            "--breakdown" => {
                do_breakdown = true;
            }
            "--stream" => {
                do_stream = true;
            }
            other => {
                eprintln!("unknown arg {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let t_load = Instant::now();
    let model = Model::load(&prk_path).expect("load model");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let voice = model.voices().next().expect("voice").to_string();
    let size_mib = std::fs::metadata(&prk_path).map_or(0.0, |m| m.len() as f64 / (1024.0 * 1024.0));
    println!(
        "MODEL={} size={:.2}MiB load={:.1}ms voice={} supports_w4a8={}",
        prk_path.display(),
        size_mib,
        load_ms,
        voice,
        model.supports_w4a8()
    );

    let backends: Vec<(&str, Backend)> = match mode.as_str() {
        "float" => vec![("float", Backend::Float)],
        "integer" => vec![("integer", Backend::IntegerExperimental)],
        _ => vec![
            ("float", Backend::Float),
            ("integer", Backend::IntegerExperimental),
        ],
    };

    for &threads in &thread_list {
        for &(bname, backend) in &backends {
            let mut session = model
                .session_with_backend(threads, backend)
                .expect("session");
            let opts = Options {
                steps: 8,
                speed: 1.0,
                seed: 42,
                threads,
            };
            // Warmup on s0_rain
            let _ = session.synthesize(BENCH_SENTENCES[0].1, "uk", &voice, opts).expect("warmup");

            let mut total_audio_s = 0.0f64;
            let mut total_med_ms = 0.0f64;
            for &(sid, text) in BENCH_SENTENCES {
                let mut times = Vec::with_capacity(runs);
                let mut audio_s = 0.0f64;
                for _ in 0..runs {
                    let t0 = Instant::now();
                    let audio = session.synthesize(text, "uk", &voice, opts).expect("synth");
                    times.push(t0.elapsed().as_secs_f64() * 1000.0);
                    audio_s = audio.samples.len() as f64 / audio.sample_rate as f64;
                }
                let med = median(times);
                total_audio_s += audio_s;
                total_med_ms += med;
                println!(
                    "BENCH backend={bname:7} threads={threads} sent={sid:7} audio={audio_s:5.2}s med={med:7.1}ms rtf={:.4} xrt={:5.2}x",
                    (med / 1000.0) / audio_s,
                    audio_s / (med / 1000.0)
                );
            }
            println!(
                "TOTAL backend={bname:7} threads={threads} audio={total_audio_s:5.2}s med={total_med_ms:7.1}ms rtf={:.4} xrt={:5.2}x",
                (total_med_ms / 1000.0) / total_audio_s,
                total_audio_s / (total_med_ms / 1000.0)
            );

            if do_breakdown {
                // Warmup + measure breakdown on s0_rain
                let _ = model.holos_breakdown(BENCH_SENTENCES[0].1, &voice, 1.0, threads, backend, false);
                let (_, bd) = model
                    .holos_breakdown(BENCH_SENTENCES[0].1, &voice, 1.0, threads, backend, false)
                    .expect("breakdown");
                println!(
                    "BREAKDOWN backend={bname:7} threads={threads} s0_rain total={:.1}ms | enc={:.1} ({:.1}%: pe={:.1} dur={:.1} pp={:.1} ae={:.1}) src={:.1} ({:.1}%) dec_feat={:.1} ({:.1}%) stft={:.1} ({:.1}%) ups={:.1} ({:.1}%) nconv={:.1} ({:.1}%) nres={:.1} ({:.1}%) resblk={:.1} ({:.1}%) post_istft={:.1} ({:.1}%)",
                    bd.total_ms,
                    bd.encode_ms, 100.0 * bd.encode_ms / bd.total_ms,
                    bd.pros_enc_ms, bd.dur_pred_ms, bd.pros_pred_ms, bd.acou_enc_ms,
                    bd.source_ms, 100.0 * bd.source_ms / bd.total_ms,
                    bd.dec_feat_ms, 100.0 * bd.dec_feat_ms / bd.total_ms,
                    bd.stft_ms, 100.0 * bd.stft_ms / bd.total_ms,
                    bd.ups_ms, 100.0 * bd.ups_ms / bd.total_ms,
                    bd.noise_conv_ms, 100.0 * bd.noise_conv_ms / bd.total_ms,
                    bd.noise_res_ms, 100.0 * bd.noise_res_ms / bd.total_ms,
                    bd.resblocks_ms, 100.0 * bd.resblocks_ms / bd.total_ms,
                    bd.post_istft_ms, 100.0 * bd.post_istft_ms / bd.total_ms,
                );
            }

            if do_stream {
                for &(sid, text) in &[BENCH_SENTENCES[0], BENCH_SENTENCES[2]] {
                    // Whole baseline on same session
                    let mut whole_times = Vec::with_capacity(runs);
                    let mut audio_s = 0.0f64;
                    for _ in 0..runs {
                        let t0 = Instant::now();
                        let audio = session.synthesize(text, "uk", &voice, opts).expect("whole");
                        whole_times.push(t0.elapsed().as_secs_f64() * 1000.0);
                        audio_s = audio.samples.len() as f64 / audio.sample_rate as f64;
                    }
                    let whole_med = median(whole_times);
                    for &cf in &[10usize, 20, 40, 80] {
                        let mut ttfas = Vec::with_capacity(runs);
                        let mut totals = Vec::with_capacity(runs);
                        let mut snr = 0.0f64;
                        for r in 0..runs {
                            let (ttfa, tot, ws, ww) = model
                                .holos_bench_stream_window(text, &voice, 1.0, threads, backend, cf)
                                .expect("stream_window");
                            ttfas.push(ttfa);
                            totals.push(tot);
                            if r == 0 {
                                snr = snr_db(&ws, &ww);
                            }
                        }
                        let ttfa_m = median(ttfas);
                        let tot_m = median(totals);
                        println!(
                            "STREAM backend={bname:7} threads={threads} sent={sid:7} chunk={cf:2} | ttfa={ttfa_m:6.1}ms total={tot_m:7.1}ms rtf={:.4} overhead={:.2}x snr={snr:5.1}dB",
                            (tot_m / 1000.0) / audio_s,
                            tot_m / whole_med
                        );
                    }
                }
            }
        }
    }
}
