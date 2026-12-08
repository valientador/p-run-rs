use std::{
    error::Error,
    fs,
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};
use p_run::{Backend, Model, Options};

#[cfg(windows)]
mod process {
    use std::{ffi::c_void, io, mem::size_of};

    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        faults: u32,
        peak_working_set: usize,
        working_set: usize,
        rest: [usize; 6],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(handle: *mut c_void, counters: *mut Counters, size: u32) -> i32;
        fn SetProcessAffinityMask(handle: *mut c_void, mask: usize) -> i32;
    }

    pub fn affinity(mask: usize) -> io::Result<()> {
        if mask != 0 && unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn memory() -> io::Result<(usize, usize)> {
        let size = size_of::<Counters>() as u32;
        let mut counters = Counters {
            size,
            ..Counters::default()
        };
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((counters.working_set, counters.peak_working_set))
    }
}

#[cfg(not(windows))]
mod process {
    use std::io;

    pub fn affinity(_: usize) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Windows benchmark",
        ))
    }

    pub fn memory() -> io::Result<(usize, usize)> {
        unreachable!("affinity check runs first")
    }
}

fn write_pcm(path: &Path, values: &[f32]) -> io::Result<()> {
    let mut file = BufWriter::new(fs::File::create(path)?);
    for value in values {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    #[cfg(target_arch = "x86_64")]
    if args.as_slice() == ["--simd"] {
        let mut simd = Vec::new();
        macro_rules! check {
            ($($feature:tt),*) => { $(if std::is_x86_feature_detected!($feature) { simd.push($feature); })* };
        }
        check!("sse2", "ssse3", "sse4.1", "sse4.2", "avx", "avx2", "fma", "f16c", "avx512f");
        println!("{}", simd.join(","));
        return Ok(());
    }
    let [model, backend, mode, threads, steps, speed, seed, voice, affinity, warmup, runs, retry_cv, cases, output] =
        args.as_slice()
    else {
        return Err("expected MODEL BACKEND MODE THREADS STEPS SPEED SEED VOICE MASK WARMUP RUNS RETRY_CV CASES OUTPUT".into());
    };
    let options = Options {
        threads: threads.parse()?,
        steps: steps.parse()?,
        speed: speed.parse()?,
        seed: seed.parse()?,
    };
    let backend = match backend.as_str() {
        "float" => Backend::Float,
        "asym" => Backend::IntegerExperimental,
        _ => return Err("unknown backend".into()),
    };
    if !matches!(mode.as_str(), "batch" | "stream" | "trace") {
        return Err("unknown mode".into());
    }
    let warmup: usize = warmup.parse()?;
    let runs: usize = runs.parse()?;
    let retry_cv: f64 = retry_cv.parse()?;
    let cases = fs::read_to_string(cases)?;
    let output = Path::new(output);
    process::affinity(usize::from_str_radix(affinity, 16)?)?;

    let (baseline, _) = process::memory()?;
    let start = Instant::now();
    let model = Model::load(model)?;
    let model_ms = ms(start);
    let start = Instant::now();
    let mut session = model.session_with_backend(options.threads, backend)?;
    let session_ms = ms(start);
    let (post_load, _) = process::memory()?;
    println!("{{\"model_ms\":{model_ms},\"session_ms\":{session_ms},\"baseline_bytes\":{baseline},\"post_load_bytes\":{post_load}}}");

    for line in cases.lines() {
        let mut split = line.splitn(4, '\t');
        let [id, language, role, text] = std::array::from_fn(|_| split.next().unwrap_or(""));
        assert!(id
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == b'-'));
        if mode == "trace" {
            model.synthesize_with_trace(text, language, voice, options, |chunk, name, data| {
                if matches!(name, "noise" | "text_ids" | "duration") {
                    write_pcm(&output.join(format!("{id}-{chunk}-{name}.f32")), data)
                        .expect("write requested trace");
                }
                Ok(())
            })?;
            continue;
        }
        let mut total = if role == "stress" {
            1
        } else {
            1 + warmup + runs
        };
        let mut samples_ms = Vec::with_capacity(runs);
        let mut i = 0;
        while i < total {
            let start = Instant::now();
            let (elapsed, ttfa, chunks, rate, samples) = if mode == "stream" {
                let mut stream = session.stream(text, language, voice, options)?;
                let mut ttfa = 0.0;
                let mut chunks = 0;
                let mut samples = 0;
                let mut rate = 0;
                while let Some(chunk) = stream.next_chunk()? {
                    if chunks == 0 {
                        ttfa = ms(start);
                    }
                    chunks += 1;
                    rate = chunk.sample_rate;
                    samples += chunk.samples.len()
                        + (chunk.pause_ms as usize * rate as usize + 500) / 1000;
                }
                (ms(start), ttfa, chunks, rate, samples)
            } else {
                let audio = session.synthesize(text, language, voice, options)?;
                let elapsed = ms(start);
                if i == 0 {
                    write_pcm(&output.join(format!("{id}.f32")), &audio.samples)?;
                }
                (elapsed, 0.0, 0, audio.sample_rate, audio.samples.len())
            };
            let (_, peak) = process::memory()?;
            println!("{{\"case\":\"{id}\",\"index\":{i},\"ms\":{elapsed},\"ttfa_ms\":{ttfa},\"chunks\":{chunks},\"samples\":{samples},\"rate\":{rate},\"peak_bytes\":{peak}}}");
            if i > warmup {
                samples_ms.push(elapsed);
                if samples_ms.len() == runs && runs > 1 {
                    let mean = samples_ms.iter().sum::<f64>() / runs as f64;
                    let variance = samples_ms.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
                        / (runs - 1) as f64;
                    if variance.sqrt() / mean > retry_cv {
                        total += runs;
                    }
                }
            }
            i += 1;
        }
    }
    Ok(())
}
