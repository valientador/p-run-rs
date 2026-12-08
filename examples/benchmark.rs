use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{self, BufWriter, Write};
use std::time::Instant;
use p_run::{Audio, Backend, Model, Options};

#[cfg(feature = "profiling")]
#[global_allocator]
static ALLOCATOR: p_run::profiling::CountingAllocator<std::alloc::System> =
    p_run::profiling::CountingAllocator(std::alloc::System);

#[cfg(target_os = "windows")]
fn peak_working_set() -> Option<usize> {
    use std::ffi::c_void;
    use std::mem::size_of;

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        size: u32,
        page_faults: u32,
        peak_working_set: usize,
        working_set: usize,
        peak_paged_pool: usize,
        paged_pool: usize,
        peak_nonpaged_pool: usize,
        nonpaged_pool: usize,
        pagefile: usize,
        peak_pagefile: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            size: u32,
        ) -> i32;
    }

    let mut counters = ProcessMemoryCounters::default();
    let size = size_of::<ProcessMemoryCounters>() as u32;
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
    (ok != 0).then_some(counters.peak_working_set)
}

#[cfg(target_os = "linux")]
fn peak_working_set() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib: usize = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    kib.checked_mul(1024)
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn peak_working_set() -> Option<usize> {
    None
}

fn write_measurement(mut out: impl Write, ms: f64, peak: Option<usize>) -> io::Result<()> {
    write!(out, "{{\"ms\":{ms:.6},\"peak_working_set_bytes\":")?;
    match peak {
        Some(peak) => write!(out, "{peak}"),
        None => write!(out, "null"),
    }
}

fn fingerprint(audio: &Audio) -> u64 {
    let mut digest = DefaultHasher::new();
    audio.sample_rate.hash(&mut digest);
    audio.samples.len().hash(&mut digest);
    for sample in &audio.samples {
        sample.to_bits().hash(&mut digest);
    }
    digest.finish()
}

#[cfg(target_os = "windows")]
mod scheduler {
    use std::ffi::c_void;
    use std::io;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn SetProcessAffinityMask(process: *mut c_void, mask: usize) -> i32;
        fn GetProcessTimes(
            process: *mut c_void,
            created: *mut [u32; 2],
            exited: *mut [u32; 2],
            kernel: *mut [u32; 2],
            user: *mut [u32; 2],
        ) -> i32;
    }

    pub fn set_affinity(mask: usize) -> io::Result<()> {
        let ok = unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn cpu_time() -> Option<u64> {
        let (mut created, mut exited, mut kernel, mut user) = ([0; 2], [0; 2], [0; 2], [0; 2]);
        let ok = unsafe {
            GetProcessTimes(
                GetCurrentProcess(),
                &mut created,
                &mut exited,
                &mut kernel,
                &mut user,
            )
        };
        let ticks = |t: [u32; 2]| u64::from(t[0]) | (u64::from(t[1]) << 32);
        (ok != 0).then(|| ticks(kernel) + ticks(user))
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [path, language, voice, threads, warmup, runs, text, pcm_path, tail @ ..] = args.as_slice()
    else {
        return Err(
            "usage: benchmark MODEL LANG VOICE THREADS WARMUP RUNS TEXT PCM_F32_PATH_OR_DASH [STEPS]"
                .into(),
        );
    };
    let mut options = Options {
        threads: threads.parse()?,
        ..Options::default()
    };
    match tail {
        [] => {}
        [steps] => options.steps = steps.parse()?,
        _ => return Err("expected at most one STEPS argument".into()),
    }
    let warmup: usize = warmup.parse()?;
    let runs: usize = runs.parse()?;
    let persistent = std::env::var_os("PRUN_BENCH_SESSION").is_some();
    let integer = std::env::var_os("PRUN_BENCH_INTEGER").is_some();
    #[cfg(target_os = "windows")]
    if let Ok(mask) = std::env::var("PRUN_BENCH_AFFINITY") {
        scheduler::set_affinity(usize::from_str_radix(&mask, 16)?)?;
    }
    let pause = match std::env::var("PRUN_BENCH_PAUSE_MS") {
        Ok(ms) => std::time::Duration::from_millis(ms.parse()?),
        Err(_) => std::time::Duration::ZERO,
    };
    #[cfg(target_os = "windows")]
    let sample_cpu = std::env::var_os("PRUN_BENCH_CPU_TIME").is_some();
    #[cfg(feature = "profiling")]
    let alternate_profile = std::env::var_os("PRUN_BENCH_ALTERNATE_PROFILE").is_some();
    #[cfg(feature = "profiling")]
    let heap_only = std::env::var_os("PRUN_BENCH_HEAP").is_some();
    let mut out = BufWriter::new(io::stdout().lock());
    let started = Instant::now();
    #[cfg(not(feature = "profiling"))]
    let model = Model::load(path)?;
    #[cfg(feature = "profiling")]
    let (model, load_profile) = Model::load_profiled(path)?;
    let load_ms = started.elapsed().as_secs_f64() * 1000.0;
    write!(out, "{{\"load\":")?;
    write_measurement(&mut out, load_ms, peak_working_set())?;
    #[cfg(feature = "profiling")]
    {
        write!(out, ",\"profile\":")?;
        load_profile.write_json(&mut out)?;
    }
    let started = Instant::now();
    let mut session = (persistent || integer)
        .then(|| {
            let backend = if integer {
                Backend::IntegerExperimental
            } else {
                Backend::Float
            };
            model.session_with_backend(options.threads, backend)
        })
        .transpose()?;
    write!(
        out,
        "}},\"session_create_ms\":{:.6},\"first\":",
        started.elapsed().as_secs_f64() * 1000.0
    )?;
    let mut reference = None;
    for index in 0..(1 + warmup + runs) {
        if index != 0 && !pause.is_zero() {
            std::thread::sleep(pause);
        }
        let warming = (1..=warmup).contains(&index);
        #[cfg(target_os = "windows")]
        let cpu_start = sample_cpu.then(scheduler::cpu_time).flatten();
        let started = Instant::now();
        let owned;
        #[cfg(not(feature = "profiling"))]
        let audio = if let Some(session) = &mut session {
            session.synthesize(text, language, voice, options)?
        } else {
            owned = model.synthesize(text, language, voice, options)?;
            &owned
        };
        #[cfg(feature = "profiling")]
        let mut heap = None;
        #[cfg(feature = "profiling")]
        let (audio, report) = if heap_only && !warming {
            if let Some(session) = &mut session {
                let (audio, stats) = p_run::profiling::measure_heap(move || {
                    session.synthesize(text, language, voice, options)
                })?;
                heap = Some(stats);
                (audio?, None)
            } else {
                let (audio, stats) = p_run::profiling::measure_heap(|| {
                    model.synthesize(text, language, voice, options)
                })?;
                heap = Some(stats);
                owned = audio?;
                (&owned, None)
            }
        } else {
            let profile = !warming
                && (!alternate_profile || index == 0 || matches!((index - warmup - 1) % 4, 0 | 3));
            match (&mut session, profile) {
                (Some(session), true) => {
                    let (audio, report) =
                        session.synthesize_profiled(text, language, voice, options)?;
                    (audio, Some(report))
                }
                (Some(session), false) => {
                    (session.synthesize(text, language, voice, options)?, None)
                }
                (None, true) => {
                    let (audio, report) =
                        model.synthesize_profiled(text, language, voice, options)?;
                    owned = audio;
                    (&owned, Some(report))
                }
                (None, false) => {
                    owned = model.synthesize(text, language, voice, options)?;
                    (&owned, None)
                }
            }
        };
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        #[cfg(target_os = "windows")]
        let cpu_ms = cpu_start
            .zip(sample_cpu.then(scheduler::cpu_time).flatten())
            .map(|(before, after)| after.saturating_sub(before) as f64 / 10_000.0);
        let digest = fingerprint(audio);
        if let Some(first) = reference {
            if first != digest {
                return Err("PCM differs between requests".into());
            }
        } else if audio.samples.is_empty() || audio.samples.iter().any(|x| !x.is_finite()) {
            return Err("invalid PCM".into());
        }
        if warming {
            continue;
        }
        if index > warmup + 1 {
            write!(out, ",")?;
        }
        write_measurement(&mut out, ms, peak_working_set())?;
        #[cfg(target_os = "windows")]
        if let Some(cpu_ms) = cpu_ms {
            write!(out, ",\"cpu_ms\":{cpu_ms:.4}")?;
        }
        #[cfg(feature = "profiling")]
        if let Some(report) = report {
            write!(out, ",\"profile\":")?;
            if alternate_profile {
                report.total.write_json(&mut out)?;
            } else {
                report.write_json(&mut out)?;
            }
        }
        #[cfg(feature = "profiling")]
        if let Some(heap) = heap {
            write!(out, ",\"heap\":")?;
            heap.write_json(&mut out)?;
        }
        write!(out, "}}")?;
        if index == 0 {
            write!(
                out,
                ",\"sample_rate\":{},\"samples\":{},\"repeat\":[",
                audio.sample_rate,
                audio.samples.len()
            )?;
            if pcm_path != "-" {
                let mut pcm = BufWriter::new(std::fs::File::create(pcm_path)?);
                for sample in &audio.samples {
                    pcm.write_all(&sample.to_le_bytes())?;
                }
                pcm.flush()?;
            }
            reference = Some(digest);
        }
    }
    writeln!(out, "]}}")?;
    out.flush()?;
    Ok(())
}
