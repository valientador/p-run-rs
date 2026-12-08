use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;
use p_run::{wav, Backend, Model, Options};

fn main() {
    if let Err(error) = run() {
        eprintln!("p-run: {error}");
        std::process::exit(1);
    }
}

fn format_hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let help = "\
p-run <model.prk> --info
p-run <model.prk> <lang> <voice> <output.wav> <text> [--steps N] [--speed X] [--seed N] [--threads N] [--backend float|integer|integer-sym] [--trace DIR]";
    let Some(path) = args.next() else {
        println!("{help}");
        return Ok(());
    };
    if matches!(path.as_str(), "--help" | "-h") {
        println!("{help}");
        return Ok(());
    }
    let next = args.next().ok_or(help)?;
    if next == "--info" {
        let started = Instant::now();
        let model = Model::load(&path)?;
        let load = started.elapsed();
        let voices: Vec<&str> = model.voices().collect();
        println!("model:        {path}");
        println!("architecture: {}", model.architecture());
        println!("sample_rate:  {} Hz", model.sample_rate());
        println!("supports_int: {}", model.supports_w4a8());
        if let Some(author) = model.author() {
            println!(
                "author:       {} [{}] ({} bytes)",
                String::from_utf8_lossy(author),
                format_hex(author),
                author.len()
            );
        } else {
            println!("author:       (none)");
        }
        println!("voices ({}):  {}", voices.len(), voices.join(", "));
        println!("load:         {:.0} ms", load.as_secs_f64() * 1000.0);
        return Ok(());
    }

    let lang = next;
    let voice = args.next().ok_or(help)?;
    let output = args.next().ok_or(help)?;
    let text = args.next().ok_or(help)?;
    let mut options = Options::default();
    let mut backend = Backend::Float;
    let mut trace = None::<PathBuf>;
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--steps" => options.steps = value.parse()?,
            "--speed" => options.speed = value.parse()?,
            "--seed" => options.seed = value.parse()?,
            "--threads" => options.threads = value.parse()?,
            "--backend" => {
                backend = match value.as_str() {
                    "float" => Backend::Float,
                    "integer" | "w4a8" => Backend::IntegerExperimental,
                    "integer-sym" | "w4a8-sym" => Backend::IntegerSymmetricExperimental,
                    _ => return Err(format!("unknown backend {value} (expected float, integer, integer-sym)").into()),
                };
            }
            "--trace" => trace = Some(value.into()),
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    if let Some(dir) = &trace {
        std::fs::create_dir_all(dir)?;
    }
    let started = Instant::now();
    let model = Model::load(path)?;
    let load = started.elapsed();
    let started = Instant::now();
    let audio = if let Some(dir) = &trace {
        model.synthesize_with_trace(&text, &lang, &voice, options, |i, name, values| {
            let file = std::fs::File::create(dir.join(format!("{i}_{name}.f32")))?;
            let mut out = BufWriter::new(file);
            for &v in values {
                out.write_all(&v.to_le_bytes())?;
            }
            out.flush()?;
            Ok(())
        })?
    } else if backend != Backend::Float {
        let mut session = model.session_with_backend(options.threads, backend)?;
        let borrowed = session.synthesize(&text, &lang, &voice, options)?;
        p_run::Audio {
            samples: borrowed.samples.clone(),
            sample_rate: borrowed.sample_rate,
        }
    } else {
        model.synthesize(&text, &lang, &voice, options)?
    };
    let elapsed = started.elapsed().as_secs_f64();
    let seconds = audio.samples.len() as f64 / audio.sample_rate as f64;
    wav::write_pcm16(BufWriter::new(std::fs::File::create(output)?), &audio)?;
    eprintln!(
        "{} | load {:.0} ms | synth {elapsed:.3} s | audio {seconds:.3} s | RTF {:.3}",
        model.architecture(),
        load.as_secs_f64() * 1000.0,
        elapsed / seconds
    );
    Ok(())
}
