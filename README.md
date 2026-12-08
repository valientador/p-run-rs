# P-Run

**Run more. Use less.**

P-Run is a lightweight, dependency-free neural inference engine in Rust and WebAssembly. Built around the unified **PRK v1 (`.prk`)** container, it ships today with production local TTS runtimes for **Supertonic 3** (31 languages, 10 voices, 44.1 kHz) and **HolosTTS** (Ukrainian, 27 voices, 24 kHz, built-in `ipa-uk` G2P) — running entirely on CPU or in the browser with zero cloud calls.

[Live demo](https://314rock.github.io/P-Run/) · [Releases](https://github.com/314rock/P-Run/releases) · [Supertonic 3 `.prk`](https://huggingface.co/314rock/supertonic-3-prk) · [HolosTTS `.prk`](https://huggingface.co/314rock/holostts-prk) · [Model guide](docs/models.md)

## Highlights

- **Zero external Rust dependencies · 290–672 KiB WASM** — one codebase compiles via Cargo features into **Universal** (`615.0 KiB` WASM), **Supertonic-only** (`414.6 KiB`), or **Holos-only** (`290.0 KiB`) builds.
- **Supertonic 3 (CPU 4t)** — up to **3.37× faster** than FP32 ONNX and **2.27× faster** than INT8 ONNX, **78–79% less Peak RAM**, and a **78.1 MiB** `.prk` file (vs 380.2 MiB FP32 ONNX).
- **HolosTTS (CPU 8t)** — **14.50× real-time** (`RTF 0.069`), faster than official ONNX INT8 on 1, 4, and 8 threads while loading **20.3× faster** (`38.4 ms` vs `778.4 ms`), using **2.47× less Peak RAM** (`220.7` vs `545.3 MiB`), **2.65× smaller** on disk (`116.2` vs `308.2 MiB`), and achieving **cleaner acoustics** (`LogMel 1.99` vs `2.84 dB`, `F0 0.91` vs `6.96 Hz`).
- **In-Browser WebAssembly** — **2.70× real-time** in 4 threads with **995 ms** streaming TTFA (HolosTTS Compact, `200.6 MiB` WASM memory) and up to **2.48×** multi-thread speedup on Apple Silicon Safari (Supertonic 3), with offline Cache Storage and automatic single-thread fallback.

---

## Performance

### HolosTTS — Native CPU vs Official ONNX Runtime

AMD Ryzen 9 5950X · Windows 11 · CPU only · 3 official Ukrainian benchmark sentences (`20.60 s` total audio, `Speaker_84`) · ONNX Runtime 1.32.0 `CPUExecutionProvider`.

| Configuration | Size | Load (8t) | 1t RTF (×RT) | 4t RTF (×RT) | 8t RTF (×RT) | Peak RAM (8t) | LogMel RMSE ↓ | F0 RMSE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official ONNX FP32 | 512.91 MiB | 657.8 ms | 0.345 (2.90×) | 0.157 (6.36×) | 0.105 (9.53×) | 771.3 MiB | reference | reference |
| Official ONNX INT8 | 308.15 MiB | 778.4 ms | 0.249 (4.02×) | 0.115 (8.71×) | 0.079 (12.59×) | 545.3 MiB | 2.84 dB | 6.96 Hz |
| **P-Run Quality (Int)** | **143.98 MiB** | **47.0 ms** | 0.244 (4.10×) | 0.111 (9.04×) | 0.075 (13.39×) | 248.7 MiB | **1.53 dB** | **0.91 Hz** |
| **P-Run Balanced (Int)** | **121.13 MiB** | **39.9 ms** | 0.237 (4.23×) | 0.110 (9.09×) | 0.073 (13.66×) | 224.6 MiB | **1.81 dB** | **0.91 Hz** |
| **P-Run Compact (Int)** | **116.20 MiB** | **38.4 ms** | **0.219 (4.56×)** | **0.101 (9.86×)** | **0.069 (14.50×)** | **220.7 MiB** | **1.99 dB** | **0.91 Hz** |
| **P-Run Nano (Int)** | **93.60 MiB** | **29.8 ms** | 0.238 (4.20×) | 0.110 (9.13×) | 0.073 (13.76×) | **198.5 MiB** | 4.69 dB | 9.32 Hz |

Peak RAM is OS `PeakWorkingSetSize` measured in-process for each runtime (`ONNX` includes CPython + NumPy + ORT). Acoustic error is measured over 497 phonemes against the FP32 reference. Streaming on 8 threads reaches **210 ms TTFA** (`chunk_frames = 10`, Compact Int, `236.5 MiB` Peak RAM).

---

### Supertonic 3 — Native CPU vs ONNX Runtime

AMD Ryzen 9 5950X · Windows 11 · CPU only · 8 denoising steps · voice `M1` · speed `1.05` · seed `42` · median of 5 timed runs after 2 warmups.

#### Single-thread CPU (physical-core mask `0x04`)

Text columns show median milliseconds / RTF.

| Configuration | Model size | Peak RAM | Short | Medium | Long |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Supertonic 3 FP32 ONNX | 380.19 MiB | 594.07 MiB | 1,384.3 / 0.352 | 2,777.5 / 0.313 | 5,799.4 / 0.323 |
| robbiemed INT8 ONNX | 178.82 MiB | 394.27 MiB | 1,118.7 / 0.285 | 2,149.1 / 0.242 | 4,430.3 / 0.246 |
| **P-Run Compact W4A8 Asym** | **78.11 MiB** | **130.75 MiB** | **771.8 / 0.196** | **1,636.4 / 0.184** | **3,601.9 / 0.200** |
| **P-Run Small W4A8 Asym** | **70.70 MiB** | **123.33 MiB** | **767.6 / 0.195** | **1,630.1 / 0.183** | **3,625.0 / 0.202** |

#### Four-thread CPU (physical-core mask `0x55`)

| Configuration | Model size | Peak RAM | Short | Medium | Long |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Supertonic 3 FP32 ONNX | 380.19 MiB | 597.58 MiB | 838.0 / 0.213 | 1,457.7 / 0.164 | 2,851.7 / 0.159 |
| robbiemed INT8 ONNX | 178.82 MiB | 397.55 MiB | 563.3 / 0.143 | 866.2 / 0.097 | 1,519.7 / 0.085 |
| **P-Run Compact W4A8 Asym** | **78.11 MiB** | **131.03 MiB** | **256.1 / 0.065** | **513.3 / 0.058** | **1,356.6 / 0.075** |
| **P-Run Small W4A8 Asym** | **70.70 MiB** | **123.69 MiB** | **248.3 / 0.063** | **520.0 / 0.059** | **1,339.6 / 0.074** |

#### Relative efficiency (Supertonic 3)

| CPU threads | P-Run profile | Speed vs FP32 | Speed vs INT8 | Size / RAM vs FP32 | Size / RAM vs INT8 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Compact | 1.79× / 1.70× / 1.61× | 1.45× / 1.31× / 1.23× | 79.5% / 78.0% | 56.3% / 66.8% |
| 1 | Small | 1.80× / 1.70× / 1.60× | 1.46× / 1.32× / 1.22× | 81.4% / 79.2% | 60.5% / 68.7% |
| 4 | Compact | 3.27× / 2.84× / 2.10× | 2.20× / 1.69× / 1.12× | 79.5% / 78.1% | 56.3% / 67.0% |
| 4 | Small | 3.37× / 2.80× / 2.13× | 2.27× / 1.67× / 1.13× | 81.4% / 79.3% | 60.5% / 68.9% |

The Supertonic 3 comparison is a recorded Ryzen 9 5950X series from an earlier engine snapshot with ONNX Runtime 1.32.0 CPUExecutionProvider. The native timings and package sizes in those tables describe the original benchmark inputs. Current downloadable PRK sizes and digests are listed below. [Methodology and raw data](benchmarks/README.md)

---

### WebAssembly — Browser & Node.js

#### HolosTTS Compact in WASM (`p-run v0.1.0-alpha`, Node.js 22 / V8)

Ukrainian test utterance (`5.47 s` audio, `Speaker_84`, integer W4A8/W8A7 backend, median of 3 runs after 1 warmup, `holostts-compact.prk`).

| WASM binary | Threads | Load | Batch synthesis | RTF (×RT) | Streaming TTFA | WASM linear memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `p-run-relaxed-simd.wasm` | 1 | 17.9 ms | 4,827 ms | 0.882 (1.13×) | 1,673 ms | 184.9 MiB |
| **`p-run-relaxed-simd-threads.wasm`** | **4** | **14.3 ms** | **2,029 ms** | **0.371 (2.70×)** | **995 ms** | **200.6 MiB** |

#### Supertonic 3 Compact on Safari (iPhone & Apple Silicon)

**Pre-release measurements (`34b11cb`).** Compact · W4A8 Sym · WASM SIMD128 · median of 5 runs after 2 warmups (`3.93 s` short fixture). Final Safari timings on `v0.1.0-alpha` are pending.

| Device | Steps | Short synthesis, 1t → 4t | Short speedup | 4t short RTF | Streaming first PCM, 1t → 4t |
| --- | ---: | ---: | ---: | ---: | ---: |
| iPhone Safari | 5 | 2,317 → **1,796 ms** | **1.29×** | 0.457 | 1,237 → **730 ms** |
| iPhone Safari | 8 | 3,336 → **2,648 ms** | **1.26×** | 0.674 | 1,722 → **1,111 ms** |
| MacBook Pro (2020, M1, 8 GB) · Safari | 5 | 3,990 → **1,625 ms** | **2.45×** | 0.414 | 1,649 → **669 ms** |
| MacBook Pro (2020, M1, 8 GB) · Safari | 8 | 5,906 → **2,380 ms** | **2.48×** | 0.606 | 2,440 → **991 ms** |

On the `17.98 s` fixture at 5 steps, 4 threads were **1.70× faster on iPhone** and **2.49× faster on Mac**. Short-fixture WASM linear memory was `91.88 MiB` at 1t and `107.63 MiB` at 4t. [Browser benchmark protocol and raw samples](benchmarks/README.md#browser-device-benchmarks)

---

### Modular Build Sizes (`p-run v0.1.0-alpha`)

Compile only what you ship via Cargo features — zero duplicated runtime code:

| Target | Universal (default) | Supertonic-only | Holos-only |
| --- | ---: | ---: | ---: |
| Native CLI (`p-run`) | 1,071.5 KiB | 749.5 KiB (−30.1%) | **623.0 KiB (−41.9%)** |
| WASM `simd128` (1t) | 615.0 KiB | 414.6 KiB (−32.6%) | **290.0 KiB (−52.8%)** |
| WASM `relaxed-simd` (1t) | 635.8 KiB | 419.7 KiB (−34.0%) | **305.6 KiB (−51.9%)** |
| WASM `simd128-threads` (4t) | 650.1 KiB | 432.0 KiB (−33.6%) | **313.6 KiB (−51.8%)** |
| WASM `relaxed-simd-threads` (4t) | 672.1 KiB | 437.6 KiB (−34.9%) | **330.0 KiB (−50.9%)** |

---

### Listen to the same phrase

All three samples say “Привіт, світе! Сьогодні чудовий день.” (`M1`, 8 steps, speed 1.05, seed 42, 4-thread CPU run):
[Original FP32 ONNX](docs/audio/original-fp32.wav?raw=true) · [robbiemed INT8 ONNX](docs/audio/robbiemed-int8.wav?raw=true) · [P-Run Compact W4A8 Asym](docs/audio/p-run-compact-w4a8.wav?raw=true)

W4A8 accelerates eligible layers and can change pronunciation, timing, or prosody; automated spectral and transcript checks supplement direct listening. [Quantization and quality checks](docs/quantization.md#audio-quality)

---

## Quick Start

### CLI

Requires stable Rust 1.88+.

```sh
git clone https://github.com/314rock/P-Run.git
cd P-Run

# Supertonic 3 (multilingual, 44.1 kHz)
curl -fL -o supertonic-3-compact.prk "https://huggingface.co/314rock/supertonic-3-prk/resolve/01b3645b77d22abbe96d25c3e6b66697326eca56/supertonic-3-compact.prk"
cargo run --release -- supertonic-3-compact.prk en M1 speech.wav "Hello from P-Run." --threads 4 --backend integer

# HolosTTS (Ukrainian, 24 kHz, built-in ipa-uk G2P)
curl -fL -o holostts-compact.prk "https://huggingface.co/314rock/holostts-prk/resolve/3b553a1d6e5661bd0ff96d9569c246a19f427d87/holostts-compact.prk"
cargo run --release -- holostts-compact.prk uk Speaker_84 uk.wav "Привіт із P-Run!" --threads 4 --backend integer

# Inspect PRK metadata (architecture, voices, 314rock author tag)
cargo run --release -- supertonic-3-compact.prk --info
```

Build specialized single-architecture binaries or WASM bundles:

```sh
cargo build --release                                                # Universal (default)
cargo build --release --no-default-features --features supertonic    # Supertonic 3 only
cargo build --release --no-default-features --features holos         # HolosTTS only
python scripts/build-web.py --variant universal                      # or supertonic / holos
```

### Rust API (`p-run` / `use p_run`)

Create one persistent `Session` per stream and reuse it across requests. The C ABI builds with `--features c-api` ([C header](include/p_run.h)).

```rust
use p_run::{Backend, Model, Options, Result};

fn main() -> Result<()> {
    let model = Model::load("supertonic-3-compact.prk")?;
    let mut session = model.session_with_backend(4, Backend::IntegerExperimental)?;
    let options = Options { threads: 4, ..Options::default() };
    let audio = session.synthesize("Hello from P-Run.", "en", "M1", options)?;
    println!("{} ({} samples at {} Hz)", model.architecture(), audio.samples.len(), audio.sample_rate);
    Ok(())
}
```

### Browser SDK (`@314rock/p-run`)

Smart Auto Runtime probes SIMD and thread support once and caches the winning configuration, falling back to 1 thread when `SharedArrayBuffer` / cross-origin isolation is unavailable. [Full Browser SDK & deployment guide](docs/browser.md)

```js
import { AudioStreamPlayer, PRun } from "@314rock/p-run";

const engine = new PRun();
const player = new AudioStreamPlayer();

await engine.loadProfile("compact"); // or "holos-compact"
await player.unlock();
const stream = engine.synthesizeStream("Hello from P-Run in WebAssembly.", {
    language: "en",
    voice: "M1",
    mode: "w4a8-sym",
    steps: 6,
});
await player.play(stream);
```

---

## Unified PRK v1 Models

All models ship in the **PRK v1 (`.prk`)** container (64-byte-aligned sections, exact 7-byte ASCII packager tag `314rock` = `33 31 34 72 6F 63 6B` in non-tensor metadata, original upstream licenses preserved).

### Supertonic 3 (`314rock/supertonic-3-prk` · 31 languages · 10 voices · 44.1 kHz)

| Profile | File | Size | Compute modes |
| --- | --- | ---: | --- |
| Small | `supertonic-3-small.prk` | 70.70 MiB | Float, W4A8 Asym, W4A8 Sym |
| **Compact (default)** | **`supertonic-3-compact.prk`** | **78.11 MiB** | Float, W4A8 Asym, W4A8 Sym |
| Balanced | `supertonic-3-balanced.prk` | 99.73 MiB | Float, W4A8 Asym, W4A8 Sym |
| INT8 | `supertonic-3-int8.prk` | 127.73 MiB | Float |
| FP32 | `supertonic-3-fp32.prk` | 379.18 MiB | Float |

### HolosTTS (`314rock/holostts-prk` · Ukrainian · 27 voices · 24 kHz)

In the browser, HolosTTS integer execution requires Relaxed SIMD. SIMD128 uses Float.

| Profile | File | Size | Compute modes |
| --- | --- | ---: | --- |
| Quality | `holostts-quality.prk` | 143.98 MiB | Float, Integer (W4A8/W8A7) |
| Balanced | `holostts-balanced.prk` | 121.13 MiB | Float, Integer (W4A8/W8A7) |
| **Compact (recommended)** | **`holostts-compact.prk`** | **116.20 MiB** | Float, Integer (W4A8/W8A7) |
| Small | `holostts-small.prk` | 111.57 MiB | Float, Integer (W4A8/W8A7) |
| Mini | `holostts-mini.prk` | 105.60 MiB | Float, Integer (W4A8/W8A7) |
| Nano | `holostts-nano.prk` | 93.60 MiB | Float, Integer (W4A8/W8A7) |

[Profile checksums](docs/models.md)

---

## Supported Platforms

| Target | Execution paths | Validation |
| --- | --- | --- |
| x86-64 | Scalar Float, AVX2/FMA, W4A8/W8A7 with F16C | Native unit, parity, and benchmark runs on Windows; CI on Linux |
| ARM64 | Scalar Float, NEON, asymmetric W4A8 with runtime dot-product detection | Cross-compilation checks on Linux, Windows, and iOS; native device timing pending |
| Browser WASM | SIMD128 or Relaxed SIMD, 1–4 shared-memory threads on cross-origin isolated pages | Automated kernel, golden PCM SHA-256, and SDK suites + Safari device timings |

## Philosophy

**P-Run** (**π** / `314rock` + **Run**) is built around locality, independence, minimal resource footprint, and maximum compute efficiency — zero external Rust crates, hand-tuned SIMD microkernels, arena buffer reuse, and compact `.prk` weights designed to run anywhere a CPU or browser exists.

## Documentation

- [Runtime architecture](docs/architecture.md)
- [PRK v1 and quantization](docs/quantization.md)
- [PRK profiles and published revisions](docs/models.md)
- [Browser SDK and deployment](docs/browser.md)
- [Benchmarks and reproduction](benchmarks/README.md)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

## License

The P-Run engine, CLI, C API, and browser SDK use Apache 2.0. Supertonic 3 weights and voice presets use BigScience OpenRAIL-M. HolosTTS weights and the ported `ipa-uk` phonemizer retain their respective MIT notices. [Engine license](LICENSE) · [Supertonic 3 model license](web/model-license.txt) · [Model provenance](web/model-notice.txt) · [ipa-uk license](web/ipa-uk-license.txt)
