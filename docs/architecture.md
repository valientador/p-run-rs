# Runtime architecture

P-Run evaluates neural TTS architectures with a zero-dependency Rust runtime supporting both **Supertonic 3** (4 exported ONNX graphs, 44.1 kHz) and **HolosTTS** (built-in `ipa-uk` G2P, transformer encoder/prosody, ISTFTNet generator, 24 kHz) from the unified **PRK v1 (`.prk`)** container. [PRK v1 and quantization](quantization.md)

1. Text is cleaned and normalized with the model's Unicode tables, tagged with the selected language, and converted to token IDs. The duration predictor estimates audio length. The core applies a few fixed text substitutions. Applications can expand numbers, dates, and abbreviations before synthesis.
2. The text encoder produces conditioning. The vector estimator denoises a seeded latent using the configured number of steps and the model's existing schedule.
3. The vocoder converts the latent to mono PCM. The supplied Supertonic 3 bundle uses 44.1 kHz.

A `Model` owns immutable package bytes, which are shared by its sessions. Each `Session` reuses scratch storage, tensor metadata, and output buffers. Native sessions can retain a per-worker spin-then-park thread pool. Dispatch partitions the output into disjoint ranges and waits for workers before returning. In the browser, a synthesis Worker coordinates any helper Workers attached to the same WASM linear memory.

The runtime selects CPU/SIMD kernels at execution time on native targets. Cache-tiled convolution and packed matrix multiplication reuse input panels. Eligible x86-64 paths use AVX2/FMA, with F16C where required. ARM64 uses NEON and detects dot-product support at runtime. Browser/WASM builds select the supported instruction set before loading the model.

Batch synthesis returns PCM borrowed from the session. Streaming yields sentence-aware chunks, keeps the RNG state across their boundaries, and smooths interior PCM edges. The next request can reuse the session after the stream ends or is closed. The C header defines model, session, PCM, and stream lifetimes. [Rust API](../src/lib.rs) · [C ABI](../include/p_run.h) · [Browser SDK](browser.md)
