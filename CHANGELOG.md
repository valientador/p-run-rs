# Changelog

## Unreleased

- Load PRK v1 models across the native runtime, C API, and browser SDK.
- Show the full Supertonic 3 and HolosTTS model names in the demo.
- Export Supertonic 3 directly from upstream ONNX assets into PRK v1.

## v0.1.0-alpha — 2026-12-01

- Introduced **P-Run** (`314rock/P-Run`, crate `p-run` / `p_run`, CLI `p-run`, C API `p_run_*`, browser package `@314rock/p-run`) as a standalone Rust/WASM inference engine.
- Unified all model weights under **PRK v1 (`.prk`)** (`ARCH_HOLOS_V1 = 1`, `ARCH_SUPERTONIC_V3 = 2`, exact 7-byte ASCII author tag `314rock` = `33 31 34 72 6F 63 6B`).
- Added modular Cargo feature builds (**Universal** default, **Supertonic-only**, **Holos-only**) producing WASM binaries down to **290.0 KiB** (Holos-only) and **615.0 KiB** (Universal).
- Shipped native & WASM HolosTTS runtime (Ukrainian 24 kHz, 27 voices, built-in `ipa-uk` G2P, 6×16 AVX2 Float + W4A8/W8A7 AVX2 & WASM Relaxed SIMD integer decoder, 2-tap tiled upsampler, overlapping-window streaming): **14.50× real-time** on 8 CPU threads, **20.3× faster load**, **2.47× less RAM**, and **2.70× real-time** in 4-thread WASM.
- Pinned both Hugging Face model repositories and prepared GitHub Pages to verify and serve the full 11-profile catalogue.
