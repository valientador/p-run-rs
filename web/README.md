# @314rock/p-run

Zero-dependency browser SDK for **P-Run** — local neural inference in WebAssembly (Universal Supertonic 3 & HolosTTS in PRK v1 (`.prk`)) with Web Workers, SIMD128 / Relaxed SIMD / Threads, and Web Audio streaming. Includes ES modules and TypeScript declarations.

Build the WASM modules from the repository root with `python scripts/build-web.py` (or `--variant supertonic` / `--variant holos` for single-architecture builds). Serve the SDK with its `assets/` directory. Use `PRun.loadProfile()` to load a PRK model (`compact`, `holos-compact`, etc.), then pass `synthesizeStream()` to `AudioStreamPlayer`.

[Source and SDK documentation](https://github.com/314rock/P-Run) · [Live demo](https://314rock.github.io/P-Run/)
