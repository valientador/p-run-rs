# Contributing

Use stable Rust 1.88 or later for native builds, Python 3 for the build scripts, and Node.js 22 for the WASM and SDK tests. P-Run has zero third-party Rust dependencies. Keep downloaded weights, generated WASM, and local benchmark output out of commits. The three short listening examples live under `docs/audio/`. [Supertonic 3 PRK weights](https://huggingface.co/314rock/supertonic-3-prk) · [HolosTTS PRK weights](https://huggingface.co/314rock/holostts-prk)

## Local checks

From the repository root, run the native and browser checks below. The ignored model tests use a real Compact PRK file.

```sh
cargo test --locked --release
cargo test --locked --release --no-default-features --features supertonic
cargo test --locked --release --no-default-features --features holos
PRUN_TEST_MODEL=web/assets/supertonic-3-compact.prk cargo test --locked --release -- --ignored
node --test scripts/test-web.mjs
```

On PowerShell, set `$env:PRUN_TEST_MODEL = (Resolve-Path "web/assets/supertonic-3-compact.prk").Path` before running the ignored Rust test command.

Use the same stable WASM toolchain as CI and the pinned Nightly with `rust-src`. The following block uses a POSIX shell. In PowerShell, set `$env:RUSTUP_TOOLCHAIN` and `$env:RUSTFLAGS` for the corresponding commands. [Browser toolchains](docs/browser.md#run-the-demo-locally)

```sh
rustup toolchain install 1.100.0 --profile minimal --target wasm32-unknown-unknown
rustup toolchain install "$(cat scripts/wasm-nightly.txt)" --profile minimal --target wasm32-unknown-unknown --component rust-src
export RUSTUP_TOOLCHAIN=1.100.0
python scripts/build-web.py --require-threads
RUSTFLAGS="-C target-feature=+simd128" cargo rustc --release --target wasm32-unknown-unknown --target-dir target/test-simd128 --lib --crate-type=cdylib --features c-api,wasm-kernel-tests
RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo rustc --release --target wasm32-unknown-unknown --target-dir target/test-relaxed --lib --crate-type=cdylib --features c-api,wasm-kernel-tests
node --test scripts/test-wasm-kernels.mjs
node --test scripts/test-wasm-pcm.mjs
```

The PCM test uses `web/assets/supertonic-3-compact.prk` or `PRUN_PCM_MODEL`. The fixture pins the golden SIMD128 Float32 PCM by SHA-256 across Float, W4A8 Asym, and W4A8 Sym on one, two, and four active threads. Relaxed SIMD is compared to the verified SIMD128 PCM using per-mode peak absolute error and relative RMS limits. A same-length corrupted sample is checked to ensure both assertions reject it. Review intentional PCM changes before updating the fixture. [PCM fixture and limits](scripts/fixtures/wasm-pcm.json)

GitHub CI also checks scalar WASM, ARM64 C API, and all three Cargo feature variants. [CI](.github/workflows/ci.yml) · [Pages checks](.github/workflows/pages.yml)

For inference changes, use matched model bytes, text, seed, and steps to check PCM and compare timing and memory. Document any numerical tolerance and report where the measurements ran. For public API changes, update the relevant example, TypeScript declarations, or C header. [Benchmark protocols](benchmarks/README.md)
