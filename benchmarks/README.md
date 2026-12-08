# Benchmarks

## Native CPU comparison

The README's Supertonic 3 tables use a single archived run for all four configurations. This run used an earlier engine revision and earlier model packages. Revision IDs, checksums, and measurements are preserved in the saved results. Each engine processed the same Ukrainian, English, and German texts with voice M1, seed 42, speed 1.05, and eight denoising steps. The Windows 11 host was a Ryzen 9 5950X. Both runtimes used the same verified physical-core masks for each comparison (`0x04` and `0x55`, on one CCD). ONNX Runtime 1.32.0 used CPUExecutionProvider, sequential graph execution, and one inter-op thread. [Fixture texts](comparative-v1/dataset.json) · [Configuration](comparative-v1/config.json) · [Recorded environment](comparative-v1/results/environment.json)

The harness starts a clean process per configuration and reuses its session across the three texts. It records the first request, two warmups, and five timed repeats. A sample coefficient of variation above 10% adds five repeats and the median includes both sets. Latency includes preprocessing, all four graphs, and PCM assembly. Model loading, output file I/O, and ASR are outside the timed samples. RTF divides the median by each configuration's own PCM duration. [Raw latency and memory samples](comparative-v1/results/raw-results.json) · [Summary CSV](comparative-v1/results/summary.csv)

Peak RAM is the largest working set observed across the three texts. The ONNX process includes CPython and NumPy. Model size counts four ONNX graphs, metadata, and the M1 style for each ONNX configuration, or the full archived model package for the native Rust configuration. The latter contains all supplied voice presets. File sizes and digests are recorded separately from runtime dependencies. The robbiemed setup uses the pinned INT8 text encoder and vector estimator with the original duration predictor and vocoder. [Model manifest](comparative-v1/results/model-manifest.json)

Rust and ONNX traces recorded identical token IDs and initial latent bits for the timed inputs. Quantization and floating-point kernels can still produce distinct outputs. This comparison measures latency, working set, and file sizes on one host. Automated intelligibility spot checks from the release covered three utterances. Voice naturalness still needs listening. [Input validation](comparative-v1/results/input-validation.json)

### Earlier ONNX INT8 timing

The earlier 410.09 ms robbiemed INT8 median came from five fresh native ONNX Runtime 1.32.0 C-harness processes with prepared tokens and initial noise. The 563.3 ms in the README is the warmed four-thread median of the comparative Python harness, which times preprocessing, noise generation, the graphs, and PCM assembly under the recorded `0x55` affinity mask. The runs establish results for their respective protocols. The data do not isolate how much each protocol difference contributed. [Recorded raw results](comparative-v1/results/raw-results.json)

### Run the comparison with PRK models

This procedure measures the checked-out P-Run revision with the published PRK packages. The saved results above describe the archived setup.

Use Python 3.13 in an isolated environment on Windows x86-64, with Git, Rust, and the Hugging Face CLI. The recorded native compiler is Rust 1.100.0. The harness verifies its model inputs before timing. Run the commands from the checkout root.

```powershell
python -m pip install -r benchmarks/comparative-v1/requirements.txt huggingface_hub
hf download Supertone/supertonic-3 --revision 724fb5abbf5502583fb520898d45929e62f02c0b --include 'onnx/*' --include 'voice_styles/M1.json' --local-dir .local/assets
hf download robbiemed/supertonic-3-int8 text_encoder.onnx vector_estimator.onnx --revision 38303b5434210a3bbd1fa287ffce287e10a943b0 --local-dir .local/robbiemed
hf download 314rock/supertonic-3-prk supertonic-3-compact.prk supertonic-3-small.prk --revision 01b3645b77d22abbe96d25c3e6b66697326eca56 --local-dir web/assets

cargo +1.100.0 build --locked --release --example comparative_bench
python benchmarks/comparative-v1/run_benchmark.py --phase performance --group release --results .local/prk-cpu
python benchmarks/comparative-v1/run_benchmark.py --phase report --results .local/prk-cpu
```

Use a fresh results directory for a new run. Incomplete runs checkpoint each configuration and can resume with the same reported revision and executable digest. The HTML report opens from disk and plays the generated WAV files. The optional `quality` phase can evaluate those files with a locally staged Whisper large-v3 model. [Harness options](comparative-v1/run_benchmark.py)

## WebAssembly

The WASM A/B results use single-threaded Node.js 22.17.1 (V8 12.4) on the same desktop host, with identical model input bytes within each archived pair. There are five timed runs for Float and seven for W4A8 Sym. The two WASM variants have separate baselines. WASM linear memory is the size of the module's memory buffer.

| Workload | Latency reduction |
| --- | ---: |
| SIMD128 Float | 9.71–20.25% |
| SIMD128 W4A8 Sym | 2.75–5.28% |
| Relaxed SIMD W4A8 Sym | 1.76–5.74% |

Compact at five steps reached first PCM in 622 ms for the four-sentence SIMD128 fixture. WASM linear memory stayed flat in the five-profile validation. Node.js figures exclude browser audio scheduling, worker messaging, and device-specific runtime behavior. [SIMD128 W4A8 and streaming](wasm/simd128-w4a8.json) · [SIMD128 Float](wasm/simd128-float.json) · [Relaxed SIMD W4A8](wasm/relaxed-simd-w4a8.json) · [Profile validation](wasm/profile-validation.json)

To run a new A/B comparison, build two P-Run WebAssembly binaries with the same toolchain and feature flags. Use one directory of PRK models for both. The archived results used builds from revisions `50cb76c` and `ac985f2`. [WASM build script](../scripts/build-web.py)

```sh
node benchmarks/wasm/ab_bench.mjs --base path/to/baseline.wasm --cand path/to/candidate.wasm --models web/assets --suite full --mode sym --warmup 2 --runs 7
```

For Float or the Relaxed SIMD build, select the matching binaries and use `--suite primary` with the corresponding mode and run count.

## Browser device benchmarks

The November 29, 2026 device runs used the A–E harness at `34b11cb`, with an earlier SIMD128 baseline and pre-release WASM binaries. Each case reused a session for two warmups and five timed requests. All variants used the same Compact model bytes (81,859,450 bytes), voice M1, seed 42, speed 1.05, and the same step count within each run. The Safari exports record versions 26.5 on iPhone and 18.1.1 on a 2020 MacBook Pro with an Apple M1 and 8 GB of RAM. The exact iPhone model was unrecorded. [Benchmark harness and fixture texts](../web/bench-ab.html) · [Raw exports](wasm/browser-threads-2026-11-29.json)

| Browser | Steps | Short speedup | Medium speedup | Long speedup | Streaming speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| iPhone Safari | 5 | 1.29× | 1.48× | 1.70× | 1.72× |
| iPhone Safari | 8 | 1.26× | 1.38× | 1.61× | 1.59× |
| MacBook Pro M1 · Safari | 5 | 2.45× | 2.46× | 2.49× | 2.41× |
| MacBook Pro M1 · Safari | 8 | 2.48× | 2.50× | 2.51× | 2.47× |

Speedup is the archived baseline's 1-thread median (A) divided by the pre-release SIMD128 4-thread median (E). Batch fixtures produced 3.93 s, 9.97 s, and 17.98 s of audio. The four-sentence fixture produced 12.14 s. Streaming TTFA measures time to the first PCM chunk inside the WASM worker, before playback. The memory figures describe WASM linear memory after each fixture. Raw exports include median, P95, CV, and individual samples for each variant.

The Mac Chrome run also exercised the experimental 1-thread Relaxed SIMD dot-product build (C). At five steps its short-fixture median was 1,770 ms (RTF 0.451), compared with 3,992 ms for the 1-thread SIMD128 baseline (2.25×). The Safari runs did not expose the required Relaxed SIMD instructions.

The timed binaries predate the rollback in `ef1909e`. Batch PCM from those pre-release variants differed from the baseline. The current build is checked separately against the pinned PRK fixture. [PCM regression check](../scripts/test-wasm-pcm.mjs)
