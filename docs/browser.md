# Browser SDK (`@314rock/p-run`)

P-Run runs synthesis in a Web Worker. Smart Auto selects a supported SIMD build and can attach helper Workers for two- or four-thread synthesis. Shared-memory builds require cross-origin isolation. The demo defaults to Supertonic 3 Compact, W4A8 Sym, and six denoising steps, and also supports HolosTTS Ukrainian `.prk` profiles. HolosTTS uses Float on SIMD128 and supports integer execution on Relaxed SIMD. [Open the demo](https://314rock.github.io/P-Run/)

## Run the demo locally

From the repository root, install the same toolchains as CI, build all six WASM modules, and serve `web/`.

```sh
rustup toolchain install 1.100.0 --profile minimal --target wasm32-unknown-unknown
rustup toolchain install "$(cat scripts/wasm-nightly.txt)" --profile minimal --target wasm32-unknown-unknown --component rust-src
RUSTUP_TOOLCHAIN=1.100.0 python scripts/build-web.py --require-threads
python -m http.server --bind 127.0.0.1 --directory web 8000
```

The shared-memory builds rebuild Rust's standard library with `nightly-2026-11-29` and `rust-src`. For stable-only builds, install the `wasm32-unknown-unknown` target and pass `--no-threads`. For specialized single-architecture WASM builds, pass `--variant supertonic` or `--variant holos` (default is `universal`).

Open the page and select **Local .prk** to load an existing model. For self-hosted profiles, place the `.prk` files under `web/assets/` and run `python scripts/web-models.py` to generate the catalogue. Use HTTPS for hosted Service Worker caching; localhost also works for development. [Local demo](http://127.0.0.1:8000/) · [Export instructions](quantization.md#export-a-model)

## Use the SDK

Serve the SDK modules and the WASM variants you want to support under `assets/`. The constructor accepts `wasmBaseUrl`, `workerUrl`, and `helperWorkerUrl`. Serve module Workers as JavaScript and WASM binaries as `application/wasm`. [Package manifest](../web/package.json) · [TypeScript declarations](../web/p-run.d.mts)

Smart Auto is the default. To request a fixed single-thread build, use `new PRun({ simd: "simd128", threads: 1, autoTune: "off" })`. The thread count also accepts `2`, `4`, and `"auto"`. Read the actual configuration from the load result or `await engine.getDiagnostics()`. The experimental `"relaxed-sdot"` build requires explicit selection.

Given buttons with IDs `load`, `speak`, and `stop`, put the following code in a page module next to the SDK. Call `player.unlock()` inside the click handler so browsers that require a user gesture can start audio.

```js
import { AudioStreamPlayer, PRun } from "./p-run.mjs";

const engine = new PRun();
const player = new AudioStreamPlayer();
const load = document.querySelector("#load");
const speak = document.querySelector("#speak");
const stop = document.querySelector("#stop");
let request;

speak.disabled = true;
load.onclick = async () => {
    await engine.loadProfile("compact");
    load.disabled = true;
    speak.disabled = false;
};

speak.onclick = async () => {
    if (request) return;
    const controller = new AbortController();
    request = controller;
    try {
        await player.unlock();
        const chunks = engine.synthesizeStream("Hello, world. This speech runs locally.", {
            language: "en",
            voice: "M1",
            mode: "w4a8-sym",
            steps: 6,
            signal: controller.signal,
        });
        await player.play(chunks, { signal: controller.signal });
    } catch (error) {
        if (error.name !== "AbortError") throw error;
    } finally {
        request = undefined;
    }
};

stop.onclick = () => {
    request?.abort();
    player.stop();
};
```

`load()` also accepts a File, Blob, or URL. For URL streaming, supply the known `byteLength` or an accurate uncompressed `Content-Length`. Incoming bytes go directly into WASM linear memory. The SDK can cancel the download and releases the pending allocation on failure. `synthesize()` returns one PCM buffer. `synthesizeStream()` accepts a complete string or an iterable of text fragments. Chunks include PCM, the sample rate, and sentence pauses. Browser options include 5, 6, or 8 steps and a seed given as a nonnegative safe integer or unsigned 64-bit bigint.

One SDK instance owns one active stream. Finish or cancel it before starting another request. Playback stops immediately, and a running WASM synthesis call can be cancelled at the next chunk boundary. Call `player.dispose()` and `engine.dispose()` when the app releases them.

## Offline storage and deployment

`loadProfile()` enables the SDK's model cache (`p-run-models-v1`) by default when Cache Storage is available. The demo uses the Service Worker for the page shell and chosen model. It replaces the Worker when profiles change so only one model occupies WASM memory. The background cache write can be skipped if storage is full or cannot keep up with the stream. Browsers may evict cached data. Wait for **Cached** before relying on offline reload.

Threaded builds need cross-origin isolation and `SharedArrayBuffer`. The demo's Service Worker enables isolation on GitHub Pages and can reload the page once on the first visit. Custom hosts can serve the page with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.

Check third-party scripts, media, iframes, and model hosts against the embedder policy. Cross-origin resources need appropriate CORS or CORP headers, depending on how they are requested. COOP can break popup sign-in flows that use `window.opener`. For applications that need their existing embed or sign-in setup, use one synthesis thread. Smart Auto falls back to one thread if shared memory is unavailable.

For GitHub Pages, select **GitHub Actions** as the publishing source in the repository's Pages settings. The workflow downloads and verifies all 11 pinned PRK files, smoke-tests each on both single-thread builds, and runs the Compact PCM regression check. The site artifact contains the catalogue, six WASM modules, and demo files. The browser fetches the selected model from Hugging Face when requested. [Pages workflow](../.github/workflows/pages.yml) · [Model notice](../web/model-notice.txt)
