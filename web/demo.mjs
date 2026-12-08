import { AudioStreamPlayer, clearAutoCache, PRun } from "./p-run.mjs";

const byId = (id) => document.getElementById(id);
const loadButton = byId("load-model");
const profile = byId("model-profile");
const choose = byId("choose-file");
const fileInput = byId("model-file");
const progress = byId("load-progress");
const modelStatus = byId("model-status");
const speechStatus = byId("speech-status");
const synthesize = byId("synthesize");
const replay = byId("replay");
const language = byId("language");
const voice = byId("voice");
const mode = byId("mode");
const runtimeSimd = byId("runtime-simd");
const runtimeThreads = byId("runtime-threads");
const recalibrate = byId("recalibrate");
const assets = new URL("./assets/", import.meta.url);
const models = new Map();
const sizeMiB = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });
const languages = "en uk ar bg cs da de el es et fi fr hi hr hu id it ja ko lt lv nl pl pt ro ru sk sl sv tr vi";
const names = new Intl.DisplayNames(["en"], { type: "language" });
const modeLabels = { float: "Float", "w4a8-asym": "W4A8 Asym", "w4a8-sym": "W4A8 Sym" };
const simdLabels = { simd128: "SIMD128", "relaxed-simd": "Relaxed SIMD", "relaxed-sdot": "SDOT (Exp)" };
const coiReloadKey = `p-run:coi-reload:${window.location.pathname}`;

for (const code of languages.split(" ")) language.add(new Option(names.of(code), code));
for (const group of ["M", "F"]) {
    for (let i = 1; i <= 5; i++) voice.add(new Option(group + i, group + i));
}

// Allow developer URL overrides without adding UI clutter (e.g. ?simd=simd128&threads=2).
const params = new URLSearchParams(window.location.search);
if (runtimeSimd && ["auto", "simd128", "relaxed-simd", "relaxed-sdot"].includes(params.get("simd") ?? "")) {
    runtimeSimd.value = params.get("simd");
}
if (runtimeThreads && ["auto", "1", "2", "4"].includes(params.get("threads") ?? "")) {
    runtimeThreads.value = params.get("threads");
}
const forcedAutoTuneParam = ["auto", "force", "off"].includes(params.get("autotune") ?? "")
    ? params.get("autotune")
    : null;

let engine;
let modelUrl;
let lastLoadSpec = null;
let lastLoadResult = null;
let loaded = false;
let loadingModel = false;
let streaming = false;
let streamController;
let clip;
let coiState = {
    isolated: Boolean(window.crossOriginIsolated),
    reloaded: false,
    reloadSkipped: false,
};
const player = new AudioStreamPlayer({ onStateChange: () => updateControls() });

function readReloadGuard() {
    try {
        return window.sessionStorage.getItem(coiReloadKey);
    } catch {
        return "unavailable";
    }
}

function writeReloadGuard(value) {
    try {
        if (value === null) window.sessionStorage.removeItem(coiReloadKey);
        else window.sessionStorage.setItem(coiReloadKey, value);
        return true;
    } catch {
        return false;
    }
}

async function enableOfflineAndIsolation() {
    if (window.crossOriginIsolated) {
        writeReloadGuard(null);
        coiState.isolated = true;
    }
    if (!navigator.serviceWorker) return;
    await navigator.serviceWorker.register("./sw.js", { updateViaCache: "none" });
    if (!navigator.serviceWorker.controller) {
        await new Promise((resolve) => {
            const timer = setTimeout(done, 4_000);
            function done() {
                clearTimeout(timer);
                navigator.serviceWorker.removeEventListener("controllerchange", done);
                resolve();
            }
            navigator.serviceWorker.addEventListener("controllerchange", done);
        });
    }
    // Single guarded reload so sw.js COOP/COEP headers take effect on static hosts (e.g. GitHub Pages)
    // without ever entering a reload loop when isolation is unavailable.
    if (window.isSecureContext && !window.crossOriginIsolated && navigator.serviceWorker.controller) {
        const guard = readReloadGuard();
        if (!guard) {
            if (writeReloadGuard(String(Date.now()))) {
                coiState.reloaded = true;
                window.location.reload();
                await new Promise(() => {});
            }
        } else {
            coiState.reloadSkipped = true;
        }
    }
    coiState.isolated = Boolean(window.crossOriginIsolated);
}

const offline = enableOfflineAndIsolation().catch(() => {});

async function hasOfflineModel(url) {
    try {
        const response = await window.caches?.match(url.href);
        return Boolean(response);
    } catch {
        return false;
    }
}

function showCached(url) {
    if (!loaded || url !== modelUrl) return;
    modelStatus.dataset.state = "cached";
    status(modelStatus, "Cached");
}

navigator.serviceWorker?.addEventListener("message", ({ data }) => {
    if (data?.type === "model-cached") showCached(data.url);
});

function status(node, text, error = false) {
    node.textContent = text;
    node.toggleAttribute("data-error", error);
}

function isPlaying() {
    return player.state !== "idle";
}

function selectedRuntimeConfig() {
    const simd = runtimeSimd?.value || "auto";
    const rawThreads = runtimeThreads?.value || "auto";
    const threads = rawThreads === "auto" ? "auto" : Number(rawThreads);
    return { simd, threads };
}

function updateControls() {
    const busy = loadingModel || streaming;
    profile.disabled = loadButton.disabled = busy || !models.size;
    choose.disabled = busy;
    if (runtimeSimd) runtimeSimd.disabled = busy;
    if (runtimeThreads) runtimeThreads.disabled = busy;
    if (recalibrate) recalibrate.disabled = busy;
    const stoppable = streaming || isPlaying();
    synthesize.disabled = !loaded || loadingModel;
    synthesize.textContent = stoppable ? "Stop" : "Speak";
    replay.disabled = !clip || busy || isPlaying();
}

function formatMiB(bytes) {
    return `${sizeMiB.format(bytes / 2 ** 20)} MiB`;
}

function formatBuildLabel(simd, threads) {
    const base = simdLabels[simd] ?? simd ?? "SIMD128";
    return `${base} · ${threads}t`;
}

function formatRuntimeSource(autoTune) {
    if (!autoTune) return "Manual";
    if (autoTune.source === "cache") return "Auto (cached)";
    if (autoTune.source === "calibrated") return `Auto (${autoTune.durationMs.toFixed(0)} ms)`;
    if (autoTune.source === "fallback") return "Fallback";
    return "Manual";
}

async function loadCatalogue() {
    try {
        const response = await fetch(new URL("models.json", assets));
        if (!response.ok) throw new Error("Model catalogue unavailable.");
        const catalogue = await response.json();
        for (const model of catalogue) models.set(model.id, model);
        profile.replaceChildren(...catalogue.map((model) =>
            new Option(`${model.name} · ${Math.round(model.bytes / 2 ** 20)} MiB`, model.id),
        ));
        profile.value = models.has("compact") ? "compact" : catalogue[0]?.id ?? "";
    } catch {
        if (!loadingModel && !loaded) status(modelStatus, "Model list unavailable. Open a local .prk file.", true);
    } finally {
        updateControls();
    }
}

function stop() {
    if (streamController) {
        const ctrl = streamController;
        streamController = undefined;
        ctrl.abort();
    }
    player.stop();
    updateControls();
}

function showMemory(bytes) {
    byId("memory").textContent = `${(bytes / 2 ** 20).toFixed(2)} MiB`;
}

function clearResults() {
    clip = undefined;
    player.clearRetainedAudio();
    stop();
    for (const id of [
        "build", "load-ms", "ttfa-ms", "runtime-source",
        "synthesis-ms", "synthesis-kind", "synthesis-mode", "duration", "rtf", "memory",
    ]) {
        const el = byId(id);
        if (el) el.textContent = "—";
    }
    status(speechStatus, "");
}

async function load(source, name, cacheUrl, { autoTuneOverride = null, modelId = null } = {}) {
    if (loadingModel || streaming) return;
    loadingModel = true;
    loaded = false;
    lastLoadSpec = { source, name, cacheUrl, modelId };
    const url = source instanceof Blob ? undefined : source.url;
    modelUrl = url?.href;
    clearResults();
    engine?.dispose();
    engine = undefined;
    lastLoadResult = null;
    progress.hidden = false;
    progress.removeAttribute("value");
    modelStatus.dataset.state = "loading";
    modelStatus.title = name;
    status(modelStatus, "Loading…");
    updateControls();
    try {
        if (url) await offline;
        const { simd, threads } = selectedRuntimeConfig();
        const effectiveAutoTune = autoTuneOverride ?? forcedAutoTuneParam ?? "auto";
        engine = new PRun({
            simd,
            threads,
            autoTune: effectiveAutoTune,
            initialMode: mode.value,
        });
        // Demo offline storage is handled by sw.js, so keep SDK cache off to avoid storing two copies.
        const result = await engine.load(source, {
            cache: false,
            modelId: modelId ?? undefined,
            initialMode: mode.value,
            onProgress({ loadedBytes, totalBytes }) {
                progress.max = totalBytes;
                progress.value = loadedBytes;
                const message = `Loading ${Math.floor(100 * loadedBytes / totalBytes)}%`;
                if (modelStatus.textContent !== message) modelStatus.textContent = message;
            },
        });
        lastLoadResult = result;
        loaded = true;
        const supported = new Set(result.capabilities?.supportedModes ?? ["float", "w4a8-asym", "w4a8-sym"]);
        for (const option of mode.options) option.disabled = !supported.has(option.value);
        if (!supported.has(mode.value)) mode.value = "float";
        const modelVoices = result.capabilities?.voices;
        if (Array.isArray(modelVoices) && modelVoices.length > 0) {
            const prevVoice = voice.value;
            voice.replaceChildren(...modelVoices.map((v) => new Option(v, v)));
            voice.value = modelVoices.includes(prevVoice) ? prevVoice : modelVoices[0];
            if (result.capabilities?.sampleRate === 24000 && modelVoices[0].startsWith("Speaker_")) {
                language.value = "uk";
                const textEl = byId("speech-text");
                if (textEl && textEl.value.trim() === "Hello, world! Today is a beautiful day.") {
                    textEl.value = "Сього\u0301дні вра\u0301нці над мі\u0301стом пройшо\u0301в си\u0301льний дощ, і ву\u0301лиці ще до\u0301вго залиша\u0301лися мо\u0301крими.";
                }
            }
        }
        modelStatus.dataset.state = "ready";
        status(modelStatus, "Ready");
        if (cacheUrl) hasOfflineModel(cacheUrl).then((cached) => { if (cached) showCached(url.href); });
        const buildEl = byId("build");
        buildEl.textContent = formatBuildLabel(result.simd, result.threads);
        buildEl.title = result.autoTune?.reason || "";
        byId("load-ms").textContent = `${result.loadMs.toFixed(0)} ms`;
        const sourceEl = byId("runtime-source");
        if (sourceEl) sourceEl.textContent = formatRuntimeSource(result.autoTune);
        showMemory(result.linearMemoryBytes);
    } catch (error) {
        engine?.dispose();
        engine = undefined;
        delete modelStatus.dataset.state;
        status(modelStatus, `Model load failed. ${error.message}`, true);
    } finally {
        progress.hidden = true;
        loadingModel = false;
        updateControls();
    }
}

loadCatalogue();

loadButton.addEventListener("click", () => {
    const model = models.get(profile.value);
    if (!model || loadingModel || streaming) return;
    if (model.id === "fp32" && !window.confirm(
        `Load FP32 (${formatMiB(model.bytes)})? It uses a lot of memory and may reload the tab on a phone.`,
    )) return;
    const cacheUrl = new URL(model.file, assets);
    cacheUrl.searchParams.set("v", model.sha256);
    const url = model.url ? new URL(model.url) : cacheUrl;
    url.search = cacheUrl.search;
    load({ url, byteLength: model.bytes }, model.name, cacheUrl, { modelId: model.id });
});

choose.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    if (file) load(file, file.name);
    fileInput.value = "";
});

recalibrate?.addEventListener("click", () => {
    if (loadingModel || streaming) return;
    clearAutoCache();
    if (runtimeSimd) runtimeSimd.value = "auto";
    if (runtimeThreads) runtimeThreads.value = "auto";
    if (lastLoadSpec) {
        load(lastLoadSpec.source, lastLoadSpec.name, lastLoadSpec.cacheUrl, {
            autoTuneOverride: "force",
            modelId: lastLoadSpec.modelId,
        });
    } else {
        status(modelStatus, "Auto cache cleared. Load a model to recalibrate.");
    }
});

// Reload cleanly with new manual runtime selection only when idle (never during active synthesis).
for (const control of [runtimeSimd, runtimeThreads]) {
    control?.addEventListener("change", () => {
        if (loadingModel || streaming || !loaded || !lastLoadSpec) return;
        load(lastLoadSpec.source, lastLoadSpec.name, lastLoadSpec.cacheUrl, {
            modelId: lastLoadSpec.modelId,
        });
    });
}

byId("synthesis-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (streaming || isPlaying()) {
        stop();
        return;
    }
    if (!loaded || loadingModel) return;
    streaming = true;
    clip = undefined;
    streamController = new AbortController();
    updateControls();
    status(speechStatus, "Synthesizing…");
    try {
        // Unlock audio from the click handler before waiting for the worker.
        player.unlock().catch(() => {});
        let chunkCount = 0;
        let totalSynthMs = 0;
        let totalAudioSec = 0;
        let firstKind = false;
        let firstTtfaMs = 0;
        const selectedMode = mode.value;
        const selectedSteps = Number(byId("steps").value);

        const playback = await player.play(
            engine.synthesizeStream(byId("speech-text").value, {
                language: language.value,
                voice: voice.value,
                mode: selectedMode,
                steps: selectedSteps,
                signal: streamController.signal,
            }),
            {
                signal: streamController.signal,
                retainAudio: true,
                onChunk(chunk) {
                    if (chunk.chunkIndex === 0) {
                        firstKind = chunk.first;
                        firstTtfaMs = chunk.ttfaMs;
                    }
                    chunkCount += 1;
                    totalSynthMs += chunk.synthesisMs;
                    totalAudioSec += chunk.duration;
                    byId("synthesis-ms").textContent = `${totalSynthMs.toFixed(0)} ms`;
                    const ttfaEl = byId("ttfa-ms");
                    if (ttfaEl) ttfaEl.textContent = `${firstTtfaMs.toFixed(0)} ms`;
                    byId("synthesis-kind").textContent = firstKind ? "First" : "Repeat";
                    byId("synthesis-mode").textContent = `${modeLabels[chunk.mode]} / ${chunk.steps}`;
                    byId("duration").textContent = `${totalAudioSec.toFixed(2)} s`;
                    byId("rtf").textContent = (totalSynthMs / (totalAudioSec * 1000)).toFixed(3);
                    if (chunk.simd && chunk.threads) {
                        byId("build").textContent = formatBuildLabel(chunk.simd, chunk.threads);
                    }
                    showMemory(chunk.linearMemoryBytes);
                    status(speechStatus, chunk.isLast ? "" : "Speaking…");
                },
            },
        );

        if (playback.audio) {
            clip = playback.audio;
            if (!playback.played) status(speechStatus, "Tap Replay to play.");
            else status(speechStatus, "");
        }
    } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError") {
            status(speechStatus, "Stopped.");
        } else {
            status(speechStatus, error.message, true);
        }
    } finally {
        streamController = undefined;
        streaming = false;
        updateControls();
    }
});

replay.addEventListener("click", async () => {
    try {
        if (!await player.unlock()) throw new Error("Web Audio could not start.");
        if (clip && !loadingModel && !streaming) {
            status(speechStatus, "");
            await player.play(clip);
        }
    } catch (error) {
        status(speechStatus, `Playback failed. ${error.message}`, true);
    }
});

// Read-only diagnostic hook for developers and automated verification.
window.__prunDemo = {
    get engine() { return engine; },
    get lastLoadResult() { return lastLoadResult; },
    get coiState() { return { ...coiState, isolated: Boolean(window.crossOriginIsolated) }; },
    getDiagnostics: () => (engine ? engine.getDiagnostics() : Promise.resolve(null)),
};
