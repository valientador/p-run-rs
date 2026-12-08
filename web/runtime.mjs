import { cachedModelFetch } from "./cache.mjs";
import {
    calibrateRuntime,
    DEFAULT_CALIBRATION_BUDGET_MS,
    detectCapabilities,
    maxSafeThreadsForCapabilities,
    RUNTIME_VERSION,
    supportsSharedWasmMemory,
} from "./auto.mjs";

export { detectCapabilities, supportsSharedWasmMemory, RUNTIME_VERSION };

const backends = { float: 0, "w4a8-asym": 1, "w4a8-sym": 2 };
const validSteps = [5, 6, 8];
const validThreads = ["auto", 1, 2, 4];
const maxU64 = 0xffff_ffff_ffff_ffffn;
const encoder = new TextEncoder();
const decoder = new TextDecoder();
const optionsBytes = 24;
const pcmViewBytes = 12;
const streamChunkBytes = 24;
const workerStackBytes = 256 * 1024;
const sharedMaxPages = 16384; // 1 GiB matching --max-memory=1073741824

function abortError() {
    return new DOMException("The P-Run operation was aborted.", "AbortError");
}

function throwIfAborted(signal) {
    if (signal?.aborted) throw abortError();
}

export function normalizeSynthesisOptions({
    language = "uk",
    voice = "M1",
    mode = "float",
    steps = 8,
    speed = 1.05,
    seed = 42,
} = {}) {
    if ([language, voice].some((value) => typeof value !== "string" || !value || value.includes("\0"))) {
        throw new TypeError("Provide valid language and voice strings.");
    }
    if (typeof mode !== "string" || !Object.hasOwn(backends, mode)) {
        throw new TypeError("Unknown synthesis mode.");
    }
    if (!validSteps.includes(steps)) throw new TypeError("Choose 5, 6 or 8 denoising steps.");
    if (typeof speed !== "number" || !Number.isFinite(Math.fround(speed)) || Math.fround(speed) <= 0) {
        throw new TypeError("Provide a synthesis speed that rounds to a finite positive float32.");
    }
    let normalizedSeed;
    if (typeof seed === "number") {
        if (!Number.isSafeInteger(seed) || seed < 0) {
            throw new TypeError("Provide a non-negative safe integer or uint64 bigint seed.");
        }
        normalizedSeed = BigInt(seed);
    } else if (typeof seed === "bigint") {
        if (seed < 0n || seed > maxU64) {
            throw new TypeError("Seed bigint must be within the unsigned 64-bit integer range.");
        }
        normalizedSeed = seed;
    } else {
        throw new TypeError("Provide a non-negative safe integer or uint64 bigint seed.");
    }
    return { language, voice, mode, steps, speed, seed: normalizedSeed };
}

export function resolveThreadCount(requested = 1, env = null) {
    if (!validThreads.includes(requested)) {
        throw new TypeError("Choose 1, 2, 4 or \"auto\" threads.");
    }
    if (requested === 1) return 1;
    const caps = env ?? detectCapabilities();
    const maxThreads = maxSafeThreadsForCapabilities(caps);
    if (maxThreads <= 1) return 1;
    if (requested === "auto") return maxThreads;
    return Math.min(requested, maxThreads);
}

async function instantiate(url, signal) {
    throwIfAborted(signal);
    const response = await fetch(url, signal ? { signal } : undefined);
    if (!response.ok) throw new Error(`WASM request failed (HTTP ${response.status}).`);
    if (response.headers.get("Content-Type") !== "application/wasm") {
        // Static hosts can serve a valid WASM binary with a generic MIME type.
        return WebAssembly.instantiateStreaming(new Response(response.body, {
            headers: { "Content-Type": "application/wasm" },
        }));
    }
    return WebAssembly.instantiateStreaming(response);
}

async function compileThreaded(url, signal) {
    throwIfAborted(signal);
    const response = await fetch(url, signal ? { signal } : undefined);
    if (!response.ok) throw new Error(`WASM request failed (HTTP ${response.status}).`);
    let module;
    if (typeof WebAssembly.compileStreaming === "function") {
        const wasmResponse = response.headers.get("Content-Type") === "application/wasm"
            ? response
            : new Response(response.body, { headers: { "Content-Type": "application/wasm" } });
        module = await WebAssembly.compileStreaming(wasmResponse);
    } else {
        module = await WebAssembly.compile(await response.arrayBuffer());
    }
    const memory = new WebAssembly.Memory({ initial: 256, maximum: sharedMaxPages, shared: true });
    const instance = new WebAssembly.Instance(module, { env: { memory } });
    if (typeof instance.exports.p_run_wasm_threads_supported !== "function"
        || instance.exports.p_run_wasm_threads_supported() !== 1) {
        throw new Error("The WASM binary does not support shared-memory threads.");
    }
    return {
        exports: { ...instance.exports, memory },
        module,
        memory,
    };
}

async function openWasm(urls, preference, requestedThreads = 1, capabilities = null, signal = null) {
    const caps = capabilities ?? detectCapabilities();
    if (!caps.simd128) throw new Error("This browser does not support WebAssembly SIMD128.");
    if (preference === "relaxed-simd" && !caps.relaxedSimd) {
        throw new Error("This browser does not support WebAssembly Relaxed SIMD.");
    }
    if (preference === "relaxed-sdot" && !caps.relaxedSdot) {
        throw new Error("This browser does not support WebAssembly Relaxed SIMD SDOT.");
    }

    const desiredThreads = resolveThreadCount(requestedThreads, caps);
    let fallbackReason = null;

    if (desiredThreads > 1) {
        const threadedCandidates = [];
        // Never auto-select experimental `relaxed-sdot-threads` unless explicitly requested.
        if (preference === "relaxed-sdot" && caps.relaxedSdot && urls["relaxed-sdot-threads"]) {
            threadedCandidates.push({ key: "relaxed-sdot-threads", simd: "relaxed-sdot" });
        } else if (preference === "relaxed-simd" && caps.relaxedSimd && urls["relaxed-simd-threads"]) {
            threadedCandidates.push({ key: "relaxed-simd-threads", simd: "relaxed-simd" });
        }
        if (urls["simd128-threads"]) {
            threadedCandidates.push({ key: "simd128-threads", simd: "simd128" });
        }

        for (let i = 0; i < threadedCandidates.length; i++) {
            const candidate = threadedCandidates[i];
            throwIfAborted(signal);
            try {
                const compiled = await compileThreaded(urls[candidate.key], signal);
                return {
                    exports: compiled.exports,
                    module: compiled.module,
                    memory: compiled.memory,
                    simd: candidate.simd,
                    threads: desiredThreads,
                    wasmKey: candidate.key,
                    fallbackReason: i > 0 ? fallbackReason : null,
                };
            } catch (error) {
                if (signal?.aborted || (error instanceof DOMException && error.name === "AbortError")) {
                    throw abortError();
                }
                fallbackReason = `${candidate.key}: ${error instanceof Error ? error.message : String(error)}`;
            }
        }
    }

    // Single-threaded builds (never auto-select experimental `relaxed-sdot`).
    const builds = preference === "auto"
        ? ["simd128"]
        : preference === "simd128"
            ? ["simd128"]
            : [preference, "simd128"];
    const errors = [];
    for (let i = 0; i < builds.length; i++) {
        const simd = builds[i];
        throwIfAborted(signal);
        if (!urls[simd]) {
            errors.push(`${simd}: missing URL.`);
            continue;
        }
        try {
            const { instance } = await instantiate(urls[simd], signal);
            if (typeof instance.exports.p_run_session_new_with_backend !== "function") {
                throw new Error("The WASM binary is missing the P-Run session API.");
            }
            return {
                exports: instance.exports,
                module: null,
                memory: null,
                simd,
                threads: 1,
                wasmKey: simd,
                fallbackReason: (desiredThreads > 1 || i > 0) ? (fallbackReason || errors.join(" ")) : null,
            };
        } catch (error) {
            if (signal?.aborted || (error instanceof DOMException && error.name === "AbortError")) {
                throw abortError();
            }
            errors.push(`${simd}: ${error.message}`);
        }
    }
    throw new Error(`Could not load the P-Run WASM build. ${errors.join(" ")}`);
}

async function openModel(source, signal) {
    throwIfAborted(signal);
    if (source instanceof Blob) {
        return { stream: source.stream(), size: source.size, fromCache: false, cacheCommit: Promise.resolve(false) };
    }
    let response;
    let fromCache = false;
    let cacheCommit = Promise.resolve(false);
    if (source.cache) {
        ({ response, fromCache, cacheCommit } = await cachedModelFetch(source.url, {
            signal,
            cacheKey: source.cacheKey ?? source.url,
            cacheName: source.cacheName,
            expectedBytes: source.byteLength,
        }));
    } else {
        response = await fetch(source.url, signal ? { signal } : undefined);
    }
    if (!response.ok || response.status === 206) {
        throw new Error(`Model request requires the full file (HTTP ${response.status}).`);
    }
    const encoding = response.headers.get("Content-Encoding");
    const size = source.byteLength ?? (
        !encoding || encoding === "identity" ? Number(response.headers.get("Content-Length")) : 0
    );
    return { stream: response.body, size, fromCache, cacheCommit };
}

function allocate(wasm, length) {
    const pointer = wasm.p_run_alloc(length) >>> 0;
    if (!pointer) throw new Error("Could not allocate WebAssembly memory.");
    return pointer;
}

async function streamModelFromOpen(wasm, opened, onProgress, signal, meta) {
    const { stream, size, fromCache, cacheCommit } = opened;
    if (meta) {
        meta.fromCache = fromCache;
        meta.cacheCommit = cacheCommit;
    }
    if (!stream) throw new Error("The model response has no readable body.");
    if (!Number.isSafeInteger(size) || size < 1 || size > 0x7fffffff) {
        await stream.cancel().catch(() => {});
        throw new Error("Provide the exact model byte length or serve an uncompressed file with Content-Length.");
    }
    const reader = stream.getReader();
    let pointer = 0;
    const onAbort = () => {
        reader.cancel(abortError()).catch(() => {});
    };
    signal?.addEventListener("abort", onAbort, { once: true });
    try {
        throwIfAborted(signal);
        pointer = allocate(wasm, size);
        let received = 0;
        let announced = 0;
        onProgress(0, size);
        for (;;) {
            throwIfAborted(signal);
            const { done, value } = await reader.read();
            throwIfAborted(signal);
            if (done) break;
            if (value.byteLength > size - received) throw new Error("The model stream exceeds its expected size.");
            new Uint8Array(wasm.memory.buffer, pointer + received, value.byteLength).set(value);
            received += value.byteLength;
            if (received === size || received - announced >= 1024 * 1024) {
                announced = received;
                onProgress(received, size);
            }
        }
        throwIfAborted(signal);
        if (received !== size) throw new Error(`Incomplete model file (${received} of ${size} bytes).`);
        const owned = pointer;
        pointer = 0; // p_run_init_owned consumes the buffer even if parsing fails.
        const model = wasm.p_run_init_owned(owned, size) >>> 0;
        if (!model) throw new Error("Could not read this PRK model.");
        return model;
    } catch (error) {
        await reader.cancel().catch(() => {});
        if (signal?.aborted) throw abortError();
        throw error;
    } finally {
        signal?.removeEventListener("abort", onAbort);
        reader.releaseLock();
        if (pointer) wasm.p_run_free_bytes(pointer, size);
    }
}

export async function streamModel(wasm, source, onProgress, signal, meta) {
    throwIfAborted(signal);
    const opened = await openModel(source, signal);
    return streamModelFromOpen(wasm, opened, onProgress, signal, meta);
}

function deriveModelId(source, config) {
    if (config?.modelId) return String(config.modelId);
    if (source instanceof Blob) return `blob:${source.size}`;
    if (source?.cacheKey) {
        try {
            const u = new URL(source.cacheKey);
            return `${u.pathname}:${source.byteLength ?? ""}`;
        } catch {
            return String(source.cacheKey);
        }
    }
    if (source?.url) {
        try {
            const u = new URL(source.url);
            return `${u.pathname}:${source.byteLength ?? ""}`;
        } catch {
            return String(source.url);
        }
    }
    return "default";
}

function createDirectHelperSpawner() {
    if (typeof Worker !== "function") return null;
    const groups = new Map();
    let nextToken = 1;
    const spawnList = (workerUrl, payloads) => {
        const token = nextToken++;
        const workers = [];
        const exited = [];
        try {
            for (let i = 0; i < payloads.length; i++) {
                const worker = new Worker(workerUrl, { type: "module" });
                const done = new Promise((resolve) => {
                    worker.addEventListener("message", ({ data }) => {
                        if (data?.status === "exited" || data?.status === "error") resolve(data);
                    }, { once: true });
                    worker.addEventListener("error", () => resolve({ status: "error" }), { once: true });
                });
                workers.push(worker);
                exited.push(done);
            }
            workers.forEach((worker, index) => worker.postMessage(payloads[index]));
            groups.set(token, { workers, exited });
            return token;
        } catch (error) {
            for (const w of workers) {
                try { w.terminate(); } catch {}
            }
            throw error;
        }
    };
    const releaseToken = async (token, timeoutMs = 300) => {
        const group = groups.get(token);
        if (!group) return;
        groups.delete(token);
        if (group.exited.length > 0 && timeoutMs > 0) {
            await Promise.race([
                Promise.allSettled(group.exited),
                new Promise((resolve) => setTimeout(resolve, timeoutMs)),
            ]);
        }
        for (const w of group.workers) {
            try { w.terminate(); } catch {}
        }
    };
    return {
        async spawnSession({ module, memory, helperWorkerUrl, workers }) {
            return spawnList(helperWorkerUrl, workers.map((w) => ({ module, memory, ...w })));
        },
        async releaseSession(token, { timeoutMs = 300 } = {}) {
            await releaseToken(token, timeoutMs);
        },
        async spawnProbe({ module, memory, helperWorkerUrl, helperCount }) {
            const payloads = [];
            for (let i = 0; i < helperCount; i++) {
                payloads.push({ module, memory, probe: true, workerId: i });
            }
            return spawnList(helperWorkerUrl, payloads);
        },
        async releaseProbe(token) {
            await releaseToken(token, 250);
        },
    };
}

function emptyMetrics() {
    return {
        requests: 0,
        streamRequests: 0,
        firstTtfaMs: null,
        lastTtfaMs: null,
        totalTtfaMs: 0,
        ttfaSamples: 0,
        lastSynthesisMs: null,
        totalSynthesisMs: 0,
        lastRtf: null,
        totalRtf: 0,
        peakMemoryBytes: 0,
        fallbacks: 0,
    };
}

export class Runtime {
    #wasm = null;
    #wasmKey = null;
    #wasmModule = null;
    #sharedMemory = null;
    #helperWorkerUrl = null;
    #helperSpawner = null;
    #helperToken = null;
    #helperAllocs = [];
    #simd = null;
    #threads = 1;
    #sessionThreads = 1;
    #model = 0;
    #session = 0;
    #stream = undefined;
    #mode = null;
    #hasAudio = false;
    #capabilities = null;
    #autoTune = null;
    #metrics = emptyMetrics();

    constructor({ helperSpawner = null } = {}) {
        this.#helperSpawner = helperSpawner;
    }

    #requireIdle() {
        if (this.#stream) throw new Error("Close the active synthesis stream first.");
    }

    #getSpawner() {
        return this.#helperSpawner ?? createDirectHelperSpawner();
    }

    #allocAligned(size, align = 16) {
        const a = Math.max(16, align || 16);
        const total = size + a;
        const raw = allocate(this.#wasm, total);
        const aligned = (raw + a - 1) & ~(a - 1);
        return { raw, total, aligned };
    }

    #freeHelperAllocs() {
        for (const alloc of this.#helperAllocs) {
            try { this.#wasm?.p_run_free_bytes(alloc.raw, alloc.total); } catch {}
        }
        this.#helperAllocs = [];
    }

    #releaseSessionSync() {
        if (this.#helperToken !== null) {
            throw new Error("Wait for ensureSession() before switching a threaded WASM session.");
        }
        const session = this.#session;
        this.#session = 0;
        this.#sessionThreads = 1;
        if (session) this.#wasm.p_run_session_free(session);
        this.#freeHelperAllocs();
    }

    async #releaseSession() {
        const session = this.#session;
        this.#session = 0;
        this.#sessionThreads = 1;
        const token = this.#helperToken;
        this.#helperToken = null;
        if (session) this.#wasm.p_run_session_free(session);
        if (token !== null) {
            const spawner = this.#getSpawner();
            if (spawner) {
                await spawner.releaseSession(token, { timeoutMs: 300 }).catch(() => {});
            }
        }
        this.#freeHelperAllocs();
    }

    async #releaseModel() {
        await this.#releaseSession();
        const model = this.#model;
        this.#model = 0;
        this.#capabilities = null;
        if (model) this.#wasm.p_run_free(model);
    }

    #setMode(mode) {
        if (this.#session && this.#mode === mode) return;
        this.#releaseSessionSync();
        this.#session = this.#wasm.p_run_session_new_with_backend(this.#model, 1, backends[mode]) >>> 0;
        if (!this.#session) throw new Error(`Could not start a ${mode} synthesis session.`);
        this.#sessionThreads = 1;
        this.#mode = mode;
        this.#hasAudio = false;
    }

    async #attachWorkers(signal = null) {
        if (this.#threads <= 1 || !this.#wasmModule || !this.#sharedMemory || !this.#session) {
            return;
        }
        const spawner = this.#getSpawner();
        if (!spawner) {
            this.#sessionThreads = 1;
            this.#metrics.fallbacks += 1;
            return;
        }
        const helperCount = this.#threads - 1;
        const tlsSize = this.#wasm.__tls_size ? Number(this.#wasm.__tls_size.value) : 0;
        const tlsAlign = this.#wasm.__tls_align ? Number(this.#wasm.__tls_align.value) : 16;
        const workerUrl = this.#helperWorkerUrl ?? new URL("./wasm-worker.mjs", import.meta.url).href;
        const descriptors = [];
        let spawned = false;
        try {
            for (let i = 0; i < helperCount; i++) {
                const stack = this.#allocAligned(workerStackBytes, 16);
                const stackTop = (stack.aligned + workerStackBytes) & ~15;
                this.#helperAllocs.push(stack);
                let tlsPtr = 0;
                if (tlsSize > 0) {
                    const tls = this.#allocAligned(tlsSize, tlsAlign);
                    this.#helperAllocs.push(tls);
                    tlsPtr = tls.aligned;
                }
                const handle = this.#wasm.p_run_session_worker_handle(this.#session) >>> 0;
                if (!handle) throw new Error("Failed to acquire WASM worker handle.");
                descriptors.push({ handle, stackTop, tlsPtr });
            }

            this.#helperToken = await spawner.spawnSession({
                module: this.#wasmModule,
                memory: this.#sharedMemory,
                helperWorkerUrl: workerUrl,
                workers: descriptors,
                signal,
            });
            spawned = true;
            throwIfAborted(signal);

            const deadline = performance.now() + 4000;
            while (this.#wasm.p_run_session_ready_workers(this.#session) < helperCount) {
                throwIfAborted(signal);
                if (performance.now() > deadline) break;
                await new Promise((resolve) => setTimeout(resolve, 4));
            }
            throwIfAborted(signal);
            if (this.#wasm.p_run_session_ready_workers(this.#session) === 0) {
                throw new Error("No WASM helper worker attached before the deadline.");
            }
        } catch (error) {
            if (!spawned) {
                for (const d of descriptors) {
                    try { this.#wasm.p_run_worker_handle_free?.(d.handle); } catch {}
                }
            }
            await this.#releaseSession();
            if (signal?.aborted || (error instanceof DOMException && error.name === "AbortError")) {
                throw abortError();
            }
            this.#setMode(this.#mode);
            this.#metrics.fallbacks += 1;
        }
    }

    async ensureSession(mode, signal = null) {
        if (this.#session && this.#mode === mode) return;
        this.#requireIdle();
        await this.#releaseSession();
        const threads = this.#threads > 1 && this.#wasmModule && this.#sharedMemory ? this.#threads : 1;
        this.#session = this.#wasm.p_run_session_new_with_backend(this.#model, threads, backends[mode]) >>> 0;
        if (!this.#session) throw new Error(`Could not start a ${mode} synthesis session.`);
        this.#sessionThreads = threads;
        this.#mode = mode;
        this.#hasAudio = false;
        if (threads > 1) {
            await this.#attachWorkers(signal);
        }
    }

    #activeThreads() {
        if (this.#sessionThreads <= 1 || !this.#session || typeof this.#wasm?.p_run_session_ready_workers !== "function") {
            return 1;
        }
        return 1 + (this.#wasm.p_run_session_ready_workers(this.#session) >>> 0);
    }

    #recordMetrics({ synthesisMs, rtf, memoryBytes, ttfaMs = null, isStream = false }) {
        this.#metrics.requests += 1;
        if (isStream) this.#metrics.streamRequests += 1;
        this.#metrics.lastSynthesisMs = synthesisMs;
        this.#metrics.totalSynthesisMs += synthesisMs;
        this.#metrics.lastRtf = rtf;
        this.#metrics.totalRtf += rtf;
        if (memoryBytes > this.#metrics.peakMemoryBytes) {
            this.#metrics.peakMemoryBytes = memoryBytes;
        }
        if (ttfaMs !== null) {
            if (this.#metrics.firstTtfaMs === null) this.#metrics.firstTtfaMs = ttfaMs;
            this.#metrics.lastTtfaMs = ttfaMs;
            this.#metrics.totalTtfaMs += ttfaMs;
            this.#metrics.ttfaSamples += 1;
        }
    }

    getDiagnostics() {
        const m = this.#metrics;
        return {
            runtimeVersion: RUNTIME_VERSION,
            selected: {
                simd: this.#simd,
                threads: this.#activeThreads(),
                requestedThreads: this.#threads,
                mode: this.#mode,
                source: this.#autoTune?.source ?? "manual",
                reason: this.#autoTune?.reason ?? "",
            },
            capabilities: this.#autoTune?.capabilities ?? detectCapabilities(),
            calibration: this.#autoTune ? {
                durationMs: this.#autoTune.durationMs,
                budgetMs: this.#autoTune.budgetMs,
                timedOut: this.#autoTune.timedOut,
                cacheHit: this.#autoTune.cacheHit,
                cacheKey: this.#autoTune.cacheKey,
                candidates: this.#autoTune.candidates,
            } : null,
            metrics: {
                requests: m.requests,
                streamRequests: m.streamRequests,
                firstTtfaMs: m.firstTtfaMs,
                lastTtfaMs: m.lastTtfaMs,
                avgTtfaMs: m.ttfaSamples > 0 ? m.totalTtfaMs / m.ttfaSamples : null,
                lastSynthesisMs: m.lastSynthesisMs,
                avgSynthesisMs: m.requests > 0 ? m.totalSynthesisMs / m.requests : null,
                lastRtf: m.lastRtf,
                avgRtf: m.requests > 0 ? m.totalRtf / m.requests : null,
                peakMemoryBytes: m.peakMemoryBytes,
                fallbacks: m.fallbacks,
            },
        };
    }

    async load(source, config, onProgress, signal) {
        throwIfAborted(signal);
        this.#requireIdle();
        const start = performance.now();
        await this.#releaseModel();

        const helperWorkerUrl = config.helperWorkerUrl ?? new URL("./wasm-worker.mjs", import.meta.url).href;
        this.#helperWorkerUrl = helperWorkerUrl;

        const capabilities = detectCapabilities(config.hostCapabilities);
        const requestedSimd = config.simd ?? "auto";
        const requestedThreads = config.threads ?? "auto";
        const autoTuneMode = config.autoTune ?? "auto";
        const budgetMs = config.calibrationBudgetMs ?? DEFAULT_CALIBRATION_BUDGET_MS;
        const modelId = deriveModelId(source, config);

        const availableBuilds = {
            simd128: Boolean(config.urls?.simd128),
            "relaxed-simd": Boolean(config.urls?.["relaxed-simd"]),
            "relaxed-sdot": Boolean(config.urls?.["relaxed-sdot"]),
            "simd128-threads": Boolean(config.urls?.["simd128-threads"]),
            "relaxed-simd-threads": Boolean(config.urls?.["relaxed-simd-threads"]),
            "relaxed-sdot-threads": Boolean(config.urls?.["relaxed-sdot-threads"]),
        };

        const rawSpawner = this.#getSpawner();
        const probeSpawner = rawSpawner ? {
            spawnProbe: (args) => rawSpawner.spawnProbe({ ...args, helperWorkerUrl }),
            releaseProbe: (token) => rawSpawner.releaseProbe(token),
        } : null;

        // Overlap autonomous micro-probe calibration with model fetch / cache open (zero weight duplication).
        const openPromise = openModel(source, signal);
        const tunePromise = autoTuneMode === "off"
            ? Promise.resolve({
                simd: requestedSimd === "auto" ? "simd128" : requestedSimd,
                threads: resolveThreadCount(requestedThreads, capabilities),
                source: (requestedSimd === "auto" || requestedThreads === "auto") ? "fallback" : "manual",
                reason: "auto-tune-disabled",
                durationMs: 0,
                budgetMs,
                timedOut: false,
                cacheHit: false,
                cacheKey: null,
                candidates: [],
                capabilities,
            })
            : calibrateRuntime({
                capabilities,
                availableBuilds,
                requestedSimd,
                requestedThreads,
                modelId,
                budgetMs,
                cacheMode: autoTuneMode,
                cachedDecision: config.cachedDecision ?? null,
                helperSpawner: probeSpawner,
                signal,
            });

        let opened = null;
        let tune;
        try {
            [opened, tune] = await Promise.all([openPromise, tunePromise]);
        } catch (error) {
            // Cancel any opened stream cleanly if the sibling promise failed or aborted.
            openPromise.then((o) => o?.stream?.cancel?.().catch(() => {})).catch(() => {});
            throw error;
        }

        const desiredWasmKey = tune.threads > 1 ? `${tune.simd}-threads` : tune.simd;
        if (!this.#wasm || this.#wasmKey !== desiredWasmKey) {
            this.#wasm = null;
            this.#wasmKey = null;
            this.#wasmModule = null;
            this.#sharedMemory = null;
            try {
                const wasm = await openWasm(config.urls, tune.simd, tune.threads, capabilities, signal);
                this.#wasm = wasm.exports;
                this.#wasmKey = wasm.wasmKey;
                this.#wasmModule = wasm.module;
                this.#sharedMemory = wasm.memory;
                this.#simd = wasm.simd;
                this.#threads = wasm.threads;
                if (wasm.fallbackReason) {
                    tune = {
                        ...tune,
                        simd: wasm.simd,
                        threads: wasm.threads,
                        source: "fallback",
                        reason: `wasm-fallback (${wasm.fallbackReason})`,
                    };
                    this.#metrics.fallbacks += 1;
                }
            } catch (error) {
                opened.stream?.cancel?.().catch(() => {});
                throw error;
            }
        } else {
            this.#simd = tune.simd;
            this.#threads = tune.threads;
        }

        const loadMeta = { fromCache: false, cacheCommit: Promise.resolve(false) };
        this.#model = await streamModelFromOpen(this.#wasm, opened, onProgress, signal, loadMeta);

        const sampleRate = typeof this.#wasm.p_run_model_sample_rate === "function"
            ? (this.#wasm.p_run_model_sample_rate(this.#model) >>> 0)
            : 44100;
        const supportsW4a8 = typeof this.#wasm.p_run_model_supports_w4a8 === "function"
            ? Boolean(this.#wasm.p_run_model_supports_w4a8(this.#model))
            : true;
        let voices = null;
        if (typeof this.#wasm.p_run_model_voice_count === "function"
            && typeof this.#wasm.p_run_model_voice_name === "function") {
            const count = this.#wasm.p_run_model_voice_count(this.#model) >>> 0;
            if (count > 0) {
                const cap = 128;
                const buf = allocate(this.#wasm, cap);
                try {
                    const list = [];
                    for (let idx = 0; idx < count; idx++) {
                        const len = this.#wasm.p_run_model_voice_name(this.#model, idx, buf, cap) >>> 0;
                        if (len > 0) {
                            const bytes = new Uint8Array(this.#wasm.memory.buffer, buf, Math.min(len, cap - 1));
                            list.push(decoder.decode(bytes.slice()));
                        }
                    }
                    if (list.length > 0) voices = list;
                } finally {
                    this.#wasm.p_run_free_bytes(buf, cap);
                }
            }
        }
        let architecture = null;
        if (typeof this.#wasm.p_run_model_architecture === "function") {
            const cap = 64;
            const buf = allocate(this.#wasm, cap);
            try {
                const len = this.#wasm.p_run_model_architecture(this.#model, buf, cap) >>> 0;
                if (len > 0) {
                    const bytes = new Uint8Array(this.#wasm.memory.buffer, buf, Math.min(len, cap - 1));
                    architecture = decoder.decode(bytes.slice());
                }
            } finally {
                this.#wasm.p_run_free_bytes(buf, cap);
            }
        }
        let author = null;
        if (typeof this.#wasm.p_run_model_author === "function") {
            const cap = 64;
            const buf = allocate(this.#wasm, cap);
            try {
                const len = this.#wasm.p_run_model_author(this.#model, buf, cap) >>> 0;
                if (len > 0) {
                    const bytes = new Uint8Array(this.#wasm.memory.buffer, buf, Math.min(len, cap));
                    author = decoder.decode(bytes.slice());
                }
            } finally {
                this.#wasm.p_run_free_bytes(buf, cap);
            }
        }
        // The Holos integer kernels compile only with Relaxed SIMD on WASM.
        const integerAvailable = supportsW4a8 && !(architecture === "holos-v1" && this.#simd === "simd128");
        const supportedModes = integerAvailable ? ["float", "w4a8-asym", "w4a8-sym"] : ["float"];
        const initialMode = config.initialMode && supportedModes.includes(config.initialMode)
            ? config.initialMode
            : "float";

        try {
            await this.ensureSession(initialMode, signal);
        } catch (error) {
            await this.#releaseModel();
            throw error;
        }

        const activeThreads = this.#activeThreads();
        if (tune.threads > 1 && activeThreads < tune.threads) {
            tune = {
                ...tune,
                threads: activeThreads,
                source: "fallback",
                reason: `helper-attach-fallback (${activeThreads}/${tune.threads})`,
            };
        }

        this.#autoTune = tune;
        this.#metrics = emptyMetrics();
        const memBytes = this.#wasm.memory.buffer.byteLength;
        this.#metrics.peakMemoryBytes = memBytes;

        this.#capabilities = {
            sampleRate: sampleRate || 44100,
            supportedModes,
            ...(voices ? { voices } : {}),
            ...(architecture ? { architecture } : {}),
            ...(author ? { author } : {}),
            simd: this.#simd,
            streaming: typeof this.#wasm.p_run_stream_new === "function",
        };
        return {
            simd: this.#simd,
            threads: activeThreads,
            loadMs: performance.now() - start,
            linearMemoryBytes: memBytes,
            capabilities: this.#capabilities,
            fromCache: loadMeta.fromCache,
            autoTune: {
                simd: this.#simd,
                threads: activeThreads,
                source: tune.source,
                reason: tune.reason,
                durationMs: tune.durationMs,
                budgetMs: tune.budgetMs,
                timedOut: tune.timedOut,
                cacheHit: tune.cacheHit,
                cacheKey: tune.cacheKey,
                candidates: tune.candidates,
                capabilities: tune.capabilities,
            },
        };
    }

    synthesize(text, rawOptions) {
        this.#requireIdle();
        if (!this.#model) throw new Error("Load a PRK model before synthesizing.");
        const { language, voice, mode, steps, speed, seed } = normalizeSynthesisOptions(rawOptions);
        this.#setMode(mode);
        const wasm = this.#wasm;
        const strings = [text, language, voice].map((value) => encoder.encode(value + "\0"));
        const size = 7 + optionsBytes + pcmViewBytes + strings.reduce((sum, bytes) => sum + bytes.length, 0);
        const base = allocate(wasm, size);
        try {
            // The options struct contains a u64 and needs eight-byte alignment.
            const optionsPtr = Math.ceil(base / 8) * 8;
            const outPtr = optionsPtr + optionsBytes;
            let cursor = outPtr + pcmViewBytes;
            const input = new Uint8Array(wasm.memory.buffer);
            const [textPtr, languagePtr, voicePtr] = strings.map((bytes) => {
                const ptr = cursor;
                input.set(bytes, ptr);
                cursor += bytes.length;
                return ptr;
            });
            const options = new DataView(input.buffer, optionsPtr, optionsBytes);
            options.setUint32(0, steps, true);
            options.setFloat32(4, speed, true);
            options.setBigUint64(8, seed, true);
            options.setUint32(16, this.#sessionThreads, true);
            const start = performance.now();
            const status = wasm.p_run_session_synthesize_pcm(
                this.#session, textPtr, languagePtr, voicePtr, optionsPtr, outPtr,
            );
            const synthesisMs = performance.now() - start;
            if (status) throw new Error(`Synthesis failed (status ${status}). Check the text, language and voice.`);
            const memory = wasm.memory.buffer;
            const output = new DataView(memory, outPtr, pcmViewBytes);
            const rate = output.getUint32(8, true);
            const pcm = new Float32Array(memory, output.getUint32(0, true), output.getUint32(4, true)).slice();
            if (!pcm.length || !rate) throw new Error("The synthesizer returned no audio.");
            const duration = pcm.length / rate;
            const first = !this.#hasAudio;
            this.#hasAudio = true;
            const rtf = synthesisMs / (duration * 1000);
            this.#recordMetrics({ synthesisMs, rtf, memoryBytes: memory.byteLength, ttfaMs: synthesisMs, isStream: false });
            return {
                pcm, sampleRate: rate, duration, mode, steps, first, synthesisMs,
                rtf, linearMemoryBytes: memory.byteLength,
                simd: this.#simd, threads: this.#activeThreads(),
            };
        } finally {
            wasm.p_run_free_bytes(base, size);
        }
    }

    startStream(textOrNull, rawOptions) {
        this.#requireIdle();
        if (!this.#model) throw new Error("Load a PRK model before synthesizing.");
        if (typeof this.#wasm.p_run_stream_new !== "function") {
            throw new Error("The loaded WASM binary does not support streaming synthesis.");
        }
        const { language, voice, mode, steps, speed, seed } = normalizeSynthesisOptions(rawOptions);
        this.#setMode(mode);
        const wasm = this.#wasm;
        const textBytes = textOrNull !== null && textOrNull !== undefined ? encoder.encode(textOrNull + "\0") : null;
        const langBytes = encoder.encode(language + "\0");
        const voiceBytes = encoder.encode(voice + "\0");
        const size = 7 + optionsBytes + langBytes.length + voiceBytes.length + (textBytes ? textBytes.length : 0);
        const base = allocate(wasm, size);
        try {
            const optionsPtr = Math.ceil(base / 8) * 8;
            let cursor = optionsPtr + optionsBytes;
            const mem = new Uint8Array(wasm.memory.buffer);
            let textPtr = 0;
            if (textBytes) {
                textPtr = cursor;
                mem.set(textBytes, textPtr);
                cursor += textBytes.length;
            }
            const langPtr = cursor;
            mem.set(langBytes, langPtr);
            cursor += langBytes.length;
            const voicePtr = cursor;
            mem.set(voiceBytes, voicePtr);
            const options = new DataView(mem.buffer, optionsPtr, optionsBytes);
            options.setUint32(0, steps, true);
            options.setFloat32(4, speed, true);
            options.setBigUint64(8, seed, true);
            options.setUint32(16, this.#sessionThreads, true);
            const ptr = wasm.p_run_stream_new(this.#session, textPtr, langPtr, voicePtr, optionsPtr) >>> 0;
            if (!ptr) throw new Error("Could not start streaming synthesis. Check the text, language and voice.");
            this.#stream = { ptr, mode, steps, closed: false, startedAt: performance.now(), firstChunkSeen: false };
            return this.#stream;
        } finally {
            wasm.p_run_free_bytes(base, size);
        }
    }

    pushStreamText(handle, text) {
        if (!handle || handle.closed) throw new Error("Stream is closed.");
        const wasm = this.#wasm;
        const bytes = encoder.encode(text + "\0");
        const ptr = allocate(wasm, bytes.length);
        try {
            new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
            const status = wasm.p_run_stream_push(handle.ptr, ptr);
            if (status !== 0) throw new Error(`Could not push text to stream (status ${status}).`);
        } finally {
            wasm.p_run_free_bytes(ptr, bytes.length);
        }
    }

    finishStream(handle) {
        if (handle && !handle.closed) {
            this.#wasm.p_run_stream_finish(handle.ptr);
        }
    }

    cancelStream(handle) {
        if (handle && !handle.closed) {
            this.#wasm.p_run_stream_cancel(handle.ptr);
        }
    }

    nextStreamChunk(handle) {
        if (!handle || handle.closed) return null;
        const wasm = this.#wasm;
        const outPtr = allocate(wasm, streamChunkBytes);
        try {
            const start = performance.now();
            const status = wasm.p_run_stream_next(handle.ptr, outPtr);
            const synthesisMs = performance.now() - start;
            if (status === 1) return null;
            if (status !== 0) {
                throw new Error(`Streaming synthesis failed (status ${status}).`);
            }
            const memory = wasm.memory.buffer;
            const view = new DataView(memory, outPtr, streamChunkBytes);
            const samplesPtr = view.getUint32(0, true);
            const len = view.getUint32(4, true);
            const sampleRate = view.getUint32(8, true);
            const chunkIndex = view.getUint32(12, true);
            const pauseMs = view.getUint32(16, true);
            const isLast = view.getUint32(20, true) !== 0;
            const pcm = new Float32Array(memory, samplesPtr, len).slice();
            if (!pcm.length || !sampleRate) throw new Error("The synthesizer returned an empty chunk.");
            const duration = pcm.length / sampleRate;
            const first = !this.#hasAudio;
            this.#hasAudio = true;
            const rtf = synthesisMs / (duration * 1000);
            let ttfaMs = null;
            if (!handle.firstChunkSeen) {
                handle.firstChunkSeen = true;
                ttfaMs = performance.now() - handle.startedAt;
            }
            this.#recordMetrics({ synthesisMs, rtf, memoryBytes: memory.byteLength, ttfaMs, isStream: true });
            return {
                pcm,
                sampleRate,
                duration,
                chunkIndex,
                pauseMs,
                isLast,
                mode: handle.mode,
                steps: handle.steps,
                first,
                synthesisMs,
                rtf,
                linearMemoryBytes: memory.byteLength,
                simd: this.#simd,
                threads: this.#activeThreads(),
            };
        } finally {
            wasm.p_run_free_bytes(outPtr, streamChunkBytes);
        }
    }

    closeStream(handle) {
        if (handle && handle === this.#stream) {
            handle.closed = true;
            this.#wasm.p_run_stream_free(handle.ptr);
            this.#stream = undefined;
        }
    }
}
