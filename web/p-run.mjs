import { normalizeSynthesisOptions } from "./runtime.mjs";
import { IncrementalSegmenter } from "./segmenter.mjs";
import { resolveProfile } from "./profiles.mjs";
import {
    clearAutoCache,
    DEFAULT_CALIBRATION_BUDGET_MS,
    detectCapabilities,
    getAutoCacheKey,
    readCachedDecision,
    RUNTIME_VERSION,
    writeCachedDecision,
} from "./auto.mjs";

export { AudioStreamPlayer, joinAudioChunks } from "./player.mjs";
export { IncrementalSegmenter } from "./segmenter.mjs";
export {
    PROFILES,
    MODEL_REPO,
    MODEL_REVISION,
    DEFAULT_MODEL_BASE_URL,
    HOLOS_MODEL_REPO,
    HOLOS_MODEL_REVISION,
    DEFAULT_HOLOS_MODEL_BASE_URL,
    resolveProfile,
} from "./profiles.mjs";
export { DEFAULT_CACHE_NAME, isProfileCached, clearModelCache } from "./cache.mjs";
export {
    RUNTIME_VERSION,
    AUTO_CACHE_PREFIX,
    DEFAULT_CALIBRATION_BUDGET_MS,
    detectCapabilities,
    clearAutoCache,
} from "./auto.mjs";

const simdOptions = ["auto", "simd128", "relaxed-simd", "relaxed-sdot"];
const threadOptions = ["auto", 1, 2, 4];
const autoTuneOptions = ["auto", "force", "off"];

function createAbortError() {
    return new DOMException("The P-Run operation was aborted.", "AbortError");
}

function reviveError(data) {
    if (data.errorName === "AbortError") {
        return new DOMException(data.error || "Aborted", "AbortError");
    }
    return new Error(data.error);
}

function isIterableInput(value) {
    return value != null
        && typeof value !== "string"
        && (typeof value[Symbol.asyncIterator] === "function" || typeof value[Symbol.iterator] === "function");
}

function deriveModelId(source, explicitModelId) {
    if (explicitModelId) return String(explicitModelId);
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

export class PRun {
    #worker;
    #pending = new Map();
    #nextId = 0;
    #config;
    #helperGroups = new Map();
    #nextHelperToken = 0;
    #activeSyntheses = 0;
    #lastLoadResult = null;

    constructor({
        simd = "auto",
        threads = "auto",
        autoTune = "auto",
        calibrationBudgetMs = DEFAULT_CALIBRATION_BUDGET_MS,
        initialMode,
        wasmBaseUrl = new URL("./assets/", import.meta.url),
        workerUrl,
        helperWorkerUrl,
    } = {}) {
        if (!simdOptions.includes(simd)) throw new TypeError("Unknown WebAssembly build preference.");
        if (!threadOptions.includes(threads)) throw new TypeError("Choose 1, 2, 4 or \"auto\" threads.");
        if (!autoTuneOptions.includes(autoTune)) throw new TypeError("Choose \"auto\", \"force\" or \"off\" for autoTune.");
        if (!Number.isFinite(calibrationBudgetMs) || calibrationBudgetMs < 250 || calibrationBudgetMs > 10_000) {
            throw new TypeError("calibrationBudgetMs must be between 250 and 10000.");
        }
        if (typeof Worker !== "function") {
            throw new Error("Web Workers are required to run P-Run in this environment.");
        }
        const base = new URL(wasmBaseUrl, globalThis.location?.href ?? import.meta.url);
        if (!base.pathname.endsWith("/")) base.pathname += "/";
        this.#config = {
            simd,
            threads,
            autoTune,
            calibrationBudgetMs,
            initialMode,
            helperWorkerUrl: helperWorkerUrl
                ? new URL(helperWorkerUrl, globalThis.location?.href ?? import.meta.url).href
                : new URL("./wasm-worker.mjs", import.meta.url).href,
            urls: {
                simd128: new URL("p-run-simd128.wasm", base).href,
                "relaxed-simd": new URL("p-run-relaxed-simd.wasm", base).href,
                "relaxed-sdot": new URL("p-run-relaxed-sdot.wasm", base).href,
                "simd128-threads": new URL("p-run-simd128-threads.wasm", base).href,
                "relaxed-simd-threads": new URL("p-run-relaxed-simd-threads.wasm", base).href,
                "relaxed-sdot-threads": new URL("p-run-relaxed-sdot-threads.wasm", base).href,
            },
        };
        this.#worker = workerUrl
            ? new Worker(new URL(workerUrl, globalThis.location?.href ?? import.meta.url), { type: "module" })
            : new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
        this.#worker.addEventListener("message", ({ data }) => {
            if (data?.helperRpc) {
                this.#handleHelperRpc(data);
                return;
            }
            const request = this.#pending.get(data.id);
            if (!request) return;
            if (data.progress) {
                request.onProgress?.(data.progress);
                return;
            }
            this.#pending.delete(data.id);
            if ("error" in data) request.reject(reviveError(data));
            else request.resolve(data.result);
        });
        this.#worker.addEventListener("error", (event) => {
            this.#close(new Error(event.message || "The P-Run worker could not run."));
        });
        this.#worker.addEventListener("messageerror", () => {
            this.#close(new Error("Could not read the P-Run worker response."));
        });
    }

    #replyHelperRpc(rpcId, payload) {
        try {
            this.#worker?.postMessage({ helperRpcReply: true, rpcId, ...payload });
        } catch {
            // Worker already closed.
        }
    }

    #spawnHelperGroup(workerUrl, payloads) {
        const token = ++this.#nextHelperToken;
        const workers = [];
        const exited = [];
        try {
            for (let i = 0; i < payloads.length; i++) {
                const helper = new Worker(workerUrl, { type: "module" });
                const done = new Promise((resolve) => {
                    helper.addEventListener("message", ({ data }) => {
                        if (data?.status === "exited" || data?.status === "error") resolve(data);
                    }, { once: true });
                    helper.addEventListener("error", () => resolve({ status: "error" }), { once: true });
                });
                workers.push(helper);
                exited.push(done);
            }
            workers.forEach((helper, index) => helper.postMessage(payloads[index]));
            this.#helperGroups.set(token, { workers, exited });
            return token;
        } catch (error) {
            for (const helper of workers) {
                try { helper.terminate(); } catch {}
            }
            throw error;
        }
    }

    async #releaseHelperGroup(token, timeoutMs = 300) {
        const group = this.#helperGroups.get(token);
        if (!group) return;
        this.#helperGroups.delete(token);
        if (group.exited.length > 0 && timeoutMs > 0) {
            await Promise.race([
                Promise.allSettled(group.exited),
                new Promise((resolve) => setTimeout(resolve, timeoutMs)),
            ]);
        }
        for (const helper of group.workers) {
            try { helper.terminate(); } catch {}
        }
    }

    #terminateAllHelpersNow() {
        for (const group of this.#helperGroups.values()) {
            for (const helper of group.workers) {
                try { helper.terminate(); } catch {}
            }
        }
        this.#helperGroups.clear();
    }

    async #handleHelperRpc(data) {
        const { rpcId, type } = data;
        try {
            if (!this.#worker) throw new Error("The P-Run worker is closed.");
            if (type === "helper-spawn") {
                const url = data.helperWorkerUrl || this.#config.helperWorkerUrl;
                const payloads = (data.workers ?? []).map((w) => ({
                    module: data.module,
                    memory: data.memory,
                    handle: w.handle,
                    stackTop: w.stackTop,
                    tlsPtr: w.tlsPtr,
                }));
                const token = this.#spawnHelperGroup(url, payloads);
                this.#replyHelperRpc(rpcId, { result: token });
            } else if (type === "probe-spawn") {
                const url = data.helperWorkerUrl || this.#config.helperWorkerUrl;
                const count = Math.max(0, Number(data.helperCount) || 0);
                const payloads = [];
                for (let i = 0; i < count; i++) {
                    payloads.push({ module: data.module, memory: data.memory, probe: true, workerId: i });
                }
                const token = this.#spawnHelperGroup(url, payloads);
                this.#replyHelperRpc(rpcId, { result: token });
            } else if (type === "helper-release" || type === "probe-release") {
                await this.#releaseHelperGroup(data.token, data.timeoutMs ?? 300);
                this.#replyHelperRpc(rpcId, { result: true });
            } else {
                throw new Error(`Unknown helper RPC: ${type}`);
            }
        } catch (error) {
            this.#replyHelperRpc(rpcId, { error: error instanceof Error ? error.message : String(error) });
        }
    }

    #send(type, fields, onProgress) {
        if (!this.#worker) {
            return { id: 0, promise: Promise.reject(new Error("The P-Run worker is closed.")) };
        }
        const id = ++this.#nextId;
        const promise = new Promise((resolve, reject) => {
            this.#pending.set(id, { resolve, reject, onProgress });
            try {
                this.#worker.postMessage({ type, id, ...fields });
            } catch (error) {
                this.#pending.delete(id);
                reject(error);
            }
        });
        return { id, promise };
    }

    #cancel(targetId) {
        try {
            this.#worker?.postMessage({ type: "cancel", targetId });
        } catch {
            // Worker already closed.
        }
    }

    get activeHelperWorkerCount() {
        let count = 0;
        for (const group of this.#helperGroups.values()) count += group.workers.length;
        return count;
    }

    async getDiagnostics() {
        const diag = await this.#send("diagnostics", {}).promise;
        return {
            ...diag,
            mainThreadHelpers: this.activeHelperWorkerCount,
        };
    }

    async load(
        source,
        {
            onProgress,
            signal,
            cache = false,
            cacheKey,
            cacheName,
            modelId,
            initialMode,
            autoTune,
            calibrationBudgetMs,
        } = {},
    ) {
        if (signal?.aborted) throw createAbortError();
        if (this.#activeSyntheses > 0) {
            throw new Error("Cannot load or switch runtime while synthesis is active.");
        }
        if (!(source instanceof Blob)) {
            const info = typeof source === "string" || source instanceof URL ? { url: source } : source;
            if (!(typeof info?.url === "string" || info?.url instanceof URL)) {
                throw new TypeError("Choose a model file or a PRK URL.");
            }
            const resolvedUrl = new URL(info.url, globalThis.location?.href ?? import.meta.url).href;
            source = {
                url: resolvedUrl,
                byteLength: info.byteLength,
                cache: Boolean(cache),
                cacheKey: cacheKey ?? resolvedUrl,
                cacheName,
            };
        }

        // Detect capabilities and read versioned auto-tune cache on the main thread
        // (Web Workers cannot access localStorage or check main-thread Worker availability on Safari).
        const hostCapabilities = detectCapabilities();
        const effectiveAutoTune = autoTune ?? this.#config.autoTune;
        const resolvedModelId = deriveModelId(source, modelId);
        const autoCacheKey = getAutoCacheKey({
            runtimeVersion: RUNTIME_VERSION,
            modelId: resolvedModelId,
            capabilities: hostCapabilities,
        });
        const cachedDecision = effectiveAutoTune === "auto"
            && (this.#config.simd === "auto" || this.#config.threads === "auto")
            ? readCachedDecision(autoCacheKey)
            : null;

        const config = {
            ...this.#config,
            autoTune: effectiveAutoTune,
            calibrationBudgetMs: calibrationBudgetMs ?? this.#config.calibrationBudgetMs,
            initialMode: initialMode ?? this.#config.initialMode,
            modelId: resolvedModelId,
            hostCapabilities,
            cachedDecision,
        };

        const { id, promise } = this.#send("load", { source, config }, onProgress);

        const persistCache = (result) => {
            this.#lastLoadResult = result;
            const tune = result?.autoTune;
            if (
                tune
                && tune.source === "calibrated"
                && !tune.timedOut
                && tune.cacheKey
                && effectiveAutoTune !== "off"
                && this.#config.simd === "auto"
                && this.#config.threads === "auto"
            ) {
                writeCachedDecision(tune.cacheKey, tune);
            }
            return result;
        };

        if (!signal) return promise.then(persistCache);
        return new Promise((resolve, reject) => {
            const onAbort = () => {
                this.#cancel(id);
                const pending = this.#pending.get(id);
                if (pending) {
                    this.#pending.delete(id);
                    reject(createAbortError());
                }
            };
            if (signal.aborted) {
                onAbort();
                return;
            }
            signal.addEventListener("abort", onAbort, { once: true });
            promise.then(
                (value) => {
                    signal.removeEventListener("abort", onAbort);
                    resolve(persistCache(value));
                },
                (error) => {
                    signal.removeEventListener("abort", onAbort);
                    reject(error);
                },
            );
        });
    }

    async loadProfile(profileId, { onProgress, signal, cache = true, cacheName, baseUrl, initialMode, autoTune, calibrationBudgetMs } = {}) {
        const profile = resolveProfile(profileId, { baseUrl });
        const result = await this.load(
            { url: profile.url, byteLength: profile.bytes },
            {
                onProgress,
                signal,
                cache,
                cacheKey: profile.cacheKey,
                cacheName,
                modelId: profile.id,
                initialMode,
                autoTune,
                calibrationBudgetMs,
            },
        );
        return { ...result, profile: profile.id };
    }

    async synthesize(text, options = {}) {
        if (typeof text !== "string" || !text.trim() || text.includes("\0")) {
            throw new TypeError("Provide non-empty text without null characters.");
        }
        const normalized = normalizeSynthesisOptions(options);
        const start = performance.now();
        this.#activeSyntheses += 1;
        try {
            const result = await this.#send("synthesize", { text, options: normalized }).promise;
            return { ...result, requestMs: performance.now() - start };
        } finally {
            this.#activeSyntheses -= 1;
        }
    }

    async *synthesizeStream(input, options = {}) {
        const { signal, maxQueuedChunks = 4, ...synthOptions } = options ?? {};
        if (!Number.isInteger(maxQueuedChunks) || maxQueuedChunks < 1 || maxQueuedChunks > 32) {
            throw new TypeError("maxQueuedChunks must be an integer between 1 and 32.");
        }
        const isIncremental = isIterableInput(input);
        if (!isIncremental) {
            if (typeof input !== "string" || !input.trim() || input.includes("\0")) {
                throw new TypeError("Provide non-empty text or a string (async) iterable.");
            }
        }
        const normalized = normalizeSynthesisOptions(synthOptions);
        if (signal?.aborted) throw createAbortError();

        this.#activeSyntheses += 1;
        const startedAt = performance.now();
        const streamId = ++this.#nextId;
        let streamClosed = false;
        let aborted = false;
        let producerDone = !isIncremental;
        let workerHasText = !isIncremental;
        let pullDone = false;
        let failure = null;
        let pendingPushes = 0;
        let firstChunkTtfaMs = null;

        const pcmQueue = [];
        let wakeConsumer = null;
        let wakePuller = null;
        let wakeProducer = null;
        const notify = (ref) => { if (ref) ref(); };
        const waitFor = (setter) => new Promise((resolve) => { setter(resolve); });

        const closeStreamOnce = () => {
            if (streamClosed) return;
            streamClosed = true;
            this.#cancel(streamId);
            this.#send("stream-close", { streamId }).promise.catch(() => {});
        };

        const onAbort = () => {
            aborted = true;
            // The worker queues this after stream-start even if its reply has not arrived.
            closeStreamOnce();
            notify(wakeConsumer); wakeConsumer = null;
            notify(wakePuller); wakePuller = null;
            notify(wakeProducer); wakeProducer = null;
        };
        signal?.addEventListener("abort", onAbort, { once: true });

        let iterator = null;
        try {
            await this.#send("stream-start", {
                streamId,
                text: isIncremental ? null : input,
                options: normalized,
            }).promise;
            if (aborted) throw createAbortError();

            const feedInput = isIncremental ? (async () => {
                const segmenter = new IncrementalSegmenter({ language: normalized.language });
                const getIter = input[Symbol.asyncIterator] ?? input[Symbol.iterator];
                iterator = getIter.call(input);
                let pushedAny = false;
                try {
                    while (!aborted && !failure) {
                        const step = await iterator.next();
                        if (aborted || failure) break;
                        if (step.done) break;
                        const delta = step.value;
                        if (typeof delta !== "string" || delta.includes("\0")) {
                            throw new TypeError("Stream chunks must be strings without null characters.");
                        }
                        const segments = segmenter.push(delta);
                        for (const seg of segments) {
                            while (!aborted && !failure && pendingPushes >= 2) {
                                await waitFor((r) => { wakeProducer = r; });
                            }
                            if (aborted || failure) break;
                            await this.#send("stream-push", { streamId, text: seg }).promise;
                            pushedAny = true;
                            workerHasText = true;
                            pendingPushes += 1;
                            notify(wakePuller); wakePuller = null;
                        }
                    }
                    if (!aborted && !failure) {
                        const tail = segmenter.flush();
                        for (const seg of tail) {
                            await this.#send("stream-push", { streamId, text: seg }).promise;
                            pushedAny = true;
                            workerHasText = true;
                            pendingPushes += 1;
                            notify(wakePuller); wakePuller = null;
                        }
                        await this.#send("stream-finish", { streamId }).promise;
                        if (!pushedAny) {
                            throw new TypeError("Stream produced no pronounceable text.");
                        }
                    }
                } catch (error) {
                    if (!aborted) failure = error;
                } finally {
                    producerDone = true;
                    notify(wakePuller); wakePuller = null;
                    notify(wakeConsumer); wakeConsumer = null;
                }
            })() : Promise.resolve();

            const pullWorker = (async () => {
                try {
                    while (!aborted && !failure) {
                        while (!aborted && !failure && pcmQueue.length >= maxQueuedChunks) {
                            await waitFor((r) => { wakePuller = r; });
                        }
                        if (aborted || failure) break;
                        if (isIncremental && !workerHasText && !producerDone) {
                            await waitFor((r) => { wakePuller = r; });
                            continue;
                        }
                        const chunk = await this.#send("stream-next", { streamId }).promise;
                        if (aborted || failure) break;
                        if (chunk === null) {
                            workerHasText = false;
                            if (pendingPushes > 0) {
                                pendingPushes = 0;
                                notify(wakeProducer); wakeProducer = null;
                            }
                            if (producerDone) break;
                            await waitFor((r) => { wakePuller = r; });
                            continue;
                        }
                        if (pendingPushes > 0) {
                            pendingPushes -= 1;
                            notify(wakeProducer); wakeProducer = null;
                        }
                        if (firstChunkTtfaMs === null) {
                            firstChunkTtfaMs = performance.now() - startedAt;
                        }
                        pcmQueue.push({ ...chunk, ttfaMs: firstChunkTtfaMs });
                        notify(wakeConsumer); wakeConsumer = null;
                        if (chunk.isLast) break;
                    }
                } catch (error) {
                    if (!aborted) failure = error;
                } finally {
                    pullDone = true;
                    notify(wakeProducer); wakeProducer = null;
                    notify(wakeConsumer); wakeConsumer = null;
                }
            })();

            for (;;) {
                while (pcmQueue.length === 0 && !pullDone && !aborted && !failure) {
                    await waitFor((r) => { wakeConsumer = r; });
                }
                if (aborted) throw createAbortError();
                if (pcmQueue.length > 0) {
                    const nextChunk = pcmQueue.shift();
                    notify(wakePuller); wakePuller = null;
                    yield nextChunk;
                    continue;
                }
                if (failure) throw failure;
                if (pullDone) break;
            }
            await Promise.allSettled([feedInput, pullWorker]);
            if (failure) throw failure;
        } finally {
            signal?.removeEventListener("abort", onAbort);
            aborted = true;
            notify(wakePuller); wakePuller = null;
            notify(wakeProducer); wakeProducer = null;
            closeStreamOnce();
            if (iterator && typeof iterator.return === "function") {
                Promise.resolve(iterator.return()).catch(() => {});
            }
            this.#activeSyntheses -= 1;
        }
    }

    #close(error) {
        this.#terminateAllHelpersNow();
        this.#worker?.terminate();
        this.#worker = undefined;
        for (const { reject } of this.#pending.values()) reject(error);
        this.#pending.clear();
    }

    dispose() {
        this.#close(new Error("The P-Run worker was disposed."));
    }
}
