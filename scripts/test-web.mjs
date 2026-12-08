import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";
import { normalizeSynthesisOptions, resolveThreadCount, Runtime, streamModel } from "../web/runtime.mjs";
import { cachedModelFetch } from "../web/cache.mjs";
import {
    buildProbeModuleBytes,
    chooseBestCandidate,
    clearAutoCache,
    detectCapabilities,
    getAutoCacheKey,
    readCachedDecision,
    RUNTIME_VERSION,
    writeCachedDecision,
} from "../web/auto.mjs";
import {
    AudioStreamPlayer,
    clearModelCache,
    IncrementalSegmenter,
    isProfileCached,
    PROFILES,
    resolveProfile,
    PRun,
} from "../web/p-run.mjs";

function memoryModel() {
    const memory = new WebAssembly.Memory({ initial: 1 });
    const operations = [];
    const wasm = {
        memory,
        p_run_alloc(size) {
            operations.push(["alloc", size]);
            return 8;
        },
        p_run_init_owned(pointer, size) {
            const data = Array.from(new Uint8Array(memory.buffer, pointer, size));
            operations.push(["init", data]);
            return 1;
        },
        p_run_free_bytes(pointer, size) {
            operations.push(["free", pointer, size]);
        },
    };
    return { wasm, operations };
}

function serveChunks(t, chunks, headers = {}) {
    const body = new ReadableStream({
        start(controller) {
            for (const chunk of chunks) controller.enqueue(Uint8Array.from(chunk));
            controller.close();
        },
    });
    t.mock.method(globalThis, "fetch", async () => new Response(body, { headers }));
}

const source = { url: "https://example.test/model.prk" };

test("downloads uneven chunks into one allocation, including after memory growth", async (t) => {
    const { wasm, operations } = memoryModel();
    serveChunks(t, [[1], [2, 3, 4], [5, 6]], { "Content-Length": "6" });
    const progress = [];
    const model = await streamModel(wasm, source, (loaded, total) => {
        progress.push([loaded, total]);
        if (loaded === 0) wasm.memory.grow(1);
    });
    assert.equal(model, 1);
    assert.deepEqual(progress, [[0, 6], [6, 6]]);
    assert.deepEqual(operations, [["alloc", 6], ["init", [1, 2, 3, 4, 5, 6]]]);
});

test("uses the Blob size for local models and accepts explicit size for a URL", async (t) => {
    const { wasm, operations } = memoryModel();
    await streamModel(wasm, new Blob([Uint8Array.of(1, 2)]), () => {});
    serveChunks(t, [[3, 4, 5]], { "Content-Encoding": "gzip" });
    await streamModel(wasm, { ...source, byteLength: 3 }, () => {});
    assert.deepEqual(operations, [["alloc", 2], ["init", [1, 2]], ["alloc", 3], ["init", [3, 4, 5]]]);
});

test("rejects a URL with unknown size before allocation", async (t) => {
    const { wasm, operations } = memoryModel();
    serveChunks(t, [[1, 2, 3]]);
    await assert.rejects(streamModel(wasm, source, () => {}), /exact model byte length/);
    assert.deepEqual(operations, []);
});

for (const [chunks, error] of [[[[1]], /Incomplete model/], [[[1, 2, 3]], /exceeds its expected size/]]) {
    test(`frees the pending allocation on ${error.source}`, async (t) => {
        const { wasm, operations } = memoryModel();
        serveChunks(t, chunks, { "Content-Length": "2" });
        await assert.rejects(streamModel(wasm, source, () => {}), error);
        assert.deepEqual(operations, [["alloc", 2], ["free", 8, 2]]);
    });
}

test("initialization takes ownership even when PRK parsing fails", async (t) => {
    const { wasm, operations } = memoryModel();
    t.mock.method(wasm, "p_run_init_owned", () => 0);
    await assert.rejects(streamModel(wasm, new Blob(["bad"]), () => {}), /Could not read/);
    assert.deepEqual(operations, [["alloc", 3]]);
});

const serviceWorker = readFileSync(new URL("../web/sw.js", import.meta.url), "utf8");
const modelUrl = "https://example.test/p-run/assets/supertonic-3-compact.prk?v=test";

function interceptModel(cache, fetch, requestUrl = modelUrl, modelBase) {
    let onFetch;
    const script = modelBase ? serviceWorker.replace("__PRUN_MODEL_BASE__", modelBase) : serviceWorker;
    runInNewContext(script, {
        URL, Response, ReadableStream, ByteLengthQueuingStrategy, fetch,
        caches: { open: async () => cache },
        self: {
            registration: { scope: "https://example.test/p-run/" },
            clients: { matchAll: async () => [] },
            addEventListener(type, handler) { if (type === "fetch") onFetch = handler; },
        },
    });
    let response;
    let settlement;
    onFetch({
        request: new Request(requestUrl),
        respondWith(promise) { response = promise; },
        waitUntil(promise) { settlement = promise; },
    });
    return { response, settlement };
}

test("delivers model chunks and initializes WASM while the cache commit is pending", { timeout: 3000 }, async (t) => {
    const commit = Promise.withResolvers();
    const cacheRead = Promise.withResolvers();
    let network;
    let cachedBytes;
    const cache = {
        match: async () => undefined,
        async put(request, response) {
            assert.equal(request, modelUrl);
            cachedBytes = Array.from(new Uint8Array(await response.arrayBuffer()));
            cacheRead.resolve();
            await commit.promise;
        },
    };
    const networkFetch = t.mock.fn(async () => new Response(new ReadableStream({
        start(controller) { network = controller; },
    }), { headers: { "Content-Length": "3" } }));
    const request = interceptModel(cache, networkFetch);
    const { wasm, operations } = memoryModel();
    const progress = [];
    t.mock.method(globalThis, "fetch", () => request.response);
    const model = streamModel(wasm, { url: modelUrl }, (loaded, total) => {
        progress.push([loaded, total]);
        if (loaded === 0) {
            network.enqueue(Uint8Array.of(1));
            network.enqueue(Uint8Array.of(2, 3));
            network.close();
        }
    });
    assert.equal(await model, 1);
    assert.deepEqual(progress, [[0, 3], [3, 3]]);
    assert.deepEqual(operations, [["alloc", 3], ["init", [1, 2, 3]]]);
    await cacheRead.promise;
    assert.deepEqual(cachedBytes, [1, 2, 3]);
    assert.equal(networkFetch.mock.callCount(), 1);
    commit.resolve();
    await request.settlement;
});

test("a quota error during a cache write keeps the original model download usable", { timeout: 3000 }, async (t) => {
    const quota = Promise.withResolvers();
    const cache = {
        match: async () => undefined,
        async put(request, response) {
            const reader = response.body.getReader();
            assert.deepEqual((await reader.read()).value, Uint8Array.of(1));
            quota.resolve();
            throw new DOMException("Storage is full", "QuotaExceededError");
        },
    };
    let network;
    const networkFetch = t.mock.fn(async () => new Response(new ReadableStream({
        start(controller) {
            network = controller;
            controller.enqueue(Uint8Array.of(1));
        },
    }), { headers: { "Content-Length": "3" } }));
    const request = interceptModel(cache, networkFetch);
    const { wasm, operations } = memoryModel();
    t.mock.method(globalThis, "fetch", () => request.response);
    const model = streamModel(wasm, { url: modelUrl }, () => {});
    await quota.promise;
    await request.settlement;
    network.enqueue(Uint8Array.of(2, 3));
    network.close();
    assert.equal(await model, 1);
    assert.deepEqual(operations, [["alloc", 3], ["init", [1, 2, 3]]]);
    assert.equal(networkFetch.mock.callCount(), 1);
});

test("a cached model is served without a network fetch", { timeout: 3000 }, async (t) => {
    const cache = { match: async () => new Response(Uint8Array.of(1, 2, 3)) };
    const networkFetch = t.mock.fn();
    const request = interceptModel(cache, networkFetch);
    assert.deepEqual(new Uint8Array(await (await request.response).arrayBuffer()), Uint8Array.of(1, 2, 3));
    await request.settlement;
    assert.equal(networkFetch.mock.callCount(), 0);
});

test("a Hub model uses the same offline key as its Pages-hosted copy", { timeout: 3000 }, async (t) => {
    const modelBase = "https://huggingface.co/owner/model/resolve/0123456789012345678901234567890123456789/";
    const downloadUrl = new URL("supertonic-3-compact.prk?v=test", modelBase).href;
    const data = Uint8Array.of(1, 2, 3);
    const disk = new Map();
    const cache = {
        async match(key) { return disk.has(key) ? new Response(disk.get(key)) : undefined; },
        async put(key, response) { disk.set(key, await response.arrayBuffer()); },
    };
    const networkFetch = t.mock.fn(async (request) => {
        assert.equal(request.url, downloadUrl);
        return new Response(data);
    });
    const first = interceptModel(cache, networkFetch, downloadUrl, modelBase);
    assert.deepEqual(new Uint8Array(await (await first.response).arrayBuffer()), data);
    await first.settlement;
    assert.deepEqual([...disk.keys()], [modelUrl]);
    const offline = interceptModel(cache, networkFetch, downloadUrl, modelBase);
    assert.deepEqual(new Uint8Array(await (await offline.response).arrayBuffer()), data);
    await offline.settlement;
    assert.equal(networkFetch.mock.callCount(), 1);
});

test("a stalled cache drops its backlog without delaying the download", { timeout: 3000 }, async (t) => {
    const block = new Uint8Array(1024 * 1024);
    const download = Promise.withResolvers();
    let writeFailed = false;
    const cache = {
        match: async () => undefined,
        async put(request, response) {
            await download.promise;
            await assert.rejects(response.arrayBuffer(), /cache could not keep up/);
            writeFailed = true;
            throw new Error("Cache write failed");
        },
    };
    const networkFetch = t.mock.fn(async () => new Response(new ReadableStream({
        start(controller) {
            for (let i = 0; i < 34; i++) controller.enqueue(block);
            controller.close();
        },
    })));
    const request = interceptModel(cache, networkFetch);
    const response = await request.response;
    assert.equal((await response.arrayBuffer()).byteLength, 34 * block.byteLength);
    download.resolve();
    await request.settlement;
    assert.equal(writeFailed, true);
    assert.equal(networkFetch.mock.callCount(), 1);
});

test("normalizeSynthesisOptions preserves defaults and validates speed and uint64 seed", () => {
    assert.deepEqual(normalizeSynthesisOptions(), {
        language: "uk",
        voice: "M1",
        mode: "float",
        steps: 8,
        speed: 1.05,
        seed: 42n,
    });
    assert.equal(normalizeSynthesisOptions({ seed: 0 }).seed, 0n);
    assert.equal(normalizeSynthesisOptions({ seed: Number.MAX_SAFE_INTEGER }).seed, BigInt(Number.MAX_SAFE_INTEGER));
    assert.equal(normalizeSynthesisOptions({ seed: 0n }).seed, 0n);
    assert.equal(normalizeSynthesisOptions({ seed: 0xffff_ffff_ffff_ffffn }).seed, 0xffff_ffff_ffff_ffffn);
    assert.equal(normalizeSynthesisOptions({ speed: 0.85, steps: 6, mode: "w4a8-sym" }).speed, 0.85);

    for (const badSpeed of [0, -1, -0.01, NaN, Infinity, -Infinity, Number.MIN_VALUE, Number.MAX_VALUE, "1.05"]) {
        assert.throws(() => normalizeSynthesisOptions({ speed: badSpeed }), TypeError);
    }
    for (const mode of ["toString", "__proto__", new String("float")]) {
        assert.throws(() => normalizeSynthesisOptions({ mode }), TypeError);
    }
    for (const badSeed of [
        -1, -1n, 1.5, Number.NaN, Number.POSITIVE_INFINITY,
        Number.MAX_SAFE_INTEGER + 1, 1n << 64n, "42", null,
    ]) {
        assert.throws(() => normalizeSynthesisOptions({ seed: badSeed }), TypeError);
    }
});

test("Runtime.synthesize writes speed and 64-bit seed into aligned p_run_options", async (t) => {
    const memory = new WebAssembly.Memory({ initial: 1 });
    let captured;
    let nextAlloc = 9; // Deliberately unaligned to verify 8-byte alignment for u64 seed.
    const pcmOffset = 512;
    new Float32Array(memory.buffer, pcmOffset, 2).set([0.25, -0.25]);
    const exports = {
        memory,
        p_run_alloc(size) {
            const ptr = nextAlloc;
            nextAlloc += size + 16;
            return ptr;
        },
        p_run_free_bytes() {},
        p_run_init_owned() { return 1; },
        p_run_free() {},
        p_run_session_new_with_backend() { return 2; },
        p_run_session_free() {},
        p_run_session_synthesize_pcm(_session, _text, _lang, _voice, optsPtr, outPtr) {
            assert.equal(optsPtr % 8, 0, "options struct must be 8-byte aligned");
            const opts = new DataView(memory.buffer, optsPtr, 24);
            captured = {
                steps: opts.getUint32(0, true),
                speed: opts.getFloat32(4, true),
                seed: opts.getBigUint64(8, true),
                threads: opts.getUint32(16, true),
            };
            const out = new DataView(memory.buffer, outPtr, 12);
            out.setUint32(0, pcmOffset, true);
            out.setUint32(4, 2, true);
            out.setUint32(8, 44100, true);
            return 0;
        },
    };
    t.mock.method(WebAssembly, "instantiateStreaming", async () => ({ instance: { exports } }));
    t.mock.method(globalThis, "fetch", async () => new Response(new Uint8Array([0]), {
        headers: { "Content-Type": "application/wasm" },
    }));
    const runtime = new Runtime();
    await runtime.load(
        new Blob([Uint8Array.of(1, 2, 3)]),
        { simd: "simd128", urls: { simd128: "https://example.test/p-run-simd128.wasm" } },
        () => {},
    );
    const bigSeed = 0xfedc_ba98_7654_3210n;
    const res = runtime.synthesize("Hello", {
        language: "en",
        voice: "F1",
        mode: "w4a8-sym",
        steps: 5,
        speed: 1.25,
        seed: bigSeed,
    });
    assert.deepEqual(captured, { steps: 5, speed: 1.25, seed: bigSeed, threads: 1 });
    assert.equal(res.sampleRate, 44100);
    assert.deepEqual(Array.from(res.pcm), [0.25, -0.25]);
});

test("IncrementalSegmenter splits LLM tokens adaptively without losing text or splitting decimals/abbreviations", () => {
    const seg = new IncrementalSegmenter({ language: "uk" });
    const tokens = [
        "Привіт, ", "світе! ", "Версія v0.", "2.0 працює за 3.", "14 с. ",
        "Dr.", " Smith uses github.", "com daily.",
    ];
    const emitted = [];
    for (const tok of tokens) emitted.push(...seg.push(tok));
    emitted.push(...seg.flush());
    assert.deepEqual(emitted, [
        "Привіт, світе!",
        "Версія v0.2.0 працює за 3.14 с.",
        "Dr. Smith uses github.com daily.",
    ]);

    // First long sentence emits early at a clause boundary for low TTFA.
    const longSeg = new IncrementalSegmenter({ language: "en" });
    const out = [];
    out.push(...longSeg.push(
        "When an assistant begins speaking a long opening sentence, it should start on the first natural clause, without waiting for the paragraph to finish.",
    ));
    out.push(...longSeg.flush());
    assert.ok(out.length >= 2, `expected early clause split: ${JSON.stringify(out)}`);
    assert.ok(out[0].endsWith(","), `first chunk should split on clause: ${out[0]}`);
    assert.equal(out.join(" "), "When an assistant begins speaking a long opening sentence, it should start on the first natural clause, without waiting for the paragraph to finish.");

    // CJK punctuation splits without spaces.
    const ja = new IncrementalSegmenter({ language: "ja" });
    const jaOut = [...ja.push("こんにちは。今日は良い天気ですね！"), ...ja.flush()];
    assert.deepEqual(jaOut, ["こんにちは。", "今日は良い天気ですね！"]);
});

test("streamModel supports AbortSignal before and during download and frees pending allocation", async (t) => {
    const { wasm, operations } = memoryModel();
    const preAborted = new AbortController();
    preAborted.abort();
    await assert.rejects(
        streamModel(wasm, source, () => {}, preAborted.signal),
        (err) => err instanceof DOMException && err.name === "AbortError",
    );
    assert.deepEqual(operations, []);

    const midAbort = new AbortController();
    let streamController;
    const body = new ReadableStream({
        start(controller) {
            streamController = controller;
            controller.enqueue(Uint8Array.of(1, 2));
        },
    });
    t.mock.method(globalThis, "fetch", async () => new Response(body, { headers: { "Content-Length": "6" } }));
    const promise = streamModel(wasm, source, () => {}, midAbort.signal);
    await new Promise((r) => setTimeout(r, 15));
    midAbort.abort();
    await assert.rejects(promise, (err) => err instanceof DOMException && err.name === "AbortError");
    assert.deepEqual(operations, [["alloc", 6], ["free", 8, 6]]);
    assert.ok(streamController);
});

test("Runtime.load reports model and runtime capabilities for W4A8 and Float-only models", async (t) => {
    for (const w4a8Flag of [1, 0]) {
        const memory = new WebAssembly.Memory({ initial: 1 });
        const exports = {
            memory,
            p_run_alloc: () => 8,
            p_run_free_bytes() {},
            p_run_init_owned: () => 1,
            p_run_free() {},
            p_run_model_sample_rate: () => 44100,
            p_run_model_supports_w4a8: () => w4a8Flag,
            p_run_session_new_with_backend: () => 2,
            p_run_session_free() {},
            p_run_stream_new: () => 3,
        };
        t.mock.method(WebAssembly, "instantiateStreaming", async () => ({ instance: { exports } }));
        t.mock.method(globalThis, "fetch", async () => new Response(new Uint8Array([0]), {
            headers: { "Content-Type": "application/wasm" },
        }));
        const runtime = new Runtime();
        const loaded = await runtime.load(
            new Blob([Uint8Array.of(1, 2, 3)]),
            { simd: "simd128", urls: { simd128: "https://example.test/p-run-simd128.wasm" } },
            () => {},
        );
        assert.deepEqual(loaded.capabilities, {
            sampleRate: 44100,
            supportedModes: w4a8Flag ? ["float", "w4a8-asym", "w4a8-sym"] : ["float"],
            simd: "simd128",
            streaming: true,
        });
    }
});

test("an open stream keeps its WASM session alive across competing SDK calls", async (t) => {
    const events = [];
    const exports = {
        memory: new WebAssembly.Memory({ initial: 1 }),
        p_run_alloc: () => 8,
        p_run_free_bytes() {},
        p_run_init_owned: () => 1,
        p_run_free() {},
        p_run_session_new_with_backend: () => 2,
        p_run_session_free() { events.push("session-free"); },
        p_run_stream_new: () => 3,
        p_run_stream_cancel() { events.push("stream-cancel"); },
        p_run_stream_free() { events.push("stream-free"); },
    };
    t.mock.method(WebAssembly, "instantiateStreaming", async () => ({ instance: { exports } }));
    t.mock.method(globalThis, "fetch", async () => new Response(new Uint8Array([0]), {
        headers: { "Content-Type": "application/wasm" },
    }));
    const runtime = new Runtime();
    const load = () => runtime.load(new Blob(["model"]), {
        simd: "simd128", urls: { simd128: "https://example.test/p-run-simd128.wasm" },
    }, () => {});
    await load();
    const stream = runtime.startStream("Hello.");
    assert.throws(() => runtime.startStream("Hello again.", { mode: "w4a8-sym" }), /active synthesis stream/);
    assert.throws(() => runtime.synthesize("Hello again.", { mode: "w4a8-sym" }), /active synthesis stream/);
    await assert.rejects(load(), /active synthesis stream/);
    assert.deepEqual(events, []);
    runtime.cancelStream(stream);
    runtime.closeStream(stream);
    runtime.closeStream(runtime.startStream("Hello again.", { mode: "w4a8-sym" }));
    assert.deepEqual(events, ["stream-cancel", "stream-free", "session-free", "stream-free"]);
});

test("PRun.synthesizeStream enforces bounded backpressure, incremental LLM input, and out-of-band cancel", async (t) => {
    const events = [];
    let maxInFlightNext = 0;
    let synthesizedCount = 0;

    class MockWorker {
        #listeners = new Map();
        #cancelled = new Set();
        #queue = [];
        #finished = false;
        #index = 0;

        addEventListener(type, fn) {
            if (!this.#listeners.has(type)) this.#listeners.set(type, []);
            this.#listeners.get(type).push(fn);
        }
        #emit(data) {
            queueMicrotask(() => {
                for (const fn of this.#listeners.get("message") ?? []) fn({ data });
            });
        }
        postMessage(data) {
            events.push(data.type);
            if (data.type === "cancel") {
                this.#cancelled.add(data.targetId);
                return;
            }
            if (data.type === "stream-start") {
                this.#queue = data.text ? [data.text] : [];
                this.#finished = data.text !== null;
                this.#index = 0;
                this.#emit({ id: data.id, result: { streamId: data.streamId } });
            } else if (data.type === "stream-push") {
                this.#queue.push(data.text);
                this.#emit({ id: data.id, result: true });
            } else if (data.type === "stream-finish") {
                this.#finished = true;
                this.#emit({ id: data.id, result: true });
            } else if (data.type === "stream-next") {
                if (this.#cancelled.has(data.streamId) || this.#queue.length === 0) {
                    this.#emit({ id: data.id, result: null });
                    return;
                }
                this.#queue.shift();
                const idx = this.#index++;
                synthesizedCount += 1;
                const isLast = this.#finished && this.#queue.length === 0;
                const pcm = new Float32Array([idx + 0.1, idx + 0.2]);
                this.#emit({
                    id: data.id,
                    result: {
                        pcm, sampleRate: 44100, duration: 0.5, chunkIndex: idx,
                        pauseMs: isLast ? 0 : 220, isLast, mode: "w4a8-sym", steps: 5,
                        first: idx === 0, synthesisMs: 10, rtf: 0.02, linearMemoryBytes: 1024,
                    },
                });
            } else if (data.type === "stream-close") {
                this.#emit({ id: data.id, result: true });
            }
        }
        terminate() {}
    }

    const origWorker = globalThis.Worker;
    globalThis.Worker = MockWorker;
    try {
        const tts = new PRun();
        async function* llmTokens() {
            for (const tok of ["One. ", "Two. ", "Three. ", "Four. ", "Five."]) {
                yield tok;
            }
        }
        // 1. Bounded queue (maxQueuedChunks = 2): consume slowly and verify all 5 chunks arrive in order.
        const received = [];
        for await (const chunk of tts.synthesizeStream(llmTokens(), {
            language: "en", voice: "M1", mode: "w4a8-sym", steps: 5, maxQueuedChunks: 2,
        })) {
            const ahead = synthesizedCount - received.length;
            if (ahead > maxInFlightNext) maxInFlightNext = ahead;
            received.push(chunk.chunkIndex);
            await new Promise((r) => setTimeout(r, 5));
        }
        assert.deepEqual(received, [0, 1, 2, 3, 4]);
        assert.ok(maxInFlightNext <= 3, `expected bounded lookahead, got ${maxInFlightNext}`);

        // 2. Abort mid-stream cancels immediately and closes WASM stream.
        const ctrl = new AbortController();
        synthesizedCount = 0;
        const partial = [];
        await assert.rejects(async () => {
            for await (const chunk of tts.synthesizeStream(llmTokens(), {
                language: "en", voice: "M1", mode: "w4a8-sym", steps: 5, maxQueuedChunks: 1, signal: ctrl.signal,
            })) {
                partial.push(chunk.chunkIndex);
                ctrl.abort();
            }
        }, (err) => err instanceof DOMException && err.name === "AbortError");
        assert.deepEqual(partial, [0]);
        assert.ok(events.includes("cancel"), "expected out-of-band cancel message");
        assert.ok(events.includes("stream-close"), "expected stream-close cleanup");
        tts.dispose();
    } finally {
        globalThis.Worker = origWorker;
    }
});

test("PROFILES, resolveProfile, SSR safety, and PRun.loadProfile work cleanly", async () => {
    assert.deepEqual(Object.keys(PROFILES), [
        "small", "compact", "balanced", "int8", "fp32",
        "holos-quality", "holos-balanced", "holos-compact", "holos-small", "holos-mini", "holos-nano",
    ]);
    assert.deepEqual(Object.values(PROFILES).filter(({ arch }) => arch === "supertonic-3").map(({ name }) => name), [
        "Supertonic 3 Small", "Supertonic 3 Compact", "Supertonic 3 Balanced",
        "Supertonic 3 INT8", "Supertonic 3 FP32",
    ]);
    assert.equal(PROFILES.compact.file, "supertonic-3-compact.prk");
    assert.equal(PROFILES.compact.arch, "supertonic-3");
    assert.equal(PROFILES.compact.bytes, 81_901_696);
    assert.equal(PROFILES.compact.w4a8, true);
    assert.equal(PROFILES.fp32.w4a8, false);
    assert.equal(PROFILES["holos-compact"].file, "holostts-compact.prk");
    assert.equal(PROFILES["holos-compact"].arch, "holos-v1");
    assert.equal(PROFILES["holos-compact"].bytes, 121_849_664);
    assert.equal(PROFILES["holos-compact"].w4a8, true);
    assert.throws(() => resolveProfile("unknown"), TypeError);

    const custom = resolveProfile("compact", { baseUrl: "https://cdn.example/models" });
    assert.equal(custom.url, "https://cdn.example/models/supertonic-3-compact.prk");
    assert.equal(custom.cacheKey, PROFILES.compact.cacheKey);
    assert.equal(custom.bytes, PROFILES.compact.bytes);

    const customHolos = resolveProfile("holos-nano", { baseUrl: "https://cdn.example/models" });
    assert.equal(customHolos.url, "https://cdn.example/models/holostts-nano.prk");
    assert.equal(customHolos.bytes, PROFILES["holos-nano"].bytes);

    // SSR safety: instantiating PRun without Worker gives a clear error (module import itself already succeeded).
    const origWorker = globalThis.Worker;
    globalThis.Worker = undefined;
    try {
        assert.throws(() => new PRun(), /Web Workers are required/);
    } finally {
        globalThis.Worker = origWorker;
    }

    // Verify loadProfile passes pinned URL, byteLength, cache: true, and cacheKey to worker.
    let capturedLoad = null;
    let capturedWorkerUrl = null;
    class LoadMockWorker {
        #listeners = new Map();
        constructor(url) { capturedWorkerUrl = String(url); }
        addEventListener(type, fn) {
            if (!this.#listeners.has(type)) this.#listeners.set(type, []);
            this.#listeners.get(type).push(fn);
        }
        postMessage(data) {
            if (data.type === "load") {
                capturedLoad = data;
                queueMicrotask(() => {
                    for (const fn of this.#listeners.get("message") ?? []) {
                        fn({
                            data: {
                                id: data.id,
                                result: {
                                    simd: "relaxed-simd",
                                    loadMs: 42,
                                    linearMemoryBytes: 90_000_000,
                                    fromCache: true,
                                    capabilities: {
                                        sampleRate: 44100,
                                        supportedModes: ["float", "w4a8-asym", "w4a8-sym"],
                                        simd: "relaxed-simd",
                                        streaming: true,
                                    },
                                },
                            },
                        });
                    }
                });
            }
        }
        terminate() {}
    }

    globalThis.Worker = LoadMockWorker;
    try {
        const tts = new PRun({ workerUrl: "https://cdn.example/custom-worker.mjs" });
        assert.equal(capturedWorkerUrl, "https://cdn.example/custom-worker.mjs");
        const loaded = await tts.loadProfile("compact");
        assert.equal(loaded.profile, "compact");
        assert.equal(loaded.fromCache, true);
        assert.equal(capturedLoad.source.url, PROFILES.compact.url);
        assert.equal(capturedLoad.source.byteLength, PROFILES.compact.bytes);
        assert.equal(capturedLoad.source.cache, true);
        assert.equal(capturedLoad.source.cacheKey, PROFILES.compact.cacheKey);
        tts.dispose();
    } finally {
        globalThis.Worker = origWorker;
    }
});

test("SDK streaming Cache Storage caches downloads without doubling RAM and rejects incomplete writes", { timeout: 3000 }, async (t) => {
    const stores = new Map();
    const mockCaches = {
        async open(name) {
            if (!stores.has(name)) stores.set(name, new Map());
            const map = stores.get(name);
            return {
                async match(key) {
                    const entry = map.get(key);
                    return entry ? new Response(entry.bytes, { headers: entry.headers }) : undefined;
                },
                async put(key, response) {
                    const buf = new Uint8Array(await response.arrayBuffer());
                    map.set(key, { bytes: buf, headers: Object.fromEntries(response.headers.entries()) });
                },
            };
        },
        async delete(name) {
            return stores.delete(name);
        },
    };

    const origCaches = globalThis.caches;
    globalThis.caches = mockCaches;
    try {
        assert.equal(await isProfileCached("compact"), false);

        const networkFetch = t.mock.method(globalThis, "fetch", async () => new Response(
            new ReadableStream({
                start(controller) {
                    controller.enqueue(Uint8Array.of(10, 20));
                    controller.enqueue(Uint8Array.of(30, 40));
                    controller.close();
                },
            }),
            { headers: { "Content-Length": "4", "Content-Type": "application/octet-stream" } },
        ));

        // 1. First load streams into WASM and populates SDK cache in background.
        const { wasm, operations } = memoryModel();
        const meta1 = {};
        const m1 = await streamModel(
            wasm,
            { url: PROFILES.compact.url, byteLength: 4, cache: true, cacheKey: PROFILES.compact.cacheKey },
            () => {},
            undefined,
            meta1,
        );
        assert.equal(m1, 1);
        assert.equal(meta1.fromCache, false);
        assert.equal(await meta1.cacheCommit, true);
        assert.equal(await isProfileCached("compact"), true);
        assert.equal(networkFetch.mock.callCount(), 1);

        // 2. Second load serves directly from Cache Storage with 0 network requests.
        const meta2 = {};
        const m2 = await streamModel(
            wasm,
            { url: PROFILES.compact.url, byteLength: 4, cache: true, cacheKey: PROFILES.compact.cacheKey },
            () => {},
            undefined,
            meta2,
        );
        assert.equal(m2, 1);
        assert.equal(meta2.fromCache, true);
        assert.equal(networkFetch.mock.callCount(), 1);
        assert.deepEqual(operations, [["alloc", 4], ["init", [10, 20, 30, 40]], ["alloc", 4], ["init", [10, 20, 30, 40]]]);

        // 3. clearModelCache removes cached profiles.
        assert.equal(await clearModelCache(), true);
        assert.equal(await isProfileCached("compact"), false);

        // 4. Incomplete download is NOT committed to cache.
        t.mock.method(globalThis, "fetch", async () => new Response(
            new ReadableStream({
                start(controller) {
                    controller.enqueue(Uint8Array.of(1, 2));
                    controller.close();
                },
            }),
            { headers: { "Content-Length": "4" } },
        ));
        const { response, cacheCommit } = await cachedModelFetch("https://example.test/trunc.prk", {
            cacheKey: "https://example.test/trunc.prk",
            expectedBytes: 4,
        });
        assert.equal((await response.arrayBuffer()).byteLength, 2);
        assert.equal(await cacheCommit, false);
        const cache = await mockCaches.open("p-run-models-v1");
        assert.equal(await cache.match("https://example.test/trunc.prk"), undefined);
    } finally {
        globalThis.caches = origCaches;
    }

    // 5. Missing Cache Storage degrades cleanly without throwing.
    globalThis.caches = undefined;
    try {
        assert.equal(await isProfileCached("compact"), false);
        assert.equal(await clearModelCache(), false);
    } finally {
        globalThis.caches = origCaches;
    }
});

function createMockAudioContext({ initialState = "running", hangResume = false } = {}) {
    const sources = [];
    const ctx = {
        state: initialState,
        currentTime: 0,
        destination: {},
        suspendCount: 0,
        resumeCount: 0,
        closed: false,
        async suspend() {
            ctx.suspendCount += 1;
            ctx.state = "suspended";
        },
        async resume() {
            ctx.resumeCount += 1;
            if (hangResume) return new Promise(() => {});
            ctx.state = "running";
        },
        async close() {
            ctx.closed = true;
            ctx.state = "closed";
        },
        createBuffer(_channels, length, sampleRate) {
            const data = new Float32Array(length);
            return {
                length,
                sampleRate,
                data,
                copyToChannel(src) { data.set(src); },
            };
        },
        createBufferSource() {
            const src = {
                buffer: null,
                startedAt: null,
                stopped: false,
                disconnected: false,
                onended: null,
                connect() {},
                disconnect() { src.disconnected = true; },
                start(at = 0) { src.startedAt = at; },
                stop() { src.stopped = true; },
                finish() { src.onended?.(); },
            };
            sources.push(src);
            return src;
        },
        sources,
    };
    return ctx;
}

test("AudioStreamPlayer schedules gaplessly, enforces seconds backpressure, pause/resume, barge-in, and autoplay safety", { timeout: 3000 }, async () => {
    const states = [];
    const ctx = createMockAudioContext();
    const player = new AudioStreamPlayer({
        maxBufferedSeconds: 1.0,
        leadTimeSeconds: 0.02,
        audioContext: ctx,
        onStateChange: (s) => states.push(s),
    });

    // 1. Bounded buffer in seconds: pull chunks 0 & 1 (0.6s + 0.2s pause each => buffered ~1.62s >= 1.0s),
    // pause before pulling chunk 2 until playhead advances and source 0 ends.
    let pulled = 0;
    async function* threeChunks() {
        for (let i = 0; i < 3; i++) {
            pulled += 1;
            yield {
                pcm: new Float32Array([i + 0.1, i + 0.2]),
                sampleRate: 10,
                duration: 0.6,
                pauseMs: i < 2 ? 200 : 0,
                chunkIndex: i,
                isLast: i === 2,
            };
        }
    }

    const playPromise = player.play(threeChunks(), { retainAudio: true });
    await new Promise((r) => setTimeout(r, 35));
    assert.equal(pulled, 2, "should pause pulling once bufferedSeconds >= maxBufferedSeconds");
    assert.equal(ctx.sources.length, 2);
    assert.ok(Math.abs(ctx.sources[0].startedAt - 0.02) < 1e-6);
    assert.ok(Math.abs(ctx.sources[1].startedAt - 0.82) < 1e-6);

    // Pause suspends AudioContext and keeps backpressure engaged.
    await player.pause();
    assert.equal(player.state, "paused");
    assert.equal(ctx.suspendCount, 1);
    ctx.currentTime = 0.85;
    ctx.sources[0].finish();
    await new Promise((r) => setTimeout(r, 25));
    assert.equal(pulled, 2, "should not pull new chunks while paused");

    // Resume wakes pulling and finishes chunk 2.
    await player.resume();
    assert.equal(player.state, "playing");
    await new Promise((r) => setTimeout(r, 35));
    assert.equal(pulled, 3);
    assert.equal(ctx.sources.length, 3);
    assert.ok(Math.abs(ctx.sources[2].startedAt - 1.62) < 1e-6);

    // Complete remaining sources so play() resolves.
    ctx.sources[1].finish();
    ctx.sources[2].finish();
    const res = await playPromise;
    assert.equal(res.chunks, 3);
    assert.equal(res.played, true);
    assert.equal(res.interrupted, false);
    assert.ok(res.audio instanceof Object && res.audio.pcm.length > 0);
    assert.equal(player.retainedAudio, res.audio);
    assert.equal(player.state, "idle");
    assert.ok(states.includes("playing") && states.includes("paused"));

    // 2. Barge-in: starting a new play() interrupts a stalled upstream stream immediately.
    async function* stalledStream() {
        yield { pcm: new Float32Array([0.5]), sampleRate: 10, duration: 0.5, pauseMs: 0 };
        await new Promise(() => {}); // Simulate slow LLM stall.
    }
    const firstPlay = player.play(stalledStream());
    await new Promise((r) => setTimeout(r, 20));
    const sourceFromFirst = ctx.sources.at(-1);
    const secondPlay = player.play({ pcm: new Float32Array([0.9]), sampleRate: 10, duration: 0.2 });
    const firstResult = await firstPlay;
    assert.equal(firstResult.interrupted, true);
    assert.equal(sourceFromFirst.stopped, true);
    assert.equal(player.retainedAudio, null, "retainAudio defaults to false");
    ctx.sources.at(-1).finish();
    const secondResult = await secondPlay;
    assert.equal(secondResult.chunks, 1);
    assert.equal(secondResult.interrupted, false);
    assert.equal(secondResult.audio, null);

    // 2b. External AbortSignal aborts playback immediately, stops sources, and closes upstream iterator.
    let abortedClosed = false;
    const abortCtrl = new AbortController();
    async function* abortableStream() {
        try {
            yield { pcm: new Float32Array([0.3]), sampleRate: 10, duration: 1.5, pauseMs: 0 };
            yield { pcm: new Float32Array([0.4]), sampleRate: 10, duration: 1.5, pauseMs: 0 };
        } finally {
            abortedClosed = true;
        }
    }
    const abortedPlay = player.play(abortableStream(), { signal: abortCtrl.signal });
    await new Promise((r) => setTimeout(r, 20));
    const sourceBeforeAbort = ctx.sources.at(-1);
    abortCtrl.abort();
    await assert.rejects(abortedPlay, (err) => err instanceof DOMException && err.name === "AbortError");
    assert.equal(sourceBeforeAbort.stopped, true);
    assert.equal(abortedClosed, true);
    assert.equal(player.state, "idle");

    // 3. Autoplay-blocked browser (suspended context whose resume() hangs) must not deadlock play().
    const blockedCtx = createMockAudioContext({ initialState: "suspended", hangResume: true });
    const blockedPlayer = new AudioStreamPlayer({ audioContext: blockedCtx });
    const blockedRes = await blockedPlayer.play(
        { pcm: new Float32Array([0.1, 0.2]), sampleRate: 10, duration: 0.2 },
        { retainAudio: true },
    );
    assert.equal(blockedRes.played, false);
    assert.equal(blockedRes.chunks, 1);
    assert.ok(blockedRes.audio && blockedRes.audio.pcm.length === 2);
    assert.equal(blockedPlayer.state, "idle");

    // 4. Caller-injected AudioContext is not closed by dispose().
    player.dispose();
    assert.equal(ctx.closed, false);
});

test("web/package.json lists valid SDK files and exports", () => {
    const pkgUrl = new URL("../web/package.json", import.meta.url);
    const pkg = JSON.parse(readFileSync(pkgUrl, "utf8"));
    assert.equal(pkg.name, "@314rock/p-run");
    assert.equal(pkg.type, "module");
    assert.equal(pkg.sideEffects, false);
    assert.equal(pkg.exports["."].import, "./p-run.mjs");
    assert.equal(pkg.exports["."].types, "./p-run.d.mts");
    for (const file of pkg.files) {
        if (file.endsWith(".wasm")) continue;
        assert.ok(existsSync(new URL(`../web/${file}`, import.meta.url)), `missing packaged file: web/${file}`);
    }
});

test("AudioStreamPlayer accepts synchronous iterables and handles failed input", async () => {
    const ctx = createMockAudioContext();
    const player = new AudioStreamPlayer({ audioContext: ctx });
    const chunk = { pcm: new Float32Array([0.25]), sampleRate: 10 };
    const playback = player.play([chunk]);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(ctx.sources.length, 1);
    ctx.sources[0].finish();
    assert.equal((await playback).chunks, 1);

    const failure = new Error("stream failed");
    async function* failingStream() {
        yield chunk;
        throw failure;
    }
    await assert.rejects(player.play(failingStream()), failure);
    assert.equal(ctx.sources.at(-1).stopped, true);
    assert.equal(player.state, "idle");

    let closed = false;
    function* invalidStream() {
        try {
            yield {};
        } finally {
            closed = true;
        }
    }
    await assert.rejects(player.play(invalidStream()), /invalid audio chunk/);
    assert.equal(closed, true);
    player.dispose();
});

test("AudioStreamPlayer can collect streamed PCM when Web Audio is unavailable", async () => {
    const player = new AudioStreamPlayer();
    assert.equal(await player.unlock(), false);
    const pcm = new Float32Array([0.25, -0.25]);
    const result = await player.play([{ pcm, sampleRate: 44100 }], { retainAudio: true });
    assert.equal(result.played, false);
    assert.deepEqual(result.audio, { pcm, sampleRate: 44100 });
    assert.equal(player.state, "idle");
    player.dispose();
});

test("AudioStreamPlayer stream errors cause no unhandledRejection and Stop -> Speak reuses session cleanly", { timeout: 3000 }, async () => {
    const unhandled = [];
    const onUnhandled = (reason) => unhandled.push(reason);
    process.on("unhandledRejection", onUnhandled);
    try {
        // 1. Failing upstream stream rejects play() cleanly with zero unhandled rejections.
        const ctx = createMockAudioContext();
        const player = new AudioStreamPlayer({ audioContext: ctx });
        async function* failingStream() {
            yield { pcm: new Float32Array([0.1]), sampleRate: 10, duration: 0.1, pauseMs: 0 };
            await new Promise((r) => setTimeout(r, 5));
            throw new Error("synthesis boom");
        }
        await assert.rejects(player.play(failingStream()), /synthesis boom/);
        await new Promise((r) => setTimeout(r, 20));
        assert.deepEqual(unhandled, [], "failing stream must not leak an unhandledRejection");
        assert.equal(player.state, "idle");

        // 2. Stop -> Speak: aborting while parked at yield queues stream-close ahead of the next Speak.
        let activeStreamId = null;
        class StrictStreamWorker {
            #listeners = new Map();
            #cancelled = new Set();
            #queue = Promise.resolve();
            addEventListener(type, fn) {
                if (!this.#listeners.has(type)) this.#listeners.set(type, []);
                this.#listeners.get(type).push(fn);
            }
            #emit(data) {
                for (const fn of this.#listeners.get("message") ?? []) fn({ data });
            }
            postMessage(data) {
                if (data.type === "cancel") {
                    this.#cancelled.add(data.targetId);
                    return;
                }
                this.#queue = this.#queue.then(async () => {
                    if (data.type === "stream-start") {
                        if (activeStreamId !== null) {
                            this.#emit({ id: data.id, error: "Close the active synthesis stream first." });
                            return;
                        }
                        activeStreamId = data.streamId;
                        this.#emit({ id: data.id, result: { streamId: data.streamId } });
                    } else if (data.type === "stream-next") {
                        if (activeStreamId !== data.streamId || this.#cancelled.has(data.streamId)) {
                            this.#emit({ id: data.id, result: null });
                            return;
                        }
                        this.#emit({
                            id: data.id,
                            result: {
                                pcm: new Float32Array([0.2, 0.3]),
                                sampleRate: 10,
                                duration: 0.2,
                                chunkIndex: 0,
                                pauseMs: 0,
                                isLast: true,
                                mode: "w4a8-sym",
                                steps: 5,
                                first: true,
                                synthesisMs: 5,
                                rtf: 0.025,
                                linearMemoryBytes: 1024,
                            },
                        });
                    } else if (data.type === "stream-close") {
                        if (activeStreamId === data.streamId) activeStreamId = null;
                        this.#cancelled.delete(data.streamId);
                        this.#emit({ id: data.id, result: true });
                    }
                });
            }
            terminate() {}
        }

        const origWorker = globalThis.Worker;
        globalThis.Worker = StrictStreamWorker;
        try {
            const tts = new PRun();
            const ctrl1 = new AbortController();
            const s1 = tts.synthesizeStream("First sentence.", { language: "en", signal: ctrl1.signal });
            const first = await s1.next(); // Generator is now parked at `yield`.
            assert.equal(first.done, false);
            assert.notEqual(activeStreamId, null);

            // Simulate clicking Stop then immediately clicking Speak without awaiting s1.return().
            ctrl1.abort();
            const play2 = player.play(tts.synthesizeStream("Second sentence.", { language: "en" }));
            await new Promise((r) => setTimeout(r, 20));
            ctx.sources.at(-1).finish();
            const res2 = await play2;
            assert.equal(res2.chunks, 1);
            assert.equal(res2.interrupted, false);
            assert.equal(activeStreamId, null);

            // The first worker reply may still be pending when the user stops.
            const pending = new AbortController();
            const stopped = tts.synthesizeStream("Pending.", { signal: pending.signal }).next();
            const stoppedResult = assert.rejects(stopped, { name: "AbortError" });
            pending.abort();
            const next = tts.synthesizeStream("Restart.", { language: "en" });
            assert.equal((await next.next()).done, false);
            await stoppedResult;
            await next.return();
            tts.dispose();
        } finally {
            globalThis.Worker = origWorker;
        }
    } finally {
        process.off("unhandledRejection", onUnhandled);
    }
});

test("resolveThreadCount validates 1/2/4/auto and falls back to 1 without crossOriginIsolated", () => {
    assert.equal(resolveThreadCount(1), 1);
    assert.equal(resolveThreadCount(2), 1); // Node globalThis.crossOriginIsolated is false -> automatic 1t fallback.
    assert.equal(resolveThreadCount(4), 1);
    assert.equal(resolveThreadCount("auto"), 1);
    for (const bad of [0, 3, 8, "2", null]) {
        assert.throws(() => resolveThreadCount(bad), TypeError);
    }
    const origWorker = globalThis.Worker;
    class DummyWorker {
        addEventListener() {}
        postMessage() {}
        terminate() {}
    }
    globalThis.Worker = DummyWorker;
    try {
        assert.throws(() => new PRun({ threads: 3 }), TypeError);
        const tts = new PRun({ threads: 4, simd: "relaxed-sdot" });
        tts.dispose();
    } finally {
        globalThis.Worker = origWorker;
    }
});

test("Smart Auto Runtime: micro-probe validation, 15%/5% hysteresis, no auto SDOT, and versioned cache", () => {
    for (const relaxedSimd of [false, true]) {
        for (const shared of [false, true]) {
            const bytes = buildProbeModuleBytes({ relaxedSimd, shared });
            assert.equal(WebAssembly.validate(bytes), true, `invalid probe (relaxed=${relaxedSimd}, shared=${shared})`);
        }
    }

    const caps = detectCapabilities({
        simd128: true,
        relaxedSimd: true,
        relaxedSdot: true,
        crossOriginIsolated: true,
        sharedMemory: true,
        hasWorker: true,
        hardwareConcurrency: 8,
        deviceMemory: 8,
        platform: "chromium",
    });
    const builds = {
        simd128: true,
        "relaxed-simd": true,
        "relaxed-sdot": true,
        "simd128-threads": true,
        "relaxed-simd-threads": true,
        "relaxed-sdot-threads": true,
    };

    // Never auto-select experimental SDOT even when much faster.
    const noAutoSdot = chooseBestCandidate([
        { simd: "simd128", threads: 1, ms: 100 },
        { simd: "relaxed-sdot", threads: 1, ms: 40 },
        { simd: "relaxed-sdot", threads: 4, ms: 15 },
        { simd: "simd128", threads: 2, ms: 80 },
    ], { capabilities: caps, availableBuilds: builds });
    assert.equal(noAutoSdot.simd, "simd128");
    assert.equal(noAutoSdot.threads, 2);

    // 15% thread hysteresis prefers fewer threads when close.
    const closeThreads = chooseBestCandidate([
        { simd: "simd128", threads: 1, ms: 100 },
        { simd: "simd128", threads: 2, ms: 87 }, // 13% gain < 15% -> stay 1t
        { simd: "simd128", threads: 4, ms: 86 }, // 14% gain < 15% -> stay 1t
    ], { capabilities: caps, availableBuilds: builds });
    assert.equal(closeThreads.threads, 1);

    // 5% SIMD hysteresis prefers bit-exact simd128 unless relaxed-simd is >= 5% faster.
    const closeSimd = chooseBestCandidate([
        { simd: "simd128", threads: 1, ms: 100 },
        { simd: "relaxed-simd", threads: 1, ms: 96 }, // 4% gain < 5% -> keep simd128
    ], { capabilities: caps, availableBuilds: builds });
    assert.equal(closeSimd.simd, "simd128");

    const fastRelaxed = chooseBestCandidate([
        { simd: "simd128", threads: 1, ms: 100 },
        { simd: "relaxed-simd", threads: 1, ms: 93 }, // 7% gain >= 5% -> pick relaxed-simd
        { simd: "relaxed-simd", threads: 2, ms: 55 },
        { simd: "relaxed-simd", threads: 4, ms: 34 },
    ], { capabilities: caps, availableBuilds: builds });
    assert.equal(fastRelaxed.simd, "relaxed-simd");
    assert.equal(fastRelaxed.threads, 4);

    // Low RAM (<= 2 GiB) caps thread count at 2.
    const lowRam = chooseBestCandidate([
        { simd: "simd128", threads: 1, ms: 100 },
        { simd: "simd128", threads: 2, ms: 55 },
        { simd: "simd128", threads: 4, ms: 30 },
    ], { capabilities: { ...caps, deviceMemory: 2 }, availableBuilds: builds });
    assert.equal(lowRam.threads, 2);

    // Versioned cache round-trip, invalidation, and clearAutoCache isolation.
    const map = new Map([["unrelated", "keep"]]);
    const storage = {
        get length() { return map.size; },
        key: (i) => Array.from(map.keys())[i] ?? null,
        getItem: (k) => (map.has(k) ? map.get(k) : null),
        setItem: (k, v) => map.set(k, v),
        removeItem: (k) => map.delete(k),
    };
    const keyA = getAutoCacheKey({ runtimeVersion: RUNTIME_VERSION, modelId: "compact", capabilities: caps });
    const keyB = getAutoCacheKey({ runtimeVersion: RUNTIME_VERSION, modelId: "balanced", capabilities: caps });
    const keyOld = getAutoCacheKey({ runtimeVersion: "0.3.0-alpha", modelId: "compact", capabilities: caps });
    assert.notEqual(keyA, keyB);
    assert.notEqual(keyA, keyOld);
    assert.equal(writeCachedDecision(keyA, { simd: "simd128", threads: 4, reason: "test" }, storage), true);
    assert.equal(readCachedDecision(keyA, storage)?.threads, 4);
    storage.setItem(keyA, JSON.stringify({ runtimeVersion: "0.3.0-alpha", probeVersion: 1, simd: "simd128", threads: 4 }));
    assert.equal(readCachedDecision(keyA, storage), null);
    assert.equal(clearAutoCache(storage), 1);
    assert.equal(storage.getItem("unrelated"), "keep");
});

test("PRun proxies helper workers on the main thread, blocks runtime switch during synthesis, and cleans up", async () => {
    const origWorker = globalThis.Worker;
    const spawned = [];
    let mainWorker;
    class MockWorker {
        #listeners = new Map();
        terminated = false;
        messages = [];
        constructor(url) {
            this.url = String(url);
            spawned.push(this);
            if (spawned.length === 1) mainWorker = this;
        }
        addEventListener(type, fn) {
            if (!this.#listeners.has(type)) this.#listeners.set(type, []);
            this.#listeners.get(type).push(fn);
        }
        emit(type, data) {
            for (const fn of this.#listeners.get(type) ?? []) fn({ data });
        }
        postMessage(data) {
            this.messages.push(data);
            if (this === mainWorker && data.type === "stream-start") {
                queueMicrotask(() => this.emit("message", { id: data.id, result: { streamId: data.streamId } }));
            } else if (this === mainWorker && data.type === "stream-next") {
                // Park the stream active until cancelled.
                this._pendingNext = data.id;
            } else if (this === mainWorker && data.type === "stream-close") {
                queueMicrotask(() => this.emit("message", { id: data.id, result: true }));
            }
        }
        terminate() {
            this.terminated = true;
        }
    }
    globalThis.Worker = MockWorker;
    try {
        const tts = new PRun();
        // Simulate worker.mjs requesting 3 helper workers on the main thread.
        mainWorker.emit("message", {
            helperRpc: true,
            rpcId: 1,
            type: "helper-spawn",
            module: {},
            memory: {},
            workers: [
                { handle: 1, stackTop: 1024, tlsPtr: 0 },
                { handle: 2, stackTop: 2048, tlsPtr: 0 },
                { handle: 3, stackTop: 3072, tlsPtr: 0 },
            ],
        });
        await new Promise((r) => setTimeout(r, 10));
        assert.equal(tts.activeHelperWorkerCount, 3);
        const reply = mainWorker.messages.find((m) => m.helperRpcReply && m.rpcId === 1);
        assert.ok(reply && reply.result > 0);

        // Verify load() rejects while synthesis is active.
        const ctrl = new AbortController();
        const stream = tts.synthesizeStream("Hello world.", { language: "en", signal: ctrl.signal });
        const nextPromise = stream.next();
        await new Promise((r) => setTimeout(r, 10));
        await assert.rejects(
            tts.load(new Blob([Uint8Array.of(1)])),
            /Cannot load or switch runtime while synthesis is active/,
        );
        ctrl.abort();
        await assert.rejects(nextPromise, { name: "AbortError" });

        // Release helper group cleanly and verify zero leaks.
        for (const h of spawned.slice(1)) h.emit("message", { status: "exited" });
        mainWorker.emit("message", { helperRpc: true, rpcId: 2, type: "helper-release", token: reply.result, timeoutMs: 100 });
        await new Promise((r) => setTimeout(r, 15));
        assert.equal(tts.activeHelperWorkerCount, 0);
        assert.ok(spawned.slice(1).every((w) => w.terminated));

        tts.dispose();
        assert.equal(mainWorker.terminated, true);
    } finally {
        globalThis.Worker = origWorker;
    }
});

test("cancelling load during helper spawn waits for the token and releases the group", async () => {
    const messages = [];
    let receive;
    const script = readFileSync(new URL("../web/worker.mjs", import.meta.url), "utf8")
        .replace(/^import [^\n]+/, "const Runtime = MockRuntime;");
    class MockRuntime {
        constructor({ helperSpawner }) {
            this.helpers = helperSpawner;
        }
        async load(_source, _config, _progress, signal) {
            const token = await this.helpers.spawnSession({ workers: [], signal });
            try {
                signal.throwIfAborted();
            } finally {
                await this.helpers.releaseSession(token);
            }
        }
    }
    runInNewContext(script, {
        MockRuntime,
        AbortController,
        DOMException,
        self: {
            addEventListener(_event, handler) { receive = (data) => handler({ data }); },
            postMessage(data) { messages.push(data); },
        },
    });
    const tick = () => new Promise((resolve) => setImmediate(resolve));

    receive({ type: "load", id: 11 });
    await tick();
    const spawn = messages.shift();
    assert.equal(spawn.type, "helper-spawn");

    receive({ type: "cancel", targetId: 11 });
    await tick();
    assert.equal(messages.length, 0, "spawn ownership is still pending");

    receive({ helperRpcReply: true, rpcId: spawn.rpcId, result: 41 });
    await tick();
    const release = messages.shift();
    assert.equal(release.type, "helper-release");
    assert.equal(release.token, 41);
    receive({ helperRpcReply: true, rpcId: release.rpcId, result: true });
    await tick();
    assert.equal(messages[0].id, 11);
    assert.equal(messages[0].errorName, "AbortError");
});

test("Service Worker injects COOP/COEP/CORP isolation headers for navigation, shell, and Hub models", async (t) => {
    const modelBase = "https://huggingface.co/owner/model/resolve/0123456789012345678901234567890123456789/";
    const downloadUrl = new URL("supertonic-3-compact.prk?v=test", modelBase).href;
    const disk = new Map();
    const cache = {
        async match(key) { return disk.has(key) ? new Response(disk.get(key)) : undefined; },
        async put(key, response) { disk.set(key, await response.arrayBuffer()); },
    };
    const networkFetch = t.mock.fn(async () => new Response(Uint8Array.of(1, 2, 3), {
        headers: { "Content-Type": "application/octet-stream", "Content-Length": "3" },
    }));
    const first = interceptModel(cache, networkFetch, downloadUrl, modelBase);
    const resp = await first.response;
    assert.equal(resp.headers.get("Cross-Origin-Opener-Policy"), "same-origin");
    assert.equal(resp.headers.get("Cross-Origin-Embedder-Policy"), "require-corp");
    assert.equal(resp.headers.get("Cross-Origin-Resource-Policy"), "cross-origin");
    assert.deepEqual(new Uint8Array(await resp.arrayBuffer()), Uint8Array.of(1, 2, 3));
    await first.settlement;

    // Offline cache hit also retains COOP/COEP/CORP headers.
    const cached = interceptModel(cache, networkFetch, downloadUrl, modelBase);
    const cachedResp = await cached.response;
    assert.equal(cachedResp.headers.get("Cross-Origin-Opener-Policy"), "same-origin");
    assert.equal(cachedResp.headers.get("Cross-Origin-Embedder-Policy"), "require-corp");
    assert.equal(cachedResp.headers.get("Cross-Origin-Resource-Policy"), "cross-origin");
    assert.equal(networkFetch.mock.callCount(), 1);
});

test("Service Worker caches PRK URLs for both Supertonic 3 and HolosTTS", async (t) => {
    const cases = [
        {
            downloadUrl: `${PROFILES.compact.url}?v=s3`,
            expectedKey: "https://example.test/p-run/assets/supertonic-3-compact.prk?v=s3",
        },
        {
            downloadUrl: `${PROFILES["holos-compact"].url}?v=hl`,
            expectedKey: "https://example.test/p-run/assets/holostts-compact.prk?v=hl",
        },
    ];
    for (const { downloadUrl, expectedKey } of cases) {
        const disk = new Map();
        const cache = {
            async match(key) { return disk.has(key) ? new Response(disk.get(key)) : undefined; },
            async put(key, response) { disk.set(key, await response.arrayBuffer()); },
        };
        const networkFetch = t.mock.fn(async () => new Response(Uint8Array.of(9, 8, 7), {
            headers: { "Content-Type": "application/octet-stream", "Content-Length": "3" },
        }));
        const first = interceptModel(cache, networkFetch, downloadUrl);
        assert.deepEqual(new Uint8Array(await (await first.response).arrayBuffer()), Uint8Array.of(9, 8, 7));
        await first.settlement;
        assert.deepEqual([...disk.keys()], [expectedKey]);
        const hit = interceptModel(cache, networkFetch, downloadUrl);
        assert.deepEqual(new Uint8Array(await (await hit.response).arrayBuffer()), Uint8Array.of(9, 8, 7));
        assert.equal(networkFetch.mock.callCount(), 1);
    }
});

test("Runtime.load exposes PRK architecture, exact 314rock author tag, and voices when exported", async (t) => {
    const memory = new WebAssembly.Memory({ initial: 1 });
    const enc = new TextEncoder();
    const exports = {
        memory,
        p_run_alloc: () => 256,
        p_run_free_bytes() {},
        p_run_init_owned: () => 1,
        p_run_free() {},
        p_run_model_sample_rate: () => 24000,
        p_run_model_supports_w4a8: () => 1,
        p_run_model_voice_count: () => 2,
        p_run_model_voice_name(_model, idx, buf, cap) {
            const name = enc.encode(idx === 0 ? "Speaker_0" : "Speaker_1");
            const n = Math.min(name.length, cap - 1);
            new Uint8Array(memory.buffer, buf, n).set(name.subarray(0, n));
            new Uint8Array(memory.buffer)[buf + n] = 0;
            return name.length;
        },
        p_run_model_architecture(_model, buf, cap) {
            const arch = enc.encode("holos-v1");
            const n = Math.min(arch.length, cap - 1);
            new Uint8Array(memory.buffer, buf, n).set(arch.subarray(0, n));
            new Uint8Array(memory.buffer)[buf + n] = 0;
            return arch.length;
        },
        p_run_model_author(_model, buf, cap) {
            const tag = Uint8Array.of(0x33, 0x31, 0x34, 0x72, 0x6f, 0x63, 0x6b);
            const n = Math.min(tag.length, cap);
            new Uint8Array(memory.buffer, buf, n).set(tag.subarray(0, n));
            return tag.length;
        },
        p_run_session_new_with_backend: () => 2,
        p_run_session_free() {},
        p_run_stream_new: () => 3,
    };
    t.mock.method(WebAssembly, "instantiateStreaming", async () => ({ instance: { exports } }));
    t.mock.method(globalThis, "fetch", async () => new Response(new Uint8Array([0]), {
        headers: { "Content-Type": "application/wasm" },
    }));
    for (const [simd, supportedModes] of [
        ["simd128", ["float"]],
        ["relaxed-simd", ["float", "w4a8-asym", "w4a8-sym"]],
    ]) {
        const runtime = new Runtime();
        const loaded = await runtime.load(
            new Blob([Uint8Array.of(1, 2, 3)]),
            {
                simd,
                threads: 1,
                autoTune: "off",
                hostCapabilities: { simd128: true, relaxedSimd: true },
                urls: { [simd]: `https://example.test/p-run-${simd}.wasm` },
            },
            () => {},
        );
        assert.deepEqual(loaded.capabilities, {
            sampleRate: 24000,
            supportedModes,
            voices: ["Speaker_0", "Speaker_1"],
            architecture: "holos-v1",
            author: "314rock",
            simd,
            streaming: true,
        });
    }
});
