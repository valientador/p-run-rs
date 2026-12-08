import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createReadStream, openAsBlob } from "node:fs";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";
import { PRun } from "../web/p-run.mjs";

// Adapt Node workers to the browser API so the SDK uses its normal helper-worker path.
if (!isMainThread) {
    globalThis.self = {
        addEventListener(type, callback, { once = false } = {}) {
            parentPort[once ? "once" : "on"](type, (data) => callback({ data }));
        },
        postMessage: (data, transfer) => parentPort.postMessage(data, transfer),
    };
    globalThis.fetch = async (url, { signal } = {}) => {
        signal?.throwIfAborted();
        const path = new URL(url);
        if (path.pathname.endsWith(".prk")) {
            const model = await openAsBlob(path);
            return new Response(model.stream(), { headers: { "Content-Length": String(model.size) } });
        }
        const bytes = await readFile(path, { signal });
        return new Response(bytes, { headers: { "Content-Type": "application/wasm" } });
    };
    await import(workerData.module);
}

class BrowserWorker extends EventTarget {
    #worker;

    constructor(url) {
        super();
        this.#worker = new Worker(new URL(import.meta.url), { workerData: { module: String(url) } });
        this.#worker.on("message", (data) => this.dispatchEvent(new MessageEvent("message", { data })));
        this.#worker.on("messageerror", (data) => this.dispatchEvent(new MessageEvent("messageerror", { data })));
        this.#worker.on("error", (error) => {
            const event = new Event("error");
            event.message = error.message;
            this.dispatchEvent(event);
        });
    }

    postMessage(data, transfer) {
        this.#worker.postMessage(data, transfer);
    }

    terminate() {
        this.#worker.terminate();
    }
}

function checkPcm(audio, fixture, label) {
    assert.equal(audio.sampleRate, fixture.sampleRate, `${label} sample rate`);
    assert.equal(audio.pcm.length, fixture.samples, `${label} sample count`);
    assert(audio.pcm.every(Number.isFinite), `${label} contains non-finite PCM`);
}

function pcmHash(pcm) {
    const bytes = Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength);
    return createHash("sha256").update(bytes).digest("hex");
}

function checkHash(pcm, expected, label) {
    assert.equal(pcmHash(pcm), expected, `${label} PCM SHA-256 changed`);
}

function checkTolerance(pcm, reference, limits, label) {
    let peakAbs = 0;
    let errorEnergy = 0;
    let referenceEnergy = 0;
    for (let i = 0; i < reference.length; i++) {
        const delta = pcm[i] - reference[i];
        peakAbs = Math.max(peakAbs, Math.abs(delta));
        errorEnergy += delta ** 2;
        referenceEnergy += reference[i] ** 2;
    }
    const relativeRms = Math.sqrt(errorEnergy / referenceEnergy);
    assert(peakAbs <= limits.peakAbs && relativeRms <= limits.relativeRms,
        `${label} PCM outside tolerance: peak ${peakAbs} (limit ${limits.peakAbs}), relative RMS ${relativeRms} (limit ${limits.relativeRms})`);
    return `peak ${peakAbs.toPrecision(4)}, relative RMS ${relativeRms.toPrecision(4)}`;
}

if (isMainThread) {
    test("Compact WASM PCM regression", { timeout: 180_000 }, async (t) => {
        const fixture = JSON.parse(await readFile(new URL("./fixtures/wasm-pcm.json", import.meta.url), "utf8"));
        const model = process.env.PRUN_PCM_MODEL
            ? pathToFileURL(process.env.PRUN_PCM_MODEL)
            : new URL("../web/assets/supertonic-3-compact.prk", import.meta.url);
        const hash = createHash("sha256");
        for await (const chunk of createReadStream(model)) hash.update(chunk);
        const actualSha = hash.digest("hex");
        assert.equal(actualSha, fixture.modelSha256, `Use the pinned Compact PCM fixture model (got ${actualSha})`);

        globalThis.Worker = BrowserWorker;
        globalThis.crossOriginIsolated = true;
        // Exercise all helper counts even on smaller CI runners.
        Object.defineProperty(globalThis, "navigator", { value: { hardwareConcurrency: 4 }, configurable: true });

        const references = new Map();
        for (const simd of ["simd128", "relaxed-simd"]) {
            for (const threads of [1, 2, 4]) {
                await t.test(`${simd} ${threads}t`, async (run) => {
                    const engine = new PRun({ simd, threads, autoTune: "off" });
                    try {
                        const loaded = await engine.load(model);
                        assert.equal(loaded.simd, simd);
                        assert.equal(loaded.threads, threads);
                        for (const [mode, expected] of Object.entries(fixture.simd128Sha256)) {
                            const label = `${simd} ${threads}t ${mode}`;
                            const options = { ...fixture.options, mode };
                            const audio = await engine.synthesize(fixture.text, options);
                            assert.equal(audio.simd, simd, `${label} selected build`);
                            assert.equal(audio.threads, threads, `${label} active threads`);
                            checkPcm(audio, fixture, label);
                            if (simd === "simd128") {
                                checkHash(audio.pcm, expected, label);
                                if (threads === 1) references.set(mode, audio.pcm);
                            } else {
                                const reference = references.get(mode);
                                assert(reference, `${mode}: the golden SIMD128 run must pass first`);
                                const metrics = checkTolerance(audio.pcm, reference, fixture.relaxedSimdTolerance[mode], label);
                                run.diagnostic(`${mode}: ${metrics}`);
                            }
                            if (threads === 1) {
                                const repeat = await engine.synthesize(fixture.text, options);
                                checkPcm(repeat, fixture, `${label} repeat`);
                                checkHash(repeat.pcm, pcmHash(audio.pcm), `${label} repeat`);
                            }
                        }
                    } finally {
                        engine.dispose();
                    }
                });
            }
        }

        await t.test("same-length corrupted PCM fails both gates", () => {
            const reference = references.get("float");
            assert(reference, "The golden SIMD128 Float run must pass first");
            const corrupt = reference.slice();
            corrupt[Math.floor(corrupt.length / 2)] += 0.25;
            checkPcm({ pcm: corrupt, sampleRate: fixture.sampleRate }, fixture, "corruption control");
            assert.throws(() => checkHash(corrupt, fixture.simd128Sha256.float, "corruption control"), /PCM SHA-256 changed/);
            assert.throws(() => checkTolerance(corrupt, reference, fixture.relaxedSimdTolerance.float, "corruption control"), /PCM outside tolerance/);
        });
    });
}
