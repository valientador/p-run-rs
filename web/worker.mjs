import { normalizeSynthesisOptions, Runtime } from "./runtime.mjs";

let helperRpcId = 0;
const helperRpcs = new Map();

function callMainHelperRpc(type, payload, signal = null) {
    const rpcId = ++helperRpcId;
    return new Promise((resolve, reject) => {
        if (signal?.aborted) {
            reject(new DOMException("The P-Run operation was aborted.", "AbortError"));
            return;
        }
        // After posting a spawn, wait for its ownership reply even if the caller aborts.
        // The coordinator needs the token to stop the group before releasing WASM memory.
        helperRpcs.set(rpcId, { resolve, reject });
        try {
            self.postMessage({ helperRpc: true, rpcId, type, ...payload });
        } catch (error) {
            helperRpcs.delete(rpcId);
            reject(error);
        }
    });
}

// Proxies helper-worker creation to the main thread so Safari/WebKit
// (which lacks nested Web Workers) runs shared-memory WASM Threads cleanly.
const mainThreadHelperSpawner = {
    async spawnSession({ module, memory, helperWorkerUrl, workers, signal }) {
        return callMainHelperRpc("helper-spawn", { module, memory, helperWorkerUrl, workers }, signal);
    },
    async releaseSession(token, { timeoutMs = 300 } = {}) {
        await callMainHelperRpc("helper-release", { token, timeoutMs });
    },
    async spawnProbe({ module, memory, helperWorkerUrl, helperCount, timeoutMs, signal }) {
        return callMainHelperRpc("probe-spawn", { module, memory, helperWorkerUrl, helperCount, timeoutMs }, signal);
    },
    async releaseProbe(token) {
        await callMainHelperRpc("probe-release", { token, timeoutMs: 250 });
    },
};

const runtime = new Runtime({ helperSpawner: mainThreadHelperSpawner });
let queue = Promise.resolve();
const cancelled = new Set();
const loadAborts = new Map();
const streams = new Map();

function abortError() {
    return new DOMException("The P-Run operation was aborted.", "AbortError");
}

function serializeError(error) {
    if (error instanceof DOMException && error.name === "AbortError") {
        return { error: error.message || "Aborted", errorName: "AbortError" };
    }
    if (error instanceof Error) {
        return { error: error.message, errorName: error.name };
    }
    return { error: String(error), errorName: "Error" };
}

self.addEventListener("message", ({ data }) => {
    // Resolve main-thread helper worker RPC replies out-of-band so they never deadlock behind `queue`.
    if (data?.helperRpcReply) {
        const pending = helperRpcs.get(data.rpcId);
        if (!pending) return;
        helperRpcs.delete(data.rpcId);
        if ("error" in data) pending.reject(new Error(data.error));
        else pending.resolve(data.result);
        return;
    }

    // Handle cancellation out-of-band so it never stalls behind the active queue item.
    if (data.type === "cancel") {
        const target = data.targetId;
        cancelled.add(target);
        loadAborts.get(target)?.abort();
        const stream = streams.get(target);
        if (stream) runtime.cancelStream(stream);
        return;
    }

    // Serialize WASM session mutations so model/session state remains safe.
    queue = queue.then(async () => {
        const { id, type } = data;
        try {
            if (cancelled.has(id)) {
                cancelled.delete(id);
                throw abortError();
            }
            if (type === "load") {
                const controller = new AbortController();
                loadAborts.set(id, controller);
                try {
                    const result = await runtime.load(
                        data.source,
                        data.config,
                        (loadedBytes, totalBytes) => {
                            self.postMessage({ id, progress: { loadedBytes, totalBytes } });
                        },
                        controller.signal,
                    );
                    if (cancelled.has(id)) throw abortError();
                    self.postMessage({ id, result });
                } finally {
                    loadAborts.delete(id);
                    cancelled.delete(id);
                }
            } else if (type === "diagnostics") {
                self.postMessage({ id, result: runtime.getDiagnostics() });
            } else if (type === "synthesize") {
                const normalized = normalizeSynthesisOptions(data.options);
                await runtime.ensureSession(normalized.mode);
                const result = runtime.synthesize(data.text, normalized);
                self.postMessage({ id, result }, [result.pcm.buffer]);
            } else if (type === "stream-start") {
                const streamId = data.streamId;
                if (cancelled.has(streamId)) {
                    cancelled.delete(streamId);
                    throw abortError();
                }
                const normalized = normalizeSynthesisOptions(data.options);
                await runtime.ensureSession(normalized.mode);
                const handle = runtime.startStream(data.text, normalized);
                streams.set(streamId, handle);
                self.postMessage({ id, result: { streamId } });
            } else if (type === "stream-push") {
                const handle = streams.get(data.streamId);
                if (!handle || cancelled.has(data.streamId)) throw abortError();
                runtime.pushStreamText(handle, data.text);
                self.postMessage({ id, result: true });
            } else if (type === "stream-finish") {
                const handle = streams.get(data.streamId);
                if (handle) runtime.finishStream(handle);
                self.postMessage({ id, result: true });
            } else if (type === "stream-next") {
                const handle = streams.get(data.streamId);
                if (!handle || cancelled.has(data.streamId)) {
                    self.postMessage({ id, result: null });
                    return;
                }
                const chunk = runtime.nextStreamChunk(handle);
                if (chunk) {
                    self.postMessage({ id, result: chunk }, [chunk.pcm.buffer]);
                } else {
                    self.postMessage({ id, result: null });
                }
            } else if (type === "stream-close") {
                const handle = streams.get(data.streamId);
                streams.delete(data.streamId);
                cancelled.delete(data.streamId);
                if (handle) runtime.closeStream(handle);
                self.postMessage({ id, result: true });
            } else {
                throw new Error("Unknown P-Run request.");
            }
        } catch (error) {
            self.postMessage({ id, ...serializeError(error) });
        }
    });
});
