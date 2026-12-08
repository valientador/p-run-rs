import { resolveProfile } from "./profiles.mjs";

export const DEFAULT_CACHE_NAME = "p-run-models-v1";
const CACHE_HIGH_WATER_MARK = 32 * 1024 * 1024;

function abortError() {
    return new DOMException("The P-Run operation was aborted.", "AbortError");
}

async function openModelCache(cacheName = DEFAULT_CACHE_NAME) {
    if (typeof globalThis.caches?.open !== "function") return null;
    try {
        return await globalThis.caches.open(cacheName);
    } catch {
        return null;
    }
}

function buildCacheHeaders(sourceHeaders, expectedBytes) {
    const headers = new Headers();
    const contentType = sourceHeaders.get("Content-Type");
    if (contentType) headers.set("Content-Type", contentType);
    const contentEncoding = sourceHeaders.get("Content-Encoding");
    if (contentEncoding) headers.set("Content-Encoding", contentEncoding);
    const contentLength = sourceHeaders.get("Content-Length");
    if (contentLength) {
        headers.set("Content-Length", contentLength);
    } else if (Number.isSafeInteger(expectedBytes) && expectedBytes > 0 && (!contentEncoding || contentEncoding === "identity")) {
        headers.set("Content-Length", String(expectedBytes));
    }
    return headers;
}

/**
 * Fetches a model URL with optional streaming Cache Storage write-through.
 * Uses a bounded 4 MiB queue for the background cache branch so slow disks or
 * quota errors never buffer the whole PRK file in JS heap or block loading.
 */
export async function cachedModelFetch(
    url,
    { signal, cacheKey = url, cacheName = DEFAULT_CACHE_NAME, expectedBytes } = {},
) {
    if (signal?.aborted) throw abortError();

    const cache = await openModelCache(cacheName);
    if (cache) {
        try {
            const hit = await cache.match(cacheKey);
            if (signal?.aborted) throw abortError();
            if (hit) {
                return { response: hit, fromCache: true, cacheCommit: Promise.resolve(true) };
            }
        } catch (error) {
            if (signal?.aborted) throw abortError();
            // Fall through to network when cache lookup fails.
        }
    }

    const response = await fetch(url, signal ? { signal } : undefined);
    if (!cache || response.status !== 200 || !response.body) {
        return { response, fromCache: false, cacheCommit: Promise.resolve(false) };
    }

    const init = {
        status: response.status,
        statusText: response.statusText,
        headers: buildCacheHeaders(response.headers, expectedBytes),
    };

    let cacheController;
    const cacheBody = new ReadableStream(
        {
            start(controller) {
                cacheController = controller;
            },
            cancel() {
                cacheController = undefined;
            },
        },
        new ByteLengthQueuingStrategy({ highWaterMark: CACHE_HIGH_WATER_MARK }),
    );

    function stopCaching(error) {
        if (!cacheController) return;
        const ctrl = cacheController;
        cacheController = undefined;
        try {
            ctrl.error(error);
        } catch {
            // Stream may already be closed or errored.
        }
    }

    const cacheCommit = (async () => {
        try {
            await cache.put(cacheKey, new Response(cacheBody, init));
            return true;
        } catch (error) {
            stopCaching(error);
            return false;
        }
    })();

    const reader = response.body.getReader();
    let receivedBytes = 0;

    const body = new ReadableStream({
        async pull(controller) {
            try {
                const { done, value } = await reader.read();
                if (done) {
                    if (
                        Number.isSafeInteger(expectedBytes)
                        && expectedBytes > 0
                        && receivedBytes !== expectedBytes
                    ) {
                        stopCaching(new Error("Incomplete model download was not cached."));
                    } else if (cacheController) {
                        const ctrl = cacheController;
                        cacheController = undefined;
                        ctrl.close();
                    }
                    controller.close();
                } else {
                    receivedBytes += value.byteLength;
                    if (
                        Number.isSafeInteger(expectedBytes)
                        && expectedBytes > 0
                        && receivedBytes > expectedBytes
                    ) {
                        stopCaching(new Error("Oversized model download was not cached."));
                    } else if (cacheController && cacheController.desiredSize < value.byteLength) {
                        stopCaching(new Error("Model cache could not keep up with the download."));
                    }
                    cacheController?.enqueue(value);
                    controller.enqueue(value);
                }
            } catch (error) {
                stopCaching(error);
                controller.error(error);
            }
        },
        cancel(reason) {
            stopCaching(reason ?? new Error("Model download cancelled."));
            return reader.cancel(reason);
        },
    });

    return { response: new Response(body, init), fromCache: false, cacheCommit };
}

export async function isProfileCached(profileId, { cacheName = DEFAULT_CACHE_NAME } = {}) {
    const profile = resolveProfile(profileId);
    const cache = await openModelCache(cacheName);
    if (!cache) return false;
    try {
        const hit = await cache.match(profile.cacheKey);
        return Boolean(hit);
    } catch {
        return false;
    }
}

export async function clearModelCache({ cacheName = DEFAULT_CACHE_NAME } = {}) {
    if (typeof globalThis.caches?.delete !== "function") return false;
    try {
        return await globalThis.caches.delete(cacheName);
    } catch {
        return false;
    }
}
