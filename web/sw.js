const scope = self.registration.scope;
const scopeUrl = new URL(scope);
const prefix = `p-run:${scope}:`;
const shellCache = prefix + "shell-__PRUN_BUILD__";
const modelCache = prefix + "models-__PRUN_MODELS_SHA__";
const url = (path) => new URL(path, scope).href;
const index = url("index.html");
const hostedModels = "__PRUN_MODEL_BASE__";
const modelBase = /^https?:\/\//.test(hostedModels) ? hostedModels : url("assets/");
const supertonicPrkBase = "https://huggingface.co/314rock/supertonic-3-prk/resolve/01b3645b77d22abbe96d25c3e6b66697326eca56/";
const holosPrkBase = "https://huggingface.co/314rock/holostts-prk/resolve/3b553a1d6e5661bd0ff96d9569c246a19f427d87/";
const supertonicProfiles = ["small", "compact", "balanced", "int8", "fp32"];
const holosProfiles = ["quality", "balanced", "compact", "small", "mini", "nano"];
const modelPaths = new Map([
    // Unified Supertonic 3 PRK v1 profiles (local assets, configured Hub base, and default HF PRK repo).
    ...supertonicProfiles.flatMap((profile) => {
        const file = `supertonic-3-${profile}.prk`;
        const local = url(`assets/${file}`);
        return [
            [local, local],
            [new URL(file, modelBase).href, local],
            [new URL(file, supertonicPrkBase).href, local],
        ];
    }),
    // HolosTTS PRK v1 profiles.
    ...holosProfiles.flatMap((profile) => {
        const file = `holostts-${profile}.prk`;
        const local = url(`assets/${file}`);
        return [
            [local, local],
            [new URL(file, modelBase).href, local],
            [new URL(file, holosPrkBase).href, local],
        ];
    }),
]);
const coreShell = new Set([
    "index.html", "styles.css", "demo.mjs", "p-run.mjs", "auto.mjs", "runtime.mjs",
    "segmenter.mjs", "player.mjs", "profiles.mjs", "cache.mjs", "worker.mjs", "wasm-worker.mjs",
    "model-license.txt", "model-notice.txt", "ipa-uk-license.txt", "assets/models.json",
    "assets/p-run-simd128.wasm", "assets/p-run-relaxed-simd.wasm",
].map(url));
const optionalShell = new Set([
    "assets/p-run-simd128-threads.wasm",
    "assets/p-run-relaxed-simd-threads.wasm",
    "assets/p-run-relaxed-sdot.wasm",
    "assets/p-run-relaxed-sdot-threads.wasm",
].map(url));

function buildIsolatedHeaders(sourceHeaders) {
    if (typeof Headers === "function") {
        const headers = new Headers(sourceHeaders);
        headers.set("Cross-Origin-Opener-Policy", "same-origin");
        headers.set("Cross-Origin-Embedder-Policy", "require-corp");
        headers.set("Cross-Origin-Resource-Policy", "cross-origin");
        return headers;
    }
    const headers = {};
    if (sourceHeaders && typeof sourceHeaders.forEach === "function") {
        sourceHeaders.forEach((value, key) => { headers[key] = value; });
    }
    headers["Cross-Origin-Opener-Policy"] = "same-origin";
    headers["Cross-Origin-Embedder-Policy"] = "require-corp";
    headers["Cross-Origin-Resource-Policy"] = "cross-origin";
    return headers;
}

function withIsolationHeaders(response) {
    if (!response || response.status === 0 || response.type === "opaque") {
        return response;
    }
    const nullBody = response.status === 204 || response.status === 205 || response.status === 304;
    return new Response(nullBody ? null : response.body, {
        status: response.status,
        statusText: response.statusText,
        headers: buildIsolatedHeaders(response.headers),
    });
}

self.addEventListener("install", (event) => {
    event.waitUntil((async () => {
        const cache = await caches.open(shellCache);
        await cache.addAll([...coreShell].map((asset) => new Request(asset, { cache: "reload" })));
        await Promise.allSettled([...optionalShell].map(async (asset) => {
            const response = await fetch(new Request(asset, { cache: "reload" }));
            if (response.ok) await cache.put(asset, response);
        }));
        await self.skipWaiting();
    })());
});

self.addEventListener("activate", (event) => {
    event.waitUntil((async () => {
        const names = await caches.keys();
        await Promise.all(names
            .filter((name) => name.startsWith(prefix) && name !== shellCache && name !== modelCache)
            .map((name) => caches.delete(name)));
        await self.clients.claim();
    })());
});

async function serveShell(request, key, fallbackKey = null) {
    const cache = await caches.open(shellCache);
    const hit = await cache.match(key);
    if (hit) return withIsolationHeaders(hit);
    try {
        const response = await fetch(request);
        if (response.ok && (coreShell.has(key) || optionalShell.has(key))) {
            cache.put(key, response.clone()).catch(() => {});
        }
        return withIsolationHeaders(response);
    } catch (error) {
        if (fallbackKey) {
            const fallback = await cache.match(fallbackKey);
            if (fallback) return withIsolationHeaders(fallback);
        }
        throw error;
    }
}

async function serveModel(request, key) {
    let cache;
    try {
        cache = await caches.open(modelCache);
        const hit = await cache.match(key);
        if (hit) return { response: withIsolationHeaders(hit) };
    } catch {
        return { response: withIsolationHeaders(await fetch(request)) };
    }
    const response = await fetch(request);
    if (response.status !== 200 || !response.body) {
        return { response: withIsolationHeaders(response) };
    }

    const isolatedHeaders = buildIsolatedHeaders(response.headers);
    const init = {
        headers: isolatedHeaders,
        status: response.status,
        statusText: response.statusText,
    };
    let cacheController;
    const cacheBody = new ReadableStream({
        start(controller) { cacheController = controller; },
        cancel() { cacheController = undefined; },
    }, new ByteLengthQueuingStrategy({ highWaterMark: 32 * 1024 * 1024 }));
    function stopCaching(error) {
        cacheController?.error(error);
        cacheController = undefined;
    }

    const cached = (async () => {
        try {
            await cache.put(key, new Response(cacheBody, init));
        } catch (error) {
            stopCaching(error);
            return;
        }
        const clients = await self.clients.matchAll({ type: "window" });
        for (const client of clients) client.postMessage({ type: "model-cached", url: request.url });
    })();

    const reader = response.body.getReader();
    const body = new ReadableStream({
        async pull(controller) {
            try {
                const { done, value } = await reader.read();
                if (done) {
                    cacheController?.close();
                    cacheController = undefined;
                    controller.close();
                } else {
                    // Drop the optional cache write if it falls behind, without buffering the whole model.
                    if (cacheController && cacheController.desiredSize < value.byteLength) {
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
            stopCaching(reason);
            return reader.cancel(reason);
        },
    });
    return { response: new Response(body, init), cached };
}

self.addEventListener("fetch", (event) => {
    const { request } = event;
    if (request.method !== "GET") return;
    if (request.cache === "only-if-cached" && request.mode !== "same-origin") return;
    const asset = new URL(request.url);
    const cachePath = modelPaths.get(asset.origin + asset.pathname);
    if (cachePath && !request.headers.has("Range")) {
        // Identical models keep their offline key when the download host changes.
        const model = serveModel(request, cachePath + asset.search);
        event.respondWith(model.then(({ response }) => response));
        event.waitUntil(model.then(({ cached }) => cached).catch(() => {}));
        return;
    }
    const baseAssetUrl = asset.origin + asset.pathname;
    if (coreShell.has(request.url) || optionalShell.has(request.url)) {
        event.respondWith(serveShell(request, request.url));
        return;
    }
    if (request.mode === "navigate" && asset.origin === scopeUrl.origin && request.url.startsWith(scope)) {
        const navKey = baseAssetUrl === scope ? index : baseAssetUrl;
        event.respondWith(serveShell(request, navKey, index));
        return;
    }
    if (asset.origin === scopeUrl.origin && request.url.startsWith(scope)) {
        event.respondWith(serveShell(request, baseAssetUrl));
    }
});
