function createAbortError() {
    return new DOMException("The P-Run playback was aborted.", "AbortError");
}

function isAudioChunk(value) {
    return Boolean(
        value
        && typeof value === "object"
        && value.pcm instanceof Float32Array
        && typeof value.sampleRate === "number"
        && Number.isFinite(value.sampleRate)
        && value.sampleRate > 0,
    );
}

function isIterable(value) {
    return value != null
        && typeof value === "object"
        && (typeof value[Symbol.asyncIterator] === "function" || typeof value[Symbol.iterator] === "function");
}

async function closeIterator(iterator) {
    try {
        await iterator?.return?.();
    } catch {
        // Preserve the playback error or cancellation.
    }
}

export function joinAudioChunks(chunks, sampleRate) {
    let totalSamples = 0;
    for (const item of chunks) {
        const pauseSamples = item.pauseMs ? Math.round((item.pauseMs * sampleRate) / 1000) : 0;
        totalSamples += item.pcm.length + pauseSamples;
    }
    const merged = new Float32Array(totalSamples);
    let offset = 0;
    for (const item of chunks) {
        merged.set(item.pcm, offset);
        const pauseSamples = item.pauseMs ? Math.round((item.pauseMs * sampleRate) / 1000) : 0;
        offset += item.pcm.length + pauseSamples;
    }
    return merged;
}

export class AudioStreamPlayer {
    #context = null;
    #ownsContext = false;
    #maxBufferedSeconds;
    #leadTimeSeconds;
    #onStateChange;
    #state = "idle";
    #generation = 0;
    #nextStartTime = 0;
    #activeSources = new Set();
    #activeIterator = null;
    #waiters = new Set();
    #retainedAudio = null;

    constructor({
        maxBufferedSeconds = 12,
        leadTimeSeconds = 0.02,
        audioContext = null,
        onStateChange,
    } = {}) {
        if (typeof maxBufferedSeconds !== "number" || !Number.isFinite(maxBufferedSeconds) || maxBufferedSeconds <= 0) {
            throw new TypeError("maxBufferedSeconds must be a positive finite number.");
        }
        if (typeof leadTimeSeconds !== "number" || !Number.isFinite(leadTimeSeconds) || leadTimeSeconds < 0) {
            throw new TypeError("leadTimeSeconds must be a non-negative finite number.");
        }
        this.#maxBufferedSeconds = maxBufferedSeconds;
        this.#leadTimeSeconds = leadTimeSeconds;
        this.#onStateChange = typeof onStateChange === "function" ? onStateChange : undefined;
        if (audioContext) {
            this.#context = audioContext;
            this.#ownsContext = false;
        }
    }

    get state() {
        return this.#state;
    }

    get bufferedSeconds() {
        if (!this.#context || this.#state === "idle" || this.#activeSources.size === 0) return 0;
        return Math.max(0, this.#nextStartTime - this.#context.currentTime);
    }

    get retainedAudio() {
        return this.#retainedAudio;
    }

    clearRetainedAudio() {
        this.#retainedAudio = null;
    }

    #setState(next) {
        if (this.#state === next) return;
        this.#state = next;
        this.#onStateChange?.(next);
    }

    #notifyWaiters() {
        if (this.#waiters.size === 0) return;
        const list = [...this.#waiters];
        this.#waiters.clear();
        for (const wake of list) wake();
    }

    #waitForSignal(timeoutMs = null) {
        return new Promise((resolve) => {
            let timer;
            const wake = () => {
                if (timer !== undefined) clearTimeout(timer);
                this.#waiters.delete(wake);
                resolve();
            };
            this.#waiters.add(wake);
            if (timeoutMs !== null) {
                timer = setTimeout(wake, timeoutMs);
            }
        });
    }

    #ensureContext() {
        if (this.#context) return this.#context;
        const Context = globalThis.AudioContext ?? globalThis.webkitAudioContext;
        if (!Context) return null;
        this.#context = new Context();
        this.#ownsContext = true;
        return this.#context;
    }

    async unlock() {
        const ctx = this.#ensureContext();
        if (!ctx) return false;
        if (ctx.state === "suspended" && typeof ctx.resume === "function") {
            await ctx.resume();
        }
        return ctx.state === "running";
    }

    #stopSources() {
        for (const source of this.#activeSources) {
            source.onended = null;
            try {
                source.stop();
            } catch {
                // Source may have already finished.
            }
            try {
                source.disconnect();
            } catch {
                // Ignore disconnect errors on torn-down contexts.
            }
        }
        this.#activeSources.clear();
        this.#nextStartTime = 0;
    }

    #interruptCurrent() {
        this.#generation += 1;
        const iter = this.#activeIterator;
        this.#activeIterator = null;
        this.#stopSources();
        void closeIterator(iter);
        this.#notifyWaiters();
    }

    stop() {
        this.#interruptCurrent();
        this.#setState("idle");
    }

    async pause() {
        if (this.#state !== "playing") return;
        this.#setState("paused");
        if (this.#context && typeof this.#context.suspend === "function") {
            await this.#context.suspend();
        }
    }

    async resume() {
        if (this.#state !== "paused") return;
        if (this.#context && typeof this.#context.resume === "function") {
            await this.#context.resume();
        }
        if (this.#state === "paused") {
            this.#setState("playing");
            this.#notifyWaiters();
        }
    }

    #scheduleChunk(chunk, gen) {
        const ctx = this.#context;
        if (gen !== this.#generation || !ctx || ctx.state !== "running") return false;
        const buffer = ctx.createBuffer(1, chunk.pcm.length, chunk.sampleRate);
        buffer.copyToChannel(chunk.pcm, 0);
        const source = ctx.createBufferSource();
        source.buffer = buffer;
        source.connect(ctx.destination);
        const duration = typeof chunk.duration === "number" && Number.isFinite(chunk.duration)
            ? chunk.duration
            : chunk.pcm.length / chunk.sampleRate;
        const pauseSec = chunk.pauseMs ? chunk.pauseMs / 1000 : 0;
        const startAt = Math.max(ctx.currentTime + this.#leadTimeSeconds, this.#nextStartTime);
        this.#activeSources.add(source);
        source.onended = () => {
            try {
                source.disconnect();
            } catch {
                // Ignore disconnect errors.
            }
            this.#activeSources.delete(source);
            if (gen === this.#generation) {
                this.#notifyWaiters();
            }
        };
        source.start(startAt);
        this.#nextStartTime = startAt + duration + pauseSec;
        return true;
    }

    async play(input, { signal, retainAudio = false, onChunk } = {}) {
        const single = isAudioChunk(input);
        const iterable = !single && isIterable(input);
        if (!single && !iterable) {
            throw new TypeError("Provide a synthesis stream (async iterable) or an audio chunk with pcm and sampleRate.");
        }

        // Barge-in: immediately interrupt any previous playback before starting the next one.
        this.#interruptCurrent();
        if (signal?.aborted) {
            this.#setState("idle");
            throw createAbortError();
        }

        const gen = this.#generation;
        this.#retainedAudio = null;

        const ctx = this.#ensureContext();
        if (ctx?.state === "suspended" && typeof ctx.resume === "function") {
            // Avoid hanging indefinitely on autoplay-blocked browsers (e.g. iOS Safari outside a user gesture).
            await Promise.race([
                ctx.resume().catch(() => {}),
                new Promise((resolve) => setTimeout(resolve, 40)),
            ]);
            if (gen !== this.#generation) {
                return { chunks: 0, duration: 0, played: false, interrupted: true, audio: null };
            }
            if (signal?.aborted) {
                this.#setState("idle");
                throw createAbortError();
            }
        }

        let aborted = false;
        const onAbort = () => {
            aborted = true;
            if (gen === this.#generation) {
                this.#interruptCurrent();
                this.#setState("idle");
            }
        };
        signal?.addEventListener("abort", onAbort, { once: true });

        this.#setState("playing");

        const collected = retainAudio ? [] : null;
        let chunkCount = 0;
        let totalDuration = 0;
        let sampleRate = 44100;
        let played = false;
        let iterator = null;

        try {
            if (single) {
                const chunk = input;
                if (chunk.pcm.length > 0) {
                    const duration = typeof chunk.duration === "number" && Number.isFinite(chunk.duration)
                        ? chunk.duration
                        : chunk.pcm.length / chunk.sampleRate;
                    sampleRate = chunk.sampleRate;
                    chunkCount = 1;
                    totalDuration = duration;
                    if (collected) collected.push({ pcm: chunk.pcm, pauseMs: chunk.pauseMs ?? 0 });
                    onChunk?.(chunk);
                    if (this.#scheduleChunk(chunk, gen)) played = true;
                }
            } else {
                const getIter = input[Symbol.asyncIterator] ?? input[Symbol.iterator];
                iterator = getIter.call(input);
                this.#activeIterator = iterator;

                let sawLastChunk = false;
                for (;;) {
                    while (
                        gen === this.#generation
                        && !aborted
                        && !sawLastChunk
                        && (
                            this.#state === "paused"
                            || (ctx?.state === "running" && this.bufferedSeconds >= this.#maxBufferedSeconds)
                        )
                    ) {
                        const waitMs = this.#state === "paused"
                            ? null
                            : Math.min(
                                250,
                                Math.max(15, Math.ceil((this.bufferedSeconds - this.#maxBufferedSeconds) * 1000) + 10),
                            );
                        await this.#waitForSignal(waitMs);
                    }
                    if (aborted) throw createAbortError();
                    if (gen !== this.#generation) break;

                    const nextPromise = Promise.resolve(iterator.next());
                    let check;
                    const interrupted = new Promise((resolve) => {
                        check = () => {
                            if (aborted || gen !== this.#generation) {
                                resolve(null);
                            } else {
                                this.#waiters.add(check);
                            }
                        };
                        check();
                    });
                    const step = await Promise.race([nextPromise, interrupted]).finally(() => {
                        this.#waiters.delete(check);
                    });
                    if (aborted) throw createAbortError();
                    if (gen !== this.#generation || step === null) break;
                    if (step.done) {
                        this.#activeIterator = null;
                        break;
                    }

                    const chunk = step.value;
                    if (!isAudioChunk(chunk)) {
                        throw new TypeError("Stream yielded an invalid audio chunk.");
                    }
                    if (chunk.pcm.length === 0) continue;

                    const duration = typeof chunk.duration === "number" && Number.isFinite(chunk.duration)
                        ? chunk.duration
                        : chunk.pcm.length / chunk.sampleRate;
                    if (chunkCount === 0) sampleRate = chunk.sampleRate;
                    chunkCount += 1;
                    totalDuration += duration;
                    if (collected) collected.push({ pcm: chunk.pcm, pauseMs: chunk.pauseMs ?? 0 });
                    onChunk?.(chunk);
                    if (this.#scheduleChunk(chunk, gen)) played = true;
                    if (chunk.isLast) sawLastChunk = true;
                }
            }

            // Drain scheduled audio sources until playback completes or is interrupted.
            while (gen === this.#generation && !aborted && this.#activeSources.size > 0) {
                await this.#waitForSignal();
            }
            if (aborted) throw createAbortError();

            const interrupted = gen !== this.#generation;
            let audio = null;
            if (collected && collected.length > 0) {
                audio = { pcm: joinAudioChunks(collected, sampleRate), sampleRate };
                if (!interrupted) this.#retainedAudio = audio;
            }
            return { chunks: chunkCount, duration: totalDuration, played, interrupted, audio };
        } finally {
            signal?.removeEventListener("abort", onAbort);
            if (iterator && this.#activeIterator === iterator) {
                this.#activeIterator = null;
                void closeIterator(iterator);
            }
            if (gen === this.#generation) {
                this.#stopSources();
                this.#setState("idle");
            }
        }
    }

    dispose() {
        this.stop();
        this.#retainedAudio = null;
        if (this.#context && this.#ownsContext && typeof this.#context.close === "function") {
            this.#context.close().catch(() => {});
        }
        this.#context = null;
        this.#ownsContext = false;
    }
}
