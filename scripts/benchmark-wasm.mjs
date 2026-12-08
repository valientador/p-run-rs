import { createHash } from "node:crypto";
import fs from "node:fs";

const [binary, modelPath, warmupArg, runsArg, text, pcmPath, ...flags] = process.argv.slice(2);
const warmup = Number(warmupArg);
const runs = Number(runsArg);

function flagValue(name, fallback) {
    const idx = flags.indexOf(name);
    if (idx < 0) return fallback;
    if (idx + 1 >= flags.length) throw new Error(`missing value for ${name}`);
    return flags[idx + 1];
}

const persistent = flags.includes("--session");
const measureHeap = flags.includes("--heap");
const singleInstance = flags.includes("--single-instance");
const pairIndex = flags.indexOf("--paired-reference");
const pairedSession = flags.includes("--paired-session");
const compareInteger = flags.includes("--compare-integer");
const backend = flags.includes("--integer-symmetric") ? 2 : flags.includes("--integer") ? 1 : 0;

const steps = Number(flagValue("--steps", "8"));
const speed = Number(flagValue("--speed", "1.05"));
const seed = BigInt(flagValue("--seed", "42"));
const language = flagValue("--language", "uk");
const voice = flagValue("--voice", "M1");
const referencePcmPath = flagValue("--reference-pcm", null);
const profileJsonPath = flagValue("--profile-json", null);

if (!Number.isInteger(steps) || steps < 1 || steps > 100) throw new Error(`invalid --steps ${steps}`);
if (!Number.isFinite(Math.fround(speed)) || Math.fround(speed) <= 0) throw new Error(`invalid --speed ${speed}`);
if (seed < 0n || seed > 0xffff_ffff_ffff_ffffn) throw new Error(`invalid --seed ${seed}`);
if (backend !== 0 && !persistent) throw new Error("integer benchmark requires --session");
if (compareInteger && (pairIndex >= 0 || measureHeap || backend !== 0 || !persistent || profileJsonPath)) {
    throw new Error("--compare-integer requires an uninstrumented --session build");
}
if (profileJsonPath && (!persistent || pairIndex >= 0 || measureHeap)) {
    throw new Error("--profile-json requires --session without --heap or --paired-reference");
}

const modelSize = fs.statSync(modelPath).size;
const wasm = fs.readFileSync(binary);
const compileStart = performance.now();
const module = await WebAssembly.compile(wasm);
const compileMs = performance.now() - compileStart;
const references = new Map();

function allocate(exports, size) {
    const result = exports.p_run_alloc(size) >>> 0;
    if (!result) throw new Error("WASM allocation failed");
    return result;
}

function string(exports, text) {
    const bytes = new TextEncoder().encode(text + "\0");
    const ptr = allocate(exports, bytes.length);
    new Uint8Array(exports.memory.buffer, ptr, bytes.length).set(bytes);
    return [ptr, bytes.length];
}

function readModel(exports) {
    const ptr = allocate(exports, modelSize);
    const fd = fs.openSync(modelPath, "r");
    try {
        const bytes = new Uint8Array(exports.memory.buffer, ptr, modelSize);
        for (let offset = 0; offset < bytes.length;) {
            const read = fs.readSync(fd, bytes, offset, Math.min(256 * 1024, bytes.length - offset), null);
            if (read === 0) throw new Error("unexpected end of model file");
            offset += read;
        }
    } finally {
        fs.closeSync(fd);
    }
    const model = exports.p_run_init_owned(ptr, modelSize) >>> 0;
    if (!model) throw new Error("WASM model initialization failed");
    return model;
}

function instantiateModule(mod) {
    const needsClock = WebAssembly.Module.imports(mod).some(
        (imp) => imp.module === "env" && imp.name === "p_run_perf_now_ms",
    );
    const imports = needsClock ? { env: { p_run_perf_now_ms: () => performance.now() } } : {};
    return new WebAssembly.Instance(mod, imports).exports;
}

function createInstance(mod, isPersistent, isHeap, modeBackend, refKey) {
    const instantiateStart = performance.now();
    const t = instantiateModule(mod);
    const instantiate_ms = performance.now() - instantiateStart;
    const loadStart = performance.now();
    const model = readModel(t);
    const load = {
        ms: performance.now() - loadStart,
        linear_memory_bytes: t.memory.buffer.byteLength,
    };
    const sessionStart = performance.now();
    const session = isPersistent
        ? ((modeBackend ? t.p_run_session_new_with_backend(model, 1, modeBackend) : t.p_run_session_new(model, 1)) >>> 0)
        : 0;
    const session_create_ms = performance.now() - sessionStart;
    if (isPersistent && !session) throw new Error("WASM session creation failed");
    const input = [string(t, text), string(t, language), string(t, voice)];
    const [phrase, lang, voicePtr] = input.map(([ptr]) => ptr);
    const out = allocate(t, 12);
    const opts = allocate(t, 24);
    const heap = isHeap ? allocate(t, 24) : 0;
    const settings = new DataView(t.memory.buffer, opts, 24);
    settings.setUint32(0, steps, true);
    settings.setFloat32(4, speed, true);
    settings.setBigUint64(8, seed, true);
    settings.setUint32(16, 1, true);

    const synthesizePcm = isPersistent
        ? (isHeap ? t.p_run_wasm_profile_session_synthesize_pcm : t.p_run_session_synthesize_pcm)
        : (isHeap ? t.p_run_wasm_profile_synthesize_pcm : t.p_run_synthesize_pcm);

    function synthesize(savePath) {
        const start = performance.now();
        const status = synthesizePcm(session || model, phrase, lang, voicePtr, opts, out, heap);
        const ms = performance.now() - start;
        if (status !== 0) throw new Error(`WASM synthesis status ${status}`);
        const memory = t.memory.buffer;
        const audio = new DataView(memory, out, 12);
        const samples = audio.getUint32(4, true);
        const sample_rate = audio.getUint32(8, true);
        const pcm = Buffer.from(memory, audio.getUint32(0, true), samples * 4);
        const digest = createHash("sha256").update(pcm).digest("hex");
        let reference = references.get(refKey);
        if (!reference) {
            if (samples === 0 || new Float32Array(memory, pcm.byteOffset, samples).some(x => !Number.isFinite(x))) {
                throw new Error("invalid WASM PCM");
            }
            reference = { digest, samples, sample_rate };
            references.set(refKey, reference);
        }
        if (digest !== reference.digest || samples !== reference.samples || sample_rate !== reference.sample_rate) {
            throw new Error(`WASM PCM differs between requests (${refKey})`);
        }
        if (savePath && savePath !== "-") fs.writeFileSync(savePath, pcm);
        if (!isPersistent) t.p_run_free_pcm(out);
        const result = { ms, linear_memory_bytes: memory.byteLength };
        if (isHeap) {
            const names = ["allocations", "reallocations", "requested_bytes", "heap_peak_bytes",
                "heap_peak_growth_bytes", "live_bytes"];
            const bytes = new DataView(memory, heap, 24);
            result.heap = Object.fromEntries(names.map((key, i) => [key, bytes.getUint32(i * 4, true)]));
        }
        return result;
    }

    function synthesizeProfiled() {
        if (typeof t.p_run_wasm_profile_session_json !== "function") {
            throw new Error("WASM binary was not compiled with --features c-api,wasm-profile");
        }
        const jsonOut = allocate(t, 8);
        try {
            const clockIters = 10000;
            const clockOverheadMs = t.p_run_wasm_profile_clock_overhead(clockIters);
            const start = performance.now();
            const status = t.p_run_wasm_profile_session_json(session, phrase, lang, voicePtr, opts, out, jsonOut);
            const wallMs = performance.now() - start;
            if (status !== 0) throw new Error(`WASM profiled synthesis status ${status}`);
            const memory = t.memory.buffer;
            const jsonView = new DataView(memory, jsonOut, 8);
            const jsonPtr = jsonView.getUint32(0, true);
            const jsonLen = jsonView.getUint32(4, true);
            const jsonText = Buffer.from(memory, jsonPtr, jsonLen).toString("utf8");
            t.p_run_free_bytes(jsonPtr, jsonLen);
            return {
                wall_ms: wallMs,
                clock_overhead_iters: clockIters,
                clock_overhead_ms: clockOverheadMs,
                clock_ns_per_call: (clockOverheadMs * 1e6) / clockIters,
                profile: JSON.parse(jsonText),
            };
        } finally {
            t.p_run_free_bytes(jsonOut, 8);
        }
    }

    function close() {
        for (const args of input) t.p_run_free_bytes(...args);
        t.p_run_free_bytes(opts, 24);
        t.p_run_free_bytes(out, 12);
        if (heap) t.p_run_free_bytes(heap, 24);
        if (session) t.p_run_session_free(session);
        t.p_run_free(model);
    }
    return { load, synthesize, synthesizeProfiled, close, instantiate_ms, session_create_ms, backend: modeBackend, refKey };
}

function runInstance(repeats, savePcm) {
    const refKey = `single:${backend}`;
    const state = createInstance(module, persistent, measureHeap, backend, refKey);
    const first = state.synthesize(savePcm ? pcmPath : null);
    for (let i = 0; repeats && i < warmup; i++) state.synthesize(false);
    const repeat = Array.from({ length: repeats }, () => state.synthesize(false));
    state.close();
    return {
        load: state.load, first, repeat, backend, refKey,
        instantiate_ms: state.instantiate_ms, session_create_ms: state.session_create_ms,
    };
}

function finish(rows, compiledMs) {
    const [warmed] = rows;
    const reference = references.get(warmed.refKey);
    return {
        engine: `Node ${process.version} (V8 ${process.versions.v8})`,
        options: { steps, speed, seed: seed.toString(), language, voice, backend: warmed.backend },
        compile_ms: compiledMs,
        instantiate_ms: rows.map(row => row.instantiate_ms),
        session_create_ms: warmed.session_create_ms,
        load: rows.map(row => row.load),
        first: rows.map(row => row.first),
        repeat: warmed.repeat,
        samples: reference.samples,
        sample_rate: reference.sample_rate,
        pcm_sha256: reference.digest,
    };
}

function interleave(states) {
    for (const { state, savePath } of states) {
        state.first = state.synthesize(savePath);
        state.repeat = [];
    }
    for (let i = 0; i < warmup + runs; i++) {
        // Rotate the order, so no mode always benefits from running first.
        for (let offset = 0; offset < states.length; offset++) {
            const { state } = states[(i + offset) % states.length];
            const measurement = state.synthesize(false);
            if (i >= warmup) state.repeat.push(measurement);
        }
    }
    return Object.fromEntries(states.map(({ label, state, compiledMs }) => {
        state.close();
        return [label, finish([state], compiledMs)];
    }));
}

if (profileJsonPath) {
    const state = createInstance(module, true, false, backend, `profile:${backend}`);
    // Warm up unprofiled first, then collect profiled sample.
    state.synthesize(pcmPath === "-" ? null : pcmPath);
    for (let i = 0; i < warmup; i++) state.synthesize(false);
    const unprofiledRuns = Array.from({ length: Math.max(runs, 1) }, () => state.synthesize(false).ms);
    const prof = state.synthesizeProfiled();
    state.close();
    const output = {
        engine: `Node ${process.version} (V8 ${process.versions.v8})`,
        options: { steps, speed, seed: seed.toString(), language, voice, backend },
        unprofiled_ms: unprofiledRuns,
        ...prof,
    };
    const json = JSON.stringify(output);
    if (profileJsonPath === "-") console.log(json);
    else {
        fs.writeFileSync(profileJsonPath, json);
        console.log(JSON.stringify({
            profile_written: profileJsonPath,
            unprofiled_ms: unprofiledRuns,
            profiled_wall_ms: prof.wall_ms,
            clock_ns_per_call: prof.clock_ns_per_call,
        }));
    }
} else if (compareInteger) {
    const labels = ["float", "asym", "sym"];
    const results = interleave(labels.map((label, mode) => ({
        label,
        state: createInstance(module, true, false, mode, `compare:${label}:${mode}`),
        compiledMs: compileMs,
        savePath: pcmPath === "-" ? null : `${pcmPath}-${label}.f32`,
    })));
    console.log(JSON.stringify(results));
} else if (pairIndex >= 0) {
    if (!persistent || measureHeap || !flags[pairIndex + 1]) {
        throw new Error("--paired-reference requires the reference path and --session without --heap");
    }
    const bytes = fs.readFileSync(flags[pairIndex + 1]);
    const started = performance.now();
    const baseline = await WebAssembly.compile(bytes);
    const baselineCompileMs = performance.now() - started;
    // The original Float one-shot/session comparison requires identical PCM.
    const referenceKey = !pairedSession && backend === 0 ? "candidate:0" : "reference";
    const reference = createInstance(
        baseline,
        pairedSession,
        false,
        pairedSession ? backend : 0,
        referenceKey,
    );
    const session = createInstance(module, true, false, backend, `candidate:${backend}`);
    console.log(JSON.stringify(interleave([
        { label: "reference", state: reference, compiledMs: baselineCompileMs, savePath: referencePcmPath },
        { label: "session", state: session, compiledMs: compileMs, savePath: pcmPath === "-" ? null : pcmPath },
    ])));
} else {
    if (!singleInstance) runInstance(0, false);
    global.gc?.();
    const warmed = runInstance(runs, true);
    const cold = [warmed];
    for (let i = 1; !singleInstance && i < runs; i++) {
        global.gc?.();
        cold.push(runInstance(0, false));
    }
    console.log(JSON.stringify(finish(cold, compileMs)));
}
