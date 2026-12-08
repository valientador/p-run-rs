import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../../", import.meta.url));
const args = process.argv.slice(2);
function argVal(flag, fallback = null) {
    const i = args.indexOf(flag);
    return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
}

const baseWasmPath = argVal("--base");
const candWasmPath = argVal("--cand");
const outJsonPath = argVal("--out");
const modelsDir = argVal("--models", path.join(root, "web", "assets"));
const runs = Number(argVal("--runs", "5"));
const warmup = Number(argVal("--warmup", "2"));
const modeName = argVal("--mode", "sym"); // float | asym | sym
const matrixMode = args.includes("--full-matrix") ? "full" : argVal("--suite", "primary");

if (args.includes("--help") || !baseWasmPath || !candWasmPath) {
    const usage = "Usage: node ab_bench.mjs --base <base.wasm> --cand <cand.wasm> [--models web/assets] [--runs 5] [--warmup 2] [--mode float|asym|sym] [--suite primary|long|full] [--out file.json]";
    if (args.includes("--help")) {
        console.log(usage);
        process.exit(0);
    }
    console.error(usage);
    process.exit(1);
}

const backendMap = { float: 0, asym: 1, sym: 2 };
const backend = backendMap[modeName];
if (backend === undefined) throw new Error(`Unknown --mode ${modeName}`);

const TEXTS = {
    uk_4s: "Привіт, світе! Сьогодні чудовий день.",
    uk_10s: "Привіт, світе! Сьогодні чудовий день. Локальний синтез мовлення працює прямо у браузері без сервера. Якість звуку залишається високою навіть при компактному розмірі моделі.",
    uk_20s: "Привіт, світе! Сьогодні чудовий день. Локальний синтез мовлення працює прямо у браузері без сервера. Якість звуку залишається високою навіть при компактному розмірі моделі. Швидкий потоковий синтез дозволяє чути перші слова майже миттєво, не чекаючи завершення всього абзацу. Усі обчислення виконуються на пристрої користувача, тому текст ніколи не покидає браузер і система продовжує працювати навіть без доступу до інтернету.",
    stream_4sent: "Привіт, світе! Сьогодні чудовий день. Локальний синтез мовлення працює прямо у браузері без сервера. Звук починається вже після першого речення.",
};

function stats(values) {
    const sorted = values.slice().sort((a, b) => a - b);
    const n = sorted.length;
    const median = n % 2 === 1 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
    const mean = sorted.reduce((a, b) => a + b, 0) / n;
    const variance = sorted.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, n - 1);
    const sd = Math.sqrt(variance);
    return {
        n,
        median: Number(median.toFixed(2)),
        min: Number(sorted[0].toFixed(2)),
        max: Number(sorted[n - 1].toFixed(2)),
        mean: Number(mean.toFixed(2)),
        cv_pct: Number(((sd / mean) * 100).toFixed(2)),
        raw: values.map((v) => Number(v.toFixed(2))),
    };
}

function createRunner(mod, modelBytes, text, steps, modeBackend) {
    const t = new WebAssembly.Instance(mod, {}).exports;
    const alloc = (size) => {
        const ptr = t.p_run_alloc(size) >>> 0;
        if (!ptr) throw new Error("p_run_alloc failed");
        return ptr;
    };
    const mkStr = (s) => {
        const enc = new TextEncoder().encode(s + "\0");
        const ptr = alloc(enc.length);
        new Uint8Array(t.memory.buffer, ptr, enc.length).set(enc);
        return [ptr, enc.length];
    };
    const loadStart = performance.now();
    const mPtr = alloc(modelBytes.byteLength);
    new Uint8Array(t.memory.buffer, mPtr, modelBytes.byteLength).set(modelBytes);
    const model = t.p_run_init_owned(mPtr, modelBytes.byteLength) >>> 0;
    if (!model) throw new Error("p_run_init_owned failed");
    const session = (modeBackend ? t.p_run_session_new_with_backend(model, 1, modeBackend) : t.p_run_session_new(model, 1)) >>> 0;
    if (!session) throw new Error("p_run_session_new failed");
    const loadMs = performance.now() - loadStart;

    const strs = [mkStr(text), mkStr("uk"), mkStr("M1")];
    const [textPtr, langPtr, voicePtr] = strs.map(([p]) => p);
    const outPtr = alloc(12);
    const optsPtr = alloc(24);
    const opts = new DataView(t.memory.buffer, optsPtr, 24);
    opts.setUint32(0, steps, true);
    opts.setFloat32(4, 1.05, true);
    opts.setBigUint64(8, 42n, true);
    opts.setUint32(16, 1, true);

    function runBatch(capturePcm = false) {
        const start = performance.now();
        const status = t.p_run_session_synthesize_pcm(session, textPtr, langPtr, voicePtr, optsPtr, outPtr);
        const ms = performance.now() - start;
        if (status !== 0) throw new Error(`synth failed: ${status}`);
        const mem = t.memory.buffer;
        const dv = new DataView(mem, outPtr, 12);
        const ptr = dv.getUint32(0, true);
        const len = dv.getUint32(4, true);
        const sr = dv.getUint32(8, true);
        const pcmView = new Float32Array(mem, ptr, len);
        let pcmCopy = null;
        let sha = null;
        let maxAmp = 0;
        let nonFinite = 0;
        if (capturePcm) {
            pcmCopy = pcmView.slice();
            sha = createHash("sha256").update(Buffer.from(pcmCopy.buffer)).digest("hex");
            for (let i = 0; i < pcmCopy.length; i++) {
                const v = pcmCopy[i];
                if (!Number.isFinite(v)) nonFinite++;
                else if (Math.abs(v) > maxAmp) maxAmp = Math.abs(v);
            }
        }
        return { ms, samples: len, sampleRate: sr, linearMemoryBytes: mem.byteLength, pcm: pcmCopy, sha, maxAmp, nonFinite };
    }

    function runStream() {
        const chunkOut = alloc(24);
        try {
            const start = performance.now();
            const handle = t.p_run_stream_new(session, textPtr, langPtr, voicePtr, optsPtr) >>> 0;
            if (!handle) throw new Error("p_run_stream_new failed");
            let ttfaMs = null;
            let chunks = 0;
            let totalSamples = 0;
            try {
                for (;;) {
                    const status = t.p_run_stream_next(handle, chunkOut);
                    if (status === 1) break;
                    if (status !== 0) throw new Error(`stream_next failed: ${status}`);
                    if (ttfaMs === null) ttfaMs = performance.now() - start;
                    const dv = new DataView(t.memory.buffer, chunkOut, 24);
                    totalSamples += dv.getUint32(4, true);
                    chunks += 1;
                    if (dv.getUint32(20, true) !== 0) break;
                }
            } finally {
                t.p_run_stream_free(handle);
            }
            const totalMs = performance.now() - start;
            return { ttfaMs, totalMs, chunks, totalSamples, linearMemoryBytes: t.memory.buffer.byteLength };
        } finally {
            t.p_run_free_bytes(chunkOut, 24);
        }
    }

    function close() {
        for (const [p, l] of strs) t.p_run_free_bytes(p, l);
        t.p_run_free_bytes(optsPtr, 24);
        t.p_run_free_bytes(outPtr, 12);
        t.p_run_session_free(session);
        t.p_run_free(model);
    }

    return { loadMs, runBatch, runStream, close };
}

function comparePcm(a, b) {
    if (a.length !== b.length) return { exact: false, lenDiff: b.length - a.length, maxAbs: Infinity, rmse: Infinity };
    let maxAbs = 0;
    let sumSq = 0;
    let exact = true;
    for (let i = 0; i < a.length; i++) {
        const d = Math.abs(a[i] - b[i]);
        if (d !== 0) exact = false;
        if (d > maxAbs) maxAbs = d;
        sumSq += d * d;
    }
    return { exact, maxAbs, rmse: Math.sqrt(sumSq / a.length) };
}

const baseBytes = fs.readFileSync(baseWasmPath);
const candBytes = fs.readFileSync(candWasmPath);
const baseMod = await WebAssembly.compile(baseBytes);
const candMod = await WebAssembly.compile(candBytes);

let cases;
if (matrixMode === "primary") {
    cases = [
        { id: "compact_5s_uk4", model: "supertonic-3-compact.prk", steps: 5, textKey: "uk_4s", mode: backend },
        { id: "compact_8s_uk4", model: "supertonic-3-compact.prk", steps: 8, textKey: "uk_4s", mode: backend },
        { id: "small_5s_uk4", model: "supertonic-3-small.prk", steps: 5, textKey: "uk_4s", mode: backend },
        { id: "balanced_5s_uk4", model: "supertonic-3-balanced.prk", steps: 5, textKey: "uk_4s", mode: backend },
    ];
} else if (matrixMode === "long") {
    cases = [
        { id: "compact_5s_uk4", model: "supertonic-3-compact.prk", steps: 5, textKey: "uk_4s", mode: backend },
        { id: "compact_8s_uk4", model: "supertonic-3-compact.prk", steps: 8, textKey: "uk_4s", mode: backend },
        { id: "compact_5s_uk10", model: "supertonic-3-compact.prk", steps: 5, textKey: "uk_10s", mode: backend },
        { id: "compact_5s_uk20", model: "supertonic-3-compact.prk", steps: 5, textKey: "uk_20s", mode: backend },
        { id: "small_5s_uk4", model: "supertonic-3-small.prk", steps: 5, textKey: "uk_4s", mode: backend },
        { id: "balanced_5s_uk4", model: "supertonic-3-balanced.prk", steps: 5, textKey: "uk_4s", mode: backend },
        { id: "int8_5s_uk4_float", model: "supertonic-3-int8.prk", steps: 5, textKey: "uk_4s", mode: 0 },
    ];
} else if (matrixMode === "full") {
    cases = [
        { id: "compact_5s_uk4", model: "supertonic-3-compact.prk", steps: 5, textKey: "uk_4s", mode: backend },
        { id: "compact_8s_uk4", model: "supertonic-3-compact.prk", steps: 8, textKey: "uk_4s", mode: backend },
        { id: "small_5s_uk4", model: "supertonic-3-small.prk", steps: 5, textKey: "uk_4s", mode: backend },
        { id: "balanced_5s_uk4", model: "supertonic-3-balanced.prk", steps: 5, textKey: "uk_4s", mode: backend },
        { id: "compact_5s_uk10", model: "supertonic-3-compact.prk", steps: 5, textKey: "uk_10s", mode: backend },
        { id: "compact_5s_uk20", model: "supertonic-3-compact.prk", steps: 5, textKey: "uk_20s", mode: backend },
        { id: "compact_5s_float_uk4", model: "supertonic-3-compact.prk", steps: 5, textKey: "uk_4s", mode: 0 },
        { id: "balanced_5s_float_uk4", model: "supertonic-3-balanced.prk", steps: 5, textKey: "uk_4s", mode: 0 },
        { id: "int8_5s_float_uk4", model: "supertonic-3-int8.prk", steps: 5, textKey: "uk_4s", mode: 0 },
        { id: "compact_5s_stream_4sent", model: "supertonic-3-compact.prk", steps: 5, textKey: "stream_4sent", mode: backend, stream: true },
    ];
} else {
    throw new Error(`Unknown --suite ${matrixMode}`);
}

const modelCache = new Map();
const report = {
    meta: {
        date: new Date().toISOString(),
        node: process.version,
        v8: process.versions.v8,
        base_wasm: baseWasmPath,
        cand_wasm: candWasmPath,
        base_bytes: baseBytes.byteLength,
        cand_bytes: candBytes.byteLength,
        bytes_delta: candBytes.byteLength - baseBytes.byteLength,
        warmup,
        runs,
        mode: modeName,
    },
    cases: [],
};

for (const c of cases) {
    if (!modelCache.has(c.model)) {
        modelCache.set(c.model, fs.readFileSync(path.join(modelsDir, c.model)));
    }
    const modelBytes = modelCache.get(c.model);
    const text = TEXTS[c.textKey];
    const base = createRunner(baseMod, modelBytes, text, c.steps, c.mode);
    const cand = createRunner(candMod, modelBytes, text, c.steps, c.mode);

    if (c.stream) {
        const bTtfa = [];
        const cTtfa = [];
        const bTot = [];
        const cTot = [];
        let bMem = 0;
        let cMem = 0;
        let chunks = 0;
        for (let i = 0; i < warmup + runs; i++) {
            const pair = i % 2 === 0 ? [["b", base], ["c", cand]] : [["c", cand], ["b", base]];
            for (const [tag, r] of pair) {
                const res = r.runStream();
                chunks = res.chunks;
                if (i >= warmup) {
                    if (tag === "b") { bTtfa.push(res.ttfaMs); bTot.push(res.totalMs); bMem = res.linearMemoryBytes; }
                    else { cTtfa.push(res.ttfaMs); cTot.push(res.totalMs); cMem = res.linearMemoryBytes; }
                }
            }
        }
        base.close();
        cand.close();
        const bs = stats(bTtfa);
        const cs = stats(cTtfa);
        const bt = stats(bTot);
        const ct = stats(cTot);
        const ttfaDelta = ((cs.median - bs.median) / bs.median) * 100;
        const totDelta = ((ct.median - bt.median) / bt.median) * 100;
        report.cases.push({
            id: c.id,
            stream: true,
            chunks,
            base_ttfa: bs,
            cand_ttfa: cs,
            ttfa_delta_pct: Number(ttfaDelta.toFixed(2)),
            base_total: bt,
            cand_total: ct,
            total_delta_pct: Number(totDelta.toFixed(2)),
            base_mem_mib: Number((bMem / 1048576).toFixed(2)),
            cand_mem_mib: Number((cMem / 1048576).toFixed(2)),
        });
        console.log(
            `${c.id.padEnd(26)} | TTFA ${bs.median.toFixed(1)} -> ${cs.median.toFixed(1)} ms (${ttfaDelta >= 0 ? "+" : ""}${ttfaDelta.toFixed(2)}%)`
            + ` | Total ${bt.median.toFixed(1)} -> ${ct.median.toFixed(1)} ms (${totDelta >= 0 ? "+" : ""}${totDelta.toFixed(2)}%)`
            + ` | Mem ${(bMem / 1048576).toFixed(2)} -> ${(cMem / 1048576).toFixed(2)} MiB`,
        );
        continue;
    }

    const firstBase = base.runBatch(true);
    const firstCand = cand.runBatch(true);
    const diff = comparePcm(firstBase.pcm, firstCand.pcm);

    const bTimes = [];
    const cTimes = [];
    for (let i = 0; i < warmup + runs; i++) {
        const pair = i % 2 === 0 ? [["b", base], ["c", cand]] : [["c", cand], ["b", base]];
        for (const [tag, r] of pair) {
            const res = r.runBatch(false);
            if (i >= warmup) {
                if (tag === "b") bTimes.push(res.ms);
                else cTimes.push(res.ms);
            }
        }
    }
    base.close();
    cand.close();

    const bs = stats(bTimes);
    const cs = stats(cTimes);
    const deltaPct = ((cs.median - bs.median) / bs.median) * 100;
    const speedup = bs.median / cs.median;
    const durationS = firstBase.samples / firstBase.sampleRate;
    const row = {
        id: c.id,
        model: c.model,
        steps: c.steps,
        mode: c.mode,
        duration_s: Number(durationS.toFixed(3)),
        base_load_ms: Number(base.loadMs.toFixed(2)),
        cand_load_ms: Number(cand.loadMs.toFixed(2)),
        base: bs,
        cand: cs,
        delta_pct: Number(deltaPct.toFixed(2)),
        speedup: Number(speedup.toFixed(4)),
        base_rtf: Number((bs.median / (durationS * 1000)).toFixed(4)),
        cand_rtf: Number((cs.median / (durationS * 1000)).toFixed(4)),
        base_mem_mib: Number((firstBase.linearMemoryBytes / 1048576).toFixed(2)),
        cand_mem_mib: Number((firstCand.linearMemoryBytes / 1048576).toFixed(2)),
        pcm_exact: diff.exact,
        pcm_max_abs: diff.maxAbs,
        pcm_rmse: diff.rmse,
        cand_non_finite: firstCand.nonFinite,
        cand_max_amp: Number(firstCand.maxAmp.toFixed(4)),
    };
    report.cases.push(row);
    console.log(
        `${c.id.padEnd(26)} | ${bs.median.toFixed(1).padStart(7)} -> ${cs.median.toFixed(1).padStart(7)} ms`
        + ` (${deltaPct >= 0 ? "+" : ""}${deltaPct.toFixed(2).padStart(6)}%, ${speedup.toFixed(3)}x)`
        + ` | CV ${bs.cv_pct.toFixed(1)}%/${cs.cv_pct.toFixed(1)}%`
        + ` | Mem ${row.base_mem_mib} -> ${row.cand_mem_mib} MiB`
        + ` | PCM ${diff.exact ? "EXACT" : `maxAbs=${diff.maxAbs.toExponential(2)}`}`,
    );
}

console.log(`WASM size: ${report.meta.base_bytes} -> ${report.meta.cand_bytes} B (${report.meta.bytes_delta >= 0 ? "+" : ""}${report.meta.bytes_delta} B)`);
if (outJsonPath) {
    fs.writeFileSync(outJsonPath, JSON.stringify(report, null, 2) + "\n");
}
