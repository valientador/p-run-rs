// Smart Auto Runtime: capability detection, autonomous WASM micro-probe calibration,
// hysteresis-based selection, local versioned caching, and safe fallback.

export const RUNTIME_VERSION = "0.1.0-alpha";
export const PROBE_VERSION = 1;
export const AUTO_CACHE_PREFIX = "p-run:auto:v1:";
export const DEFAULT_CALIBRATION_BUDGET_MS = 1500;
export const TARGET_SINGLE_RUN_MS = 80;
export const PROBE_DISPATCHES = 16;
export const THREAD_HYSTERESIS = 0.15;
export const SIMD_HYSTERESIS = 0.05;

const PROBE_MEMORY_PAGES = 32; // 2 MiB scratch buffer, zero model weights.
const PROBE_GRAIN = 8;

// 64-byte cache-line separated control offsets inside the 2 MiB probe memory.
const CTRL_EPOCH = 0;
const CTRL_NEXT_TASK = 64;
const CTRL_WORK_UNITS = 128;
const CTRL_REMAINING = 192;
const CTRL_READY = 256;
const CTRL_SHUTDOWN = 320;
const CTRL_ACTIVE_LIMIT = 384;

// Data offsets inside the 2 MiB probe memory.
const DATA_WEIGHTS_BASE = 4096;   // 64 KiB signed i8 weights
const DATA_ACTS_BASE = 69632;     // 64 KiB signed i8 activations
const DATA_FLOAT_BASE = 135168;   // 128 KiB float32 values
const DATA_OUT_BASE = 266240;     // 128 KiB output scratch

function abortError() {
    return new DOMException("The P-Run operation was aborted.", "AbortError");
}

function throwIfAborted(signal) {
    if (signal?.aborted) throw abortError();
}

function uleb(value) {
    const out = [];
    let v = value >>> 0;
    do {
        let byte = v & 0x7f;
        v >>>= 7;
        if (v !== 0) byte |= 0x80;
        out.push(byte);
    } while (v !== 0);
    return out;
}

function sleb(value) {
    const out = [];
    let v = value | 0;
    for (;;) {
        const byte = v & 0x7f;
        v >>= 7;
        if ((v === 0 && (byte & 0x40) === 0) || (v === -1 && (byte & 0x40) !== 0)) {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

function sleb64(value) {
    const out = [];
    let v = BigInt(value);
    for (;;) {
        const byte = Number(v & 0x7fn);
        v >>= 7n;
        if ((v === 0n && (byte & 0x40) === 0) || (v === -1n && (byte & 0x40) !== 0)) {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

function section(id, payload) {
    return [id, ...uleb(payload.length), ...payload];
}

function vec(items) {
    const body = [];
    for (const item of items) body.push(...item);
    return [...uleb(items.length), ...body];
}

function encodeString(text) {
    const bytes = Array.from(new TextEncoder().encode(text));
    return [...uleb(bytes.length), ...bytes];
}

function supportsSimdUnary(opcode) {
    const body = [0, 0x20, 0, 0x20, 0, 0xfd, ...opcode, 0x0b];
    return WebAssembly.validate(Uint8Array.of(
        0, 97, 115, 109, 1, 0, 0, 0,
        1, 6, 1, 0x60, 1, 0x7b, 1, 0x7b,
        3, 2, 1, 0,
        10, body.length + 2, 1, body.length, ...body,
    ));
}

function supportsSimdTernary(opcode) {
    const body = [0, 0x20, 0, 0x20, 1, 0x20, 2, 0xfd, ...opcode, 0x0b];
    return WebAssembly.validate(Uint8Array.of(
        0, 97, 115, 109, 1, 0, 0, 0,
        1, 8, 1, 0x60, 3, 0x7b, 0x7b, 0x7b, 1, 0x7b,
        3, 2, 1, 0,
        10, body.length + 2, 1, body.length, ...body,
    ));
}

export function supportsSharedWasmMemory() {
    try {
        return Boolean(globalThis.crossOriginIsolated)
            && typeof SharedArrayBuffer === "function"
            && (new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true }).buffer instanceof SharedArrayBuffer);
    } catch {
        return false;
    }
}

function detectPlatformBucket() {
    if (typeof process !== "undefined" && process.versions?.node) return "node";
    const ua = String(globalThis.navigator?.userAgent ?? "");
    const isAppleMobile = /iPhone|iPad|iPod/i.test(ua);
    const isSafari = /Safari/i.test(ua) && !/Chrome|Chromium|CriOS|FxiOS|Edg|OPR/i.test(ua);
    if (isAppleMobile && isSafari) return "safari-ios";
    if (isSafari) return "safari-mac";
    if (/Firefox|FxiOS/i.test(ua)) return "firefox";
    if (/Chrome|Chromium|CriOS|Edg/i.test(ua)) {
        return /Android|Mobile/i.test(ua) ? "chromium-mobile" : "chromium";
    }
    return "other";
}

export function detectCapabilities(overrides = {}) {
    const simd128 = overrides.simd128 ?? supportsSimdUnary([0x0e]);
    const relaxedSimd = overrides.relaxedSimd
        ?? (simd128 && supportsSimdUnary([0x80, 0x02]) && supportsSimdTernary([0x85, 0x02]));
    const relaxedSdot = overrides.relaxedSdot
        ?? (relaxedSimd && supportsSimdTernary([0x93, 0x02]));
    const crossOriginIsolated = overrides.crossOriginIsolated ?? Boolean(globalThis.crossOriginIsolated);
    const sharedMemory = overrides.sharedMemory ?? supportsSharedWasmMemory();
    const hasWorker = overrides.hasWorker ?? (typeof Worker === "function");
    const rawCores = overrides.hardwareConcurrency ?? globalThis.navigator?.hardwareConcurrency ?? 1;
    const hardwareConcurrency = Math.max(1, Math.floor(Number(rawCores) || 1));
    const rawMem = overrides.deviceMemory ?? globalThis.navigator?.deviceMemory ?? null;
    const deviceMemory = Number.isFinite(Number(rawMem)) && Number(rawMem) > 0 ? Number(rawMem) : null;
    const platform = overrides.platform ?? detectPlatformBucket();

    return {
        simd128: Boolean(simd128),
        relaxedSimd: Boolean(relaxedSimd),
        relaxedSdot: Boolean(relaxedSdot),
        crossOriginIsolated: Boolean(crossOriginIsolated),
        sharedMemory: Boolean(sharedMemory),
        hasWorker: Boolean(hasWorker),
        hardwareConcurrency,
        deviceMemory,
        platform,
    };
}

export function maxSafeThreadsForCapabilities(capabilities) {
    if (!capabilities?.sharedMemory || !capabilities?.hasWorker) return 1;
    const cores = Math.max(1, capabilities.hardwareConcurrency || 1);
    let maxThreads = cores >= 4 ? 4 : cores >= 2 ? 2 : 1;
    // Cap at 2 threads on very low-RAM devices (<= 2 GiB) to reduce shared-memory pressure.
    if (capabilities.deviceMemory !== null && capabilities.deviceMemory <= 2 && maxThreads > 2) {
        maxThreads = 2;
    }
    return maxThreads;
}

/**
 * Builds a minimal, self-contained WASM micro-probe (~550 bytes) exercising:
 * - W4A8 integer dot-product pattern: i16x8.extend_{low,high}_i8x16_s + i32x4.dot_i16x8_s
 * - Float FMA pattern: f32x4.mul + f32x4.add (SIMD128) or f32x4.relaxed_madd (Relaxed SIMD)
 * - Optional shared-memory work-stealing via i32.atomic.rmw.add + memory.atomic.wait32/notify
 */
export function buildProbeModuleBytes({ relaxedSimd = false, shared = false } = {}) {
    const I32 = 0x7f;
    const V128 = 0x7b;
    const VOID = 0x40;

    // Helper opcodes
    const localGet = (i) => [0x20, ...uleb(i)];
    const localSet = (i) => [0x21, ...uleb(i)];
    const localTee = (i) => [0x22, ...uleb(i)];
    const i32Const = (v) => [0x41, ...sleb(v)];
    const i64Const = (v) => [0x42, ...sleb64(v)];
    const i32Add = [0x6a];
    const i32Sub = [0x6b];
    const i32And = [0x71];
    const i32Shl = [0x74];
    const i32Eq = [0x46];
    const i32Ne = [0x47];
    const i32LtU = [0x49];
    const i32GeU = [0x4f];

    const v128Load = (offset = 0) => [0xfd, 0x00, 0x04, ...uleb(offset)];
    const v128Store = (offset = 0) => [0xfd, 0x0b, 0x04, ...uleb(offset)];
    const v128Zero = [0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const extLoS = [0xfd, 0x87, 0x01];
    const extHiS = [0xfd, 0x88, 0x01];
    const i32x4Add = [0xfd, 0xae, 0x01];
    const dot16S = [0xfd, 0xba, 0x01];
    const f32x4Add = [0xfd, 0xe4, 0x01];
    const f32x4Mul = [0xfd, 0xe6, 0x01];
    const f32x4CvtI32S = [0xfd, 0xfa, 0x01];
    const f32x4RelaxedMadd = [0xfd, 0x85, 0x02];

    const atomicNotify = [0xfe, 0x00, 0x02, 0x00];
    const atomicWait32 = [0xfe, 0x01, 0x02, 0x00];
    const atomicLoad = [0xfe, 0x10, 0x02, 0x00];
    const atomicStore = [0xfe, 0x17, 0x02, 0x00];
    const atomicAdd = [0xfe, 0x1e, 0x02, 0x00];
    const atomicSub = [0xfe, 0x25, 0x02, 0x00];

    // Func 0: run_tile(tile: i32) -> ()
    // Locals:
    //   0: tile (param i32)
    //   1..4: k, aPtr, wPtr, fPtr (i32)
    //   5..14: acc0, acc1, acc2, acc3, vx, xLo, xHi, vw, f0, f1 (v128)
    const runTileBody = [];
    runTileBody.push(
        // aPtr = DATA_ACTS_BASE + ((tile & 31) << 10)
        ...localGet(0), ...i32Const(31), ...i32And, ...i32Const(10), ...i32Shl,
        ...i32Const(DATA_ACTS_BASE), ...i32Add, ...localSet(2),
        // wPtr = DATA_WEIGHTS_BASE + ((tile & 31) << 10)
        ...localGet(0), ...i32Const(31), ...i32And, ...i32Const(10), ...i32Shl,
        ...i32Const(DATA_WEIGHTS_BASE), ...i32Add, ...localSet(3),
        // fPtr = DATA_FLOAT_BASE + ((tile & 31) << 11)
        ...localGet(0), ...i32Const(31), ...i32And, ...i32Const(11), ...i32Shl,
        ...i32Const(DATA_FLOAT_BASE), ...i32Add, ...localSet(4),
        // Zero integer accumulators
        ...v128Zero, ...localSet(5),
        ...v128Zero, ...localSet(6),
        ...v128Zero, ...localSet(7),
        ...v128Zero, ...localSet(8),
        // Integer W4A8-like inner loop: k = 0..8192 step 16 (512 iters * 4 rows * 16 = 32768 MACs/tile)
        ...i32Const(0), ...localSet(1),
        0x03, VOID, // loop $int
        // vx = v128.load(aPtr + (k & 1023))
        ...localGet(2), ...localGet(1), ...i32Const(1023), ...i32And, ...i32Add, ...v128Load(0),
        ...localTee(9), ...extLoS, ...localSet(10),
        ...localGet(9), ...extHiS, ...localSet(11),
    );
    // 4 output rows per tile
    for (let r = 0; r < 4; r++) {
        const acc = 5 + r;
        const rowOff = r * 1024;
        runTileBody.push(
            ...localGet(3), ...localGet(1), ...i32Const(1023), ...i32And, ...i32Add, ...v128Load(rowOff),
            ...localTee(12),
            ...extLoS, ...localGet(10), ...dot16S,
            ...localGet(12), ...extHiS, ...localGet(11), ...dot16S,
            ...i32x4Add,
            ...localGet(acc), ...i32x4Add, ...localSet(acc),
        );
    }
    runTileBody.push(
        ...localGet(1), ...i32Const(16), ...i32Add, ...localTee(1),
        ...i32Const(8192), ...i32LtU,
        0x0d, 0x00, // br_if $int
        0x0b,       // end $int
    );

    // Float FMA portion (~25-30% of tile work, matching Supertonic 3 W4A8 and Float workloads)
    runTileBody.push(
        ...localGet(5), ...f32x4CvtI32S, ...localSet(13),
        ...localGet(6), ...f32x4CvtI32S, ...localSet(14),
        ...localGet(7), ...f32x4CvtI32S, ...localSet(5),
        ...localGet(8), ...f32x4CvtI32S, ...localSet(6),
        ...i32Const(0), ...localSet(1),
        0x03, VOID, // loop $flt (512 iters * 4 f32x4 FMAs = 8192 FMAs)
        ...localGet(4), ...localGet(1), ...i32Const(2016), ...i32And, ...i32Add, ...v128Load(0), ...localSet(9),
        ...localGet(4), ...localGet(1), ...i32Const(2016), ...i32And, ...i32Add, ...v128Load(16), ...localSet(10),
    );
    const emitFma = (a, b, acc) => {
        if (relaxedSimd) {
            runTileBody.push(...localGet(a), ...localGet(b), ...localGet(acc), ...f32x4RelaxedMadd, ...localSet(acc));
        } else {
            runTileBody.push(...localGet(a), ...localGet(b), ...f32x4Mul, ...localGet(acc), ...f32x4Add, ...localSet(acc));
        }
    };
    emitFma(9, 10, 13);
    emitFma(10, 9, 14);
    emitFma(9, 13, 5);
    emitFma(10, 14, 6);
    runTileBody.push(
        ...localGet(1), ...i32Const(16), ...i32Add, ...localTee(1),
        ...i32Const(8192), ...i32LtU,
        0x0d, 0x00, // br_if $flt
        0x0b,       // end $flt
        // Combine and store into tile's private 64-byte slot so nothing is dead-code eliminated
        ...localGet(0), ...i32Const(1023), ...i32And, ...i32Const(6), ...i32Shl,
        ...i32Const(DATA_OUT_BASE), ...i32Add,
        ...localGet(13), ...localGet(14), ...f32x4Add,
        ...localGet(5), ...f32x4Add, ...localGet(6), ...f32x4Add,
        ...v128Store(0),
        0x0b, // end func
    );
    const runTileLocals = [
        2, // 2 local groups
        4, I32,
        10, V128,
    ];
    const encodeBody = (locals, code) => {
        const bytes = [...locals, ...code];
        return [...uleb(bytes.length), ...bytes];
    };

    // Func 1: run_single(workUnits: i32) -> ()
    const runSingleCode = [
        ...i32Const(0), ...localSet(1),
        0x02, VOID, // block $done
        0x03, VOID, // loop $lp
        ...localGet(1), ...localGet(0), ...i32GeU, 0x0d, 0x01,
        ...localGet(1), 0x10, 0x00, // call run_tile(i)
        ...localGet(1), ...i32Const(1), ...i32Add, ...localSet(1),
        0x0c, 0x00,
        0x0b,
        0x0b,
        0x0b,
    ];
    const runSingleLocals = [1, 1, I32];

    if (!shared) {
        const typeSec = section(1, vec([
            [0x60, 1, I32, 0], // type 0: (i32) -> ()
        ]));
        const funcSec = section(3, vec([[0], [0]]));
        const memSec = section(5, vec([[0x01, ...uleb(PROBE_MEMORY_PAGES), ...uleb(PROBE_MEMORY_PAGES)]]));
        const exportSec = section(7, vec([
            [...encodeString("memory"), 0x02, 0x00],
            [...encodeString("run_single"), 0x00, 0x01],
        ]));
        const codeSec = section(10, vec([
            encodeBody(runTileLocals, runTileBody),
            encodeBody(runSingleLocals, runSingleCode),
        ]));
        return Uint8Array.from([0, 97, 115, 109, 1, 0, 0, 0, ...typeSec, ...funcSec, ...memSec, ...exportSec, ...codeSec]);
    }

    // Shared-memory version:
    // Func 2: steal_work(workUnits: i32) -> ()
    // Locals: 0=workUnits, 1=start, 2=end, 3=i
    const stealWorkCode = [
        0x02, VOID, // block $out
        0x03, VOID, // loop $steal
        ...i32Const(CTRL_NEXT_TASK), ...i32Const(PROBE_GRAIN), ...atomicAdd, ...localTee(1),
        ...localGet(0), ...i32GeU, 0x0d, 0x01, // if start >= workUnits break $out
        // end = min(start + GRAIN, workUnits)
        ...localGet(1), ...i32Const(PROBE_GRAIN), ...i32Add, ...localTee(2),
        ...localGet(0), ...i32GeU,
        0x04, VOID,
        ...localGet(0), ...localSet(2),
        0x0b,
        ...localGet(1), ...localSet(3),
        0x03, VOID, // loop $chunk
        ...localGet(3), 0x10, 0x00, // call run_tile(i)
        ...localGet(3), ...i32Const(1), ...i32Add, ...localTee(3),
        ...localGet(2), ...i32LtU, 0x0d, 0x00,
        0x0b,
        0x0c, 0x00, // br $steal
        0x0b,
        0x0b,
        0x0b,
    ];
    const stealWorkLocals = [1, 3, I32];

    // Func 3: run_parallel(workUnits: i32, activeHelpers: i32, totalHelpers: i32) -> ()
    const runParallelCode = [
        ...i32Const(CTRL_NEXT_TASK), ...i32Const(0), ...atomicStore,
        ...i32Const(CTRL_WORK_UNITS), ...localGet(0), ...atomicStore,
        ...i32Const(CTRL_ACTIVE_LIMIT), ...localGet(1), ...atomicStore,
        // All spawned helpers + coordinator participate in barrier to eliminate epoch overlap races.
        ...i32Const(CTRL_REMAINING), ...localGet(2), ...i32Const(1), ...i32Add, ...atomicStore,
        ...i32Const(CTRL_EPOCH), ...i32Const(1), ...atomicAdd, 0x1a,
        ...i32Const(CTRL_EPOCH), ...i32Const(-1), ...atomicNotify, 0x1a,
        ...localGet(0), 0x10, 0x02, // call steal_work(workUnits)
        ...i32Const(CTRL_REMAINING), ...i32Const(1), ...atomicSub, 0x1a,
        // Wait for all helpers to finish this epoch.
        0x03, VOID,
        ...i32Const(CTRL_REMAINING), ...atomicLoad,
        ...i32Const(0), ...i32Ne, 0x0d, 0x00,
        0x0b,
        0x0b,
    ];
    const runParallelLocals = [0];

    // Func 4: probe_worker(workerId: i32) -> ()
    // Locals: 0=workerId, 1=seenEpoch, 2=curEpoch, 3=workUnits
    const probeWorkerCode = [
        ...i32Const(CTRL_READY), ...i32Const(1), ...atomicAdd, 0x1a,
        ...i32Const(0), ...localSet(1),
        0x02, VOID, // block $exit
        0x03, VOID, // loop $wait
        // Wait while epoch == seenEpoch
        0x03, VOID, // loop $park
        ...i32Const(CTRL_EPOCH), ...atomicLoad, ...localTee(2),
        ...localGet(1), ...i32Eq,
        0x04, VOID,
        ...i32Const(CTRL_EPOCH), ...localGet(1), ...i64Const(-1), ...atomicWait32, 0x1a,
        0x0c, 0x01, // br $park
        0x0b,
        0x0b, // end $park
        ...localGet(2), ...localSet(1),
        // Check shutdown
        ...i32Const(CTRL_SHUTDOWN), ...atomicLoad, ...i32Const(0), ...i32Ne, 0x0d, 0x01,
        // Participate if workerId < activeLimit
        ...localGet(0), ...i32Const(CTRL_ACTIVE_LIMIT), ...atomicLoad, ...i32LtU,
        0x04, VOID,
        ...i32Const(CTRL_WORK_UNITS), ...atomicLoad, 0x10, 0x02, // call steal_work(workUnits)
        0x0b,
        // Signal epoch completion
        ...i32Const(CTRL_REMAINING), ...i32Const(1), ...atomicSub, 0x1a,
        0x0c, 0x00, // br $wait
        0x0b,
        0x0b,
        0x0b,
    ];
    const probeWorkerLocals = [1, 3, I32];

    // Func 5: probe_shutdown() -> ()
    const probeShutdownCode = [
        ...i32Const(CTRL_SHUTDOWN), ...i32Const(1), ...atomicStore,
        ...i32Const(CTRL_EPOCH), ...i32Const(1), ...atomicAdd, 0x1a,
        ...i32Const(CTRL_EPOCH), ...i32Const(-1), ...atomicNotify, 0x1a,
        0x0b,
    ];
    const probeShutdownLocals = [0];

    const typeSec = section(1, vec([
        [0x60, 1, I32, 0],                // type 0: (i32) -> ()
        [0x60, 3, I32, I32, I32, 0],      // type 1: (i32, i32, i32) -> ()
        [0x60, 0, 0],                     // type 2: () -> ()
    ]));
    const importSec = section(2, vec([
        [...encodeString("env"), ...encodeString("memory"), 0x02, 0x03, ...uleb(PROBE_MEMORY_PAGES), ...uleb(PROBE_MEMORY_PAGES)],
    ]));
    const funcSec = section(3, vec([[0], [0], [0], [1], [0], [2]]));
    const exportSec = section(7, vec([
        [...encodeString("run_single"), 0x00, 0x01],
        [...encodeString("run_parallel"), 0x00, 0x03],
        [...encodeString("probe_worker"), 0x00, 0x04],
        [...encodeString("probe_shutdown"), 0x00, 0x05],
    ]));
    const codeSec = section(10, vec([
        encodeBody(runTileLocals, runTileBody),
        encodeBody(runSingleLocals, runSingleCode),
        encodeBody(stealWorkLocals, stealWorkCode),
        encodeBody(runParallelLocals, runParallelCode),
        encodeBody(probeWorkerLocals, probeWorkerCode),
        encodeBody(probeShutdownLocals, probeShutdownCode),
    ]));
    return Uint8Array.from([0, 97, 115, 109, 1, 0, 0, 0, ...typeSec, ...importSec, ...funcSec, ...exportSec, ...codeSec]);
}

function seedProbeMemory(buffer) {
    const i8 = new Int8Array(buffer);
    for (let i = 0; i < 65536; i++) {
        i8[DATA_WEIGHTS_BASE + i] = ((i * 7 + 3) & 15) - 8;
        i8[DATA_ACTS_BASE + i] = ((i * 13 + 5) & 127) - 64;
    }
    const f32 = new Float32Array(buffer, DATA_FLOAT_BASE, 32768);
    for (let i = 0; i < f32.length; i++) {
        f32[i] = ((i & 63) - 32) * 0.015625;
    }
}

export function getAutoCacheKey({
    runtimeVersion = RUNTIME_VERSION,
    modelId = "default",
    capabilities,
} = {}) {
    const c = capabilities ?? detectCapabilities();
    const parts = [
        `rv=${runtimeVersion}`,
        `pv=${PROBE_VERSION}`,
        `m=${String(modelId || "default").slice(0, 80)}`,
        `s128=${c.simd128 ? 1 : 0}`,
        `rs=${c.relaxedSimd ? 1 : 0}`,
        `shm=${c.sharedMemory ? 1 : 0}`,
        `w=${c.hasWorker ? 1 : 0}`,
        `c=${c.hardwareConcurrency}`,
        `dm=${c.deviceMemory ?? "u"}`,
        `p=${c.platform}`,
    ];
    return AUTO_CACHE_PREFIX + parts.join("|");
}

function defaultStorage() {
    try {
        return globalThis.localStorage ?? null;
    } catch {
        return null;
    }
}

export function readCachedDecision(cacheKey, storage = defaultStorage()) {
    if (!storage || !cacheKey) return null;
    try {
        const raw = storage.getItem(cacheKey);
        if (!raw) return null;
        const parsed = JSON.parse(raw);
        if (!parsed || parsed.runtimeVersion !== RUNTIME_VERSION || parsed.probeVersion !== PROBE_VERSION) {
            return null;
        }
        if (!["simd128", "relaxed-simd"].includes(parsed.simd)) return null;
        if (![1, 2, 4].includes(parsed.threads)) return null;
        return parsed;
    } catch {
        return null;
    }
}

export function writeCachedDecision(cacheKey, decision, storage = defaultStorage()) {
    if (!storage || !cacheKey || !decision) return false;
    try {
        const payload = {
            runtimeVersion: RUNTIME_VERSION,
            probeVersion: PROBE_VERSION,
            simd: decision.simd,
            threads: decision.threads,
            reason: decision.reason ?? "",
            measuredAt: Date.now(),
            candidates: decision.candidates ?? [],
        };
        storage.setItem(cacheKey, JSON.stringify(payload));
        return true;
    } catch {
        return false;
    }
}

export function clearAutoCache(storage = defaultStorage()) {
    if (!storage) return 0;
    let removed = 0;
    try {
        const keys = [];
        for (let i = 0; i < storage.length; i++) {
            const k = storage.key(i);
            if (k && k.startsWith(AUTO_CACHE_PREFIX)) keys.push(k);
        }
        for (const k of keys) {
            storage.removeItem(k);
            removed += 1;
        }
    } catch {
        return removed;
    }
    return removed;
}

/**
 * Pure deterministic selection rule over measured micro-probe candidates.
 * - Never selects experimental `relaxed-sdot` automatically.
 * - Requires >= `simdHysteresis` (5%) improvement to switch from bit-exact `simd128` to `relaxed-simd`.
 * - Requires >= `threadHysteresis` (15%) improvement to step up thread count (1t -> 2t -> 4t).
 * - Accounts for shared-memory and device-memory constraints.
 */
export function chooseBestCandidate(measurements, {
    capabilities,
    availableBuilds = {},
    requestedSimd = "auto",
    requestedThreads = "auto",
    threadHysteresis = THREAD_HYSTERESIS,
    simdHysteresis = SIMD_HYSTERESIS,
} = {}) {
    const caps = capabilities ?? detectCapabilities();
    const maxThreads = maxSafeThreadsForCapabilities(caps);
    const allowedThreads = requestedThreads === "auto"
        ? maxThreads
        : Math.min(requestedThreads, maxThreads);

    // Filter out any experimental SDOT candidates unless explicitly requested.
    const valid = (measurements ?? []).filter((m) => {
        if (!m || !Number.isFinite(m.ms) || m.ms <= 0) return false;
        if (m.simd === "relaxed-sdot" && requestedSimd !== "relaxed-sdot") return false;
        if (requestedSimd !== "auto" && m.simd !== requestedSimd) return false;
        if (m.threads > allowedThreads) return false;
        if (m.threads > 1) {
            const key = `${m.simd}-threads`;
            if (availableBuilds[key] === false) return false;
        } else if (availableBuilds[m.simd] === false) {
            return false;
        }
        return true;
    });

    if (valid.length === 0) {
        const fallbackSimd = requestedSimd !== "auto"
            ? requestedSimd
            : "simd128";
        return {
            simd: fallbackSimd,
            threads: 1,
            reason: "fallback-no-measurements",
        };
    }

    // Step 1: Pick SIMD at 1t baseline (with 5% hysteresis favoring bit-exact simd128).
    const byKey = new Map(valid.map((m) => [`${m.simd}:${m.threads}`, m]));
    let chosenSimd = requestedSimd !== "auto" ? requestedSimd : "simd128";
    if (requestedSimd === "auto") {
        const s128 = byKey.get("simd128:1");
        const rSimd = byKey.get("relaxed-simd:1");
        if (s128 && rSimd && rSimd.ms <= s128.ms * (1 - simdHysteresis)) {
            chosenSimd = "relaxed-simd";
        } else if (!s128 && rSimd) {
            chosenSimd = "relaxed-simd";
        }
    }

    // Step 2: Choose thread count for chosenSimd (falling back to simd128-threads if needed)
    // using 15% hysteresis per step up, preferring fewer threads when close.
    const simdForThreads = (t) => {
        if (t === 1) return chosenSimd;
        if (byKey.has(`${chosenSimd}:${t}`)) return chosenSimd;
        if (requestedSimd === "auto" && byKey.has(`simd128:${t}`)) return "simd128";
        return chosenSimd;
    };

    if (requestedThreads !== "auto") {
        const t = Math.min(requestedThreads, allowedThreads);
        const s = simdForThreads(t);
        return {
            simd: s,
            threads: t,
            reason: `manual-threads-${t}`,
        };
    }

    let best = byKey.get(`${chosenSimd}:1`) ?? valid.find((m) => m.threads === 1) ?? valid[0];
    let reason = `baseline-${best.simd}-1t`;

    for (const nextThreads of [2, 4]) {
        if (nextThreads > allowedThreads) continue;
        const candSimd = simdForThreads(nextThreads);
        const cand = byKey.get(`${candSimd}:${nextThreads}`);
        if (!cand) continue;
        // Slightly stricter bar on 4t when deviceMemory is reported <= 4 GiB to respect mobile RAM.
        const memoryPenalty = nextThreads === 4 && caps.deviceMemory !== null && caps.deviceMemory <= 4 ? 0.03 : 0;
        const requiredFactor = 1 - (threadHysteresis + memoryPenalty);
        if (cand.ms <= best.ms * requiredFactor) {
            const gainPct = (((best.ms - cand.ms) / best.ms) * 100).toFixed(1);
            best = cand;
            reason = `${cand.simd}-${nextThreads}t (+${gainPct}% vs prev)`;
        }
    }

    return {
        simd: best.simd,
        threads: best.threads,
        reason,
    };
}

/**
 * Runs the Smart Auto calibration pipeline (cache lookup -> bounded WASM micro-probe -> selection).
 * Never duplicates model weights, never auto-selects experimental SDOT, and never throws on probe errors.
 */
export async function calibrateRuntime({
    capabilities,
    availableBuilds = {},
    requestedSimd = "auto",
    requestedThreads = "auto",
    modelId = "default",
    budgetMs = DEFAULT_CALIBRATION_BUDGET_MS,
    cacheMode = "auto", // "auto" | "force" | "off"
    cachedDecision = null,
    helperSpawner = null,
    storage = defaultStorage(),
    signal = null,
} = {}) {
    throwIfAborted(signal);
    const caps = capabilities ?? detectCapabilities();
    const maxThreads = maxSafeThreadsForCapabilities(caps);
    const startedAt = performance.now();

    // Pure manual selection: skip calibration completely.
    if (requestedSimd !== "auto" && requestedThreads !== "auto") {
        const effectiveThreads = Math.min(requestedThreads, maxThreads);
        return {
            simd: requestedSimd,
            threads: effectiveThreads,
            source: effectiveThreads === requestedThreads ? "manual" : "fallback",
            reason: effectiveThreads === requestedThreads ? "manual-override" : "threads-unsupported-fallback",
            durationMs: 0,
            budgetMs,
            timedOut: false,
            cacheHit: false,
            cacheKey: null,
            candidates: [],
            capabilities: caps,
        };
    }

    const cacheKey = getAutoCacheKey({ runtimeVersion: RUNTIME_VERSION, modelId, capabilities: caps });

    // Check versioned local cache (main-thread-provided or direct storage) when auto-tuning is allowed.
    if (cacheMode === "auto") {
        const cached = (cachedDecision
            && cachedDecision.runtimeVersion === RUNTIME_VERSION
            && cachedDecision.probeVersion === PROBE_VERSION
            && ["simd128", "relaxed-simd"].includes(cachedDecision.simd)
            && [1, 2, 4].includes(cachedDecision.threads))
            ? cachedDecision
            : readCachedDecision(cacheKey, storage);
        if (cached) {
            const simd = requestedSimd === "auto" ? cached.simd : requestedSimd;
            const threads = requestedThreads === "auto"
                ? Math.min(cached.threads, maxThreads)
                : Math.min(requestedThreads, maxThreads);
            const hasBuild = threads > 1
                ? availableBuilds[`${simd}-threads`] !== false
                : availableBuilds[simd] !== false;
            if (hasBuild) {
                return {
                    simd,
                    threads,
                    source: "cache",
                    reason: cached.reason || "cached-calibration",
                    durationMs: performance.now() - startedAt,
                    budgetMs,
                    timedOut: false,
                    cacheHit: true,
                    cacheKey,
                    candidates: cached.candidates ?? [],
                    capabilities: caps,
                };
            }
        }
    }

    // If neither Relaxed SIMD nor multi-threading can vary, skip the probe immediately.
    const canCompareRelaxed = requestedSimd === "auto"
        && caps.relaxedSimd
        && availableBuilds["relaxed-simd"] !== false;
    const canCompareThreads = requestedThreads === "auto"
        && maxThreads >= 2
        && Boolean(helperSpawner)
        && availableBuilds["simd128-threads"] !== false;

    if (!canCompareRelaxed && !canCompareThreads) {
        const simd = requestedSimd === "auto" ? "simd128" : requestedSimd;
        const threads = requestedThreads === "auto" ? 1 : Math.min(requestedThreads, maxThreads);
        const result = {
            simd,
            threads,
            source: "calibrated",
            reason: "single-candidate",
            durationMs: performance.now() - startedAt,
            budgetMs,
            timedOut: false,
            cacheHit: false,
            cacheKey,
            candidates: [],
            capabilities: caps,
        };
        if (cacheMode !== "off" && requestedSimd === "auto" && requestedThreads === "auto") {
            writeCachedDecision(cacheKey, result, storage);
        }
        return result;
    }

    const deadline = startedAt + Math.max(250, budgetMs);
    const measurements = [];
    let timedOut = false;

    const remainingMs = () => deadline - performance.now();

    const measureSingle = async (simdName) => {
        const relaxed = simdName === "relaxed-simd";
        const bytes = buildProbeModuleBytes({ relaxedSimd: relaxed, shared: false });
        const { instance } = await WebAssembly.instantiate(bytes);
        seedProbeMemory(instance.exports.memory.buffer);
        // Doubling warmup until elapsed >= 8ms so timer coarseness (Safari/Firefox) never skews sizing.
        let warmTiles = 32;
        let warmMs = 0;
        for (;;) {
            const w0 = performance.now();
            instance.exports.run_single(warmTiles);
            warmMs = performance.now() - w0;
            if (warmMs >= 8 || warmTiles >= 8192 || remainingMs() < 250) break;
            warmTiles *= 2;
        }
        return { instance, warmMs: Math.max(0.5, warmMs), warmTiles };
    };

    try {
        throwIfAborted(signal);
        // 1. Measure baseline SIMD128 1t (or requested SIMD 1t if non-sdot)
        const baseSimd = requestedSimd === "relaxed-simd" && caps.relaxedSimd ? "relaxed-simd" : "simd128";
        const baseProbe = await measureSingle(baseSimd);
        throwIfAborted(signal);

        // Adaptive workUnits: target ~80ms on 1t, split across PROBE_DISPATCHES barriers on parallel runs.
        const rawTiles = Math.round((TARGET_SINGLE_RUN_MS / baseProbe.warmMs) * baseProbe.warmTiles);
        const perDispatch = Math.max(
            PROBE_GRAIN * 4,
            Math.min(4096, Math.ceil(rawTiles / (PROBE_DISPATCHES * PROBE_GRAIN)) * PROBE_GRAIN),
        );
        const workUnits = perDispatch * PROBE_DISPATCHES;

        const t1Start = performance.now();
        for (let d = 0; d < PROBE_DISPATCHES; d++) {
            baseProbe.instance.exports.run_single(perDispatch);
        }
        const base1tMs = performance.now() - t1Start;
        measurements.push({ simd: baseSimd, threads: 1, ms: base1tMs, workUnits });

        // 2. Optionally compare standard Relaxed SIMD 1t (never experimental SDOT).
        let probeSimd = baseSimd;
        if (canCompareRelaxed && remainingMs() > Math.max(120, base1tMs * 1.4)) {
            throwIfAborted(signal);
            const relProbe = await measureSingle("relaxed-simd");
            const tr0 = performance.now();
            for (let d = 0; d < PROBE_DISPATCHES; d++) {
                relProbe.instance.exports.run_single(perDispatch);
            }
            const rel1tMs = performance.now() - tr0;
            measurements.push({ simd: "relaxed-simd", threads: 1, ms: rel1tMs, workUnits });
            if (rel1tMs <= base1tMs * (1 - SIMD_HYSTERESIS) && availableBuilds["relaxed-simd-threads"] !== false) {
                probeSimd = "relaxed-simd";
            }
        } else if (canCompareRelaxed && remainingMs() <= Math.max(120, base1tMs * 1.4)) {
            timedOut = true;
        }

        // 3. Compare shared-memory threads (2t and 4t) using real helper workers + multi-dispatch barriers.
        if (canCompareThreads && remainingMs() > 180) {
            throwIfAborted(signal);
            const threadSimd = availableBuilds[`${probeSimd}-threads`] !== false ? probeSimd : "simd128";
            const sharedBytes = buildProbeModuleBytes({
                relaxedSimd: threadSimd === "relaxed-simd",
                shared: true,
            });
            const module = await WebAssembly.compile(sharedBytes);
            const memory = new WebAssembly.Memory({
                initial: PROBE_MEMORY_PAGES,
                maximum: PROBE_MEMORY_PAGES,
                shared: true,
            });
            seedProbeMemory(memory.buffer);
            const instance = new WebAssembly.Instance(module, { env: { memory } });
            const exports = instance.exports;
            const ctrlView = new Int32Array(memory.buffer, 0, 128);
            const maxHelpers = maxThreads - 1;
            const spawnTimeoutMs = Math.max(150, Math.min(700, remainingMs() - 120));

            let spawnToken = null;
            try {
                const spawnStart = performance.now();
                spawnToken = await helperSpawner.spawnProbe({
                    module,
                    memory,
                    helperCount: maxHelpers,
                    timeoutMs: spawnTimeoutMs,
                    signal,
                });
                throwIfAborted(signal);
                // Wait for all probe workers to enter probe_worker() and park cleanly.
                const readyDeadline = Math.min(deadline - 80, spawnStart + spawnTimeoutMs);
                while (Atomics.load(ctrlView, CTRL_READY >> 2) < maxHelpers) {
                    throwIfAborted(signal);
                    if (performance.now() >= readyDeadline) {
                        timedOut = true;
                        break;
                    }
                    await new Promise((r) => setTimeout(r, 4));
                }
                throwIfAborted(signal);

                const readyHelpers = Atomics.load(ctrlView, CTRL_READY >> 2);
                if (readyHelpers >= 1 && remainingMs() > 80) {
                    // Brief warmup dispatch on all ready helpers so helper JIT tiers up before timing.
                    exports.run_parallel(Math.min(64, perDispatch), readyHelpers, readyHelpers);
                    const t2Start = performance.now();
                    for (let d = 0; d < PROBE_DISPATCHES; d++) {
                        exports.run_parallel(perDispatch, 1, readyHelpers);
                    }
                    const t2Ms = performance.now() - t2Start;
                    measurements.push({ simd: threadSimd, threads: 2, ms: t2Ms, workUnits });

                    if (readyHelpers >= 3 && maxThreads >= 4 && remainingMs() > 70) {
                        const t4Start = performance.now();
                        for (let d = 0; d < PROBE_DISPATCHES; d++) {
                            exports.run_parallel(perDispatch, 3, readyHelpers);
                        }
                        const t4Ms = performance.now() - t4Start;
                        measurements.push({ simd: threadSimd, threads: 4, ms: t4Ms, workUnits });
                    } else if (maxThreads >= 4 && remainingMs() <= 70) {
                        timedOut = true;
                    }
                }
            } finally {
                try { exports.probe_shutdown(); } catch {}
                if (spawnToken !== null && helperSpawner.releaseProbe) {
                    await helperSpawner.releaseProbe(spawnToken).catch(() => {});
                }
            }
        } else if (canCompareThreads && remainingMs() <= 180) {
            timedOut = true;
        }

        const chosen = chooseBestCandidate(measurements, {
            capabilities: caps,
            availableBuilds,
            requestedSimd,
            requestedThreads,
        });
        const result = {
            simd: chosen.simd,
            threads: chosen.threads,
            source: timedOut && measurements.length <= 1 ? "fallback" : "calibrated",
            reason: timedOut ? `${chosen.reason} (budget-capped)` : chosen.reason,
            durationMs: performance.now() - startedAt,
            budgetMs,
            timedOut,
            cacheHit: false,
            cacheKey,
            candidates: measurements,
            capabilities: caps,
        };
        if (cacheMode !== "off" && !timedOut && requestedSimd === "auto" && requestedThreads === "auto") {
            writeCachedDecision(cacheKey, result, storage);
        }
        return result;
    } catch (error) {
        if (signal?.aborted || (error instanceof DOMException && error.name === "AbortError")) {
            throw abortError();
        }
        const safeSimd = requestedSimd === "auto" ? "simd128" : requestedSimd;
        const safeThreads = requestedThreads === "auto"
            ? (measurements.length > 0
                ? chooseBestCandidate(measurements, { capabilities: caps, availableBuilds, requestedSimd, requestedThreads }).threads
                : 1)
            : Math.min(requestedThreads, maxThreads);
        return {
            simd: safeSimd,
            threads: safeThreads,
            source: "fallback",
            reason: `probe-error: ${error instanceof Error ? error.message : String(error)}`,
            durationMs: performance.now() - startedAt,
            budgetMs,
            timedOut,
            cacheHit: false,
            cacheKey,
            candidates: measurements,
            capabilities: caps,
        };
    }
}
