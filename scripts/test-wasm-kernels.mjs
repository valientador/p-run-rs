import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));

const testBuilds = [
    {
        name: "simd128",
        path: process.env.PRUN_WASM_TEST_SIMD128
            ?? path.join(root, "target", "test-simd128", "wasm32-unknown-unknown", "release", "p_run.wasm"),
    },
    {
        name: "relaxed-simd",
        path: process.env.PRUN_WASM_TEST_RELAXED
            ?? path.join(root, "target", "test-relaxed", "wasm32-unknown-unknown", "release", "p_run.wasm"),
    },
];

const prodBuilds = [
    {
        name: "simd128",
        path: process.env.PRUN_WASM_PROD_SIMD128
            ?? path.join(root, "web", "assets", "p-run-simd128.wasm"),
    },
    {
        name: "relaxed-simd",
        path: process.env.PRUN_WASM_PROD_RELAXED
            ?? path.join(root, "web", "assets", "p-run-relaxed-simd.wasm"),
    },
];

function erfScalarF32(x) {
    const a = Math.fround(Math.abs(x));
    const t = Math.fround(1 / Math.fround(1 + Math.fround(Math.fround(0.3275911) * a)));
    let p = Math.fround(1.0614054);
    for (const c of [-1.4531521, 1.4214138, -0.28449672, 0.2548296]) {
        p = Math.fround(Math.fround(p * t) + Math.fround(c));
    }
    const mag = Math.fround(1 - Math.fround(Math.fround(p * t) * Math.fround(Math.exp(Math.fround(-Math.fround(a * a))))));
    return x < 0 ? -mag : mag;
}

function geluRefF32(x) {
    const xf = Math.fround(x);
    const inv = Math.fround(xf / Math.fround(Math.SQRT2));
    return Math.fround(Math.fround(xf * Math.fround(1 + erfScalarF32(inv))) * 0.5);
}

const f32Buf = new ArrayBuffer(4);
const f32View = new Float32Array(f32Buf);
const i32View = new Int32Array(f32Buf);
function ulpDistance(a, b) {
    const ord = (v) => {
        f32View[0] = v;
        const bits = i32View[0];
        return bits < 0 ? (-2147483648 - bits) : bits;
    };
    return Math.abs(ord(a) - ord(b));
}

function analyzeGeluError(inputs, actual) {
    let maxAbs = 0;
    let maxRel = 0;
    let sumAbs = 0;
    const ulps = [];
    for (let i = 0; i < inputs.length; i++) {
        const ref = geluRefF32(inputs[i]);
        const y = actual[i];
        assert.ok(Number.isFinite(y), `non-finite GELU output at ${i}: x=${inputs[i]} -> ${y}`);
        const abs = Math.abs(y - ref);
        if (abs > maxAbs) maxAbs = abs;
        sumAbs += abs;
        if (Math.abs(ref) >= 1e-2) {
            const rel = abs / Math.abs(ref);
            if (rel > maxRel) maxRel = rel;
            ulps.push(ulpDistance(y, ref));
        }
    }
    ulps.sort((a, b) => a - b);
    const maxUlp = ulps.length ? ulps[ulps.length - 1] : 0;
    const p99Ulp = ulps.length ? ulps[Math.floor(ulps.length * 0.99)] : 0;
    const p50Ulp = ulps.length ? ulps[Math.floor(ulps.length * 0.50)] : 0;
    return { maxAbs, maxRel, meanAbs: sumAbs / inputs.length, p50Ulp, p99Ulp, maxUlp };
}

for (const build of testBuilds) {
    test(`WASM ${build.name}: direct GELU and W4A8 (Asym & Sym) kernel regression suite`, async () => {
        assert.ok(fs.existsSync(build.path), `missing test WASM binary: ${build.path}`);
        const mod = await WebAssembly.compile(fs.readFileSync(build.path));
        const wasm = new WebAssembly.Instance(mod).exports;
        assert.equal(typeof wasm.p_run_test_run_kernels, "function", "missing p_run_test_run_kernels export");

        const reportSize = 44; // GeluReport (24B) + W4a8Report (20B)
        const ptr = wasm.p_run_alloc(reportSize) >>> 0;
        assert.ok(ptr !== 0, "p_run_alloc failed");
        try {
            const status = wasm.p_run_test_run_kernels(ptr) >>> 0;
            const view = new DataView(wasm.memory.buffer, ptr, reportSize);
            const gelu = {
                max_abs_err: view.getFloat32(0, true),
                max_rel_err: view.getFloat32(4, true),
                mean_abs_err: view.getFloat32(8, true),
                max_ulp: view.getUint32(12, true),
                p99_ulp: view.getUint32(16, true),
                tested: view.getUint32(20, true),
            };
            const w4a8 = {
                cases_passed: view.getUint32(24, true),
                max_exact_err: view.getFloat32(28, true),
                max_continuous_rel_l2: view.getFloat32(32, true),
                asym_checked: view.getUint32(36, true),
                sym_checked: view.getUint32(40, true),
            };
            assert.equal(
                status,
                0,
                `WASM ${build.name} kernel test suite failed with code ${status}; gelu=${JSON.stringify(gelu)} w4a8=${JSON.stringify(w4a8)}`,
            );
            assert.equal(gelu.tested, 20001);
            assert.ok(gelu.max_abs_err < 1.5e-6, `max_abs_err=${gelu.max_abs_err}`);
            assert.ok(gelu.max_rel_err < 5e-5, `max_rel_err=${gelu.max_rel_err}`);
            assert.ok(gelu.p99_ulp <= 8, `p99_ulp=${gelu.p99_ulp}`);
            assert.ok(gelu.max_ulp <= 128, `max_ulp=${gelu.max_ulp}`);
            assert.equal(w4a8.cases_passed, 7);
            assert.equal(w4a8.asym_checked, 1);
            assert.equal(w4a8.sym_checked, 1);
            assert.ok(w4a8.max_exact_err < 1e-3, `max_exact_err=${w4a8.max_exact_err}`);
            assert.ok(w4a8.max_continuous_rel_l2 < 2e-3, `max_continuous_rel_l2=${w4a8.max_continuous_rel_l2}`);
            console.log(`[WASM ${build.name}] GELU:`, gelu, "W4A8:", w4a8);
        } finally {
            wasm.p_run_free_bytes(ptr, reportSize);
        }
        assert.equal(typeof wasm.p_run_test_unpack_and_dot, "function", "missing p_run_test_unpack_and_dot export");
        assert.equal(wasm.p_run_test_unpack_and_dot() >>> 0, 0, `WASM ${build.name} unpack/dot verification failed`);
    });

    test(`WASM ${build.name}: GELU accuracy distribution on sampled activations`, async () => {
        const mod = await WebAssembly.compile(fs.readFileSync(build.path));
        const wasm = new WebAssembly.Instance(mod).exports;
        assert.equal(typeof wasm.p_run_test_gelu_buffer, "function");

        // Build activation sample: real traced latent tensor if available, plus skewed outlier sweep.
        const tracePath = path.join(root, ".local", "baseline-trace-t1", "0_latent_0.f32");
        let sample;
        let sourceName;
        if (fs.existsSync(tracePath)) {
            const raw = fs.readFileSync(tracePath);
            sample = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
            sourceName = "real_latent_0";
        } else {
            sample = new Float32Array(16387);
            let s = 0x12345678;
            for (let i = 0; i < sample.length; i++) {
                s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
                const u = (s / 0xffffffff) * 2 - 1;
                sample[i] = i % 37 === 0 ? u * 18.0 : u * 3.5;
            }
            sourceName = "synthetic_outlier";
        }

        const byteLen = sample.byteLength;
        const ptr = wasm.p_run_alloc(byteLen) >>> 0;
        assert.ok(ptr !== 0);
        try {
            new Float32Array(wasm.memory.buffer, ptr, sample.length).set(sample);
            assert.equal(wasm.p_run_test_gelu_buffer(ptr, sample.length) >>> 0, 0);
            const actual = new Float32Array(wasm.memory.buffer, ptr, sample.length).slice();
            const stats = analyzeGeluError(sample, actual);
            assert.ok(stats.maxAbs < 1.5e-6, `${sourceName} maxAbs=${stats.maxAbs}`);
            assert.ok(stats.maxRel < 5e-5, `${sourceName} maxRel=${stats.maxRel}`);
            // The synthetic sweep samples the cancellation region more often than the real trace.
            assert.ok(stats.p99Ulp <= (sourceName === "synthetic_outlier" ? 20 : 8), `${sourceName} p99Ulp=${stats.p99Ulp}`);
            assert.ok(stats.maxUlp <= 128, `${sourceName} maxUlp=${stats.maxUlp}`);
            console.log(`[WASM ${build.name}] GELU (${sourceName}, n=${sample.length}):`, stats);
        } finally {
            wasm.p_run_free_bytes(ptr, byteLen);
        }
    });
}

for (const build of prodBuilds) {
    test(`WASM production ${build.name}: no test exports and no profiler clock imports`, async () => {
        assert.ok(fs.existsSync(build.path), `missing production WASM binary: ${build.path}`);
        const mod = await WebAssembly.compile(fs.readFileSync(build.path));
        const exports = WebAssembly.Module.exports(mod).map((e) => e.name);
        const imports = WebAssembly.Module.imports(mod);
        const testExports = exports.filter((name) => name.includes("test"));
        assert.deepEqual(testExports, [], `production WASM leaked test exports: ${testExports}`);
        assert.deepEqual(imports, [], `production WASM has unexpected imports: ${JSON.stringify(imports)}`);
    });
}
