// Helper Web Worker for shared-memory WebAssembly Threads execution
// and Smart Auto Runtime micro-probe calibration.
self.addEventListener("message", ({ data }) => {
    const { module, memory } = data;
    try {
        const instance = new WebAssembly.Instance(module, { env: { memory } });
        const exports = instance.exports;
        if (data.probe) {
            exports.probe_worker(data.workerId >>> 0);
            self.postMessage({ status: "exited" });
            return;
        }
        const { handle, stackTop, tlsPtr } = data;
        if (exports.__stack_pointer && stackTop) {
            exports.__stack_pointer.value = stackTop;
        }
        if (typeof exports.__wasm_init_tls === "function" && tlsPtr) {
            exports.__wasm_init_tls(tlsPtr);
        }
        exports.p_run_worker_run(handle);
        self.postMessage({ status: "exited" });
    } catch (error) {
        self.postMessage({
            status: "error",
            error: error instanceof Error ? error.message : String(error),
        });
    }
}, { once: true });
