//! Opt-in native wall-clock and Rust heap profiling. Install
//! `CountingAllocator` as the binary's global allocator before collecting a report.
//! Heap scopes are process-wide and include allocations from inference workers.

#[cfg(feature = "supertonic")]
use crate::format::Package;
use crate::{Error, Result};
use std::alloc::{GlobalAlloc, Layout};
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;
#[cfg(not(target_family = "wasm"))]
use std::time::Instant;

#[cfg(all(target_family = "wasm", feature = "wasm-profile"))]
#[link(wasm_import_module = "env")]
extern "C" {
    fn p_run_perf_now_ms() -> f64;
}

#[cfg(not(target_family = "wasm"))]
struct Clock(Instant);

#[cfg(not(target_family = "wasm"))]
impl Clock {
    #[inline]
    fn now() -> Self {
        Self(Instant::now())
    }

    #[inline]
    fn elapsed(&self) -> Duration {
        self.0.elapsed()
    }
}

#[cfg(all(target_family = "wasm", feature = "wasm-profile"))]
struct Clock(f64);

#[cfg(all(target_family = "wasm", feature = "wasm-profile"))]
impl Clock {
    #[inline]
    fn now() -> Self {
        Self(unsafe { p_run_perf_now_ms() })
    }

    #[inline]
    fn elapsed(&self) -> Duration {
        let dt_ms = (unsafe { p_run_perf_now_ms() } - self.0).max(0.0);
        Duration::from_secs_f64(dt_ms * 1e-3)
    }
}

#[cfg(all(target_family = "wasm", not(feature = "wasm-profile")))]
struct Clock;

#[cfg(all(target_family = "wasm", not(feature = "wasm-profile")))]
impl Clock {
    #[inline]
    fn now() -> Self {
        Self
    }

    #[inline]
    fn elapsed(&self) -> Duration {
        Duration::ZERO
    }
}

#[cfg(all(target_family = "wasm", feature = "wasm-profile"))]
pub fn wasm_clock_overhead_ms(iters: u32) -> f64 {
    let start = unsafe { p_run_perf_now_ms() };
    let mut acc = 0.0_f64;
    for _ in 0..iters {
        acc += unsafe { p_run_perf_now_ms() };
    }
    std::hint::black_box(acc);
    (unsafe { p_run_perf_now_ms() } - start).max(0.0)
}

static SESSION: Mutex<()> = Mutex::new(());
static INSTALLED: AtomicBool = AtomicBool::new(false);
static ACTIVE: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAKS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static REALLOCS: AtomicUsize = AtomicUsize::new(0);
static REQUESTED: AtomicUsize = AtomicUsize::new(0);

/// A global allocator wrapper that counts successful Rust heap requests.
pub struct CountingAllocator<A>(pub A);

unsafe impl<A: GlobalAlloc> GlobalAlloc for CountingAllocator<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = self.0.alloc(layout);
        if !ptr.is_null() {
            allocated(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = self.0.alloc_zeroed(layout);
        if !ptr.is_null() {
            allocated(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        self.0.dealloc(ptr, layout);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let new_ptr = self.0.realloc(ptr, layout, size);
        if !new_ptr.is_null() {
            let active = ACTIVE.load(Relaxed);
            if active != 0 {
                REALLOCS.fetch_add(1, Relaxed);
                REQUESTED.fetch_add(size, Relaxed);
            }
            if size >= layout.size() {
                grow(size - layout.size(), active);
            } else {
                LIVE.fetch_sub(layout.size() - size, Relaxed);
            }
        }
        new_ptr
    }
}

fn allocated(bytes: usize) {
    INSTALLED.store(true, Relaxed);
    let active = ACTIVE.load(Relaxed);
    if active != 0 {
        ALLOCS.fetch_add(1, Relaxed);
        REQUESTED.fetch_add(bytes, Relaxed);
    }
    grow(bytes, active);
}

fn grow(bytes: usize, active: usize) {
    let live = LIVE.fetch_add(bytes, Relaxed) + bytes;
    for peak in &PEAKS[..active] {
        peak.fetch_max(live, Relaxed);
    }
}

pub(crate) struct Session;

impl Session {
    pub(crate) fn begin() -> Result<MutexGuard<'static, ()>> {
        if cfg!(all(target_family = "wasm", not(feature = "wasm-profile"))) {
            return Err(Error::new("the built-in profiler requires a native clock"));
        }
        Self::heap()
    }

    fn heap() -> Result<MutexGuard<'static, ()>> {
        if !INSTALLED.load(Relaxed) {
            return Err(Error::new(
                "install CountingAllocator as the global allocator",
            ));
        }
        SESSION
            .try_lock()
            .map_err(|_| Error::new("only one process-wide profile can run at a time"))
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(crate) enum Level {
    Phase,
    Graph,
    Node,
}

/// Allocation counts and requested heap bytes for one measured scope.
#[repr(C)]
pub struct HeapMetrics {
    pub allocations: usize,
    pub reallocations: usize,
    pub requested_bytes: usize,
    pub heap_peak_bytes: usize,
    pub heap_peak_growth_bytes: usize,
    pub live_bytes: usize,
}

impl HeapMetrics {
    pub fn write_json(&self, mut out: impl Write) -> io::Result<()> {
        write!(
            out,
            "{{\"allocations\":{},\"reallocations\":{},\"requested_bytes\":{},\"heap_peak_bytes\":{},\"heap_peak_growth_bytes\":{},\"live_bytes\":{}}}",
            self.allocations,
            self.reallocations,
            self.requested_bytes,
            self.heap_peak_bytes,
            self.heap_peak_growth_bytes,
            self.live_bytes,
        )
    }
}

/// Measure Rust allocation traffic without reading a clock. Install
/// `CountingAllocator` and keep other process work idle while measuring.
pub fn measure_heap<T>(run: impl FnOnce() -> T) -> Result<(T, HeapMetrics)> {
    let _session = Session::heap()?;
    let scope = HeapSpan::start(Level::Phase);
    let result = run();
    Ok((result, scope.metrics()))
}

/// Totals across a scope's executions. Heap peaks are the maximum over those
/// executions, in requested Rust allocation bytes.
#[derive(Default)]
pub struct Metrics {
    pub elapsed: Duration,
    pub calls: usize,
    pub allocations: usize,
    pub reallocations: usize,
    pub requested_bytes: usize,
    pub heap_peak_bytes: usize,
    pub heap_peak_growth_bytes: usize,
}

impl Metrics {
    pub(crate) fn measure(&mut self, level: Level) -> Span<'_> {
        Span {
            metrics: self,
            heap: HeapSpan::start(level),
            started: Clock::now(),
        }
    }

    /// Write metrics for this phase as a JSON object.
    pub fn write_json(&self, out: impl Write) -> io::Result<()> {
        self.write_metrics(out, self.elapsed)
    }

    fn write_metrics(&self, mut out: impl Write, total: Duration) -> io::Result<()> {
        let share = if total.is_zero() {
            0.0
        } else {
            self.elapsed.as_secs_f64() / total.as_secs_f64() * 100.0
        };
        write!(
            out,
            "{{\"ms\":{:.6},\"share_pct\":{:.6},\"calls\":{},\"allocations\":{},\"reallocations\":{},\"requested_bytes\":{},\"heap_peak_bytes\":{},\"heap_peak_growth_bytes\":{}}}",
            self.elapsed.as_secs_f64() * 1000.0,
            share,
            self.calls,
            self.allocations,
            self.reallocations,
            self.requested_bytes,
            self.heap_peak_bytes,
            self.heap_peak_growth_bytes,
        )
    }
}

pub(crate) struct Span<'a> {
    metrics: &'a mut Metrics,
    heap: HeapSpan,
    started: Clock,
}

struct HeapSpan {
    level: usize,
    entry: usize,
    allocations: usize,
    reallocations: usize,
    requested: usize,
}

impl HeapSpan {
    fn start(level: Level) -> Self {
        let level = level as usize;
        let entry = LIVE.load(Relaxed);
        PEAKS[level].store(entry, Relaxed);
        let scope = Self {
            level,
            entry,
            allocations: ALLOCS.load(Relaxed),
            reallocations: REALLOCS.load(Relaxed),
            requested: REQUESTED.load(Relaxed),
        };
        ACTIVE.store(level + 1, Relaxed);
        scope
    }

    fn metrics(&self) -> HeapMetrics {
        let peak = PEAKS[self.level].load(Relaxed);
        HeapMetrics {
            allocations: ALLOCS.load(Relaxed).wrapping_sub(self.allocations),
            reallocations: REALLOCS.load(Relaxed).wrapping_sub(self.reallocations),
            requested_bytes: REQUESTED.load(Relaxed).wrapping_sub(self.requested),
            heap_peak_bytes: peak,
            heap_peak_growth_bytes: peak.saturating_sub(self.entry),
            live_bytes: LIVE.load(Relaxed),
        }
    }
}

impl Drop for HeapSpan {
    fn drop(&mut self) {
        ACTIVE.store(self.level, Relaxed);
    }
}

impl Drop for Span<'_> {
    fn drop(&mut self) {
        self.metrics.elapsed += self.started.elapsed();
        let heap = self.heap.metrics();
        self.metrics.calls += 1;
        self.metrics.allocations += heap.allocations;
        self.metrics.reallocations += heap.reallocations;
        self.metrics.requested_bytes += heap.requested_bytes;
        self.metrics.heap_peak_bytes = self.metrics.heap_peak_bytes.max(heap.heap_peak_bytes);
        self.metrics.heap_peak_growth_bytes = self
            .metrics
            .heap_peak_growth_bytes
            .max(heap.heap_peak_growth_bytes);
    }
}

#[cfg(feature = "supertonic")]
pub(crate) struct GraphProfile {
    pub(crate) metrics: Metrics,
    pub(crate) nodes: Vec<Metrics>,
}

/// Measurements for a synthesis request, aggregated across chunks and steps.
#[cfg(feature = "supertonic")]
pub struct Profile<'a> {
    model: &'a Package,
    pub total: Metrics,
    pub(crate) graphs: [GraphProfile; 4],
}

#[cfg(feature = "supertonic")]
impl<'a> Profile<'a> {
    pub(crate) fn new(model: &'a Package) -> Self {
        Self {
            model,
            total: Metrics::default(),
            graphs: std::array::from_fn(|i| GraphProfile {
                metrics: Metrics::default(),
                nodes: (0..model.graphs[i].nodes.len())
                    .map(|_| Metrics::default())
                    .collect(),
            }),
        }
    }

    /// Write the full synthesis report as JSON, including graph and node timings.
    pub fn write_json(&self, mut out: impl Write) -> io::Result<()> {
        const NAMES: [&str; 4] = [
            "duration_predictor",
            "text_encoder",
            "vector_estimator",
            "vocoder",
        ];
        write!(out, "{{\"total\":")?;
        self.total.write_json(&mut out)?;
        write!(out, ",\"graphs\":[")?;
        for (index, (name, report)) in NAMES.into_iter().zip(&self.graphs).enumerate() {
            if index != 0 {
                write!(out, ",")?;
            }
            write!(out, "{{\"name\":\"{name}\",\"metrics\":")?;
            report.metrics.write_metrics(&mut out, self.total.elapsed)?;
            write!(out, ",\"nodes\":[")?;
            for (i, (node, metrics)) in self.model.graphs[index]
                .nodes
                .iter()
                .zip(&report.nodes)
                .enumerate()
            {
                if i != 0 {
                    write!(out, ",")?;
                }
                write!(out, "{{\"index\":{i},\"op\":\"{:?}\",\"name\":", node.op)?;
                write_string(&mut out, &node.name)?;
                if node.op == crate::format::Op::Conv {
                    let kernel = node.ints("kernel_shape", &[]);
                    if !kernel.is_empty() {
                        write!(out, ",\"kernel_shape\":{kernel:?}")?;
                    }
                }
                write!(
                    out,
                    ",\"cache_skips\":{},\"metrics\":",
                    report.metrics.calls - metrics.calls
                )?;
                metrics.write_metrics(&mut out, self.total.elapsed)?;
                write!(out, "}}")?;
            }
            write!(out, "]}}")?;
        }
        write!(out, "]}}")
    }
}

#[cfg(feature = "supertonic")]
fn write_string(mut out: impl Write, value: &str) -> io::Result<()> {
    out.write_all(b"\"")?;
    for ch in value.chars() {
        match ch {
            '"' => out.write_all(b"\\\"")?,
            '\\' => out.write_all(b"\\\\")?,
            '\0'..='\u{1f}' => write!(out, "\\u{:04x}", ch as u32)?,
            _ => out.write_all(ch.encode_utf8(&mut [0; 4]).as_bytes())?,
        }
    }
    out.write_all(b"\"")
}
