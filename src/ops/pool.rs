#[cfg(not(target_family = "wasm"))]
use std::{
    any::Any,
    cell::UnsafeCell,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::*},
        Arc, Condvar, Mutex,
    },
};

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
use std::{
    cell::UnsafeCell,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*},
        Arc,
    },
};

#[derive(Default)]
pub(crate) struct Pool {
    #[cfg(not(target_family = "wasm"))]
    shared: Option<Arc<Shared>>,
    #[cfg(not(target_family = "wasm"))]
    handles: Vec<std::thread::JoinHandle<()>>,
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    wasm_shared: Option<Arc<WasmShared>>,
}

#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Copy)]
struct Job {
    context: *const (),
    run: unsafe fn(*const (), usize, usize),
    start: usize,
    end: usize,
}

#[cfg(not(target_family = "wasm"))]
#[repr(align(64))]
struct WorkerSlot {
    epoch: AtomicUsize,
    parked: AtomicBool,
    job: UnsafeCell<Job>,
    park_lock: Mutex<()>,
    park_cv: Condvar,
}

#[cfg(not(target_family = "wasm"))]
struct Shared {
    workers: Vec<WorkerSlot>,
    remaining: AtomicUsize,
    shutdown: AtomicBool,
    has_panic: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send + 'static>>>,
}

// Safety: the sole dispatcher publishes each Job before updating its epoch. Workers
// acquire that epoch, then release completion before the dispatcher can reuse the slot.
#[cfg(not(target_family = "wasm"))]
unsafe impl Sync for Shared {}
#[cfg(not(target_family = "wasm"))]
unsafe impl Send for Shared {}

#[cfg(not(target_family = "wasm"))]
fn discard_panic(payload: Box<dyn Any + Send + 'static>) {
    if let Err(nested) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload))) {
        // A second panicking destructor must not terminate a worker or a dispatcher.
        std::mem::forget(nested);
    }
}

#[cfg(not(target_family = "wasm"))]
#[inline]
fn range_for(worker_idx: usize, active_threads: usize, count: usize) -> (usize, usize) {
    let base = count / active_threads;
    let rem = count % active_threads;
    let start = worker_idx * base + worker_idx.min(rem);
    let end = start + base + usize::from(worker_idx < rem);
    (start, end)
}

#[cfg(not(target_family = "wasm"))]
fn worker_loop(slot_idx: usize, shared: Arc<Shared>) {
    // ~0.4-0.6 ms brief spin covers inter-op gaps inside an utterance; after that,
    // park on Condvar for 0% idle CPU.
    const SPIN_ITERS: u32 = 32_000;
    let slot = &shared.workers[slot_idx];
    let mut seen_epoch = 0usize;
    loop {
        let mut cur = slot.epoch.load(Acquire);
        if cur == seen_epoch {
            let mut spins = 0u32;
            while cur == seen_epoch && spins < SPIN_ITERS {
                std::hint::spin_loop();
                spins += 1;
                cur = slot.epoch.load(Acquire);
            }
            if cur == seen_epoch {
                let mut guard = slot.park_lock.lock().unwrap_or_else(|e| e.into_inner());
                slot.parked.store(true, SeqCst);
                cur = slot.epoch.load(SeqCst);
                while cur == seen_epoch {
                    guard = slot.park_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                    cur = slot.epoch.load(SeqCst);
                }
                slot.parked.store(false, SeqCst);
            }
        }
        seen_epoch = cur;
        if shared.shutdown.load(Acquire) {
            break;
        }
        let job = unsafe { *slot.job.get() };
        if job.start < job.end {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                unsafe { (job.run)(job.context, job.start, job.end) };
            }));
            if let Err(err) = result {
                let discarded = {
                    let mut panic_slot = shared.panic.lock().unwrap_or_else(|e| e.into_inner());
                    if panic_slot.is_none() {
                        *panic_slot = Some(err);
                        None
                    } else {
                        Some(err)
                    }
                };
                if let Some(discarded) = discarded {
                    discard_panic(discarded);
                }
                shared.has_panic.store(true, Release);
            }
        }
        shared.remaining.fetch_sub(1, Release);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[derive(Clone, Copy)]
struct WasmJob {
    context: *const (),
    run: unsafe fn(*const (), usize, usize),
    count: usize,
    grain: usize,
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[repr(align(64))]
struct WasmSlot {
    /// 0 = unattached, 1 = attached/ready
    state: AtomicU32,
    /// Per-slot wakeup counter (only modified by the coordinator after observing state == 1, or on shutdown).
    epoch: AtomicU32,
    /// True only while the worker is about to enter or inside `memory_atomic_wait32`.
    parked: AtomicBool,
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[repr(align(64))]
struct AlignedUsize(AtomicUsize);

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[repr(align(64))]
struct AlignedU32(AtomicU32);

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub(crate) struct WasmShared {
    slots: Vec<WasmSlot>,
    claimed_workers: AtomicUsize,
    ready_workers: AtomicU32,
    shutdown: AtomicBool,
    job: UnsafeCell<WasmJob>,
    next_idx: AlignedUsize,
    remaining: AlignedU32,
}

// Safety: the sole coordinator writes `job`, `next_idx`, and `remaining` before updating
// each active slot's `epoch` with SeqCst. Each woken worker acquires its slot's `epoch`,
// claims disjoint [start, end) ranges via atomic `next_idx`, and releases completion via
// `remaining.fetch_sub(1, Release)` before the coordinator returns or reuses `job`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
unsafe impl Sync for WasmShared {}
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
unsafe impl Send for WasmShared {}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
impl WasmShared {
    fn new(worker_count: usize) -> Self {
        unsafe fn noop(_: *const (), _: usize, _: usize) {}
        let slots = (0..worker_count)
            .map(|_| WasmSlot {
                state: AtomicU32::new(0),
                epoch: AtomicU32::new(0),
                parked: AtomicBool::new(false),
            })
            .collect();
        Self {
            slots,
            claimed_workers: AtomicUsize::new(0),
            ready_workers: AtomicU32::new(0),
            shutdown: AtomicBool::new(false),
            job: UnsafeCell::new(WasmJob {
                context: std::ptr::null(),
                run: noop,
                count: 0,
                grain: 1,
            }),
            next_idx: AlignedUsize(AtomicUsize::new(0)),
            remaining: AlignedU32(AtomicU32::new(0)),
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[inline]
fn run_dynamic_work(shared: &WasmShared) {
    let job = unsafe { *shared.job.get() };
    loop {
        let start = shared.next_idx.0.fetch_add(job.grain, Relaxed);
        if start >= job.count {
            break;
        }
        let end = (start + job.grain).min(job.count);
        unsafe { (job.run)(job.context, start, end) };
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub(crate) unsafe fn wasm_worker_run(handle: *const WasmShared) {
    if handle.is_null() {
        return;
    }
    let shared = unsafe { Arc::from_raw(handle) };
    let slot_idx = shared.claimed_workers.fetch_add(1, AcqRel);
    let Some(slot) = shared.slots.get(slot_idx) else {
        return;
    };
    if shared.shutdown.load(Acquire) {
        return;
    }
    slot.state.store(1, SeqCst);
    if shared.shutdown.load(SeqCst) {
        slot.state.store(0, Release);
        return;
    }
    shared.ready_workers.fetch_add(1, Release);

    const SPIN_ITERS: u32 = 32_000;
    let mut seen_epoch = 0u32;
    loop {
        let mut cur = slot.epoch.load(Acquire);
        if cur == seen_epoch {
            let mut spins = 0u32;
            while cur == seen_epoch && spins < SPIN_ITERS {
                core::hint::spin_loop();
                spins += 1;
                cur = slot.epoch.load(Acquire);
            }
            if cur == seen_epoch {
                slot.parked.store(true, SeqCst);
                cur = slot.epoch.load(SeqCst);
                while cur == seen_epoch {
                    unsafe {
                        core::arch::wasm32::memory_atomic_wait32(
                            slot.epoch.as_ptr().cast::<i32>(),
                            seen_epoch as i32,
                            -1,
                        );
                    }
                    cur = slot.epoch.load(SeqCst);
                }
                slot.parked.store(false, Release);
            }
        }
        seen_epoch = cur;
        if shared.shutdown.load(Acquire) {
            break;
        }
        run_dynamic_work(&shared);
        shared.remaining.0.fetch_sub(1, Release);
    }

    slot.state.store(0, Release);
    shared.ready_workers.fetch_sub(1, Release);
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub(crate) unsafe fn wasm_worker_handle_free(handle: *const WasmShared) {
    if !handle.is_null() {
        drop(unsafe { Arc::from_raw(handle) });
    }
}

impl Pool {
    pub(super) fn new(_threads: usize) -> Self {
        #[allow(unused_mut)]
        let mut pool = Self::default();
        #[cfg(not(target_family = "wasm"))]
        if _threads > 1 {
            unsafe fn noop(_: *const (), _: usize, _: usize) {}
            let worker_count = _threads - 1;
            let workers: Vec<WorkerSlot> = (0..worker_count)
                .map(|_| WorkerSlot {
                    epoch: AtomicUsize::new(0),
                    parked: AtomicBool::new(false),
                    job: UnsafeCell::new(Job {
                        context: std::ptr::null(),
                        run: noop,
                        start: 0,
                        end: 0,
                    }),
                    park_lock: Mutex::new(()),
                    park_cv: Condvar::new(),
                })
                .collect();
            let shared = Arc::new(Shared {
                workers,
                remaining: AtomicUsize::new(0),
                shutdown: AtomicBool::new(false),
                has_panic: AtomicBool::new(false),
                panic: Mutex::new(None),
            });
            for slot_idx in 0..worker_count {
                let s = Arc::clone(&shared);
                match std::thread::Builder::new()
                    .name(format!("p-run-{}", slot_idx + 1))
                    .spawn(move || worker_loop(slot_idx, s))
                {
                    Ok(handle) => pool.handles.push(handle),
                    Err(_) => break,
                }
            }
            if !pool.handles.is_empty() {
                pool.shared = Some(shared);
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
        if _threads > 1 {
            pool.wasm_shared = Some(Arc::new(WasmShared::new(_threads - 1)));
        }
        pool
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    pub(crate) fn worker_handle(&self) -> *const WasmShared {
        self.wasm_shared
            .as_ref()
            .map_or(std::ptr::null(), |shared| Arc::into_raw(Arc::clone(shared)))
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    pub(crate) fn ready_workers(&self) -> u32 {
        self.wasm_shared
            .as_ref()
            .map_or(0, |shared| shared.ready_workers.load(Acquire))
    }

    pub(crate) fn chunks<F>(&mut self, output: &mut [f32], size: usize, work: usize, task: F)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        if output.is_empty() {
            return;
        }
        #[cfg(any(
            not(target_family = "wasm"),
            all(target_arch = "wasm32", target_feature = "atomics")
        ))]
        {
            let context = Context {
                ptr: output.as_mut_ptr(),
                len: output.len(),
                size,
                task: &task,
            };
            let ptr = (&context as *const Context<'_, F>).cast();
            // Each index corresponds to a disjoint mutable output slice.
            if unsafe { self.dispatch(output.len().div_ceil(size), work, ptr, execute::<F>) } {
                return;
            }
        }
        let _ = work;
        for (index, row) in output.chunks_mut(size).enumerate() {
            task(index, row);
        }
    }

    #[allow(dead_code)]
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "atomics")
    ))]
    pub(super) fn parallel_for<F: Fn(usize) + Sync>(&mut self, count: usize, work: usize, task: F) {
        #[cfg(any(
            not(target_family = "wasm"),
            all(target_arch = "wasm32", target_feature = "atomics")
        ))]
        {
            unsafe fn run<F: Fn(usize) + Sync>(context: *const (), start: usize, end: usize) {
                let task = unsafe { &*context.cast::<F>() };
                for i in start..end {
                    task(i);
                }
            }
            // The context references the shared closure for the duration of dispatch.
            if unsafe { self.dispatch(count, work, (&task as *const F).cast(), run::<F>) } {
                return;
            }
        }
        let _ = work;
        for i in 0..count {
            task(i);
        }
    }

    /// Runs `task(start, end)` over disjoint contiguous subranges covering `0..count`.
    #[allow(dead_code)]
    pub(crate) fn parallel_ranges<F: Fn(usize, usize) + Sync>(
        &mut self,
        count: usize,
        work: usize,
        task: F,
    ) {
        if count == 0 {
            return;
        }
        #[cfg(any(
            not(target_family = "wasm"),
            all(target_arch = "wasm32", target_feature = "atomics")
        ))]
        {
            unsafe fn run<F: Fn(usize, usize) + Sync>(
                context: *const (),
                start: usize,
                end: usize,
            ) {
                let task = unsafe { &*context.cast::<F>() };
                task(start, end);
            }
            if unsafe { self.dispatch(count, work, (&task as *const F).cast(), run::<F>) } {
                return;
            }
        }
        let _ = work;
        task(0, count);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    unsafe fn dispatch(
        &mut self,
        count: usize,
        work: usize,
        context: *const (),
        run: unsafe fn(*const (), usize, usize),
    ) -> bool {
        const WORK_PER_THREAD: usize = 131_072;
        let Some(shared) = &self.wasm_shared else {
            return false;
        };
        if work < 2 * WORK_PER_THREAD || shared.slots.is_empty() || count <= 1 {
            return false;
        }
        let max_needed = (work / WORK_PER_THREAD)
            .min(shared.slots.len() + 1)
            .min(count)
            .saturating_sub(1);
        if max_needed == 0 {
            return false;
        }
        let mut active_mask = 0u64;
        let mut active_workers = 0usize;
        for (idx, slot) in shared.slots.iter().enumerate().take(64) {
            if slot.state.load(Acquire) == 1 {
                active_mask |= 1u64 << idx;
                active_workers += 1;
                if active_workers == max_needed {
                    break;
                }
            }
        }
        if active_workers == 0 {
            return false;
        }
        let total_threads = active_workers + 1;
        // Fine-grained dynamic chunks balance heterogeneous cores (e.g. Apple Silicon P + E cores)
        // while keeping atomic fetch_add contention negligible.
        let grain = (count / (total_threads * 6)).max(1);
        *shared.job.get() = WasmJob {
            context,
            run,
            count,
            grain,
        };
        shared.next_idx.0.store(0, Relaxed);
        shared.remaining.0.store(active_workers as u32, Relaxed);
        for (idx, slot) in shared.slots.iter().enumerate().take(64) {
            if (active_mask & (1u64 << idx)) != 0 {
                slot.epoch.fetch_add(1, SeqCst);
                if slot.parked.load(SeqCst) {
                    core::arch::wasm32::memory_atomic_notify(slot.epoch.as_ptr().cast::<i32>(), 1);
                }
            }
        }
        run_dynamic_work(shared);
        while shared.remaining.0.load(Acquire) != 0 {
            core::hint::spin_loop();
        }
        true
    }

    // The callback's context must remain valid during this call. The callback
    // must support disjoint ranges running at the same time.
    #[cfg(not(target_family = "wasm"))]
    unsafe fn dispatch(
        &mut self,
        count: usize,
        work: usize,
        context: *const (),
        run: unsafe fn(*const (), usize, usize),
    ) -> bool {
        const WORK_PER_THREAD: usize = 262_144;
        let Some(shared) = &self.shared else {
            return false;
        };
        if work < 2 * WORK_PER_THREAD || self.handles.is_empty() || count <= 1 {
            return false;
        }
        let active_threads = (work / WORK_PER_THREAD)
            .min(self.handles.len() + 1)
            .min(count);
        if active_threads <= 1 {
            return false;
        }
        let active_workers = active_threads - 1;
        shared.has_panic.store(false, Relaxed);
        shared.remaining.store(active_workers, Release);
        for slot_idx in 0..active_workers {
            let (start, end) = range_for(slot_idx + 1, active_threads, count);
            let slot = &shared.workers[slot_idx];
            *slot.job.get() = Job {
                context,
                run,
                start,
                end,
            };
            slot.epoch.fetch_add(1, SeqCst);
            if slot.parked.load(SeqCst) {
                let _guard = slot.park_lock.lock().unwrap_or_else(|e| e.into_inner());
                slot.park_cv.notify_one();
            }
        }
        let (start0, end0) = range_for(0, active_threads, count);
        let mut error = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if start0 < end0 {
                unsafe { run(context, start0, end0) };
            }
        }))
        .err();
        let mut spins = 0u32;
        while shared.remaining.load(Acquire) != 0 {
            if spins < 8_000 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        if shared.has_panic.load(Acquire) {
            let worker_error = shared.panic.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(worker_error) = worker_error {
                if error.is_none() {
                    error = Some(worker_error);
                } else {
                    discard_panic(worker_error);
                }
            }
        }
        if let Some(error) = error {
            std::panic::resume_unwind(error);
        }
        true
    }
}

#[cfg(any(
    not(target_family = "wasm"),
    all(target_arch = "wasm32", target_feature = "atomics")
))]
struct Context<'a, F> {
    ptr: *mut f32,
    len: usize,
    size: usize,
    task: &'a F,
}

#[cfg(any(
    not(target_family = "wasm"),
    all(target_arch = "wasm32", target_feature = "atomics")
))]
unsafe fn execute<F: Fn(usize, &mut [f32]) + Sync>(ptr: *const (), start: usize, end: usize) {
    // The context and its task stay live until every dispatched partition completes.
    let context = unsafe { &*ptr.cast::<Context<'_, F>>() };
    for index in start..end {
        let offset = index * context.size;
        let len = (context.len - offset).min(context.size);
        // Each partition owns these elements until it completes.
        let row = unsafe { std::slice::from_raw_parts_mut(context.ptr.add(offset), len) };
        (context.task)(index, row);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
impl Drop for Pool {
    fn drop(&mut self) {
        if let Some(shared) = &self.wasm_shared {
            shared.shutdown.store(true, SeqCst);
            for slot in &shared.slots {
                slot.epoch.fetch_add(1, SeqCst);
                unsafe {
                    core::arch::wasm32::memory_atomic_notify(
                        slot.epoch.as_ptr().cast::<i32>(),
                        u32::MAX,
                    );
                }
            }
        }
    }
}

#[cfg(not(target_family = "wasm"))]
impl Drop for Pool {
    fn drop(&mut self) {
        if let Some(shared) = &self.shared {
            shared.shutdown.store(true, Release);
            for slot in &shared.workers[..self.handles.len()] {
                slot.epoch.fetch_add(1, SeqCst);
                let _guard = slot.park_lock.lock().unwrap_or_else(|e| e.into_inner());
                slot.park_cv.notify_one();
            }
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    #[test]
    fn spin_park_pool_handles_bursts_partial_dispatch_idle_panic_and_drop() {
        let mut pool = Pool::new(4);
        let mut buf = vec![0.0f32; 4096];
        // Stress rapid dispatches, alternating partial-thread (2/3 active) and full-thread (4 active)
        // dispatches, plus multiple idle park/wakeup boundaries and short serial fallback tasks.
        for iter in 0..400 {
            if iter == 100 || iter == 250 {
                // Force workers past SPIN_ITERS into Condvar park and verify clean wakeup.
                std::thread::sleep(std::time::Duration::from_millis(15));
            }
            let chunk = match iter % 4 {
                0 => 64,
                1 => 128,
                2 => 37,
                _ => 512,
            };
            let work = match iter % 4 {
                0 => 1024,        // serial fallback (short task)
                1 => 2 * 262_144, // 2 active threads of 4
                2 => 3 * 262_144, // 3 active threads of 4
                _ => 4 * 262_144, // all 4 active threads
            };
            pool.chunks(&mut buf, chunk, work, |i, slice| {
                for (j, v) in slice.iter_mut().enumerate() {
                    *v = (i * chunk + j + iter) as f32;
                }
            });
            for (idx, &v) in buf.iter().enumerate() {
                assert_eq!(v, (idx + iter) as f32);
            }
        }
        // Verify parallel_ranges covers [0..137) exactly once across all workers.
        let hits: Vec<AtomicUsize> = (0..137).map(|_| AtomicUsize::new(0)).collect();
        pool.parallel_ranges(hits.len(), 4 * 262_144, |start, end| {
            for i in start..end {
                hits[i].fetch_add(1, Relaxed);
            }
        });
        assert!(hits.iter().all(|h| h.load(Relaxed) == 1));

        // Verify all workers park when idle (no infinite busy-spin, 0% idle CPU).
        std::thread::sleep(std::time::Duration::from_millis(20));
        let parked_count = pool
            .shared
            .as_ref()
            .unwrap()
            .workers
            .iter()
            .filter(|w| w.parked.load(SeqCst))
            .count();
        assert_eq!(parked_count, 3);

        // Verify worker panic propagates cleanly and leaves pool usable for subsequent work + Drop.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.parallel_for(4, 4 * 262_144, |i| {
                if i == 2 {
                    panic!("intentional worker panic");
                }
            });
        }));
        assert!(panicked.is_err());
        struct PanicOnDrop;
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                panic!("panic payload destructor");
            }
        }
        let concurrent = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.parallel_for(4, 4 * 262_144, |i| {
                if i == 1 || i == 2 {
                    std::panic::panic_any(PanicOnDrop);
                }
            });
        }));
        std::mem::forget(concurrent.unwrap_err());
        pool.chunks(&mut buf, 64, 4 * 262_144, |_, slice| slice.fill(42.0));
        assert!(buf.iter().all(|&v| v == 42.0));
        drop(pool);
    }
}
