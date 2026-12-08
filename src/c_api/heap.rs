//! Heap-only WASM entry points for allocation benchmarks.
use super::*;
use crate::profiling::{measure_heap, CountingAllocator, HeapMetrics};

#[global_allocator]
static ALLOCATOR: CountingAllocator<std::alloc::System> = CountingAllocator(std::alloc::System);

unsafe fn capture(out: *mut HeapMetrics, run: impl FnOnce() -> i32) -> i32 {
    if out.is_null() {
        return 1;
    }
    match measure_heap(run) {
        Ok((status, heap)) => {
            unsafe { out.write(heap) };
            status
        }
        Err(_) => 2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_wasm_profile_synthesize_pcm(
    model: *const Model,
    text: *const c_char,
    language: *const c_char,
    voice: *const c_char,
    options: *const COptions,
    out: *mut CBuffer,
    heap: *mut HeapMetrics,
) -> i32 {
    unsafe {
        capture(heap, || {
            p_run_synthesize_pcm(model, text, language, voice, options, out)
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_wasm_profile_session_synthesize_pcm(
    session: *mut Session,
    text: *const c_char,
    language: *const c_char,
    voice: *const c_char,
    options: *const COptions,
    out: *mut CView,
    heap: *mut HeapMetrics,
) -> i32 {
    unsafe {
        capture(heap, || {
            p_run_session_synthesize_pcm(session, text, language, voice, options, out)
        })
    }
}

#[cfg(feature = "wasm-profile")]
#[repr(C)]
pub struct CProfileJson {
    ptr: *mut u8,
    len: usize,
}

#[cfg(feature = "wasm-profile")]
#[no_mangle]
pub extern "C" fn p_run_wasm_profile_clock_overhead(iters: u32) -> f64 {
    crate::profiling::wasm_clock_overhead_ms(iters)
}

#[cfg(feature = "wasm-profile")]
#[no_mangle]
pub unsafe extern "C" fn p_run_wasm_profile_session_json(
    session: *mut Session,
    text: *const c_char,
    language: *const c_char,
    voice: *const c_char,
    options: *const COptions,
    out: *mut CView,
    json_out: *mut CProfileJson,
) -> i32 {
    if out.is_null() || json_out.is_null() {
        return 1;
    }
    unsafe {
        out.write(CView {
            samples: ptr::null(),
            len: 0,
            sample_rate: 0,
        });
        json_out.write(CProfileJson {
            ptr: ptr::null_mut(),
            len: 0,
        });
    }
    let Some(session) = (unsafe { session.as_mut() }) else {
        return 1;
    };
    match catch_unwind(AssertUnwindSafe(|| -> Result<()> {
        let options = unsafe { options.as_ref() }.map_or_else(
            || Options {
                threads: session.threads,
                ..Options::default()
            },
            COptions::options,
        );
        let (audio, profile) = session.synthesize_profiled(
            unsafe { string(text)? },
            unsafe { string(language)? },
            unsafe { string(voice)? },
            options,
        )?;
        let mut buf = Vec::new();
        profile
            .write_json(&mut buf)
            .map_err(|e| crate::Error::new(e.to_string()))?;
        let json_len = buf.len();
        let json_ptr = Box::into_raw(buf.into_boxed_slice()).cast();
        unsafe {
            out.write(CView {
                samples: audio.samples.as_ptr(),
                len: audio.samples.len(),
                sample_rate: audio.sample_rate,
            });
            json_out.write(CProfileJson {
                ptr: json_ptr,
                len: json_len,
            });
        }
        Ok(())
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(_)) => 1,
        Err(_) => 2,
    }
}
