use crate::{Audio, Backend, Model, Options, Result, Session, StreamCore};
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::{ptr, slice};

#[repr(C)]
pub struct COptions {
    steps: u32,
    speed: f32,
    seed: u64,
    threads: u32,
}

#[repr(C)]
pub struct CBuffer {
    samples: *mut f32,
    len: usize,
    sample_rate: u32,
}

#[repr(C)]
pub struct CView {
    samples: *const f32,
    len: usize,
    sample_rate: u32,
}

#[repr(C)]
pub struct CStreamChunk {
    samples: *const f32,
    len: usize,
    sample_rate: u32,
    chunk_index: u32,
    pause_ms: u32,
    is_last: u32,
}

pub struct CStream {
    session: *mut Session,
    core: StreamCore,
}

impl Drop for CStream {
    fn drop(&mut self) {
        if let Some(session) = unsafe { self.session.as_mut() } {
            session.streaming = false;
        }
    }
}

impl COptions {
    fn options(&self) -> Options {
        Options {
            steps: self.steps,
            speed: self.speed,
            seed: self.seed,
            threads: self.threads as usize,
        }
    }
}

unsafe fn string<'a>(value: *const c_char) -> Result<&'a str> {
    if value.is_null() {
        return Err(crate::Error::new("null string"));
    }
    unsafe { CStr::from_ptr(value) }
        .to_str()
        .map_err(|e| crate::Error::new(e.to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn p_run_init(data: *const u8, len: usize) -> *mut Model {
    if data.is_null() || len == 0 || len > isize::MAX as usize {
        return ptr::null_mut();
    }
    catch_unwind(|| {
        let bytes = unsafe { slice::from_raw_parts(data, len) };
        Model::from_bytes(bytes.to_vec()).map_or(ptr::null_mut(), |m| Box::into_raw(Box::new(m)))
    })
    .unwrap_or(ptr::null_mut())
}

/// Consume a buffer allocated by p_run_alloc, including when parsing fails.
#[no_mangle]
pub unsafe extern "C" fn p_run_init_owned(data: *mut u8, len: usize) -> *mut Model {
    if data.is_null() || len == 0 || len > isize::MAX as usize {
        return ptr::null_mut();
    }
    catch_unwind(|| {
        let boxed = unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(data, len)) };
        Model::from_bytes(boxed.into_vec()).map_or(ptr::null_mut(), |m| Box::into_raw(Box::new(m)))
    })
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn p_run_alloc(len: usize) -> *mut u8 {
    if len == 0 || len > isize::MAX as usize {
        return ptr::null_mut();
    }
    let mut bytes = Vec::<u8>::new();
    if bytes.try_reserve_exact(len).is_err() {
        return ptr::null_mut();
    }
    bytes.resize(len, 0);
    Box::into_raw(bytes.into_boxed_slice()).cast()
}

#[no_mangle]
pub unsafe extern "C" fn p_run_free_bytes(data: *mut u8, len: usize) {
    if !data.is_null() {
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(data, len)) });
    }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_synthesize_pcm(
    model: *const Model,
    text: *const c_char,
    language: *const c_char,
    voice: *const c_char,
    options: *const COptions,
    out: *mut CBuffer,
) -> i32 {
    if out.is_null() {
        return 1;
    }
    unsafe {
        out.write(CBuffer {
            samples: ptr::null_mut(),
            len: 0,
            sample_rate: 0,
        })
    };
    let Some(model) = (unsafe { model.as_ref() }) else {
        return 1;
    };
    let audio = catch_unwind(AssertUnwindSafe(|| {
        let options = unsafe { options.as_ref() }.map_or_else(Options::default, COptions::options);
        model.synthesize(
            unsafe { string(text)? },
            unsafe { string(language)? },
            unsafe { string(voice)? },
            options,
        )
    }));
    match audio {
        Ok(Ok(Audio {
            samples,
            sample_rate,
        })) => {
            let len = samples.len();
            let samples = Box::into_raw(samples.into_boxed_slice()).cast();
            unsafe {
                out.write(CBuffer {
                    samples,
                    len,
                    sample_rate,
                })
            };
            0
        }
        Ok(Err(_)) => 1,
        Err(_) => 2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_free_pcm(out: *mut CBuffer) {
    if let Some(out) = unsafe { out.as_mut() } {
        if !out.samples.is_null() {
            drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(out.samples, out.len)) });
            out.samples = ptr::null_mut();
            out.len = 0;
            out.sample_rate = 0;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_free(model: *mut Model) {
    if !model.is_null() {
        drop(unsafe { Box::from_raw(model) });
    }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_model_sample_rate(model: *const Model) -> u32 {
    unsafe { model.as_ref() }.map_or(0, Model::sample_rate)
}

#[no_mangle]
pub unsafe extern "C" fn p_run_model_supports_w4a8(model: *const Model) -> i32 {
    unsafe { model.as_ref() }.map_or(0, |m| i32::from(m.supports_w4a8()))
}

#[no_mangle]
pub unsafe extern "C" fn p_run_model_voice_count(model: *const Model) -> u32 {
    unsafe { model.as_ref() }.map_or(0, |m| m.voices().count() as u32)
}

#[no_mangle]
pub unsafe extern "C" fn p_run_model_voice_name(
    model: *const Model,
    index: u32,
    buf: *mut u8,
    cap: usize,
) -> usize {
    let Some(model) = (unsafe { model.as_ref() }) else {
        return 0;
    };
    let Some(name) = model.voices().nth(index as usize) else {
        return 0;
    };
    let bytes = name.as_bytes();
    if !buf.is_null() && cap > 0 {
        let copy_len = bytes.len().min(cap - 1);
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buf, copy_len);
            *buf.add(copy_len) = 0;
        }
    }
    bytes.len()
}

#[no_mangle]
pub unsafe extern "C" fn p_run_model_architecture(
    model: *const Model,
    buf: *mut u8,
    cap: usize,
) -> usize {
    let Some(model) = (unsafe { model.as_ref() }) else {
        return 0;
    };
    let bytes = model.architecture().as_bytes();
    if !buf.is_null() && cap > 0 {
        let copy_len = bytes.len().min(cap - 1);
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buf, copy_len);
            *buf.add(copy_len) = 0;
        }
    }
    bytes.len()
}

/// Copies the raw PRK author metadata bytes (exact ASCII without NUL terminator, e.g. 7 bytes `314rock`).
/// Returns the byte length (0 if `model` is NULL or the model has no author metadata).
#[no_mangle]
pub unsafe extern "C" fn p_run_model_author(
    model: *const Model,
    buf: *mut u8,
    cap: usize,
) -> usize {
    let Some(model) = (unsafe { model.as_ref() }) else {
        return 0;
    };
    let Some(bytes) = model.author() else {
        return 0;
    };
    if !buf.is_null() && cap > 0 {
        let copy_len = bytes.len().min(cap);
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buf, copy_len);
        }
    }
    bytes.len()
}

#[no_mangle]
pub unsafe extern "C" fn p_run_session_new(model: *const Model, threads: u32) -> *mut Session {
    unsafe { p_run_session_new_with_backend(model, threads, 0) }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_session_new_with_backend(
    model: *const Model,
    threads: u32,
    backend: u32,
) -> *mut Session {
    let backend = match backend {
        0 => Backend::Float,
        1 => Backend::IntegerExperimental,
        2 => Backend::IntegerSymmetricExperimental,
        _ => return ptr::null_mut(),
    };
    let Some(model) = (unsafe { model.as_ref() }) else {
        return ptr::null_mut();
    };
    catch_unwind(AssertUnwindSafe(|| {
        model
            .session_with_backend(threads as usize, backend)
            .map_or(ptr::null_mut(), |session| Box::into_raw(Box::new(session)))
    }))
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn p_run_session_synthesize_pcm(
    session: *mut Session,
    text: *const c_char,
    language: *const c_char,
    voice: *const c_char,
    options: *const COptions,
    out: *mut CView,
) -> i32 {
    if out.is_null() {
        return 1;
    }
    unsafe {
        out.write(CView {
            samples: ptr::null(),
            len: 0,
            sample_rate: 0,
        })
    };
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
        let audio = session.synthesize(
            unsafe { string(text)? },
            unsafe { string(language)? },
            unsafe { string(voice)? },
            options,
        )?;
        unsafe {
            out.write(CView {
                samples: audio.samples.as_ptr(),
                len: audio.samples.len(),
                sample_rate: audio.sample_rate,
            })
        };
        Ok(())
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(_)) => 1,
        Err(_) => 2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_stream_new(
    session: *mut Session,
    text: *const c_char,
    language: *const c_char,
    voice: *const c_char,
    options: *const COptions,
) -> *mut CStream {
    let Some(session_ref) = (unsafe { session.as_mut() }) else {
        return ptr::null_mut();
    };
    catch_unwind(AssertUnwindSafe(|| -> Result<*mut CStream> {
        let options = unsafe { options.as_ref() }.map_or_else(
            || Options {
                threads: session_ref.threads,
                ..Options::default()
            },
            COptions::options,
        );
        session_ref.validate(options)?;
        let text = if text.is_null() {
            None
        } else {
            Some(unsafe { string(text)? })
        };
        let core = StreamCore::new(
            &session_ref.model,
            text,
            unsafe { string(language)? },
            unsafe { string(voice)? },
            options,
        )?;
        session_ref.streaming = true;
        Ok(Box::into_raw(Box::new(CStream { session, core })))
    }))
    .ok()
    .and_then(Result::ok)
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn p_run_stream_push(stream: *mut CStream, text: *const c_char) -> i32 {
    let Some(stream) = (unsafe { stream.as_mut() }) else {
        return 1;
    };
    match catch_unwind(AssertUnwindSafe(|| -> Result<()> {
        stream.core.push_text(unsafe { string(text)? })
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(_)) => 1,
        Err(_) => 2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_stream_finish(stream: *mut CStream) {
    if let Some(stream) = unsafe { stream.as_mut() } {
        stream.core.finish();
    }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_stream_cancel(stream: *mut CStream) {
    if let Some(stream) = unsafe { stream.as_mut() } {
        stream.core.cancel();
    }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_stream_next(
    stream: *mut CStream,
    out: *mut CStreamChunk,
) -> i32 {
    if out.is_null() {
        return 2;
    }
    unsafe {
        out.write(CStreamChunk {
            samples: ptr::null(),
            len: 0,
            sample_rate: 0,
            chunk_index: 0,
            pause_ms: 0,
            is_last: 0,
        });
    }
    let Some(stream) = (unsafe { stream.as_mut() }) else {
        return 2;
    };
    let Some(session) = (unsafe { stream.session.as_mut() }) else {
        return 2;
    };
    match catch_unwind(AssertUnwindSafe(|| -> Result<bool> {
        let Some(chunk) = stream.core.next_chunk(session)? else {
            return Ok(false);
        };
        unsafe {
            out.write(CStreamChunk {
                samples: chunk.samples.as_ptr(),
                len: chunk.samples.len(),
                sample_rate: chunk.sample_rate,
                chunk_index: chunk.index as u32,
                pause_ms: chunk.pause_ms,
                is_last: u32::from(chunk.is_last),
            });
        }
        Ok(true)
    })) {
        Ok(Ok(true)) => 0,
        Ok(Ok(false)) => 1,
        Ok(Err(_)) => 2,
        Err(_) => 3,
    }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_stream_free(stream: *mut CStream) {
    if !stream.is_null() {
        drop(unsafe { Box::from_raw(stream) });
    }
}

#[no_mangle]
pub unsafe extern "C" fn p_run_session_free(session: *mut Session) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session) });
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn p_run_wasm_threads_supported() -> i32 {
    1
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub unsafe extern "C" fn p_run_session_worker_handle(
    session: *const Session,
) -> *const std::ffi::c_void {
    unsafe { session.as_ref() }.map_or(ptr::null(), |s| s.worker_handle().cast())
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub unsafe extern "C" fn p_run_session_ready_workers(session: *const Session) -> u32 {
    unsafe { session.as_ref() }.map_or(0, Session::ready_workers)
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub unsafe extern "C" fn p_run_worker_run(handle: *const std::ffi::c_void) {
    unsafe { crate::ops::wasm_worker_run(handle.cast()) };
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub unsafe extern "C" fn p_run_worker_handle_free(handle: *const std::ffi::c_void) {
    unsafe { crate::ops::wasm_worker_handle_free(handle.cast()) };
}

#[cfg(all(feature = "profiling", target_family = "wasm"))]
mod heap;

#[cfg(all(
    feature = "wasm-kernel-tests",
    feature = "supertonic",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
mod wasm_kernel_tests {
    use crate::ops::activation::verify::{
        gelu_buffer_in_place, run_gelu_verification, GeluReport,
    };
    use crate::ops::integer::verify::{run_all_w4a8_checks, W4a8Report};

    #[repr(C)]
    pub struct KernelTestReport {
        pub gelu: GeluReport,
        pub w4a8: W4a8Report,
    }

    #[no_mangle]
    pub unsafe extern "C" fn p_run_test_run_kernels(out: *mut KernelTestReport) -> u32 {
        if out.is_null() {
            return 1;
        }
        let gelu = match run_gelu_verification() {
            Ok(report) => report,
            Err((report, code)) => {
                unsafe {
                    out.write(KernelTestReport {
                        gelu: report,
                        w4a8: W4a8Report::default(),
                    });
                }
                return code;
            }
        };
        let w4a8 = match run_all_w4a8_checks() {
            Ok(report) => report,
            Err(code) => {
                unsafe {
                    out.write(KernelTestReport {
                        gelu,
                        w4a8: W4a8Report::default(),
                    });
                }
                return code;
            }
        };
        if let Err(code) = crate::ops::shape::verify_wasm_transpose() {
            unsafe {
                out.write(KernelTestReport { gelu, w4a8 });
            }
            return code;
        }
        unsafe {
            out.write(KernelTestReport { gelu, w4a8 });
        }
        0
    }

    #[no_mangle]
    pub unsafe extern "C" fn p_run_test_gelu_buffer(ptr: *mut f32, len: usize) -> u32 {
        if ptr.is_null() && len > 0 {
            return 1;
        }
        if len > 0 {
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
            gelu_buffer_in_place(slice);
        }
        0
    }

    #[no_mangle]
    pub extern "C" fn p_run_test_unpack_and_dot() -> u32 {
        match crate::ops::dot::verify::run_unpack_and_dot_checks() {
            Ok(_) => 0,
            Err(code) => code,
        }
    }
}
