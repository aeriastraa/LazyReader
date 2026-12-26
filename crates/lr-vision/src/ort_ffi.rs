//! Minimal zero-dependency dynamic FFI binding to ONNX Runtime C API v17+.
//! Table indices verified directly against onnxruntime_c_api.h (v1.20.1, compatible with 1.17-1.32).
//!
//! Configured specifically for < 100 MB RAM:
//! - DisableMemPattern
//! - DisableCpuMemArena
//! - intra_op_num_threads = 2, inter_op_num_threads = 1

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::core::PCWSTR;

const ORT_API_VERSION: u32 = 17;
const ORT_LOGGING_ERROR: c_int = 3;
const ORT_ENABLE_ALL: c_int = 99;
const ORT_ARENA_ALLOCATOR: c_int = 0; // OrtDeviceAllocator=0, OrtArenaAllocator=0
const ORT_MEM_TYPE_DEFAULT: c_int = 0;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;

// Exact indices in struct OrtApi (verified from onnxruntime_c_api.h)
const IDX_GET_ERROR_MESSAGE: usize = 2;
const IDX_CREATE_ENV: usize = 3;
const IDX_CREATE_SESSION: usize = 7;
const IDX_RUN: usize = 9;
const IDX_CREATE_SESSION_OPTIONS: usize = 10;
const IDX_DISABLE_MEM_PATTERN: usize = 17;
const IDX_DISABLE_CPU_MEM_ARENA: usize = 19;
const IDX_SET_GRAPH_OPT_LEVEL: usize = 23;
const IDX_SET_INTRA_OP_THREADS: usize = 24;
const IDX_SET_INTER_OP_THREADS: usize = 25;
const IDX_SESSION_GET_INPUT_COUNT: usize = 30;
const IDX_SESSION_GET_OUTPUT_COUNT: usize = 31;
const IDX_SESSION_GET_INPUT_NAME: usize = 36;
const IDX_SESSION_GET_OUTPUT_NAME: usize = 37;
const IDX_CREATE_TENSOR_WITH_DATA: usize = 49;
const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51;
const IDX_GET_TENSOR_SHAPE_ELEMENT_COUNT: usize = 64;
const IDX_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
const IDX_CREATE_CPU_MEMORY_INFO: usize = 69;
const IDX_ALLOCATOR_FREE: usize = 76;
const IDX_GET_DEFAULT_ALLOCATOR: usize = 78;
const IDX_RELEASE_ENV: usize = 92;
const IDX_RELEASE_STATUS: usize = 93;
const IDX_RELEASE_MEMORY_INFO: usize = 94;
const IDX_RELEASE_SESSION: usize = 95;
const IDX_RELEASE_VALUE: usize = 96;
const IDX_RELEASE_TENSOR_INFO: usize = 99;
const IDX_RELEASE_SESSION_OPTIONS: usize = 100;

#[repr(C)]
struct OrtApiBase {
    get_api: unsafe extern "system" fn(version: u32) -> *const *const c_void,
    get_version_string: unsafe extern "system" fn() -> *const c_char,
}

type OrtGetApiBaseFn = unsafe extern "system" fn() -> *const OrtApiBase;

pub struct OrtRuntime {
    _module: HMODULE,
    api: *const *const c_void,
    env: *mut c_void,
    mem_info: *mut c_void,
    allocator: *mut c_void,
    pub version: String,
}

unsafe impl Send for OrtRuntime {}
unsafe impl Sync for OrtRuntime {}

impl OrtRuntime {
    /// Locate `onnxruntime.dll` without any network call.
    pub fn find_dll() -> Option<PathBuf> {
        let mut candidates = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            for dir in exe.ancestors().take(5) {
                candidates.push(dir.join("onnxruntime.dll"));
                candidates.push(dir.join("assets").join("runtime").join("onnxruntime.dll"));
            }
        }
        candidates.push(PathBuf::from("assets/runtime/onnxruntime.dll"));
        candidates.push(PathBuf::from("onnxruntime.dll"));
        if let Some(path_var) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&path_var) {
                candidates.push(dir.join("onnxruntime.dll"));
            }
        }
        if let Some(local_app) = std::env::var_os("LOCALAPPDATA") {
            let py_base = PathBuf::from(local_app).join("Python");
            if let Ok(entries) = std::fs::read_dir(&py_base) {
                for entry in entries.flatten() {
                    candidates.push(
                        entry
                            .path()
                            .join("Lib/site-packages/onnxruntime/capi/onnxruntime.dll"),
                    );
                }
            }
        }
        candidates.into_iter().find(|p| p.exists())
    }

    pub fn load(dll_path: &Path) -> Result<Self, String> {
        unsafe {
            let wide: Vec<u16> = dll_path
                .as_os_str()
                .to_string_lossy()
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            let module = LoadLibraryW(PCWSTR(wide.as_ptr()))
                .map_err(|e| format!("LoadLibraryW({}): {e}", dll_path.display()))?;
            let proc = GetProcAddress(module, windows::core::s!("OrtGetApiBase"))
                .ok_or_else(|| "OrtGetApiBase export not found".to_string())?;
            let get_api_base: OrtGetApiBaseFn = std::mem::transmute(proc);
            let base = get_api_base();
            if base.is_null() {
                return Err("OrtGetApiBase returned null".into());
            }
            let version = CStr::from_ptr(((*base).get_version_string)())
                .to_string_lossy()
                .into_owned();
            let api = ((*base).get_api)(ORT_API_VERSION);
            if api.is_null() {
                return Err(format!(
                    "ORT API v{ORT_API_VERSION} not supported by {version}"
                ));
            }

            let create_env: unsafe extern "system" fn(
                c_int,
                *const c_char,
                *mut *mut c_void,
            ) -> *mut c_void = fn_at(api, IDX_CREATE_ENV);
            let mut env = std::ptr::null_mut();
            let log_id = CString::new("lazy-reader").unwrap();
            check_status(
                api,
                create_env(ORT_LOGGING_ERROR, log_id.as_ptr(), &mut env),
            )?;

            let create_mem: unsafe extern "system" fn(
                c_int,
                c_int,
                *mut *mut c_void,
            ) -> *mut c_void = fn_at(api, IDX_CREATE_CPU_MEMORY_INFO);
            let mut mem_info = std::ptr::null_mut();
            check_status(
                api,
                create_mem(ORT_ARENA_ALLOCATOR, ORT_MEM_TYPE_DEFAULT, &mut mem_info),
            )?;

            let get_alloc: unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void =
                fn_at(api, IDX_GET_DEFAULT_ALLOCATOR);
            let mut allocator = std::ptr::null_mut();
            check_status(api, get_alloc(&mut allocator))?;

            Ok(Self {
                _module: module,
                api,
                env,
                mem_info,
                allocator,
                version,
            })
        }
    }

    pub fn load_session(&self, model_path: &Path) -> Result<OrtSession<'_>, String> {
        unsafe {
            let create_opts: unsafe extern "system" fn(*mut *mut c_void) -> *mut c_void =
                fn_at(self.api, IDX_CREATE_SESSION_OPTIONS);
            let mut opts = std::ptr::null_mut();
            check_status(self.api, create_opts(&mut opts))?;

            let disable_pattern: unsafe extern "system" fn(*mut c_void) -> *mut c_void =
                fn_at(self.api, IDX_DISABLE_MEM_PATTERN);
            let disable_arena: unsafe extern "system" fn(*mut c_void) -> *mut c_void =
                fn_at(self.api, IDX_DISABLE_CPU_MEM_ARENA);
            let set_intra: unsafe extern "system" fn(*mut c_void, c_int) -> *mut c_void =
                fn_at(self.api, IDX_SET_INTRA_OP_THREADS);
            let set_inter: unsafe extern "system" fn(*mut c_void, c_int) -> *mut c_void =
                fn_at(self.api, IDX_SET_INTER_OP_THREADS);
            let set_opt: unsafe extern "system" fn(*mut c_void, c_int) -> *mut c_void =
                fn_at(self.api, IDX_SET_GRAPH_OPT_LEVEL);

            // Low-RAM session options (RAM-1).
            let _ = check_status(self.api, disable_pattern(opts));
            let _ = check_status(self.api, disable_arena(opts));
            let _ = check_status(self.api, set_intra(opts, 2));
            let _ = check_status(self.api, set_inter(opts, 1));
            let _ = check_status(self.api, set_opt(opts, ORT_ENABLE_ALL));

            let wide: Vec<u16> = model_path
                .as_os_str()
                .to_string_lossy()
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            let create_sess: unsafe extern "system" fn(
                *const c_void,
                *const u16,
                *const c_void,
                *mut *mut c_void,
            ) -> *mut c_void = fn_at(self.api, IDX_CREATE_SESSION);
            let mut session = std::ptr::null_mut();
            let res = check_status(
                self.api,
                create_sess(self.env, wide.as_ptr(), opts, &mut session),
            );

            let release_opts: unsafe extern "system" fn(*mut c_void) =
                fn_at(self.api, IDX_RELEASE_SESSION_OPTIONS);
            release_opts(opts);
            res?;

            let input_names = read_io_names(
                self.api,
                session,
                self.allocator,
                IDX_SESSION_GET_INPUT_COUNT,
                IDX_SESSION_GET_INPUT_NAME,
            )?;
            let output_names = read_io_names(
                self.api,
                session,
                self.allocator,
                IDX_SESSION_GET_OUTPUT_COUNT,
                IDX_SESSION_GET_OUTPUT_NAME,
            )?;

            Ok(OrtSession {
                rt: self,
                session,
                input_names,
                output_names,
            })
        }
    }
}

impl Drop for OrtRuntime {
    fn drop(&mut self) {
        unsafe {
            if !self.mem_info.is_null() {
                let f: unsafe extern "system" fn(*mut c_void) =
                    fn_at(self.api, IDX_RELEASE_MEMORY_INFO);
                f(self.mem_info);
            }
            if !self.env.is_null() {
                let f: unsafe extern "system" fn(*mut c_void) = fn_at(self.api, IDX_RELEASE_ENV);
                f(self.env);
            }
        }
    }
}

pub struct OrtSession<'a> {
    rt: &'a OrtRuntime,
    session: *mut c_void,
    input_names: Vec<CString>,
    output_names: Vec<CString>,
}

unsafe impl Send for OrtSession<'_> {}

impl OrtSession<'_> {
    pub fn input_names(&self) -> &[CString] {
        &self.input_names
    }

    pub fn output_names(&self) -> &[CString] {
        &self.output_names
    }

    /// Run a single-input FP32 inference, writing outputs into newly returned Vecs.
    pub fn run_f32(
        &self,
        input_data: &mut [f32],
        input_shape: &[i64],
    ) -> Result<Vec<Vec<f32>>, String> {
        unsafe {
            let create_tensor: unsafe extern "system" fn(
                *const c_void,
                *mut c_void,
                usize,
                *const i64,
                usize,
                c_int,
                *mut *mut c_void,
            ) -> *mut c_void = fn_at(self.rt.api, IDX_CREATE_TENSOR_WITH_DATA);

            let mut in_val = std::ptr::null_mut();
            check_status(
                self.rt.api,
                create_tensor(
                    self.rt.mem_info,
                    input_data.as_mut_ptr().cast(),
                    std::mem::size_of_val(input_data),
                    input_shape.as_ptr(),
                    input_shape.len(),
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    &mut in_val,
                ),
            )?;

            let in_name_ptrs: Vec<*const c_char> =
                self.input_names.iter().map(|s| s.as_ptr()).collect();
            let out_name_ptrs: Vec<*const c_char> =
                self.output_names.iter().map(|s| s.as_ptr()).collect();
            let in_vals = [in_val as *const c_void];
            let mut out_vals = vec![std::ptr::null_mut(); self.output_names.len()];

            let run_fn: unsafe extern "system" fn(
                *mut c_void,
                *const c_void,
                *const *const c_char,
                *const *const c_void,
                usize,
                *const *const c_char,
                usize,
                *mut *mut c_void,
            ) -> *mut c_void = fn_at(self.rt.api, IDX_RUN);

            let status = run_fn(
                self.session,
                std::ptr::null(),
                in_name_ptrs.as_ptr(),
                in_vals.as_ptr(),
                1,
                out_name_ptrs.as_ptr(),
                out_name_ptrs.len(),
                out_vals.as_mut_ptr(),
            );

            let release_val: unsafe extern "system" fn(*mut c_void) =
                fn_at(self.rt.api, IDX_RELEASE_VALUE);
            release_val(in_val);
            check_status(self.rt.api, status)?;

            let get_info: unsafe extern "system" fn(
                *const c_void,
                *mut *mut c_void,
            ) -> *mut c_void = fn_at(self.rt.api, IDX_GET_TENSOR_TYPE_AND_SHAPE);
            let get_count: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
                fn_at(self.rt.api, IDX_GET_TENSOR_SHAPE_ELEMENT_COUNT);
            let release_info: unsafe extern "system" fn(*mut c_void) =
                fn_at(self.rt.api, IDX_RELEASE_TENSOR_INFO);
            let get_data: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void =
                fn_at(self.rt.api, IDX_GET_TENSOR_MUTABLE_DATA);

            let mut results = Vec::with_capacity(out_vals.len());
            for ov in out_vals {
                let mut info = std::ptr::null_mut();
                let s1 = check_status(self.rt.api, get_info(ov, &mut info));
                let mut elem_count = 0usize;
                let s2 = if s1.is_ok() {
                    check_status(self.rt.api, get_count(info, &mut elem_count))
                } else {
                    s1
                };
                if !info.is_null() {
                    release_info(info);
                }
                let mut data_ptr = std::ptr::null_mut();
                let s3 = if s2.is_ok() {
                    check_status(self.rt.api, get_data(ov, &mut data_ptr))
                } else {
                    s2
                };
                if s3.is_ok() && !data_ptr.is_null() {
                    let slice = std::slice::from_raw_parts(data_ptr as *const f32, elem_count);
                    results.push(slice.to_vec());
                    release_val(ov);
                } else {
                    release_val(ov);
                    return Err(s3.unwrap_err());
                }
            }

            Ok(results)
        }
    }
}

impl Drop for OrtSession<'_> {
    fn drop(&mut self) {
        unsafe {
            if !self.session.is_null() {
                let f: unsafe extern "system" fn(*mut c_void) =
                    fn_at(self.rt.api, IDX_RELEASE_SESSION);
                f(self.session);
            }
        }
    }
}

unsafe fn fn_at<T: Copy>(api: *const *const c_void, index: usize) -> T {
    unsafe {
        let ptr = *api.add(index);
        std::mem::transmute_copy(&ptr)
    }
}

unsafe fn check_status(api: *const *const c_void, status: *mut c_void) -> Result<(), String> {
    if status.is_null() {
        return Ok(());
    }
    unsafe {
        let get_msg: unsafe extern "system" fn(*const c_void) -> *const c_char =
            fn_at(api, IDX_GET_ERROR_MESSAGE);
        let msg = CStr::from_ptr(get_msg(status))
            .to_string_lossy()
            .into_owned();
        let release: unsafe extern "system" fn(*mut c_void) = fn_at(api, IDX_RELEASE_STATUS);
        release(status);
        Err(msg)
    }
}

unsafe fn read_io_names(
    api: *const *const c_void,
    session: *mut c_void,
    allocator: *mut c_void,
    idx_count: usize,
    idx_name: usize,
) -> Result<Vec<CString>, String> {
    unsafe {
        let get_count: unsafe extern "system" fn(*const c_void, *mut usize) -> *mut c_void =
            fn_at(api, idx_count);
        let get_name: unsafe extern "system" fn(
            *const c_void,
            usize,
            *mut c_void,
            *mut *mut c_char,
        ) -> *mut c_void = fn_at(api, idx_name);
        let free: unsafe extern "system" fn(*mut c_void, *mut c_void) -> *mut c_void =
            fn_at(api, IDX_ALLOCATOR_FREE);

        let mut count = 0usize;
        check_status(api, get_count(session, &mut count))?;
        let mut names = Vec::with_capacity(count);
        for i in 0..count {
            let mut ptr = std::ptr::null_mut();
            check_status(api, get_name(session, i, allocator, &mut ptr))?;
            let cstr = CStr::from_ptr(ptr).to_owned();
            let _ = check_status(api, free(allocator, ptr.cast()));
            names.push(cstr);
        }
        Ok(names)
    }
}
