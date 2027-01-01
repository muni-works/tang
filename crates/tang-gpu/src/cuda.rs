//! CUDA device for tensor-IR programs (feature `cuda`).
//!
//! The driver (`libcuda`) and nvrtc are loaded at run time by cudarc, so
//! a build with this feature runs on machines without NVIDIA hardware:
//! [`CudaDevice::new`] returns `None` there and
//! [`Runtime::select`](crate::program::Runtime::select) falls back to wgpu.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

/// The cudarc version this backend is built on, for callers that need
/// the driver directly.
pub use cudarc;
use cudarc::driver::{CudaContext, CudaFunction, CudaStream};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

/// One CUDA context and its stream, plus compiled kernels keyed by source
/// (a program lowered twice for tuning compiles each kernel once).
pub struct CudaDevice {
    pub ctx: Arc<CudaContext>,
    /// Every launch, copy and readback goes on this stream, in order.
    pub stream: Arc<CudaStream>,
    /// Device name, e.g. `"NVIDIA GeForce RTX 3090 (CUDA sm_86)"`.
    pub name: String,
    /// nvrtc target, e.g. `"sm_86"`, from the device's compute capability.
    pub arch: &'static str,
    functions: RefCell<HashMap<String, CudaFunction>>,
}

/// FNV-1a, for cache file names stable across processes and builds.
fn fnv64(parts: &[&str]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for p in parts {
        for b in p.bytes().chain([0xff]) {
            h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// The on-disk PTX cache: `$TANG_PTX_CACHE`, else
/// `$XDG_CACHE_HOME/tang/ptx` or `~/.cache/tang/ptx`; `None` (no disk
/// cache) when `TANG_PTX_CACHE` is empty or there is no home.
pub fn ptx_cache_dir() -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    match std::env::var_os("TANG_PTX_CACHE") {
        Some(d) if d.is_empty() => None,
        Some(d) => Some(PathBuf::from(d)),
        None => std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
            .map(|c| c.join("tang/ptx")),
    }
}

/// `<cache>/<hash>.ptx` for `source` on `arch`, with the source beside it
/// (`.cu`) to rule out hash collisions.
fn ptx_paths(source: &str, arch: &str) -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    let (major, minor) = nvrtc_version();
    let v = format!("{major}.{minor}");
    let stem = format!("{:016x}", fnv64(&[source, arch, &v]));
    let dir = ptx_cache_dir()?;
    Some((
        dir.join(format!("{stem}.ptx")),
        dir.join(format!("{stem}.cu")),
    ))
}

fn nvrtc_version() -> (i32, i32) {
    let (mut major, mut minor) = (0, 0);
    unsafe { cudarc::nvrtc::sys::nvrtcVersion(&mut major, &mut minor) };
    (major, minor)
}

/// Whether [`ptx`] would compile `source` (it is not on disk).
pub fn ptx_cached(source: &str, arch: &str) -> bool {
    ptx_paths(source, arch).is_some_and(|(ptx, cu)| {
        ptx.exists() && std::fs::read_to_string(cu).is_ok_and(|s| s == source)
    })
}

/// nvrtc every distinct source in `sources` not yet in the on-disk PTX
/// cache, on all cores. Needs no device (so it can run outside a GPU
/// lock); [`CudaDevice::function`] then only loads.
pub fn precompile<'a>(sources: impl IntoIterator<Item = &'a str>, arch: &'static str) {
    let mut todo: Vec<&str> = sources.into_iter().collect();
    todo.sort();
    todo.dedup();
    todo.retain(|s| !ptx_cached(s, arch));
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.min(todo.len()) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(src) = todo.get(i) else { break };
                ptx(src, arch);
            });
        }
    });
}

/// PTX for `source` on `arch` (e.g. `"sm_86"`): from the on-disk cache
/// ([`ptx_cache_dir`]), else nvrtc, written back. Needs no device, so a
/// caller can fill the cache from many threads up front.
pub fn ptx(source: &str, arch: &'static str) -> String {
    let paths = ptx_paths(source, arch);
    if let Some((ptx, cu)) = &paths {
        if std::fs::read_to_string(cu).is_ok_and(|s| s == source) {
            if let Ok(p) = std::fs::read_to_string(ptx) {
                return p;
            }
        }
    }
    let include = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into());
    let opts = CompileOptions {
        arch: Some(arch),
        include_paths: vec![format!("{include}/include")],
        ..Default::default()
    };
    let out = compile_ptx_with_opts(source, opts)
        .unwrap_or_else(|e| panic!("nvrtc: {e:?}\n{source}"))
        .to_src();
    if let Some((ptx, cu)) = paths {
        // write-then-rename so concurrent writers never expose a torn file
        let tmp = |p: &std::path::Path| {
            p.with_extension(format!(
                "tmp{}.{:?}",
                std::process::id(),
                std::thread::current().id()
            ))
        };
        let put = |p: &std::path::Path, data: &str| -> std::io::Result<()> {
            let t = tmp(p);
            std::fs::write(&t, data)?;
            std::fs::rename(&t, p)
        };
        let _ = std::fs::create_dir_all(ptx.parent().unwrap())
            .and_then(|_| put(&ptx, &out))
            .and_then(|_| put(&cu, source));
    }
    out
}

/// `#define TANG_SMEM n` in a kernel's source: its dynamic shared memory
/// in bytes (0 when absent).
pub fn dynamic_smem(src: &str) -> u32 {
    src.lines()
        .find_map(|l| l.strip_prefix("#define TANG_SMEM "))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0)
}

impl CudaDevice {
    /// Device `ordinal`, or `None` when there is no driver or no device.
    /// Never panics: cudarc panics when `libcuda` is missing, and that is
    /// caught here.
    pub fn new(ordinal: usize) -> Option<Self> {
        let ctx = std::panic::catch_unwind(|| CudaContext::new(ordinal).ok())
            .ok()
            .flatten()?;
        let stream = ctx.default_stream();
        Self::from_stream(ctx, stream)
    }

    /// Borrow an existing cudarc context and stream (e.g. phyz-gpu's or
    /// the host application's) so tang programs run on the same context,
    /// in order with the caller's work on `stream`, and can read and write
    /// the caller's `CudaSlice`s without copies. `stream` must belong to
    /// `ctx`. `None` if the device attributes cannot be queried.
    ///
    /// For [`Program::capture`](crate::program::Program::capture) the
    /// stream must not be the legacy default stream and the context must
    /// have event tracking disabled (see [`Self::capturable`]); that is
    /// the caller's choice, since it affects their allocations too.
    pub fn from_stream(ctx: Arc<CudaContext>, stream: Arc<CudaStream>) -> Option<Self> {
        use cudarc::driver::sys::CUdevice_attribute as A;
        let major = ctx
            .attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .ok()?;
        let minor = ctx
            .attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .ok()?;
        // Hopper builds for sm_90a: wgmma and setmaxnreg are arch-specific
        let suffix = if major == 9 { "a" } else { "" };
        let arch: &'static str = Box::leak(format!("sm_{major}{minor}{suffix}").into_boxed_str());
        let name = format!("{} (CUDA {arch})", ctx.name().ok()?);
        Some(Self {
            ctx,
            stream,
            name,
            arch,
            functions: RefCell::new(HashMap::new()),
        })
    }

    /// [`Self::from_stream`] on `ctx`'s default stream.
    pub fn from_context(ctx: Arc<CudaContext>) -> Option<Self> {
        let stream = ctx.default_stream();
        Self::from_stream(ctx, stream)
    }

    /// Device `ordinal` set up for CUDA Graph capture
    /// ([`Program::capture`](crate::program::Program::capture)): work goes
    /// on a stream of its own (the legacy default stream cannot be
    /// captured) and cudarc's cross-stream event tracking is off (its
    /// events would break capture; everything here is on one stream, so
    /// there is nothing to order).
    pub fn new_capturable(ordinal: usize) -> Option<Self> {
        let mut d = Self::new(ordinal)?;
        // SAFETY: every allocation of this device is used only on `stream`
        unsafe { d.ctx.disable_event_tracking() };
        d.stream = d.ctx.new_stream().ok()?;
        Some(d)
    }

    /// Whether [`Program::capture`](crate::program::Program::capture)
    /// can capture on this device's stream.
    pub fn capturable(&self) -> bool {
        !self.stream.cu_stream().is_null() && !self.ctx.is_event_tracking()
    }

    /// nvrtc can be loaded too (a driver without the toolkit cannot
    /// compile programs).
    pub fn has_nvrtc() -> bool {
        std::panic::catch_unwind(|| {
            let (mut major, mut minor) = (0, 0);
            let r = unsafe { cudarc::nvrtc::sys::nvrtcVersion(&mut major, &mut minor) };
            r == cudarc::nvrtc::sys::nvrtcResult::NVRTC_SUCCESS
        })
        .unwrap_or(false)
    }

    /// The program entry point of `source`, compiled with nvrtc (cached).
    /// Kernels that want more than 48 KB of dynamic shared memory (their
    /// `TANG_SMEM`) get the attribute set.
    pub fn function(&self, source: &str) -> CudaFunction {
        if let Some(f) = self.functions.borrow().get(source) {
            return f.clone();
        }
        let ptx = cudarc::nvrtc::Ptx::from_src(ptx(source, self.arch));
        let module = self.ctx.load_module(ptx).expect("load module");
        let f = module
            .load_function(tang_compile::tensor::cuda::CUDA_ENTRY)
            .expect("entry");
        let smem = dynamic_smem(source);
        if smem > 48 * 1024 {
            f.set_attribute(
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem as i32,
            )
            .expect("smem attribute");
        }
        self.functions
            .borrow_mut()
            .insert(source.to_string(), f.clone());
        f
    }

    /// Wait for everything queued on the stream.
    pub fn sync(&self) {
        self.stream.synchronize().expect("cuda sync");
    }
}

thread_local! {
    /// One cuBLAS handle per context and the workspace it computes in,
    /// made at the first `sgemm`.
    static BLAS: RefCell<HashMap<usize, (cudarc::cublas::sys::cublasHandle_t, cudarc::driver::CudaSlice<u8>)>> =
        RefCell::new(HashMap::new());
}

/// Bytes of the workspace every cuBLAS call of a context computes in (the
/// size cuBLAS documents for its own pool on its largest architectures).
const BLAS_WORKSPACE: usize = 32 << 20;

/// A kernel whose source is a `// cublas-gemm:` call
/// (`tang_compile`'s `gemm_patch`): `[n, m, k, opY, opX, readY, readX,
/// ldY, ldX]`, or `None` for an ordinary kernel.
pub(crate) fn gemm_call(source: &str) -> Option<[usize; 9]> {
    let line = source.strip_prefix("// cublas-gemm: ")?.lines().next()?;
    let v: Vec<usize> = line.split(' ').map(|x| x.parse().expect("cublas-gemm header")).collect();
    Some(v.try_into().expect("cublas-gemm header: nine numbers"))
}

/// A kernel whose source is a `// cublas-gemm-batched:` call
/// (`tang_compile`'s `gemm_batched_call`): `[rows, cols, k, opA, opB,
/// readA, readB, ldA, ldB, ldO, nb]` and the element offsets `a b o` of
/// every batch entry.
pub(crate) fn gemm_batched_call(source: &str) -> Option<([usize; 11], Vec<usize>)> {
    let mut lines = source.strip_prefix("// cublas-gemm-batched: ")?.lines();
    let nums = |l: &str| -> Vec<usize> {
        l.split(' ').filter(|x| !x.is_empty()).map(|x| x.parse().expect("cublas-gemm-batched header")).collect()
    };
    let call: [usize; 11] = nums(lines.next()?).try_into().expect("cublas-gemm-batched header: eleven numbers");
    let offs = nums(lines.next()?.strip_prefix("// offs:").expect("cublas-gemm-batched offsets"));
    assert_eq!(offs.len(), 3 * call[10], "cublas-gemm-batched offsets");
    Some((call, offs))
}

thread_local! {
    /// Device pointer tables of the batched products, per (call, buffers).
    #[allow(clippy::type_complexity)]
    static TABLES: RefCell<HashMap<(usize, usize, u64, u64, u64), [cudarc::driver::CudaSlice<u64>; 3]>> =
        RefCell::new(HashMap::new());
}

/// Column-major `O_e(rows×cols) = op(A_e)·op(B_e)` for every batch entry
/// `e` on `stream`, one `sgemmBatched` call.
///
/// # Safety
/// The pointers are live device buffers of at least the sizes the call implies.
pub(crate) unsafe fn sgemm_batched(
    stream: &std::sync::Arc<CudaStream>,
    source: &str,
    call: [usize; 11],
    offs: &[usize],
    a: cudarc::driver::sys::CUdeviceptr,
    b: cudarc::driver::sys::CUdeviceptr,
    out: cudarc::driver::sys::CUdeviceptr,
) {
    use cudarc::cublas::{result, sys};
    use cudarc::driver::DevicePtr;
    let [rows, cols, k, op_a, op_b, _, _, ld_a, ld_b, ld_o, nb] = call;
    let handle = blas_on(stream);
    let op = |t: usize| match t {
        0 => sys::cublasOperation_t::CUBLAS_OP_N,
        _ => sys::cublasOperation_t::CUBLAS_OP_T,
    };
    let (one, zero) = (1.0f32, 0.0f32);
    let key = (source.as_ptr() as usize, source.len(), a, b, out);
    batched_tables(stream, source, nb, offs, a, b, out);
    TABLES.with(|t| {
        let t = t.borrow();
        let tables = &t[&key];
        let (pa, _ga) = tables[0].device_ptr(stream);
        let (pb, _gb) = tables[1].device_ptr(stream);
        let (po, _go) = tables[2].device_ptr(stream);
        let status = sys::cublasSgemmBatched(
            handle,
            op(op_a),
            op(op_b),
            rows as i32,
            cols as i32,
            k as i32,
            &one,
            pa as *const *const f32,
            ld_a as i32,
            pb as *const *const f32,
            ld_b as i32,
            &zero,
            po as *const *mut f32,
            ld_o as i32,
            nb as i32,
        );
        assert_eq!(status, sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS, "cublas sgemmBatched");
    });
}

/// The pointer tables of a batched product over these buffers, made once.
fn batched_tables(
    stream: &std::sync::Arc<CudaStream>,
    source: &str,
    nb: usize,
    offs: &[usize],
    a: cudarc::driver::sys::CUdeviceptr,
    b: cudarc::driver::sys::CUdeviceptr,
    out: cudarc::driver::sys::CUdeviceptr,
) {
    let key = (source.as_ptr() as usize, source.len(), a, b, out);
    TABLES.with(|t| {
        t.borrow_mut().entry(key).or_insert_with(|| {
            let table = |base: u64, which: usize| {
                let ptrs: Vec<u64> = (0..nb).map(|e| base + 4 * offs[3 * e + which] as u64).collect();
                stream.clone_htod(&ptrs).expect("pointer table")
            };
            [table(a, 0), table(b, 1), table(out, 2)]
        });
    });
}

/// What a cuBLAS kernel needs before it can run inside a stream capture:
/// the handle, and for a batched product its pointer tables (an upload
/// recorded in a graph would replay from freed host memory).
pub(crate) fn blas_prepare(
    stream: &std::sync::Arc<CudaStream>,
    source: &str,
    ptrs: &dyn Fn(usize) -> cudarc::driver::sys::CUdeviceptr,
    out: cudarc::driver::sys::CUdeviceptr,
) {
    if gemm_call(source).is_some() {
        blas_handle(stream);
    }
    if let Some((call, offs)) = gemm_batched_call(source) {
        blas_handle(stream);
        batched_tables(stream, source, call[10], &offs, ptrs(call[5]), ptrs(call[6]), out);
    }
}

/// The context's cuBLAS handle and its workspace, made at the first product.
fn blas_handle(stream: &std::sync::Arc<CudaStream>) -> (cudarc::cublas::sys::cublasHandle_t, u64) {
    use cudarc::cublas::{result, sys};
    use cudarc::driver::DevicePtr;
    let key = std::sync::Arc::as_ptr(stream.context()) as usize;
    BLAS.with(|b| {
        let mut b = b.borrow_mut();
        let (h, ws) = b.entry(key).or_insert_with(|| {
            let h = result::create_handle().expect("TANG_CUBLAS=1 needs libcublas");
            if std::env::var("TANG_CUBLAS_TF32").ok().as_deref() == Some("1") {
                // SAFETY: a live handle
                unsafe { sys::cublasSetMathMode(h, sys::cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH) };
            }
            (h, stream.alloc_zeros::<u8>(BLAS_WORKSPACE).expect("cublas workspace"))
        });
        let (p, _guard) = ws.device_ptr(stream);
        assert_eq!(p % 256, 0, "cublas workspace alignment");
        (*h, p)
    })
}

/// The context's handle set to run on `stream` in the context's own
/// workspace. `cublasSetStream` puts a handle back on cuBLAS's default
/// workspace pool, so the workspace is set again after it, every call.
/// Without one, a call recorded in a stream capture takes its scratch
/// memory from that pool at record time; replays of calls recorded on
/// different streams then run at once in the same memory (seen as
/// CUDA_ERROR_ILLEGAL_ADDRESS, Xid 31, some hundreds of steps in). A
/// workspace of the caller's is what cuBLAS documents for captures; it is
/// one buffer, so calls that may run at once must not share it: a capture
/// records every cuBLAS kernel on one stream (`Program::launch_dag`).
fn blas_on(stream: &std::sync::Arc<CudaStream>) -> cudarc::cublas::sys::cublasHandle_t {
    use cudarc::cublas::{result, sys};
    let (handle, workspace) = blas_handle(stream);
    // SAFETY: a live handle, a live stream and a live device buffer of that size
    let status = unsafe {
        result::set_stream(handle, stream.cu_stream() as _).expect("cublas stream");
        sys::cublasSetWorkspace_v2(handle, workspace as *mut core::ffi::c_void, BLAS_WORKSPACE)
    };
    assert_eq!(status, sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS, "cublas workspace");
    handle
}

/// Column-major `O(n×m) = op(Y)·op(X)` on `stream` (f32; with
/// `TANG_CUBLAS_TF32=1` the products run on tensor cores with 10-bit
/// mantissas).
///
/// # Safety
/// The pointers are live device buffers of at least the sizes the call implies.
pub(crate) unsafe fn sgemm(
    stream: &std::sync::Arc<CudaStream>,
    call: [usize; 9],
    y: cudarc::driver::sys::CUdeviceptr,
    x: cudarc::driver::sys::CUdeviceptr,
    out: cudarc::driver::sys::CUdeviceptr,
) {
    use cudarc::cublas::{result, sys};
    let [n, m, k, op_y, op_x, _, _, ld_y, ld_x] = call;
    let handle = blas_on(stream);
    let op = |t: usize| match t {
        0 => sys::cublasOperation_t::CUBLAS_OP_N,
        _ => sys::cublasOperation_t::CUBLAS_OP_T,
    };
    let (one, zero) = (1.0f32, 0.0f32);
    result::sgemm(
        handle,
        op(op_y),
        op(op_x),
        n as i32,
        m as i32,
        k as i32,
        &one,
        y as *const f32,
        ld_y as i32,
        x as *const f32,
        ld_x as i32,
        &zero,
        out as *mut f32,
        n as i32,
    )
    .expect("cublas sgemm");
}
