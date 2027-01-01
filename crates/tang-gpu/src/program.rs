//! One runner for tensor-IR programs on every backend.
//!
//! A [`TensorGraph`] lowers to a [`WgslProgram`] (kernels + buffer specs)
//! for wgpu (`to_wgsl`, or MSL passthrough) or for CUDA (`to_cuda`: mma
//! tensor-core tiles plus transpiled WGSL). [`Runtime`] picks the backend
//! once — CUDA when the `cuda` feature is on and an NVIDIA device with
//! nvrtc is present, wgpu otherwise — and [`Program`] owns the buffers of
//! one lowered program on that backend.
//!
//! # Interop
//!
//! A program lives entirely on its runtime's backend: every buffer it
//! reads or writes is allocated there. Programs on the same runtime hand
//! tensors to each other with device-side copies ([`Program::copy`]);
//! crossing backends (or reaching the CPU) is an explicit host round trip
//! ([`Program::read`] / [`Program::write`]). On wgpu, [`Program::wgpu_buffer`]
//! exposes the buffers to tang-gpu's hand kernels exactly as before; on
//! CUDA the hand kernels (`llm.rs`, `nn.rs`, …) do not run, so a code path
//! that wants CUDA must be expressed as IR programs end to end — the
//! derived training step and Adam are (`tang-bench/examples/train_loop.rs`).
//! There is no zero-copy Vulkan/CUDA sharing.
//!
//! # Memory plans
//!
//! By default every materialized tensor gets its own allocation. A
//! [`BufferPlan`] maps the program's buffers onto fewer slots (tensors
//! with disjoint lifetimes sharing one allocation); [`Program::with_plan`]
//! allocates the slots instead and runs the kernels in the plan's order.
//! `TensorGraph::plan_memory`'s [`MemoryPlan`] converts directly
//! ([`BufferPlan::from_memory_plan`], [`Program::planned`]). On CUDA a
//! plan may update in place (an output sharing its input's slot); wgpu
//! cannot bind one buffer read-only and read-write in the same dispatch,
//! so there such plans are refused.
//!
//! # CUDA graphs
//!
//! On a runtime from [`Runtime::cuda_capturable`] (its own stream,
//! cudarc's event tracking off), [`Program::capture`] records one run as
//! a CUDA graph; later [`Program::run`]s replay it.

use std::cell::{RefCell, RefMut};

use tang_compile::tensor::memplan::MemoryPlan;
#[cfg(any(feature = "cuda", feature = "opencl"))]
use tang_compile::tensor::precision::{bf16_bits, bf16_from_bits};
use tang_compile::tensor::precision::{f16_bits, f16_from_bits};
use tang_compile::tensor::wgsl::WgslProgram;
use tang_compile::tensor::{Format, TensorGraph, TensorId};

use crate::{GpuBuffer, GpuDevice, GpuError, KernelCache};

#[cfg(feature = "cuda")]
use crate::cuda::CudaDevice;
#[cfg(feature = "opencl")]
use crate::opencl::{ClDevice, ClKernels, ClMem};

/// Which backend a [`Runtime`] runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Wgpu,
    Cuda,
    OpenCl,
}

/// A device plus what running programs on it needs.
pub enum Runtime {
    Wgpu {
        device: GpuDevice,
        cache: RefCell<KernelCache>,
    },
    #[cfg(feature = "cuda")]
    Cuda(CudaDevice),
    /// OpenCL (feature `opencl`): `src/opencl.rs`.
    #[cfg(feature = "opencl")]
    OpenCl(ClDevice),
}

impl Runtime {
    /// CUDA when compiled with `cuda` and an NVIDIA device with nvrtc is
    /// present, else wgpu. `TANG_BACKEND=wgpu` or `=cuda` forces one.
    pub fn select() -> Result<Self, GpuError> {
        let want = std::env::var("TANG_BACKEND").ok();
        #[cfg(feature = "opencl")]
        if want.as_deref() == Some("opencl") {
            return Self::opencl().ok_or(GpuError::NoAdapter);
        }
        if want.as_deref() != Some("wgpu") {
            #[cfg(feature = "cuda")]
            if let Some(rt) = Self::cuda() {
                return Ok(rt);
            }
            if want.as_deref() == Some("cuda") {
                return Err(GpuError::NoAdapter);
            }
        }
        Self::wgpu()
    }

    pub fn wgpu() -> Result<Self, GpuError> {
        Ok(Self::from_wgpu(GpuDevice::new_sync()?))
    }

    /// Wrap an existing wgpu device (its own kernel cache).
    pub fn from_wgpu(device: GpuDevice) -> Self {
        Self::Wgpu {
            device,
            cache: RefCell::new(KernelCache::new()),
        }
    }

    /// CUDA device 0, if a driver, a device and nvrtc are all present.
    #[cfg(feature = "cuda")]
    pub fn cuda() -> Option<Self> {
        if !CudaDevice::has_nvrtc() {
            return None;
        }
        CudaDevice::new(0).map(Self::Cuda)
    }

    /// CUDA device `ordinal` (one rank of a multi-GPU program).
    #[cfg(feature = "cuda")]
    pub fn cuda_on(ordinal: usize) -> Option<Self> {
        if !CudaDevice::has_nvrtc() {
            return None;
        }
        CudaDevice::new(ordinal).map(Self::Cuda)
    }

    /// The CUDA stream every launch and copy of this runtime goes on.
    #[cfg(feature = "cuda")]
    pub fn cu_stream(&self) -> cudarc::driver::sys::CUstream {
        match self {
            Self::Cuda(d) => d.stream.cu_stream(),
            _ => panic!("cu_stream: not CUDA"),
        }
    }

    /// CUDA device 0 set up for [`Program::capture`]
    /// ([`CudaDevice::new_capturable`]).
    #[cfg(feature = "cuda")]
    pub fn cuda_capturable() -> Option<Self> {
        if !CudaDevice::has_nvrtc() {
            return None;
        }
        CudaDevice::new_capturable(0).map(Self::Cuda)
    }

    /// A runtime on an existing cudarc context and stream, shared with the
    /// caller ([`CudaDevice::from_stream`]). `None` without nvrtc.
    #[cfg(feature = "cuda")]
    pub fn cuda_from_stream(
        ctx: std::sync::Arc<cudarc::driver::CudaContext>,
        stream: std::sync::Arc<cudarc::driver::CudaStream>,
    ) -> Option<Self> {
        if !CudaDevice::has_nvrtc() {
            return None;
        }
        CudaDevice::from_stream(ctx, stream).map(Self::Cuda)
    }

    /// The first OpenCL GPU, if a driver and a device are present.
    #[cfg(feature = "opencl")]
    pub fn opencl() -> Option<Self> {
        ClDevice::new().map(Self::OpenCl)
    }

    #[cfg(feature = "opencl")]
    pub fn opencl_device(&self) -> Option<&ClDevice> {
        match self {
            Self::OpenCl(d) => Some(d),
            _ => None,
        }
    }

    pub fn kind(&self) -> BackendKind {
        match self {
            Self::Wgpu { .. } => BackendKind::Wgpu,
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => BackendKind::Cuda,
            #[cfg(feature = "opencl")]
            Self::OpenCl(_) => BackendKind::OpenCl,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Wgpu { device, .. } => &device.name,
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => &d.name,
            #[cfg(feature = "opencl")]
            Self::OpenCl(d) => &d.name,
        }
    }

    /// The wgpu device and kernel cache, for hand kernels.
    pub fn wgpu_parts(&self) -> Option<(&GpuDevice, RefMut<'_, KernelCache>)> {
        match self {
            Self::Wgpu { device, cache } => Some((device, cache.borrow_mut())),
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => None,
            #[cfg(feature = "opencl")]
            Self::OpenCl(_) => None,
        }
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_device(&self) -> Option<&CudaDevice> {
        match self {
            Self::Cuda(d) => Some(d),
            _ => None,
        }
    }

    /// `g`'s program for this backend. wgpu: WGSL with the device's caps
    /// (subgroups, native f16), `fragment` nodes as Metal simdgroup-matrix
    /// kernels under MSL passthrough, or native MSL tiles for everything
    /// with `TANG_NATIVE=1`. CUDA: `to_cuda` (tensor cores on).
    pub fn lower(&self, g: &TensorGraph, outputs: &[TensorId]) -> WgslProgram {
        match self {
            Self::Wgpu { device, .. } => {
                let caps = device.wgsl_caps();
                if device.msl_passthrough && std::env::var("TANG_NATIVE").is_ok() {
                    g.to_msl_mma_caps(outputs, caps)
                } else if device.msl_passthrough {
                    // `fragment` nodes run their simdgroup-matrix kernel
                    g.to_wgsl_fragments(outputs, caps)
                } else {
                    g.to_wgsl_caps(outputs, caps)
                }
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => g.to_cuda(outputs),
            #[cfg(feature = "opencl")]
            Self::OpenCl(_) => g.to_opencl(outputs),
        }
    }

    /// Submit pending work and wait for it.
    /// `cuProfilerStart` / `cuProfilerStop`: a window for `ncu --profile-from-start off`.
    #[cfg(feature = "cuda")]
    pub fn profiler(&self, on: bool) {
        unsafe {
            if on {
                cudarc::driver::sys::cuProfilerStart();
            } else {
                cudarc::driver::sys::cuProfilerStop();
            }
        }
    }

    pub fn sync(&self) {
        match self {
            Self::Wgpu { device, cache } => {
                cache.borrow_mut().flush(device);
                device.device.poll(wgpu::PollType::Wait).ok();
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => d.sync(),
            #[cfg(feature = "opencl")]
            Self::OpenCl(d) => d.sync(),
        }
    }
}

/// Program buffers → allocations. `slot[i]` is the slot backing
/// `program.buffers[i]`; each slot is allocated once with `slot_len`
/// f32 words. Tensors sharing a slot must have disjoint live ranges and
/// graph inputs should keep slots of their own (the planner's job).
#[derive(Clone, Debug)]
pub struct BufferPlan {
    pub slot: Vec<usize>,
    pub slot_len: Vec<usize>,
    /// Kernel indices in execution order (a topological order the slot
    /// sharing is valid for).
    pub order: Vec<usize>,
}

impl BufferPlan {
    /// One slot per buffer, program order — what [`Program::new`] uses.
    pub fn identity(program: &WgslProgram) -> Self {
        Self {
            slot: (0..program.buffers.len()).collect(),
            slot_len: program.buffers.iter().map(words).collect(),
            order: (0..program.kernels.len()).collect(),
        }
    }

    /// The slots and order of a liveness plan from
    /// `TensorGraph::plan_memory`, in-place donations included.
    pub fn from_memory_plan(plan: &MemoryPlan) -> Self {
        Self {
            slot: plan.slot.clone(),
            slot_len: plan.slot_words.clone(),
            order: plan.order.clone(),
        }
    }
}

impl From<&MemoryPlan> for BufferPlan {
    fn from(plan: &MemoryPlan) -> Self {
        Self::from_memory_plan(plan)
    }
}

/// f32 words a buffer needs (f16 and bf16 pack two per word, element
/// `i` at half `i`: WGSL's packed words and CUDA's `unsigned short`
/// buffers share the layout).
///
/// Block formats (GGUF Q4K / Q5K / Q6K / Q8_0, DeepSeek Fp8B32 / Mxfp4,
/// Q8x32) are passed in and read back as their raw device words, except
/// that reading a Q8x32 buffer dequantizes it.
fn words(b: &tang_compile::tensor::wgsl::BufferSpec) -> usize {
    b.format.words(b.len).max(1)
}

/// Host length of an input: elements, or raw words for a block format.
fn host_len(b: &tang_compile::tensor::wgsl::BufferSpec) -> usize {
    if b.format.is_block() {
        words(b)
    } else {
        b.len
    }
}

fn check_plan(program: &WgslProgram, inputs: &[&[f32]], plan: &BufferPlan, shared: &[usize]) {
    assert_eq!(plan.slot.len(), program.buffers.len(), "plan size");
    let mut order = plan.order.clone();
    order.sort_unstable();
    assert!(
        order.iter().copied().eq(0..program.kernels.len()),
        "plan order is not a permutation of the kernels"
    );
    for (i, b) in program.buffers.iter().enumerate() {
        assert!(words(b) <= plan.slot_len[plan.slot[i]], "slot too small");
        if let Some(k) = b.input.filter(|k| !shared.contains(k)) {
            assert!(
                inputs[k].is_empty() || inputs[k].len() == host_len(b),
                "input {k} has wrong length"
            );
        }
    }
}

/// One input of a program bound to another program's buffer instead of
/// an allocation of its own ([`Program::with_shared`]): weights and
/// caches shared by a prefill and a decode program.
#[derive(Clone, Copy)]
pub struct Shared<'a> {
    /// Graph input of the program being built.
    pub input: usize,
    /// The program that owns the buffer, and its tensor.
    pub from: &'a Program,
    pub tensor: TensorId,
}

/// A wgpu program recorded once ([`Program::capture`]): pipelines, bind
/// groups and uniforms built, so a run is one compute pass.
struct WgpuRecording {
    passes: Vec<(wgpu::ComputePipeline, wgpu::BindGroup, u32, u32)>,
}

enum Storage {
    Wgpu(Vec<GpuBuffer>),
    #[cfg(feature = "cuda")]
    Cuda {
        /// Reference counted: programs over shared buffers hold the same
        /// slots ([`Program::with_shared`]).
        slots: Vec<std::rc::Rc<cudarc::driver::CudaSlice<f32>>>,
        functions: Vec<cudarc::driver::CudaFunction>,
        /// One captured run ([`Program::capture`]).
        graph: Option<cudarc::driver::CudaGraph>,
        /// The program as launches of kernels and persistent segments
        /// ([`Program::megakernel`]): `run` launches these instead.
        fused: Option<Vec<Item>>,
        /// Slots kept in host-pinned, device-mapped memory
        /// ([`Program::with_host`]): kernels read them zero-copy.
        host: Vec<Option<HostMapped>>,
    },
    #[cfg(feature = "opencl")]
    OpenCl {
        /// Reference counted, as on CUDA (shared buffers).
        slots: Vec<std::rc::Rc<ClMem>>,
        /// One kernel object per kernel, arguments bound at construction.
        kernels: ClKernels,
    },
}

/// A buffer in page-locked host memory mapped into the device's address
/// space (`cuMemHostAlloc(DEVICEMAP)`): kernels read it over the bus, at
/// the addresses they touch, with no device copy — a table too large for
/// device memory (DeepSeek's Engram) that a step only gathers from.
#[cfg(feature = "cuda")]
pub struct HostMapped {
    host: *mut f32,
    dev: u64,
    len: usize,
}

#[cfg(feature = "cuda")]
impl HostMapped {
    fn new(d: &CudaDevice, words: &[f32]) -> Self {
        use cudarc::driver::sys;
        d.stream.context().bind_to_thread().expect("bind context");
        let bytes = words.len().max(1) * 4;
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        let mut dev: sys::CUdeviceptr = 0;
        unsafe {
            let r = sys::cuMemHostAlloc(&mut p, bytes, sys::CU_MEMHOSTALLOC_DEVICEMAP);
            assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "cuMemHostAlloc");
            std::ptr::copy_nonoverlapping(words.as_ptr(), p as *mut f32, words.len());
            let r = sys::cuMemHostGetDevicePointer_v2(&mut dev, p, 0);
            assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "cuMemHostGetDevicePointer");
        }
        HostMapped {
            host: p as *mut f32,
            dev,
            len: words.len(),
        }
    }

    fn read(&self) -> Vec<f32> {
        unsafe { std::slice::from_raw_parts(self.host, self.len).to_vec() }
    }
}

#[cfg(feature = "cuda")]
impl Drop for HostMapped {
    fn drop(&mut self) {
        unsafe {
            cudarc::driver::sys::cuMemFreeHost(self.host as *mut std::ffi::c_void);
        }
    }
}

/// One launch of a fused program ([`Program::megakernel`]).
#[cfg(feature = "cuda")]
enum Item {
    Kernel(usize),
    Mega(MegaRun),
}

/// A run of kernels fused into one persistent kernel.
#[cfg(feature = "cuda")]
struct MegaRun {
    function: cudarc::driver::CudaFunction,
    /// Device pointer per slot.
    table: cudarc::driver::CudaSlice<u64>,
    /// Grid barrier state (two words, left zero by every launch).
    sync: cudarc::driver::CudaSlice<u32>,
    grid: u32,
    threads: u32,
    smem: u32,
}

/// A lowered program with its buffers on one backend; reusable across runs.
pub struct Program {
    pub program: WgslProgram,
    storage: Storage,
    /// `slot[i]` backs `program.buffers[i]`.
    slot: Vec<usize>,
    /// Per kernel: slots of its reads then its output.
    args: Vec<Vec<usize>>,
    /// Kernel indices in the order [`run`](Self::run) launches them.
    order: Vec<usize>,
    /// wgpu: the run recorded by [`capture`](Self::capture).
    recording: Option<WgpuRecording>,
    /// CUDA: graphs captured earlier, keyed by the slot layout they were
    /// recorded over ([`swap`](Self::swap) parks the current one here and
    /// takes back the one recorded for the new layout).
    #[cfg(feature = "cuda")]
    graph_cache: Vec<(Vec<usize>, cudarc::driver::CudaGraph)>,
    /// CUDA: page-locked staging of [`write_queued`](Self::write_queued), per slot.
    #[cfg(feature = "cuda")]
    staged: std::cell::RefCell<std::collections::HashMap<usize, Staged>>,
    /// CUDA: page-locked scratch of [`read_words_all`](Self::read_words_all).
    #[cfg(feature = "cuda")]
    scratch: std::cell::RefCell<Option<Staged>>,
}

/// Page-locked host memory an upload is queued from
/// ([`Program::write_queued`]): the copy reads it after the call returns.
#[cfg(feature = "cuda")]
struct Staged {
    host: *mut f32,
    len: usize,
    /// A copy out of it may still be queued.
    pending: bool,
}

#[cfg(feature = "cuda")]
impl Staged {
    fn new(d: &CudaDevice, len: usize) -> Self {
        use cudarc::driver::sys;
        d.stream.context().bind_to_thread().expect("bind context");
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        let r = unsafe { sys::cuMemHostAlloc(&mut p, len.max(1) * 4, 0) };
        assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "cuMemHostAlloc");
        Staged { host: p as *mut f32, len, pending: false }
    }
}

#[cfg(feature = "cuda")]
impl Drop for Staged {
    fn drop(&mut self) {
        unsafe {
            cudarc::driver::sys::cuMemFreeHost(self.host as *mut std::ffi::c_void);
        }
    }
}

/// What [`Program::tuned`] did.
#[derive(Clone, Copy, Debug, Default)]
pub struct TuneReport {
    /// Kernels with a tensor-core (native) version that kept it.
    pub native_kept: usize,
    /// Kernels with a native version at all.
    pub native_total: usize,
    /// The choices came from the tuning cache file.
    pub from_cache: bool,
}

impl Program {
    /// Lower `g` for `rt` and allocate it; `inputs` in graph input order.
    pub fn compile(rt: &Runtime, g: &TensorGraph, outputs: &[TensorId], inputs: &[&[f32]]) -> Self {
        Self::new(rt, rt.lower(g, outputs), inputs)
    }

    /// [`new`](Self::new) with graph inputs `host` kept in host-pinned,
    /// device-mapped memory instead of device memory (CUDA): the kernels
    /// read them zero-copy, so a step that gathers a few rows of a huge
    /// table moves only those rows over the bus.
    #[cfg(feature = "cuda")]
    pub fn with_host(
        rt: &Runtime,
        program: WgslProgram,
        inputs: &[&[f32]],
        host: &[usize],
    ) -> Self {
        let Runtime::Cuda(d) = rt else {
            panic!("host-mapped inputs need the CUDA runtime")
        };
        let empty: Vec<&[f32]> = inputs
            .iter()
            .enumerate()
            .map(|(k, v)| if host.contains(&k) { &[][..] } else { *v })
            .collect();
        let mut p = Self::new(rt, program, &empty);
        let mapped: Vec<(usize, HostMapped)> = p
            .program
            .buffers
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                let k = b.input.filter(|k| host.contains(k))?;
                Some((
                    p.slot[i],
                    HostMapped::new(d, &pack_words(b.format, inputs[k])),
                ))
            })
            .collect();
        let Storage::Cuda {
            slots, host: hs, ..
        } = &mut p.storage
        else {
            unreachable!()
        };
        for (s, h) in mapped {
            // the device slot shrinks to a word: nothing of it is read
            slots[s] = std::rc::Rc::new(d.stream.alloc_zeros::<f32>(1).expect("alloc"));
            hs[s] = Some(h);
        }
        p
    }

    /// Bytes held in host-mapped buffers.
    #[cfg(feature = "cuda")]
    pub fn host_bytes(&self) -> usize {
        match &self.storage {
            Storage::Cuda { host, .. } => host.iter().flatten().map(|h| h.len * 4).sum(),
            _ => 0,
        }
    }

    /// Allocate every buffer (one per tensor) and upload the inputs.
    pub fn new(rt: &Runtime, program: WgslProgram, inputs: &[&[f32]]) -> Self {
        let plan = BufferPlan::identity(&program);
        Self::with_plan(rt, program, inputs, &plan)
    }

    /// Allocate the slots of `plan` and upload the inputs; an empty input
    /// is left zeroed, to [`write`](Self::write) later (a large model
    /// streams its weights in without a second host copy).
    pub fn with_plan(
        rt: &Runtime,
        program: WgslProgram,
        inputs: &[&[f32]],
        plan: &BufferPlan,
    ) -> Self {
        Self::with_shared(rt, program, inputs, plan, &[])
    }

    /// [`with_plan`](Self::with_plan) with some inputs bound to other
    /// programs' buffers (same runtime): nothing is allocated or uploaded
    /// for them (their `inputs` entries may be empty), and writes either
    /// program makes — an in-place cache update — are seen by both. The
    /// shared tensor must have the input's length and format.
    pub fn with_shared(
        rt: &Runtime,
        program: WgslProgram,
        inputs: &[&[f32]],
        plan: &BufferPlan,
        shared: &[Shared<'_>],
    ) -> Self {
        let ks: Vec<usize> = shared.iter().map(|s| s.input).collect();
        check_plan(&program, inputs, plan, &ks);
        // slot of this program -> (program, its slot)
        let mut borrowed: Vec<Option<(&Program, usize)>> = vec![None; plan.slot_len.len()];
        for sh in shared {
            let i = program
                .buffers
                .iter()
                .position(|b| b.input == Some(sh.input))
                .expect("shared input not bound");
            let (b, theirs) = (
                &program.buffers[i],
                &sh.from.program.buffers[sh.from.buffer_index(sh.tensor)],
            );
            assert_eq!(
                (words(b), b.format),
                (words(theirs), theirs.format),
                "shared input {} differs from its buffer",
                sh.input
            );
            borrowed[plan.slot[i]] = Some((sh.from, sh.from.slot_of(sh.tensor)));
        }
        let own = |k: usize| !ks.contains(&k);
        match rt {
            Runtime::Wgpu { device, .. } => {
                Self::wgpu_with_plan(device, program, inputs, plan, &borrowed, &own)
            }
            #[cfg(feature = "cuda")]
            Runtime::Cuda(d) => {
                use std::rc::Rc;
                let mut slots: Vec<Rc<_>> = plan
                    .slot_len
                    .iter()
                    .zip(&borrowed)
                    .map(|(&n, b)| match b {
                        Some((p, s)) => match &p.storage {
                            Storage::Cuda { slots, .. } => slots[*s].clone(),
                            _ => panic!("programs on different backends"),
                        },
                        None => Rc::new(d.stream.alloc_zeros::<f32>(n).expect("alloc")),
                    })
                    .collect();
                for (i, b) in program.buffers.iter().enumerate() {
                    if let Some(k) = b.input.filter(|&k| own(k) && !inputs[k].is_empty()) {
                        let host = pack_words(b.format, inputs[k]);
                        let slot = Rc::get_mut(&mut slots[plan.slot[i]]).expect("own slot");
                        let mut view = slot.slice_mut(0..host.len());
                        d.stream.memcpy_htod(&host[..], &mut view).expect("upload");
                    }
                }
                // nvrtc the missing kernels on all cores, then load
                crate::cuda::precompile(program.kernels.iter().map(|k| k.source.as_str()), d.arch);
                let functions = program
                    .kernels
                    .iter()
                    .map(|k| d.function(&k.source))
                    .collect();
                let host = (0..plan.slot_len.len()).map(|_| None).collect();
                let storage = Storage::Cuda {
                    slots,
                    functions,
                    graph: None,
                    fused: None,
                    host,
                };
                Self::assemble(program, storage, plan)
            }
            #[cfg(feature = "opencl")]
            Runtime::OpenCl(d) => {
                use std::rc::Rc;
                let slots: Vec<Rc<ClMem>> = plan
                    .slot_len
                    .iter()
                    .zip(&borrowed)
                    .map(|(&n, b)| match b {
                        Some((p, s)) => match &p.storage {
                            Storage::OpenCl { slots, .. } => slots[*s].clone(),
                            _ => panic!("programs on different backends"),
                        },
                        None => Rc::new(d.alloc_zeros(n)),
                    })
                    .collect();
                for (i, b) in program.buffers.iter().enumerate() {
                    if let Some(k) = b.input.filter(|&k| own(k) && !inputs[k].is_empty()) {
                        d.write(&slots[plan.slot[i]], &pack_words(b.format, inputs[k]));
                    }
                }
                let kernels = d.kernels(program.kernels.iter().map(|k| k.source.as_str()));
                let storage = Storage::OpenCl { slots, kernels };
                let p = Self::assemble(program, storage, plan);
                if let Storage::OpenCl { slots, kernels } = &p.storage {
                    for (i, a) in p.args.iter().enumerate() {
                        let bufs: Vec<&ClMem> = a.iter().map(|&s| &*slots[s]).collect();
                        d.set_args(kernels, i, &bufs, p.program.kernels[i].points);
                    }
                }
                p
            }
        }
    }

    /// Lower nothing: allocate `program` with the slots and order of a
    /// [`MemoryPlan`] (in-place donations need CUDA).
    pub fn planned(
        rt: &Runtime,
        program: WgslProgram,
        inputs: &[&[f32]],
        plan: &MemoryPlan,
    ) -> Self {
        Self::with_plan(rt, program, inputs, &BufferPlan::from_memory_plan(plan))
    }

    /// [`Program::new`] on a bare wgpu device, for callers that keep
    /// their own device and [`KernelCache`] (run it with
    /// [`dispatch`](Self::dispatch)).
    pub fn on_wgpu(device: &GpuDevice, program: WgslProgram, inputs: &[&[f32]]) -> Self {
        let plan = BufferPlan::identity(&program);
        check_plan(&program, inputs, &plan, &[]);
        let borrowed = vec![None; plan.slot_len.len()];
        Self::wgpu_with_plan(device, program, inputs, &plan, &borrowed, &|_| true)
    }

    fn wgpu_with_plan(
        device: &GpuDevice,
        program: WgslProgram,
        inputs: &[&[f32]],
        plan: &BufferPlan,
        borrowed: &[Option<(&Program, usize)>],
        own: &dyn Fn(usize) -> bool,
    ) -> Self {
        let mut slots: Vec<GpuBuffer> = plan
            .slot_len
            .iter()
            .zip(borrowed)
            .map(|(&n, b)| match b {
                Some((p, s)) => match &p.storage {
                    Storage::Wgpu(slots) => GpuBuffer {
                        buffer: slots[*s].buffer.clone(),
                        len: slots[*s].len,
                    },
                    #[cfg(any(feature = "cuda", feature = "opencl"))]
                    _ => panic!("programs on different backends"),
                },
                None => GpuBuffer::uninit(device, n),
            })
            .collect();
        for (i, b) in program.buffers.iter().enumerate() {
            let Some(k) = b.input.filter(|&k| own(k) && !inputs[k].is_empty()) else {
                continue;
            };
            let s = plan.slot[i];
            // a whole-slot input is uploaded as its own buffer, as the old
            // executor did
            let fresh = match b.format {
                Format::F16 => GpuBuffer::from_u32_slice(device, &pack_f16(inputs[k])),
                Format::F32 => GpuBuffer::from_slice(device, inputs[k]),
                Format::BF16 => unreachable!("bf16 is interpreter-only"),
                Format::Q4K | Format::Q5K | Format::Q8x32 => {
                    panic!("block formats run only on the CUDA int8 lowering")
                }
                _ => unreachable!("bf16 and fp8 are not wgpu formats"),
            };
            if fresh.len() == plan.slot_len[s] {
                slots[s] = fresh;
            } else {
                write_wgpu(device, &slots[s], b.format, inputs[k]);
            }
        }
        assert!(
            program.kernels.iter().all(|k| k.writes.is_empty()),
            "multi-output kernels run on CUDA only"
        );
        let p = Self::assemble(program, Storage::Wgpu(slots), plan);
        for (i, a) in p.args.iter().enumerate() {
            let (out, reads) = a.split_last().unwrap();
            assert!(
                !reads.contains(out),
                "kernel {i} updates a slot in place: wgpu cannot bind one buffer \
                 read-only and read-write in one dispatch (plan without donations)"
            );
        }
        p
    }

    fn assemble(program: WgslProgram, storage: Storage, plan: &BufferPlan) -> Self {
        let mut p = Self {
            program,
            storage,
            slot: plan.slot.clone(),
            args: Vec::new(),
            order: plan.order.clone(),
            recording: None,
            #[cfg(feature = "cuda")]
            graph_cache: Vec::new(),
            #[cfg(feature = "cuda")]
            staged: Default::default(),
            #[cfg(feature = "cuda")]
            scratch: Default::default(),
        };
        p.args = p
            .program
            .kernels
            .iter()
            .map(|k| {
                // reads, `out`, then a multi-output kernel's further outputs
                k.reads
                    .iter()
                    .copied()
                    .chain(k.outputs())
                    .map(|t| p.slot_of(t))
                    .collect()
            })
            .collect();
        p
    }

    /// Whether `t` has a device buffer (an unused input or a folded value doesn't).
    pub fn has_buffer(&self, t: TensorId) -> bool {
        let t = self.program.storage(t);
        self.program.buffers.iter().any(|b| b.node == t)
    }

    /// Whether input `k` is bound to a buffer (an input no kernel reads isn't).
    pub fn has_input(&self, k: usize) -> bool {
        self.program.buffers.iter().any(|b| b.input == Some(k))
    }

    fn buffer_index(&self, t: TensorId) -> usize {
        let t = self.program.storage(t);
        self.program
            .buffers
            .iter()
            .position(|b| b.node == t)
            .expect("tensor has no buffer")
    }

    fn slot_of(&self, t: TensorId) -> usize {
        self.slot[self.buffer_index(t)]
    }

    /// The tensor bound to graph input `k`.
    pub fn input(&self, k: usize) -> TensorId {
        self.program
            .buffers
            .iter()
            .find(|b| b.input == Some(k))
            .expect("input not bound")
            .node
    }

    /// Format of the buffer holding `t`.
    pub fn format(&self, t: TensorId) -> Format {
        self.program.buffers[self.buffer_index(t)].format
    }

    /// The wgpu buffer holding `t`, for tang-gpu's hand kernels.
    pub fn wgpu_buffer(&self, t: TensorId) -> Option<&GpuBuffer> {
        match &self.storage {
            Storage::Wgpu(s) => Some(&s[self.slot_of(t)]),
            #[cfg(any(feature = "cuda", feature = "opencl"))]
            _ => None,
        }
    }

    /// The CUDA buffer holding `t` (packed words of [`Self::format`]; f32
    /// for the default format), so a caller sharing the context
    /// ([`Runtime::cuda_from_stream`]) can copy device-to-device into or
    /// out of the program on its stream instead of round-tripping the host.
    #[cfg(feature = "cuda")]
    pub fn cuda_slice(&self, t: TensorId) -> Option<&cudarc::driver::CudaSlice<f32>> {
        match &self.storage {
            Storage::Cuda { slots, .. } => Some(&slots[self.slot_of(t)]),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Run every kernel in plan order (one submission on wgpu,
    /// asynchronous launches on the CUDA stream, or one graph launch once
    /// [`capture`](Self::capture)d).
    pub fn run(&self, rt: &Runtime) {
        match rt {
            Runtime::Wgpu { device, cache } => match &self.recording {
                Some(rec) => {
                    let mut cache = cache.borrow_mut();
                    cache.flush(device);
                    let mut enc = device
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("tang-gpu program"),
                            timestamp_writes: None,
                        });
                        for (pipe, bind, x, y) in &rec.passes {
                            pass.set_pipeline(pipe);
                            pass.set_bind_group(0, bind, &[]);
                            pass.dispatch_workgroups(*x, *y, 1);
                        }
                    }
                    device.queue.submit(std::iter::once(enc.finish()));
                }
                None => self.dispatch(device, &mut cache.borrow_mut()),
            },
            #[cfg(feature = "cuda")]
            Runtime::Cuda(d) => {
                if let Storage::Cuda { graph: Some(g), .. } = &self.storage {
                    g.launch().expect("graph launch");
                    return;
                }
                self.launch_all(d);
            }
            #[cfg(feature = "opencl")]
            Runtime::OpenCl(d) => {
                #[cfg(feature = "otel")]
                if crate::opencl::tel::sample() {
                    return self.run_opencl_profiled(d);
                }
                for &i in &self.order {
                    self.run_opencl(d, i, false);
                }
                d.flush();
            }
        }
    }

    /// Enqueue kernel `i` (with `timed`: wait, and return its device ms).
    #[cfg(feature = "opencl")]
    fn run_opencl(&self, d: &ClDevice, i: usize, timed: bool) -> f64 {
        let Storage::OpenCl { kernels, .. } = &self.storage else {
            panic!("program and runtime are on different backends")
        };
        let k = &self.program.kernels[i];
        d.launch(
            kernels,
            i,
            k.count as usize,
            k.workgroup_size as usize,
            timed,
        )
    }

    /// [`run`](Self::run) with every kernel's event kept, then waited on
    /// and reported (telemetry's sampled runs).
    #[cfg(all(feature = "opencl", feature = "otel"))]
    fn run_opencl_profiled(&self, d: &ClDevice) {
        let Storage::OpenCl { kernels, .. } = &self.storage else {
            panic!("program and runtime are on different backends")
        };
        let start = std::time::SystemTime::now();
        let t0 = std::time::Instant::now();
        let evs: Vec<_> = self
            .order
            .iter()
            .map(|&i| {
                let k = &self.program.kernels[i];
                (
                    i,
                    d.launch_event(kernels, i, k.count as usize, k.workgroup_size as usize),
                )
            })
            .collect();
        let enqueue_ns = t0.elapsed().as_nanos() as u64;
        d.flush();
        let times: Vec<_> = evs
            .into_iter()
            .map(|(i, ev)| {
                let (q, s, e) = d.event_times(ev);
                (i, q, s, e)
            })
            .collect();
        crate::opencl::tel::run(start, enqueue_ns, &times);
    }

    #[cfg(feature = "cuda")]
    fn launch_all(&self, d: &CudaDevice) {
        if let Storage::Cuda {
            fused: Some(items), ..
        } = &self.storage
        {
            use cudarc::driver::{LaunchConfig, PushKernelArg};
            for it in items {
                match it {
                    Item::Kernel(i) => self.run_cuda(d, *i),
                    Item::Mega(m) => {
                        let cfg = LaunchConfig {
                            grid_dim: (m.grid, 1, 1),
                            block_dim: (m.threads, 1, 1),
                            shared_mem_bytes: m.smem,
                        };
                        let mut launch = d.stream.launch_builder(&m.function);
                        launch.arg(&m.table);
                        launch.arg(&m.sync);
                        unsafe { launch.launch(cfg) }.expect("megakernel launch");
                    }
                }
            }
            return;
        }
        for &i in &self.order {
            self.run_cuda(d, i);
        }
    }

    /// [`run`](Self::run) on a bare wgpu device and kernel cache: every
    /// kernel as one submission.
    pub fn dispatch(&self, device: &GpuDevice, cache: &mut KernelCache) {
        cache.begin_batch();
        for &i in &self.order {
            self.run_wgpu(device, cache, i);
        }
        // leaving the cache in batch mode would make a later
        // `to_vec_sync` (the hand path's readbacks) wait on work that was
        // never submitted
        cache.end_batch(device);
    }

    /// [`run_kernel`](Self::run_kernel) on a bare wgpu device.
    pub fn dispatch_kernel(&self, device: &GpuDevice, cache: &mut KernelCache, i: usize) {
        self.run_wgpu(device, cache, i);
    }

    /// Fuse the whole program into one persistent kernel
    /// (`tang_compile::tensor::cuda_mega`): every kernel a stage over its
    /// own grid, independent kernels sharing a phase, a grid barrier
    /// between phases (knobs: `MegaOpts`; slot sizes are filled in here),
    /// `per_sm` blocks per SM (0: as many as fit). With `max_blocks > 0`
    /// only kernels of at most that many blocks fuse, in maximal runs
    /// between the bigger ones (which keep their own launch and
    /// occupancy): a kernel boundary is then a per-edge choice, launch or
    /// grid barrier. Returns `(launches, phases, largest grid)`. Later [`run`](Self::run)s (and a
    /// [`capture`](Self::capture) after this) launch it instead of the
    /// kernels. CUDA only.
    #[cfg(feature = "cuda")]
    pub fn megakernel(
        &mut self,
        rt: &Runtime,
        opts: &tang_compile::tensor::cuda_mega::MegaOpts,
        per_sm: u32,
        max_blocks: u32,
    ) -> (usize, usize, u32) {
        use cudarc::driver::DevicePtr;
        use tang_compile::tensor::cuda_mega::{megakernel, Mega, MegaStage};
        let mut opts = opts.clone();
        if opts.threads == 0 {
            opts.threads = 256;
        }
        let threads = opts.threads;
        let Runtime::Cuda(d) = rt else {
            panic!("megakernel needs the CUDA runtime")
        };
        let Storage::Cuda { slots, .. } = &self.storage else {
            unreachable!()
        };
        opts.slot_bytes = slots.iter().map(|s| 4 * s.len()).collect();
        let stage = |i: usize| {
            let k = &self.program.kernels[i];
            MegaStage {
                source: &k.source,
                threads: k.workgroup_size,
                blocks: k.count.div_ceil(k.workgroup_size),
                count: k.points,
                args: self.args[i].clone(),
            }
        };
        // segments: maximal runs of fusible kernels (at most `max_blocks`
        // blocks, a block size dividing `threads`, no dynamic smem); a run
        // of one stays a launch
        let fusible = |i: usize| {
            let k = &self.program.kernels[i];
            let blocks = k.count.div_ceil(k.workgroup_size);
            (max_blocks == 0 || blocks <= max_blocks)
                && threads.is_multiple_of(k.workgroup_size)
                && threads / k.workgroup_size <= 15
                && crate::cuda::dynamic_smem(&k.source) == 0
                // the megakernel's stages write one buffer (the last arg)
                && k.writes.is_empty()
        };
        let mut runs: Vec<Vec<usize>> = Vec::new();
        for &i in &self.order {
            match runs.last_mut() {
                Some(r) if fusible(i) && fusible(*r.last().unwrap()) => r.push(i),
                _ => runs.push(vec![i]),
            }
        }
        let megas: Vec<Option<Mega>> = runs
            .iter()
            .map(|r| {
                (r.len() > 1)
                    .then(|| megakernel(&r.iter().map(|&i| stage(i)).collect::<Vec<_>>(), &opts))
            })
            .collect();
        if let Ok(p) = std::env::var("TANG_MEGA_DUMP") {
            if let Some(m) = megas.iter().flatten().max_by_key(|m| m.phases.len()) {
                std::fs::write(p, &m.source).ok();
            }
        }
        crate::cuda::precompile(megas.iter().flatten().map(|m| m.source.as_str()), d.arch);
        let sms = d
            .ctx
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            )
            .expect("SM count") as u32;
        let Storage::Cuda {
            slots,
            fused,
            graph,
            host,
            ..
        } = &mut self.storage
        else {
            unreachable!()
        };
        assert!(
            host.iter().all(Option::is_none),
            "megakernel over host-mapped buffers"
        );
        let mut items = Vec::new();
        let (mut phases, mut grid) = (0, 0);
        for (r, m) in runs.iter().zip(megas) {
            let Some(mega) = m else {
                items.push(Item::Kernel(r[0]));
                continue;
            };
            let function = d.function(&mega.source);
            let fit = function
                .occupancy_max_active_blocks_per_multiprocessor(threads, mega.smem as usize, None)
                .expect("occupancy");
            assert!(fit > 0, "megakernel does not fit on an SM");
            let g = sms * if per_sm == 0 { fit } else { per_sm.min(fit) };
            let ptrs: Vec<u64> = mega
                .table
                .iter()
                .map(|&s| {
                    let (p, _sync) = slots[s].device_ptr(&d.stream);
                    p
                })
                .collect();
            let table = d.stream.clone_htod(&ptrs).expect("pointer table");
            let sync = d
                .stream
                .alloc_zeros::<u32>(2 + 2 * (mega.phases.len() + 1))
                .expect("barrier state");
            phases += mega.phases.len();
            grid = grid.max(g);
            items.push(Item::Mega(MegaRun {
                function,
                table,
                sync,
                grid: g,
                threads,
                smem: mega.smem,
            }));
        }
        let launches = items.len();
        *graph = None;
        *fused = Some(items);
        self.graph_cache.clear();
        (launches, phases, grid)
    }

    /// Kernel indices in launch order.
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// With `MegaOpts::trace`: nanoseconds of each phase of the last run
    /// (block 0's view).
    #[cfg(feature = "cuda")]
    pub fn mega_trace(&self, rt: &Runtime) -> Vec<f64> {
        let (
            Runtime::Cuda(d),
            Storage::Cuda {
                fused: Some(items), ..
            },
        ) = (rt, &self.storage)
        else {
            return Vec::new();
        };
        let Some(m) = items.iter().find_map(|it| match it {
            Item::Mega(m) => Some(m),
            Item::Kernel(_) => None,
        }) else {
            return Vec::new();
        };
        let words = d.stream.clone_dtoh(&m.sync).expect("read trace");
        let t: Vec<u64> = words[2..]
            .chunks(2)
            .map(|c| c[0] as u64 | (c[1] as u64) << 32)
            .collect();
        t.windows(2)
            .map(|w| w[1].wrapping_sub(w[0]) as f64)
            .collect()
    }

    /// Record one run as a CUDA graph; later [`run`](Self::run)s replay
    /// it (same kernels, same slots — host writes between runs are seen).
    /// Needs a runtime from [`Runtime::cuda_capturable`]. On wgpu: build
    /// every kernel's pipeline, bind group and uniform once, so a run is
    /// one command buffer with one compute pass (the kernels in order).
    pub fn capture(&mut self, rt: &Runtime) {
        #[cfg(feature = "cuda")]
        if let Runtime::Cuda(d) = rt {
            use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
            assert!(
                d.capturable(),
                "capture needs Runtime::cuda_capturable (own stream, no event tracking)"
            );
            if let Storage::Cuda { slots, host, graph, .. } = &mut self.storage {
                *graph = None;
                let now = Self::cuda_layout_key(slots, host);
                self.graph_cache.retain(|(l, _)| *l != now);
            }
            // cuBLAS kernels: handle and pointer tables exist before the capture
            if let Storage::Cuda { slots, host, .. } = &self.storage {
                use cudarc::driver::DevicePtr;
                let at = |s: usize| match &host[s] {
                    Some(h) => h.dev,
                    None => slots[s].device_ptr(&d.stream).0,
                };
                for &i in &self.order {
                    let (k, args) = (&self.program.kernels[i], &self.args[i]);
                    if k.source.starts_with("// cublas-gemm") {
                        crate::cuda::blas_prepare(&d.stream, &k.source, &|r| at(args[r]), at(args[args.len() - 1]));
                    }
                }
            }
            d.sync();
            d.stream
                .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .expect("begin capture");
            // independent kernels on side streams (a DAG graph, not a
            // chain; TANG_GRAPH_DAG=0: the chain); TANG_GRAPH_STREAMS of them (default 2: 4 and 8 measured slower on an H200)
            let dag = !std::env::var("TANG_GRAPH_DAG").is_ok_and(|v| v == "0");
            let fused = matches!(&self.storage, Storage::Cuda { fused: Some(_), .. });
            if dag && !fused {
                let n = std::env::var("TANG_GRAPH_STREAMS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(2usize)
                    .max(1);
                self.launch_dag(d, n);
            } else {
                self.launch_all(d);
            }
            let g = d
                .stream
                .end_capture(
                    CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
                )
                .expect("end capture");
            if let Storage::Cuda { graph, .. } = &mut self.storage {
                *graph = g;
            }
            return;
        }
        #[allow(irrefutable_let_patterns)]
        if let Runtime::Wgpu { device, cache } = rt {
            self.recording = None;
            let Storage::Wgpu(slots) = &self.storage else {
                panic!("program and runtime are on different backends")
            };
            let mut cache = cache.borrow_mut();
            let passes = self
                .order
                .iter()
                .map(|&i| {
                    let k = &self.program.kernels[i];
                    let bufs: Vec<&GpuBuffer> = self.args[i].iter().map(|&s| &slots[s]).collect();
                    let (pipe, layout) = cache.pipeline(
                        device,
                        &k.source,
                        bufs.len(),
                        &[bufs.len() - 1],
                        k.workgroup_size,
                    );
                    let bind = cache.bind(device, &layout, &bufs, &[k.points, 0, 0, 0]);
                    let groups = k.count.div_ceil(k.workgroup_size);
                    (pipe, bind, groups.min(65535), groups.div_ceil(65535))
                })
                .collect();
            self.recording = Some(WgpuRecording { passes });
        }
    }

    /// A captured graph is current (CUDA): [`run`](Self::run) replays it.
    pub fn has_graph(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Storage::Cuda { graph, .. } = &self.storage {
            return graph.is_some();
        }
        false
    }

    /// Run kernel `i` only (its inputs must already be computed).
    pub fn run_kernel(&self, rt: &Runtime, i: usize) {
        match rt {
            Runtime::Wgpu { device, cache } => self.run_wgpu(device, &mut cache.borrow_mut(), i),
            #[cfg(feature = "cuda")]
            Runtime::Cuda(d) => self.run_cuda(d, i),
            #[cfg(feature = "opencl")]
            Runtime::OpenCl(d) => {
                self.run_opencl(d, i, false);
            }
        }
    }

    fn run_wgpu(&self, device: &GpuDevice, cache: &mut KernelCache, i: usize) {
        #[allow(irrefutable_let_patterns)]
        let Storage::Wgpu(slots) = &self.storage
        else {
            panic!("program and runtime are on different backends")
        };
        let k = &self.program.kernels[i];
        let bufs: Vec<&GpuBuffer> = self.args[i].iter().map(|&s| &slots[s]).collect();
        cache.dispatch_buffers(
            device,
            &k.source,
            &bufs,
            &[bufs.len() - 1],
            &[k.points, 0, 0, 0],
            k.count,
            k.workgroup_size,
        );
    }

    #[cfg(feature = "cuda")]
    fn run_cuda(&self, d: &CudaDevice, i: usize) {
        self.run_cuda_on(&d.stream, i)
    }

    /// Kernel dependencies in launch order, from slot hazards: the last
    /// writer of every slot it reads (RAW), and of every slot it writes
    /// (WAW), and every reader of those since (WAR). Also serializes
    /// launches of the same compiled module when that module carries
    /// `__device__` split-K scratchpad globals (`tang_partial`/`tang_part`),
    /// which would otherwise race across streams. Indices into `order`.
    #[cfg(feature = "cuda")]
    fn hazard_deps(&self) -> Vec<Vec<usize>> {
        let mut last_w: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        let mut readers: std::collections::HashMap<usize, Vec<usize>> =
            std::collections::HashMap::new();
        let mut last_scratch: std::collections::HashMap<&str, usize> =
            std::collections::HashMap::new();
        let mut deps = Vec::with_capacity(self.order.len());
        for (n, &i) in self.order.iter().enumerate() {
            let k = &self.program.kernels[i];
            let outs = 1 + k.writes.len();
            let a = &self.args[i];
            let (rd, wr) = a.split_at(a.len() - outs.min(a.len()));
            let mut dv: Vec<usize> = Vec::new();
            for s in rd {
                dv.extend(last_w.get(s));
            }
            for s in wr {
                dv.extend(last_w.get(s));
                dv.extend(readers.get(s).into_iter().flatten());
            }
            let src = k.source.as_str();
            if src.contains("tang_partial")
                || src.contains("tang_arrived")
                || src.contains("tang_part[")
                || src.contains("tang_ctr[")
            {
                dv.extend(last_scratch.get(src));
                last_scratch.insert(src, n);
            }
            dv.retain(|&j| j != n);
            dv.sort_unstable();
            dv.dedup();
            for s in rd {
                readers.entry(*s).or_default().push(n);
            }
            for s in wr {
                last_w.insert(*s, n);
                readers.remove(s);
            }
            deps.push(dv);
        }
        deps
    }

    /// [`launch_all`](Self::launch_all) over `streams` streams (the
    /// device's plus side streams forked from it) for graph capture: a
    /// kernel continues the stream whose tail it depends on, else takes
    /// the stream with the oldest tail; a dependency on another stream is
    /// an event recorded right after it. All streams join the device's
    /// stream at the end, so the capture closes.
    #[cfg(feature = "cuda")]
    fn launch_dag(&self, d: &CudaDevice, streams: usize) {
        let deps = self.hazard_deps();
        let n = self.order.len();
        // pass 1: a stream per kernel
        let mut on = vec![0usize; n];
        let mut tail: Vec<Option<usize>> = vec![None; streams];
        for k in 0..n {
            let cont = (0..streams)
                .filter(|&s| tail[s].is_some_and(|t| deps[k].binary_search(&t).is_ok()))
                .max_by_key(|&s| tail[s]);
            let s = cont.unwrap_or_else(|| {
                (0..streams)
                    .min_by_key(|&s| tail[s].map_or(-1, |t| t as i64))
                    .unwrap()
            });
            // cuBLAS kernels share one workspace (`cuda::blas_on`): all on
            // the device's stream, so a replay never runs two at once
            let s = if self.program.kernels[self.order[k]].source.starts_with("// cublas-gemm") { 0 } else { s };
            on[k] = s;
            tail[s] = Some(k);
        }
        // the latest dependency per other stream needs an event after it
        let mut waits: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut evented = vec![false; n];
        for k in 0..n {
            let mut per: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
            for &j in &deps[k] {
                if on[j] != on[k] {
                    let e = per.entry(on[j]).or_insert(j);
                    *e = (*e).max(j);
                }
            }
            for (_, j) in per {
                waits[k].push(j);
                evented[j] = true;
            }
        }
        // pass 2: launches, events, joins
        let mut ss = vec![d.stream.clone()];
        for _ in 1..streams {
            let s = d.ctx.new_stream().expect("side stream");
            s.join(&d.stream).expect("fork into capture");
            ss.push(s);
        }
        let mut ev: Vec<Option<cudarc::driver::CudaEvent>> = (0..n).map(|_| None).collect();
        for k in 0..n {
            let st = &ss[on[k]];
            for &j in &waits[k] {
                st.wait(ev[j].as_ref().expect("event before its waiter"))
                    .expect("wait");
            }
            self.run_cuda_on(st, self.order[k]);
            if evented[k] {
                ev[k] = Some(st.record_event(None).expect("event"));
            }
        }
        for s in &ss[1..] {
            d.stream.join(s).expect("join");
        }
    }

    #[cfg(feature = "cuda")]
    fn run_cuda_on(&self, stream: &std::sync::Arc<cudarc::driver::CudaStream>, i: usize) {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let Storage::Cuda {
            slots, functions, ..
        } = &self.storage
        else {
            panic!("program and runtime are on different backends")
        };
        let k = &self.program.kernels[i];
        let cfg = LaunchConfig {
            grid_dim: (k.count.div_ceil(k.workgroup_size), 1, 1),
            block_dim: (k.workgroup_size, 1, 1),
            shared_mem_bytes: crate::cuda::dynamic_smem(&k.source),
        };
        let Storage::Cuda { host, .. } = &self.storage else {
            unreachable!()
        };
        if let Some(call) = crate::cuda::gemm_call(&k.source) {
            use cudarc::driver::DevicePtr;
            // reads, then the output
            let args = &self.args[i];
            let at = |s: usize| match &host[s] {
                Some(h) => (h.dev, None),
                None => {
                    let (p, guard) = slots[s].device_ptr(stream);
                    (p, Some(guard))
                }
            };
            let (y, x, out) = (at(args[call[5]]), at(args[call[6]]), at(args[args.len() - 1]));
            // SAFETY: the planner sized these buffers for this product
            unsafe { crate::cuda::sgemm(stream, call, y.0, x.0, out.0) };
            return;
        }
        if let Some((call, offs)) = crate::cuda::gemm_batched_call(&k.source) {
            use cudarc::driver::DevicePtr;
            let args = &self.args[i];
            let at = |s: usize| match &host[s] {
                Some(h) => (h.dev, None),
                None => {
                    let (p, guard) = slots[s].device_ptr(stream);
                    (p, Some(guard))
                }
            };
            let (a, b, out) = (at(args[call[5]]), at(args[call[6]]), at(args[args.len() - 1]));
            // SAFETY: the planner sized these buffers for this product
            unsafe { crate::cuda::sgemm_batched(stream, &k.source, call, &offs, a.0, b.0, out.0) };
            return;
        }
        let mut launch = stream.launch_builder(&functions[i]);
        for &s in &self.args[i] {
            match &host[s] {
                Some(h) => launch.arg(&h.dev),
                None => launch.arg(&*slots[s]),
            };
        }
        launch.arg(&k.points);
        unsafe { launch.launch(cfg) }.unwrap_or_else(|e| {
            panic!(
                "launch kernel {i} ({} threads, {} points, grid {}): {e:?}",
                k.workgroup_size,
                k.points,
                k.count.div_ceil(k.workgroup_size)
            )
        });
    }

    /// Read `t` back as f32 (waits for queued work; f16 widened exactly).
    pub fn read(&self, rt: &Runtime, t: TensorId) -> Vec<f32> {
        match (rt, &self.storage) {
            (Runtime::Wgpu { device, cache }, Storage::Wgpu(_)) => {
                cache.borrow_mut().flush(device);
                self.read_wgpu(device, t)
            }
            #[cfg(feature = "cuda")]
            (Runtime::Cuda(d), Storage::Cuda { slots, host, .. }) => {
                let b = &self.program.buffers[self.buffer_index(t)];
                let n = words(b);
                if let Some(h) = &host[self.slot_of(t)] {
                    d.sync();
                    return h.read()[..n].to_vec();
                }
                let mut out = vec![0.0f32; n];
                d.stream
                    .memcpy_dtoh(&slots[self.slot_of(t)].slice(0..n), &mut out)
                    .expect("download");
                d.sync();
                self.settled();
                unpack_words(b.format, &out, b.len)
            }
            #[cfg(feature = "opencl")]
            (Runtime::OpenCl(d), Storage::OpenCl { slots, .. }) => {
                let b = &self.program.buffers[self.buffer_index(t)];
                let out = d.read(&slots[self.slot_of(t)], words(b));
                unpack_words(b.format, &out, b.len)
            }
            #[allow(unreachable_patterns)]
            _ => panic!("program and runtime are on different backends"),
        }
    }

    /// Raw storage words `range` of `t` (CUDA, device-resident buffers): a
    /// slice of a row cache without reading the whole buffer. Words, not
    /// values: a packed format comes back packed, for
    /// [`write_words`](Self::write_words) to put back.
    #[cfg(feature = "cuda")]
    pub fn read_words(&self, rt: &Runtime, t: TensorId, range: std::ops::Range<usize>) -> Vec<f32> {
        let (Runtime::Cuda(d), Storage::Cuda { slots, host, .. }) = (rt, &self.storage) else {
            panic!("read_words: CUDA only")
        };
        let s = self.slot_of(t);
        assert!(host[s].is_none(), "read_words of a host-mapped buffer");
        assert!(range.end <= words(&self.program.buffers[self.buffer_index(t)]));
        let mut out = vec![0.0f32; range.len()];
        if !out.is_empty() {
            d.stream
                .memcpy_dtoh(&slots[s].slice(range), &mut out)
                .expect("download");
        }
        d.sync();
        self.settled();
        out
    }

    /// Overwrite raw storage words of `t` from `offset` (the inverse of
    /// [`read_words`](Self::read_words)).
    #[cfg(feature = "cuda")]
    pub fn write_words(&self, rt: &Runtime, t: TensorId, offset: usize, data: &[f32]) {
        let (Runtime::Cuda(d), Storage::Cuda { slots, host, .. }) = (rt, &self.storage) else {
            panic!("write_words: CUDA only")
        };
        let s = self.slot_of(t);
        assert!(host[s].is_none(), "write_words of a host-mapped buffer");
        assert!(offset + data.len() <= words(&self.program.buffers[self.buffer_index(t)]));
        if data.is_empty() {
            return;
        }
        use cudarc::driver::DevicePtr;
        let (dst, _sync) = slots[s].device_ptr(&d.stream);
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                dst + (offset * 4) as u64,
                data,
                d.stream.cu_stream(),
            )
        }
        .expect("upload");
        d.sync();
    }

    /// [`read_words`](Self::read_words) of several ranges with one wait
    /// for the device: the copies are queued into page-locked scratch.
    #[cfg(feature = "cuda")]
    pub fn read_words_all(&self, rt: &Runtime, parts: &[(TensorId, std::ops::Range<usize>)]) -> Vec<Vec<f32>> {
        let (Runtime::Cuda(d), Storage::Cuda { slots, host, .. }) = (rt, &self.storage) else {
            panic!("read_words_all: CUDA only")
        };
        use cudarc::driver::DevicePtr;
        let total: usize = parts.iter().map(|(_, r)| r.len()).sum();
        let mut scratch = self.scratch.borrow_mut();
        if scratch.as_ref().is_none_or(|s| s.len < total) {
            *scratch = Some(Staged::new(d, total));
        }
        let st = scratch.as_ref().unwrap();
        let mut at = 0;
        for (t, range) in parts {
            let s = self.slot_of(*t);
            assert!(host[s].is_none(), "read_words of a host-mapped buffer");
            assert!(range.end <= words(&self.program.buffers[self.buffer_index(*t)]));
            if range.is_empty() {
                continue;
            }
            let (src, _sync) = slots[s].device_ptr(&d.stream);
            unsafe {
                let dst = std::slice::from_raw_parts_mut(st.host.add(at), range.len());
                cudarc::driver::result::memcpy_dtoh_async(dst, src + (range.start * 4) as u64, d.stream.cu_stream())
            }
            .expect("download");
            at += range.len();
        }
        d.sync();
        self.settled();
        let all = unsafe { std::slice::from_raw_parts(st.host as *const f32, total) };
        let mut at = 0;
        parts
            .iter()
            .map(|(_, r)| {
                at += r.len();
                all[at - r.len()..at].to_vec()
            })
            .collect()
    }

    /// [`write_words`](Self::write_words) of several ranges with one wait
    /// for the device.
    #[cfg(feature = "cuda")]
    pub fn write_words_all(&self, rt: &Runtime, parts: &[(TensorId, usize, &[f32])]) {
        let (Runtime::Cuda(d), Storage::Cuda { slots, host, .. }) = (rt, &self.storage) else {
            panic!("write_words_all: CUDA only")
        };
        use cudarc::driver::DevicePtr;
        for (t, offset, data) in parts {
            let s = self.slot_of(*t);
            assert!(host[s].is_none(), "write_words of a host-mapped buffer");
            assert!(offset + data.len() <= words(&self.program.buffers[self.buffer_index(*t)]));
            if data.is_empty() {
                continue;
            }
            let (dst, _sync) = slots[s].device_ptr(&d.stream);
            unsafe { cudarc::driver::result::memcpy_htod_async(dst + (offset * 4) as u64, data, d.stream.cu_stream()) }
                .expect("upload");
        }
        // `parts` is borrowed only for this call
        d.sync();
        self.settled();
    }

    /// Device-side copy of `len` storage words of `src`'s tensor `src_t`
    /// from `src_at` to this program's tensor `dst` at `dst_at` (same
    /// runtime; queued in order with the kernels, nothing is waited for).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn copy_words(
        &self,
        rt: &Runtime,
        dst: TensorId,
        dst_at: usize,
        src: &Program,
        src_t: TensorId,
        src_at: usize,
        len: usize,
    ) {
        let (Runtime::Cuda(d), Storage::Cuda { slots: ds, host: dh, .. }, Storage::Cuda { slots: ss, host: sh, .. }) =
            (rt, &self.storage, &src.storage)
        else {
            panic!("copy_words: CUDA only")
        };
        use cudarc::driver::DevicePtr;
        let (a, b) = (self.slot_of(dst), src.slot_of(src_t));
        assert!(dh[a].is_none() && sh[b].is_none(), "copy_words of a host-mapped buffer");
        assert!(dst_at + len <= words(&self.program.buffers[self.buffer_index(dst)]));
        assert!(src_at + len <= words(&src.program.buffers[src.buffer_index(src_t)]));
        if len == 0 {
            return;
        }
        let (dp, _a) = ds[a].device_ptr(&d.stream);
        let (sp, _b) = ss[b].device_ptr(&d.stream);
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(
                dp + (dst_at * 4) as u64,
                sp + (src_at * 4) as u64,
                len * 4,
                d.stream.cu_stream(),
            )
        }
        .expect("dtod");
    }

    /// Storage words of `t`'s buffer.
    pub fn words_of(&self, t: TensorId) -> usize {
        words(&self.program.buffers[self.buffer_index(t)])
    }

    /// [`read`](Self::read) on a bare wgpu device (work queued in a
    /// [`KernelCache`] batch must be flushed first).
    pub fn read_wgpu(&self, device: &GpuDevice, t: TensorId) -> Vec<f32> {
        let b = &self.program.buffers[self.buffer_index(t)];
        let Some(buf) = self.wgpu_buffer(t) else {
            panic!("program is not on wgpu")
        };
        let raw = buf.to_vec_sync(device);
        match b.format {
            Format::F16 => unpack_f16(&raw, b.len),
            _ => raw[..b.len].to_vec(),
        }
    }

    /// The raw device address and f32 length of `t`'s buffer, for code that
    /// works on it in place outside the program (NCCL collectives). Valid
    /// while the program lives; work on it must go on [`Runtime::cu_stream`].
    #[cfg(feature = "cuda")]
    pub fn cuda_buffer(&self, rt: &Runtime, t: TensorId) -> (u64, usize) {
        use cudarc::driver::DevicePtr;
        let b = &self.program.buffers[self.buffer_index(t)];
        assert!(b.format == Format::F32, "cuda_buffer: an f32 buffer only");
        match (rt, &self.storage) {
            (Runtime::Cuda(d), Storage::Cuda { slots, .. }) => {
                let (p, _sync) = slots[self.slot_of(t)].device_ptr(&d.stream);
                (p, b.len)
            }
            _ => panic!("cuda_buffer: not a CUDA program"),
        }
    }

    /// Overwrite `t` (usually an input) from the host.
    pub fn write(&self, rt: &Runtime, t: TensorId, data: &[f32]) {
        let b = &self.program.buffers[self.buffer_index(t)];
        // a block format (GGUF weights) is written as its raw words
        let want = if b.format.is_block() { words(b) } else { b.len };
        assert_eq!(data.len(), want, "write length");
        let s = self.slot_of(t);
        match (rt, &self.storage) {
            (Runtime::Wgpu { device, cache }, Storage::Wgpu(slots)) => {
                cache.borrow_mut().flush(device);
                write_wgpu(device, &slots[s], b.format, data);
                // the queue holds a staging copy of every write until a
                // submit retires it: streaming a model's weights in would
                // otherwise keep them all in host memory at once
                device.queue.submit([]);
                device.device.poll(wgpu::PollType::Wait).ok();
            }
            #[cfg(feature = "cuda")]
            (Runtime::Cuda(d), Storage::Cuda { slots, .. }) => {
                use cudarc::driver::DevicePtr;
                let host = pack_words(b.format, data);
                let (dst, _sync) = slots[s].device_ptr(&d.stream);
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(dst, &host[..], d.stream.cu_stream())
                }
                .expect("upload");
                // `data` is borrowed only for this call
                d.sync();
            }
            #[cfg(feature = "opencl")]
            (Runtime::OpenCl(d), Storage::OpenCl { slots, .. }) => {
                d.write(&slots[s], &pack_words(b.format, data));
            }
            #[allow(unreachable_patterns)]
            _ => panic!("program and runtime are on different backends"),
        }
    }

    /// [`write`](Self::write) without the wait (CUDA; elsewhere it is
    /// `write`): the upload is queued on the stream in order with the
    /// kernels, from a page-locked copy of `data` the program keeps. A small
    /// input written before every run (a token) then costs no round trip to
    /// the device, which on a card shared with another process is a wait
    /// for the next time slice.
    pub fn write_queued(&self, rt: &Runtime, t: TensorId, data: &[f32]) {
        #[cfg(feature = "cuda")]
        if let (Runtime::Cuda(d), Storage::Cuda { slots, host, .. }) = (rt, &self.storage) {
            use cudarc::driver::DevicePtr;
            let b = &self.program.buffers[self.buffer_index(t)];
            let want = if b.format.is_block() { words(b) } else { b.len };
            assert_eq!(data.len(), want, "write length");
            let s = self.slot_of(t);
            assert!(host[s].is_none(), "write_queued of a host-mapped buffer");
            let packed = pack_words(b.format, data);
            let mut staged = self.staged.borrow_mut();
            let st = staged.entry(s).or_insert_with(|| Staged::new(d, packed.len()));
            assert_eq!(st.len, packed.len());
            // the copy queued last may not have read the staging memory yet
            if st.pending {
                d.sync();
            }
            let (dst, _sync) = slots[s].device_ptr(&d.stream);
            unsafe {
                std::ptr::copy_nonoverlapping(packed.as_ptr(), st.host, packed.len());
                let src = std::slice::from_raw_parts(st.host as *const f32, packed.len());
                cudarc::driver::result::memcpy_htod_async(dst, src, d.stream.cu_stream())
            }
            .expect("upload");
            st.pending = true;
            return;
        }
        self.write(rt, t, data)
    }

    /// The stream was waited for: nothing queued by
    /// [`write_queued`](Self::write_queued) is outstanding.
    #[cfg(feature = "cuda")]
    fn settled(&self) {
        for st in self.staged.borrow_mut().values_mut() {
            st.pending = false;
        }
    }

    /// Device-side copy of `src`'s tensor `src_t` into this program's
    /// tensor `dst` (same runtime; queued in order with the kernels).
    pub fn copy(&self, rt: &Runtime, dst: TensorId, src: &Program, src_t: TensorId) {
        let (db, sb) = (
            &self.program.buffers[self.buffer_index(dst)],
            &src.program.buffers[src.buffer_index(src_t)],
        );
        assert_eq!((db.len, db.format), (sb.len, sb.format), "copy shape");
        let (ds, ss) = (self.slot_of(dst), src.slot_of(src_t));
        match (rt, &self.storage, &src.storage) {
            (Runtime::Wgpu { device, cache }, Storage::Wgpu(d), Storage::Wgpu(s)) => {
                let mut cache = cache.borrow_mut();
                if d[ds].len() == s[ss].len() {
                    d[ds].copy_from(device, &mut cache, &s[ss]);
                } else {
                    copy_wgpu(device, &mut cache, &d[ds], &s[ss], words(db));
                }
            }
            #[cfg(feature = "cuda")]
            (
                Runtime::Cuda(dev),
                Storage::Cuda { slots: d, .. },
                Storage::Cuda { slots: s, .. },
            ) => {
                use cudarc::driver::DevicePtr;
                let (dp, _a) = d[ds].device_ptr(&dev.stream);
                let (sp, _b) = s[ss].device_ptr(&dev.stream);
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        dp,
                        sp,
                        words(db) * 4,
                        dev.stream.cu_stream(),
                    )
                }
                .expect("dtod");
            }
            #[cfg(feature = "opencl")]
            (
                Runtime::OpenCl(dev),
                Storage::OpenCl { slots: d, .. },
                Storage::OpenCl { slots: s, .. },
            ) => dev.copy(&d[ds], &s[ss], words(db)),
            #[allow(unreachable_patterns)]
            _ => panic!("programs and runtime are on different backends"),
        }
    }

    /// Key identifying the current CUDA slot/host pointer layout for `graph_cache`.
    #[cfg(feature = "cuda")]
    fn cuda_layout_key(
        slots: &[std::rc::Rc<cudarc::driver::CudaSlice<f32>>],
        host: &[Option<HostMapped>],
    ) -> Vec<usize> {
        slots
            .iter()
            .zip(host)
            .map(|(s, h)| match h {
                Some(hm) => hm.host as usize,
                None => std::rc::Rc::as_ptr(s) as usize,
            })
            .collect()
    }

    /// Exchange the buffers behind `a` and `b` (same length and format,
    /// neither sharing its slot with another tensor): a step's `p′`
    /// becomes the next step's `p` with no copy. Drops a
    /// [`capture`](Self::capture); not available once
    /// [`megakernel`](Self::megakernel) has baked the buffers in, nor on
    /// OpenCL, whose kernel arguments are bound at construction (use
    /// [`copy`](Self::copy)).
    pub fn swap(&mut self, a: TensorId, b: TensorId) {
        let (ia, ib) = (self.buffer_index(a), self.buffer_index(b));
        if ia == ib {
            return;
        }
        let (ba, bb) = (&self.program.buffers[ia], &self.program.buffers[ib]);
        assert_eq!((ba.len, ba.format), (bb.len, bb.format), "swap shape");
        let (sa, sb) = (self.slot[ia], self.slot[ib]);
        let tenants = |s: usize| self.slot.iter().filter(|&&x| x == s).count();
        assert_eq!((tenants(sa), tenants(sb)), (1, 1), "swap of a shared slot");
        match &mut self.storage {
            Storage::Wgpu(slots) => {
                slots.swap(sa, sb);
                self.recording = None;
            }
            #[cfg(feature = "cuda")]
            Storage::Cuda {
                slots,
                host,
                graph,
                fused,
                ..
            } => {
                const MAX_GRAPH_CACHE: usize = 8;
                assert!(fused.is_none(), "swap after megakernel");
                // a graph replays fixed pointers: park it under the layout it
                // was recorded on, take back one recorded on the new layout
                let prev = Self::cuda_layout_key(slots, host);
                if let Some(g) = graph.take() {
                    self.graph_cache.retain(|(l, _)| *l != prev);
                    if self.graph_cache.len() >= MAX_GRAPH_CACHE {
                        self.graph_cache.remove(0);
                    }
                    self.graph_cache.push((prev, g));
                }
                slots.swap(sa, sb);
                host.swap(sa, sb);
                let now = Self::cuda_layout_key(slots, host);
                if let Some(k) = self.graph_cache.iter().position(|(l, _)| *l == now) {
                    *graph = Some(self.graph_cache.swap_remove(k).1);
                }
            }
            #[cfg(feature = "opencl")]
            Storage::OpenCl { .. } => unimplemented!("swap on OpenCL"),
        }
    }

    /// Milliseconds per run of the whole program: the minimum over five
    /// batches of `iters` (a shared GPU only ever adds time).
    pub fn time(&self, rt: &Runtime, iters: usize) -> f64 {
        time_with(rt, iters, || self.run(rt))
    }

    /// Milliseconds per launch of kernel `i` alone. On CUDA: the minimum
    /// over `5 * iters` single launches, each bracketed by events — on a
    /// time-sliced GPU a batch of launches almost always straddles another
    /// tenant's slice, a single short launch usually does not.
    pub fn time_kernel(&self, rt: &Runtime, i: usize, iters: usize) -> f64 {
        #[cfg(feature = "opencl")]
        if let Runtime::OpenCl(d) = rt {
            for _ in 0..3 {
                self.run_opencl(d, i, false);
            }
            d.sync();
            return (0..5 * iters)
                .map(|_| self.run_opencl(d, i, true))
                .fold(f64::INFINITY, f64::min);
        }
        #[cfg(feature = "cuda")]
        if let Runtime::Cuda(dev) = rt {
            use cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
            for _ in 0..3 {
                self.run_kernel(rt, i);
            }
            rt.sync();
            return (0..5 * iters)
                .map(|_| {
                    let a = dev
                        .stream
                        .record_event(Some(CU_EVENT_DEFAULT))
                        .expect("event");
                    self.run_kernel(rt, i);
                    let b = dev
                        .stream
                        .record_event(Some(CU_EVENT_DEFAULT))
                        .expect("event");
                    b.synchronize().expect("sync");
                    a.elapsed_ms(&b).expect("elapsed") as f64
                })
                .fold(f64::INFINITY, f64::min);
        }
        time_with(rt, iters, || {
            self.run_kernel(rt, i);
            #[allow(irrefutable_let_patterns)]
            if let Runtime::Wgpu { device, cache } = rt {
                cache.borrow_mut().flush(device);
            }
        })
    }
    /// GPU-clock times (ms) of `n` launches of kernel `i` after `warmup`
    /// untimed ones: wgpu timestamp queries around each compute pass, CUDA
    /// events around each launch, OpenCL profiling events. Unlike
    /// [`time_kernel`](Self::time_kernel) nothing host-side (submission,
    /// polling, a busy CPU) lands in the number. `None` where the backend
    /// has no GPU timer (a wgpu adapter without `TIMESTAMP_QUERY`). The
    /// kernel's inputs must already be computed.
    pub fn kernel_samples(
        &self,
        rt: &Runtime,
        i: usize,
        warmup: usize,
        n: usize,
    ) -> Option<Vec<f64>> {
        self.gpu_samples(rt, &[i], warmup, n)
    }

    /// [`kernel_samples`](Self::kernel_samples) for one whole run (every
    /// kernel in plan order, gaps between them included).
    pub fn program_samples(&self, rt: &Runtime, warmup: usize, n: usize) -> Option<Vec<f64>> {
        let order = self.order.clone();
        self.gpu_samples(rt, &order, warmup, n)
    }

    fn gpu_samples(&self, rt: &Runtime, ks: &[usize], warmup: usize, n: usize) -> Option<Vec<f64>> {
        match rt {
            Runtime::Wgpu { device, cache } => {
                if !device.timestamps {
                    return None;
                }
                #[allow(irrefutable_let_patterns)]
                let Storage::Wgpu(slots) = &self.storage
                else {
                    panic!("program and runtime are on different backends")
                };
                let mut cache = cache.borrow_mut();
                cache.flush(device);
                #[allow(irrefutable_let_patterns)]
                let passes: Vec<_> = ks
                    .iter()
                    .map(|&i| {
                        let k = &self.program.kernels[i];
                        let bufs: Vec<&GpuBuffer> =
                            self.args[i].iter().map(|&s| &slots[s]).collect();
                        let (pipe, layout) = cache.pipeline(
                            device,
                            &k.source,
                            bufs.len(),
                            &[bufs.len() - 1],
                            k.workgroup_size,
                        );
                        let bind = cache.bind(device, &layout, &bufs, &[k.points, 0, 0, 0]);
                        let groups = k.count.div_ceil(k.workgroup_size);
                        (pipe, bind, groups.min(65535), groups.div_ceil(65535))
                    })
                    .collect();
                Some(wgpu_pass_times(device, &passes, warmup, n))
            }
            #[cfg(feature = "cuda")]
            Runtime::Cuda(dev) => {
                use cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
                for _ in 0..warmup {
                    for &i in ks {
                        self.run_cuda(dev, i);
                    }
                }
                let evs: Vec<_> = (0..n)
                    .map(|_| {
                        let a = dev
                            .stream
                            .record_event(Some(CU_EVENT_DEFAULT))
                            .expect("event");
                        for &i in ks {
                            self.run_cuda(dev, i);
                        }
                        let b = dev
                            .stream
                            .record_event(Some(CU_EVENT_DEFAULT))
                            .expect("event");
                        (a, b)
                    })
                    .collect();
                dev.sync();
                Some(
                    evs.iter()
                        .map(|(a, b)| a.elapsed_ms(b).expect("elapsed") as f64)
                        .collect(),
                )
            }
            #[cfg(feature = "opencl")]
            Runtime::OpenCl(d) => {
                for _ in 0..warmup {
                    for &i in ks {
                        self.run_opencl(d, i, false);
                    }
                }
                d.sync();
                Some(
                    (0..n)
                        .map(|_| ks.iter().map(|&i| self.run_opencl(d, i, true)).sum())
                        .collect(),
                )
            }
        }
    }

    /// Lower `g` and tune it for `rt`: per kernel, the backend-native
    /// lowering is timed against the portable one and the faster kept.
    ///
    /// - CUDA: every tensor-core tile (in each `MMA_SHAPES` block shape)
    ///   against its transpiled-WGSL twin.
    /// - wgpu on Metal (MSL passthrough): every simdgroup-matrix MSL tile
    ///   (`to_msl_mma`, what `TANG_NATIVE=1` forces for all kernels)
    ///   against its WGSL kernel.
    /// - other wgpu adapters have one lowering: [`Program::compile`].
    ///
    /// The choices are stored in `cache` (keyed by the device and every
    /// variant's sources) so the measurement is paid once per chip. The
    /// WGSL *schedule* autotuner (`tang_bench::ir_gpu::autotune_kernels`,
    /// `TuningCache`) is a different search — over graph rewrites, before
    /// lowering — and composes with this one: tune the graph, then lower
    /// it here.
    pub fn tuned(
        rt: &Runtime,
        g: &TensorGraph,
        outputs: &[TensorId],
        inputs: &[&[f32]],
        cache: Option<&std::path::Path>,
    ) -> (Self, TuneReport) {
        match rt {
            Runtime::Wgpu { device, .. } => {
                let variants = vec![g.to_wgsl(outputs), g.to_msl_mma(outputs)];
                let same_bindings = variants[0].kernels.len() == variants[1].kernels.len()
                    && variants[0]
                        .kernels
                        .iter()
                        .zip(&variants[1].kernels)
                        .all(|(a, b)| a.node == b.node && a.reads == b.reads);
                if !device.msl_passthrough || !same_bindings {
                    let program = variants.into_iter().next().unwrap();
                    return (Self::new(rt, program, inputs), TuneReport::default());
                }
                Self::tune_variants(rt, variants, "tang-wgpu-tuning", inputs, cache)
            }
            #[cfg(feature = "cuda")]
            Runtime::Cuda(_) => {
                use tang_compile::tensor::cuda::{MMA_SHAPES, SM90_FLASH_SHAPES, SM90_MMA_SHAPES};
                // variant 0: every kernel transpiled; 1 + v: the
                // tensor-core tiles in block shape MMA_SHAPES[v]; on
                // Hopper, then every pairing of a wgmma tile shape
                // (SM90_MMA_SHAPES) with a flash shape (SM90_FLASH_SHAPES)
                let n = MMA_SHAPES.len()
                    + if matches!(rt, Runtime::Cuda(d) if d.arch == "sm_90a") {
                        SM90_MMA_SHAPES.len() * SM90_FLASH_SHAPES.len()
                    } else {
                        0
                    };
                let sm = match rt {
                    Runtime::Cuda(d) => d
                        .arch
                        .trim_start_matches("sm_")
                        .trim_end_matches('a')
                        .parse()
                        .unwrap_or(0),
                    #[allow(unreachable_patterns)]
                    _ => 0,
                };
                let variants: Vec<WgslProgram> =
                    tang_compile::tensor::cuda::with_cuda_sm(sm, || {
                        std::iter::once(None)
                            .chain((0..n).map(Some))
                            .map(|v| g.to_cuda_variant(outputs, v))
                            .collect()
                    });
                Self::tune_variants(rt, variants, "tang-cuda-tuning", inputs, cache)
            }
            // one lowering on OpenCL
            #[cfg(feature = "opencl")]
            Runtime::OpenCl(_) => (Self::compile(rt, g, outputs, inputs), TuneReport::default()),
        }
    }

    /// [`tuned`](Self::tuned) on CUDA for a graph scheduled by `TensorGraph::place`:
    /// the variants keep that placement's `nest` decision.
    #[cfg(feature = "cuda")]
    pub fn tuned_placed(
        rt: &Runtime,
        g: &TensorGraph,
        outputs: &[TensorId],
        inputs: &[&[f32]],
        nest: bool,
    ) -> (Self, TuneReport) {
        use tang_compile::tensor::cuda::{MMA_SHAPES, SM90_FLASH_SHAPES, SM90_MMA_SHAPES};
        let Runtime::Cuda(d) = rt else {
            panic!("tuned_placed needs the CUDA runtime");
        };
        let n = MMA_SHAPES.len()
            + if d.arch == "sm_90a" {
                SM90_MMA_SHAPES.len() * SM90_FLASH_SHAPES.len()
            } else {
                0
            };
        let sm = d
            .arch
            .trim_start_matches("sm_")
            .trim_end_matches('a')
            .parse()
            .unwrap_or(0);
        let variants: Vec<WgslProgram> = tang_compile::tensor::cuda::with_cuda_sm(sm, || {
            std::iter::once(None)
                .chain((0..n).map(Some))
                .map(|v| g.to_cuda_placed(outputs, nest, v))
                .collect()
        });
        Self::tune_variants(rt, variants, "tang-cuda-tuning", inputs, None)
    }

    /// Pick a variant per kernel. `variants[0]` is the portable lowering,
    /// the rest native ones with the same kernels and bindings; kernels
    /// whose sources differ are timed, the others take variant 0. Cache
    /// file: a `<tag> <key>` header, then `kernel variant` for every tuned
    /// kernel not on variant 1.
    fn tune_variants(
        rt: &Runtime,
        mut variants: Vec<WgslProgram>,
        tag: &str,
        inputs: &[&[f32]],
        cache: Option<&std::path::Path>,
    ) -> (Self, TuneReport) {
        // the portable lowering may schedule differently (on CUDA it skips
        // the FA-2 backward patch, which fuses kernels): when its kernel list
        // does not line up with the native ones, the first native variant
        // stands in for it
        if variants.len() > 1 {
            let same = variants[0].kernels.len() == variants[1].kernels.len()
                && variants[0]
                    .kernels
                    .iter()
                    .zip(&variants[1].kernels)
                    .all(|(a, b)| a.node == b.node);
            if !same {
                variants[0] = variants[1].clone();
            }
        }
        let n_k = variants[0].kernels.len();
        assert!(variants.iter().all(|p| p.kernels.len() == n_k));
        // per kernel, the variants worth timing: distinct sources only
        let candidates: Vec<Vec<usize>> = (0..n_k)
            .map(|i| {
                let mut c: Vec<usize> = Vec::new();
                for (v, p) in variants.iter().enumerate() {
                    let src = &p.kernels[i].source;
                    if !c.iter().any(|&u| variants[u].kernels[i].source == *src) {
                        c.push(v);
                    }
                }
                c
            })
            .collect();
        let differs: Vec<usize> = (0..n_k).filter(|&i| candidates[i].len() > 1).collect();
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            rt.name().hash(&mut h);
            for p in &variants {
                for k in &p.kernels {
                    k.source.hash(&mut h);
                }
            }
            h.finish()
        };
        let header = format!("{tag} {key:016x}");
        // cache lines: `kernel variant` for every tuned kernel not on variant 1
        let cached: Option<Vec<(usize, usize)>> = cache.and_then(|p| {
            let text = std::fs::read_to_string(p).ok()?;
            let mut lines = text.lines();
            (lines.next()? == header).then(|| {
                lines
                    .filter_map(|l| {
                        let (i, v) = l.trim().split_once(' ')?;
                        Some((i.parse().ok()?, v.parse().ok()?))
                    })
                    .collect()
            })
        });
        let from_cache = cached.is_some();
        let mut choice: Vec<usize> = (0..n_k)
            .map(|i| usize::from(candidates[i].len() > 1))
            .collect();
        match cached {
            Some(v) => {
                for (i, c) in v {
                    if i < n_k && c < variants.len() {
                        choice[i] = c;
                    }
                }
            }
            None => {
                let progs: Vec<Self> = variants
                    .drain(..)
                    .map(|p| Self::new(rt, p, inputs))
                    .collect();
                // every kernel's inputs exist once a whole run has gone through
                for p in &progs {
                    p.run(rt);
                }
                for &i in &differs {
                    let mut best = (f64::INFINITY, 0);
                    for &v in &candidates[i] {
                        let t = progs[v].time_kernel(rt, i, 10);
                        if t < best.0 {
                            best = (t, v);
                        }
                    }
                    choice[i] = best.1;
                }
                if let Some(p) = cache {
                    let mut text = header.clone();
                    for &i in &differs {
                        if choice[i] != 1 {
                            text.push_str(&format!("\n{i} {}", choice[i]));
                        }
                    }
                    text.push('\n');
                    if let Some(dir) = p.parent() {
                        let _ = std::fs::create_dir_all(dir);
                    }
                    if let Err(e) = std::fs::write(p, text) {
                        eprintln!("tuning cache: could not write {}: {e}", p.display());
                    }
                }
                variants = progs.into_iter().map(|p| p.program).collect();
            }
        }
        let mut program = variants.remove(0);
        for (i, &c) in choice.iter().enumerate() {
            if c != 0 {
                std::mem::swap(&mut program.kernels[i], &mut variants[c - 1].kernels[i]);
            }
        }
        if std::env::var_os("TANG_TUNE_VERBOSE").is_some() {
            for &i in &differs {
                eprintln!("tune: kernel {i} -> variant {}", choice[i]);
            }
        }
        let report = TuneReport {
            native_kept: differs.iter().filter(|&&i| choice[i] != 0).count(),
            native_total: differs.len(),
            from_cache,
        };
        (Self::new(rt, program, inputs), report)
    }
}

/// `warmup + n` back-to-back compute passes, each running `passes` (one
/// dispatch per entry); the last `n` are bracketed by timestamp writes.
/// Returns their GPU times in ms. Passes go in submissions of at most
/// [`PASSES_PER_SUBMIT`]: wgpu's Metal backend opens a command buffer per
/// pass and a Metal queue has 64, so thousands of passes in one encoder
/// would wait forever for a buffer that is only freed once submitted.
fn wgpu_pass_times(
    device: &GpuDevice,
    passes: &[(wgpu::ComputePipeline, wgpu::BindGroup, u32, u32)],
    warmup: usize,
    n: usize,
) -> Vec<f64> {
    const PASSES_PER_SUBMIT: usize = 32;
    // one query set holds at most 4096 timestamps: chunk long runs
    const PER_SET: usize = 2048;
    let period = device.queue.get_timestamp_period() as f64;
    let new_enc = || {
        device
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None })
    };
    let record = |enc: &mut wgpu::CommandEncoder, tw: Option<wgpu::ComputePassTimestampWrites>| {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tang-gpu timed"),
            timestamp_writes: tw,
        });
        for (pipe, bind, x, y) in passes {
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bind, &[]);
            pass.dispatch_workgroups(*x, *y, 1);
        }
    };
    let mut left = warmup;
    while left > 0 {
        let m = left.min(PASSES_PER_SUBMIT);
        left -= m;
        let mut enc = new_enc();
        for _ in 0..m {
            record(&mut enc, None);
        }
        device.queue.submit(std::iter::once(enc.finish()));
        // short waits: wgpu gives up on one long one
        if device.device.poll(wgpu::PollType::Wait).is_err() {
            return Vec::new();
        }
    }
    let mut out = Vec::with_capacity(n);
    let mut left = n;
    while left > 0 {
        let m = left.min(PER_SET);
        left -= m;
        let qs = device.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("tang-gpu timer"),
            ty: wgpu::QueryType::Timestamp,
            count: 2 * m as u32,
        });
        let bytes = (2 * m * 8) as u64;
        let resolve = device.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tang-gpu timer resolve"),
            size: bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = device.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tang-gpu timer read"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut r = 0;
        while r < m {
            let mut enc = new_enc();
            let stop = (r + PASSES_PER_SUBMIT).min(m);
            for q in r..stop {
                record(
                    &mut enc,
                    Some(wgpu::ComputePassTimestampWrites {
                        query_set: &qs,
                        beginning_of_pass_write_index: Some(2 * q as u32),
                        end_of_pass_write_index: Some(2 * q as u32 + 1),
                    }),
                );
            }
            r = stop;
            if r == m {
                enc.resolve_query_set(&qs, 0..2 * m as u32, &resolve, 0);
                enc.copy_buffer_to_buffer(&resolve, 0, &read, 0, bytes);
            }
            device.queue.submit(std::iter::once(enc.finish()));
            if device.device.poll(wgpu::PollType::Wait).is_err() {
                return Vec::new();
            }
        }
        let slice = read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r.is_ok());
        });
        if device.device.poll(wgpu::PollType::Wait).is_err() || rx.try_recv() != Ok(true) {
            // a kernel that faulted or hung: no times, so it never wins
            return Vec::new();
        }
        {
            let data = slice.get_mapped_range();
            let ticks: &[u64] = bytemuck::cast_slice(&data);
            for q in 0..m {
                let dt = ticks[2 * q + 1].saturating_sub(ticks[2 * q]) as f64;
                out.push(dt * period * 1e-6);
            }
        }
        read.unmap();
    }
    out
}

fn time_with(rt: &Runtime, iters: usize, f: impl Fn()) -> f64 {
    for _ in 0..3 {
        f();
    }
    rt.sync();
    (0..5)
        .map(|_| {
            let t = std::time::Instant::now();
            for _ in 0..iters {
                f();
            }
            rt.sync();
            t.elapsed().as_secs_f64() * 1e3 / iters as f64
        })
        .fold(f64::INFINITY, f64::min)
}

/// Write `data` at the start of `buf` (which may be a larger slot).
fn write_wgpu(device: &GpuDevice, buf: &GpuBuffer, format: Format, data: &[f32]) {
    match format {
        Format::F16 => {
            let words = pack_f16(data);
            device
                .queue
                .write_buffer(&buf.buffer, 0, bytemuck::cast_slice(&words));
        }
        _ => device
            .queue
            .write_buffer(&buf.buffer, 0, bytemuck::cast_slice(data)),
    }
}

/// Copy the first `words` of `src` into `dst` (buffers of different sizes).
fn copy_wgpu(
    device: &GpuDevice,
    cache: &mut KernelCache,
    dst: &GpuBuffer,
    src: &GpuBuffer,
    words: usize,
) {
    let mut enc = device
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_buffer_to_buffer(&src.buffer, 0, &dst.buffer, 0, (words * 4) as u64);
    cache.enqueue(enc.finish());
}

/// Host values in a buffer's device layout, as f32 words (f16/bf16 two
/// per word; f32 as is).
#[cfg(any(feature = "cuda", feature = "opencl"))]
fn pack_words(format: Format, data: &[f32]) -> std::borrow::Cow<'_, [f32]> {
    let bits = |x: f32| match format {
        Format::BF16 => bf16_bits(x as f64) as u32,
        _ => f16_bits(x as f64) as u32,
    };
    if format.is_fp8() {
        let x: Vec<f64> = data.iter().map(|&v| v as f64).collect();
        return tang_compile::tensor::precision::pack_fp8(format, &x)
            .into_iter()
            .map(f32::from_bits)
            .collect();
    }
    match format {
        Format::F32 => std::borrow::Cow::Borrowed(data),
        f if f.is_block() => std::borrow::Cow::Borrowed(data),
        _ => data
            .chunks(2)
            .map(|p| f32::from_bits(bits(p[0]) | p.get(1).map_or(0, |&x| bits(x) << 16)))
            .collect(),
    }
}

/// Inverse of [`pack_words`]: the first `n` elements, widened to f32.
#[cfg(any(feature = "cuda", feature = "opencl"))]
fn unpack_words(format: Format, words: &[f32], n: usize) -> Vec<f32> {
    match format {
        Format::F32 => words[..n].to_vec(),
        Format::Q8x32 => {
            let bytes: &[u8] = bytemuck::cast_slice(words);
            let sc: &[f32] = bytemuck::cast_slice(&bytes[n..n + n / 32 * 8]);
            (0..n)
                .map(|i| bytes[i] as i8 as f32 * sc[i / 32 * 2])
                .collect()
        }
        Format::Q4K | Format::Q5K | Format::Fp8B32 | Format::Mxfp4 => {
            words[..format.words(n)].to_vec()
        }
        Format::F16 => unpack_f16(words, n),
        f if f.is_fp8() => {
            let w: Vec<u32> = words.iter().map(|x| x.to_bits()).collect();
            tang_compile::tensor::precision::unpack_fp8(f, &w, n)
                .into_iter()
                .map(|v| v as f32)
                .collect()
        }
        _ => words
            .iter()
            .flat_map(|w| {
                let b = w.to_bits();
                [b as u16, (b >> 16) as u16]
            })
            .take(n)
            .map(|h| bf16_from_bits(h) as f32)
            .collect(),
    }
}

/// f32 values → IEEE f16 (round to nearest even), two per u32 word,
/// little end first — the byte layout of a WGSL `array<f16>`.
pub fn pack_f16(v: &[f32]) -> Vec<u32> {
    v.chunks(2)
        .map(|p| {
            let lo = f16_bits(p[0] as f64) as u32;
            let hi = p.get(1).map_or(0, |&x| f16_bits(x as f64) as u32);
            lo | (hi << 16)
        })
        .collect()
}

/// Inverse of [`pack_f16`]: the first `n` halves of `words` (read back as
/// f32 bit patterns), widened to f32.
pub fn unpack_f16(words: &[f32], n: usize) -> Vec<f32> {
    words
        .iter()
        .flat_map(|w| {
            let b = w.to_bits();
            [b as u16, (b >> 16) as u16]
        })
        .take(n)
        .map(|h| f16_from_bits(h) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matmul_graph() -> (TensorGraph, TensorId) {
        let mut g = TensorGraph::new();
        let a = g.input(&[8, 4]);
        let b = g.input(&[4, 6]);
        let c = g.matmul(a, b).unwrap();
        let (g, outs) = g.substitute_maps(&[c]);
        (g, outs[0])
    }

    fn inputs() -> (Vec<f32>, Vec<f32>) {
        (
            (0..32).map(|i| i as f32 * 0.1 - 1.0).collect(),
            (0..24).map(|i| (i % 5) as f32 * 0.2).collect(),
        )
    }

    #[test]
    fn program_matches_eval() {
        let Ok(rt) = Runtime::select() else { return };
        let (g, c) = matmul_graph();
        let (a, b) = inputs();
        let p = Program::compile(&rt, &g, &[c], &[&a, &b]);
        p.run(&rt);
        let got = p.read(&rt, c);
        let want = g.eval(
            &[
                a.iter().map(|&x| x as f64).collect(),
                b.iter().map(|&x| x as f64).collect(),
            ],
            &[c],
        );
        for (x, y) in got.iter().zip(&want[0]) {
            assert!((*x as f64 - y).abs() < 1e-3, "{x} vs {y}");
        }
    }

    #[test]
    fn write_copy_and_plan() {
        let Ok(rt) = Runtime::select() else { return };
        let (g, c) = matmul_graph();
        let (a, b) = inputs();
        let program = rt.lower(&g, &[c]);
        // all buffers in one oversized slot each: exercises slot != buffer sizes
        let mut plan = BufferPlan::identity(&program);
        for n in &mut plan.slot_len {
            *n += 3;
        }
        let p = Program::with_plan(&rt, program, &[&a, &b], &plan);
        p.run(&rt);
        let first = p.read(&rt, c);
        let q = Program::compile(&rt, &g, &[c], &[&a, &b]);
        q.write(&rt, q.input(0), &vec![0.0; a.len()]);
        q.run(&rt);
        assert!(q.read(&rt, c).iter().all(|&x| x == 0.0));
        q.copy(&rt, q.input(0), &p, p.input(0));
        q.run(&rt);
        assert_eq!(q.read(&rt, c), first);
    }

    #[test]
    fn swap_ping_pongs_an_input_and_an_output() {
        let Ok(rt) = Runtime::select() else { return };
        let mut g = TensorGraph::new();
        let p = g.input(&[8]);
        let x = g.input(&[8]);
        let y = g.map(&[p, x], |v| v[0] * v[1]).unwrap();
        let p0: Vec<f32> = (0..8).map(|i| i as f32 * 0.5 - 1.0).collect();
        let x0: Vec<f32> = (0..8).map(|i| 1.0 + i as f32 * 0.25).collect();
        let mut prog = Program::compile(&rt, &g, &[y], &[&p0, &x0]);
        // a recorded run holds the old bindings: the swap drops it
        if rt.wgpu_parts().is_some() {
            prog.capture(&rt);
        }
        prog.run(&rt);
        prog.swap(prog.input(0), y);
        let want: Vec<f32> = p0.iter().zip(&x0).map(|(p, x)| p * x).collect();
        assert_eq!(prog.read(&rt, prog.input(0)), want);
        assert_eq!(prog.read(&rt, y), p0);
        prog.run(&rt);
        let want: Vec<f32> = want.iter().zip(&x0).map(|(p, x)| p * x).collect();
        assert_eq!(prog.read(&rt, y), want);
    }

    /// CUDA: a captured step that swaps its state each run (an optimizer's
    /// p ↔ p_new) replays one graph per slot layout, and every replay
    /// computes what a plain launch would.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_graph_survives_ping_pong_swaps() {
        let Some(rt) = Runtime::cuda_capturable() else { return };
        let mut g = TensorGraph::new();
        let p = g.input(&[8]);
        let x = g.input(&[8]);
        let y = g.map(&[p, x], |v| v[0] * v[1]).unwrap();
        let p0: Vec<f32> = (0..8).map(|i| i as f32 * 0.5 - 1.0).collect();
        let x0: Vec<f32> = (0..8).map(|i| 1.0 + i as f32 * 0.25).collect();
        let mut prog = Program::compile(&rt, &g, &[y], &[&p0, &x0]);
        let mut want = p0.clone();
        let mut captures = 0;
        for _ in 0..6 {
            if !prog.has_graph() {
                prog.capture(&rt);
                captures += 1;
            }
            prog.run(&rt);
            want = want.iter().zip(&x0).map(|(p, x)| p * x).collect();
            prog.swap(prog.input(0), y);
            assert_eq!(prog.read(&rt, prog.input(0)), want);
        }
        // the two layouts alternate: two captures, then replays only
        assert_eq!(captures, 2);
    }

    /// CUDA: independent same-shape split-K MMA kernels share one compiled
    /// module's `__device__ tang_partial`/`tang_arrived` scratchpad; a
    /// multi-stream CUDA Graph DAG must serialize them so they do not race.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_graph_dag_serializes_shared_splitk_scratch() {
        let Some(rt) = Runtime::cuda_capturable() else { return };
        // Three independent [256, 768] = [256, 768] @ [768, 768] matmuls (Q, K, V)
        // sharing the same input X, which triggers split-K tang_partial in mma tiles.
        let mut g = TensorGraph::new();
        let x = g.input(&[256, 768]);
        let wq = g.input(&[768, 768]);
        let wk = g.input(&[768, 768]);
        let wv = g.input(&[768, 768]);
        let q = g.matmul(x, wq).unwrap();
        let k = g.matmul(x, wk).unwrap();
        let v = g.matmul(x, wv).unwrap();
        let out = g.map(&[q, k, v], |a| a[0] + a[1] + a[2]).unwrap();
        let outs = vec![out];
        let (cg, outs) = g.substitute_maps(&outs);
        let (cg, outs) = cg.eliminate_common(&outs);
        let (mut cg, outs) = cg.split_reduce_dims(&outs);
        cg.schedule_auto(&outs);

        let fill = |n: usize, s: f32| {
            (0..n).map(|i| ((i as f32) * s).sin() * 0.05).collect::<Vec<f32>>()
        };
        let vx = fill(256 * 768, 0.13);
        let vw1 = fill(768 * 768, 0.17);
        let vw2 = fill(768 * 768, 0.23);
        let vw3 = fill(768 * 768, 0.29);

        let mut prog = Program::compile(&rt, &cg, &outs, &[&vx, &vw1, &vw2, &vw3]);
        // If any kernel uses tang_partial, verify hazard_deps chains all same-source ones
        let scratch_pos: Vec<usize> = prog
            .order
            .iter()
            .enumerate()
            .filter(|&(_, &ki)| prog.program.kernels[ki].source.contains("tang_partial"))
            .map(|(p, _)| p)
            .collect();
        let deps = prog.hazard_deps();
        for w in scratch_pos.windows(2) {
            let s0 = &prog.program.kernels[prog.order[w[0]]].source;
            let s1 = &prog.program.kernels[prog.order[w[1]]].source;
            if s0 == s1 {
                assert!(
                    deps[w[1]].contains(&w[0]),
                    "same-source tang_partial kernels at {} and {} not serialized in hazard_deps",
                    w[0],
                    w[1]
                );
            }
        }
        prog.run(&rt);
        let want = prog.read(&rt, outs[0]);
        prog.capture(&rt);
        for _ in 0..3 {
            prog.run(&rt);
            assert_eq!(prog.read(&rt, outs[0]), want);
        }
    }

    /// CUDA: `swap` swaps `host`-mapped buffers along with `slots`, and
    /// `megakernel` clears stale cached CUDA graphs; `graph_cache` is bounded.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_swap_host_and_bounded_graph_cache() {
        use tang_compile::tensor::cuda_mega::MegaOpts;
        let Some(rt) = Runtime::cuda_capturable() else { return };
        // 1) host-mapped input swapped with a device output
        let mut g = TensorGraph::new();
        let p = g.input(&[8]);
        let x = g.input(&[8]);
        let y = g.map(&[p, x], |v| v[0] + v[1]).unwrap();
        let p0: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let x0: Vec<f32> = vec![10.0; 8];
        let wgsl = rt.lower(&g, &[y]);
        let mut prog = Program::with_host(&rt, wgsl, &[&p0, &x0], &[0]);
        prog.run(&rt);
        let y1: Vec<f32> = (0..8).map(|i| i as f32 + 10.0).collect();
        assert_eq!(prog.read(&rt, y), y1);
        prog.swap(prog.input(0), y);
        // after swap, input(0) holds y1 and y holds p0 (the host-mapped buffer!)
        assert_eq!(prog.read(&rt, prog.input(0)), y1);
        assert_eq!(prog.read(&rt, y), p0);
        prog.run(&rt);
        let y2: Vec<f32> = (0..8).map(|i| i as f32 + 20.0).collect();
        assert_eq!(prog.read(&rt, y), y2);

        // 2) graph_cache bounded to <= 8 across many distinct swap layouts
        let mut g2 = TensorGraph::new();
        let mut ins = Vec::new();
        for _ in 0..5 {
            ins.push(g2.input(&[4]));
        }
        let s0 = g2.map(&[ins[0], ins[1]], |v| v[0] + v[1]).unwrap();
        let s1 = g2.map(&[s0, ins[2]], |v| v[0] + v[1]).unwrap();
        let s2 = g2.map(&[s1, ins[3]], |v| v[0] + v[1]).unwrap();
        let out = g2.map(&[s2, ins[4]], |v| v[0] + v[1]).unwrap();
        let data: Vec<Vec<f32>> = (0..5).map(|k| vec![(k + 1) as f32; 4]).collect();
        let refs: Vec<&[f32]> = data.iter().map(|v| v.as_slice()).collect();
        let mut p2 = Program::compile(&rt, &g2, &[out], &refs);
        // Generate > 10 distinct permutations of inputs 0..4 and capture on each
        let pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (1, 3), (2, 4), (0, 3), (1, 4), (0, 4), (0, 1), (1, 2)];
        for (a, b) in pairs {
            p2.capture(&rt);
            p2.swap(p2.input(a), p2.input(b));
            assert!(p2.graph_cache.len() <= 8, "graph_cache grew unbounded: {}", p2.graph_cache.len());
        }
        // megakernel must clear graph_cache so stale graphs cannot be restored
        let _ = p2.megakernel(&rt, &MegaOpts::default(), 0, 0);
        assert!(p2.graph_cache.is_empty());
    }

    /// CUDA: megakernel with an atomicAdd `index_add` stage must NOT replicate
    /// the scatter across CTAs and must match plain kernel launches.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_megakernel_index_add_matches_launches() {
        use tang::Scalar;
        use tang_compile::tensor::cuda_mega::MegaOpts;
        use tang_compile::tensor::{Arg, Monoid, View};
        let Some(rt) = Runtime::cuda() else { return };
        // out[v, c] = sum_t [h - (v - idx[t])^2 > 0] * grad[t, c], plus a reader y = out * 2
        let (n_v, t, d) = (16, 32, 8);
        let mut g = TensorGraph::new();
        let idx = g.input(&[t]);
        let grad = g.input(&[t, d]);
        let iv = g.iota(&[n_v], 0);
        let scatter = g
            .comp(
                &[n_v, d],
                &[t],
                vec![
                    Arg { src: iv, view: View::pick(3, &[Some(0)]) },
                    Arg { src: idx, view: View::pick(3, &[Some(2)]) },
                    Arg { src: grad, view: View::pick(3, &[Some(2), Some(1)]) },
                ],
                Some(Monoid::sum()),
                |v| {
                    let diff = v[0] - v[1];
                    let cond = tang_expr::ExprId::from_f64(0.25) - diff * diff;
                    let gate = tang_expr::with_graph(|eg| {
                        let one = eg.lit(1.0);
                        let zero = eg.lit(0.0);
                        eg.select(cond, one, zero)
                    });
                    vec![gate * v[2]]
                },
            )
            .unwrap();
        let y = g
            .map(&[scatter], |v| v[0] * tang_expr::ExprId::from_f64(2.0))
            .unwrap();
        let v_idx: Vec<f32> = (0..t)
            .map(|i| match i {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => -1.0,
                4 => n_v as f32,
                5 => 3.3, // within SqLt(0.25) tolerance of bin 3
                6 => 3.6, // within SqLt(0.25) tolerance of bin 4
                _ => (i % n_v) as f32,
            })
            .collect();
        let v_grad: Vec<f32> = (0..t * d).map(|i| ((i as f32) * 0.13).sin()).collect();

        // Reference via CPU-equivalent dense math
        let mut want = vec![0.0f32; n_v * d];
        for tt in 0..t {
            let kf = v_idx[tt];
            for v in 0..n_v {
                let diff = v as f32 - kf;
                if 0.25f32 - diff * diff > 0.0f32 {
                    for c in 0..d {
                        want[v * d + c] += 2.0 * v_grad[tt * d + c];
                    }
                }
            }
        }

        // Plain CUDA launch (uses index_add_patch with atomicAdd)
        let prog_plain = Program::compile(&rt, &g, &[y], &[&v_idx, &v_grad]);
        assert!(
            prog_plain.program.kernels.iter().any(|k| k.source.contains("atomicAdd")),
            "expected index_add_patch to emit atomicAdd"
        );
        prog_plain.run(&rt);
        let got_plain = prog_plain.read(&rt, y);

        // Megakernel with dup=4 (would replicate 1-block scatter ~82x if buggy!)
        let mut prog_mega = Program::compile(&rt, &g, &[y], &[&v_idx, &v_grad]);
        let mut opts = MegaOpts::default();
        opts.dup = 4;
        let (launches, _, _) = prog_mega.megakernel(&rt, &opts, 0, 0);
        assert_eq!(launches, 1, "expected all stages fused into 1 megakernel");
        prog_mega.run(&rt);
        let got_mega = prog_mega.read(&rt, y);

        for i in 0..want.len() {
            assert!(
                (got_plain[i] - want[i]).abs() < 1e-4,
                "plain mismatch at {i}: {} vs {}",
                got_plain[i],
                want[i]
            );
            assert!(
                (got_mega[i] - want[i]).abs() < 1e-4,
                "mega mismatch at {i}: {} vs {}",
                got_mega[i],
                want[i]
            );
            assert!(
                (got_mega[i] - got_plain[i]).abs() < 1e-5,
                "mega vs plain mismatch at {i}: {} vs {}",
                got_mega[i],
                got_plain[i]
            );
        }
    }

    /// CUDA: the index add is taken when the gated coord reaches the sum
    /// through a reshape of its iota (an embedding backward after `[b, t]`
    /// beside the table's dims is flattened), and matches the dense sum.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_index_add_through_a_reshaped_iota() {
        use tang::Scalar;
        use tang_compile::tensor::{Arg, Monoid, View};
        let Some(rt) = Runtime::cuda() else { return };
        // out[v, c] = sum_r [v = idx[r]] * grad[r, c], v read from an iota
        // over [v, c, a, b] reshaped to [v, c, a·b]
        let (n_v, a, b, d) = (16, 4, 8, 8);
        let t = a * b;
        let mut g = TensorGraph::new();
        let idx = g.input(&[t]);
        let grad = g.input(&[t, d]);
        let iv4 = g.iota(&[n_v, d, a, b], 0);
        let iv = g.reshape(iv4, &[n_v, d, t]).unwrap();
        let scatter = g
            .comp(
                &[n_v, d],
                &[t],
                vec![
                    Arg { src: iv, view: View::pick(3, &[Some(0), Some(1), Some(2)]) },
                    Arg { src: idx, view: View::pick(3, &[Some(2)]) },
                    Arg { src: grad, view: View::pick(3, &[Some(2), Some(1)]) },
                ],
                Some(Monoid::sum()),
                |v| {
                    let diff = v[0] - v[1];
                    let cond = tang_expr::ExprId::from_f64(0.25) - diff * diff;
                    let gate = tang_expr::with_graph(|eg| {
                        let one = eg.lit(1.0);
                        let zero = eg.lit(0.0);
                        eg.select(cond, one, zero)
                    });
                    vec![gate * v[2]]
                },
            )
            .unwrap();
        let v_idx: Vec<f32> = (0..t).map(|i| ((i * 5 + 3) % n_v) as f32).collect();
        let v_grad: Vec<f32> = (0..t * d).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut want = vec![0.0f32; n_v * d];
        for r in 0..t {
            for c in 0..d {
                want[v_idx[r] as usize * d + c] += v_grad[r * d + c];
            }
        }
        let prog = Program::compile(&rt, &g, &[scatter], &[&v_idx, &v_grad]);
        assert!(
            prog.program.kernels.iter().any(|k| k.source.contains("atomicAdd")),
            "expected the index add through the reshaped iota"
        );
        prog.run(&rt);
        let got = prog.read(&rt, scatter);
        for i in 0..want.len() {
            assert!((got[i] - want[i]).abs() < 1e-4, "mismatch at {i}: {} vs {}", got[i], want[i]);
        }
    }

    /// CUDA: flash attention with an all-masked row must return 0 (finite),
    /// never uniform weights and never NaN.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_flash_all_masked_row_is_zero_not_nan() {
        use tang::Scalar;
        use tang_compile::tensor::{Dim, Monoid};
        let Some(rt) = Runtime::cuda() else { return };
        let (t, d) = (64, 64);
        let mut g = TensorGraph::new();
        let q = g.input(&[t, d]);
        let k = g.input(&[t, d]);
        let v = g.input(&[t, d]);
        let kt = g.transpose(k, &[1, 0]).unwrap();
        let raw_s = g.matmul(q, kt).unwrap();
        let raw_s = g
            .map(&[raw_s], |x| x[0] * tang_expr::ExprId::from_f64(0.125))
            .unwrap();
        // Mask: row 0 is completely masked (-1e30 for all j); rows i>=1 attend to j <= i.
        let qi = g.iota(&[t, t], 0);
        let kj = g.iota(&[t, t], 1);
        let masked_s = g
            .map(&[raw_s, qi, kj], |x| {
                let row_ok = x[1] - tang_expr::ExprId::from_f64(0.5);
                let causal_ok = x[1] - x[2] + tang_expr::ExprId::from_f64(0.5);
                tang_expr::with_graph(|eg| {
                    let m = eg.lit(-1e30);
                    let s1 = eg.select(causal_ok, x[0], m);
                    eg.select(row_ok, s1, m)
                })
            })
            .unwrap();
        let m = g.reduce(masked_s, 1, Monoid::max()).unwrap();
        let mb = g.broadcast(m, &[Dim::Fixed(t), Dim::Fixed(t)]).unwrap();
        let p = g.map(&[masked_s, mb], |x| (x[0] - x[1]).exp()).unwrap();
        let l = g.reduce(p, 1, Monoid::sum()).unwrap();
        let o = g.matmul(p, v).unwrap();
        let lb = g.broadcast(l, &[Dim::Fixed(t), Dim::Fixed(d)]).unwrap();
        let out = g.map(&[o, lb], |x| x[0] / x[1]).unwrap();
        let (cg, outs) = g.substitute_maps(&[out]);
        let (cg, outs) = cg.stabilize_softmax(&outs);
        let (cg, outs) = cg.eliminate_common(&outs);
        let (cg, outs) = cg.merge_siblings(&outs);
        let (cg, outs) = cg.relayout(&outs);
        let (cg, outs) = cg.merge_reduce_dims(&outs);
        let (mut cg, outs) = cg.split_reduce_dims(&outs);
        cg.schedule_auto(&outs);

        let vq: Vec<f32> = (0..t * d).map(|i| ((i as f32) * 0.11).sin() * 0.5).collect();
        let vk: Vec<f32> = (0..t * d).map(|i| ((i as f32) * 0.17).cos() * 0.5).collect();
        let vv: Vec<f32> = (0..t * d).map(|i| 1.0 + ((i as f32) * 0.23).sin() * 0.5).collect();
        let prog = Program::compile(&rt, &cg, &outs, &[&vq, &vk, &vv]);
        prog.run(&rt);
        let got = prog.read(&rt, outs[0]);
        // Row 0 is all-masked: every element must be 0.0 (not NaN, not uniform ~1.0)
        for c in 0..d {
            assert!(got[c].is_finite(), "row 0 col {c} is not finite: {}", got[c]);
            assert!(
                got[c].abs() < 1e-6,
                "row 0 col {c} should be 0 (not uniform), got {}",
                got[c]
            );
        }
        // Row 1 attends to keys 0..=1: verify it is finite and close to 1.0 (V is around 1.0)
        for c in 0..d {
            assert!(got[d + c].is_finite() && got[d + c] > 0.4, "row 1 col {c} = {}", got[d + c]);
        }
    }

    /// CUDA: FA-2 backward puts dQ in `k.writes` (not `k.reads`), orders
    /// `zk < k < dQ readers`, and multi-stream CUDA Graph matches non-graph
    /// and non-FA-2 reference.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_attn_bwd_dq_writes_and_graph_matches() {
        use tang::Scalar;
        use tang_compile::tensor::{Dim, Monoid};
        let Some(rt) = Runtime::cuda_capturable() else { return };
        let (t, d) = (128, 64);
        let mut g = TensorGraph::new();
        let q = g.input(&[t, d]);
        let k = g.input(&[t, d]);
        let v = g.input(&[t, d]);
        let g_out = g.input(&[t, d]);
        let kt = g.transpose(k, &[1, 0]).unwrap();
        let scores = g.matmul(q, kt).unwrap();
        let scores = g
            .map(&[scores], |x| x[0] * tang_expr::ExprId::from_f64(0.125))
            .unwrap();
        let m = g.reduce(scores, 1, Monoid::max()).unwrap();
        let mb = g.broadcast(m, &[Dim::Fixed(t), Dim::Fixed(t)]).unwrap();
        let p = g.map(&[scores, mb], |x| (x[0] - x[1]).exp()).unwrap();
        let l = g.reduce(p, 1, Monoid::sum()).unwrap();
        let o = g.matmul(p, v).unwrap();
        let lb = g.broadcast(l, &[Dim::Fixed(t), Dim::Fixed(d)]).unwrap();
        let out = g.map(&[o, lb], |x| x[0] / x[1]).unwrap();
        let prod = g.map(&[out, g_out], |x| x[0] * x[1]).unwrap();
        let loss = g.reduce(prod, 1, Monoid::sum()).unwrap();
        let loss = g.reduce(loss, 0, Monoid::sum()).unwrap();
        let grads = g.backward(loss, &[q, k, v]).unwrap();
        // Add a consumer reading dQ so we verify topo order + multi-stream hazard_deps
        let dq_scaled = g
            .map(&[grads[0]], |x| x[0] * tang_expr::ExprId::from_f64(2.0))
            .unwrap();
        let outs = vec![dq_scaled, grads[1], grads[2]];
        let (cg, outs) = g.substitute_maps(&outs);
        let (cg, outs) = cg.stabilize_softmax(&outs);
        let (cg, outs) = cg.eliminate_common(&outs);
        let (cg, outs) = cg.merge_siblings(&outs);
        let (cg, outs) = cg.relayout(&outs);
        let (cg, outs) = cg.merge_reduce_dims(&outs);
        let (mut cg, outs) = cg.split_reduce_dims(&outs);
        cg.schedule_auto(&outs);

        let vq: Vec<f32> = (0..t * d).map(|i| ((i as f32) * 0.13).sin() * 0.4).collect();
        let vk: Vec<f32> = (0..t * d).map(|i| ((i as f32) * 0.19).cos() * 0.4).collect();
        let vv: Vec<f32> = (0..t * d).map(|i| ((i as f32) * 0.29).sin() * 0.4).collect();
        let vg: Vec<f32> = (0..t * d).map(|i| ((i as f32) * 0.31).cos() * 0.4).collect();

        // Native program (with FA-2 backward)
        let wgsl_nat = cg.to_cuda(&outs);
        // Verify FA-2 kernel puts dQ in `writes` (not `reads`) and precedes every dQ reader
        let fa_idx = wgsl_nat
            .kernels
            .iter()
            .position(|k| k.source.contains("dqp = "))
            .expect("expected fused FA-2 backward kernel");
        let fa_k = &wgsl_nat.kernels[fa_idx];
        assert_eq!(fa_k.writes.len(), 1, "FA-2 kernel must declare dQ in writes");
        let dq_node = fa_k.writes[0];
        assert!(!fa_k.reads.contains(&dq_node), "dQ must not be in reads");
        let zk_idx = wgsl_nat
            .kernels
            .iter()
            .position(|k| k.node == dq_node)
            .expect("zero fill for dQ");
        assert!(zk_idx < fa_idx, "zero fill must precede FA-2 kernel");
        for (idx, kern) in wgsl_nat.kernels.iter().enumerate() {
            if kern.reads.contains(&dq_node) {
                assert!(idx > fa_idx, "dQ reader at {idx} precedes FA-2 kernel at {fa_idx}");
            }
        }

        let mut prog_nat = Program::new(&rt, wgsl_nat, &[&vq, &vk, &vv, &vg]);
        // Verify hazard_deps orders every dQ reader after FA-2 kernel (not just zero fill)
        let deps = prog_nat.hazard_deps();
        let fa_pos = prog_nat.order.iter().position(|&i| i == fa_idx).unwrap();
        let zk_pos = prog_nat.order.iter().position(|&i| i == zk_idx).unwrap();
        assert!(deps[fa_pos].contains(&zk_pos), "FA-2 must depend on dQ zero fill");
        for (pos, &ki) in prog_nat.order.iter().enumerate() {
            if prog_nat.program.kernels[ki].reads.contains(&dq_node) {
                assert!(deps[pos].contains(&fa_pos), "dQ reader at pos {pos} must depend on FA-2");
            }
        }

        // Plain run vs multi-stream CUDA Graph capture run
        prog_nat.run(&rt);
        let plain_out: Vec<Vec<f32>> = outs.iter().map(|&o| prog_nat.read(&rt, o)).collect();
        prog_nat.capture(&rt);
        prog_nat.run(&rt);
        let graph_out: Vec<Vec<f32>> = outs.iter().map(|&o| prog_nat.read(&rt, o)).collect();

        // Non-native reference (f32, no FA-2)
        let prog_ref = Program::new(&rt, cg.to_cuda_with(&outs, false), &[&vq, &vk, &vv, &vg]);
        prog_ref.run(&rt);
        let ref_out: Vec<Vec<f32>> = outs.iter().map(|&o| prog_ref.read(&rt, o)).collect();

        for (slot, name) in ["2*dQ", "dK", "dV"].iter().enumerate() {
            let mut max_ng = 0.0f32;
            let mut max_ref = 0.0f32;
            let mut ref_norm = 0.0f32;
            for i in 0..ref_out[slot].len() {
                max_ng = max_ng.max((graph_out[slot][i] - plain_out[slot][i]).abs());
                max_ref = max_ref.max((graph_out[slot][i] - ref_out[slot][i]).abs());
                ref_norm = ref_norm.max(ref_out[slot][i].abs());
            }
            assert!(
                max_ng <= 1e-4 * ref_norm.max(1e-6),
                "{name}: graph vs plain diff {max_ng} (norm {ref_norm})"
            );
            // FA-2 uses bf16 mma.sync internally (7-bit mantissa) over dP - D
            // cancellations, so allow bf16-level relative tolerance vs f32 ref
            assert!(
                max_ref <= 6e-2 * ref_norm.max(1e-6),
                "{name}: graph vs f32 ref diff {max_ref} (norm {ref_norm})"
            );
        }
    }

    /// CUDA: a chain of kernels fused into persistent segments
    /// (`Program::megakernel`), whole and split at big kernels, gives the
    /// same bits as launching them one by one, and stays correct across
    /// runs (the barrier state resets itself).
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_shared_context_runs_on_callers_stream() {
        use cudarc::driver::CudaContext;
        if !CudaDevice::has_nvrtc() {
            return;
        }
        let Ok(ctx) = std::panic::catch_unwind(|| CudaContext::new(0)).map(|r| r.ok()) else {
            return;
        };
        let Some(ctx) = ctx else { return };
        // the caller's context and stream, as phyz-gpu would own them
        let stream = ctx.new_stream().unwrap();
        let rt = Runtime::cuda_from_stream(ctx.clone(), stream.clone()).unwrap();
        let d = rt.cuda_device().unwrap();
        assert!(std::sync::Arc::ptr_eq(&d.ctx, &ctx));
        assert!(std::sync::Arc::ptr_eq(&d.stream, &stream));
        let mut g = TensorGraph::new();
        let a = g.input(&[16, 8]);
        let b = g.input(&[8, 4]);
        let out = g.matmul(a, b).unwrap();
        let va: Vec<f32> = (0..128).map(|i| i as f32 * 0.01).collect();
        let vb: Vec<f32> = (0..32).map(|i| 1.0 - i as f32 * 0.03).collect();
        let p = Program::compile(&rt, &g, &[out], &[&va, &vb]);
        p.run(&rt);
        // the caller takes the result device-to-device on its own stream
        let res = p.cuda_slice(out).unwrap();
        let copy = stream.clone_dtod(&res.slice(0..64)).unwrap();
        let got = stream.clone_dtoh(&copy).unwrap();
        assert_eq!(got, p.read(&rt, out));
        for i in 0..16 {
            for j in 0..4 {
                let want: f32 = (0..8).map(|k| va[i * 8 + k] * vb[k * 4 + j]).sum();
                assert!((got[i * 4 + j] - want).abs() < 1e-4, "{i},{j}");
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_megakernel_matches_launches() {
        use tang_compile::tensor::cuda_mega::MegaOpts;
        let Some(rt) = Runtime::cuda() else { return };
        let mut g = TensorGraph::new();
        let a = g.input(&[64, 32]);
        let b = g.input(&[32, 48]);
        let c = g.input(&[48, 40]);
        let ab = g.matmul(a, b).unwrap();
        let abc = g.matmul(ab, c).unwrap();
        let ct = g.transpose(c, &[1, 0]).unwrap();
        let out = g.matmul(abc, ct).unwrap();
        let (g, outs) = g.substitute_maps(&[out]);
        let fill = |n: usize, k: f32| {
            (0..n)
                .map(|i| (i as f32 * k).sin() * 0.5)
                .collect::<Vec<f32>>()
        };
        let (va, vb, vc) = (
            fill(64 * 32, 0.37),
            fill(32 * 48, 0.11),
            fill(48 * 40, 0.73),
        );
        // the decode lowering: warp kernels, the kind a megakernel fuses
        let lower = || {
            let dp = g.to_cuda_decode(
                &outs,
                &tang_compile::tensor::cuda_gemv::DecodeOpts::default(),
            );
            Program::new(&rt, dp.program, &[&va, &vb, &vc])
        };
        let want = {
            let p = lower();
            p.run(&rt);
            p.read(&rt, outs[0])
        };
        // all fused; then cap at the smallest grid, so only that kernel is
        // small enough and nothing fuses (a run of one stays a launch). The
        // cap comes from the lowering, so grid changes there don't break it.
        let grids: Vec<u32> = {
            let p = lower();
            p.program
                .kernels
                .iter()
                .map(|k| k.count.div_ceil(k.workgroup_size))
                .collect()
        };
        let smallest = *grids.iter().min().unwrap();
        assert!(grids.len() >= 2, "grids {grids:?}");
        assert_eq!(
            grids.iter().filter(|&&b| b == smallest).count(),
            1,
            "grids {grids:?}"
        );
        for (max_blocks, fused) in [(0, 1), (smallest, grids.len())] {
            let mut p = lower();
            let (launches, phases, _) = p.megakernel(&rt, &MegaOpts::default(), 0, max_blocks);
            assert_eq!(launches, fused, "max_blocks {max_blocks}");
            assert_eq!(phases > 0, fused == 1);
            for _ in 0..3 {
                p.run(&rt);
                assert_eq!(p.read(&rt, outs[0]), want, "max_blocks {max_blocks}");
            }
        }
    }

    /// CUDA: f16 and bf16 storage (inputs, an intermediate and the
    /// output, with a half accumulator) matches the emulator.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_half_storage_matches_emulation() {
        use tang::Scalar;
        use tang_compile::tensor::Precision;
        use tang_expr::ExprId;
        let Some(rt) = Runtime::cuda() else { return };
        for f in [Format::F16, Format::BF16] {
            let mut g = TensorGraph::new();
            let a = g.input(&[37, 29]);
            let b = g.input(&[29, 23]);
            let c = g.matmul(a, b).unwrap();
            let d = g
                .map(&[c], |v| {
                    v[0] * ExprId::from_f64(0.5) + ExprId::from_f64(1.0)
                })
                .unwrap();
            let (mut g, outs) = g.substitute_maps(&[d]);
            g.schedule_auto(&outs);
            let d = outs[0];
            let full = Precision {
                storage: f,
                accum: f,
                operand: Format::F32,
            };
            for t in [a, b] {
                g.set_precision(t, Precision::storage(f));
            }
            g.set_precision(d, full);
            let av: Vec<f32> = (0..37 * 29)
                .map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6)
                .collect();
            let bv: Vec<f32> = (0..29 * 23)
                .map(|i| ((i * 5) % 11) as f32 * 0.1 - 0.5)
                .collect();
            let p = Program::compile(&rt, &g, &[d], &[&av, &bv]);
            assert!(p.program.buffers.iter().any(|b| b.format == f));
            p.run(&rt);
            let got = p.read(&rt, d);
            let want = g.eval_emulated(
                &[
                    av.iter().map(|&x| x as f64).collect(),
                    bv.iter().map(|&x| x as f64).collect(),
                ],
                &[d],
            );
            let scale = want[0].iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let ulp = if f == Format::F16 { 1e-3 } else { 8e-3 };
            for (x, y) in got.iter().zip(&want[0]) {
                assert!(
                    ((*x as f64) - y).abs() <= 4.0 * ulp * scale,
                    "{f:?}: {x} vs {y}"
                );
            }
        }
    }

    /// CUDA: a matmul whose operands are f16 (bf16) runs on m16n8k16
    /// fragments in every block shape and matches the emulator (fp32
    /// accumulation, the output stored in the operands' format or f32);
    /// with an f32 B operand too (converted while staging).
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_half_mma_matches_emulation() {
        use tang_compile::tensor::{cuda::MMA_SHAPES, Precision};
        let Some(rt) = Runtime::cuda() else { return };
        for f in [Format::F16, Format::BF16] {
            for (out_f, b_f) in [(Format::F32, f), (f, f), (Format::F32, Format::F32)] {
                let (m, k, n) = (200, 136, 72);
                let mut g = TensorGraph::new();
                let a = g.input(&[m, k]);
                let b = g.input(&[k, n]);
                let c = g.matmul(a, b).unwrap();
                let (mut g, outs) = g.substitute_maps(&[c]);
                g.schedule_auto(&outs);
                let c = outs[0];
                for (t, tf) in [(a, f), (b, b_f)] {
                    g.set_precision(t, Precision::storage(tf));
                }
                g.set_precision(c, Precision::storage(out_f));
                let av: Vec<f32> = (0..m * k)
                    .map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6)
                    .collect();
                let bv: Vec<f32> = (0..k * n)
                    .map(|i| ((i * 5) % 11) as f32 * 0.1 - 0.5)
                    .collect();
                let want = g.eval_emulated(
                    &[
                        av.iter().map(|&x| x as f64).collect(),
                        bv.iter().map(|&x| x as f64).collect(),
                    ],
                    &[c],
                );
                let scale = want[0].iter().fold(0.0f64, |m, x| m.max(x.abs()));
                for v in 0..MMA_SHAPES.len() {
                    let program = g.to_cuda_variant(&[c], Some(v));
                    assert!(
                        program.kernels[0].source.contains("m16n8k16"),
                        "{f:?} variant {v} is not on half mma"
                    );
                    let p = Program::new(&rt, program, &[&av, &bv]);
                    p.run(&rt);
                    let got = p.read(&rt, c);
                    // a mixed tile rounds its f32 operand to the format (the
                    // emulator does not)
                    let tol = if out_f == Format::F32 && b_f == f {
                        1e-5
                    } else if f == Format::F16 {
                        1e-3
                    } else {
                        8e-3
                    };
                    let err = got
                        .iter()
                        .zip(&want[0])
                        .map(|(x, y)| ((*x as f64) - y).abs())
                        .fold(0.0, f64::max);
                    assert!(
                        err <= tol * scale,
                        "{f:?}/{b_f:?}/{out_f:?} v{v}: err {err:e}"
                    );
                }
            }
        }
    }

    /// CUDA: half tiles over transposed operands (B stored [n, k] like a
    /// weight, A stored [k, m] like a weight gradient's activation) are
    /// staged in their native m16n8k16 layouts and match the emulator.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_half_mma_layouts() {
        use tang_compile::tensor::{cuda::MMA_SHAPES, Precision};
        let Some(rt) = Runtime::cuda() else { return };
        let (m, k, n) = (136, 200, 72);
        for (ta, tb) in [(false, true), (true, false), (true, true)] {
            for (f, b_f) in [
                (Format::F16, Format::F16),
                (Format::BF16, Format::BF16),
                (Format::F16, Format::F32),
            ] {
                let mut g = TensorGraph::new();
                let a_shape = if ta { [k, m] } else { [m, k] };
                let a_in = g.input(&a_shape);
                let b_shape = if tb { [n, k] } else { [k, n] };
                let b_in = g.input(&b_shape);
                let a = if ta {
                    g.transpose(a_in, &[1, 0]).unwrap()
                } else {
                    a_in
                };
                let b = if tb {
                    g.transpose(b_in, &[1, 0]).unwrap()
                } else {
                    b_in
                };
                let c = g.matmul(a, b).unwrap();
                let (mut g, outs) = g.substitute_maps(&[c]);
                g.schedule_auto(&outs);
                let c = outs[0];
                g.set_precision(a_in, Precision::storage(f));
                g.set_precision(b_in, Precision::storage(b_f));
                let av: Vec<f32> = (0..m * k)
                    .map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6)
                    .collect();
                let bv: Vec<f32> = (0..k * n)
                    .map(|i| ((i * 5) % 11) as f32 * 0.1 - 0.5)
                    .collect();
                let want = g.eval_emulated(
                    &[
                        av.iter().map(|&x| x as f64).collect(),
                        bv.iter().map(|&x| x as f64).collect(),
                    ],
                    &[c],
                );
                let scale = want[0].iter().fold(0.0f64, |m, x| m.max(x.abs()));
                let tol = if b_f == f { 1e-5 } else { 1e-3 };
                for v in 0..MMA_SHAPES.len() {
                    let program = g.to_cuda_variant(&[c], Some(v));
                    assert!(
                        program.kernels[0].source.contains("m16n8k16"),
                        "{ta}/{tb} {f:?} variant {v} is not on half mma"
                    );
                    let p = Program::new(&rt, program, &[&av, &bv]);
                    p.run(&rt);
                    let got = p.read(&rt, c);
                    let err = got
                        .iter()
                        .zip(&want[0])
                        .map(|(x, y)| ((*x as f64) - y).abs())
                        .fold(0.0, f64::max);
                    assert!(
                        err <= tol * scale,
                        "{ta}/{tb} {f:?}/{b_f:?} v{v}: err {err:e}"
                    );
                }
            }
        }
    }
}
