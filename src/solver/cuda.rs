use std::mem::size_of;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DeviceRepr, DriverError,
    LaunchConfig, PinnedHostSlice, PushKernelArg, ValidAsZeroBits,
};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};
use rayon::prelude::*;

use crate::octree::{NO_CHILD, Octree};
use crate::parallel::{current_num_threads, run_in_pool};
use crate::solver::fmm::{
    Complex, build_multipoles_full, collect_task_roots, finish_downward_and_l2p, fmm_mac,
    harmonic_idx, num_coeffs,
};
use crate::types::{ForceResult, GravitySolver, Particles, SimParams, Vec3};

const KERNEL_SRC: &str = include_str!("../../cuda/nbody_kernels.cu");
const DIRECT_BLOCK_SIZE: u32 = 128;
const BH_BLOCK_SIZE: u32 = 128;
const P2P_BLOCK_SIZE: u32 = 128;
const M2L_BLOCK_SIZE: u32 = 128;
const M2L_WARPS_PER_BLOCK: u32 = 4;
const PARALLEL_THRESHOLD: usize = 8_192;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Numerical precision mode for CUDA GPU gravity kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuPrecision {
    /// Automatically pick `Fp64` on high-FP64 GPUs (A100/H100/B200) and `DoubleFp32`
    /// emulation on consumer GPUs with weak FP64 (e.g. RTX 30/40/50 series).
    Auto,
    /// Native IEEE-754 double precision (`double`).
    Fp64,
    /// Double-FP32 (Dekker-Knuth double-single) ~46-48 bit precision using pure FP32 FMA units.
    DoubleFp32,
    /// Native single precision (`float`) for maximum speed.
    Fp32,
}

/// Hardware summary reported by the active CUDA device.
#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub compute_capability: (i32, i32),
    pub total_mem_bytes: usize,
    /// Number of streaming multiprocessors (SMs) on the GPU.
    pub sm_count: i32,
    /// Hardware FP32:FP64 throughput ratio (`2` on datacenter GPUs, `32`-`64` on GeForce).
    pub fp32_to_fp64_ratio: i32,
    /// Precision selected by `GpuPrecision::Auto`.
    pub recommended_precision: GpuPrecision,
}

/// Per-phase wall-clock breakdown (milliseconds) for profiling CUDA gravity solvers.
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuPhaseTimings {
    /// Octree construction time.
    pub tree_build_ms: f64,
    /// Host preparation: coordinate scaling, multipole upward pass, CSR list build, packing.
    pub cpu_pre_ms: f64,
    /// Host-to-device DMA transfers (and device buffer growth).
    pub h2d_ms: f64,
    /// Primary GPU kernel execution time (Direct, BH, or FMM P2P).
    pub gpu_kernel_ms: f64,
    /// Secondary GPU kernel execution time (FMM M2L).
    pub gpu_kernel2_ms: f64,
    /// Device-to-host DMA transfers.
    pub d2h_ms: f64,
    /// Host post-processing: downward L2L+L2P, rescaling, and scatter back to original order.
    pub cpu_post_ms: f64,
    /// Total end-to-end wall-clock time.
    pub total_ms: f64,
}

/// 8-byte aligned Double-FP32 pair matching CUDA `struct __align__(8) df32 { float hi, lo; }`.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, Default)]
pub struct Df32 {
    pub hi: f32,
    pub lo: f32,
}

impl Df32 {
    #[inline]
    pub fn from_f64(x: f64) -> Self {
        let hi = x as f32;
        let lo = (x - hi as f64) as f32;
        Self { hi, lo }
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        self.hi as f64 + self.lo as f64
    }
}

unsafe impl DeviceRepr for Df32 {}
unsafe impl ValidAsZeroBits for Df32 {}

/// Packed 4-element particle/monopole record matching CUDA `Body4<T>` for 128-bit LDG loads.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct Body4<T> {
    x: T,
    y: T,
    z: T,
    m: T,
}

unsafe impl<T: DeviceRepr> DeviceRepr for Body4<T> {}
unsafe impl<T: ValidAsZeroBits> ValidAsZeroBits for Body4<T> {}

/// Packed 4-element force/potential output record matching CUDA `Out4<T>`.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct Out4<T> {
    ax: T,
    ay: T,
    az: T,
    pot: T,
}

unsafe impl<T: DeviceRepr> DeviceRepr for Out4<T> {}
unsafe impl<T: ValidAsZeroBits> ValidAsZeroBits for Out4<T> {}

/// 16-byte Barnes-Hut node metadata for fp32/df32 rope traversal (1x 128-bit load).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct BhNodeMetaF32 {
    start: i32,
    end: i32,
    subtree_end: i32,
    size2: f32,
}

unsafe impl DeviceRepr for BhNodeMetaF32 {}
unsafe impl ValidAsZeroBits for BhNodeMetaF32 {}

/// 32-byte Barnes-Hut node metadata for fp64 rope traversal (2x 128-bit loads).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct BhNodeMetaF64 {
    size2: f64,
    start: i32,
    end: i32,
    subtree_end: i32,
    _pad0: i32,
    _pad1: i32,
    _pad2: i32,
}

unsafe impl DeviceRepr for BhNodeMetaF64 {}
unsafe impl ValidAsZeroBits for BhNodeMetaF64 {}

/// 16-byte FMM P2P work tile (up to 32 target particles from one leaf).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct P2pTile {
    start: i32,
    end: i32,
    leaf: i32,
    _pad: i32,
}

unsafe impl DeviceRepr for P2pTile {}
unsafe impl ValidAsZeroBits for P2pTile {}

/// Packed complex coefficient matching CUDA `Complex2<T>` for single 64/128-bit loads.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct Complex2<T> {
    re: T,
    im: T,
}

unsafe impl<T: DeviceRepr> DeviceRepr for Complex2<T> {}
unsafe impl<T: ValidAsZeroBits> ValidAsZeroBits for Complex2<T> {}

const _: () = assert!(size_of::<Body4<f32>>() == 16);
const _: () = assert!(size_of::<Body4<Df32>>() == 32);
const _: () = assert!(size_of::<Body4<f64>>() == 32);
const _: () = assert!(size_of::<Out4<f32>>() == 16);
const _: () = assert!(size_of::<Out4<Df32>>() == 32);
const _: () = assert!(size_of::<Out4<f64>>() == 32);
const _: () = assert!(size_of::<Complex2<f32>>() == 8);
const _: () = assert!(size_of::<Complex2<Df32>>() == 16);
const _: () = assert!(size_of::<Complex2<f64>>() == 16);
const _: () = assert!(size_of::<BhNodeMetaF32>() == 16);
const _: () = assert!(size_of::<BhNodeMetaF64>() == 32);
const _: () = assert!(size_of::<P2pTile>() == 16);

/// Generic GPU scalar abstraction eliminating fp64 / df32 / fp32 boilerplate on the Rust side.
trait GpuScalar: DeviceRepr + ValidAsZeroBits + Copy + Default + Send + Sync + 'static {
    type MacScalar: DeviceRepr + ValidAsZeroBits + Copy + Default + Send + Sync + 'static;
    type BhMeta: DeviceRepr + ValidAsZeroBits + Copy + Default + Send + Sync + 'static;

    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn mac_from_f64(v: f64) -> Self::MacScalar;
    fn make_bh_meta(start: i32, end: i32, subtree_end: i32, size2: f64) -> Self::BhMeta;

    fn direct_fn(rt: &CudaRuntime) -> &CudaFunction;
    fn direct_reduce_fn(rt: &CudaRuntime) -> &CudaFunction;
    fn bh_fn(rt: &CudaRuntime) -> &CudaFunction;
    fn p2p_fn(rt: &CudaRuntime) -> &CudaFunction;
    fn m2l_p6_fn(rt: &CudaRuntime) -> &CudaFunction;
    fn m2l_p10_fn(rt: &CudaRuntime) -> &CudaFunction;
}

impl GpuScalar for f64 {
    type MacScalar = f64;
    type BhMeta = BhNodeMetaF64;
    #[inline]
    fn from_f64(v: f64) -> Self { v }
    #[inline]
    fn to_f64(self) -> f64 { self }
    #[inline]
    fn mac_from_f64(v: f64) -> f64 { v }
    #[inline]
    fn make_bh_meta(start: i32, end: i32, subtree_end: i32, size2: f64) -> BhNodeMetaF64 {
        BhNodeMetaF64 {
            size2,
            start,
            end,
            subtree_end,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }
    fn direct_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_direct_fp64 }
    fn direct_reduce_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_direct_reduce_fp64 }
    fn bh_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_bh_fp64 }
    fn p2p_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_p2p_fp64 }
    fn m2l_p6_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_m2l_p6_fp64 }
    fn m2l_p10_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_m2l_p10_fp64 }
}

impl GpuScalar for Df32 {
    type MacScalar = f32;
    type BhMeta = BhNodeMetaF32;
    #[inline]
    fn from_f64(v: f64) -> Self { Df32::from_f64(v) }
    #[inline]
    fn to_f64(self) -> f64 { self.to_f64() }
    #[inline]
    fn mac_from_f64(v: f64) -> f32 { v as f32 }
    #[inline]
    fn make_bh_meta(start: i32, end: i32, subtree_end: i32, size2: f64) -> BhNodeMetaF32 {
        BhNodeMetaF32 {
            start,
            end,
            subtree_end,
            size2: size2 as f32,
        }
    }
    fn direct_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_direct_df32 }
    fn direct_reduce_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_direct_reduce_df32 }
    fn bh_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_bh_df32 }
    fn p2p_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_p2p_df32 }
    fn m2l_p6_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_m2l_p6_df32 }
    fn m2l_p10_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_m2l_p10_df32 }
}

impl GpuScalar for f32 {
    type MacScalar = f32;
    type BhMeta = BhNodeMetaF32;
    #[inline]
    fn from_f64(v: f64) -> Self { v as f32 }
    #[inline]
    fn to_f64(self) -> f64 { self as f64 }
    #[inline]
    fn mac_from_f64(v: f64) -> f32 { v as f32 }
    #[inline]
    fn make_bh_meta(start: i32, end: i32, subtree_end: i32, size2: f64) -> BhNodeMetaF32 {
        BhNodeMetaF32 {
            start,
            end,
            subtree_end,
            size2: size2 as f32,
        }
    }
    fn direct_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_direct_fp32 }
    fn direct_reduce_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_direct_reduce_fp32 }
    fn bh_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_bh_fp32 }
    fn p2p_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_p2p_fp32 }
    fn m2l_p6_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_m2l_p6_fp32 }
    fn m2l_p10_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_m2l_p10_fp32 }
}

#[inline]
fn nearest_pow2(v: f64) -> f64 {
    2.0_f64.powi(v.max(1e-30).log2().round() as i32)
}

/// Ensure a cached page-locked (pinned, CPU-cached) host buffer has at least `len` elements.
fn ensure_pinned<'a, T: DeviceRepr + ValidAsZeroBits>(
    ctx: &Arc<CudaContext>,
    slot: &'a mut Option<PinnedHostSlice<T>>,
    len: usize,
) -> &'a mut [T] {
    let cap = len.max(1);
    let need_alloc = match slot.as_ref() {
        Some(buf) => buf.len() < cap,
        None => true,
    };
    if need_alloc {
        // Flag 0 = standard CPU-cached pinned memory (fast for both CPU reads and PCIe DMA).
        *slot = Some(unsafe { ctx.alloc_pinned_with_flags::<T>(cap, 0) }.unwrap());
    }
    &mut slot.as_mut().unwrap().as_mut_slice().unwrap()[..len]
}

/// Ensure a cached device buffer has at least `len` elements without zero-filling it.
fn ensure_device_uninit<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    slot: &mut Option<CudaSlice<T>>,
    len: usize,
) {
    let cap = len.max(1);
    if let Some(buf) = slot.as_ref()
        && buf.len() >= cap
    {
        return;
    }
    *slot = Some(unsafe { stream.alloc::<T>(cap) }.unwrap());
}

/// Upload `data` (ideally backed by pinned host memory) into a cached device buffer.
fn ensure_upload<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    slot: &mut Option<CudaSlice<T>>,
    data: &[T],
) {
    let len = data.len();
    ensure_device_uninit(stream, slot, len);
    if len > 0 {
        let mut view = slot.as_mut().unwrap().slice_mut(0..len);
        stream.memcpy_htod(data, &mut view).unwrap();
    }
}

/// Download `len` elements from `d_buf` into a cached pinned host slice.
fn download_into_pinned<'a, T: DeviceRepr + ValidAsZeroBits>(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    d_buf: &CudaSlice<T>,
    h_slot: &'a mut Option<PinnedHostSlice<T>>,
    len: usize,
) -> &'a [T] {
    let dst = ensure_pinned(ctx, h_slot, len);
    if len > 0 {
        stream.memcpy_dtoh(&d_buf.slice(0..len), dst).unwrap();
    }
    dst
}

fn fill_bodies_shifted_scaled<T: GpuScalar>(
    dst: &mut [Body4<T>],
    x: &[f64],
    y: &[f64],
    z: &[f64],
    m: &[f64],
    center: Vec3,
    inv_scale: f64,
) {
    let cx = center.x;
    let cy = center.y;
    let cz = center.z;
    if dst.len() >= PARALLEL_THRESHOLD {
        dst.par_iter_mut().enumerate().for_each(|(i, b)| {
            *b = Body4 {
                x: T::from_f64((x[i] - cx) * inv_scale),
                y: T::from_f64((y[i] - cy) * inv_scale),
                z: T::from_f64((z[i] - cz) * inv_scale),
                m: T::from_f64(m[i]),
            };
        });
    } else {
        for (i, b) in dst.iter_mut().enumerate() {
            *b = Body4 {
                x: T::from_f64((x[i] - cx) * inv_scale),
                y: T::from_f64((y[i] - cy) * inv_scale),
                z: T::from_f64((z[i] - cz) * inv_scale),
                m: T::from_f64(m[i]),
            };
        }
    }
}

fn unpack_out4_to_force_result<T: GpuScalar>(
    src: &[Out4<T>],
    acc_scale: f64,
    pot_scale: f64,
) -> ForceResult {
    let n = src.len();
    if n >= PARALLEL_THRESHOLD {
        let mut ax = vec![0.0; n];
        let mut ay = vec![0.0; n];
        let mut az = vec![0.0; n];
        let mut potential = vec![0.0; n];
        ax.par_iter_mut()
            .zip(ay.par_iter_mut())
            .zip(az.par_iter_mut())
            .zip(potential.par_iter_mut())
            .zip(src.par_iter())
            .for_each(|((((ox, oy), oz), op), o)| {
                *ox = o.ax.to_f64() * acc_scale;
                *oy = o.ay.to_f64() * acc_scale;
                *oz = o.az.to_f64() * acc_scale;
                *op = o.pot.to_f64() * pot_scale;
            });
        ForceResult {
            ax,
            ay,
            az,
            potential,
        }
    } else {
        let mut ax = Vec::with_capacity(n);
        let mut ay = Vec::with_capacity(n);
        let mut az = Vec::with_capacity(n);
        let mut potential = Vec::with_capacity(n);
        for o in src {
            ax.push(o.ax.to_f64() * acc_scale);
            ay.push(o.ay.to_f64() * acc_scale);
            az.push(o.az.to_f64() * acc_scale);
            potential.push(o.pot.to_f64() * pot_scale);
        }
        ForceResult {
            ax,
            ay,
            az,
            potential,
        }
    }
}

/// Shared CUDA context, default stream, and compiled kernel module.
pub struct CudaRuntime {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub module: Arc<CudaModule>,
    pub info: GpuDeviceInfo,

    f_direct_fp64: CudaFunction,
    f_direct_df32: CudaFunction,
    f_direct_fp32: CudaFunction,
    f_direct_reduce_fp64: CudaFunction,
    f_direct_reduce_df32: CudaFunction,
    f_direct_reduce_fp32: CudaFunction,

    f_bh_fp64: CudaFunction,
    f_bh_df32: CudaFunction,
    f_bh_fp32: CudaFunction,

    f_p2p_fp64: CudaFunction,
    f_p2p_df32: CudaFunction,
    f_p2p_fp32: CudaFunction,

    f_m2l_p6_fp64: CudaFunction,
    f_m2l_p6_df32: CudaFunction,
    f_m2l_p6_fp32: CudaFunction,
    f_m2l_p10_fp64: CudaFunction,
    f_m2l_p10_df32: CudaFunction,
    f_m2l_p10_fp32: CudaFunction,
}

impl CudaRuntime {
    /// Initialize CUDA device `ordinal` and compile all N-body kernels.
    pub fn new(ordinal: usize) -> Result<Arc<Self>, String> {
        let ctx = CudaContext::new(ordinal)
            .map_err(|e| format!("failed to initialize CUDA device {ordinal}: {e}"))?;
        let stream = ctx.default_stream();

        let name = ctx.name().unwrap_or_else(|_| format!("CUDA Device {ordinal}"));
        let compute_capability = ctx.compute_capability().unwrap_or((0, 0));
        let total_mem_bytes = ctx.total_mem().unwrap_or(0);
        let sm_count = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .unwrap_or(64);
        let fp32_to_fp64_ratio = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO)
            .unwrap_or(32);

        let recommended_precision = if fp32_to_fp64_ratio > 4 {
            GpuPrecision::DoubleFp32
        } else {
            GpuPrecision::Fp64
        };

        let module = compile_and_load_module(&ctx, compute_capability)?;
        let load = |sym: &str| {
            module
                .load_function(sym)
                .map_err(|e| format!("failed to load CUDA kernel '{sym}': {e}"))
        };

        Ok(Arc::new(Self {
            f_direct_fp64: load("direct_fp64")?,
            f_direct_df32: load("direct_df32")?,
            f_direct_fp32: load("direct_fp32")?,
            f_direct_reduce_fp64: load("direct_reduce_fp64")?,
            f_direct_reduce_df32: load("direct_reduce_df32")?,
            f_direct_reduce_fp32: load("direct_reduce_fp32")?,
            f_bh_fp64: load("barnes_hut_fp64")?,
            f_bh_df32: load("barnes_hut_df32")?,
            f_bh_fp32: load("barnes_hut_fp32")?,
            f_p2p_fp64: load("fmm_p2p_fp64")?,
            f_p2p_df32: load("fmm_p2p_df32")?,
            f_p2p_fp32: load("fmm_p2p_fp32")?,
            f_m2l_p6_fp64: load("fmm_m2l_p6_fp64")?,
            f_m2l_p6_df32: load("fmm_m2l_p6_df32")?,
            f_m2l_p6_fp32: load("fmm_m2l_p6_fp32")?,
            f_m2l_p10_fp64: load("fmm_m2l_p10_fp64")?,
            f_m2l_p10_df32: load("fmm_m2l_p10_df32")?,
            f_m2l_p10_fp32: load("fmm_m2l_p10_fp32")?,
            ctx,
            stream,
            module,
            info: GpuDeviceInfo {
                ordinal,
                name,
                compute_capability,
                total_mem_bytes,
                sm_count,
                fp32_to_fp64_ratio,
                recommended_precision,
            },
        }))
    }

    #[inline]
    pub fn resolve_precision(&self, requested: GpuPrecision) -> GpuPrecision {
        match requested {
            GpuPrecision::Auto => self.info.recommended_precision,
            other => other,
        }
    }
}

fn parse_cuda_version_dir(name: &str) -> (u32, u32) {
    let ver = name.strip_prefix("cuda-").unwrap_or("");
    let mut parts = ver.split('.');
    let major = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    let minor = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    (major, minor)
}

struct TempFilesGuard(Vec<PathBuf>);

impl Drop for TempFilesGuard {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Compile `KERNEL_SRC` via NVRTC first; if the system's default `libnvrtc` emits a PTX
/// version newer than the installed NVIDIA driver (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`),
/// fall back to compiling a native CUBIN using a driver-compatible `nvcc`.
fn compile_and_load_module(
    ctx: &Arc<CudaContext>,
    cc: (i32, i32),
) -> Result<Arc<CudaModule>, String> {
    let mut nvrtc_opts = CompileOptions {
        name: Some("nbody_kernels.cu".into()),
        ..Default::default()
    };
    if cc.0 > 0 {
        nvrtc_opts
            .options
            .push(format!("--gpu-architecture=compute_{}{}", cc.0, cc.1));
    }

    let nvrtc_err = match compile_ptx_with_opts(KERNEL_SRC, nvrtc_opts) {
        Ok(ptx) => match ctx.load_module(ptx) {
            Ok(m) => return Ok(m),
            Err(DriverError(e)) => format!("NVRTC PTX load failed ({e:?})"),
        },
        Err(e) => format!("NVRTC compilation failed ({e})"),
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/usr/local") {
        let mut cuda_dirs: Vec<((u32, u32), PathBuf)> = entries
            .flatten()
            .map(|e| e.path())
            .filter_map(|p| {
                let name = p.file_name()?.to_str()?;
                if name.starts_with("cuda-") {
                    Some((parse_cuda_version_dir(name), p))
                } else {
                    None
                }
            })
            .collect();
        cuda_dirs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        for (_, dir) in cuda_dirs {
            let nvcc = dir.join("bin/nvcc");
            if nvcc.is_file() {
                candidates.push(nvcc);
            }
        }
    }
    candidates.push(PathBuf::from("nvcc"));

    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let cu_path = tmp_dir.join(format!("nbody_kernels_{pid}_{seq}.cu"));
    let cubin_path = tmp_dir.join(format!("nbody_kernels_{pid}_{seq}.cubin"));
    let _cleanup = TempFilesGuard(vec![cu_path.clone(), cubin_path.clone()]);

    std::fs::write(&cu_path, KERNEL_SRC)
        .map_err(|e| format!("{nvrtc_err}; failed to write temp .cu: {e}"))?;

    let mut last_err = nvrtc_err;
    for nvcc in candidates {
        let mut cmd = Command::new(&nvcc);
        cmd.arg("--cubin").arg("-O3");
        if cc.0 > 0 {
            cmd.arg(format!("-arch=sm_{}{}", cc.0, cc.1));
        }
        let Ok(out) = cmd.arg(&cu_path).arg("-o").arg(&cubin_path).output() else {
            continue;
        };
        if !out.status.success() {
            last_err = format!(
                "{} failed: {}",
                nvcc.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            );
            continue;
        }
        let Ok(bytes) = std::fs::read(&cubin_path) else {
            continue;
        };
        match ctx.load_module(Ptx::from_binary(bytes)) {
            Ok(module) => return Ok(module),
            Err(e) => last_err = format!("{} cubin load failed: {e}", nvcc.display()),
        }
    }

    Err(last_err)
}

// =============================================================================
// 1. GPU Direct O(N^2) 2D Split-K Shared-Memory Tiled Solver
// =============================================================================

struct DirectBuffers<T> {
    h_bodies: Option<PinnedHostSlice<Body4<T>>>,
    h_out: Option<PinnedHostSlice<Out4<T>>>,
    d_bodies: Option<CudaSlice<Body4<T>>>,
    d_partial: Option<CudaSlice<Out4<T>>>,
    d_out: Option<CudaSlice<Out4<T>>>,
}

impl<T> Default for DirectBuffers<T> {
    fn default() -> Self {
        Self {
            h_bodies: None,
            h_out: None,
            d_bodies: None,
            d_partial: None,
            d_out: None,
        }
    }
}

#[derive(Default)]
enum DirectCache {
    #[default]
    Empty,
    Fp64(DirectBuffers<f64>),
    Df32(DirectBuffers<Df32>),
    Fp32(DirectBuffers<f32>),
}

trait HasDirectCache: GpuScalar {
    fn direct_buffers(cache: &mut DirectCache) -> &mut DirectBuffers<Self>;
}

impl HasDirectCache for f64 {
    fn direct_buffers(cache: &mut DirectCache) -> &mut DirectBuffers<Self> {
        if !matches!(cache, DirectCache::Fp64(_)) {
            *cache = DirectCache::Fp64(DirectBuffers::default());
        }
        match cache {
            DirectCache::Fp64(b) => b,
            _ => unreachable!(),
        }
    }
}

impl HasDirectCache for Df32 {
    fn direct_buffers(cache: &mut DirectCache) -> &mut DirectBuffers<Self> {
        if !matches!(cache, DirectCache::Df32(_)) {
            *cache = DirectCache::Df32(DirectBuffers::default());
        }
        match cache {
            DirectCache::Df32(b) => b,
            _ => unreachable!(),
        }
    }
}

impl HasDirectCache for f32 {
    fn direct_buffers(cache: &mut DirectCache) -> &mut DirectBuffers<Self> {
        if !matches!(cache, DirectCache::Fp32(_)) {
            *cache = DirectCache::Fp32(DirectBuffers::default());
        }
        match cache {
            DirectCache::Fp32(b) => b,
            _ => unreachable!(),
        }
    }
}

pub struct GpuDirectSolver {
    rt: Arc<CudaRuntime>,
    pub precision: GpuPrecision,
    cache: Mutex<DirectCache>,
}

impl Clone for GpuDirectSolver {
    fn clone(&self) -> Self {
        Self {
            rt: self.rt.clone(),
            precision: self.precision,
            cache: Mutex::new(DirectCache::Empty),
        }
    }
}

impl GpuDirectSolver {
    pub fn new(rt: Arc<CudaRuntime>, precision: GpuPrecision) -> Self {
        Self {
            rt,
            precision,
            cache: Mutex::new(DirectCache::Empty),
        }
    }

    pub fn effective_precision(&self) -> GpuPrecision {
        self.rt.resolve_precision(self.precision)
    }

    /// Evaluate forces and return a per-phase wall-clock breakdown (adds stream syncs between phases).
    pub fn compute_forces_profiled(
        &self,
        particles: &Particles,
        params: &SimParams,
    ) -> (ForceResult, GpuPhaseTimings) {
        let mut timings = GpuPhaseTimings::default();
        if particles.len() <= 1 {
            return (ForceResult::zeros(particles.len()), timings);
        }
        let t_all = Instant::now();
        let res = match self.effective_precision() {
            GpuPrecision::Fp64 => self.run_typed::<f64>(particles, params, Some(&mut timings)),
            GpuPrecision::DoubleFp32 => {
                self.run_typed::<Df32>(particles, params, Some(&mut timings))
            }
            GpuPrecision::Fp32 | GpuPrecision::Auto => {
                self.run_typed::<f32>(particles, params, Some(&mut timings))
            }
        };
        timings.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        (res, timings)
    }

    fn run_typed<T: HasDirectCache>(
        &self,
        particles: &Particles,
        params: &SimParams,
        mut timings: Option<&mut GpuPhaseTimings>,
    ) -> ForceResult {
        let n = particles.len();
        let ctx = &self.rt.ctx;
        let stream = &self.rt.stream;

        let t_pre = Instant::now();
        let (center, root_scale) = compute_particles_center_scale(particles, params.softening);
        let inv_scale = 1.0 / root_scale;

        let n_i32 = i32::try_from(n).expect("particle count exceeds i32::MAX");
        let g_one = T::from_f64(1.0);
        let eps_scaled = params.softening * inv_scale;
        let eps2 = T::from_f64(eps_scaled * eps_scaled);

        // 2 target particles per thread -> blocks_x = ceil(n / 256).
        // Use wave-aligned 2D Split-K to fill 1 full wave across all SMs without a partial tail wave.
        let blocks_x = (n as u32).div_ceil(2 * DIRECT_BLOCK_SIZE);
        let num_tiles = (n as u32).div_ceil(DIRECT_BLOCK_SIZE);
        let blocks_per_sm: u32 = if size_of::<T>() == 4 { 12 } else { 8 };
        let wave_blocks = (self.rt.info.sm_count.max(1) as u32) * blocks_per_sm;
        let split_k = if blocks_x >= wave_blocks || num_tiles < 8 {
            1
        } else {
            (wave_blocks / blocks_x)
                .max(1)
                .min(num_tiles / 4)
                .clamp(1, 16)
        };
        let split_k_i32 = split_k as i32;

        let cfg = LaunchConfig {
            grid_dim: (blocks_x, split_k, 1),
            block_dim: (DIRECT_BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };

        let acc_scale = params.g * inv_scale * inv_scale;
        let pot_scale = params.g * inv_scale;

        let mut guard = self.cache.lock().unwrap();
        let buf = T::direct_buffers(&mut guard);

        {
            let h_bodies = ensure_pinned(ctx, &mut buf.h_bodies, n);
            fill_bodies_shifted_scaled(
                h_bodies,
                &particles.x,
                &particles.y,
                &particles.z,
                &particles.mass,
                center,
                inv_scale,
            );
        }
        if let Some(t) = timings.as_deref_mut() {
            t.cpu_pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
        }

        let t_h2d = Instant::now();
        {
            let h_bodies = &buf.h_bodies.as_ref().unwrap().as_slice().unwrap()[..n];
            ensure_upload(stream, &mut buf.d_bodies, h_bodies);
            ensure_device_uninit(stream, &mut buf.d_out, n);
            if split_k > 1 {
                ensure_device_uninit(stream, &mut buf.d_partial, (split_k as usize) * n);
            }
        }
        if let Some(t) = timings.as_deref_mut() {
            stream.synchronize().unwrap();
            t.h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;
        }

        let t_kern = Instant::now();
        if split_k == 1 {
            let d_bodies = buf.d_bodies.as_ref().unwrap();
            let d_out = buf.d_out.as_mut().unwrap();
            unsafe {
                stream
                    .launch_builder(T::direct_fn(&self.rt))
                    .arg(d_bodies)
                    .arg(d_out)
                    .arg(&n_i32)
                    .arg(&g_one)
                    .arg(&eps2)
                    .launch(cfg)
                    .unwrap();
            }
        } else {
            let d_bodies = buf.d_bodies.as_ref().unwrap();
            let d_partial = buf.d_partial.as_mut().unwrap();
            unsafe {
                stream
                    .launch_builder(T::direct_fn(&self.rt))
                    .arg(d_bodies)
                    .arg(d_partial)
                    .arg(&n_i32)
                    .arg(&g_one)
                    .arg(&eps2)
                    .launch(cfg)
                    .unwrap();
            }
            let d_partial = buf.d_partial.as_ref().unwrap();
            let d_out = buf.d_out.as_mut().unwrap();
            let red_cfg = LaunchConfig {
                grid_dim: ((n as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(T::direct_reduce_fn(&self.rt))
                    .arg(d_partial)
                    .arg(d_out)
                    .arg(&n_i32)
                    .arg(&split_k_i32)
                    .arg(&g_one)
                    .launch(red_cfg)
                    .unwrap();
            }
        }
        if let Some(t) = timings.as_deref_mut() {
            stream.synchronize().unwrap();
            t.gpu_kernel_ms = t_kern.elapsed().as_secs_f64() * 1e3;
        }

        let t_d2h = Instant::now();
        let h_out = download_into_pinned(
            ctx,
            stream,
            buf.d_out.as_ref().unwrap(),
            &mut buf.h_out,
            n,
        );
        // Pinned D2H is asynchronous in CUDA; wait once before CPU unpacks `h_out`.
        stream.synchronize().unwrap();
        if let Some(t) = timings.as_deref_mut() {
            t.d2h_ms = t_d2h.elapsed().as_secs_f64() * 1e3;
        }

        let t_post = Instant::now();
        let res = unpack_out4_to_force_result(h_out, acc_scale, pot_scale);
        if let Some(t) = timings {
            t.cpu_post_ms = t_post.elapsed().as_secs_f64() * 1e3;
        }
        res
    }
}

impl GravitySolver for GpuDirectSolver {
    fn name(&self) -> &'static str {
        match self.effective_precision() {
            GpuPrecision::Fp64 => "CUDA Direct O(N^2) [fp64]",
            GpuPrecision::DoubleFp32 => "CUDA Direct O(N^2) [df32]",
            GpuPrecision::Fp32 => "CUDA Direct O(N^2) [fp32]",
            GpuPrecision::Auto => "CUDA Direct O(N^2)",
        }
    }

    fn compute_forces(&self, particles: &Particles, params: &SimParams) -> ForceResult {
        if particles.len() <= 1 {
            return ForceResult::zeros(particles.len());
        }
        match self.effective_precision() {
            GpuPrecision::Fp64 => self.run_typed::<f64>(particles, params, None),
            GpuPrecision::DoubleFp32 => self.run_typed::<Df32>(particles, params, None),
            GpuPrecision::Fp32 | GpuPrecision::Auto => {
                self.run_typed::<f32>(particles, params, None)
            }
        }
    }
}

// =============================================================================
// 2. GPU Barnes-Hut O(N log N) Stackless DFS Rope Solver
// =============================================================================

struct BhBuffers<T: GpuScalar> {
    h_bodies: Option<PinnedHostSlice<Body4<T>>>,
    h_node_com: Option<PinnedHostSlice<Body4<T>>>,
    h_node_meta: Option<PinnedHostSlice<T::BhMeta>>,
    h_perm: Option<PinnedHostSlice<i32>>,
    h_out: Option<PinnedHostSlice<Out4<T>>>,

    d_bodies: Option<CudaSlice<Body4<T>>>,
    d_node_com: Option<CudaSlice<Body4<T>>>,
    d_node_meta: Option<CudaSlice<T::BhMeta>>,
    d_perm: Option<CudaSlice<i32>>,
    d_out: Option<CudaSlice<Out4<T>>>,
}

impl<T: GpuScalar> Default for BhBuffers<T> {
    fn default() -> Self {
        Self {
            h_bodies: None,
            h_node_com: None,
            h_node_meta: None,
            h_perm: None,
            h_out: None,
            d_bodies: None,
            d_node_com: None,
            d_node_meta: None,
            d_perm: None,
            d_out: None,
        }
    }
}

#[derive(Default)]
enum BhCache {
    #[default]
    Empty,
    Fp64(BhBuffers<f64>),
    Df32(BhBuffers<Df32>),
    Fp32(BhBuffers<f32>),
}

trait HasBhCache: GpuScalar {
    fn bh_buffers(cache: &mut BhCache) -> &mut BhBuffers<Self>;
}

impl HasBhCache for f64 {
    fn bh_buffers(cache: &mut BhCache) -> &mut BhBuffers<Self> {
        if !matches!(cache, BhCache::Fp64(_)) {
            *cache = BhCache::Fp64(BhBuffers::default());
        }
        match cache {
            BhCache::Fp64(b) => b,
            _ => unreachable!(),
        }
    }
}

impl HasBhCache for Df32 {
    fn bh_buffers(cache: &mut BhCache) -> &mut BhBuffers<Self> {
        if !matches!(cache, BhCache::Df32(_)) {
            *cache = BhCache::Df32(BhBuffers::default());
        }
        match cache {
            BhCache::Df32(b) => b,
            _ => unreachable!(),
        }
    }
}

impl HasBhCache for f32 {
    fn bh_buffers(cache: &mut BhCache) -> &mut BhBuffers<Self> {
        if !matches!(cache, BhCache::Fp32(_)) {
            *cache = BhCache::Fp32(BhBuffers::default());
        }
        match cache {
            BhCache::Fp32(b) => b,
            _ => unreachable!(),
        }
    }
}

pub struct GpuBarnesHutSolver {
    rt: Arc<CudaRuntime>,
    pub theta: f64,
    pub max_leaf_size: usize,
    pub precision: GpuPrecision,
    cache: Mutex<BhCache>,
}

impl Clone for GpuBarnesHutSolver {
    fn clone(&self) -> Self {
        Self {
            rt: self.rt.clone(),
            theta: self.theta,
            max_leaf_size: self.max_leaf_size,
            precision: self.precision,
            cache: Mutex::new(BhCache::Empty),
        }
    }
}

impl GpuBarnesHutSolver {
    pub fn new(rt: Arc<CudaRuntime>, theta: f64, precision: GpuPrecision) -> Self {
        assert!(theta >= 0.0, "Barnes-Hut theta must be non-negative");
        Self {
            rt,
            theta,
            max_leaf_size: 32,
            precision,
            cache: Mutex::new(BhCache::Empty),
        }
    }

    pub fn with_max_leaf_size(mut self, max_leaf_size: usize) -> Self {
        self.max_leaf_size = max_leaf_size.max(1);
        self
    }

    pub fn effective_precision(&self) -> GpuPrecision {
        self.rt.resolve_precision(self.precision)
    }

    /// Evaluate forces and return a per-phase wall-clock breakdown (adds stream syncs between phases).
    pub fn compute_forces_profiled(
        &self,
        particles: &Particles,
        params: &SimParams,
    ) -> (ForceResult, GpuPhaseTimings) {
        let mut timings = GpuPhaseTimings::default();
        if particles.len() <= 1 {
            return (ForceResult::zeros(particles.len()), timings);
        }
        let t_all = Instant::now();
        let t_tree = Instant::now();
        let tree = Octree::build(particles, self.max_leaf_size);
        timings.tree_build_ms = t_tree.elapsed().as_secs_f64() * 1e3;
        let res = match self.effective_precision() {
            GpuPrecision::Fp64 => self.run_typed::<f64>(&tree, params, Some(&mut timings)),
            GpuPrecision::DoubleFp32 => self.run_typed::<Df32>(&tree, params, Some(&mut timings)),
            GpuPrecision::Fp32 | GpuPrecision::Auto => {
                self.run_typed::<f32>(&tree, params, Some(&mut timings))
            }
        };
        timings.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        (res, timings)
    }

    fn run_typed<T: HasBhCache>(
        &self,
        tree: &Octree,
        params: &SimParams,
        mut timings: Option<&mut GpuPhaseTimings>,
    ) -> ForceResult {
        let n = tree.x.len();
        let num_nodes = tree.nodes.len();
        let ctx = &self.rt.ctx;
        let stream = &self.rt.stream;

        let t_pre = Instant::now();
        let root_center = tree.nodes[0].center;
        let root_scale = nearest_pow2(tree.nodes[0].half_size.max(params.softening).max(1e-30));
        let inv_scale = 1.0 / root_scale;

        let n_i32 = i32::try_from(n).expect("particle count exceeds i32::MAX");
        let num_nodes_i32 = i32::try_from(num_nodes).expect("node count exceeds i32::MAX");
        let theta2 = T::mac_from_f64(self.theta * self.theta);
        let g_one = T::from_f64(1.0);
        let eps_scaled = params.softening * inv_scale;
        let eps2 = T::from_f64(eps_scaled * eps_scaled);
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(BH_BLOCK_SIZE), 1, 1),
            block_dim: (BH_BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };

        let acc_scale = params.g * inv_scale * inv_scale;
        let pot_scale = params.g * inv_scale;

        let mut guard = self.cache.lock().unwrap();
        let buf = T::bh_buffers(&mut guard);

        // Pack tree-ordered particles, node monopoles/metadata, and permutation in parallel into pinned memory.
        {
            let h_bodies = ensure_pinned(ctx, &mut buf.h_bodies, n);
            fill_bodies_shifted_scaled(
                h_bodies,
                &tree.x,
                &tree.y,
                &tree.z,
                &tree.mass,
                root_center,
                inv_scale,
            );

            let h_perm = ensure_pinned(ctx, &mut buf.h_perm, n);
            if n >= PARALLEL_THRESHOLD {
                h_perm
                    .par_iter_mut()
                    .zip(tree.perm.par_iter())
                    .for_each(|(dst, &p)| *dst = p as i32);
            } else {
                for (dst, &p) in h_perm.iter_mut().zip(tree.perm.iter()) {
                    *dst = p as i32;
                }
            }

            let h_com = ensure_pinned(ctx, &mut buf.h_node_com, num_nodes);
            let h_meta = ensure_pinned(ctx, &mut buf.h_node_meta, num_nodes);
            let cx0 = root_center.x;
            let cy0 = root_center.y;
            let cz0 = root_center.z;
            if num_nodes >= PARALLEL_THRESHOLD / 2 {
                h_com
                    .par_iter_mut()
                    .zip(h_meta.par_iter_mut())
                    .zip(tree.nodes.par_iter())
                    .for_each(|((c, m), node)| {
                        *c = Body4 {
                            x: T::from_f64((node.com.x - cx0) * inv_scale),
                            y: T::from_f64((node.com.y - cy0) * inv_scale),
                            z: T::from_f64((node.com.z - cz0) * inv_scale),
                            m: T::from_f64(node.total_mass),
                        };
                        let s = node.size() * inv_scale;
                        *m = T::make_bh_meta(
                            node.start as i32,
                            node.end as i32,
                            node.subtree_end as i32,
                            s * s,
                        );
                    });
            } else {
                for ((c, m), node) in h_com
                    .iter_mut()
                    .zip(h_meta.iter_mut())
                    .zip(tree.nodes.iter())
                {
                    *c = Body4 {
                        x: T::from_f64((node.com.x - cx0) * inv_scale),
                        y: T::from_f64((node.com.y - cy0) * inv_scale),
                        z: T::from_f64((node.com.z - cz0) * inv_scale),
                        m: T::from_f64(node.total_mass),
                    };
                    let s = node.size() * inv_scale;
                    *m = T::make_bh_meta(
                        node.start as i32,
                        node.end as i32,
                        node.subtree_end as i32,
                        s * s,
                    );
                }
            }
        }
        if let Some(t) = timings.as_deref_mut() {
            t.cpu_pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
        }

        let t_h2d = Instant::now();
        {
            let h_bodies = &buf.h_bodies.as_ref().unwrap().as_slice().unwrap()[..n];
            let h_com = &buf.h_node_com.as_ref().unwrap().as_slice().unwrap()[..num_nodes];
            let h_meta = &buf.h_node_meta.as_ref().unwrap().as_slice().unwrap()[..num_nodes];
            let h_perm = &buf.h_perm.as_ref().unwrap().as_slice().unwrap()[..n];
            ensure_upload(stream, &mut buf.d_bodies, h_bodies);
            ensure_upload(stream, &mut buf.d_node_com, h_com);
            ensure_upload(stream, &mut buf.d_node_meta, h_meta);
            ensure_upload(stream, &mut buf.d_perm, h_perm);
            ensure_device_uninit(stream, &mut buf.d_out, n);
        }
        if let Some(t) = timings.as_deref_mut() {
            stream.synchronize().unwrap();
            t.h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;
        }

        let t_kern = Instant::now();
        {
            let d_bodies = buf.d_bodies.as_ref().unwrap();
            let d_node_com = buf.d_node_com.as_ref().unwrap();
            let d_node_meta = buf.d_node_meta.as_ref().unwrap();
            let d_perm = buf.d_perm.as_ref().unwrap();
            let d_out = buf.d_out.as_mut().unwrap();

            unsafe {
                stream
                    .launch_builder(T::bh_fn(&self.rt))
                    .arg(d_bodies)
                    .arg(d_node_com)
                    .arg(d_node_meta)
                    .arg(d_perm)
                    .arg(d_out)
                    .arg(&n_i32)
                    .arg(&num_nodes_i32)
                    .arg(&theta2)
                    .arg(&g_one)
                    .arg(&eps2)
                    .launch(cfg)
                    .unwrap();
            }
        }
        if let Some(t) = timings.as_deref_mut() {
            stream.synchronize().unwrap();
            t.gpu_kernel_ms = t_kern.elapsed().as_secs_f64() * 1e3;
        }

        let t_d2h = Instant::now();
        let h_out = download_into_pinned(
            ctx,
            stream,
            buf.d_out.as_ref().unwrap(),
            &mut buf.h_out,
            n,
        );
        // Pinned D2H is asynchronous in CUDA; wait once before CPU unpacks `h_out`.
        stream.synchronize().unwrap();
        if let Some(t) = timings.as_deref_mut() {
            t.d2h_ms = t_d2h.elapsed().as_secs_f64() * 1e3;
        }

        // Output is already scattered to original particle indices on the GPU!
        let t_post = Instant::now();
        let res = unpack_out4_to_force_result(h_out, acc_scale, pot_scale);
        if let Some(t) = timings {
            t.cpu_post_ms = t_post.elapsed().as_secs_f64() * 1e3;
        }
        res
    }
}

impl GravitySolver for GpuBarnesHutSolver {
    fn name(&self) -> &'static str {
        match self.effective_precision() {
            GpuPrecision::Fp64 => "CUDA Barnes-Hut O(N log N) [fp64]",
            GpuPrecision::DoubleFp32 => "CUDA Barnes-Hut O(N log N) [df32]",
            GpuPrecision::Fp32 => "CUDA Barnes-Hut O(N log N) [fp32]",
            GpuPrecision::Auto => "CUDA Barnes-Hut O(N log N)",
        }
    }

    fn compute_forces(&self, particles: &Particles, params: &SimParams) -> ForceResult {
        if particles.len() <= 1 {
            return ForceResult::zeros(particles.len());
        }
        let tree = Octree::build(particles, self.max_leaf_size);
        match self.effective_precision() {
            GpuPrecision::Fp64 => self.run_typed::<f64>(&tree, params, None),
            GpuPrecision::DoubleFp32 => self.run_typed::<Df32>(&tree, params, None),
            GpuPrecision::Fp32 | GpuPrecision::Auto => self.run_typed::<f32>(&tree, params, None),
        }
    }
}

// =============================================================================
// 3. GPU-Accelerated 3D Solid-Harmonics FMM O(N) Solver (GPU P2P + GPU M2L)
// =============================================================================

struct FmmBuffers<T> {
    h_bodies: Option<PinnedHostSlice<Body4<T>>>,
    h_out: Option<PinnedHostSlice<Out4<T>>>,
    h_node_geom: Option<PinnedHostSlice<Body4<T>>>,
    h_rtgt: Option<PinnedHostSlice<T>>,
    h_mfull: Option<PinnedHostSlice<Complex2<T>>>,
    h_lre: Option<PinnedHostSlice<T>>,
    h_lim: Option<PinnedHostSlice<T>>,

    d_bodies: Option<CudaSlice<Body4<T>>>,
    d_tiles: Option<CudaSlice<P2pTile>>,
    d_p2p_off: Option<CudaSlice<i64>>,
    d_p2p_s0: Option<CudaSlice<i32>>,
    d_p2p_s1: Option<CudaSlice<i32>>,
    d_out: Option<CudaSlice<Out4<T>>>,

    d_node_geom: Option<CudaSlice<Body4<T>>>,
    d_rtgt: Option<CudaSlice<T>>,
    d_mfull: Option<CudaSlice<Complex2<T>>>,
    d_active_tgts: Option<CudaSlice<i32>>,
    d_m2l_off: Option<CudaSlice<i64>>,
    d_m2l_src: Option<CudaSlice<i32>>,
    d_lre: Option<CudaSlice<T>>,
    d_lim: Option<CudaSlice<T>>,
}

impl<T> Default for FmmBuffers<T> {
    fn default() -> Self {
        Self {
            h_bodies: None,
            h_out: None,
            h_node_geom: None,
            h_rtgt: None,
            h_mfull: None,
            h_lre: None,
            h_lim: None,
            d_bodies: None,
            d_tiles: None,
            d_p2p_off: None,
            d_p2p_s0: None,
            d_p2p_s1: None,
            d_out: None,
            d_node_geom: None,
            d_rtgt: None,
            d_mfull: None,
            d_active_tgts: None,
            d_m2l_off: None,
            d_m2l_src: None,
            d_lre: None,
            d_lim: None,
        }
    }
}

#[derive(Default)]
enum FmmCache {
    #[default]
    Empty,
    Fp64(FmmBuffers<f64>),
    Df32(FmmBuffers<Df32>),
    Fp32(FmmBuffers<f32>),
}

trait HasFmmCache: GpuScalar {
    fn fmm_buffers(cache: &mut FmmCache) -> &mut FmmBuffers<Self>;
}

impl HasFmmCache for f64 {
    fn fmm_buffers(cache: &mut FmmCache) -> &mut FmmBuffers<Self> {
        if !matches!(cache, FmmCache::Fp64(_)) {
            *cache = FmmCache::Fp64(FmmBuffers::default());
        }
        match cache {
            FmmCache::Fp64(b) => b,
            _ => unreachable!(),
        }
    }
}

impl HasFmmCache for Df32 {
    fn fmm_buffers(cache: &mut FmmCache) -> &mut FmmBuffers<Self> {
        if !matches!(cache, FmmCache::Df32(_)) {
            *cache = FmmCache::Df32(FmmBuffers::default());
        }
        match cache {
            FmmCache::Df32(b) => b,
            _ => unreachable!(),
        }
    }
}

impl HasFmmCache for f32 {
    fn fmm_buffers(cache: &mut FmmCache) -> &mut FmmBuffers<Self> {
        if !matches!(cache, FmmCache::Fp32(_)) {
            *cache = FmmCache::Fp32(FmmBuffers::default());
        }
        match cache {
            FmmCache::Fp32(b) => b,
            _ => unreachable!(),
        }
    }
}

pub struct GpuFmmSolver {
    rt: Arc<CudaRuntime>,
    pub order: usize,
    pub theta: f64,
    pub max_leaf_size: usize,
    pub precision: GpuPrecision,
    cache: Mutex<FmmCache>,
}

impl Clone for GpuFmmSolver {
    fn clone(&self) -> Self {
        Self {
            rt: self.rt.clone(),
            order: self.order,
            theta: self.theta,
            max_leaf_size: self.max_leaf_size,
            precision: self.precision,
            cache: Mutex::new(FmmCache::Empty),
        }
    }
}

impl GpuFmmSolver {
    pub fn new(rt: Arc<CudaRuntime>, order: usize, theta: f64, precision: GpuPrecision) -> Self {
        assert!(
            (1..=10).contains(&order),
            "GPU FMM supports expansion order 1..=10 (got {order})"
        );
        assert!(theta > 0.0 && theta < 1.0, "FMM theta must be in (0, 1)");
        Self {
            rt,
            order,
            theta,
            max_leaf_size: 128,
            precision,
            cache: Mutex::new(FmmCache::Empty),
        }
    }

    pub fn with_max_leaf_size(mut self, max_leaf_size: usize) -> Self {
        self.max_leaf_size = max_leaf_size.max(1);
        self
    }

    pub fn effective_precision(&self) -> GpuPrecision {
        self.rt.resolve_precision(self.precision)
    }

    /// Evaluate forces and return a per-phase wall-clock breakdown (adds stream syncs between phases).
    pub fn compute_forces_profiled(
        &self,
        particles: &Particles,
        params: &SimParams,
    ) -> (ForceResult, GpuPhaseTimings) {
        let mut timings = GpuPhaseTimings::default();
        if particles.len() <= 1 {
            return (ForceResult::zeros(particles.len()), timings);
        }
        let t_all = Instant::now();
        let t_tree = Instant::now();
        let tree = Octree::build(particles, self.max_leaf_size);
        timings.tree_build_ms = t_tree.elapsed().as_secs_f64() * 1e3;
        let res = match self.effective_precision() {
            GpuPrecision::Fp64 => self.run_typed::<f64>(&tree, params, Some(&mut timings)),
            GpuPrecision::DoubleFp32 => self.run_typed::<Df32>(&tree, params, Some(&mut timings)),
            GpuPrecision::Fp32 | GpuPrecision::Auto => {
                self.run_typed::<f32>(&tree, params, Some(&mut timings))
            }
        };
        timings.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        (res, timings)
    }

    fn run_typed<T: HasFmmCache>(
        &self,
        tree: &Octree,
        params: &SimParams,
        mut timings: Option<&mut GpuPhaseTimings>,
    ) -> ForceResult {
        let n = tree.x.len();
        let num_nodes = tree.nodes.len();
        let p = self.order;
        let nc = num_coeffs(p);
        let nf = (p + 1) * (p + 1);
        let ctx = &self.rt.ctx;
        let stream = &self.rt.stream;

        let t_pre = Instant::now();
        // 1. Parallel CPU P2M + M2M upward pass & unpacked full multipoles.
        let m_full = build_multipoles_full(tree, p, self.max_leaf_size, params.num_threads);

        // 2. Build coalesced CSR M2L & P2P interaction lists + LPT-sorted work tiles.
        let lists = build_fmm_csr_lists(tree, self.theta, params.softening, p, params.num_threads);

        let root_center = tree.nodes[0].center;
        let root_scale = nearest_pow2(tree.nodes[0].half_size.max(params.softening).max(1e-30));
        let inv_scale = 1.0 / root_scale;

        let g_one = T::from_f64(1.0);
        let eps_scaled = params.softening * inv_scale;
        let eps2 = T::from_f64(eps_scaled * eps_scaled);
        let has_m2l = !lists.active_m2l_tgts.is_empty();
        let num_tiles_i32 = i32::try_from(lists.p2p_tiles.len()).expect("P2P tile count exceeds i32");

        let mut r_tgt_raw = Vec::new();
        let mut guard = self.cache.lock().unwrap();
        let buf = T::fmm_buffers(&mut guard);

        // Pack tree-ordered particles into pinned memory in parallel.
        {
            let h_bodies = ensure_pinned(ctx, &mut buf.h_bodies, n);
            fill_bodies_shifted_scaled(
                h_bodies,
                &tree.x,
                &tree.y,
                &tree.z,
                &tree.mass,
                root_center,
                inv_scale,
            );
        }

        if has_m2l {
            r_tgt_raw.resize(num_nodes, 1.0);
            let h_geom = ensure_pinned(ctx, &mut buf.h_node_geom, num_nodes);
            let h_rtgt = ensure_pinned(ctx, &mut buf.h_rtgt, num_nodes);
            let cx0 = root_center.x;
            let cy0 = root_center.y;
            let cz0 = root_center.z;
            let theta = self.theta;

            h_geom
                .par_iter_mut()
                .zip(h_rtgt.par_iter_mut())
                .zip(r_tgt_raw.par_iter_mut())
                .enumerate()
                .for_each(|(v, ((g_out, rt_out), rt_raw))| {
                    let nd = &tree.nodes[v];
                    *g_out = Body4 {
                        x: T::from_f64((nd.center.x - cx0) * inv_scale),
                        y: T::from_f64((nd.center.y - cy0) * inv_scale),
                        z: T::from_f64((nd.center.z - cz0) * inv_scale),
                        m: T::from_f64(nd.max_radius * inv_scale),
                    };
                    let rt = if nd.max_radius > 0.0 {
                        nd.max_radius
                    } else {
                        let beg = lists.m2l_offsets[v] as usize;
                        let end = lists.m2l_offsets[v + 1] as usize;
                        if beg < end {
                            let mut d_min = f64::INFINITY;
                            for &src_i32 in &lists.m2l_sources[beg..end] {
                                let d = (nd.center - tree.nodes[src_i32 as usize].center).norm();
                                d_min = d_min.min(d);
                            }
                            (0.5 * theta * d_min).max(1e-30)
                        } else {
                            1.0
                        }
                    };
                    *rt_raw = rt;
                    *rt_out = T::from_f64(rt * inv_scale);
                });

            let h_mfull = ensure_pinned(ctx, &mut buf.h_mfull, num_nodes * nf);
            h_mfull
                .par_chunks_mut(nf)
                .zip(m_full.par_chunks(nf))
                .zip(tree.nodes.par_iter())
                .for_each(|((dst, m_src), nd)| {
                    let r_s = nd.max_radius;
                    let inv_rs = if r_s > 0.0 { 1.0 / r_s } else { 0.0 };
                    let mut row_scale = 1.0;
                    for deg in 0..=p {
                        let row_start = deg * deg;
                        let row_end = (deg + 1) * (deg + 1);
                        for idx in row_start..row_end {
                            dst[idx] = Complex2 {
                                re: T::from_f64(m_src[idx].re * row_scale),
                                im: T::from_f64(m_src[idx].im * row_scale),
                            };
                        }
                        row_scale *= inv_rs;
                    }
                });
        }
        if let Some(t) = timings.as_deref_mut() {
            t.cpu_pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
        }

        let t_h2d = Instant::now();
        {
            let h_bodies = &buf.h_bodies.as_ref().unwrap().as_slice().unwrap()[..n];
            ensure_upload(stream, &mut buf.d_bodies, h_bodies);
            ensure_upload(stream, &mut buf.d_tiles, &lists.p2p_tiles);
            ensure_upload(stream, &mut buf.d_p2p_off, &lists.p2p_offsets);
            ensure_upload(stream, &mut buf.d_p2p_s0, &lists.p2p_src_start);
            ensure_upload(stream, &mut buf.d_p2p_s1, &lists.p2p_src_end);
            ensure_device_uninit(stream, &mut buf.d_out, n);

            if has_m2l {
                let h_geom = &buf.h_node_geom.as_ref().unwrap().as_slice().unwrap()[..num_nodes];
                let h_rtgt = &buf.h_rtgt.as_ref().unwrap().as_slice().unwrap()[..num_nodes];
                let h_mfull = &buf.h_mfull.as_ref().unwrap().as_slice().unwrap()[..num_nodes * nf];
                ensure_upload(stream, &mut buf.d_node_geom, h_geom);
                ensure_upload(stream, &mut buf.d_rtgt, h_rtgt);
                ensure_upload(stream, &mut buf.d_mfull, h_mfull);
                ensure_upload(stream, &mut buf.d_active_tgts, &lists.active_m2l_tgts);
                ensure_upload(stream, &mut buf.d_m2l_off, &lists.m2l_offsets);
                ensure_upload(stream, &mut buf.d_m2l_src, &lists.m2l_sources);
                ensure_device_uninit(stream, &mut buf.d_lre, num_nodes * nc);
                ensure_device_uninit(stream, &mut buf.d_lim, num_nodes * nc);
            }
        }
        if let Some(t) = timings.as_deref_mut() {
            stream.synchronize().unwrap();
            t.h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;
        }

        // 3a. GPU Near-Field P2P (4 warps per 32-particle leaf tile, LPT-sorted).
        if !lists.p2p_tiles.is_empty() {
            let p2p_cfg = LaunchConfig {
                grid_dim: (lists.p2p_tiles.len() as u32, 1, 1),
                block_dim: (P2P_BLOCK_SIZE, 1, 1),
                shared_mem_bytes: 0,
            };
            let d_bodies = buf.d_bodies.as_ref().unwrap();
            let d_tiles = buf.d_tiles.as_ref().unwrap();
            let d_p2p_off = buf.d_p2p_off.as_ref().unwrap();
            let d_p2p_s0 = buf.d_p2p_s0.as_ref().unwrap();
            let d_p2p_s1 = buf.d_p2p_s1.as_ref().unwrap();
            let d_out = buf.d_out.as_mut().unwrap();

            let t_p2p = Instant::now();
            unsafe {
                stream
                    .launch_builder(T::p2p_fn(&self.rt))
                    .arg(d_bodies)
                    .arg(d_tiles)
                    .arg(d_p2p_off)
                    .arg(d_p2p_s0)
                    .arg(d_p2p_s1)
                    .arg(d_out)
                    .arg(&num_tiles_i32)
                    .arg(&g_one)
                    .arg(&eps2)
                    .launch(p2p_cfg)
                    .unwrap();
            }
            if let Some(t) = timings.as_deref_mut() {
                stream.synchronize().unwrap();
                t.gpu_kernel_ms = t_p2p.elapsed().as_secs_f64() * 1e3;
            }
        }

        // 3b. GPU Far-Field M2L (1 warp per active target node, zero __syncthreads__).
        if has_m2l {
            let num_active = lists.active_m2l_tgts.len();
            let num_active_i32 =
                i32::try_from(num_active).expect("active target count exceeds i32::MAX");
            let p_i32 = p as i32;
            let nfull = (2 * p + 1) * (2 * p + 1);
            let smem_bytes = (M2L_WARPS_PER_BLOCK as usize) * 2 * nfull * size_of::<T>();
            let m2l_cfg = LaunchConfig {
                grid_dim: ((num_active as u32).div_ceil(M2L_WARPS_PER_BLOCK), 1, 1),
                block_dim: (M2L_BLOCK_SIZE, 1, 1),
                shared_mem_bytes: smem_bytes as u32,
            };

            let d_node_geom = buf.d_node_geom.as_ref().unwrap();
            let d_rtgt = buf.d_rtgt.as_ref().unwrap();
            let d_mfull = buf.d_mfull.as_ref().unwrap();
            let d_active_tgts = buf.d_active_tgts.as_ref().unwrap();
            let d_m2l_off = buf.d_m2l_off.as_ref().unwrap();
            let d_m2l_src = buf.d_m2l_src.as_ref().unwrap();
            let d_lre = buf.d_lre.as_mut().unwrap();
            let d_lim = buf.d_lim.as_mut().unwrap();
            let m2l_fn = if p <= 6 {
                T::m2l_p6_fn(&self.rt)
            } else {
                T::m2l_p10_fn(&self.rt)
            };

            let t_m2l = Instant::now();
            unsafe {
                stream
                    .launch_builder(m2l_fn)
                    .arg(d_node_geom)
                    .arg(d_rtgt)
                    .arg(d_mfull)
                    .arg(d_active_tgts)
                    .arg(d_m2l_off)
                    .arg(d_m2l_src)
                    .arg(d_lre)
                    .arg(d_lim)
                    .arg(&num_active_i32)
                    .arg(&p_i32)
                    .launch(m2l_cfg)
                    .unwrap();
            }
            if let Some(t) = timings.as_deref_mut() {
                stream.synchronize().unwrap();
                t.gpu_kernel2_ms = t_m2l.elapsed().as_secs_f64() * 1e3;
            }
        }

        let t_d2h = Instant::now();
        let h_out = download_into_pinned(
            ctx,
            stream,
            buf.d_out.as_ref().unwrap(),
            &mut buf.h_out,
            n,
        );
        let m2l_len = if has_m2l { num_nodes * nc } else { 0 };
        if has_m2l {
            let _ = download_into_pinned(
                ctx,
                stream,
                buf.d_lre.as_ref().unwrap(),
                &mut buf.h_lre,
                m2l_len,
            );
            let _ = download_into_pinned(
                ctx,
                stream,
                buf.d_lim.as_ref().unwrap(),
                &mut buf.h_lim,
                m2l_len,
            );
        }
        // Pinned D2H is asynchronous in CUDA; wait once before CPU unpacks outputs.
        stream.synchronize().unwrap();
        if let Some(t) = timings.as_deref_mut() {
            t.d2h_ms = t_d2h.elapsed().as_secs_f64() * 1e3;
        }

        let t_post = Instant::now();
        let mut locals = vec![Complex::ZERO; num_nodes * nc];
        if has_m2l {
            let lre = &buf.h_lre.as_ref().unwrap().as_slice().unwrap()[..m2l_len];
            let lim = &buf.h_lim.as_ref().unwrap().as_slice().unwrap()[..m2l_len];
            locals
                .par_chunks_mut(nc)
                .enumerate()
                .for_each(|(tgt, loc_slice)| {
                    if lists.m2l_offsets[tgt] == lists.m2l_offsets[tgt + 1] {
                        return;
                    }
                    let inv_r = 1.0 / r_tgt_raw[tgt];
                    let base = tgt * nc;
                    let mut scale_l = inv_scale;
                    for l in 0..=p {
                        for q in 0..=l {
                            let h = harmonic_idx(l, q);
                            let k = base + h;
                            loc_slice[h] =
                                Complex::new(lre[k].to_f64() * scale_l, lim[k].to_f64() * scale_l);
                        }
                        scale_l *= inv_r;
                    }
                });
        }

        let acc_scale = params.g * inv_scale * inv_scale;
        let pot_scale = params.g * inv_scale;
        let mut tree_forces = unpack_out4_to_force_result(h_out, acc_scale, pot_scale);
        drop(guard);

        // 4. Parallel CPU downward L2L + L2P pass accumulating far-field onto GPU P2P forces.
        finish_downward_and_l2p(
            tree,
            p,
            self.max_leaf_size,
            params.g,
            params.num_threads,
            &mut locals,
            &mut tree_forces.ax,
            &mut tree_forces.ay,
            &mut tree_forces.az,
            &mut tree_forces.potential,
        );

        let res = scatter_tree_result_parallel(
            tree,
            &tree_forces.ax,
            &tree_forces.ay,
            &tree_forces.az,
            &tree_forces.potential,
        );
        if let Some(t) = timings {
            t.cpu_post_ms = t_post.elapsed().as_secs_f64() * 1e3;
        }
        res
    }
}

impl GravitySolver for GpuFmmSolver {
    fn name(&self) -> &'static str {
        match self.effective_precision() {
            GpuPrecision::Fp64 => "CUDA FMM O(N) [fp64]",
            GpuPrecision::DoubleFp32 => "CUDA FMM O(N) [df32]",
            GpuPrecision::Fp32 => "CUDA FMM O(N) [fp32]",
            GpuPrecision::Auto => "CUDA FMM O(N)",
        }
    }

    fn compute_forces(&self, particles: &Particles, params: &SimParams) -> ForceResult {
        if particles.len() <= 1 {
            return ForceResult::zeros(particles.len());
        }
        let tree = Octree::build(particles, self.max_leaf_size);
        match self.effective_precision() {
            GpuPrecision::Fp64 => self.run_typed::<f64>(&tree, params, None),
            GpuPrecision::DoubleFp32 => self.run_typed::<Df32>(&tree, params, None),
            GpuPrecision::Fp32 | GpuPrecision::Auto => self.run_typed::<f32>(&tree, params, None),
        }
    }
}

// =============================================================================
// Shared Helpers
// =============================================================================

fn compute_particles_center_scale(particles: &Particles, softening: f64) -> (Vec3, f64) {
    let n = particles.len();
    let (min_x, min_y, min_z, max_x, max_y, max_z) = if n >= PARALLEL_THRESHOLD {
        (0..n)
            .into_par_iter()
            .chunks(4096)
            .map(|chunk| {
                let mut lx0 = f64::INFINITY;
                let mut ly0 = f64::INFINITY;
                let mut lz0 = f64::INFINITY;
                let mut lx1 = f64::NEG_INFINITY;
                let mut ly1 = f64::NEG_INFINITY;
                let mut lz1 = f64::NEG_INFINITY;
                for i in chunk {
                    lx0 = lx0.min(particles.x[i]);
                    ly0 = ly0.min(particles.y[i]);
                    lz0 = lz0.min(particles.z[i]);
                    lx1 = lx1.max(particles.x[i]);
                    ly1 = ly1.max(particles.y[i]);
                    lz1 = lz1.max(particles.z[i]);
                }
                (lx0, ly0, lz0, lx1, ly1, lz1)
            })
            .reduce(
                || {
                    (
                        f64::INFINITY,
                        f64::INFINITY,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        f64::NEG_INFINITY,
                        f64::NEG_INFINITY,
                    )
                },
                |a, b| {
                    (
                        a.0.min(b.0),
                        a.1.min(b.1),
                        a.2.min(b.2),
                        a.3.max(b.3),
                        a.4.max(b.4),
                        a.5.max(b.5),
                    )
                },
            )
    } else {
        let mut lx0 = f64::INFINITY;
        let mut ly0 = f64::INFINITY;
        let mut lz0 = f64::INFINITY;
        let mut lx1 = f64::NEG_INFINITY;
        let mut ly1 = f64::NEG_INFINITY;
        let mut lz1 = f64::NEG_INFINITY;
        for i in 0..n {
            lx0 = lx0.min(particles.x[i]);
            ly0 = ly0.min(particles.y[i]);
            lz0 = lz0.min(particles.z[i]);
            lx1 = lx1.max(particles.x[i]);
            ly1 = ly1.max(particles.y[i]);
            lz1 = lz1.max(particles.z[i]);
        }
        (lx0, ly0, lz0, lx1, ly1, lz1)
    };

    let center = Vec3::new(
        0.5 * (min_x + max_x),
        0.5 * (min_y + max_y),
        0.5 * (min_z + max_z),
    );
    let span = (max_x - min_x).max(max_y - min_y).max(max_z - min_z);
    let scale = nearest_pow2((0.5 * span).max(softening).max(1e-30));
    (center, scale)
}

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f64);
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

impl SendMutPtr {
    #[inline]
    unsafe fn write_at(self, idx: usize, val: f64) {
        unsafe { *self.0.add(idx) = val };
    }
}

/// Parallel scatter from DFS tree order back to original particle indices.
/// Safety: `tree.perm` is a bijection on `0..n`, so every index writes to a distinct slot.
fn scatter_tree_result_parallel(
    tree: &Octree,
    tree_ax: &[f64],
    tree_ay: &[f64],
    tree_az: &[f64],
    tree_pot: &[f64],
) -> ForceResult {
    let n = tree.perm.len();
    if n < PARALLEL_THRESHOLD {
        let mut out = ForceResult::zeros(n);
        for tree_i in 0..n {
            let orig_i = tree.perm[tree_i];
            out.ax[orig_i] = tree_ax[tree_i];
            out.ay[orig_i] = tree_ay[tree_i];
            out.az[orig_i] = tree_az[tree_i];
            out.potential[orig_i] = tree_pot[tree_i];
        }
        return out;
    }

    let mut ax = vec![0.0; n];
    let mut ay = vec![0.0; n];
    let mut az = vec![0.0; n];
    let mut potential = vec![0.0; n];

    let p_ax = SendMutPtr(ax.as_mut_ptr());
    let p_ay = SendMutPtr(ay.as_mut_ptr());
    let p_az = SendMutPtr(az.as_mut_ptr());
    let p_pot = SendMutPtr(potential.as_mut_ptr());

    tree.perm.par_iter().enumerate().for_each(|(tree_i, &orig_i)| unsafe {
        debug_assert!(orig_i < n);
        p_ax.write_at(orig_i, tree_ax[tree_i]);
        p_ay.write_at(orig_i, tree_ay[tree_i]);
        p_az.write_at(orig_i, tree_az[tree_i]);
        p_pot.write_at(orig_i, tree_pot[tree_i]);
    });

    ForceResult {
        ax,
        ay,
        az,
        potential,
    }
}

struct FmmCsrLists {
    m2l_offsets: Vec<i64>,
    m2l_sources: Vec<i32>,
    active_m2l_tgts: Vec<i32>,
    p2p_tiles: Vec<P2pTile>,
    p2p_offsets: Vec<i64>,
    p2p_src_start: Vec<i32>,
    p2p_src_end: Vec<i32>,
}

/// Sort and merge contiguous `[s0, s1)` particle intervals (`a.1 == b.0` -> `(a.0, b.1)`).
fn coalesce_ranges(ranges: &mut Vec<(i32, i32)>) -> usize {
    if ranges.is_empty() {
        return 0;
    }
    ranges.sort_unstable_by_key(|&(s0, _)| s0);
    let mut write = 0usize;
    let mut total_src = 0usize;
    let (mut cur_s0, mut cur_s1) = ranges[0];
    for idx in 1..ranges.len() {
        let (s0, s1) = ranges[idx];
        if s0 <= cur_s1 {
            cur_s1 = cur_s1.max(s1);
        } else {
            total_src += (cur_s1 - cur_s0) as usize;
            ranges[write] = (cur_s0, cur_s1);
            write += 1;
            cur_s0 = s0;
            cur_s1 = s1;
        }
    }
    total_src += (cur_s1 - cur_s0) as usize;
    ranges[write] = (cur_s0, cur_s1);
    ranges.truncate(write + 1);
    total_src
}

fn build_fmm_csr_lists(
    tree: &Octree,
    theta: f64,
    eps: f64,
    order: usize,
    num_threads: Option<usize>,
) -> FmmCsrLists {
    let num_nodes = tree.nodes.len();
    let num_leaves = tree.leaves.len();
    let n = tree.x.len();
    let soft_guard = if eps > 0.0 {
        (2.0 * order as f64).clamp(4.0, 20.0) * eps
    } else {
        0.0
    };
    const SQRT3: f64 = 1.732_050_807_568_877_2;

    let mut leaf_slot = vec![-1i32; num_nodes];
    for (slot, &node_u32) in tree.leaves.iter().enumerate() {
        leaf_slot[node_u32 as usize] = i32::try_from(slot).expect("leaf count exceeds i32::MAX");
    }

    let mut upper_m2l: Vec<Vec<i32>> = vec![Vec::new(); num_nodes];
    let mut task_roots = Vec::new();
    let mut is_task_root = vec![false; num_nodes];
    let mut task_id_of_node = vec![usize::MAX; num_nodes];

    let mut m2l_offsets = Vec::with_capacity(num_nodes + 1);
    let mut m2l_sources = Vec::new();
    let mut active_m2l_tgts = Vec::new();
    let mut p2p_offsets = Vec::with_capacity(num_leaves + 1);
    let mut p2p_src_start = Vec::new();
    let mut p2p_src_end = Vec::new();
    let mut p2p_tiles = Vec::new();

    run_in_pool(num_threads, || {
        let n_threads = current_num_threads();
        let target_chunk = (n / (n_threads * 8)).max(32);
        collect_task_roots(tree, 0, target_chunk, &mut task_roots);

        for (tid, &root_u32) in task_roots.iter().enumerate() {
            let root = root_u32 as usize;
            is_task_root[root] = true;
            task_id_of_node[root] = tid;
        }

        let mut task_sources: Vec<Vec<u32>> = vec![Vec::new(); task_roots.len()];
        let mut stack = Vec::with_capacity(1024);
        stack.push((0usize, 0usize));

        while let Some((src, tgt)) = stack.pop() {
            if is_task_root[tgt] {
                task_sources[task_id_of_node[tgt]].push(src as u32);
                continue;
            }
            if fmm_mac(tree, src, tgt, theta, eps, order).is_some() {
                upper_m2l[tgt].push(i32::try_from(src).expect("node index exceeds i32::MAX"));
                continue;
            }
            let ns = &tree.nodes[src];
            let nt = &tree.nodes[tgt];
            let split_src = !ns.is_leaf && ns.half_size > nt.half_size;
            if split_src {
                for &c in &ns.children {
                    if c != NO_CHILD {
                        stack.push((c as usize, tgt));
                    }
                }
            } else {
                for &c in &nt.children {
                    if c != NO_CHILD {
                        stack.push((src, c as usize));
                    }
                }
            }
        }

        struct TaskCsrLists {
            m2l: Vec<Vec<i32>>,
            p2p: Vec<Vec<(i32, i32)>>,
            p2p_work: Vec<usize>,
        }

        let task_results: Vec<TaskCsrLists> = task_roots
            .par_iter()
            .zip(task_sources.par_iter())
            .map(|(&root_u32, sources)| {
                let root = root_u32 as usize;
                let sub_end = tree.nodes[root].subtree_end;
                let node_count = sub_end - root;

                let mut leaf_base = usize::MAX;
                let mut leaf_count = 0usize;
                for &s in &leaf_slot[root..sub_end] {
                    if s >= 0 {
                        if leaf_base == usize::MAX {
                            leaf_base = s as usize;
                        }
                        leaf_count += 1;
                    }
                }

                let mut local_m2l = vec![Vec::new(); node_count];
                let mut local_p2p = vec![Vec::new(); leaf_count];
                let mut local_stack = Vec::with_capacity(256);

                for &src_u32 in sources {
                    local_stack.push((src_u32 as usize, root));
                    while let Some((src, tgt)) = local_stack.pop() {
                        if fmm_mac(tree, src, tgt, theta, eps, order).is_some() {
                            local_m2l[tgt - root].push(
                                i32::try_from(src).expect("node index exceeds i32::MAX"),
                            );
                            continue;
                        }
                        let ns = &tree.nodes[src];
                        let nt = &tree.nodes[tgt];
                        if nt.is_leaf {
                            if ns.is_leaf {
                                let lslot = leaf_slot[tgt] as usize - leaf_base;
                                local_p2p[lslot].push((ns.start as i32, ns.end as i32));
                                continue;
                            }
                            // Exact triangle-inequality softening short-circuit:
                            // If every descendant center of `src` lies within `soft_guard` of `nt.center`,
                            // no descendant can pass `fmm_mac`, so the entire subtree `[ns.start, ns.end)` is P2P.
                            if soft_guard > 0.0 {
                                let d = (nt.center - ns.center).norm();
                                if d + SQRT3 * ns.half_size <= soft_guard {
                                    let lslot = leaf_slot[tgt] as usize - leaf_base;
                                    local_p2p[lslot].push((ns.start as i32, ns.end as i32));
                                    continue;
                                }
                            }
                        }
                        let split_src = if ns.is_leaf {
                            false
                        } else if nt.is_leaf {
                            true
                        } else {
                            ns.half_size > nt.half_size
                        };
                        if split_src {
                            for &c in &ns.children {
                                if c != NO_CHILD {
                                    local_stack.push((c as usize, tgt));
                                }
                            }
                        } else {
                            for &c in &nt.children {
                                if c != NO_CHILD {
                                    local_stack.push((src, c as usize));
                                }
                            }
                        }
                    }
                }

                // Coalesce contiguous source particle ranges for every leaf in this task.
                let mut p2p_work = Vec::with_capacity(leaf_count);
                for ranges in &mut local_p2p {
                    p2p_work.push(coalesce_ranges(ranges));
                }

                TaskCsrLists {
                    m2l: local_m2l,
                    p2p: local_p2p,
                    p2p_work,
                }
            })
            .collect();

        // Build M2L offsets + active target list, then flatten `m2l_sources` in parallel across tasks.
        let mut active_with_len: Vec<(i32, usize)> = Vec::with_capacity(num_nodes);
        let mut task_m2l_byte_ranges: Vec<(usize, usize)> = vec![(0, 0); task_results.len()];
        let mut upper_m2l_offsets: Vec<(usize, usize)> = Vec::new();
        let mut m2l_cursor = 0usize;
        m2l_offsets.push(0i64);
        let mut nid = 0usize;
        while nid < num_nodes {
            if is_task_root[nid] {
                let tid = task_id_of_node[nid];
                let beg = m2l_cursor;
                for (offset, list) in task_results[tid].m2l.iter().enumerate() {
                    if !list.is_empty() {
                        active_with_len.push(((nid + offset) as i32, list.len()));
                    }
                    m2l_cursor += list.len();
                    m2l_offsets.push(
                        i64::try_from(m2l_cursor).expect("M2L CSR offset exceeds i64::MAX"),
                    );
                }
                task_m2l_byte_ranges[tid] = (beg, m2l_cursor);
                nid = tree.nodes[nid].subtree_end;
            } else {
                let list = &upper_m2l[nid];
                if !list.is_empty() {
                    active_with_len.push((nid as i32, list.len()));
                    upper_m2l_offsets.push((nid, m2l_cursor));
                }
                m2l_cursor += list.len();
                m2l_offsets
                    .push(i64::try_from(m2l_cursor).expect("M2L CSR offset exceeds i64::MAX"));
                nid += 1;
            }
        }
        m2l_sources = vec![0i32; m2l_cursor];
        for (upper_nid, dst_off) in upper_m2l_offsets {
            let src = &upper_m2l[upper_nid];
            m2l_sources[dst_off..dst_off + src.len()].copy_from_slice(src);
        }
        {
            let mut m2l_slices: Vec<&mut [i32]> = Vec::with_capacity(task_results.len());
            let mut rest = &mut m2l_sources[..];
            let mut pos = 0usize;
            for &(beg, end) in &task_m2l_byte_ranges {
                let skip = beg - pos;
                let (_, after) = rest.split_at_mut(skip);
                let (mine, rem) = after.split_at_mut(end - beg);
                m2l_slices.push(mine);
                rest = rem;
                pos = end;
            }
            m2l_slices
                .into_par_iter()
                .zip(task_results.par_iter())
                .for_each(|(dst, task)| {
                    let mut k = 0usize;
                    for list in &task.m2l {
                        let len = list.len();
                        if len > 0 {
                            dst[k..k + len].copy_from_slice(list);
                            k += len;
                        }
                    }
                });
        }
        // LPT scheduling: process nodes with largest M2L lists first to eliminate SM tail stragglers.
        active_with_len.par_sort_unstable_by(|a, b| b.1.cmp(&a.1));
        active_m2l_tgts = active_with_len.into_iter().map(|(id, _)| id).collect();

        // Build P2P offsets + tiles, then flatten `p2p_src_start`/`p2p_src_end` in parallel across tasks.
        let mut tiles_with_work: Vec<(P2pTile, usize)> =
            Vec::with_capacity(n.div_ceil(32) + num_leaves);
        let mut task_p2p_lens: Vec<usize> = Vec::with_capacity(task_results.len());
        let mut p2p_cursor = 0usize;
        p2p_offsets.push(0i64);
        let mut global_leaf = 0usize;
        for task in &task_results {
            let beg = p2p_cursor;
            for (list, &work) in task.p2p.iter().zip(task.p2p_work.iter()) {
                p2p_cursor += list.len();
                p2p_offsets
                    .push(i64::try_from(p2p_cursor).expect("P2P CSR offset exceeds i64::MAX"));

                let leaf_node = &tree.nodes[tree.leaves[global_leaf] as usize];
                let mut pos = leaf_node.start;
                while pos < leaf_node.end {
                    let end = (pos + 32).min(leaf_node.end);
                    tiles_with_work.push((
                        P2pTile {
                            start: pos as i32,
                            end: end as i32,
                            leaf: global_leaf as i32,
                            _pad: 0,
                        },
                        work,
                    ));
                    pos = end;
                }
                global_leaf += 1;
            }
            task_p2p_lens.push(p2p_cursor - beg);
        }
        p2p_src_start = vec![0i32; p2p_cursor];
        p2p_src_end = vec![0i32; p2p_cursor];
        {
            let mut s0_slices: Vec<&mut [i32]> = Vec::with_capacity(task_results.len());
            let mut s1_slices: Vec<&mut [i32]> = Vec::with_capacity(task_results.len());
            let mut r0 = &mut p2p_src_start[..];
            let mut r1 = &mut p2p_src_end[..];
            for &len in &task_p2p_lens {
                let (m0, rem0) = r0.split_at_mut(len);
                let (m1, rem1) = r1.split_at_mut(len);
                s0_slices.push(m0);
                s1_slices.push(m1);
                r0 = rem0;
                r1 = rem1;
            }
            s0_slices
                .into_par_iter()
                .zip(s1_slices.into_par_iter())
                .zip(task_results.par_iter())
                .for_each(|((d0, d1), task)| {
                    let mut k = 0usize;
                    for list in &task.p2p {
                        for &(s0, s1) in list {
                            d0[k] = s0;
                            d1[k] = s1;
                            k += 1;
                        }
                    }
                });
        }
        // LPT scheduling: heaviest dense-core P2P tiles execute first across all SMs.
        tiles_with_work.par_sort_unstable_by(|a, b| b.1.cmp(&a.1));
        p2p_tiles = tiles_with_work.into_iter().map(|(tile, _)| tile).collect();
    });

    FmmCsrLists {
        m2l_offsets,
        m2l_sources,
        active_m2l_tgts,
        p2p_tiles,
        p2p_offsets,
        p2p_src_start,
        p2p_src_end,
    }
}
