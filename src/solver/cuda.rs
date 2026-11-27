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

use crate::octree::Octree;
use crate::solver::fmm::num_coeffs;
use crate::types::{ForceResult, GravitySolver, Particles, SimParams, Vec3};

const KERNEL_SRC: &str = include_str!("../../cuda/nbody_kernels.cu");
const DIRECT_BLOCK_SIZE: u32 = 128;
const BH_BLOCK_SIZE: u32 = 128;
const P2P_BLOCK_SIZE: u32 = 128;
const FMM_WARP_BLOCK_SIZE: u32 = 128;
const FMM_WARPS_PER_BLOCK: u32 = 4;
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

/// 8-byte integer pair matching CUDA `Int2` (used for DTT queues and P2P particle ranges).
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, Default)]
struct Int2 {
    x: i32,
    y: i32,
}

unsafe impl DeviceRepr for Int2 {}
unsafe impl ValidAsZeroBits for Int2 {}

/// 16-byte FMM P2P/L2P work tile (up to 64 target particles from one leaf).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct P2pTile {
    start: i32,
    end: i32,
    leaf_nid: i32,
    _pad: i32,
}

unsafe impl DeviceRepr for P2pTile {}
unsafe impl ValidAsZeroBits for P2pTile {}

/// 32-byte exact f64 node geometry for bit-exact GPU FMM MAC boundary fallback.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct FmmNodeMac {
    cx: f64,
    cy: f64,
    cz: f64,
    max_radius: f64,
}

unsafe impl DeviceRepr for FmmNodeMac {}
unsafe impl ValidAsZeroBits for FmmNodeMac {}

/// 16-byte FP32 node geometry for fast squared-distance GPU FMM MAC filtering.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct FmmNodeMacF32 {
    cx: f32,
    cy: f32,
    cz: f32,
    max_radius: f32,
}

unsafe impl DeviceRepr for FmmNodeMacF32 {}
unsafe impl ValidAsZeroBits for FmmNodeMacF32 {}

/// 16-byte compact FMM octree topology record matching CUDA `FmmNodeTopo`.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct FmmNodeTopo {
    start: i32,
    end: i32,
    subtree_end: i32,
    depth: i32,
}

unsafe impl DeviceRepr for FmmNodeTopo {}
unsafe impl ValidAsZeroBits for FmmNodeTopo {}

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
const _: () = assert!(size_of::<Int2>() == 8);
const _: () = assert!(size_of::<P2pTile>() == 16);
const _: () = assert!(size_of::<FmmNodeMac>() == 32);
const _: () = assert!(size_of::<FmmNodeMacF32>() == 16);
const _: () = assert!(size_of::<FmmNodeTopo>() == 16);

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
    fn fmm_kernels(rt: &CudaRuntime) -> &FmmKernelSet;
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
    fn fmm_kernels(rt: &CudaRuntime) -> &FmmKernelSet { &rt.fmm_fp64 }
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
    fn fmm_kernels(rt: &CudaRuntime) -> &FmmKernelSet { &rt.fmm_df32 }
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
    fn fmm_kernels(rt: &CudaRuntime) -> &FmmKernelSet { &rt.fmm_fp32 }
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

/// Grow a cached device buffer to at least `min_cap` elements while preserving the first
/// `preserve_len` elements via device-to-device copy (geometric 2x growth prevents churn).
fn ensure_device_preserving<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    slot: &mut Option<CudaSlice<T>>,
    min_cap: usize,
    preserve_len: usize,
) {
    let cur_cap = slot.as_ref().map_or(0, |b| b.len());
    if cur_cap >= min_cap.max(1) {
        return;
    }
    let new_cap = min_cap.max(cur_cap * 2).max(1024);
    let mut next = unsafe { stream.alloc::<T>(new_cap) }.unwrap();
    if preserve_len > 0
        && let Some(old) = slot.as_ref()
    {
        let mut dst = next.slice_mut(0..preserve_len);
        stream.memcpy_dtod(&old.slice(0..preserve_len), &mut dst).unwrap();
    }
    *slot = Some(next);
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

struct FmmKernelSet {
    p2m_p6: CudaFunction,
    p2m_p10: CudaFunction,
    m2m_p6: CudaFunction,
    m2m_p10: CudaFunction,
    m2l_p6: CudaFunction,
    m2l_p10: CudaFunction,
    l2l_p6: CudaFunction,
    l2l_p10: CudaFunction,
    p2p: CudaFunction,
    l2p_p6: CudaFunction,
    l2p_p10: CudaFunction,
}

impl FmmKernelSet {
    fn load(module: &Arc<CudaModule>, suffix: &str) -> Result<Self, String> {
        let get = |name: String| {
            module
                .load_function(&name)
                .map_err(|e| format!("failed to load CUDA kernel '{name}': {e}"))
        };
        Ok(Self {
            p2m_p6: get(format!("fmm_p2m_p6_{suffix}"))?,
            p2m_p10: get(format!("fmm_p2m_p10_{suffix}"))?,
            m2m_p6: get(format!("fmm_m2m_p6_{suffix}"))?,
            m2m_p10: get(format!("fmm_m2m_p10_{suffix}"))?,
            m2l_p6: get(format!("fmm_m2l_p6_{suffix}"))?,
            m2l_p10: get(format!("fmm_m2l_p10_{suffix}"))?,
            l2l_p6: get(format!("fmm_l2l_p6_{suffix}"))?,
            l2l_p10: get(format!("fmm_l2l_p10_{suffix}"))?,
            p2p: get(format!("fmm_p2p_{suffix}"))?,
            l2p_p6: get(format!("fmm_l2p_p6_{suffix}"))?,
            l2p_p10: get(format!("fmm_l2p_p10_{suffix}"))?,
        })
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

    f_fmm_dtt_step: CudaFunction,
    f_fmm_scan_blocks: CudaFunction,
    f_fmm_scan_add: CudaFunction,
    f_fmm_scatter_m2l_csr: CudaFunction,
    f_fmm_scatter_p2p_csr: CudaFunction,

    fmm_fp64: FmmKernelSet,
    fmm_df32: FmmKernelSet,
    fmm_fp32: FmmKernelSet,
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
            f_fmm_dtt_step: load("fmm_dtt_step")?,
            f_fmm_scan_blocks: load("fmm_scan_blocks")?,
            f_fmm_scan_add: load("fmm_scan_add")?,
            f_fmm_scatter_m2l_csr: load("fmm_scatter_m2l_csr")?,
            f_fmm_scatter_p2p_csr: load("fmm_scatter_p2p_csr")?,
            fmm_fp64: FmmKernelSet::load(&module, "fp64")?,
            fmm_df32: FmmKernelSet::load(&module, "df32")?,
            fmm_fp32: FmmKernelSet::load(&module, "fp32")?,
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
// 3. Fully-GPU 3D Solid-Harmonics FMM O(N) Solver
//    (GPU P2M -> M2M -> On-The-Fly Rope DTT M2L & P2P -> L2L -> L2P + Scatter)
// =============================================================================

struct FmmBuffers<T> {
    h_bodies: Option<PinnedHostSlice<Body4<T>>>,
    h_perm: Option<PinnedHostSlice<i32>>,
    h_node_geom: Option<PinnedHostSlice<Body4<T>>>,
    h_node_mac_f32: Option<PinnedHostSlice<FmmNodeMacF32>>,
    h_node_mac: Option<PinnedHostSlice<FmmNodeMac>>,
    h_node_topo: Option<PinnedHostSlice<FmmNodeTopo>>,
    h_leaves: Option<PinnedHostSlice<i32>>,
    h_level_nodes: Option<PinnedHostSlice<i32>>,
    h_target_order: Option<PinnedHostSlice<i32>>,
    h_tiles: Option<PinnedHostSlice<P2pTile>>,
    h_counters: Option<PinnedHostSlice<i32>>,
    h_out: Option<PinnedHostSlice<Out4<T>>>,

    d_bodies: Option<CudaSlice<Body4<T>>>,
    d_perm: Option<CudaSlice<i32>>,
    d_node_geom: Option<CudaSlice<Body4<T>>>,
    d_node_mac_f32: Option<CudaSlice<FmmNodeMacF32>>,
    d_node_mac: Option<CudaSlice<FmmNodeMac>>,
    d_node_topo: Option<CudaSlice<FmmNodeTopo>>,
    d_leaves: Option<CudaSlice<i32>>,
    d_level_nodes: Option<CudaSlice<i32>>,
    d_target_order: Option<CudaSlice<i32>>,
    d_tiles: Option<CudaSlice<P2pTile>>,

    // GPU BFS DTT & CSR builder buffers (cached & geometrically grown on GPU).
    d_q_a: Option<CudaSlice<Int2>>,
    d_q_b: Option<CudaSlice<Int2>>,
    d_m2l_pairs: Option<CudaSlice<Int2>>,
    d_p2p_pairs: Option<CudaSlice<Int2>>,
    d_counters: Option<CudaSlice<i32>>,
    d_m2l_counts: Option<CudaSlice<i32>>,
    d_p2p_counts: Option<CudaSlice<i32>>,
    d_m2l_offsets: Option<CudaSlice<i32>>,
    d_p2p_offsets: Option<CudaSlice<i32>>,
    d_cursor: Option<CudaSlice<i32>>,
    d_m2l_src: Option<CudaSlice<i32>>,
    d_p2p_ranges: Option<CudaSlice<Int2>>,
    d_scan0: Option<CudaSlice<i32>>,
    d_scan1: Option<CudaSlice<i32>>,
    d_scan2: Option<CudaSlice<i32>>,
    d_scan3: Option<CudaSlice<i32>>,
    d_scan4: Option<CudaSlice<i32>>,

    d_mfull: Option<CudaSlice<Complex2<T>>>,
    d_lhalf: Option<CudaSlice<Complex2<T>>>,
    d_p2p_out: Option<CudaSlice<Out4<T>>>,
    d_out: Option<CudaSlice<Out4<T>>>,
}

impl<T> Default for FmmBuffers<T> {
    fn default() -> Self {
        Self {
            h_bodies: None,
            h_perm: None,
            h_node_geom: None,
            h_node_mac_f32: None,
            h_node_mac: None,
            h_node_topo: None,
            h_leaves: None,
            h_level_nodes: None,
            h_target_order: None,
            h_tiles: None,
            h_counters: None,
            h_out: None,
            d_bodies: None,
            d_perm: None,
            d_node_geom: None,
            d_node_mac_f32: None,
            d_node_mac: None,
            d_node_topo: None,
            d_leaves: None,
            d_level_nodes: None,
            d_target_order: None,
            d_tiles: None,
            d_q_a: None,
            d_q_b: None,
            d_m2l_pairs: None,
            d_p2p_pairs: None,
            d_counters: None,
            d_m2l_counts: None,
            d_p2p_counts: None,
            d_m2l_offsets: None,
            d_p2p_offsets: None,
            d_cursor: None,
            d_m2l_src: None,
            d_p2p_ranges: None,
            d_scan0: None,
            d_scan1: None,
            d_scan2: None,
            d_scan3: None,
            d_scan4: None,
            d_mfull: None,
            d_lhalf: None,
            d_p2p_out: None,
            d_out: None,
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
        let num_leaves = tree.leaves.len();
        let p = self.order;
        let nc = num_coeffs(p);
        let nf = (p + 1) * (p + 1);
        let ctx = &self.rt.ctx;
        let stream = &self.rt.stream;

        let t_pre = Instant::now();
        let root_center = tree.nodes[0].center;
        let root_scale = nearest_pow2(tree.nodes[0].half_size.max(params.softening).max(1e-30));
        let inv_scale = 1.0 / root_scale;
        let root_half_norm = tree.nodes[0].half_size * inv_scale;

        let g_one = T::from_f64(1.0);
        let eps_scaled = params.softening * inv_scale;
        let eps2 = T::from_f64(eps_scaled * eps_scaled);
        let soft_guard = if params.softening > 0.0 {
            (2.0 * p as f64).clamp(4.0, 20.0) * eps_scaled
        } else {
            0.0
        };
        let theta = self.theta;

        // Build internal level lists (for M2M bottom-up and L2L top-down) + depth-sorted orders.
        let max_depth = tree.levels.len().saturating_sub(1);
        let mut level_ranges: Vec<(i32, i32)> = Vec::with_capacity(max_depth);
        let mut level_internal_count = 0usize;
        for d in 0..max_depth {
            let start = level_internal_count;
            for &nid in &tree.levels[d] {
                if !tree.nodes[nid as usize].is_leaf {
                    level_internal_count += 1;
                }
            }
            level_ranges.push((start as i32, (level_internal_count - start) as i32));
        }

        // Count 64-particle leaf tiles for P2P (2 targets/lane) and L2P+scatter.
        let mut num_tiles = 0usize;
        for &leaf_u32 in &tree.leaves {
            num_tiles += tree.nodes[leaf_u32 as usize].count().div_ceil(64);
        }

        let mut guard = self.cache.lock().unwrap();
        let buf = T::fmm_buffers(&mut guard);

        // Pack compact SoA/AoS arrays into cached pinned memory (ZERO CPU FMM math or DTT!).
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
                    .for_each(|(dst, &orig)| *dst = orig as i32);
            } else {
                for (dst, &orig) in h_perm.iter_mut().zip(tree.perm.iter()) {
                    *dst = orig as i32;
                }
            }

            let h_geom = ensure_pinned(ctx, &mut buf.h_node_geom, num_nodes);
            let h_mac_f32 = ensure_pinned(ctx, &mut buf.h_node_mac_f32, num_nodes);
            let h_mac = ensure_pinned(ctx, &mut buf.h_node_mac, num_nodes);
            let h_topo = ensure_pinned(ctx, &mut buf.h_node_topo, num_nodes);
            let cx0 = root_center.x;
            let cy0 = root_center.y;
            let cz0 = root_center.z;

            if num_nodes >= PARALLEL_THRESHOLD / 2 {
                h_geom
                    .par_iter_mut()
                    .zip(h_mac_f32.par_iter_mut())
                    .zip(h_mac.par_iter_mut())
                    .zip(h_topo.par_iter_mut())
                    .zip(tree.nodes.par_iter())
                    .for_each(|((((g, mf), m), tp), nd)| {
                        let cx = (nd.center.x - cx0) * inv_scale;
                        let cy = (nd.center.y - cy0) * inv_scale;
                        let cz = (nd.center.z - cz0) * inv_scale;
                        let mr = nd.max_radius * inv_scale;
                        *g = Body4 {
                            x: T::from_f64(cx),
                            y: T::from_f64(cy),
                            z: T::from_f64(cz),
                            m: T::from_f64(nd.half_size * inv_scale),
                        };
                        *mf = FmmNodeMacF32 {
                            cx: cx as f32,
                            cy: cy as f32,
                            cz: cz as f32,
                            max_radius: mr as f32,
                        };
                        *m = FmmNodeMac {
                            cx,
                            cy,
                            cz,
                            max_radius: mr,
                        };
                        *tp = FmmNodeTopo {
                            start: nd.start as i32,
                            end: nd.end as i32,
                            subtree_end: nd.subtree_end as i32,
                            depth: nd.depth as i32,
                        };
                    });
            } else {
                for ((((g, mf), m), tp), nd) in h_geom
                    .iter_mut()
                    .zip(h_mac_f32.iter_mut())
                    .zip(h_mac.iter_mut())
                    .zip(h_topo.iter_mut())
                    .zip(tree.nodes.iter())
                {
                    let cx = (nd.center.x - cx0) * inv_scale;
                    let cy = (nd.center.y - cy0) * inv_scale;
                    let cz = (nd.center.z - cz0) * inv_scale;
                    let mr = nd.max_radius * inv_scale;
                    *g = Body4 {
                        x: T::from_f64(cx),
                        y: T::from_f64(cy),
                        z: T::from_f64(cz),
                        m: T::from_f64(nd.half_size * inv_scale),
                    };
                    *mf = FmmNodeMacF32 {
                        cx: cx as f32,
                        cy: cy as f32,
                        cz: cz as f32,
                        max_radius: mr as f32,
                    };
                    *m = FmmNodeMac {
                        cx,
                        cy,
                        cz,
                        max_radius: mr,
                    };
                    *tp = FmmNodeTopo {
                        start: nd.start as i32,
                        end: nd.end as i32,
                        subtree_end: nd.subtree_end as i32,
                        depth: nd.depth as i32,
                    };
                }
            }

            let h_leaves = ensure_pinned(ctx, &mut buf.h_leaves, num_leaves);
            for (dst, &leaf_u32) in h_leaves.iter_mut().zip(tree.leaves.iter()) {
                *dst = leaf_u32 as i32;
            }

            let h_level_nodes = ensure_pinned(ctx, &mut buf.h_level_nodes, level_internal_count);
            let mut k = 0usize;
            for d in 0..max_depth {
                for &nid in &tree.levels[d] {
                    if !tree.nodes[nid as usize].is_leaf {
                        h_level_nodes[k] = nid as i32;
                        k += 1;
                    }
                }
            }

            // LPT order for M2L: deepest levels first (largest M2L lists) to minimize tail waves.
            let h_target_order = ensure_pinned(ctx, &mut buf.h_target_order, num_nodes);
            let mut m = 0usize;
            for level in tree.levels.iter().rev() {
                for &nid in level {
                    h_target_order[m] = nid as i32;
                    m += 1;
                }
            }

            // LPT order for P2P: deepest dense-core leaves first, 64-particle tiles (1 tile/leaf).
            let h_tiles = ensure_pinned(ctx, &mut buf.h_tiles, num_tiles);
            let mut t_idx = 0usize;
            for level in tree.levels.iter().rev() {
                for &nid_u32 in level {
                    let nd = &tree.nodes[nid_u32 as usize];
                    if !nd.is_leaf {
                        continue;
                    }
                    let mut pos = nd.start;
                    while pos < nd.end {
                        let end = (pos + 64).min(nd.end);
                        h_tiles[t_idx] = P2pTile {
                            start: pos as i32,
                            end: end as i32,
                            leaf_nid: nid_u32 as i32,
                            _pad: 0,
                        };
                        t_idx += 1;
                        pos = end;
                    }
                }
            }
        }
        if let Some(t) = timings.as_deref_mut() {
            t.cpu_pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
        }

        let t_h2d = Instant::now();
        {
            let h_bodies = &buf.h_bodies.as_ref().unwrap().as_slice().unwrap()[..n];
            let h_perm = &buf.h_perm.as_ref().unwrap().as_slice().unwrap()[..n];
            let h_geom = &buf.h_node_geom.as_ref().unwrap().as_slice().unwrap()[..num_nodes];
            let h_mac_f32 = &buf.h_node_mac_f32.as_ref().unwrap().as_slice().unwrap()[..num_nodes];
            let h_mac = &buf.h_node_mac.as_ref().unwrap().as_slice().unwrap()[..num_nodes];
            let h_topo = &buf.h_node_topo.as_ref().unwrap().as_slice().unwrap()[..num_nodes];
            let h_leaves = &buf.h_leaves.as_ref().unwrap().as_slice().unwrap()[..num_leaves];
            let h_level_nodes =
                &buf.h_level_nodes.as_ref().unwrap().as_slice().unwrap()[..level_internal_count];
            let h_target_order =
                &buf.h_target_order.as_ref().unwrap().as_slice().unwrap()[..num_nodes];
            let h_tiles = &buf.h_tiles.as_ref().unwrap().as_slice().unwrap()[..num_tiles];

            ensure_upload(stream, &mut buf.d_bodies, h_bodies);
            ensure_upload(stream, &mut buf.d_perm, h_perm);
            ensure_upload(stream, &mut buf.d_node_geom, h_geom);
            ensure_upload(stream, &mut buf.d_node_mac_f32, h_mac_f32);
            ensure_upload(stream, &mut buf.d_node_mac, h_mac);
            ensure_upload(stream, &mut buf.d_node_topo, h_topo);
            ensure_upload(stream, &mut buf.d_leaves, h_leaves);
            ensure_upload(stream, &mut buf.d_level_nodes, h_level_nodes);
            ensure_upload(stream, &mut buf.d_target_order, h_target_order);
            ensure_upload(stream, &mut buf.d_tiles, h_tiles);

            ensure_device_uninit(stream, &mut buf.d_mfull, num_nodes * nf);
            ensure_device_uninit(stream, &mut buf.d_lhalf, num_nodes * nc);
            ensure_device_uninit(stream, &mut buf.d_p2p_out, n);
            ensure_device_uninit(stream, &mut buf.d_out, n);
        }
        if let Some(t) = timings.as_deref_mut() {
            stream.synchronize().unwrap();
            t.h2d_ms = t_h2d.elapsed().as_secs_f64() * 1e3;
        }

        let fk = T::fmm_kernels(&self.rt);
        let num_nodes_i32 = i32::try_from(num_nodes).expect("node count exceeds i32::MAX");
        let num_leaves_i32 = i32::try_from(num_leaves).expect("leaf count exceeds i32::MAX");
        let num_tiles_i32 = i32::try_from(num_tiles).expect("tile count exceeds i32::MAX");
        let p_i32 = p as i32;

        // 3a. GPU Top-Down BFS Dual-Tree Traversal (DTT) + GPU Exclusive Scan + GPU CSR Scatter
        //     + GPU Near-Field P2P (timed together in `gpu_kernel_ms`).
        let t_p2p = Instant::now();
        {
            const DTT_BLOCK: u32 = 256;
            const SCAN_BLOCK: usize = 256;

            ensure_device_uninit(stream, &mut buf.d_m2l_counts, num_nodes);
            ensure_device_uninit(stream, &mut buf.d_p2p_counts, num_nodes);
            ensure_device_uninit(stream, &mut buf.d_m2l_offsets, num_nodes + 1);
            ensure_device_uninit(stream, &mut buf.d_p2p_offsets, num_nodes + 1);
            ensure_device_uninit(stream, &mut buf.d_cursor, num_nodes);
            ensure_device_uninit(stream, &mut buf.d_counters, 3);
            ensure_device_uninit(stream, &mut buf.d_q_a, 1024);
            ensure_device_uninit(stream, &mut buf.d_q_b, 1024);
            ensure_device_preserving(stream, &mut buf.d_m2l_pairs, 4096, 0);
            ensure_device_preserving(stream, &mut buf.d_p2p_pairs, 4096, 0);

            stream
                .memset_zeros(&mut buf.d_m2l_counts.as_mut().unwrap().slice_mut(0..num_nodes))
                .unwrap();
            stream
                .memset_zeros(&mut buf.d_p2p_counts.as_mut().unwrap().slice_mut(0..num_nodes))
                .unwrap();
            stream
                .memcpy_htod(&[Int2 { x: 0, y: 0 }], &mut buf.d_q_a.as_mut().unwrap().slice_mut(0..1))
                .unwrap();

            let mut use_a = true;
            let mut cur_q_len: usize = 1;
            let mut m2l_total: usize = 0;
            let mut p2p_total: usize = 0;

            while cur_q_len > 0 {
                // Guarantee overflow-proof capacity before launching this BFS level.
                let next_cap = cur_q_len * 8;
                if use_a {
                    ensure_device_uninit(stream, &mut buf.d_q_b, next_cap);
                } else {
                    ensure_device_uninit(stream, &mut buf.d_q_a, next_cap);
                }
                ensure_device_preserving(stream, &mut buf.d_m2l_pairs, m2l_total + cur_q_len, m2l_total);
                ensure_device_preserving(stream, &mut buf.d_p2p_pairs, p2p_total + cur_q_len, p2p_total);

                {
                    let h_cnt = ensure_pinned(ctx, &mut buf.h_counters, 3);
                    h_cnt[0] = 0;
                    h_cnt[1] = m2l_total as i32;
                    h_cnt[2] = p2p_total as i32;
                    let mut d_cnt_view = buf.d_counters.as_mut().unwrap().slice_mut(0..3);
                    stream.memcpy_htod(h_cnt, &mut d_cnt_view).unwrap();
                }

                let cur_q_i32 = cur_q_len as i32;
                let cfg = LaunchConfig {
                    grid_dim: ((cur_q_len as u32).div_ceil(DTT_BLOCK), 1, 1),
                    block_dim: (DTT_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                };
                let d_node_mac_f32 = buf.d_node_mac_f32.as_ref().unwrap();
                let d_node_mac = buf.d_node_mac.as_ref().unwrap();
                let d_node_topo = buf.d_node_topo.as_ref().unwrap();
                let (cur_q, next_q) = if use_a {
                    (buf.d_q_a.as_ref().unwrap(), buf.d_q_b.as_mut().unwrap())
                } else {
                    (buf.d_q_b.as_ref().unwrap(), buf.d_q_a.as_mut().unwrap())
                };
                let d_m2l_pairs = buf.d_m2l_pairs.as_mut().unwrap();
                let d_p2p_pairs = buf.d_p2p_pairs.as_mut().unwrap();
                let d_m2l_counts = buf.d_m2l_counts.as_mut().unwrap();
                let d_p2p_counts = buf.d_p2p_counts.as_mut().unwrap();
                let d_counters = buf.d_counters.as_mut().unwrap();

                unsafe {
                    stream
                        .launch_builder(&self.rt.f_fmm_dtt_step)
                        .arg(d_node_mac_f32)
                        .arg(d_node_mac)
                        .arg(d_node_topo)
                        .arg(cur_q)
                        .arg(&cur_q_i32)
                        .arg(next_q)
                        .arg(d_m2l_pairs)
                        .arg(d_p2p_pairs)
                        .arg(d_m2l_counts)
                        .arg(d_p2p_counts)
                        .arg(d_counters)
                        .arg(&theta)
                        .arg(&soft_guard)
                        .arg(&root_half_norm)
                        .launch(cfg)
                        .unwrap();
                }

                let h_cnt = download_into_pinned(
                    ctx,
                    stream,
                    buf.d_counters.as_ref().unwrap(),
                    &mut buf.h_counters,
                    3,
                );
                stream.synchronize().unwrap();
                cur_q_len = h_cnt[0] as usize;
                m2l_total = h_cnt[1] as usize;
                p2p_total = h_cnt[2] as usize;
                use_a = !use_a;
            }

            // GPU exclusive prefix sums: `m2l_counts -> m2l_offsets`, `p2p_counts -> p2p_offsets`.
            let num_blocks = num_nodes.div_ceil(SCAN_BLOCK);
            let num_super = num_blocks.div_ceil(SCAN_BLOCK);
            ensure_device_uninit(stream, &mut buf.d_scan0, num_blocks);
            ensure_device_uninit(stream, &mut buf.d_scan1, num_blocks);
            ensure_device_uninit(stream, &mut buf.d_scan2, num_super);
            ensure_device_uninit(stream, &mut buf.d_scan3, num_super);
            ensure_device_uninit(stream, &mut buf.d_scan4, 1);

            let run_gpu_scan = |d_in: &CudaSlice<i32>,
                                d_out: &mut CudaSlice<i32>,
                                d_s0: &mut CudaSlice<i32>,
                                d_s1: &mut CudaSlice<i32>,
                                d_s2: &mut CudaSlice<i32>,
                                d_s3: &mut CudaSlice<i32>,
                                d_s4: &mut CudaSlice<i32>,
                                total: i32| {
                let no_sentinel = -1i32;
                let cfg_n = LaunchConfig {
                    grid_dim: (num_blocks as u32, 1, 1),
                    block_dim: (SCAN_BLOCK as u32, 1, 1),
                    shared_mem_bytes: 0,
                };
                if num_blocks <= 1 {
                    unsafe {
                        stream
                            .launch_builder(&self.rt.f_fmm_scan_blocks)
                            .arg(d_in)
                            .arg(d_out)
                            .arg(d_s0)
                            .arg(&num_nodes_i32)
                            .arg(&total)
                            .launch(cfg_n)
                            .unwrap();
                    }
                    return;
                }
                unsafe {
                    stream
                        .launch_builder(&self.rt.f_fmm_scan_blocks)
                        .arg(d_in)
                        .arg(&mut *d_out)
                        .arg(&mut *d_s0)
                        .arg(&num_nodes_i32)
                        .arg(&no_sentinel)
                        .launch(cfg_n)
                        .unwrap();
                }
                let nb_i32 = num_blocks as i32;
                let cfg_b = LaunchConfig {
                    grid_dim: (num_super as u32, 1, 1),
                    block_dim: (SCAN_BLOCK as u32, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    stream
                        .launch_builder(&self.rt.f_fmm_scan_blocks)
                        .arg(&*d_s0)
                        .arg(&mut *d_s1)
                        .arg(&mut *d_s2)
                        .arg(&nb_i32)
                        .arg(&no_sentinel)
                        .launch(cfg_b)
                        .unwrap();
                }
                if num_super > 1 {
                    assert!(
                        num_super <= SCAN_BLOCK,
                        "octree exceeds GPU 3-level scan limit (16.7M nodes)"
                    );
                    let ns_i32 = num_super as i32;
                    let cfg_s = LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (SCAN_BLOCK as u32, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        stream
                            .launch_builder(&self.rt.f_fmm_scan_blocks)
                            .arg(&*d_s2)
                            .arg(&mut *d_s3)
                            .arg(&mut *d_s4)
                            .arg(&ns_i32)
                            .arg(&no_sentinel)
                            .launch(cfg_s)
                            .unwrap();
                        stream
                            .launch_builder(&self.rt.f_fmm_scan_add)
                            .arg(&mut *d_s1)
                            .arg(&*d_s3)
                            .arg(&nb_i32)
                            .arg(&no_sentinel)
                            .launch(cfg_b)
                            .unwrap();
                    }
                }
                unsafe {
                    stream
                        .launch_builder(&self.rt.f_fmm_scan_add)
                        .arg(d_out)
                        .arg(&*d_s1)
                        .arg(&num_nodes_i32)
                        .arg(&total)
                        .launch(cfg_n)
                        .unwrap();
                }
            };

            run_gpu_scan(
                buf.d_m2l_counts.as_ref().unwrap(),
                buf.d_m2l_offsets.as_mut().unwrap(),
                buf.d_scan0.as_mut().unwrap(),
                buf.d_scan1.as_mut().unwrap(),
                buf.d_scan2.as_mut().unwrap(),
                buf.d_scan3.as_mut().unwrap(),
                buf.d_scan4.as_mut().unwrap(),
                m2l_total as i32,
            );
            run_gpu_scan(
                buf.d_p2p_counts.as_ref().unwrap(),
                buf.d_p2p_offsets.as_mut().unwrap(),
                buf.d_scan0.as_mut().unwrap(),
                buf.d_scan1.as_mut().unwrap(),
                buf.d_scan2.as_mut().unwrap(),
                buf.d_scan3.as_mut().unwrap(),
                buf.d_scan4.as_mut().unwrap(),
                p2p_total as i32,
            );

            // GPU 1-pass CSR scatter for M2L & P2P lists.
            ensure_device_uninit(stream, &mut buf.d_m2l_src, m2l_total);
            ensure_device_uninit(stream, &mut buf.d_p2p_ranges, p2p_total);

            if m2l_total > 0 {
                stream
                    .memcpy_dtod(
                        &buf.d_m2l_offsets.as_ref().unwrap().slice(0..num_nodes),
                        &mut buf.d_cursor.as_mut().unwrap().slice_mut(0..num_nodes),
                    )
                    .unwrap();
                let cnt_i32 = m2l_total as i32;
                let cfg = LaunchConfig {
                    grid_dim: ((m2l_total as u32).div_ceil(DTT_BLOCK), 1, 1),
                    block_dim: (DTT_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    stream
                        .launch_builder(&self.rt.f_fmm_scatter_m2l_csr)
                        .arg(buf.d_m2l_pairs.as_ref().unwrap())
                        .arg(&cnt_i32)
                        .arg(buf.d_cursor.as_mut().unwrap())
                        .arg(buf.d_m2l_src.as_mut().unwrap())
                        .launch(cfg)
                        .unwrap();
                }
            }

            if p2p_total > 0 {
                stream
                    .memcpy_dtod(
                        &buf.d_p2p_offsets.as_ref().unwrap().slice(0..num_nodes),
                        &mut buf.d_cursor.as_mut().unwrap().slice_mut(0..num_nodes),
                    )
                    .unwrap();
                let cnt_i32 = p2p_total as i32;
                let cfg = LaunchConfig {
                    grid_dim: ((p2p_total as u32).div_ceil(DTT_BLOCK), 1, 1),
                    block_dim: (DTT_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    stream
                        .launch_builder(&self.rt.f_fmm_scatter_p2p_csr)
                        .arg(buf.d_p2p_pairs.as_ref().unwrap())
                        .arg(&cnt_i32)
                        .arg(buf.d_node_topo.as_ref().unwrap())
                        .arg(buf.d_cursor.as_mut().unwrap())
                        .arg(buf.d_p2p_ranges.as_mut().unwrap())
                        .launch(cfg)
                        .unwrap();
                }
            }

            // GPU Near-Field P2P (pure CSR, zero barriers inside loop, 4-warp 2-target shuffle).
            if num_tiles > 0 {
                let p2p_cfg = LaunchConfig {
                    grid_dim: (num_tiles as u32, 1, 1),
                    block_dim: (P2P_BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: 0,
                };
                let d_bodies = buf.d_bodies.as_ref().unwrap();
                let d_tiles = buf.d_tiles.as_ref().unwrap();
                let d_p2p_offsets = buf.d_p2p_offsets.as_ref().unwrap();
                let d_p2p_ranges = buf.d_p2p_ranges.as_ref().unwrap();
                let d_p2p_out = buf.d_p2p_out.as_mut().unwrap();

                unsafe {
                    stream
                        .launch_builder(&fk.p2p)
                        .arg(d_bodies)
                        .arg(d_tiles)
                        .arg(d_p2p_offsets)
                        .arg(d_p2p_ranges)
                        .arg(d_p2p_out)
                        .arg(&num_tiles_i32)
                        .arg(&eps2)
                        .launch(p2p_cfg)
                        .unwrap();
                }
            }
        }
        if let Some(t) = timings.as_deref_mut() {
            stream.synchronize().unwrap();
            t.gpu_kernel_ms = t_p2p.elapsed().as_secs_f64() * 1e3;
        }

        // 3b. GPU Far-Field Pipeline: P2M -> M2M (levels) -> M2L (GPU CSR) -> L2L (levels) -> L2P + Scatter.
        let t_far = Instant::now();
        {
            // (1) P2M on all leaves
            if num_leaves > 0 {
                let p2m_fn = if p <= 6 { &fk.p2m_p6 } else { &fk.p2m_p10 };
                let smem = (FMM_WARPS_PER_BLOCK as usize) * 2 * nc * size_of::<T>();
                let cfg = LaunchConfig {
                    grid_dim: ((num_leaves as u32).div_ceil(FMM_WARPS_PER_BLOCK), 1, 1),
                    block_dim: (FMM_WARP_BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: smem as u32,
                };
                let d_bodies = buf.d_bodies.as_ref().unwrap();
                let d_node_geom = buf.d_node_geom.as_ref().unwrap();
                let d_node_topo = buf.d_node_topo.as_ref().unwrap();
                let d_leaves = buf.d_leaves.as_ref().unwrap();
                let d_mfull = buf.d_mfull.as_mut().unwrap();
                unsafe {
                    stream
                        .launch_builder(p2m_fn)
                        .arg(d_bodies)
                        .arg(d_node_geom)
                        .arg(d_node_topo)
                        .arg(d_leaves)
                        .arg(d_mfull)
                        .arg(&num_leaves_i32)
                        .arg(&p_i32)
                        .launch(cfg)
                        .unwrap();
                }
            }

            // (2) Bottom-up M2M across internal tree levels
            if level_internal_count > 0 {
                let m2m_fn = if p <= 6 { &fk.m2m_p6 } else { &fk.m2m_p10 };
                let smem = (FMM_WARPS_PER_BLOCK as usize) * 2 * (nc + nf) * size_of::<T>();
                let d_node_geom = buf.d_node_geom.as_ref().unwrap();
                let d_node_topo = buf.d_node_topo.as_ref().unwrap();
                let d_level_nodes = buf.d_level_nodes.as_ref().unwrap();
                let d_mfull = buf.d_mfull.as_mut().unwrap();
                for &(lvl_start, lvl_count) in level_ranges.iter().rev() {
                    if lvl_count <= 0 {
                        continue;
                    }
                    let cfg = LaunchConfig {
                        grid_dim: ((lvl_count as u32).div_ceil(FMM_WARPS_PER_BLOCK), 1, 1),
                        block_dim: (FMM_WARP_BLOCK_SIZE, 1, 1),
                        shared_mem_bytes: smem as u32,
                    };
                    unsafe {
                        stream
                            .launch_builder(m2m_fn)
                            .arg(d_node_geom)
                            .arg(d_node_topo)
                            .arg(d_level_nodes)
                            .arg(&mut *d_mfull)
                            .arg(&lvl_start)
                            .arg(&lvl_count)
                            .arg(&p_i32)
                            .launch(cfg)
                            .unwrap();
                    }
                }
            }

            // (3) GPU-built CSR M2L on all nodes (zero tree traversal!)
            {
                let m2l_fn = if p <= 6 { &fk.m2l_p6 } else { &fk.m2l_p10 };
                let nfull = (2 * p + 1) * (2 * p + 1);
                let smem = (M2L_WARPS_PER_BLOCK as usize) * 2 * nfull * size_of::<T>();
                let cfg = LaunchConfig {
                    grid_dim: ((num_nodes as u32).div_ceil(M2L_WARPS_PER_BLOCK), 1, 1),
                    block_dim: (M2L_BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: smem as u32,
                };
                let d_node_geom = buf.d_node_geom.as_ref().unwrap();
                let d_target_order = buf.d_target_order.as_ref().unwrap();
                let d_m2l_offsets = buf.d_m2l_offsets.as_ref().unwrap();
                let d_m2l_src = buf.d_m2l_src.as_ref().unwrap();
                let d_mfull = buf.d_mfull.as_ref().unwrap();
                let d_lhalf = buf.d_lhalf.as_mut().unwrap();
                unsafe {
                    stream
                        .launch_builder(m2l_fn)
                        .arg(d_node_geom)
                        .arg(d_target_order)
                        .arg(d_m2l_offsets)
                        .arg(d_m2l_src)
                        .arg(d_mfull)
                        .arg(d_lhalf)
                        .arg(&num_nodes_i32)
                        .arg(&p_i32)
                        .launch(cfg)
                        .unwrap();
                }
            }

            // (4) Top-down L2L across internal tree levels
            if level_internal_count > 0 {
                let l2l_fn = if p <= 6 { &fk.l2l_p6 } else { &fk.l2l_p10 };
                let smem = (FMM_WARPS_PER_BLOCK as usize) * 2 * (nc + 2 * nf) * size_of::<T>();
                let d_node_geom = buf.d_node_geom.as_ref().unwrap();
                let d_node_topo = buf.d_node_topo.as_ref().unwrap();
                let d_level_nodes = buf.d_level_nodes.as_ref().unwrap();
                let d_lhalf = buf.d_lhalf.as_mut().unwrap();
                for &(lvl_start, lvl_count) in &level_ranges {
                    if lvl_count <= 0 {
                        continue;
                    }
                    let cfg = LaunchConfig {
                        grid_dim: ((lvl_count as u32).div_ceil(FMM_WARPS_PER_BLOCK), 1, 1),
                        block_dim: (FMM_WARP_BLOCK_SIZE, 1, 1),
                        shared_mem_bytes: smem as u32,
                    };
                    unsafe {
                        stream
                            .launch_builder(l2l_fn)
                            .arg(d_node_geom)
                            .arg(d_node_topo)
                            .arg(d_level_nodes)
                            .arg(&mut *d_lhalf)
                            .arg(&lvl_start)
                            .arg(&lvl_count)
                            .arg(&p_i32)
                            .launch(cfg)
                            .unwrap();
                    }
                }
            }

            // (5) Fused L2P + P2P combine + direct GPU scatter to original particle indices
            if num_tiles > 0 {
                let l2p_fn = if p <= 6 { &fk.l2p_p6 } else { &fk.l2p_p10 };
                let smem = (FMM_WARPS_PER_BLOCK as usize) * 4 * nc * size_of::<T>();
                let cfg = LaunchConfig {
                    grid_dim: ((num_tiles as u32).div_ceil(FMM_WARPS_PER_BLOCK), 1, 1),
                    block_dim: (FMM_WARP_BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: smem as u32,
                };
                let d_bodies = buf.d_bodies.as_ref().unwrap();
                let d_node_geom = buf.d_node_geom.as_ref().unwrap();
                let d_tiles = buf.d_tiles.as_ref().unwrap();
                let d_lhalf = buf.d_lhalf.as_ref().unwrap();
                let d_p2p_out = buf.d_p2p_out.as_ref().unwrap();
                let d_perm = buf.d_perm.as_ref().unwrap();
                let d_out = buf.d_out.as_mut().unwrap();
                unsafe {
                    stream
                        .launch_builder(l2p_fn)
                        .arg(d_bodies)
                        .arg(d_node_geom)
                        .arg(d_tiles)
                        .arg(d_lhalf)
                        .arg(d_p2p_out)
                        .arg(d_perm)
                        .arg(d_out)
                        .arg(&num_tiles_i32)
                        .arg(&p_i32)
                        .arg(&g_one)
                        .launch(cfg)
                        .unwrap();
                }
            }
        }
        if let Some(t) = timings.as_deref_mut() {
            stream.synchronize().unwrap();
            t.gpu_kernel2_ms = t_far.elapsed().as_secs_f64() * 1e3;
        }

        let t_d2h = Instant::now();
        let h_out = download_into_pinned(
            ctx,
            stream,
            buf.d_out.as_ref().unwrap(),
            &mut buf.h_out,
            n,
        );
        stream.synchronize().unwrap();
        if let Some(t) = timings.as_deref_mut() {
            t.d2h_ms = t_d2h.elapsed().as_secs_f64() * 1e3;
        }

        // Output is already scattered to original particle indices on the GPU!
        let t_post = Instant::now();
        let acc_scale = params.g * inv_scale * inv_scale;
        let pot_scale = params.g * inv_scale;
        let res = unpack_out4_to_force_result(h_out, acc_scale, pot_scale);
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
