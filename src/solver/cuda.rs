use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DeviceRepr, DriverError,
    LaunchConfig, PushKernelArg, ValidAsZeroBits,
};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};
use rayon::prelude::*;

use crate::octree::{MAX_TRAVERSAL_STACK, NO_CHILD, Octree};
use crate::parallel::{current_num_threads, run_in_pool};
use crate::solver::fmm::{
    Complex, build_multipoles_full, collect_task_roots, finish_downward_and_l2p, fmm_mac,
    harmonic_idx, num_coeffs,
};
use crate::types::{ForceResult, GravitySolver, Particles, SimParams, Vec3};

const KERNEL_SRC: &str = include_str!("../../cuda/nbody_kernels.cu");
const TILE_SIZE: u32 = 256;
const BH_BLOCK_SIZE: u32 = 256;
const P2P_BLOCK_SIZE: u32 = 256;
const M2L_BLOCK_SIZE: u32 = 128;
const PARALLEL_CONVERT_THRESHOLD: usize = 16_384;

const _: () = assert!(MAX_TRAVERSAL_STACK <= 256);

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Numerical precision mode for CUDA GPU gravity kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuPrecision {
    /// Automatically pick `Fp64` on high-FP64 GPUs (A100/H100/B200) and `DoubleFp32`
    /// emulation on consumer GPUs with weak FP64 (e.g. RTX 30/40/50 series).
    Auto,
    /// Native IEEE-754 double precision (`double`).
    Fp64,
    /// Double-FP32 (Dekker-Knuth double-single) ~48-bit precision using pure FP32 FMA units.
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
    /// Hardware FP32:FP64 throughput ratio (`2` on datacenter GPUs, `32`-`64` on GeForce).
    pub fp32_to_fp64_ratio: i32,
    /// Precision selected by `GpuPrecision::Auto`.
    pub recommended_precision: GpuPrecision,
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

/// Generic GPU scalar abstraction eliminating fp64 / df32 / fp32 boilerplate on the Rust side.
trait GpuScalar: DeviceRepr + ValidAsZeroBits + Copy + Default + Send + Sync + 'static {
    type MacScalar: DeviceRepr + ValidAsZeroBits + Copy + Default + Send + Sync + 'static;

    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn mac_from_f64(v: f64) -> Self::MacScalar;

    fn direct_fn(rt: &CudaRuntime) -> &CudaFunction;
    fn bh_fn(rt: &CudaRuntime) -> &CudaFunction;
    fn p2p_fn(rt: &CudaRuntime) -> &CudaFunction;
    fn m2l_fn(rt: &CudaRuntime) -> &CudaFunction;
}

impl GpuScalar for f64 {
    type MacScalar = f64;
    #[inline]
    fn from_f64(v: f64) -> Self { v }
    #[inline]
    fn to_f64(self) -> f64 { self }
    #[inline]
    fn mac_from_f64(v: f64) -> f64 { v }
    fn direct_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_direct_fp64 }
    fn bh_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_bh_fp64 }
    fn p2p_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_p2p_fp64 }
    fn m2l_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_m2l_fp64 }
}

impl GpuScalar for Df32 {
    type MacScalar = f32;
    #[inline]
    fn from_f64(v: f64) -> Self { Df32::from_f64(v) }
    #[inline]
    fn to_f64(self) -> f64 { self.to_f64() }
    #[inline]
    fn mac_from_f64(v: f64) -> f32 { v as f32 }
    fn direct_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_direct_df32 }
    fn bh_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_bh_df32 }
    fn p2p_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_p2p_df32 }
    fn m2l_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_m2l_df32 }
}

impl GpuScalar for f32 {
    type MacScalar = f32;
    #[inline]
    fn from_f64(v: f64) -> Self { v as f32 }
    #[inline]
    fn to_f64(self) -> f64 { self as f64 }
    #[inline]
    fn mac_from_f64(v: f64) -> f32 { v as f32 }
    fn direct_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_direct_fp32 }
    fn bh_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_bh_fp32 }
    fn p2p_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_p2p_fp32 }
    fn m2l_fn(rt: &CudaRuntime) -> &CudaFunction { &rt.f_m2l_fp32 }
}

#[inline]
fn nearest_pow2(v: f64) -> f64 {
    2.0_f64.powi(v.max(1e-30).log2().round() as i32)
}

fn convert_slice<T: GpuScalar>(src: &[f64]) -> Vec<T> {
    if src.len() >= PARALLEL_CONVERT_THRESHOLD {
        src.par_iter().map(|&v| T::from_f64(v)).collect()
    } else {
        src.iter().map(|&v| T::from_f64(v)).collect()
    }
}

fn convert_shifted_scaled<T: GpuScalar>(src: &[f64], shift: f64, inv_scale: f64) -> Vec<T> {
    if src.len() >= PARALLEL_CONVERT_THRESHOLD {
        src.par_iter()
            .map(|&v| T::from_f64((v - shift) * inv_scale))
            .collect()
    } else {
        src.iter()
            .map(|&v| T::from_f64((v - shift) * inv_scale))
            .collect()
    }
}

fn to_f64_scaled_vec<T: GpuScalar>(src: &[T], scale: f64) -> Vec<f64> {
    if src.len() >= PARALLEL_CONVERT_THRESHOLD {
        src.par_iter().map(|&v| v.to_f64() * scale).collect()
    } else {
        src.iter().map(|&v| v.to_f64() * scale).collect()
    }
}

fn ensure_upload<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    slot: &mut Option<CudaSlice<T>>,
    data: &[T],
) {
    let len = data.len();
    if len == 0 {
        if slot.is_none() {
            *slot = Some(stream.alloc_zeros::<T>(1).unwrap());
        }
        return;
    }
    if let Some(buf) = slot.as_mut()
        && buf.len() >= len
    {
        let mut view = buf.slice_mut(0..len);
        stream.memcpy_htod(data, &mut view).unwrap();
        return;
    }
    *slot = Some(stream.clone_htod(data).unwrap());
}

fn ensure_zeros<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    slot: &mut Option<CudaSlice<T>>,
    len: usize,
) {
    let cap = len.max(1);
    if let Some(buf) = slot.as_mut()
        && buf.len() >= cap
    {
        let mut view = buf.slice_mut(0..cap);
        stream.memset_zeros(&mut view).unwrap();
        return;
    }
    *slot = Some(stream.alloc_zeros::<T>(cap).unwrap());
}

fn download_vec<T: DeviceRepr + Copy + Default>(
    stream: &Arc<CudaStream>,
    buf: &CudaSlice<T>,
    len: usize,
) -> Vec<T> {
    let mut out = vec![T::default(); len];
    if len > 0 {
        stream.memcpy_dtoh(&buf.slice(0..len), &mut out).unwrap();
    }
    out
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

    f_bh_fp64: CudaFunction,
    f_bh_df32: CudaFunction,
    f_bh_fp32: CudaFunction,

    f_p2p_fp64: CudaFunction,
    f_p2p_df32: CudaFunction,
    f_p2p_fp32: CudaFunction,

    f_m2l_fp64: CudaFunction,
    f_m2l_df32: CudaFunction,
    f_m2l_fp32: CudaFunction,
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
            f_bh_fp64: load("barnes_hut_fp64")?,
            f_bh_df32: load("barnes_hut_df32")?,
            f_bh_fp32: load("barnes_hut_fp32")?,
            f_p2p_fp64: load("fmm_p2p_fp64")?,
            f_p2p_df32: load("fmm_p2p_df32")?,
            f_p2p_fp32: load("fmm_p2p_fp32")?,
            f_m2l_fp64: load("fmm_m2l_fp64")?,
            f_m2l_df32: load("fmm_m2l_df32")?,
            f_m2l_fp32: load("fmm_m2l_fp32")?,
            ctx,
            stream,
            module,
            info: GpuDeviceInfo {
                ordinal,
                name,
                compute_capability,
                total_mem_bytes,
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
// 1. GPU Direct O(N^2) Shared-Memory Tiled Solver
// =============================================================================

struct DirectBuffers<T> {
    d_x: Option<CudaSlice<T>>,
    d_y: Option<CudaSlice<T>>,
    d_z: Option<CudaSlice<T>>,
    d_m: Option<CudaSlice<T>>,
    d_ax: Option<CudaSlice<T>>,
    d_ay: Option<CudaSlice<T>>,
    d_az: Option<CudaSlice<T>>,
    d_pot: Option<CudaSlice<T>>,
}

impl<T> Default for DirectBuffers<T> {
    fn default() -> Self {
        Self {
            d_x: None,
            d_y: None,
            d_z: None,
            d_m: None,
            d_ax: None,
            d_ay: None,
            d_az: None,
            d_pot: None,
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

    fn run_typed<T: HasDirectCache>(&self, particles: &Particles, params: &SimParams) -> ForceResult {
        let n = particles.len();
        let stream = &self.rt.stream;

        let (center, root_scale) = compute_particles_center_scale(particles, params.softening);
        let inv_scale = 1.0 / root_scale;
        let hx = convert_shifted_scaled::<T>(&particles.x, center.x, inv_scale);
        let hy = convert_shifted_scaled::<T>(&particles.y, center.y, inv_scale);
        let hz = convert_shifted_scaled::<T>(&particles.z, center.z, inv_scale);
        let hm = convert_slice::<T>(&particles.mass);

        let n_i32 = i32::try_from(n).expect("particle count exceeds i32::MAX");
        let g_one = T::from_f64(1.0);
        let eps_scaled = params.softening * inv_scale;
        let eps2 = T::from_f64(eps_scaled * eps_scaled);
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(TILE_SIZE), 1, 1),
            block_dim: (TILE_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };

        let (h_ax, h_ay, h_az, h_pot) = {
            let mut guard = self.cache.lock().unwrap();
            let buf = T::direct_buffers(&mut guard);
            ensure_upload(stream, &mut buf.d_x, &hx);
            ensure_upload(stream, &mut buf.d_y, &hy);
            ensure_upload(stream, &mut buf.d_z, &hz);
            ensure_upload(stream, &mut buf.d_m, &hm);
            ensure_zeros(stream, &mut buf.d_ax, n);
            ensure_zeros(stream, &mut buf.d_ay, n);
            ensure_zeros(stream, &mut buf.d_az, n);
            ensure_zeros(stream, &mut buf.d_pot, n);

            let d_x = buf.d_x.as_ref().unwrap();
            let d_y = buf.d_y.as_ref().unwrap();
            let d_z = buf.d_z.as_ref().unwrap();
            let d_m = buf.d_m.as_ref().unwrap();
            let d_ax = buf.d_ax.as_mut().unwrap();
            let d_ay = buf.d_ay.as_mut().unwrap();
            let d_az = buf.d_az.as_mut().unwrap();
            let d_pot = buf.d_pot.as_mut().unwrap();

            unsafe {
                stream
                    .launch_builder(T::direct_fn(&self.rt))
                    .arg(d_x)
                    .arg(d_y)
                    .arg(d_z)
                    .arg(d_m)
                    .arg(d_ax)
                    .arg(d_ay)
                    .arg(d_az)
                    .arg(d_pot)
                    .arg(&n_i32)
                    .arg(&g_one)
                    .arg(&eps2)
                    .launch(cfg)
                    .unwrap();
            }

            (
                download_vec(stream, buf.d_ax.as_ref().unwrap(), n),
                download_vec(stream, buf.d_ay.as_ref().unwrap(), n),
                download_vec(stream, buf.d_az.as_ref().unwrap(), n),
                download_vec(stream, buf.d_pot.as_ref().unwrap(), n),
            )
        };

        let acc_scale = params.g * inv_scale * inv_scale;
        let pot_scale = params.g * inv_scale;
        ForceResult {
            ax: to_f64_scaled_vec(&h_ax, acc_scale),
            ay: to_f64_scaled_vec(&h_ay, acc_scale),
            az: to_f64_scaled_vec(&h_az, acc_scale),
            potential: to_f64_scaled_vec(&h_pot, pot_scale),
        }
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
            GpuPrecision::Fp64 => self.run_typed::<f64>(particles, params),
            GpuPrecision::DoubleFp32 => self.run_typed::<Df32>(particles, params),
            GpuPrecision::Fp32 | GpuPrecision::Auto => self.run_typed::<f32>(particles, params),
        }
    }
}

// =============================================================================
// 2. GPU Barnes-Hut O(N log N) Warp-Coherent Octree Solver
// =============================================================================

struct BhBuffers<T, MacT> {
    d_x: Option<CudaSlice<T>>,
    d_y: Option<CudaSlice<T>>,
    d_z: Option<CudaSlice<T>>,
    d_m: Option<CudaSlice<T>>,
    d_cx: Option<CudaSlice<T>>,
    d_cy: Option<CudaSlice<T>>,
    d_cz: Option<CudaSlice<T>>,
    d_nm: Option<CudaSlice<T>>,
    d_s2: Option<CudaSlice<MacT>>,
    d_start: Option<CudaSlice<i32>>,
    d_end: Option<CudaSlice<i32>>,
    d_leaf: Option<CudaSlice<i32>>,
    d_children: Option<CudaSlice<i32>>,
    d_ax: Option<CudaSlice<T>>,
    d_ay: Option<CudaSlice<T>>,
    d_az: Option<CudaSlice<T>>,
    d_pot: Option<CudaSlice<T>>,
}

impl<T, MacT> Default for BhBuffers<T, MacT> {
    fn default() -> Self {
        Self {
            d_x: None,
            d_y: None,
            d_z: None,
            d_m: None,
            d_cx: None,
            d_cy: None,
            d_cz: None,
            d_nm: None,
            d_s2: None,
            d_start: None,
            d_end: None,
            d_leaf: None,
            d_children: None,
            d_ax: None,
            d_ay: None,
            d_az: None,
            d_pot: None,
        }
    }
}

#[derive(Default)]
enum BhCache {
    #[default]
    Empty,
    Fp64(BhBuffers<f64, f64>),
    Df32(BhBuffers<Df32, f32>),
    Fp32(BhBuffers<f32, f32>),
}

trait HasBhCache: GpuScalar {
    fn bh_buffers(cache: &mut BhCache) -> &mut BhBuffers<Self, Self::MacScalar>;
}

impl HasBhCache for f64 {
    fn bh_buffers(cache: &mut BhCache) -> &mut BhBuffers<Self, Self::MacScalar> {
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
    fn bh_buffers(cache: &mut BhCache) -> &mut BhBuffers<Self, Self::MacScalar> {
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
    fn bh_buffers(cache: &mut BhCache) -> &mut BhBuffers<Self, Self::MacScalar> {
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

    fn run_typed<T: HasBhCache>(&self, tree: &Octree, params: &SimParams) -> ForceResult {
        let n = tree.x.len();
        let num_nodes = tree.nodes.len();

        let root_center = tree.nodes[0].center;
        let root_scale = nearest_pow2(tree.nodes[0].half_size.max(params.softening).max(1e-30));
        let inv_scale = 1.0 / root_scale;

        let mut com_x = Vec::with_capacity(num_nodes);
        let mut com_y = Vec::with_capacity(num_nodes);
        let mut com_z = Vec::with_capacity(num_nodes);
        let mut node_mass = Vec::with_capacity(num_nodes);
        let mut node_size2 = Vec::with_capacity(num_nodes);
        let mut node_start = Vec::with_capacity(num_nodes);
        let mut node_end = Vec::with_capacity(num_nodes);
        let mut node_is_leaf = Vec::with_capacity(num_nodes);
        let mut node_children = Vec::with_capacity(num_nodes * 8);

        for node in &tree.nodes {
            com_x.push(T::from_f64((node.com.x - root_center.x) * inv_scale));
            com_y.push(T::from_f64((node.com.y - root_center.y) * inv_scale));
            com_z.push(T::from_f64((node.com.z - root_center.z) * inv_scale));
            node_mass.push(T::from_f64(node.total_mass));
            let s = node.size() * inv_scale;
            node_size2.push(T::mac_from_f64(s * s));
            node_start.push(i32::try_from(node.start).expect("node.start exceeds i32::MAX"));
            node_end.push(i32::try_from(node.end).expect("node.end exceeds i32::MAX"));
            node_is_leaf.push(i32::from(node.is_leaf));
            for &c in &node.children {
                node_children.push(if c == NO_CHILD {
                    -1i32
                } else {
                    i32::try_from(c).expect("child index exceeds i32::MAX")
                });
            }
        }

        let hx = convert_shifted_scaled::<T>(&tree.x, root_center.x, inv_scale);
        let hy = convert_shifted_scaled::<T>(&tree.y, root_center.y, inv_scale);
        let hz = convert_shifted_scaled::<T>(&tree.z, root_center.z, inv_scale);
        let hm = convert_slice::<T>(&tree.mass);

        let n_i32 = i32::try_from(n).expect("particle count exceeds i32::MAX");
        let theta2 = T::mac_from_f64(self.theta * self.theta);
        let g_one = T::from_f64(1.0);
        let eps_scaled = params.softening * inv_scale;
        let eps2 = T::from_f64(eps_scaled * eps_scaled);
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(BH_BLOCK_SIZE), 1, 1),
            block_dim: (BH_BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };

        let stream = &self.rt.stream;
        let (h_ax, h_ay, h_az, h_pot) = {
            let mut guard = self.cache.lock().unwrap();
            let buf = T::bh_buffers(&mut guard);
            ensure_upload(stream, &mut buf.d_x, &hx);
            ensure_upload(stream, &mut buf.d_y, &hy);
            ensure_upload(stream, &mut buf.d_z, &hz);
            ensure_upload(stream, &mut buf.d_m, &hm);
            ensure_upload(stream, &mut buf.d_cx, &com_x);
            ensure_upload(stream, &mut buf.d_cy, &com_y);
            ensure_upload(stream, &mut buf.d_cz, &com_z);
            ensure_upload(stream, &mut buf.d_nm, &node_mass);
            ensure_upload(stream, &mut buf.d_s2, &node_size2);
            ensure_upload(stream, &mut buf.d_start, &node_start);
            ensure_upload(stream, &mut buf.d_end, &node_end);
            ensure_upload(stream, &mut buf.d_leaf, &node_is_leaf);
            ensure_upload(stream, &mut buf.d_children, &node_children);
            ensure_zeros(stream, &mut buf.d_ax, n);
            ensure_zeros(stream, &mut buf.d_ay, n);
            ensure_zeros(stream, &mut buf.d_az, n);
            ensure_zeros(stream, &mut buf.d_pot, n);

            let d_x = buf.d_x.as_ref().unwrap();
            let d_y = buf.d_y.as_ref().unwrap();
            let d_z = buf.d_z.as_ref().unwrap();
            let d_m = buf.d_m.as_ref().unwrap();
            let d_cx = buf.d_cx.as_ref().unwrap();
            let d_cy = buf.d_cy.as_ref().unwrap();
            let d_cz = buf.d_cz.as_ref().unwrap();
            let d_nm = buf.d_nm.as_ref().unwrap();
            let d_s2 = buf.d_s2.as_ref().unwrap();
            let d_start = buf.d_start.as_ref().unwrap();
            let d_end = buf.d_end.as_ref().unwrap();
            let d_leaf = buf.d_leaf.as_ref().unwrap();
            let d_children = buf.d_children.as_ref().unwrap();
            let d_ax = buf.d_ax.as_mut().unwrap();
            let d_ay = buf.d_ay.as_mut().unwrap();
            let d_az = buf.d_az.as_mut().unwrap();
            let d_pot = buf.d_pot.as_mut().unwrap();

            unsafe {
                stream
                    .launch_builder(T::bh_fn(&self.rt))
                    .arg(d_x)
                    .arg(d_y)
                    .arg(d_z)
                    .arg(d_m)
                    .arg(d_cx)
                    .arg(d_cy)
                    .arg(d_cz)
                    .arg(d_nm)
                    .arg(d_s2)
                    .arg(d_start)
                    .arg(d_end)
                    .arg(d_leaf)
                    .arg(d_children)
                    .arg(d_ax)
                    .arg(d_ay)
                    .arg(d_az)
                    .arg(d_pot)
                    .arg(&n_i32)
                    .arg(&theta2)
                    .arg(&g_one)
                    .arg(&eps2)
                    .launch(cfg)
                    .unwrap();
            }

            (
                download_vec(stream, buf.d_ax.as_ref().unwrap(), n),
                download_vec(stream, buf.d_ay.as_ref().unwrap(), n),
                download_vec(stream, buf.d_az.as_ref().unwrap(), n),
                download_vec(stream, buf.d_pot.as_ref().unwrap(), n),
            )
        };

        let acc_scale = params.g * inv_scale * inv_scale;
        let pot_scale = params.g * inv_scale;
        let tree_ax = to_f64_scaled_vec(&h_ax, acc_scale);
        let tree_ay = to_f64_scaled_vec(&h_ay, acc_scale);
        let tree_az = to_f64_scaled_vec(&h_az, acc_scale);
        let tree_pot = to_f64_scaled_vec(&h_pot, pot_scale);

        scatter_tree_result(tree, &tree_ax, &tree_ay, &tree_az, &tree_pot)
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
            GpuPrecision::Fp64 => self.run_typed::<f64>(&tree, params),
            GpuPrecision::DoubleFp32 => self.run_typed::<Df32>(&tree, params),
            GpuPrecision::Fp32 | GpuPrecision::Auto => self.run_typed::<f32>(&tree, params),
        }
    }
}

// =============================================================================
// 3. GPU-Accelerated 3D Solid-Harmonics FMM O(N) Solver (GPU P2P + GPU M2L)
// =============================================================================

struct FmmBuffers<T> {
    d_x: Option<CudaSlice<T>>,
    d_y: Option<CudaSlice<T>>,
    d_z: Option<CudaSlice<T>>,
    d_m: Option<CudaSlice<T>>,
    d_pleaf: Option<CudaSlice<i32>>,
    d_p2p_off: Option<CudaSlice<i64>>,
    d_p2p_s0: Option<CudaSlice<i32>>,
    d_p2p_s1: Option<CudaSlice<i32>>,
    d_ax: Option<CudaSlice<T>>,
    d_ay: Option<CudaSlice<T>>,
    d_az: Option<CudaSlice<T>>,
    d_pot: Option<CudaSlice<T>>,
    d_cx: Option<CudaSlice<T>>,
    d_cy: Option<CudaSlice<T>>,
    d_cz: Option<CudaSlice<T>>,
    d_rsrc: Option<CudaSlice<T>>,
    d_rtgt: Option<CudaSlice<T>>,
    d_mre: Option<CudaSlice<T>>,
    d_mim: Option<CudaSlice<T>>,
    d_m2l_off: Option<CudaSlice<i64>>,
    d_m2l_src: Option<CudaSlice<i32>>,
    d_lre: Option<CudaSlice<T>>,
    d_lim: Option<CudaSlice<T>>,
}

impl<T> Default for FmmBuffers<T> {
    fn default() -> Self {
        Self {
            d_x: None,
            d_y: None,
            d_z: None,
            d_m: None,
            d_pleaf: None,
            d_p2p_off: None,
            d_p2p_s0: None,
            d_p2p_s1: None,
            d_ax: None,
            d_ay: None,
            d_az: None,
            d_pot: None,
            d_cx: None,
            d_cy: None,
            d_cz: None,
            d_rsrc: None,
            d_rtgt: None,
            d_mre: None,
            d_mim: None,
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

    fn run_typed<T: HasFmmCache>(&self, tree: &Octree, params: &SimParams) -> ForceResult {
        let n = tree.x.len();
        let num_nodes = tree.nodes.len();
        let p = self.order;
        let nc = num_coeffs(p);
        let nf = (p + 1) * (p + 1);

        // 1. Parallel CPU P2M + M2M upward pass & unpacked full multipoles.
        let m_full = build_multipoles_full(tree, p, self.max_leaf_size, params.num_threads);

        // 2. Build CSR M2L & P2P interaction lists via adaptive dual-tree traversal.
        let lists = build_fmm_csr_lists(tree, self.theta, params.softening, p, params.num_threads);

        let root_center = tree.nodes[0].center;
        let root_scale = nearest_pow2(tree.nodes[0].half_size.max(params.softening).max(1e-30));
        let inv_scale = 1.0 / root_scale;

        let hx = convert_shifted_scaled::<T>(&tree.x, root_center.x, inv_scale);
        let hy = convert_shifted_scaled::<T>(&tree.y, root_center.y, inv_scale);
        let hz = convert_shifted_scaled::<T>(&tree.z, root_center.z, inv_scale);
        let hm = convert_slice::<T>(&tree.mass);

        let n_i32 = i32::try_from(n).expect("particle count exceeds i32::MAX");
        let g_one = T::from_f64(1.0);
        let eps_scaled = params.softening * inv_scale;
        let eps2 = T::from_f64(eps_scaled * eps_scaled);
        let p2p_cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(P2P_BLOCK_SIZE), 1, 1),
            block_dim: (P2P_BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };

        let has_m2l = !lists.m2l_sources.is_empty();
        let mut r_tgt_raw = Vec::new();
        let (cx, cy, cz, r_src_norm, r_tgt_norm, mre, mim) = if has_m2l {
            let mut cx = Vec::with_capacity(num_nodes);
            let mut cy = Vec::with_capacity(num_nodes);
            let mut cz = Vec::with_capacity(num_nodes);
            let mut r_src_norm = Vec::with_capacity(num_nodes);
            let mut r_tgt_norm = Vec::with_capacity(num_nodes);
            r_tgt_raw.resize(num_nodes, 1.0);

            for (v, nd) in tree.nodes.iter().enumerate() {
                cx.push(T::from_f64((nd.center.x - root_center.x) * inv_scale));
                cy.push(T::from_f64((nd.center.y - root_center.y) * inv_scale));
                cz.push(T::from_f64((nd.center.z - root_center.z) * inv_scale));
                r_src_norm.push(T::from_f64(nd.max_radius * inv_scale));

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
                        (0.5 * self.theta * d_min).max(1e-30)
                    } else {
                        1.0
                    }
                };
                r_tgt_raw[v] = rt;
                r_tgt_norm.push(T::from_f64(rt * inv_scale));
            }

            let mut mre = vec![T::default(); num_nodes * nf];
            let mut mim = vec![T::default(); num_nodes * nf];
            for (v, nd) in tree.nodes.iter().enumerate() {
                let r_s = nd.max_radius;
                let base = v * nf;
                for deg in 0..=p {
                    let row_scale = if deg == 0 {
                        1.0
                    } else if r_s > 0.0 {
                        r_s.powi(-(deg as i32))
                    } else {
                        0.0
                    };
                    let row_start = base + deg * deg;
                    let row_end = base + (deg + 1) * (deg + 1);
                    for idx in row_start..row_end {
                        mre[idx] = T::from_f64(m_full[idx].re * row_scale);
                        mim[idx] = T::from_f64(m_full[idx].im * row_scale);
                    }
                }
            }

            (cx, cy, cz, r_src_norm, r_tgt_norm, mre, mim)
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        let stream = &self.rt.stream;
        let (h_ax, h_ay, h_az, h_pot, m2l_res) = {
            let mut guard = self.cache.lock().unwrap();
            let buf = T::fmm_buffers(&mut guard);

            ensure_upload(stream, &mut buf.d_x, &hx);
            ensure_upload(stream, &mut buf.d_y, &hy);
            ensure_upload(stream, &mut buf.d_z, &hz);
            ensure_upload(stream, &mut buf.d_m, &hm);
            ensure_upload(stream, &mut buf.d_pleaf, &lists.particle_leaf_idx);
            ensure_upload(stream, &mut buf.d_p2p_off, &lists.p2p_offsets);
            ensure_upload(stream, &mut buf.d_p2p_s0, &lists.p2p_src_start);
            ensure_upload(stream, &mut buf.d_p2p_s1, &lists.p2p_src_end);
            ensure_zeros(stream, &mut buf.d_ax, n);
            ensure_zeros(stream, &mut buf.d_ay, n);
            ensure_zeros(stream, &mut buf.d_az, n);
            ensure_zeros(stream, &mut buf.d_pot, n);

            // 3a. GPU Near-Field P2P
            {
                let d_x = buf.d_x.as_ref().unwrap();
                let d_y = buf.d_y.as_ref().unwrap();
                let d_z = buf.d_z.as_ref().unwrap();
                let d_m = buf.d_m.as_ref().unwrap();
                let d_pleaf = buf.d_pleaf.as_ref().unwrap();
                let d_p2p_off = buf.d_p2p_off.as_ref().unwrap();
                let d_p2p_s0 = buf.d_p2p_s0.as_ref().unwrap();
                let d_p2p_s1 = buf.d_p2p_s1.as_ref().unwrap();
                let d_ax = buf.d_ax.as_mut().unwrap();
                let d_ay = buf.d_ay.as_mut().unwrap();
                let d_az = buf.d_az.as_mut().unwrap();
                let d_pot = buf.d_pot.as_mut().unwrap();

                unsafe {
                    stream
                        .launch_builder(T::p2p_fn(&self.rt))
                        .arg(d_x)
                        .arg(d_y)
                        .arg(d_z)
                        .arg(d_m)
                        .arg(d_pleaf)
                        .arg(d_p2p_off)
                        .arg(d_p2p_s0)
                        .arg(d_p2p_s1)
                        .arg(d_ax)
                        .arg(d_ay)
                        .arg(d_az)
                        .arg(d_pot)
                        .arg(&n_i32)
                        .arg(&g_one)
                        .arg(&eps2)
                        .launch(p2p_cfg)
                        .unwrap();
                }
            }

            // 3b. GPU Far-Field M2L
            let m2l_res = if has_m2l {
                ensure_upload(stream, &mut buf.d_cx, &cx);
                ensure_upload(stream, &mut buf.d_cy, &cy);
                ensure_upload(stream, &mut buf.d_cz, &cz);
                ensure_upload(stream, &mut buf.d_rsrc, &r_src_norm);
                ensure_upload(stream, &mut buf.d_rtgt, &r_tgt_norm);
                ensure_upload(stream, &mut buf.d_mre, &mre);
                ensure_upload(stream, &mut buf.d_mim, &mim);
                ensure_upload(stream, &mut buf.d_m2l_off, &lists.m2l_offsets);
                ensure_upload(stream, &mut buf.d_m2l_src, &lists.m2l_sources);
                ensure_zeros(stream, &mut buf.d_lre, num_nodes * nc);
                ensure_zeros(stream, &mut buf.d_lim, num_nodes * nc);

                let num_nodes_i32 =
                    i32::try_from(num_nodes).expect("octree node count exceeds i32::MAX");
                let p_i32 = p as i32;
                let m2l_cfg = LaunchConfig {
                    grid_dim: (num_nodes as u32, 1, 1),
                    block_dim: (M2L_BLOCK_SIZE, 1, 1),
                    shared_mem_bytes: 0,
                };

                {
                    let d_cx = buf.d_cx.as_ref().unwrap();
                    let d_cy = buf.d_cy.as_ref().unwrap();
                    let d_cz = buf.d_cz.as_ref().unwrap();
                    let d_rsrc = buf.d_rsrc.as_ref().unwrap();
                    let d_rtgt = buf.d_rtgt.as_ref().unwrap();
                    let d_mre = buf.d_mre.as_ref().unwrap();
                    let d_mim = buf.d_mim.as_ref().unwrap();
                    let d_m2l_off = buf.d_m2l_off.as_ref().unwrap();
                    let d_m2l_src = buf.d_m2l_src.as_ref().unwrap();
                    let d_lre = buf.d_lre.as_mut().unwrap();
                    let d_lim = buf.d_lim.as_mut().unwrap();

                    unsafe {
                        stream
                            .launch_builder(T::m2l_fn(&self.rt))
                            .arg(d_cx)
                            .arg(d_cy)
                            .arg(d_cz)
                            .arg(d_rsrc)
                            .arg(d_rtgt)
                            .arg(d_mre)
                            .arg(d_mim)
                            .arg(d_m2l_off)
                            .arg(d_m2l_src)
                            .arg(d_lre)
                            .arg(d_lim)
                            .arg(&num_nodes_i32)
                            .arg(&p_i32)
                            .launch(m2l_cfg)
                            .unwrap();
                    }
                }

                Some((
                    download_vec(stream, buf.d_lre.as_ref().unwrap(), num_nodes * nc),
                    download_vec(stream, buf.d_lim.as_ref().unwrap(), num_nodes * nc),
                ))
            } else {
                None
            };

            (
                download_vec(stream, buf.d_ax.as_ref().unwrap(), n),
                download_vec(stream, buf.d_ay.as_ref().unwrap(), n),
                download_vec(stream, buf.d_az.as_ref().unwrap(), n),
                download_vec(stream, buf.d_pot.as_ref().unwrap(), n),
                m2l_res,
            )
        };

        let mut locals = vec![Complex::ZERO; num_nodes * nc];
        if let Some((lre, lim)) = m2l_res {
            for tgt in 0..num_nodes {
                if lists.m2l_offsets[tgt] == lists.m2l_offsets[tgt + 1] {
                    continue;
                }
                let inv_r = 1.0 / r_tgt_raw[tgt];
                let base = tgt * nc;
                for l in 0..=p {
                    let scale_l = inv_scale * inv_r.powi(l as i32);
                    for q in 0..=l {
                        let k = base + harmonic_idx(l, q);
                        locals[k] =
                            Complex::new(lre[k].to_f64() * scale_l, lim[k].to_f64() * scale_l);
                    }
                }
            }
        }

        let acc_scale = params.g * inv_scale * inv_scale;
        let pot_scale = params.g * inv_scale;
        let mut tree_ax = to_f64_scaled_vec(&h_ax, acc_scale);
        let mut tree_ay = to_f64_scaled_vec(&h_ay, acc_scale);
        let mut tree_az = to_f64_scaled_vec(&h_az, acc_scale);
        let mut tree_pot = to_f64_scaled_vec(&h_pot, pot_scale);

        // 4. Parallel CPU downward L2L + L2P pass accumulating far-field onto GPU P2P forces.
        finish_downward_and_l2p(
            tree,
            p,
            self.max_leaf_size,
            params.g,
            params.num_threads,
            &mut locals,
            &mut tree_ax,
            &mut tree_ay,
            &mut tree_az,
            &mut tree_pot,
        );

        scatter_tree_result(tree, &tree_ax, &tree_ay, &tree_az, &tree_pot)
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
            GpuPrecision::Fp64 => self.run_typed::<f64>(&tree, params),
            GpuPrecision::DoubleFp32 => self.run_typed::<Df32>(&tree, params),
            GpuPrecision::Fp32 | GpuPrecision::Auto => self.run_typed::<f32>(&tree, params),
        }
    }
}

// =============================================================================
// Shared Helpers
// =============================================================================

fn compute_particles_center_scale(particles: &Particles, softening: f64) -> (Vec3, f64) {
    let n = particles.len();
    let (min_x, min_y, min_z, max_x, max_y, max_z) = if n >= PARALLEL_CONVERT_THRESHOLD {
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

fn scatter_tree_result(
    tree: &Octree,
    tree_ax: &[f64],
    tree_ay: &[f64],
    tree_az: &[f64],
    tree_pot: &[f64],
) -> ForceResult {
    let n = tree.perm.len();
    let mut out = ForceResult::zeros(n);
    for tree_i in 0..n {
        let orig_i = tree.perm[tree_i];
        out.ax[orig_i] = tree_ax[tree_i];
        out.ay[orig_i] = tree_ay[tree_i];
        out.az[orig_i] = tree_az[tree_i];
        out.potential[orig_i] = tree_pot[tree_i];
    }
    out
}

struct FmmCsrLists {
    m2l_offsets: Vec<i64>,
    m2l_sources: Vec<i32>,
    particle_leaf_idx: Vec<i32>,
    p2p_offsets: Vec<i64>,
    p2p_src_start: Vec<i32>,
    p2p_src_end: Vec<i32>,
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

    let mut leaf_slot = vec![-1i32; num_nodes];
    let mut particle_leaf_idx = vec![0i32; n];
    for (slot, &node_u32) in tree.leaves.iter().enumerate() {
        let nid = node_u32 as usize;
        let slot_i32 = i32::try_from(slot).expect("leaf count exceeds i32::MAX");
        leaf_slot[nid] = slot_i32;
        let node = &tree.nodes[nid];
        particle_leaf_idx[node.start..node.end].fill(slot_i32);
    }

    let mut upper_m2l: Vec<Vec<i32>> = vec![Vec::new(); num_nodes];
    let mut task_roots = Vec::new();
    let mut is_task_root = vec![false; num_nodes];
    let mut task_id_of_node = vec![usize::MAX; num_nodes];

    let mut m2l_offsets = Vec::with_capacity(num_nodes + 1);
    let mut m2l_sources = Vec::new();
    let mut p2p_offsets = Vec::with_capacity(num_leaves + 1);
    let mut p2p_src_start = Vec::new();
    let mut p2p_src_end = Vec::new();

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
                        if ns.is_leaf && nt.is_leaf {
                            let lslot = leaf_slot[tgt] as usize - leaf_base;
                            local_p2p[lslot].push((
                                i32::try_from(ns.start).expect("node.start exceeds i32::MAX"),
                                i32::try_from(ns.end).expect("node.end exceeds i32::MAX"),
                            ));
                            continue;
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

                TaskCsrLists {
                    m2l: local_m2l,
                    p2p: local_p2p,
                }
            })
            .collect();

        m2l_offsets.push(0i64);
        let mut nid = 0usize;
        while nid < num_nodes {
            if is_task_root[nid] {
                let tid = task_id_of_node[nid];
                for list in &task_results[tid].m2l {
                    m2l_sources.extend_from_slice(list);
                    m2l_offsets.push(
                        i64::try_from(m2l_sources.len()).expect("M2L CSR offset exceeds i64::MAX"),
                    );
                }
                nid = tree.nodes[nid].subtree_end;
            } else {
                m2l_sources.extend_from_slice(&upper_m2l[nid]);
                m2l_offsets.push(
                    i64::try_from(m2l_sources.len()).expect("M2L CSR offset exceeds i64::MAX"),
                );
                nid += 1;
            }
        }

        p2p_offsets.push(0i64);
        for task in &task_results {
            for list in &task.p2p {
                for &(s0, s1) in list {
                    p2p_src_start.push(s0);
                    p2p_src_end.push(s1);
                }
                p2p_offsets.push(
                    i64::try_from(p2p_src_start.len()).expect("P2P CSR offset exceeds i64::MAX"),
                );
            }
        }
    });

    FmmCsrLists {
        m2l_offsets,
        m2l_sources,
        particle_leaf_idx,
        p2p_offsets,
        p2p_src_start,
        p2p_src_end,
    }
}
