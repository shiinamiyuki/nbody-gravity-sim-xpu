use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaStream, DeviceRepr, DriverError, LaunchConfig,
    PushKernelArg, ValidAsZeroBits,
};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};

use crate::octree::{NO_CHILD, Octree};
use crate::solver::fmm::{
    Complex, build_multipoles_full, finish_downward_and_l2p, fmm_mac, num_coeffs,
};
use crate::types::{ForceResult, GravitySolver, Particles, SimParams};

const KERNEL_SRC: &str = include_str!("../../cuda/nbody_kernels.cu");
const TILE_SIZE: u32 = 256;
const BH_BLOCK_SIZE: u32 = 256;
const P2P_BLOCK_SIZE: u32 = 256;
const M2L_BLOCK_SIZE: u32 = 128;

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
trait GpuScalar: DeviceRepr + ValidAsZeroBits + Copy + Default {
    type MacScalar: DeviceRepr + Copy;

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

fn convert_slice<T: GpuScalar>(src: &[f64]) -> Vec<T> {
    src.iter().map(|&v| T::from_f64(v)).collect()
}

fn to_f64_vec<T: GpuScalar>(src: Vec<T>) -> Vec<f64> {
    src.into_iter().map(T::to_f64).collect()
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

/// Compile `KERNEL_SRC` via NVRTC first; if the system's default `libnvrtc` emits a PTX
/// version newer than the installed NVIDIA driver (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`),
/// fall back to compiling a native CUBIN using a driver-compatible `nvcc`.
fn compile_and_load_module(
    ctx: &Arc<CudaContext>,
    cc: (i32, i32),
) -> Result<Arc<CudaModule>, String> {
    let nvrtc_err = match compile_ptx_with_opts(
        KERNEL_SRC,
        CompileOptions {
            name: Some("nbody_kernels.cu".into()),
            ..Default::default()
        },
    ) {
        Ok(ptx) => match ctx.load_module(ptx) {
            Ok(m) => return Ok(m),
            Err(DriverError(e)) => format!("NVRTC PTX load failed ({e:?})"),
        },
        Err(e) => format!("NVRTC compilation failed ({e})"),
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/usr/local") {
        let mut cuda_dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("cuda-"))
            })
            .collect();
        cuda_dirs.sort();
        cuda_dirs.reverse();
        for dir in cuda_dirs {
            let nvcc = dir.join("bin/nvcc");
            if nvcc.is_file() {
                candidates.push(nvcc);
            }
        }
    }
    candidates.push(PathBuf::from("nvcc"));

    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let cu_path = tmp_dir.join(format!("nbody_kernels_{pid}.cu"));
    let cubin_path = tmp_dir.join(format!("nbody_kernels_{pid}.cubin"));
    std::fs::write(&cu_path, KERNEL_SRC)
        .map_err(|e| format!("{nvrtc_err}; failed to write temp .cu: {e}"))?;

    let arch = format!("sm_{}{}", cc.0, cc.1);
    let mut last_err = nvrtc_err;

    for nvcc in candidates {
        let Ok(out) = Command::new(&nvcc)
            .arg("--cubin")
            .arg("-O3")
            .arg(format!("-arch={arch}"))
            .arg(&cu_path)
            .arg("-o")
            .arg(&cubin_path)
            .output()
        else {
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
            Ok(module) => {
                let _ = std::fs::remove_file(&cu_path);
                let _ = std::fs::remove_file(&cubin_path);
                return Ok(module);
            }
            Err(e) => last_err = format!("{} cubin load failed: {e}", nvcc.display()),
        }
    }

    let _ = std::fs::remove_file(&cu_path);
    let _ = std::fs::remove_file(&cubin_path);
    Err(last_err)
}

// =============================================================================
// 1. GPU Direct O(N^2) Shared-Memory Tiled Solver
// =============================================================================

#[derive(Clone)]
pub struct GpuDirectSolver {
    rt: Arc<CudaRuntime>,
    pub precision: GpuPrecision,
}

impl GpuDirectSolver {
    pub fn new(rt: Arc<CudaRuntime>, precision: GpuPrecision) -> Self {
        Self { rt, precision }
    }

    pub fn effective_precision(&self) -> GpuPrecision {
        self.rt.resolve_precision(self.precision)
    }

    fn run_typed<T: GpuScalar>(&self, particles: &Particles, params: &SimParams) -> ForceResult {
        let n = particles.len();
        let stream = &self.rt.stream;

        let d_x = stream.clone_htod(&convert_slice::<T>(&particles.x)).unwrap();
        let d_y = stream.clone_htod(&convert_slice::<T>(&particles.y)).unwrap();
        let d_z = stream.clone_htod(&convert_slice::<T>(&particles.z)).unwrap();
        let d_m = stream.clone_htod(&convert_slice::<T>(&particles.mass)).unwrap();
        let mut d_ax = stream.alloc_zeros::<T>(n).unwrap();
        let mut d_ay = stream.alloc_zeros::<T>(n).unwrap();
        let mut d_az = stream.alloc_zeros::<T>(n).unwrap();
        let mut d_pot = stream.alloc_zeros::<T>(n).unwrap();

        let n_i32 = n as i32;
        let g = T::from_f64(params.g);
        let eps2 = T::from_f64(params.softening * params.softening);
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(TILE_SIZE), 1, 1),
            block_dim: (TILE_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            stream
                .launch_builder(T::direct_fn(&self.rt))
                .arg(&d_x)
                .arg(&d_y)
                .arg(&d_z)
                .arg(&d_m)
                .arg(&mut d_ax)
                .arg(&mut d_ay)
                .arg(&mut d_az)
                .arg(&mut d_pot)
                .arg(&n_i32)
                .arg(&g)
                .arg(&eps2)
                .launch(cfg)
                .unwrap();
        }

        ForceResult {
            ax: to_f64_vec(stream.clone_dtoh(&d_ax).unwrap()),
            ay: to_f64_vec(stream.clone_dtoh(&d_ay).unwrap()),
            az: to_f64_vec(stream.clone_dtoh(&d_az).unwrap()),
            potential: to_f64_vec(stream.clone_dtoh(&d_pot).unwrap()),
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

#[derive(Clone)]
pub struct GpuBarnesHutSolver {
    rt: Arc<CudaRuntime>,
    pub theta: f64,
    pub max_leaf_size: usize,
    pub precision: GpuPrecision,
}

impl GpuBarnesHutSolver {
    pub fn new(rt: Arc<CudaRuntime>, theta: f64, precision: GpuPrecision) -> Self {
        assert!(theta >= 0.0, "Barnes-Hut theta must be non-negative");
        Self {
            rt,
            theta,
            max_leaf_size: 32,
            precision,
        }
    }

    pub fn with_max_leaf_size(mut self, max_leaf_size: usize) -> Self {
        self.max_leaf_size = max_leaf_size.max(1);
        self
    }

    pub fn effective_precision(&self) -> GpuPrecision {
        self.rt.resolve_precision(self.precision)
    }

    fn run_typed<T: GpuScalar>(&self, tree: &Octree, params: &SimParams) -> ForceResult {
        let n = tree.x.len();
        let num_nodes = tree.nodes.len();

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
            com_x.push(T::from_f64(node.com.x));
            com_y.push(T::from_f64(node.com.y));
            com_z.push(T::from_f64(node.com.z));
            node_mass.push(T::from_f64(node.total_mass));
            let s = node.size();
            node_size2.push(T::mac_from_f64(s * s));
            node_start.push(node.start as i32);
            node_end.push(node.end as i32);
            node_is_leaf.push(i32::from(node.is_leaf));
            for &c in &node.children {
                node_children.push(if c == NO_CHILD { -1i32 } else { c as i32 });
            }
        }

        let stream = &self.rt.stream;
        let d_x = stream.clone_htod(&convert_slice::<T>(&tree.x)).unwrap();
        let d_y = stream.clone_htod(&convert_slice::<T>(&tree.y)).unwrap();
        let d_z = stream.clone_htod(&convert_slice::<T>(&tree.z)).unwrap();
        let d_m = stream.clone_htod(&convert_slice::<T>(&tree.mass)).unwrap();
        let d_cx = stream.clone_htod(&com_x).unwrap();
        let d_cy = stream.clone_htod(&com_y).unwrap();
        let d_cz = stream.clone_htod(&com_z).unwrap();
        let d_nm = stream.clone_htod(&node_mass).unwrap();
        let d_s2 = stream.clone_htod(&node_size2).unwrap();
        let d_start = stream.clone_htod(&node_start).unwrap();
        let d_end = stream.clone_htod(&node_end).unwrap();
        let d_leaf = stream.clone_htod(&node_is_leaf).unwrap();
        let d_children = stream.clone_htod(&node_children).unwrap();

        let mut d_ax = stream.alloc_zeros::<T>(n).unwrap();
        let mut d_ay = stream.alloc_zeros::<T>(n).unwrap();
        let mut d_az = stream.alloc_zeros::<T>(n).unwrap();
        let mut d_pot = stream.alloc_zeros::<T>(n).unwrap();

        let n_i32 = n as i32;
        let theta2 = T::mac_from_f64(self.theta * self.theta);
        let g = T::from_f64(params.g);
        let eps2 = T::from_f64(params.softening * params.softening);
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(BH_BLOCK_SIZE), 1, 1),
            block_dim: (BH_BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            stream
                .launch_builder(T::bh_fn(&self.rt))
                .arg(&d_x)
                .arg(&d_y)
                .arg(&d_z)
                .arg(&d_m)
                .arg(&d_cx)
                .arg(&d_cy)
                .arg(&d_cz)
                .arg(&d_nm)
                .arg(&d_s2)
                .arg(&d_start)
                .arg(&d_end)
                .arg(&d_leaf)
                .arg(&d_children)
                .arg(&mut d_ax)
                .arg(&mut d_ay)
                .arg(&mut d_az)
                .arg(&mut d_pot)
                .arg(&n_i32)
                .arg(&theta2)
                .arg(&g)
                .arg(&eps2)
                .launch(cfg)
                .unwrap();
        }

        let tree_ax = to_f64_vec(stream.clone_dtoh(&d_ax).unwrap());
        let tree_ay = to_f64_vec(stream.clone_dtoh(&d_ay).unwrap());
        let tree_az = to_f64_vec(stream.clone_dtoh(&d_az).unwrap());
        let tree_pot = to_f64_vec(stream.clone_dtoh(&d_pot).unwrap());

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

#[derive(Clone)]
pub struct GpuFmmSolver {
    rt: Arc<CudaRuntime>,
    pub order: usize,
    pub theta: f64,
    pub max_leaf_size: usize,
    pub precision: GpuPrecision,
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
        }
    }

    pub fn with_max_leaf_size(mut self, max_leaf_size: usize) -> Self {
        self.max_leaf_size = max_leaf_size.max(1);
        self
    }

    pub fn effective_precision(&self) -> GpuPrecision {
        self.rt.resolve_precision(self.precision)
    }

    fn run_typed<T: GpuScalar>(&self, tree: &Octree, params: &SimParams) -> ForceResult {
        let n = tree.x.len();
        let num_nodes = tree.nodes.len();
        let p = self.order;
        let nc = num_coeffs(p);

        // 1. Parallel CPU P2M + M2M upward pass & unpacked full multipoles.
        let m_full = build_multipoles_full(tree, p, self.max_leaf_size, params.num_threads);

        // 2. Build CSR M2L & P2P interaction lists via adaptive dual-tree traversal.
        let lists = build_fmm_csr_lists(tree, self.theta, params.softening);

        let stream = &self.rt.stream;
        let d_x = stream.clone_htod(&convert_slice::<T>(&tree.x)).unwrap();
        let d_y = stream.clone_htod(&convert_slice::<T>(&tree.y)).unwrap();
        let d_z = stream.clone_htod(&convert_slice::<T>(&tree.z)).unwrap();
        let d_m = stream.clone_htod(&convert_slice::<T>(&tree.mass)).unwrap();
        let d_pleaf = stream.clone_htod(&lists.particle_leaf_idx).unwrap();
        let d_p2p_off = stream.clone_htod(&lists.p2p_offsets).unwrap();
        let d_p2p_s0 = stream.clone_htod(&lists.p2p_src_start).unwrap();
        let d_p2p_s1 = stream.clone_htod(&lists.p2p_src_end).unwrap();

        let mut d_ax = stream.alloc_zeros::<T>(n).unwrap();
        let mut d_ay = stream.alloc_zeros::<T>(n).unwrap();
        let mut d_az = stream.alloc_zeros::<T>(n).unwrap();
        let mut d_pot = stream.alloc_zeros::<T>(n).unwrap();

        let n_i32 = n as i32;
        let g = T::from_f64(params.g);
        let eps2 = T::from_f64(params.softening * params.softening);
        let p2p_cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(P2P_BLOCK_SIZE), 1, 1),
            block_dim: (P2P_BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };

        // 3a. GPU Near-Field P2P
        unsafe {
            stream
                .launch_builder(T::p2p_fn(&self.rt))
                .arg(&d_x)
                .arg(&d_y)
                .arg(&d_z)
                .arg(&d_m)
                .arg(&d_pleaf)
                .arg(&d_p2p_off)
                .arg(&d_p2p_s0)
                .arg(&d_p2p_s1)
                .arg(&mut d_ax)
                .arg(&mut d_ay)
                .arg(&mut d_az)
                .arg(&mut d_pot)
                .arg(&n_i32)
                .arg(&g)
                .arg(&eps2)
                .launch(p2p_cfg)
                .unwrap();
        }

        // 3b. GPU Far-Field M2L
        let mut locals = if !lists.m2l_sources.is_empty() {
            let cx: Vec<T> = tree.nodes.iter().map(|nd| T::from_f64(nd.center.x)).collect();
            let cy: Vec<T> = tree.nodes.iter().map(|nd| T::from_f64(nd.center.y)).collect();
            let cz: Vec<T> = tree.nodes.iter().map(|nd| T::from_f64(nd.center.z)).collect();
            let mre: Vec<T> = m_full.iter().map(|c| T::from_f64(c.re)).collect();
            let mim: Vec<T> = m_full.iter().map(|c| T::from_f64(c.im)).collect();

            let d_cx = stream.clone_htod(&cx).unwrap();
            let d_cy = stream.clone_htod(&cy).unwrap();
            let d_cz = stream.clone_htod(&cz).unwrap();
            let d_mre = stream.clone_htod(&mre).unwrap();
            let d_mim = stream.clone_htod(&mim).unwrap();
            let d_m2l_off = stream.clone_htod(&lists.m2l_offsets).unwrap();
            let d_m2l_src = stream.clone_htod(&lists.m2l_sources).unwrap();
            let mut d_lre = stream.alloc_zeros::<T>(num_nodes * nc).unwrap();
            let mut d_lim = stream.alloc_zeros::<T>(num_nodes * nc).unwrap();

            let num_nodes_i32 = num_nodes as i32;
            let p_i32 = p as i32;
            let m2l_cfg = LaunchConfig {
                grid_dim: (num_nodes as u32, 1, 1),
                block_dim: (M2L_BLOCK_SIZE, 1, 1),
                shared_mem_bytes: 0,
            };

            unsafe {
                stream
                    .launch_builder(T::m2l_fn(&self.rt))
                    .arg(&d_cx)
                    .arg(&d_cy)
                    .arg(&d_cz)
                    .arg(&d_mre)
                    .arg(&d_mim)
                    .arg(&d_m2l_off)
                    .arg(&d_m2l_src)
                    .arg(&mut d_lre)
                    .arg(&mut d_lim)
                    .arg(&num_nodes_i32)
                    .arg(&p_i32)
                    .launch(m2l_cfg)
                    .unwrap();
            }

            let lre = stream.clone_dtoh(&d_lre).unwrap();
            let lim = stream.clone_dtoh(&d_lim).unwrap();
            lre.into_iter()
                .zip(lim)
                .map(|(re, im)| Complex::new(re.to_f64(), im.to_f64()))
                .collect()
        } else {
            vec![Complex::ZERO; num_nodes * nc]
        };

        let mut tree_ax = to_f64_vec(stream.clone_dtoh(&d_ax).unwrap());
        let mut tree_ay = to_f64_vec(stream.clone_dtoh(&d_ay).unwrap());
        let mut tree_az = to_f64_vec(stream.clone_dtoh(&d_az).unwrap());
        let mut tree_pot = to_f64_vec(stream.clone_dtoh(&d_pot).unwrap());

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
    m2l_offsets: Vec<i32>,
    m2l_sources: Vec<i32>,
    particle_leaf_idx: Vec<i32>,
    p2p_offsets: Vec<i32>,
    p2p_src_start: Vec<i32>,
    p2p_src_end: Vec<i32>,
}

fn build_fmm_csr_lists(tree: &Octree, theta: f64, eps: f64) -> FmmCsrLists {
    let num_nodes = tree.nodes.len();
    let num_leaves = tree.leaves.len();
    let n = tree.x.len();

    let mut leaf_slot = vec![-1i32; num_nodes];
    let mut particle_leaf_idx = vec![0i32; n];
    for (slot, &node_u32) in tree.leaves.iter().enumerate() {
        let nid = node_u32 as usize;
        leaf_slot[nid] = slot as i32;
        let node = &tree.nodes[nid];
        for p in node.start..node.end {
            particle_leaf_idx[p] = slot as i32;
        }
    }

    let mut m2l_per_tgt: Vec<Vec<i32>> = vec![Vec::new(); num_nodes];
    let mut p2p_per_leaf: Vec<Vec<(i32, i32)>> = vec![Vec::new(); num_leaves];

    let mut stack = Vec::with_capacity(1024);
    stack.push((0usize, 0usize));

    while let Some((src, tgt)) = stack.pop() {
        if fmm_mac(tree, src, tgt, theta, eps).is_some() {
            m2l_per_tgt[tgt].push(src as i32);
            continue;
        }
        let ns = &tree.nodes[src];
        let nt = &tree.nodes[tgt];
        if ns.is_leaf && nt.is_leaf {
            p2p_per_leaf[leaf_slot[tgt] as usize].push((ns.start as i32, ns.end as i32));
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

    let mut m2l_offsets = Vec::with_capacity(num_nodes + 1);
    let mut m2l_sources = Vec::new();
    m2l_offsets.push(0i32);
    for list in &m2l_per_tgt {
        m2l_sources.extend_from_slice(list);
        m2l_offsets.push(m2l_sources.len() as i32);
    }

    let mut p2p_offsets = Vec::with_capacity(num_leaves + 1);
    let mut p2p_src_start = Vec::new();
    let mut p2p_src_end = Vec::new();
    p2p_offsets.push(0i32);
    for list in &p2p_per_leaf {
        for &(s0, s1) in list {
            p2p_src_start.push(s0);
            p2p_src_end.push(s1);
        }
        p2p_offsets.push(p2p_src_start.len() as i32);
    }

    FmmCsrLists {
        m2l_offsets,
        m2l_sources,
        particle_leaf_idx,
        p2p_offsets,
        p2p_src_start,
        p2p_src_end,
    }
}
