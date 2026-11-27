#![cfg(feature = "cuda")]

use std::sync::{Arc, OnceLock};

use nbody_gravity_sim::ic;
use nbody_gravity_sim::{
    AccuracyMetrics, BarnesHutSolver, CudaRuntime, DirectSolver, FmmSolver, GpuBarnesHutSolver,
    GpuDirectSolver, GpuFmmSolver, GpuPrecision, GravitySolver, SimParams, Simulation,
};

fn shared_cuda_runtime() -> Arc<CudaRuntime> {
    static RT: OnceLock<Arc<CudaRuntime>> = OnceLock::new();
    RT.get_or_init(|| CudaRuntime::new(0).expect("failed to initialize CUDA runtime"))
        .clone()
}

#[test]
fn cuda_device_auto_precision_detection() {
    let rt = shared_cuda_runtime();
    assert!(!rt.info.name.is_empty());
    assert!(rt.info.compute_capability.0 >= 5);
    let expected = if rt.info.fp32_to_fp64_ratio > 4 {
        GpuPrecision::DoubleFp32
    } else {
        GpuPrecision::Fp64
    };
    assert_eq!(rt.resolve_precision(GpuPrecision::Auto), expected);
}

#[test]
fn cuda_direct_fp64_df32_fp32_accuracy_hierarchy() {
    let rt = shared_cuda_runtime();
    let particles = ic::plummer_sphere(1500, 1.0, 1.0, 1.0, 42);

    for &eps in &[0.0, 0.05] {
        let params = SimParams {
            g: 1.0,
            softening: eps,
            num_threads: None,
        };
        let cpu_ref = DirectSolver::new().compute_forces(&particles, &params);

        let gpu_fp64 = GpuDirectSolver::new(rt.clone(), GpuPrecision::Fp64)
            .compute_forces(&particles, &params);
        let gpu_df32 = GpuDirectSolver::new(rt.clone(), GpuPrecision::DoubleFp32)
            .compute_forces(&particles, &params);
        let gpu_fp32 = GpuDirectSolver::new(rt.clone(), GpuPrecision::Fp32)
            .compute_forces(&particles, &params);

        let m64 = AccuracyMetrics::compute(&gpu_fp64, &cpu_ref);
        let mdf = AccuracyMetrics::compute(&gpu_df32, &cpu_ref);
        let m32 = AccuracyMetrics::compute(&gpu_fp32, &cpu_ref);

        assert!(
            m64.max_force_rel < 1e-12 && m64.max_pot_rel < 1e-12,
            "CUDA Direct fp64 (eps={eps}) mismatch vs CPU: {m64:?}"
        );
        assert!(
            mdf.max_force_rel < 5e-11 && mdf.max_pot_rel < 5e-11,
            "CUDA Direct df32 (eps={eps}) mismatch vs CPU: {mdf:?}"
        );
        assert!(
            m32.l2_force_rel < 5e-5 && m32.l2_pot_rel < 5e-5,
            "CUDA Direct fp32 (eps={eps}) error too large: {m32:?}"
        );
        assert!(
            mdf.l2_force_rel < m32.l2_force_rel * 1e-5,
            "Expected df32 ({:e}) to vastly outperform fp32 ({:e})",
            mdf.l2_force_rel,
            m32.l2_force_rel
        );
    }
}

#[test]
fn cuda_barnes_hut_matches_cpu_across_precisions() {
    let rt = shared_cuda_runtime();
    let particles = ic::plummer_sphere(1500, 1.0, 1.0, 1.0, 77);
    let params = SimParams {
        g: 1.0,
        softening: 0.05,
        num_threads: None,
    };

    // theta = 0.0 must match exact Direct summation.
    let cpu_direct = DirectSolver::new().compute_forces(&particles, &params);
    let bh0_df32 = GpuBarnesHutSolver::new(rt.clone(), 0.0, GpuPrecision::DoubleFp32)
        .compute_forces(&particles, &params);
    let m0 = AccuracyMetrics::compute(&bh0_df32, &cpu_direct);
    assert!(
        m0.max_force_rel < 5e-11 && m0.max_pot_rel < 5e-11,
        "CUDA BH theta=0 df32 must match exact Direct: {m0:?}"
    );

    // theta = 0.5 with matching leaf size must match CPU Barnes-Hut to precision floor.
    let leaf = 32;
    let cpu_bh = BarnesHutSolver::new(0.5)
        .with_max_leaf_size(leaf)
        .compute_forces(&particles, &params);
    let gpu_bh64 = GpuBarnesHutSolver::new(rt.clone(), 0.5, GpuPrecision::Fp64)
        .with_max_leaf_size(leaf)
        .compute_forces(&particles, &params);
    let gpu_bhdf = GpuBarnesHutSolver::new(rt.clone(), 0.5, GpuPrecision::DoubleFp32)
        .with_max_leaf_size(leaf)
        .compute_forces(&particles, &params);
    let gpu_bh32 = GpuBarnesHutSolver::new(rt.clone(), 0.5, GpuPrecision::Fp32)
        .with_max_leaf_size(leaf)
        .compute_forces(&particles, &params);

    let m64 = AccuracyMetrics::compute(&gpu_bh64, &cpu_bh);
    let mdf = AccuracyMetrics::compute(&gpu_bhdf, &cpu_bh);
    let m32 = AccuracyMetrics::compute(&gpu_bh32, &cpu_bh);

    assert!(
        m64.max_force_rel < 1e-12 && m64.max_pot_rel < 1e-12,
        "CUDA BH fp64 vs CPU BH mismatch: {m64:?}"
    );
    // Note: MAC check in df32 uses f32 distance approximation, so a handful of borderline
    // cells can flip open/accept, while all accepted cells match to ~48-bit precision.
    assert!(
        mdf.l2_force_rel < 1e-6 && mdf.l2_pot_rel < 1e-6,
        "CUDA BH df32 vs CPU BH mismatch: {mdf:?}"
    );
    assert!(
        m32.l2_force_rel < 5e-5 && m32.l2_pot_rel < 5e-5,
        "CUDA BH fp32 vs CPU BH mismatch: {m32:?}"
    );
}

#[test]
fn cuda_fmm_matches_cpu_and_converges_exponentially_in_df32() {
    let rt = shared_cuda_runtime();
    let particles = ic::plummer_sphere(1500, 1.0, 1.0, 1.0, 42);
    let params = SimParams {
        g: 1.0,
        softening: 0.0,
        num_threads: None,
    };

    let cpu_direct = DirectSolver::new().compute_forces(&particles, &params);

    // 1. Verify exact parity between GPU FMM (fp64 & df32) and CPU FMM at p = 6.
    let leaf = 64;
    let cpu_fmm = FmmSolver::new(6, 0.5)
        .with_max_leaf_size(leaf)
        .compute_forces(&particles, &params);
    let gpu_fmm64 = GpuFmmSolver::new(rt.clone(), 6, 0.5, GpuPrecision::Fp64)
        .with_max_leaf_size(leaf)
        .compute_forces(&particles, &params);
    let gpu_fmmdf = GpuFmmSolver::new(rt.clone(), 6, 0.5, GpuPrecision::DoubleFp32)
        .with_max_leaf_size(leaf)
        .compute_forces(&particles, &params);

    let m64 = AccuracyMetrics::compute(&gpu_fmm64, &cpu_fmm);
    let mdf = AccuracyMetrics::compute(&gpu_fmmdf, &cpu_fmm);

    assert!(
        m64.max_force_rel < 1e-12 && m64.max_pot_rel < 1e-12,
        "CUDA FMM fp64 vs CPU FMM mismatch: {m64:?}"
    );
    assert!(
        mdf.max_force_rel < 1e-10 && mdf.max_pot_rel < 1e-10,
        "CUDA FMM df32 vs CPU FMM mismatch: {mdf:?}"
    );

    // 2. Verify exponential order convergence of GPU FMM df32 from p=2..10 vs exact Direct.
    let mut prev_f = f64::INFINITY;
    let mut prev_p = f64::INFINITY;
    for &(order, bound_f, bound_p) in &[
        (2usize, 5e-2, 2e-2),
        (4, 5e-3, 1e-3),
        (6, 5e-4, 1e-4),
        (8, 5e-5, 1e-5),
        (10, 5e-6, 1e-6),
    ] {
        let res = GpuFmmSolver::new(rt.clone(), order, 0.5, GpuPrecision::DoubleFp32)
            .with_max_leaf_size(leaf)
            .compute_forces(&particles, &params);
        let m = AccuracyMetrics::compute(&res, &cpu_direct);
        assert!(
            m.l2_force_rel < prev_f && m.l2_pot_rel < prev_p,
            "GPU FMM df32 did not converge monotonically at p={order}: {m:?}"
        );
        assert!(
            m.l2_force_rel < bound_f && m.l2_pot_rel < bound_p,
            "GPU FMM df32 p={order} regression bound exceeded: {m:?}"
        );
        prev_f = m.l2_force_rel;
        prev_p = m.l2_pot_rel;
    }
}

#[test]
fn cuda_integrator_plummer_conservation_df32() {
    let rt = shared_cuda_runtime();
    let n = 512;
    let steps = 40;
    let dt = 0.01;
    let params = SimParams {
        g: 1.0,
        softening: 0.05,
        num_threads: None,
    };
    let p0 = ic::plummer_sphere(n, 1.0, 1.0, 1.0, 2026);

    let mut sim_cpu = Simulation::new(p0.clone(), params, DirectSolver::new());
    let mut sim_gpu_bh = Simulation::new(
        p0.clone(),
        params,
        GpuBarnesHutSolver::new(rt.clone(), 0.4, GpuPrecision::DoubleFp32),
    );
    let mut sim_gpu_fmm = Simulation::new(
        p0,
        params,
        GpuFmmSolver::new(rt, 6, 0.5, GpuPrecision::DoubleFp32),
    );

    let e0_bh = sim_gpu_bh.diagnostics().total_energy;
    let e0_fmm = sim_gpu_fmm.diagnostics().total_energy;

    sim_cpu.advance(steps, dt);
    sim_gpu_bh.advance(steps, dt);
    sim_gpu_fmm.advance(steps, dt);

    let de_bh = (sim_gpu_bh.diagnostics().total_energy - e0_bh).abs() / e0_bh.abs();
    let de_fmm = (sim_gpu_fmm.diagnostics().total_energy - e0_fmm).abs() / e0_fmm.abs();

    assert!(de_bh < 5e-3, "GPU BH df32 energy drift too high: {de_bh:e}");
    assert!(
        de_fmm < 1e-3,
        "GPU FMM df32 energy drift too high: {de_fmm:e}"
    );

    let mut err2_fmm = 0.0;
    for i in 0..n {
        err2_fmm += (sim_gpu_fmm.particles.pos(i) - sim_cpu.particles.pos(i)).norm_sq();
    }
    let rms_fmm = (err2_fmm / n as f64).sqrt();
    assert!(
        rms_fmm < 2e-4,
        "GPU FMM df32 40-step trajectory drift vs CPU Direct too high: {rms_fmm:e}"
    );
}

#[test]
fn cuda_fmm_multiscale_extreme_scale_no_overflow() {
    let rt = shared_cuda_runtime();
    let params = SimParams {
        g: 1.0,
        softening: 0.0,
        num_threads: None,
    };

    for &(scale_radius, order) in &[(1e-3, 6usize), (1e-3, 10usize), (1e6, 6usize)] {
        let particles = ic::plummer_sphere(800, 1.0, scale_radius, 1.0, 123);
        let cpu_direct = DirectSolver::new().compute_forces(&particles, &params);

        for &prec in &[GpuPrecision::DoubleFp32, GpuPrecision::Fp32] {
            let gpu_fmm = GpuFmmSolver::new(rt.clone(), order, 0.5, prec)
                .with_max_leaf_size(32)
                .compute_forces(&particles, &params);

            for i in 0..particles.len() {
                assert!(
                    gpu_fmm.ax[i].is_finite()
                        && gpu_fmm.ay[i].is_finite()
                        && gpu_fmm.az[i].is_finite()
                        && gpu_fmm.potential[i].is_finite(),
                    "non-finite output at scale={scale_radius}, order={order}, prec={prec:?}"
                );
            }

            let m = AccuracyMetrics::compute(&gpu_fmm, &cpu_direct);
            let max_l2_f = match (prec, order) {
                (GpuPrecision::DoubleFp32, 10) => 1e-5,
                (GpuPrecision::DoubleFp32, _) => 5e-4,
                (GpuPrecision::Fp32, _) => 2e-3,
                _ => 5e-4,
            };
            assert!(
                m.l2_force_rel < max_l2_f && m.l2_pot_rel < max_l2_f,
                "Extreme scale FMM mismatch (scale={scale_radius}, p={order}, {prec:?}): {m:?}"
            );
        }
    }
}

#[test]
fn cuda_barnes_hut_warp_stack_non_warp_multiple() {
    let rt = shared_cuda_runtime();
    let particles = ic::plummer_sphere(1501, 1.0, 1.0, 1.0, 555);
    let params = SimParams {
        g: 1.0,
        softening: 0.05,
        num_threads: None,
    };

    let cpu_bh = BarnesHutSolver::new(0.5)
        .with_max_leaf_size(32)
        .compute_forces(&particles, &params);

    let gpu_64 = GpuBarnesHutSolver::new(rt.clone(), 0.5, GpuPrecision::Fp64)
        .with_max_leaf_size(32)
        .compute_forces(&particles, &params);
    let gpu_df = GpuBarnesHutSolver::new(rt.clone(), 0.5, GpuPrecision::DoubleFp32)
        .with_max_leaf_size(32)
        .compute_forces(&particles, &params);
    let gpu_32 = GpuBarnesHutSolver::new(rt, 0.5, GpuPrecision::Fp32)
        .with_max_leaf_size(32)
        .compute_forces(&particles, &params);

    let m64 = AccuracyMetrics::compute(&gpu_64, &cpu_bh);
    let mdf = AccuracyMetrics::compute(&gpu_df, &cpu_bh);
    let m32 = AccuracyMetrics::compute(&gpu_32, &cpu_bh);

    assert!(
        m64.max_force_rel < 1e-12 && m64.max_pot_rel < 1e-12,
        "Warp-stack BH fp64 parity failed: {m64:?}"
    );
    assert!(
        mdf.l2_force_rel < 1e-6 && mdf.l2_pot_rel < 1e-6,
        "Warp-stack BH df32 accuracy failed: {mdf:?}"
    );
    assert!(
        m32.l2_force_rel < 5e-5 && m32.l2_pot_rel < 5e-5,
        "Warp-stack BH fp32 accuracy failed: {m32:?}"
    );
}

#[test]
fn cuda_solver_buffer_reuse_across_varying_sizes() {
    let rt = shared_cuda_runtime();
    let params = SimParams {
        g: 1.0,
        softening: 0.05,
        num_threads: None,
    };

    let direct = GpuDirectSolver::new(rt.clone(), GpuPrecision::DoubleFp32);
    let bh = GpuBarnesHutSolver::new(rt.clone(), 0.4, GpuPrecision::DoubleFp32);
    let fmm = GpuFmmSolver::new(rt, 6, 0.5, GpuPrecision::DoubleFp32);

    for (idx, &n) in [200usize, 1000, 300].iter().enumerate() {
        let particles = ic::plummer_sphere(n, 1.0, 1.0, 1.0, 700 + idx as u64);
        let cpu_ref = DirectSolver::new().compute_forces(&particles, &params);

        let r_d = direct.compute_forces(&particles, &params);
        let r_b = bh.compute_forces(&particles, &params);
        let r_f = fmm.compute_forces(&particles, &params);

        let md = AccuracyMetrics::compute(&r_d, &cpu_ref);
        let mb = AccuracyMetrics::compute(&r_b, &cpu_ref);
        let mf = AccuracyMetrics::compute(&r_f, &cpu_ref);

        assert!(md.max_force_rel < 5e-11, "Direct reuse n={n}: {md:?}");
        assert!(mb.l2_force_rel < 1.5e-2, "BH reuse n={n}: {mb:?}");
        assert!(mf.l2_force_rel < 5e-4, "FMM reuse n={n}: {mf:?}");
    }
}
