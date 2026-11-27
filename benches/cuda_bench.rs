use std::env;
use std::sync::Arc;
use std::time::Instant;

use nbody_gravity_sim::ic;
use nbody_gravity_sim::{
    CudaRuntime, GpuBarnesHutSolver, GpuDirectSolver, GpuFmmSolver, GpuPhaseTimings, GpuPrecision,
    GravitySolver, Particles, SimParams, Simulation,
};

struct BenchArgs {
    only: Option<String>,
    n: Option<usize>,
    iters: usize,
    warmup: usize,
    scene: String,
    profile: bool,
    theta: f64,
    fmm_order: usize,
    softening: f64,
}

impl Default for BenchArgs {
    fn default() -> Self {
        Self {
            only: None,
            n: None,
            iters: 5,
            warmup: 2,
            scene: "plummer".to_string(),
            profile: false,
            theta: 0.5,
            fmm_order: 6,
            softening: 0.05,
        }
    }
}

fn parse_args() -> BenchArgs {
    let mut cfg = BenchArgs::default();
    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--only" if i + 1 < args.len() => {
                cfg.only = Some(args[i + 1].clone());
                i += 2;
            }
            "--n" if i + 1 < args.len() => {
                cfg.n = Some(args[i + 1].parse().expect("invalid --n"));
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                cfg.iters = args[i + 1].parse().expect("invalid --iters");
                i += 2;
            }
            "--warmup" if i + 1 < args.len() => {
                cfg.warmup = args[i + 1].parse().expect("invalid --warmup");
                i += 2;
            }
            "--scene" if i + 1 < args.len() => {
                cfg.scene = args[i + 1].clone();
                i += 2;
            }
            "--theta" if i + 1 < args.len() => {
                cfg.theta = args[i + 1].parse().expect("invalid --theta");
                i += 2;
            }
            "--order" if i + 1 < args.len() => {
                cfg.fmm_order = args[i + 1].parse().expect("invalid --order");
                i += 2;
            }
            "--softening" if i + 1 < args.len() => {
                cfg.softening = args[i + 1].parse().expect("invalid --softening");
                i += 2;
            }
            "--profile" => {
                cfg.profile = true;
                i += 1;
            }
            "--bench" => {
                // Passed automatically by `cargo bench`.
                i += 1;
            }
            "--help" | "-h" => {
                eprintln!(
                    "CUDA N-Body Large-Scale Benchmark Suite\n\
                     Usage: cargo bench --features cuda -- [OPTIONS]\n\
                     \n\
                     Options:\n\
                       --only <target>   Run a single target (for NCU profiling or quick checks):\n\
                                         direct-df32 | direct-fp32 | direct-fp64\n\
                                         bh-df32     | bh-fp32     | bh-fp64\n\
                                         fmm-df32    | fmm-fp32    | fmm-fp64\n\
                                         sim-bh-df32 | sim-fmm-df32\n\
                       --n <N>           Particle count (used with --only)\n\
                       --iters <K>       Measured iterations (default: 5)\n\
                       --warmup <W>      Warmup iterations (default: 2)\n\
                       --scene <S>       plummer (default) | collide | plummer_collide\n\
                       --theta <T>       BH/FMM opening angle (default: 0.5)\n\
                       --order <P>       FMM expansion order (default: 6)\n\
                       --softening <E>   Plummer softening length (default: 0.05)\n\
                       --profile         Print detailed per-phase timing breakdown\n"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("Ignoring unrecognized argument: {other}");
                i += 1;
            }
        }
    }
    cfg
}

fn make_particles(scene: &str, n: usize, softening: f64) -> Particles {
    match scene {
        "plummer" => ic::plummer_sphere(n, 1.0, 1.0, 1.0, 42),
        "collide" => {
            let half = (n / 2).max(1);
            ic::colliding_disk_galaxies(half, 1.0, 1.8, 1.0, softening, 42)
        }
        "plummer_collide" => {
            let half = (n / 2).max(1);
            ic::colliding_plummer_clusters(half, 1.0, 0.8, 5.5, 1.4, 0.35, 1.0, 42)
        }
        other => panic!("unknown scene '{other}'"),
    }
}

fn median(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    }
}

fn bench_solver(
    solver: &dyn GravitySolver,
    particles: &Particles,
    params: &SimParams,
    warmup: usize,
    iters: usize,
) -> (f64, f64) {
    for _ in 0..warmup {
        let _ = std::hint::black_box(solver.compute_forces(particles, params));
    }
    let mut times_ms = Vec::with_capacity(iters.max(1));
    for _ in 0..iters.max(1) {
        let t0 = Instant::now();
        let res = solver.compute_forces(particles, params);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(res.ax.first().copied().unwrap_or(0.0));
        times_ms.push(ms);
    }
    let min_ms = times_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let med_ms = median(times_ms);
    (med_ms, min_ms)
}

fn print_phase_header() {
    println!(
        "{:<26} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "Solver",
        "N",
        "Tree",
        "CpuPre",
        "H2D",
        "Kern1",
        "Kern2",
        "D2H",
        "CpuPost",
        "Total"
    );
    println!("{}", "-".repeat(107));
}

fn print_phase_row(label: &str, n: usize, t: &GpuPhaseTimings) {
    println!(
        "{:<26} {:>9} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2}",
        label,
        n,
        t.tree_build_ms,
        t.cpu_pre_ms,
        t.h2d_ms,
        t.gpu_kernel_ms,
        t.gpu_kernel2_ms,
        t.d2h_ms,
        t.cpu_post_ms,
        t.total_ms
    );
}

fn avg_timings(list: &[GpuPhaseTimings]) -> GpuPhaseTimings {
    let k = list.len().max(1) as f64;
    let mut s = GpuPhaseTimings::default();
    for t in list {
        s.tree_build_ms += t.tree_build_ms / k;
        s.cpu_pre_ms += t.cpu_pre_ms / k;
        s.h2d_ms += t.h2d_ms / k;
        s.gpu_kernel_ms += t.gpu_kernel_ms / k;
        s.gpu_kernel2_ms += t.gpu_kernel2_ms / k;
        s.d2h_ms += t.d2h_ms / k;
        s.cpu_post_ms += t.cpu_post_ms / k;
        s.total_ms += t.total_ms / k;
    }
    s
}

fn run_single_target(rt: &Arc<CudaRuntime>, cfg: &BenchArgs, target: &str) {
    let default_n = if target.starts_with("direct") {
        65_536
    } else {
        1_000_000
    };
    let n = cfg.n.unwrap_or(default_n);
    let particles = make_particles(&cfg.scene, n, cfg.softening);
    let params = SimParams {
        g: 1.0,
        softening: cfg.softening,
        num_threads: None,
    };

    let parse_prec = |s: &str| match s {
        "fp64" => GpuPrecision::Fp64,
        "df32" => GpuPrecision::DoubleFp32,
        "fp32" => GpuPrecision::Fp32,
        "auto" => GpuPrecision::Auto,
        other => panic!("unknown precision '{other}'"),
    };

    if let Some(rest) = target.strip_prefix("sim-") {
        let (algo, prec_s) = rest.split_once('-').unwrap_or((rest, "df32"));
        let prec = parse_prec(prec_s);
        let dt = 0.01;
        match algo {
            "bh" => {
                let solver = GpuBarnesHutSolver::new(rt.clone(), cfg.theta, prec);
                let mut sim = Simulation::new(particles, params, solver);
                for _ in 0..cfg.warmup {
                    sim.step(dt);
                }
                let t0 = Instant::now();
                for _ in 0..cfg.iters.max(1) {
                    sim.step(dt);
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / cfg.iters.max(1) as f64;
                println!(
                    "Target: {target} | N = {n} | scene = {} | {:.2} ms/step ({:.2} M particles/s)",
                    cfg.scene,
                    ms,
                    (n as f64) / (ms * 1e3)
                );
            }
            "fmm" => {
                let solver = GpuFmmSolver::new(rt.clone(), cfg.fmm_order, cfg.theta, prec);
                let mut sim = Simulation::new(particles, params, solver);
                for _ in 0..cfg.warmup {
                    sim.step(dt);
                }
                let t0 = Instant::now();
                for _ in 0..cfg.iters.max(1) {
                    sim.step(dt);
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / cfg.iters.max(1) as f64;
                println!(
                    "Target: {target} | N = {n} | scene = {} | {:.2} ms/step ({:.2} M particles/s)",
                    cfg.scene,
                    ms,
                    (n as f64) / (ms * 1e3)
                );
            }
            other => panic!("unknown sim target '{other}'"),
        }
        return;
    }

    let (algo, prec_s) = target.split_once('-').unwrap_or((target, "df32"));
    let prec = parse_prec(prec_s);

    match algo {
        "direct" => {
            let solver = GpuDirectSolver::new(rt.clone(), prec);
            if cfg.profile {
                for _ in 0..cfg.warmup {
                    let _ = solver.compute_forces(&particles, &params);
                }
                let mut ts = Vec::new();
                for _ in 0..cfg.iters.max(1) {
                    let (_, t) = solver.compute_forces_profiled(&particles, &params);
                    ts.push(t);
                }
                print_phase_header();
                print_phase_row(target, n, &avg_timings(&ts));
            } else {
                let (med, min) = bench_solver(&solver, &particles, &params, cfg.warmup, cfg.iters);
                let gints = (n as f64 * n as f64) / (med * 1e6);
                println!(
                    "{:<24} N={:<9} median={:>8.2} ms  min={:>8.2} ms  ({:>6.2} Gint/s)",
                    solver.name(),
                    n,
                    med,
                    min,
                    gints
                );
            }
        }
        "bh" => {
            let solver = GpuBarnesHutSolver::new(rt.clone(), cfg.theta, prec);
            if cfg.profile {
                for _ in 0..cfg.warmup {
                    let _ = solver.compute_forces(&particles, &params);
                }
                let mut ts = Vec::new();
                for _ in 0..cfg.iters.max(1) {
                    let (_, t) = solver.compute_forces_profiled(&particles, &params);
                    ts.push(t);
                }
                print_phase_header();
                print_phase_row(target, n, &avg_timings(&ts));
            } else {
                let (med, min) = bench_solver(&solver, &particles, &params, cfg.warmup, cfg.iters);
                let mps = (n as f64) / (med * 1e3);
                println!(
                    "{:<34} N={:<9} median={:>8.2} ms  min={:>8.2} ms  ({:>6.2} Mpart/s)",
                    solver.name(),
                    n,
                    med,
                    min,
                    mps
                );
            }
        }
        "fmm" => {
            let solver = GpuFmmSolver::new(rt.clone(), cfg.fmm_order, cfg.theta, prec);
            if cfg.profile {
                for _ in 0..cfg.warmup {
                    let _ = solver.compute_forces(&particles, &params);
                }
                let mut ts = Vec::new();
                for _ in 0..cfg.iters.max(1) {
                    let (_, t) = solver.compute_forces_profiled(&particles, &params);
                    ts.push(t);
                }
                print_phase_header();
                print_phase_row(target, n, &avg_timings(&ts));
            } else {
                let (med, min) = bench_solver(&solver, &particles, &params, cfg.warmup, cfg.iters);
                let mps = (n as f64) / (med * 1e3);
                println!(
                    "{:<34} N={:<9} median={:>8.2} ms  min={:>8.2} ms  ({:>6.2} Mpart/s)",
                    solver.name(),
                    n,
                    med,
                    min,
                    mps
                );
            }
        }
        other => panic!("unknown target '{other}'"),
    }
}

fn run_full_suite(rt: &Arc<CudaRuntime>, cfg: &BenchArgs) {
    let params = SimParams {
        g: 1.0,
        softening: cfg.softening,
        num_threads: None,
    };

    // 1. Direct O(N^2) Scaling
    println!("\n=== 1. CUDA Direct O(N^2) Throughput (Plummer, eps={}) ===", cfg.softening);
    println!(
        "{:<30} {:>9} {:>10} {:>10} {:>12}",
        "Solver", "N", "Med (ms)", "Min (ms)", "Gint/s"
    );
    println!("{}", "-".repeat(75));
    for &n in &[16_384usize, 32_768, 65_536] {
        let particles = make_particles("plummer", n, cfg.softening);
        for &(label, prec) in &[
            ("Direct [fp32]", GpuPrecision::Fp32),
            ("Direct [df32]", GpuPrecision::DoubleFp32),
            ("Direct [fp64]", GpuPrecision::Fp64),
        ] {
            if n == 65_536 && prec == GpuPrecision::Fp64 {
                continue;
            }
            let solver = GpuDirectSolver::new(rt.clone(), prec);
            let (med, min) = bench_solver(&solver, &particles, &params, cfg.warmup, cfg.iters);
            let gints = (n as f64 * n as f64) / (med * 1e6);
            println!(
                "{:<30} {:>9} {:>10.2} {:>10.2} {:>12.2}",
                label, n, med, min, gints
            );
        }
    }

    // 2. Large-Scale Barnes-Hut & FMM Scaling
    println!(
        "\n=== 2. Large-Scale CUDA Barnes-Hut (th={}) & FMM (p={}, th={}) Scaling (Plummer) ===",
        cfg.theta, cfg.fmm_order, cfg.theta
    );
    println!(
        "{:<30} {:>9} {:>10} {:>10} {:>12}",
        "Solver", "N", "Med (ms)", "Min (ms)", "Mpart/s"
    );
    println!("{}", "-".repeat(75));
    for &n in &[100_000usize, 500_000, 1_000_000, 2_000_000] {
        let particles = make_particles("plummer", n, cfg.softening);
        let iters = if n >= 2_000_000 { 3 } else { cfg.iters };

        for &(label, prec) in &[
            ("BH [fp32]", GpuPrecision::Fp32),
            ("BH [df32]", GpuPrecision::DoubleFp32),
        ] {
            let solver = GpuBarnesHutSolver::new(rt.clone(), cfg.theta, prec);
            let (med, min) = bench_solver(&solver, &particles, &params, cfg.warmup, iters);
            let mps = (n as f64) / (med * 1e3);
            println!(
                "{:<30} {:>9} {:>10.2} {:>10.2} {:>12.2}",
                label, n, med, min, mps
            );
        }
        if n <= 500_000 {
            let solver = GpuBarnesHutSolver::new(rt.clone(), cfg.theta, GpuPrecision::Fp64);
            let (med, min) = bench_solver(&solver, &particles, &params, cfg.warmup, iters);
            let mps = (n as f64) / (med * 1e3);
            println!(
                "{:<30} {:>9} {:>10.2} {:>10.2} {:>12.2}",
                "BH [fp64]", n, med, min, mps
            );
        }

        for &(label, prec) in &[
            ("FMM [fp32]", GpuPrecision::Fp32),
            ("FMM [df32]", GpuPrecision::DoubleFp32),
        ] {
            let solver = GpuFmmSolver::new(rt.clone(), cfg.fmm_order, cfg.theta, prec);
            let (med, min) = bench_solver(&solver, &particles, &params, cfg.warmup, iters);
            let mps = (n as f64) / (med * 1e3);
            println!(
                "{:<30} {:>9} {:>10.2} {:>10.2} {:>12.2}",
                label, n, med, min, mps
            );
        }
        if n <= 500_000 {
            let solver =
                GpuFmmSolver::new(rt.clone(), cfg.fmm_order, cfg.theta, GpuPrecision::Fp64);
            let (med, min) = bench_solver(&solver, &particles, &params, cfg.warmup, iters);
            let mps = (n as f64) / (med * 1e3);
            println!(
                "{:<30} {:>9} {:>10.2} {:>10.2} {:>12.2}",
                "FMM [fp64]", n, med, min, mps
            );
        }
        println!("{}", "-".repeat(75));
    }

    // 3. Detailed Phase Breakdown (ms)
    println!("\n=== 3. Per-Phase Timing Breakdown (ms, avg of 3 runs after warmup) ===");
    print_phase_header();
    {
        let n_dir = 65_536;
        let p_dir = make_particles("plummer", n_dir, cfg.softening);
        for &(label, prec) in &[
            ("Direct [fp32]", GpuPrecision::Fp32),
            ("Direct [df32]", GpuPrecision::DoubleFp32),
        ] {
            let solver = GpuDirectSolver::new(rt.clone(), prec);
            let _ = solver.compute_forces(&p_dir, &params);
            let mut ts = Vec::new();
            for _ in 0..3 {
                let (_, t) = solver.compute_forces_profiled(&p_dir, &params);
                ts.push(t);
            }
            print_phase_row(label, n_dir, &avg_timings(&ts));
        }

        let n_big = 1_000_000;
        let p_big = make_particles("plummer", n_big, cfg.softening);
        for &(label, prec) in &[
            ("BH [fp32]", GpuPrecision::Fp32),
            ("BH [df32]", GpuPrecision::DoubleFp32),
        ] {
            let solver = GpuBarnesHutSolver::new(rt.clone(), cfg.theta, prec);
            let _ = solver.compute_forces(&p_big, &params);
            let mut ts = Vec::new();
            for _ in 0..3 {
                let (_, t) = solver.compute_forces_profiled(&p_big, &params);
                ts.push(t);
            }
            print_phase_row(label, n_big, &avg_timings(&ts));
        }

        for &(label, prec) in &[
            ("FMM (p=6) [fp32]", GpuPrecision::Fp32),
            ("FMM (p=6) [df32]", GpuPrecision::DoubleFp32),
        ] {
            let solver = GpuFmmSolver::new(rt.clone(), cfg.fmm_order, cfg.theta, prec);
            let _ = solver.compute_forces(&p_big, &params);
            let mut ts = Vec::new();
            for _ in 0..3 {
                let (_, t) = solver.compute_forces_profiled(&p_big, &params);
                ts.push(t);
            }
            print_phase_row(label, n_big, &avg_timings(&ts));
        }
    }

    // 4. End-to-End Multi-Step Simulation Benchmark
    println!("\n=== 4. End-to-End Multi-Step Simulation (N = 500,000, 10 steps, dt = 0.01) ===");
    let n_sim = 500_000;
    let steps = 10;
    let p_sim = make_particles("plummer", n_sim, cfg.softening);
    {
        let solver = GpuBarnesHutSolver::new(rt.clone(), cfg.theta, GpuPrecision::DoubleFp32);
        let mut sim = Simulation::new(p_sim.clone(), params, solver);
        sim.step(0.01); // warmup
        let t0 = Instant::now();
        sim.advance(steps, 0.01);
        let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
        println!(
            "  Simulation BH  [df32]: {:>7.2} ms/step ({:>6.2} Mpart/s)",
            ms,
            n_sim as f64 / (ms * 1e3)
        );
    }
    {
        let solver = GpuFmmSolver::new(rt.clone(), cfg.fmm_order, cfg.theta, GpuPrecision::DoubleFp32);
        let mut sim = Simulation::new(p_sim, params, solver);
        sim.step(0.01); // warmup
        let t0 = Instant::now();
        sim.advance(steps, 0.01);
        let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
        println!(
            "  Simulation FMM [df32]: {:>7.2} ms/step ({:>6.2} Mpart/s)",
            ms,
            n_sim as f64 / (ms * 1e3)
        );
    }
}

fn main() {
    let cfg = parse_args();
    let rt = CudaRuntime::new(0).expect("failed to initialize CUDA runtime");
    let info = &rt.info;
    println!(
        "CUDA Device {}: {} (sm_{}{}, {:.1} GB VRAM, FP32:FP64 = {}:1 -> Auto={:?}) | CPU threads = {}",
        info.ordinal,
        info.name,
        info.compute_capability.0,
        info.compute_capability.1,
        info.total_mem_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        info.fp32_to_fp64_ratio,
        info.recommended_precision,
        rayon::current_num_threads()
    );

    if let Some(target) = cfg.only.as_deref() {
        run_single_target(&rt, &cfg, target);
    } else {
        run_full_suite(&rt, &cfg);
    }
}
