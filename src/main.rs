use std::env;
use std::time::Instant;

use nbody_gravity_sim::export::BinaryTrajectoryWriter;
use nbody_gravity_sim::ic;
use nbody_gravity_sim::server;
#[cfg(feature = "cuda")]
use nbody_gravity_sim::{
    CudaRuntime, GpuBarnesHutSolver, GpuDirectSolver, GpuFmmSolver, GpuPrecision,
};
use nbody_gravity_sim::{
    AccuracyMetrics, BarnesHutSolver, DirectSolver, FmmSolver, GravitySolver, Particles, SimParams,
    Simulation,
};

fn print_usage() {
    eprintln!(
        "Educational High-Performance N-Body Gravity Simulator (CPU + CUDA)\n\
         \n\
         Usage:\n\
           nbody-gravity-sim compare [N] [softening]\n\
               Compare CPU Direct, Barnes-Hut, and FMM accuracy & runtime.\n\
           nbody-gravity-sim compare-gpu [N] [softening]   (requires --features cuda)\n\
               Compare CUDA fp64, df32 (double-fp32), and fp32 across Direct, BH, and FMM.\n\
           nbody-gravity-sim run <solver> [N] [steps] [dt] [output.nbody] [scene] [stride]\n\
               Solvers: direct, bh, fmm\n\
                        gpu-direct, gpu-bh, gpu-fmm (auto precision: df32 on GeForce, fp64 on datacenter)\n\
                        gpu-direct-fp64, gpu-direct-df32, gpu-direct-fp32\n\
                        gpu-bh-fp64, gpu-bh-df32, gpu-bh-fp32\n\
                        gpu-fmm-fp64, gpu-fmm-df32, gpu-fmm-fp32\n\
               Scenes:  plummer (default), collide, kepler, figure8\n\
               Stride:  save every K steps (default: 1)\n\
           nbody-gravity-sim serve [port_or_addr] [root_dir]\n\
               Start HTTP server for web/index.html + remote .nbody file browser (SSH-friendly).\n\
         \n\
         Example:\n\
           cargo run --release --features cuda -- compare-gpu 50000 0.0\n\
           cargo run --release --features cuda -- run gpu-bh 100000 600 0.02 collide_100k.nbody collide 3\n"
    );
}

fn cmd_compare(n: usize, softening: f64) {
    let particles = ic::plummer_sphere(n, 1.0, 1.0, 1.0, 42);
    let params = SimParams {
        g: 1.0,
        softening,
        num_threads: None,
    };

    println!(
        "Comparing gravity solvers on Plummer sphere: N = {n}, softening = {softening}, threads = {}",
        rayon::current_num_threads()
    );
    println!(
        "{:<24} {:>10} {:>12} {:>12} {:>12}",
        "Solver", "Time (ms)", "L2 Force", "Max Force", "L2 Pot"
    );
    println!("{}", "-".repeat(74));

    let t0 = Instant::now();
    let direct_ref = DirectSolver::new().compute_forces(&particles, &params);
    let dt_direct = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "{:<24} {:>10.2} {:>12} {:>12} {:>12}",
        "Direct (Exact)", dt_direct, "0.00e0", "0.00e0", "0.00e0"
    );

    for &theta in &[0.7, 0.5, 0.3] {
        let solver = BarnesHutSolver::new(theta);
        let t0 = Instant::now();
        let res = solver.compute_forces(&particles, &params);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let m = AccuracyMetrics::compute(&res, &direct_ref);
        println!(
            "{:<24} {:>10.2} {:>12.2e} {:>12.2e} {:>12.2e}",
            format!("Barnes-Hut (th={theta:.1})"),
            ms,
            m.l2_force_rel,
            m.max_force_rel,
            m.l2_pot_rel
        );
    }

    for &order in &[4usize, 6, 8] {
        let solver = FmmSolver::new(order, 0.5);
        let t0 = Instant::now();
        let res = solver.compute_forces(&particles, &params);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let m = AccuracyMetrics::compute(&res, &direct_ref);
        println!(
            "{:<24} {:>10.2} {:>12.2e} {:>12.2e} {:>12.2e}",
            format!("FMM (p={order}, th=0.5)"),
            ms,
            m.l2_force_rel,
            m.max_force_rel,
            m.l2_pot_rel
        );
    }
}

fn build_scene(scene: &str, n: usize) -> (Particles, f64) {
    match scene {
        "plummer" => (ic::plummer_sphere(n, 1.0, 1.0, 1.0, 42), 0.05),
        "collide" | "collision" | "galaxies" => {
            let half = (n / 2).max(1);
            let softening = 0.06;
            (
                ic::colliding_disk_galaxies(half, 1.0, 1.8, 1.0, softening, 42),
                softening,
            )
        }
        "plummer_collide" => {
            let half = (n / 2).max(1);
            (
                ic::colliding_plummer_clusters(half, 1.0, 0.8, 5.5, 1.4, 0.35, 1.0, 42),
                0.06,
            )
        }
        "kepler" => (ic::two_body_kepler(1.0, 0.5, 1.5, 0.5, 1.0), 0.0),
        "figure8" | "fig8" => (ic::figure_eight_three_body(), 0.0),
        other => {
            eprintln!("Unknown scene '{other}', falling back to 'plummer'");
            (ic::plummer_sphere(n, 1.0, 1.0, 1.0, 42), 0.05)
        }
    }
}

fn run_sim<S: GravitySolver>(
    solver: S,
    scene: &str,
    n: usize,
    steps: usize,
    dt: f64,
    output: Option<&str>,
    stride: usize,
) {
    let stride = stride.max(1);
    let (particles, softening) = build_scene(scene, n);
    let actual_n = particles.len();
    let params = SimParams {
        g: 1.0,
        softening,
        num_threads: None,
    };

    let mut sim = Simulation::new(particles, params, solver);
    let d0 = sim.diagnostics();

    let expected_frames = (steps / stride + 1) as u64;
    let mut writer = output.map(|path| {
        BinaryTrajectoryWriter::create(path, actual_n, expected_frames)
            .expect("failed to create output file")
    });
    if let Some(w) = writer.as_mut() {
        w.write_frame(&d0, &sim.particles)
            .expect("failed to write initial frame");
    }

    let t0 = Instant::now();
    for step in 1..=steps {
        sim.step(dt);
        if step % stride == 0 {
            if let Some(w) = writer.as_mut() {
                let diag = sim.diagnostics();
                w.write_frame(&diag, &sim.particles)
                    .expect("failed to write frame");
            }
        }
    }
    let frames_saved = writer.map(|w| w.finish().expect("failed to finalize trajectory"));
    let elapsed = t0.elapsed().as_secs_f64();
    let d1 = sim.diagnostics();
    let rel_de = (d1.total_energy - d0.total_energy).abs() / d0.total_energy.abs().max(1e-30);

    println!(
        "Solver: {} | scene = {scene} | N = {actual_n} | steps = {steps} | dt = {dt} | elapsed = {:.3}s ({:.2} ms/step)",
        sim.solver.name(),
        elapsed,
        elapsed * 1e3 / steps.max(1) as f64
    );
    println!(
        "E0 = {:.6e}, E1 = {:.6e}, |dE/E0| = {:.2e}",
        d0.total_energy, d1.total_energy, rel_de
    );
    if let (Some(path), Some(f)) = (output, frames_saved) {
        println!("Exported {f} frames ({actual_n} particles) to {path}");
    }
}

#[cfg(feature = "cuda")]
fn cmd_compare_gpu(n: usize, softening: f64) {
    let rt = CudaRuntime::new(0).expect("failed to initialize CUDA runtime");
    let info = &rt.info;
    println!(
        "CUDA Device {}: {} (sm_{}{}, {:.1} GB VRAM, FP32:FP64 = {}:1 -> Auto={:?})",
        info.ordinal,
        info.name,
        info.compute_capability.0,
        info.compute_capability.1,
        info.total_mem_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        info.fp32_to_fp64_ratio,
        info.recommended_precision
    );

    let particles = ic::plummer_sphere(n, 1.0, 1.0, 1.0, 42);
    let params = SimParams {
        g: 1.0,
        softening,
        num_threads: None,
    };

    println!(
        "Plummer sphere N = {n}, softening = {softening} (times after 1 warmup call)"
    );
    println!(
        "{:<34} {:>10} {:>12} {:>12} {:>12}",
        "Solver", "Time (ms)", "L2 Force", "Max Force", "L2 Pot"
    );
    println!("{}", "-".repeat(84));

    // Use GPU Direct fp64 as exact reference (verified against CPU Direct in tests).
    let ref_solver = GpuDirectSolver::new(rt.clone(), GpuPrecision::Fp64);
    let _ = ref_solver.compute_forces(&particles, &params); // warmup
    let t0 = Instant::now();
    let exact_ref = ref_solver.compute_forces(&particles, &params);
    let ms_ref = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "{:<34} {:>10.2} {:>12} {:>12} {:>12}",
        ref_solver.name(),
        ms_ref,
        "0.00e0",
        "0.00e0",
        "0.00e0"
    );

    let bench = |label: &str, solver: &dyn GravitySolver| {
        let _ = solver.compute_forces(&particles, &params); // warmup
        let t0 = Instant::now();
        let res = solver.compute_forces(&particles, &params);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let m = AccuracyMetrics::compute(&res, &exact_ref);
        println!(
            "{:<34} {:>10.2} {:>12.2e} {:>12.2e} {:>12.2e}",
            label, ms, m.l2_force_rel, m.max_force_rel, m.l2_pot_rel
        );
    };

    bench("CUDA Direct O(N^2) [df32]", &GpuDirectSolver::new(rt.clone(), GpuPrecision::DoubleFp32));
    bench("CUDA Direct O(N^2) [fp32]", &GpuDirectSolver::new(rt.clone(), GpuPrecision::Fp32));
    bench("CUDA BH (th=0.5) [fp64]", &GpuBarnesHutSolver::new(rt.clone(), 0.5, GpuPrecision::Fp64));
    bench("CUDA BH (th=0.5) [df32]", &GpuBarnesHutSolver::new(rt.clone(), 0.5, GpuPrecision::DoubleFp32));
    bench("CUDA BH (th=0.5) [fp32]", &GpuBarnesHutSolver::new(rt.clone(), 0.5, GpuPrecision::Fp32));
    bench("CUDA FMM (p=6,th=0.5) [fp64]", &GpuFmmSolver::new(rt.clone(), 6, 0.5, GpuPrecision::Fp64));
    bench("CUDA FMM (p=6,th=0.5) [df32]", &GpuFmmSolver::new(rt.clone(), 6, 0.5, GpuPrecision::DoubleFp32));
    bench("CUDA FMM (p=6,th=0.5) [fp32]", &GpuFmmSolver::new(rt.clone(), 6, 0.5, GpuPrecision::Fp32));
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        cmd_compare(2000, 0.0);
        return;
    }

    match args[1].as_str() {
        "compare" => {
            let n = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2000);
            let softening = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            cmd_compare(n, softening);
        }
        "compare-gpu" => {
            #[cfg(feature = "cuda")]
            {
                let n = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20000);
                let softening = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                cmd_compare_gpu(n, softening);
            }
            #[cfg(not(feature = "cuda"))]
            {
                eprintln!("CUDA feature not enabled. Rebuild with: cargo run --release --features cuda -- compare-gpu");
            }
        }
        "run" => {
            let method = args.get(2).map(|s| s.as_str()).unwrap_or("fmm");
            let n = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2000);
            let steps = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(100);
            let dt = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.01);
            let output = args
                .get(6)
                .map(|s| s.as_str())
                .filter(|s| *s != "-" && !s.is_empty());
            let scene = args.get(7).map(|s| s.as_str()).unwrap_or("plummer");
            let stride = args.get(8).and_then(|s| s.parse().ok()).unwrap_or(1);

            match method {
                "direct" => run_sim(DirectSolver::new(), scene, n, steps, dt, output, stride),
                "bh" | "barnes-hut" => {
                    run_sim(BarnesHutSolver::new(0.5), scene, n, steps, dt, output, stride)
                }
                "fmm" => run_sim(FmmSolver::new(6, 0.5), scene, n, steps, dt, output, stride),
                #[cfg(feature = "cuda")]
                "gpu-direct" | "gpu-direct-auto" => {
                    let rt = CudaRuntime::new(0).expect("CUDA init failed");
                    run_sim(GpuDirectSolver::new(rt, GpuPrecision::Auto), scene, n, steps, dt, output, stride);
                }
                #[cfg(feature = "cuda")]
                "gpu-direct-fp64" => {
                    let rt = CudaRuntime::new(0).expect("CUDA init failed");
                    run_sim(GpuDirectSolver::new(rt, GpuPrecision::Fp64), scene, n, steps, dt, output, stride);
                }
                #[cfg(feature = "cuda")]
                "gpu-direct-df32" => {
                    let rt = CudaRuntime::new(0).expect("CUDA init failed");
                    run_sim(GpuDirectSolver::new(rt, GpuPrecision::DoubleFp32), scene, n, steps, dt, output, stride);
                }
                #[cfg(feature = "cuda")]
                "gpu-direct-fp32" => {
                    let rt = CudaRuntime::new(0).expect("CUDA init failed");
                    run_sim(GpuDirectSolver::new(rt, GpuPrecision::Fp32), scene, n, steps, dt, output, stride);
                }
                #[cfg(feature = "cuda")]
                "gpu-bh" | "gpu-bh-auto" => {
                    let rt = CudaRuntime::new(0).expect("CUDA init failed");
                    run_sim(GpuBarnesHutSolver::new(rt, 0.5, GpuPrecision::Auto), scene, n, steps, dt, output, stride);
                }
                #[cfg(feature = "cuda")]
                "gpu-bh-fp64" => {
                    let rt = CudaRuntime::new(0).expect("CUDA init failed");
                    run_sim(GpuBarnesHutSolver::new(rt, 0.5, GpuPrecision::Fp64), scene, n, steps, dt, output, stride);
                }
                #[cfg(feature = "cuda")]
                "gpu-bh-df32" => {
                    let rt = CudaRuntime::new(0).expect("CUDA init failed");
                    run_sim(GpuBarnesHutSolver::new(rt, 0.5, GpuPrecision::DoubleFp32), scene, n, steps, dt, output, stride);
                }
                #[cfg(feature = "cuda")]
                "gpu-bh-fp32" => {
                    let rt = CudaRuntime::new(0).expect("CUDA init failed");
                    run_sim(GpuBarnesHutSolver::new(rt, 0.5, GpuPrecision::Fp32), scene, n, steps, dt, output, stride);
                }
                #[cfg(feature = "cuda")]
                "gpu-fmm" | "gpu-fmm-auto" => {
                    let rt = CudaRuntime::new(0).expect("CUDA init failed");
                    run_sim(GpuFmmSolver::new(rt, 6, 0.5, GpuPrecision::Auto), scene, n, steps, dt, output, stride);
                }
                #[cfg(feature = "cuda")]
                "gpu-fmm-fp64" => {
                    let rt = CudaRuntime::new(0).expect("CUDA init failed");
                    run_sim(GpuFmmSolver::new(rt, 6, 0.5, GpuPrecision::Fp64), scene, n, steps, dt, output, stride);
                }
                #[cfg(feature = "cuda")]
                "gpu-fmm-df32" => {
                    let rt = CudaRuntime::new(0).expect("CUDA init failed");
                    run_sim(GpuFmmSolver::new(rt, 6, 0.5, GpuPrecision::DoubleFp32), scene, n, steps, dt, output, stride);
                }
                #[cfg(feature = "cuda")]
                "gpu-fmm-fp32" => {
                    let rt = CudaRuntime::new(0).expect("CUDA init failed");
                    run_sim(GpuFmmSolver::new(rt, 6, 0.5, GpuPrecision::Fp32), scene, n, steps, dt, output, stride);
                }
                _ => {
                    eprintln!("Unknown solver '{method}'. (For GPU solvers, build with `--features cuda`)");
                    print_usage();
                }
            }
        }
        "serve" => {
            let bind_arg = args.get(2).map(|s| s.as_str()).unwrap_or("8080");
            let addr = if bind_arg.contains(':') {
                bind_arg.to_string()
            } else {
                format!("127.0.0.1:{bind_arg}")
            };
            let root = args.get(3).map(|s| s.as_str()).unwrap_or(".");
            if let Err(e) = server::serve(&addr, root) {
                eprintln!("Server error: {e}");
                std::process::exit(1);
            }
        }
        _ => print_usage(),
    }
}
