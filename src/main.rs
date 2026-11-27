use std::env;
use std::str::FromStr;
use std::time::{Duration, Instant};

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
               Scenes:  plummer (default), collide, plummer_collide, kepler, figure8\n\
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

struct RunOpts<'a> {
    scene: &'a str,
    n: usize,
    steps: usize,
    dt: f64,
    output: Option<&'a str>,
    stride: usize,
}

fn run_sim<S: GravitySolver>(solver: S, opts: &RunOpts) {
    let stride = opts.stride.max(1);
    let (particles, softening) = build_scene(opts.scene, opts.n);
    let actual_n = particles.len();
    let params = SimParams {
        g: 1.0,
        softening,
        num_threads: None,
    };

    let mut sim = Simulation::new(particles, params, solver);
    let d0 = sim.diagnostics();

    let expected_frames = (opts.steps / stride + 1) as u64;
    let mut writer = opts.output.map(|path| {
        BinaryTrajectoryWriter::create(path, actual_n, expected_frames)
            .expect("failed to create output file")
    });
    if let Some(w) = writer.as_mut() {
        w.write_frame(&d0, &sim.particles)
            .expect("failed to write initial frame");
    }

    let t_total = Instant::now();
    let mut solver_elapsed = Duration::ZERO;
    for step in 1..=opts.steps {
        let t_step = Instant::now();
        sim.step(opts.dt);
        solver_elapsed += t_step.elapsed();
        if step % stride == 0
            && let Some(w) = writer.as_mut()
        {
            let diag = sim.diagnostics();
            w.write_frame(&diag, &sim.particles)
                .expect("failed to write frame");
        }
    }
    let frames_saved = writer.map(|w| w.finish().expect("failed to finalize trajectory"));
    let total_elapsed = t_total.elapsed().as_secs_f64();
    let solver_secs = solver_elapsed.as_secs_f64();
    let d1 = sim.diagnostics();
    let rel_de = (d1.total_energy - d0.total_energy).abs() / d0.total_energy.abs().max(1e-30);

    println!(
        "Solver: {} | scene = {} | N = {actual_n} | steps = {} | dt = {} | solver = {:.3}s ({:.2} ms/step) | wall = {:.3}s",
        sim.solver.name(),
        opts.scene,
        opts.steps,
        opts.dt,
        solver_secs,
        solver_secs * 1e3 / opts.steps.max(1) as f64,
        total_elapsed
    );
    println!(
        "E0 = {:.6e}, E1 = {:.6e}, |dE/E0| = {:.2e}",
        d0.total_energy, d1.total_energy, rel_de
    );
    if let (Some(path), Some(f)) = (opts.output, frames_saved) {
        println!("Exported {f} frames ({actual_n} particles) to {path}");
    }
}

#[cfg(feature = "cuda")]
fn run_gpu_method(method: &str, opts: &RunOpts) -> bool {
    let Some(rest) = method.strip_prefix("gpu-") else {
        return false;
    };
    let (algo, prec_str) = rest.split_once('-').unwrap_or((rest, "auto"));
    let precision = match prec_str {
        "auto" => GpuPrecision::Auto,
        "fp64" => GpuPrecision::Fp64,
        "df32" => GpuPrecision::DoubleFp32,
        "fp32" => GpuPrecision::Fp32,
        _ => return false,
    };
    if !matches!(algo, "direct" | "bh" | "fmm") {
        return false;
    }

    let rt = CudaRuntime::new(0).expect("CUDA init failed");
    match algo {
        "direct" => run_sim(GpuDirectSolver::new(rt, precision), opts),
        "bh" => run_sim(GpuBarnesHutSolver::new(rt, 0.5, precision), opts),
        "fmm" => run_sim(GpuFmmSolver::new(rt, 6, 0.5, precision), opts),
        _ => unreachable!(),
    }
    true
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

fn parse_arg<T: FromStr>(args: &[String], idx: usize, name: &str, default: T) -> T {
    match args.get(idx) {
        None => default,
        Some(s) => match s.parse::<T>() {
            Ok(v) => v,
            Err(_) => {
                eprintln!("Invalid {name} '{s}'");
                print_usage();
                std::process::exit(1);
            }
        },
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        cmd_compare(2000, 0.0);
        return;
    }

    match args[1].as_str() {
        "compare" => {
            let n = parse_arg(&args, 2, "N", 2000usize);
            let softening = parse_arg(&args, 3, "softening", 0.0f64);
            cmd_compare(n, softening);
        }
        "compare-gpu" => {
            #[cfg(feature = "cuda")]
            {
                let n = parse_arg(&args, 2, "N", 20000usize);
                let softening = parse_arg(&args, 3, "softening", 0.0f64);
                cmd_compare_gpu(n, softening);
            }
            #[cfg(not(feature = "cuda"))]
            {
                eprintln!("CUDA feature not enabled. Rebuild with: cargo run --release --features cuda -- compare-gpu");
            }
        }
        "run" => {
            let method = args.get(2).map(|s| s.as_str()).unwrap_or("fmm");
            let opts = RunOpts {
                n: parse_arg(&args, 3, "N", 2000usize),
                steps: parse_arg(&args, 4, "steps", 100usize),
                dt: parse_arg(&args, 5, "dt", 0.01f64),
                output: args
                    .get(6)
                    .map(|s| s.as_str())
                    .filter(|s| *s != "-" && !s.is_empty()),
                scene: args.get(7).map(|s| s.as_str()).unwrap_or("plummer"),
                stride: parse_arg(&args, 8, "stride", 1usize),
            };

            match method {
                "direct" => run_sim(DirectSolver::new(), &opts),
                "bh" | "barnes-hut" => run_sim(BarnesHutSolver::new(0.5), &opts),
                "fmm" => run_sim(FmmSolver::new(6, 0.5), &opts),
                #[cfg(feature = "cuda")]
                m if run_gpu_method(m, &opts) => {}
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
