use std::env;
use std::time::Instant;

use nbody_gravity_sim::export::BinaryTrajectoryWriter;
use nbody_gravity_sim::ic;
use nbody_gravity_sim::{
    AccuracyMetrics, BarnesHutSolver, DirectSolver, FmmSolver, GravitySolver, SimParams, Simulation,
};

fn print_usage() {
    eprintln!(
        "Educational High-Performance N-Body Gravity Simulator (CPU)\n\
         \n\
         Usage:\n\
           nbody-gravity-sim compare [N] [softening]\n\
               Compare Direct, Barnes-Hut, and FMM accuracy & runtime on a Plummer sphere.\n\
           nbody-gravity-sim run <direct|bh|fmm> [N] [steps] [dt] [output.nbody]\n\
               Run a Leapfrog simulation and optionally export a binary trajectory.\n"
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

fn run_sim<S: GravitySolver>(
    solver: S,
    n: usize,
    steps: usize,
    dt: f64,
    output: Option<&str>,
) {
    let particles = ic::plummer_sphere(n, 1.0, 1.0, 1.0, 42);
    let params = SimParams {
        g: 1.0,
        softening: 0.05,
        num_threads: None,
    };

    let mut sim = Simulation::new(particles, params, solver);
    let d0 = sim.diagnostics();

    let mut writer = output.map(|path| {
        BinaryTrajectoryWriter::create(path, n, (steps + 1) as u64)
            .expect("failed to create output file")
    });
    if let Some(w) = writer.as_mut() {
        w.write_frame(sim.time, &sim.particles)
            .expect("failed to write initial frame");
    }

    let t0 = Instant::now();
    for _ in 0..steps {
        sim.step(dt);
        if let Some(w) = writer.as_mut() {
            w.write_frame(sim.time, &sim.particles)
                .expect("failed to write frame");
        }
    }
    if let Some(w) = writer.as_mut() {
        w.flush().expect("failed to flush trajectory");
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let d1 = sim.diagnostics();
    let rel_de = (d1.total_energy - d0.total_energy).abs() / d0.total_energy.abs();

    println!(
        "Solver: {} | N = {n} | steps = {steps} | dt = {dt} | elapsed = {:.3}s ({:.2} ms/step)",
        sim.solver.name(),
        elapsed,
        elapsed * 1e3 / steps.max(1) as f64
    );
    println!(
        "E0 = {:.6e}, E1 = {:.6e}, |dE/E0| = {:.2e}",
        d0.total_energy, d1.total_energy, rel_de
    );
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
        "run" => {
            let method = args.get(2).map(|s| s.as_str()).unwrap_or("fmm");
            let n = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2000);
            let steps = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(50);
            let dt = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.01);
            let output = args.get(6).map(|s| s.as_str());
            match method {
                "direct" => run_sim(DirectSolver::new(), n, steps, dt, output),
                "bh" | "barnes-hut" => run_sim(BarnesHutSolver::new(0.5), n, steps, dt, output),
                "fmm" => run_sim(FmmSolver::new(6, 0.5), n, steps, dt, output),
                _ => {
                    eprintln!("Unknown solver '{method}'. Expected: direct, bh, fmm");
                    print_usage();
                }
            }
        }
        _ => print_usage(),
    }
}
