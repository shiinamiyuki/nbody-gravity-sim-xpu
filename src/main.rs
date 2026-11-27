use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{Duration, Instant};

use nbody_gravity_sim::export::BinaryTrajectoryWriter;
use nbody_gravity_sim::ic;
use nbody_gravity_sim::scene::{
    Checkpoint, default_checkpoint_path, load_checkpoint, load_particles, save_checkpoint,
    save_particles_npy,
};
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
           nbody-gravity-sim run <solver> [N] [steps] [dt] [output.nbody] [scene] [stride] [flags...]\n\
               Run a built-in scene or load an arbitrary scene from NumPy .npy / .csv / .ckpt.\n\
           nbody-gravity-sim resume <solver> <traj.nbody|state.ckpt> [steps] [dt] [stride] [flags...]\n\
               Continue a trajectory seamlessly from its companion .ckpt (appends in-place to .nbody\n\
               unless --output <new.nbody> is given).\n\
           nbody-gravity-sim serve [port_or_addr] [root_dir]\n\
               Start HTTP server for web/index.html + remote .nbody file browser (SSH-friendly).\n\
         \n\
         Solvers:\n\
           CPU:  direct, bh, fmm\n\
           CUDA: gpu-direct, gpu-bh, gpu-fmm (auto precision: df32 on GeForce, fp64 on datacenter)\n\
                 gpu-direct-{{fp64,df32,fp32}}, gpu-bh-{{fp64,df32,fp32}}, gpu-fmm-{{fp64,df32,fp32}}\n\
         \n\
         Scenes (--scene):\n\
           Built-in: plummer (default), collide, plummer_collide, kepler, figure8\n\
           Custom:   path to .npy (shape (N, 7): [x, y, z, vx, vy, vz, mass], float64/float32),\n\
                     .csv/.txt (7 columns), or .ckpt file\n\
         \n\
         Flags (for `run` and `resume`):\n\
           --scene <name|path>      Built-in scene name or .npy/.csv/.ckpt particle file\n\
           --resume <path>          Resume from .nbody (uses <path>.ckpt) or .ckpt\n\
           --n <N>                  Particle count for built-in scenes (default: 2000)\n\
           --steps <S>              Number of timesteps to integrate (default: 100)\n\
           --dt <dt>                Timestep size (default: 0.01)\n\
           --output, -o <path>      Output .nbody trajectory file (use '-' to disable)\n\
           --stride <K>             Save a frame every K steps (default: 1)\n\
           --g <G>                  Gravitational constant (default: 1.0, or checkpoint value)\n\
           --softening, --eps <e>   Plummer softening length (default: scene-dependent or 0.0)\n\
           --theta <th >            Barnes-Hut / FMM opening angle (default: 0.5)\n\
           --order <p>              FMM multipole expansion order (default: 6)\n\
           --checkpoint <path>      Checkpoint output path (default: <output>.ckpt)\n\
           --no-checkpoint          Skip saving a .ckpt file at the end of the run\n\
           --save-npy <path.npy>    Also save final particle state as NumPy (N, 7) float64 .npy\n\
           --append                 Append frames when writing to an existing --output .nbody\n\
         \n\
         Examples:\n\
           # Run a scene exported from Python: np.save('my_scene.npy', arr)  # shape (N, 7)\n\
           cargo run --release --features cuda -- run gpu-bh --scene my_scene.npy --steps 600 --dt 0.02 --softening 0.05 -o sim.nbody --stride 2\n\
           # Continue sim.nbody for another 600 steps (appends directly to sim.nbody)\n\
           cargo run --release --features cuda -- resume gpu-bh sim.nbody --steps 600 --dt 0.02 --stride 2\n"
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

fn load_scene_or_builtin(scene: &str, n: usize, g: f64) -> Result<(Particles, f64), String> {
    match scene {
        "plummer" => Ok((ic::plummer_sphere(n, 1.0, 1.0, g, 42), 0.05)),
        "collide" | "collision" | "galaxies" => {
            let half = (n / 2).max(1);
            let softening = 0.06;
            Ok((
                ic::colliding_disk_galaxies(half, 1.0, 1.8, g, softening, 42),
                softening,
            ))
        }
        "plummer_collide" => {
            let half = (n / 2).max(1);
            Ok((
                ic::colliding_plummer_clusters(half, 1.0, 0.8, 5.5, 1.4, 0.35, g, 42),
                0.06,
            ))
        }
        "kepler" => Ok((ic::two_body_kepler(1.0, 0.5, 1.5, 0.5, g), 0.0)),
        "figure8" | "fig8" => Ok((ic::figure_eight_three_body(), 0.0)),
        path_str => {
            let path = Path::new(path_str);
            if !path.exists() {
                return Err(format!(
                    "Unknown built-in scene '{path_str}' and file does not exist. \
                     Built-ins: plummer, collide, plummer_collide, kepler, figure8; \
                     or pass a .npy / .csv / .ckpt file path."
                ));
            }
            let particles = load_particles(path)
                .map_err(|e| format!("Failed to load scene file '{path_str}': {e}"))?;
            Ok((particles, 0.0))
        }
    }
}

fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

struct RunOpts {
    scene: String,
    resume_from: Option<PathBuf>,
    n: usize,
    steps: usize,
    dt: f64,
    output: Option<PathBuf>,
    stride: usize,
    g: Option<f64>,
    softening: Option<f64>,
    theta: f64,
    order: usize,
    checkpoint: Option<PathBuf>,
    no_checkpoint: bool,
    save_npy: Option<PathBuf>,
    append: bool,
}

impl Default for RunOpts {
    fn default() -> Self {
        Self {
            scene: "plummer".to_string(),
            resume_from: None,
            n: 2000,
            steps: 100,
            dt: 0.01,
            output: None,
            stride: 1,
            g: None,
            softening: None,
            theta: 0.5,
            order: 6,
            checkpoint: None,
            no_checkpoint: false,
            save_npy: None,
            append: false,
        }
    }
}

fn parse_value<T: FromStr>(val: &str, name: &str) -> T {
    val.parse::<T>().unwrap_or_else(|_| {
        eprintln!("Invalid {name} '{val}'");
        std::process::exit(1);
    })
}

fn parse_run_or_resume_opts(args: &[String], is_resume: bool) -> (String, RunOpts) {
    let method = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| if is_resume { String::new() } else { "fmm".to_string() });
    if method.is_empty() || method == "-h" || method == "--help" {
        print_usage();
        std::process::exit(if method.is_empty() { 1 } else { 0 });
    }

    let mut opts = RunOpts::default();
    let mut positionals: Vec<String> = Vec::new();
    let mut flag_set_n = false;
    let mut flag_set_steps = false;
    let mut flag_set_dt = false;
    let mut flag_set_output = false;
    let mut flag_set_scene = false;
    let mut flag_set_stride = false;

    let mut i = 3usize;
    while i < args.len() {
        let arg = &args[i];
        if arg == "-h" || arg == "--help" {
            print_usage();
            std::process::exit(0);
        }
        if arg == "--no-checkpoint" {
            opts.no_checkpoint = true;
            i += 1;
            continue;
        }
        if arg == "--append" {
            opts.append = true;
            i += 1;
            continue;
        }

        // Split `--flag=value` if present, otherwise consume the next arg for recognized flags.
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with('-') => (k, Some(v)),
            _ => (arg.as_str(), None),
        };

        let is_flag = matches!(
            flag,
            "--scene"
                | "--resume"
                | "--n"
                | "-n"
                | "--steps"
                | "-s"
                | "--dt"
                | "--output"
                | "-o"
                | "--stride"
                | "--g"
                | "--softening"
                | "--eps"
                | "--theta"
                | "--order"
                | "--checkpoint"
                | "--ckpt"
                | "--save-npy"
        );

        if is_flag {
            let val = if let Some(v) = inline_val {
                i += 1;
                v
            } else {
                let Some(next) = args.get(i + 1) else {
                    eprintln!("Missing value for flag '{flag}'");
                    std::process::exit(1);
                };
                i += 2;
                next.as_str()
            };

            match flag {
                "--scene" => {
                    opts.scene = val.to_string();
                    flag_set_scene = true;
                }
                "--resume" => {
                    opts.resume_from = Some(PathBuf::from(val));
                }
                "--n" | "-n" => {
                    opts.n = parse_value(val, "N");
                    flag_set_n = true;
                }
                "--steps" | "-s" => {
                    opts.steps = parse_value(val, "steps");
                    flag_set_steps = true;
                }
                "--dt" => {
                    opts.dt = parse_value(val, "dt");
                    flag_set_dt = true;
                }
                "--output" | "-o" => {
                    opts.output = (val != "-" && !val.is_empty()).then(|| PathBuf::from(val));
                    flag_set_output = true;
                }
                "--stride" => {
                    opts.stride = parse_value(val, "stride");
                    flag_set_stride = true;
                }
                "--g" => opts.g = Some(parse_value(val, "g")),
                "--softening" | "--eps" => opts.softening = Some(parse_value(val, "softening")),
                "--theta" => opts.theta = parse_value(val, "theta"),
                "--order" => opts.order = parse_value(val, "order"),
                "--checkpoint" | "--ckpt" => opts.checkpoint = Some(PathBuf::from(val)),
                "--save-npy" => opts.save_npy = Some(PathBuf::from(val)),
                _ => unreachable!(),
            }
        } else if arg.starts_with("--") || (arg.starts_with('-') && arg.len() > 1 && arg.parse::<f64>().is_err()) {
            eprintln!("Unknown flag '{arg}'");
            print_usage();
            std::process::exit(1);
        } else {
            positionals.push(arg.clone());
            i += 1;
        }
    }

    if is_resume {
        let mut p_idx = 0usize;
        if opts.resume_from.is_none() {
            let Some(target) = positionals.get(p_idx) else {
                eprintln!("`resume` requires a <trajectory.nbody | state.ckpt> path.");
                print_usage();
                std::process::exit(1);
            };
            opts.resume_from = Some(PathBuf::from(target));
            p_idx += 1;
        }
        if !flag_set_steps && let Some(v) = positionals.get(p_idx) {
            opts.steps = parse_value(v, "steps");
            p_idx += 1;
        }
        if !flag_set_dt && let Some(v) = positionals.get(p_idx) {
            opts.dt = parse_value(v, "dt");
            p_idx += 1;
        }
        if !flag_set_stride && let Some(v) = positionals.get(p_idx) {
            opts.stride = parse_value(v, "stride");
        }
    } else {
        // Backwards-compatible positional layout: [N] [steps] [dt] [output.nbody] [scene] [stride]
        if !flag_set_n && let Some(v) = positionals.first() {
            opts.n = parse_value(v, "N");
        }
        if !flag_set_steps && let Some(v) = positionals.get(1) {
            opts.steps = parse_value(v, "steps");
        }
        if !flag_set_dt && let Some(v) = positionals.get(2) {
            opts.dt = parse_value(v, "dt");
        }
        if !flag_set_output && let Some(v) = positionals.get(3) {
            opts.output = (v != "-" && !v.is_empty()).then(|| PathBuf::from(v));
        }
        if !flag_set_scene && let Some(v) = positionals.get(4) {
            opts.scene = v.clone();
        }
        if !flag_set_stride && let Some(v) = positionals.get(5) {
            opts.stride = parse_value(v, "stride");
        }
    }

    (method, opts)
}

fn run_sim<S: GravitySolver>(solver: S, opts: &RunOpts) {
    let stride = opts.stride.max(1);

    let (mut sim, scene_label, output_path, append_mode) = if let Some(resume_target) =
        opts.resume_from.as_deref()
    {
        let ckpt_in = default_checkpoint_path(resume_target);
        let ckpt = load_checkpoint(&ckpt_in).unwrap_or_else(|e| {
            if resume_target.extension().and_then(|s| s.to_str()) == Some("nbody")
                && !ckpt_in.exists()
            {
                eprintln!(
                    "Cannot resume '{}': companion checkpoint '{}' not found.\n\
                     (.nbody files only store f32 positions and scalar speed for visualization; \
                     run a simulation with this version to auto-generate the .nbody.ckpt file.)",
                    resume_target.display(),
                    ckpt_in.display()
                );
            } else {
                eprintln!("Failed to load checkpoint '{}': {e}", ckpt_in.display());
            }
            std::process::exit(1);
        });

        let g = opts.g.unwrap_or(ckpt.g);
        let softening = opts.softening.unwrap_or(ckpt.softening);
        let target_is_nbody = resume_target.extension().and_then(|s| s.to_str()) == Some("nbody");

        let (output_path, append_mode) = match opts.output.as_ref() {
            None if target_is_nbody => (Some(resume_target.to_path_buf()), true),
            None => (None, false),
            Some(out) => {
                let same = target_is_nbody && paths_refer_to_same_file(resume_target, out);
                (Some(out.clone()), opts.append || same)
            }
        };

        let params = SimParams {
            g,
            softening,
            num_threads: None,
        };
        let sim = Simulation::from_state(ckpt.particles, params, solver, ckpt.time, ckpt.step_count);
        let label = format!("resume:{}", resume_target.display());
        (sim, label, output_path, append_mode)
    } else {
        let g = opts.g.unwrap_or(1.0);
        let (particles, default_softening) =
            load_scene_or_builtin(&opts.scene, opts.n, g).unwrap_or_else(|msg| {
                eprintln!("{msg}");
                std::process::exit(1);
            });
        let softening = opts.softening.unwrap_or(default_softening);
        let params = SimParams {
            g,
            softening,
            num_threads: None,
        };
        let sim = Simulation::new(particles, params, solver);
        (sim, opts.scene.clone(), opts.output.clone(), opts.append)
    };

    let actual_n = sim.particles.len();
    let d0 = sim.diagnostics();
    let start_step = sim.step_count;
    let start_time = sim.time;

    let expected_new_frames = (opts.steps / stride + 1) as u64;
    let mut writer = output_path.as_deref().map(|path| {
        if append_mode && path.exists() {
            let mut w = BinaryTrajectoryWriter::open_append(path, actual_n).unwrap_or_else(|e| {
                eprintln!(
                    "Failed to open trajectory '{}' for appending: {e}",
                    path.display()
                );
                std::process::exit(1);
            });
            if w.frames_written() == 0 {
                w.write_frame(&d0, &sim.particles)
                    .expect("failed to write initial frame");
            }
            w
        } else {
            let mut w = BinaryTrajectoryWriter::create(path, actual_n, expected_new_frames)
                .unwrap_or_else(|e| {
                    eprintln!("Failed to create output file '{}': {e}", path.display());
                    std::process::exit(1);
                });
            w.write_frame(&d0, &sim.particles)
                .expect("failed to write initial frame");
            w
        }
    });

    let t_total = Instant::now();
    let mut solver_elapsed = Duration::ZERO;
    for _ in 1..=opts.steps {
        let t_step = Instant::now();
        sim.step(opts.dt);
        solver_elapsed += t_step.elapsed();
        if sim.step_count.is_multiple_of(stride as u64)
            && let Some(w) = writer.as_mut()
        {
            let diag = sim.diagnostics();
            w.write_frame(&diag, &sim.particles)
                .expect("failed to write frame");
        }
    }

    let frames_total = writer.map(|w| w.finish().expect("failed to finalize trajectory"));
    let total_elapsed = t_total.elapsed().as_secs_f64();
    let solver_secs = solver_elapsed.as_secs_f64();
    let d1 = sim.diagnostics();
    let rel_de = (d1.total_energy - d0.total_energy).abs() / d0.total_energy.abs().max(1e-30);

    if let Some(npy_path) = opts.save_npy.as_deref() {
        save_particles_npy(npy_path, &sim.particles).unwrap_or_else(|e| {
            eprintln!("Failed to save NumPy state '{}': {e}", npy_path.display());
            std::process::exit(1);
        });
    }

    let ckpt_out = if opts.no_checkpoint {
        None
    } else if let Some(p) = opts.checkpoint.clone() {
        Some(p)
    } else if let Some(out) = output_path.as_deref() {
        Some(default_checkpoint_path(out))
    } else {
        opts.resume_from.as_deref().map(default_checkpoint_path)
    };

    let end_step = sim.step_count;
    let end_time = sim.time;
    let g_used = sim.params.g;
    let eps_used = sim.params.softening;
    let solver_name = sim.solver.name();

    if let Some(ckpt_path) = ckpt_out.as_deref() {
        let ckpt = Checkpoint {
            particles: sim.particles,
            time: end_time,
            step_count: end_step,
            g: g_used,
            softening: eps_used,
        };
        save_checkpoint(ckpt_path, &ckpt).unwrap_or_else(|e| {
            eprintln!("Failed to save checkpoint '{}': {e}", ckpt_path.display());
            std::process::exit(1);
        });
    }

    println!(
        "Solver: {solver_name} | scene = {scene_label} | N = {actual_n} | steps = {start_step}..{end_step} (+{}) | t = {start_time:.4}..{end_time:.4} | G = {g_used} | eps = {eps_used} | solver = {solver_secs:.3}s ({:.2} ms/step) | wall = {total_elapsed:.3}s",
        opts.steps,
        solver_secs * 1e3 / opts.steps.max(1) as f64,
    );
    println!(
        "E0 = {:.6e}, E1 = {:.6e}, |dE/E0| = {:.2e}",
        d0.total_energy, d1.total_energy, rel_de
    );
    if let (Some(path), Some(f)) = (output_path.as_deref(), frames_total) {
        let verb = if append_mode { "Appended" } else { "Exported" };
        println!("{verb} trajectory ({f} total frames, {actual_n} particles) -> {}", path.display());
    }
    if let Some(ckpt_path) = ckpt_out.as_deref() {
        println!("Saved checkpoint (step {end_step}, t = {end_time:.4}) -> {}", ckpt_path.display());
    }
    if let Some(npy_path) = opts.save_npy.as_deref() {
        println!("Saved NumPy state ({actual_n} x 7 float64) -> {}", npy_path.display());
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
        "bh" => run_sim(GpuBarnesHutSolver::new(rt, opts.theta, precision), opts),
        "fmm" => run_sim(GpuFmmSolver::new(rt, opts.order, opts.theta, precision), opts),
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

fn dispatch_solver(method: &str, opts: &RunOpts) {
    match method {
        "direct" => run_sim(DirectSolver::new(), opts),
        "bh" | "barnes-hut" => run_sim(BarnesHutSolver::new(opts.theta), opts),
        "fmm" => run_sim(FmmSolver::new(opts.order, opts.theta), opts),
        #[cfg(feature = "cuda")]
        m if run_gpu_method(m, opts) => {}
        _ => {
            eprintln!("Unknown solver '{method}'. (For GPU solvers, build with `--features cuda`)");
            print_usage();
            std::process::exit(1);
        }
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
            let (method, opts) = parse_run_or_resume_opts(&args, false);
            dispatch_solver(&method, &opts);
        }
        "resume" => {
            let (method, opts) = parse_run_or_resume_opts(&args, true);
            dispatch_solver(&method, &opts);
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
