use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{Duration, Instant};

use nbody_gravity_sim::archive::CheckpointArchive;
use nbody_gravity_sim::export::{
    AdaptiveTrigger, NBODY_VERSION_COMPRESSED, TrajectoryWriter, viz_sample_indices,
};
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
           nbody-gravity-sim resume <solver> <traj.nbody|state.ckpt|archive_dir> [steps] [dt] [stride] [flags...]\n\
               Continue a trajectory or adaptive checkpoint archive seamlessly.\n\
           nbody-gravity-sim replay <solver> <archive_dir> --output <out.nbody> [flags...]\n\
               Recompute any [t_start, t_end] window from an adaptive checkpoint archive and\n\
               export a quantized + compressed NBOD v3 trajectory (or .npy snapshot).\n\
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
         Core & Compression Flags (run / resume / replay):\n\
           --scene <name|path>        Built-in scene name or .npy/.csv/.ckpt particle file\n\
           --resume <path>            Resume from .nbody, .ckpt, or archive directory\n\
           --n <N>                    Particle count for built-in scenes (default: 2000)\n\
           --steps <S>                Number of timesteps to integrate (default: 100)\n\
           --dt <dt>                  Timestep size (default: 0.01, or archive dt_hint on replay)\n\
           --output, -o <path>        Output .nbody trajectory file (use '-' to disable)\n\
           --stride <K>               Save a frame every K steps (default: 1)\n\
           --compress                 Write compressed NBOD v3 (16-bit asinh + GOP delta + BP64)\n\
           --uncompressed, --raw      Write raw float32 NBOD v2 (default on `run`; `replay` defaults compressed)\n\
           --gop <G>                  Keyframe interval for NBOD v3 (default: 16)\n\
           --adaptive-frames <frac>   Record frames adaptively when RMS disp / dK exceeds <frac>\n\
           --viz-particles <K>        Export deterministic K-particle subset to .nbody (full N in .ckpt)\n\
           --g <G>                    Gravitational constant (default: 1.0, or checkpoint value)\n\
           --softening, --eps <e>     Plummer softening length (default: scene-dependent or 0.0)\n\
           --theta <th>               Barnes-Hut / FMM opening angle (default: 0.5)\n\
           --order <p>                FMM multipole expansion order (default: 6)\n\
           --checkpoint <path>        Single checkpoint output path (default: <output>.ckpt)\n\
           --no-checkpoint            Skip saving a single .ckpt file at the end of the run\n\
           --save-npy <path.npy>      Export final particle state as NumPy (N, 7) float64 .npy\n\
           --append                   Append frames when writing to an existing --output .nbody\n\
         \n\
         Adaptive Archive & Replay Flags:\n\
           --archive <dir>            Save sparse adaptive full-precision checkpoints into <dir>/\n\
           --ckpt-min-steps <K>       Minimum steps between adaptive checkpoints (default: 10)\n\
           --ckpt-max-steps <M>       Maximum steps between adaptive checkpoints (default: 200)\n\
           --ckpt-disp <frac>         RMS disp / dK trigger threshold (default: 0.15)\n\
           --t-start <t>              Replay start simulation time (default: archive start)\n\
           --t-end <t>                Replay end simulation time (default: archive end)\n\
           --step-start <S>           Replay start step (overrides --t-start)\n\
           --step-end <S>             Replay end step (overrides --t-end)\n\
         \n\
         Examples:\n\
           # 1. Large-scale run: store sparse adaptive checkpoints (no huge trajectory file)\n\
           cargo run --release --features cuda -- run gpu-bh --scene my_scene.npy --steps 1200 --dt 0.02 --softening 0.05 --archive run_1m\n\
           # 2. Replay an interesting time window into a quantized + compressed NBOD v3 file\n\
           cargo run --release --features cuda -- replay gpu-bh run_1m --t-start 6.0 --t-end 14.0 --stride 1 --viz-particles 200000 -o zoom.nbody\n\
           # 3. Continue the archive for 800 more steps\n\
           cargo run --release --features cuda -- resume gpu-bh run_1m --steps 800 --dt 0.02\n"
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommandMode {
    Run,
    Resume,
    Replay,
}

struct RunOpts {
    mode: CommandMode,
    scene: String,
    resume_from: Option<PathBuf>,
    archive_dir: Option<PathBuf>,
    n: usize,
    steps: usize,
    dt: Option<f64>,
    output: Option<PathBuf>,
    stride: usize,
    compress: bool,
    gop_size: usize,
    adaptive_frames: Option<f64>,
    viz_particles: Option<usize>,
    g: Option<f64>,
    softening: Option<f64>,
    theta: f64,
    order: usize,
    checkpoint: Option<PathBuf>,
    no_checkpoint: bool,
    save_npy: Option<PathBuf>,
    append: bool,
    ckpt_min_steps: u64,
    ckpt_max_steps: u64,
    ckpt_disp: f64,
    t_start: Option<f64>,
    t_end: Option<f64>,
    step_start: Option<u64>,
    step_end: Option<u64>,
}

impl RunOpts {
    fn new(mode: CommandMode) -> Self {
        Self {
            mode,
            scene: "plummer".to_string(),
            resume_from: None,
            archive_dir: None,
            n: 2000,
            steps: 100,
            dt: None,
            output: None,
            stride: 1,
            // Replay defaults to quantized + compressed NBOD v3; run defaults to v2 unless --compress.
            compress: mode == CommandMode::Replay,
            gop_size: 16,
            adaptive_frames: None,
            viz_particles: None,
            g: None,
            softening: None,
            theta: 0.5,
            order: 6,
            checkpoint: None,
            no_checkpoint: false,
            save_npy: None,
            append: false,
            ckpt_min_steps: 10,
            ckpt_max_steps: 200,
            ckpt_disp: 0.15,
            t_start: None,
            t_end: None,
            step_start: None,
            step_end: None,
        }
    }
}

fn parse_value<T: FromStr>(val: &str, name: &str) -> T {
    val.parse::<T>().unwrap_or_else(|_| {
        eprintln!("Invalid {name} '{val}'");
        std::process::exit(1);
    })
}

fn parse_command_opts(args: &[String], mode: CommandMode) -> (String, RunOpts) {
    let method = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| if mode == CommandMode::Run { "fmm".to_string() } else { String::new() });
    if method.is_empty() || method == "-h" || method == "--help" {
        print_usage();
        std::process::exit(if method.is_empty() { 1 } else { 0 });
    }

    let mut opts = RunOpts::new(mode);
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
        match arg.as_str() {
            "--no-checkpoint" => {
                opts.no_checkpoint = true;
                i += 1;
                continue;
            }
            "--append" => {
                opts.append = true;
                i += 1;
                continue;
            }
            "--compress" | "-c" => {
                opts.compress = true;
                i += 1;
                continue;
            }
            "--uncompressed" | "--raw" => {
                opts.compress = false;
                i += 1;
                continue;
            }
            _ => {}
        }

        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with('-') => (k, Some(v)),
            _ => (arg.as_str(), None),
        };

        let is_flag = matches!(
            flag,
            "--scene"
                | "--resume"
                | "--archive"
                | "--n"
                | "-n"
                | "--steps"
                | "-s"
                | "--dt"
                | "--output"
                | "-o"
                | "--stride"
                | "--gop"
                | "--adaptive-frames"
                | "--viz-particles"
                | "--g"
                | "--softening"
                | "--eps"
                | "--theta"
                | "--order"
                | "--checkpoint"
                | "--ckpt"
                | "--save-npy"
                | "--ckpt-min-steps"
                | "--ckpt-max-steps"
                | "--ckpt-disp"
                | "--t-start"
                | "--t-end"
                | "--step-start"
                | "--step-end"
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
                "--resume" => opts.resume_from = Some(PathBuf::from(val)),
                "--archive" => opts.archive_dir = Some(PathBuf::from(val)),
                "--n" | "-n" => {
                    opts.n = parse_value(val, "N");
                    flag_set_n = true;
                }
                "--steps" | "-s" => {
                    opts.steps = parse_value(val, "steps");
                    flag_set_steps = true;
                }
                "--dt" => {
                    opts.dt = Some(parse_value(val, "dt"));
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
                "--gop" => opts.gop_size = parse_value::<usize>(val, "gop").max(1),
                "--adaptive-frames" => opts.adaptive_frames = Some(parse_value(val, "adaptive-frames")),
                "--viz-particles" => opts.viz_particles = Some(parse_value(val, "viz-particles")),
                "--g" => opts.g = Some(parse_value(val, "g")),
                "--softening" | "--eps" => opts.softening = Some(parse_value(val, "softening")),
                "--theta" => opts.theta = parse_value(val, "theta"),
                "--order" => opts.order = parse_value(val, "order"),
                "--checkpoint" | "--ckpt" => opts.checkpoint = Some(PathBuf::from(val)),
                "--save-npy" => opts.save_npy = Some(PathBuf::from(val)),
                "--ckpt-min-steps" => opts.ckpt_min_steps = parse_value(val, "ckpt-min-steps"),
                "--ckpt-max-steps" => opts.ckpt_max_steps = parse_value(val, "ckpt-max-steps"),
                "--ckpt-disp" => opts.ckpt_disp = parse_value(val, "ckpt-disp"),
                "--t-start" => opts.t_start = Some(parse_value(val, "t-start")),
                "--t-end" => opts.t_end = Some(parse_value(val, "t-end")),
                "--step-start" => opts.step_start = Some(parse_value(val, "step-start")),
                "--step-end" => opts.step_end = Some(parse_value(val, "step-end")),
                _ => unreachable!(),
            }
        } else if arg.starts_with("--")
            || (arg.starts_with('-') && arg.len() > 1 && arg.parse::<f64>().is_err())
        {
            eprintln!("Unknown flag '{arg}'");
            print_usage();
            std::process::exit(1);
        } else {
            positionals.push(arg.clone());
            i += 1;
        }
    }

    match mode {
        CommandMode::Resume => {
            let mut p_idx = 0usize;
            if opts.resume_from.is_none() {
                let Some(target) = positionals.get(p_idx) else {
                    eprintln!("`resume` requires a <trajectory.nbody | state.ckpt | archive_dir> path.");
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
                opts.dt = Some(parse_value(v, "dt"));
                p_idx += 1;
            }
            if !flag_set_stride && let Some(v) = positionals.get(p_idx) {
                opts.stride = parse_value(v, "stride");
            }
        }
        CommandMode::Replay => {
            let mut p_idx = 0usize;
            if opts.archive_dir.is_none() {
                let Some(dir) = positionals.get(p_idx) else {
                    eprintln!("`replay` requires an <archive_dir> path.");
                    print_usage();
                    std::process::exit(1);
                };
                opts.archive_dir = Some(PathBuf::from(dir));
                p_idx += 1;
            }
            if !flag_set_output && let Some(v) = positionals.get(p_idx) {
                opts.output = (v != "-" && !v.is_empty()).then(|| PathBuf::from(v));
                p_idx += 1;
            }
            if !flag_set_stride && let Some(v) = positionals.get(p_idx) {
                opts.stride = parse_value(v, "stride");
            }
        }
        CommandMode::Run => {
            // Backwards-compatible positional layout: [N] [steps] [dt] [output.nbody] [scene] [stride]
            if !flag_set_n && let Some(v) = positionals.first() {
                opts.n = parse_value(v, "N");
            }
            if !flag_set_steps && let Some(v) = positionals.get(1) {
                opts.steps = parse_value(v, "steps");
            }
            if !flag_set_dt && let Some(v) = positionals.get(2) {
                opts.dt = Some(parse_value(v, "dt"));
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
    }

    (method, opts)
}

fn print_compression_summary(path: &Path, version: u32, n_viz: usize, total_frames: u64) {
    let Ok(meta) = fs::metadata(path) else { return };
    let actual_bytes = meta.len();
    if version == NBODY_VERSION_COMPRESSED && total_frames > 0 && n_viz > 0 {
        let raw_v2_bytes = 24u64 + total_frames * (32u64 + 16u64 * n_viz as u64);
        let ratio = raw_v2_bytes as f64 / actual_bytes.max(1) as f64;
        println!(
            "Compression: NBOD v3 = {:.2} MB vs raw v2 {:.2} MB ({:.2}x smaller)",
            actual_bytes as f64 / (1024.0 * 1024.0),
            raw_v2_bytes as f64 / (1024.0 * 1024.0),
            ratio
        );
    }
}

fn run_replay<S: GravitySolver>(solver: S, opts: &RunOpts) {
    let Some(archive_dir) = opts.archive_dir.as_deref() else {
        eprintln!("`replay` requires an <archive_dir> path.");
        std::process::exit(1);
    };
    let archive = CheckpointArchive::open(archive_dir).unwrap_or_else(|e| {
        eprintln!("Failed to open archive '{}': {e}", archive_dir.display());
        std::process::exit(1);
    });
    if archive.entries().is_empty() {
        eprintln!("Archive '{}' contains no checkpoints.", archive_dir.display());
        std::process::exit(1);
    }

    let first = &archive.entries()[0];
    let last = archive.latest().unwrap();

    let start_entry = if let Some(s) = opts.step_start {
        archive.find_at_or_before_step(s).unwrap()
    } else if let Some(t) = opts.t_start {
        archive.find_at_or_before_time(t).unwrap()
    } else {
        first
    };

    let ckpt = archive.load_entry(start_entry).unwrap_or_else(|e| {
        eprintln!(
            "Failed to load archive checkpoint '{}': {e}",
            archive.entry_path(start_entry).display()
        );
        std::process::exit(1);
    });

    let dt = opts.dt.unwrap_or_else(|| {
        if start_entry.dt_hint > 0.0 && start_entry.dt_hint.is_finite() {
            start_entry.dt_hint
        } else {
            0.01
        }
    });
    if dt <= 0.0 || !dt.is_finite() {
        eprintln!("Invalid dt '{dt}'");
        std::process::exit(1);
    }

    let target_start_time = opts.t_start.unwrap_or(start_entry.time);
    let target_start_step = opts.step_start;

    let total_steps_to_run: usize = if let Some(s_end) = opts.step_end {
        s_end.saturating_sub(ckpt.step_count) as usize
    } else if let Some(t_end) = opts.t_end {
        let span = (t_end - ckpt.time).max(0.0);
        (span / dt).ceil() as usize
    } else {
        last.step.saturating_sub(ckpt.step_count) as usize
    };

    let params = SimParams {
        g: opts.g.unwrap_or(ckpt.g),
        softening: opts.softening.unwrap_or(ckpt.softening),
        num_threads: None,
    };

    let mut sim = Simulation::from_state(ckpt.particles, params, solver, ckpt.time, ckpt.step_count);
    let full_n = sim.particles.len();
    let viz_indices = viz_sample_indices(full_n, opts.viz_particles);
    let n_viz = viz_indices.as_ref().map_or(full_n, Vec::len);
    let stride = opts.stride.max(1) as u64;

    let mut writer = opts.output.as_deref().map(|path| {
        TrajectoryWriter::create(
            path,
            n_viz,
            (total_steps_to_run as u64 / stride) + 1,
            opts.compress,
            opts.gop_size,
        )
        .unwrap_or_else(|e| {
            eprintln!("Failed to create output '{}': {e}", path.display());
            std::process::exit(1);
        })
    });

    let in_window = |step: u64, time: f64| -> bool {
        let after_start = match target_start_step {
            Some(s0) => step >= s0,
            None => time >= target_start_time - 1e-12,
        };
        let before_end = match (opts.step_end, opts.t_end) {
            (Some(s1), _) => step <= s1,
            (None, Some(t1)) => time <= t1 + 1e-12,
            (None, None) => true,
        };
        after_start && before_end
    };

    let mut frame_trigger: Option<AdaptiveTrigger> = None;
    let mut started_recording = false;

    if in_window(sim.step_count, sim.time) {
        let d0 = sim.diagnostics();
        if let Some(w) = writer.as_mut() {
            w.write_frame_subset(&d0, &sim.particles, viz_indices.as_deref())
                .expect("failed to write replay start frame");
        }
        if let Some(thresh) = opts.adaptive_frames {
            let max_gap = stride.max(32);
            frame_trigger = Some(AdaptiveTrigger::new(
                &sim.particles,
                sim.step_count,
                d0.kinetic_energy,
                1,
                max_gap,
                thresh,
            ));
        }
        started_recording = true;
    }

    let t_total = Instant::now();
    let mut solver_elapsed = Duration::ZERO;
    let mut last_recorded_step = sim.step_count;

    for _ in 0..total_steps_to_run {
        let t_step = Instant::now();
        sim.step(dt);
        solver_elapsed += t_step.elapsed();

        if !in_window(sim.step_count, sim.time) {
            if let Some(t_end) = opts.t_end
                && sim.time > t_end + 1e-12
            {
                break;
            }
            continue;
        }

        if !started_recording {
            let diag = sim.diagnostics();
            if let Some(w) = writer.as_mut() {
                w.write_frame_subset(&diag, &sim.particles, viz_indices.as_deref())
                    .expect("failed to write replay frame");
            }
            last_recorded_step = sim.step_count;
            if let Some(thresh) = opts.adaptive_frames {
                let max_gap = stride.max(32);
                frame_trigger = Some(AdaptiveTrigger::new(
                    &sim.particles,
                    sim.step_count,
                    diag.kinetic_energy,
                    1,
                    max_gap,
                    thresh,
                ));
            }
            started_recording = true;
            continue;
        }

        let should_save = if let Some(trigger) = frame_trigger.as_ref() {
            let k = sim.particles.kinetic_energy();
            trigger.should_trigger(&sim.particles, sim.step_count, k).is_some()
        } else {
            sim.step_count.is_multiple_of(stride)
        };

        if should_save {
            let diag = sim.diagnostics();
            if let Some(w) = writer.as_mut() {
                w.write_frame_subset(&diag, &sim.particles, viz_indices.as_deref())
                    .expect("failed to write replay frame");
            }
            last_recorded_step = sim.step_count;
            if let Some(trigger) = frame_trigger.as_mut() {
                trigger.mark_saved(&sim.particles, sim.step_count, diag.kinetic_energy);
            }
        }
    }

    // Ensure the exact end of the replay window is captured when using adaptive frames.
    if started_recording
        && frame_trigger.is_some()
        && last_recorded_step != sim.step_count
        && let Some(w) = writer.as_mut()
    {
        let diag = sim.diagnostics();
        w.write_frame_subset(&diag, &sim.particles, viz_indices.as_deref())
            .expect("failed to write final replay frame");
    }

    let version_and_frames = writer.map(|w| {
        let v = w.version();
        let f = w.finish().expect("failed to finalize replay trajectory");
        (v, f)
    });

    if let Some(npy_path) = opts.save_npy.as_deref() {
        save_particles_npy(npy_path, &sim.particles).unwrap_or_else(|e| {
            eprintln!("Failed to save NumPy state '{}': {e}", npy_path.display());
            std::process::exit(1);
        });
    }

    let total_elapsed = t_total.elapsed().as_secs_f64();
    let solver_secs = solver_elapsed.as_secs_f64();
    println!(
        "Replay: {} | archive = {} (from {}) | N = {full_n} (viz = {n_viz}) | steps = {}..{} | t = {:.4}..{:.4} | solver = {solver_secs:.3}s | wall = {total_elapsed:.3}s",
        sim.solver.name(),
        archive_dir.display(),
        start_entry.file,
        start_entry.step,
        sim.step_count,
        start_entry.time,
        sim.time,
    );
    if let (Some(path), Some((ver, frames))) = (opts.output.as_deref(), version_and_frames) {
        println!(
            "Exported NBOD v{ver} replay ({frames} frames, {n_viz} particles) -> {}",
            path.display()
        );
        print_compression_summary(path, ver, n_viz, frames);
    }
    if let Some(npy_path) = opts.save_npy.as_deref() {
        println!("Saved NumPy state ({full_n} x 7 float64) -> {}", npy_path.display());
    }
}

fn run_sim<S: GravitySolver>(solver: S, opts: &RunOpts) {
    if opts.mode == CommandMode::Replay {
        run_replay(solver, opts);
        return;
    }

    let stride = opts.stride.max(1);
    let dt = opts.dt.unwrap_or(0.01);

    let (mut sim, scene_label, output_path, append_mode, mut archive) = if let Some(resume_target) =
        opts.resume_from.as_deref()
    {
        let is_archive_dir = resume_target.is_dir() || resume_target.join("index.csv").exists();
        if is_archive_dir {
            let arch = CheckpointArchive::open(resume_target).unwrap_or_else(|e| {
                eprintln!(
                    "Failed to open checkpoint archive '{}': {e}",
                    resume_target.display()
                );
                std::process::exit(1);
            });
            let latest = arch.latest().unwrap_or_else(|| {
                eprintln!("Archive '{}' contains no checkpoints.", resume_target.display());
                std::process::exit(1);
            });
            let ckpt = arch.load_entry(latest).unwrap_or_else(|e| {
                eprintln!(
                    "Failed to load latest archive checkpoint '{}': {e}",
                    arch.entry_path(latest).display()
                );
                std::process::exit(1);
            });
            let params = SimParams {
                g: opts.g.unwrap_or(ckpt.g),
                softening: opts.softening.unwrap_or(ckpt.softening),
                num_threads: None,
            };
            let sim = Simulation::from_state(ckpt.particles, params, solver, ckpt.time, ckpt.step_count);
            let label = format!("resume-archive:{}", resume_target.display());
            (sim, label, opts.output.clone(), opts.append, Some(arch))
        } else {
            let ckpt_in = default_checkpoint_path(resume_target);
            let ckpt = load_checkpoint(&ckpt_in).unwrap_or_else(|e| {
                if resume_target.extension().and_then(|s| s.to_str()) == Some("nbody")
                    && !ckpt_in.exists()
                {
                    eprintln!(
                        "Cannot resume '{}': companion checkpoint '{}' not found.\n\
                         (.nbody files only store visualization data; run a simulation with this \
                         version to auto-generate the .nbody.ckpt file.)",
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

            let archive = opts.archive_dir.as_deref().map(|d| {
                CheckpointArchive::open_or_create(d).unwrap_or_else(|e| {
                    eprintln!("Failed to open archive '{}': {e}", d.display());
                    std::process::exit(1);
                })
            });

            let params = SimParams {
                g,
                softening,
                num_threads: None,
            };
            let sim =
                Simulation::from_state(ckpt.particles, params, solver, ckpt.time, ckpt.step_count);
            let label = format!("resume:{}", resume_target.display());
            (sim, label, output_path, append_mode, archive)
        }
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
        let archive = opts.archive_dir.as_deref().map(|d| {
            CheckpointArchive::open_or_create(d).unwrap_or_else(|e| {
                eprintln!("Failed to create archive '{}': {e}", d.display());
                std::process::exit(1);
            })
        });
        let sim = Simulation::new(particles, params, solver);
        (sim, opts.scene.clone(), opts.output.clone(), opts.append, archive)
    };

    let full_n = sim.particles.len();
    let viz_indices = viz_sample_indices(full_n, opts.viz_particles);
    let n_viz = viz_indices.as_ref().map_or(full_n, Vec::len);

    let d0 = sim.diagnostics();
    let start_step = sim.step_count;
    let start_time = sim.time;

    // Record initial checkpoint into adaptive archive if enabled.
    let mut archive_saved_count = 0usize;
    let mut ckpt_trigger = if let Some(arch) = archive.as_mut() {
        let init_ckpt = Checkpoint {
            particles: sim.particles.clone(),
            time: sim.time,
            step_count: sim.step_count,
            g: sim.params.g,
            softening: sim.params.softening,
        };
        let prev_len = arch.entries().len();
        arch.record(&init_ckpt, &d0, dt, "init").unwrap_or_else(|e| {
            eprintln!("Failed to record initial archive checkpoint: {e}");
            std::process::exit(1);
        });
        if arch.entries().len() > prev_len {
            archive_saved_count += 1;
        }
        Some(AdaptiveTrigger::new(
            &sim.particles,
            sim.step_count,
            d0.kinetic_energy,
            opts.ckpt_min_steps,
            opts.ckpt_max_steps,
            opts.ckpt_disp,
        ))
    } else {
        None
    };

    let expected_new_frames = (opts.steps / stride + 1) as u64;
    let mut writer = output_path.as_deref().map(|path| {
        if append_mode && path.exists() {
            let mut w = TrajectoryWriter::open_append(path, n_viz, opts.gop_size).unwrap_or_else(
                |e| {
                    eprintln!(
                        "Failed to open trajectory '{}' for appending: {e}",
                        path.display()
                    );
                    std::process::exit(1);
                },
            );
            if w.frames_written() == 0 {
                w.write_frame_subset(&d0, &sim.particles, viz_indices.as_deref())
                    .expect("failed to write initial frame");
            }
            w
        } else {
            let mut w = TrajectoryWriter::create(
                path,
                n_viz,
                expected_new_frames,
                opts.compress,
                opts.gop_size,
            )
            .unwrap_or_else(|e| {
                eprintln!("Failed to create output file '{}': {e}", path.display());
                std::process::exit(1);
            });
            w.write_frame_subset(&d0, &sim.particles, viz_indices.as_deref())
                .expect("failed to write initial frame");
            w
        }
    });

    let mut frame_trigger = opts.adaptive_frames.map(|thresh| {
        let max_gap = (stride as u64).max(32);
        AdaptiveTrigger::new(
            &sim.particles,
            sim.step_count,
            d0.kinetic_energy,
            1,
            max_gap,
            thresh,
        )
    });

    let t_total = Instant::now();
    let mut solver_elapsed = Duration::ZERO;
    let mut last_frame_step = sim.step_count;

    for _ in 1..=opts.steps {
        let t_step = Instant::now();
        sim.step(dt);
        solver_elapsed += t_step.elapsed();

        let mut cached_diag = None;

        // 1. Optional trajectory frame export (fixed stride or adaptive keyframes)
        if let Some(w) = writer.as_mut() {
            let write_now = if let Some(ft) = frame_trigger.as_ref() {
                let k = sim.particles.kinetic_energy();
                ft.should_trigger(&sim.particles, sim.step_count, k).is_some()
            } else {
                sim.step_count.is_multiple_of(stride as u64)
            };

            if write_now {
                let diag = *cached_diag.get_or_insert_with(|| sim.diagnostics());
                w.write_frame_subset(&diag, &sim.particles, viz_indices.as_deref())
                    .expect("failed to write frame");
                last_frame_step = sim.step_count;
                if let Some(ft) = frame_trigger.as_mut() {
                    ft.mark_saved(&sim.particles, sim.step_count, diag.kinetic_energy);
                }
            }
        }

        // 2. Adaptive full-precision checkpoint archive
        if let (Some(arch), Some(ct)) = (archive.as_mut(), ckpt_trigger.as_mut()) {
            let k = cached_diag
                .map(|d| d.kinetic_energy)
                .unwrap_or_else(|| sim.particles.kinetic_energy());
            if let Some(reason) = ct.should_trigger(&sim.particles, sim.step_count, k) {
                let diag = *cached_diag.get_or_insert_with(|| sim.diagnostics());
                let ckpt = Checkpoint {
                    particles: sim.particles.clone(),
                    time: sim.time,
                    step_count: sim.step_count,
                    g: sim.params.g,
                    softening: sim.params.softening,
                };
                arch.record(&ckpt, &diag, dt, reason).unwrap_or_else(|e| {
                    eprintln!("Failed to write adaptive archive checkpoint: {e}");
                    std::process::exit(1);
                });
                archive_saved_count += 1;
                ct.mark_saved(&sim.particles, sim.step_count, diag.kinetic_energy);
            }
        }
    }

    // Ensure final frame is captured when using adaptive keyframes.
    if frame_trigger.is_some()
        && last_frame_step != sim.step_count
        && let Some(w) = writer.as_mut()
    {
        let diag = sim.diagnostics();
        w.write_frame_subset(&diag, &sim.particles, viz_indices.as_deref())
            .expect("failed to write final frame");
    }

    let version_and_frames = writer.map(|w| {
        let v = w.version();
        let f = w.finish().expect("failed to finalize trajectory");
        (v, f)
    });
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

    let end_step = sim.step_count;
    let end_time = sim.time;
    let g_used = sim.params.g;
    let eps_used = sim.params.softening;
    let solver_name = sim.solver.name();

    // Always record final checkpoint into archive if enabled.
    let archive_summary = if let Some(mut arch) = archive {
        let prev_len = arch.entries().len();
        let final_ckpt = Checkpoint {
            particles: sim.particles.clone(),
            time: end_time,
            step_count: end_step,
            g: g_used,
            softening: eps_used,
        };
        arch.record(&final_ckpt, &d1, dt, "final")
            .unwrap_or_else(|e| {
                eprintln!("Failed to save final archive checkpoint: {e}");
                std::process::exit(1);
            });
        if arch.entries().len() > prev_len {
            archive_saved_count += 1;
        }
        Some((arch.dir().to_path_buf(), archive_saved_count, arch.entries().len()))
    } else {
        None
    };

    // Single sidecar checkpoint (unless --no-checkpoint or archive-only run).
    let ckpt_out = if opts.no_checkpoint {
        None
    } else if let Some(p) = opts.checkpoint.clone() {
        Some(p)
    } else if let Some(out) = output_path.as_deref() {
        Some(default_checkpoint_path(out))
    } else if archive_summary.is_none() {
        opts.resume_from.as_deref().map(default_checkpoint_path)
    } else {
        None
    };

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
        "Solver: {solver_name} | scene = {scene_label} | N = {full_n} | steps = {start_step}..{end_step} (+{}) | t = {start_time:.4}..{end_time:.4} | G = {g_used} | eps = {eps_used} | solver = {solver_secs:.3}s ({:.2} ms/step) | wall = {total_elapsed:.3}s",
        opts.steps,
        solver_secs * 1e3 / opts.steps.max(1) as f64,
    );
    println!(
        "E0 = {:.6e}, E1 = {:.6e}, |dE/E0| = {:.2e}",
        d0.total_energy, d1.total_energy, rel_de
    );
    if let (Some(path), Some((ver, f))) = (output_path.as_deref(), version_and_frames) {
        let verb = if append_mode { "Appended" } else { "Exported" };
        println!(
            "{verb} NBOD v{ver} trajectory ({f} total frames, {n_viz} particles) -> {}",
            path.display()
        );
        print_compression_summary(path, ver, n_viz, f);
    }
    if let Some((dir, added, total)) = archive_summary {
        println!(
            "Adaptive checkpoint archive: +{added} saved ({total} total) -> {}/index.csv",
            dir.display()
        );
    }
    if let Some(ckpt_path) = ckpt_out.as_deref() {
        println!(
            "Saved checkpoint (step {end_step}, t = {end_time:.4}) -> {}",
            ckpt_path.display()
        );
    }
    if let Some(npy_path) = opts.save_npy.as_deref() {
        println!("Saved NumPy state ({full_n} x 7 float64) -> {}", npy_path.display());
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

    let ref_solver = GpuDirectSolver::new(rt.clone(), GpuPrecision::Fp64);
    let _ = ref_solver.compute_forces(&particles, &params);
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
        let _ = solver.compute_forces(&particles, &params);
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
            let (method, opts) = parse_command_opts(&args, CommandMode::Run);
            dispatch_solver(&method, &opts);
        }
        "resume" => {
            let (method, opts) = parse_command_opts(&args, CommandMode::Resume);
            dispatch_solver(&method, &opts);
        }
        "replay" => {
            let (method, opts) = parse_command_opts(&args, CommandMode::Replay);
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
