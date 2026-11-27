# Educational High-Performance N-Body Gravity Simulator

A clean, readable, high-performance 3D N-Body gravity simulator written in Rust (`rayon` multi-threaded CPU + `cudarc` CUDA GPU with double-fp32 emulation) paired with a zero-dependency WebGL2 HTML visualizer.

## Features

- **Multi-threaded CPU Gravity Solvers** (`#![forbid(unsafe_code)]` without `cuda` feature, SoA memory layout, shared DFS pre-order flat octree):
  - **Direct ($O(N^2)$)** — exact pairwise reference solver
  - **Barnes-Hut ($O(N \log N)$)** — configurable opening angle $\theta$
  - **3D Solid-Harmonics FMM ($O(N)$)** — arbitrary expansion order $p$, adaptive dual-tree traversal (DTT), branchless unpacked `M2L`, lock-free parallel disjoint-subtree execution
- **CUDA GPU Gravity Solvers (`--features cuda`, via `cudarc`)**:
  - **Direct ($O(N^2)$ 2D Split-K tiled shared-memory)**, **Barnes-Hut ($O(N \log N)$ stackless warp-coherent rope traversal)**, and **FMM ($O(N)$ fully GPU: top-down BFS DTT, GPU scan/CSR, P2M, M2M, M2L, L2L, P2P, fused L2P + scatter)**
  - **Automatic Double-FP32 (`df32`) Emulation**: queries `CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO`; automatically selects ~48-bit Dekker-Knuth double-fp32 emulation on consumer GPUs (e.g. RTX 5090, 1:64 FP64) and native `fp64` on datacenter GPUs (A100/H100/B200), plus explicit `fp64` / `df32` / `fp32` modes
- **Symplectic Time Integration**: Velocity Verlet (Leapfrog) with energy & momentum diagnostics
- **Custom Python/NumPy Scenes, Adaptive Checkpoints & Compressed Export**:
  - Load arbitrary initial conditions directly from NumPy `.npy` (`(N, 7)` float64/float32 `[x, y, z, vx, vy, vz, mass]`) or `.csv`
  - Auto-saved `.nbody.ckpt` for bit-exact single-trajectory `resume`, plus `--archive <dir>` for sparse physics-adaptive multi-checkpoint archiving (`index.csv` + `ckpt_*.ckpt`) and on-demand `replay` of any `[t_start, t_end]` window
  - Quantized + compressed `NBOD v3` trajectories (`--compress`: 16-bit `asinh` quantization + GOP time-scaled 2nd-order delta + BP64 bit-packing, typically 5x–12x smaller) with optional `--adaptive-frames` and `--viz-particles` subsampling — natively decoded on-demand in [web/index.html](web/index.html)
- **Accuracy Regression Suite**: CPU + CUDA regression tests verifying FMM kernel identities, exponential convergence in order $p$, Barnes-Hut convergence in $\theta$, `fp64` vs `df32` vs `fp32` accuracy hierarchy, Kepler/Figure-8 conservation, and binary export format
- **WebGL2 HTML Visualizer** ([web/index.html](web/index.html)) + built-in SSH-friendly remote `.nbody` file server (`serve`)

## Quick Start

```bash
# Run CPU accuracy regression tests
cargo test --release

# Run CPU + CUDA GPU accuracy regression tests
cargo test --release --features cuda

# Compare CPU solvers
cargo run --release -- compare 20000 0.0

# Compare CUDA GPU solvers across fp64, df32 (double-fp32), and fp32
cargo run --release --features cuda -- compare-gpu 50000 0.0

# Run large-scale CUDA benchmarks (Direct, BH, FMM up to 2M particles + phase breakdown)
cargo bench --features cuda --bench cuda_bench
# Target a single solver/size with per-phase timing breakdown (or profile under Nsight Compute `ncu`):
cargo bench --features cuda --bench cuda_bench -- --only bh-df32 --n 1000000 --profile

# Run a 100,000-particle colliding disk-galaxy merger on GPU (auto df32 on GeForce)
cargo run --release --features cuda -- run gpu-bh 100000 1200 0.02 collide_100k.nbody collide 4

# Start the built-in SSH-friendly visualizer server (browse & load remote .nbody files in browser!)
cargo run --release -- serve 8080
# Then open http://localhost:8080 (with SSH port forwarding: ssh -L 8080:127.0.0.1:8080 <host>)
```

## Custom Scenes from Python NumPy & Resuming Trajectories

Export any initial condition from Python as an `(N, 7)` array with columns `[x, y, z, vx, vy, vz, mass]`:

```python
import numpy as np

# Example: central black hole + orbiting test ring
N = 50_000
data = np.zeros((N + 1, 7), dtype=np.float64)
data[0] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0]  # central mass
r = np.random.uniform(1.0, 5.0, N)
phi = np.random.uniform(0, 2 * np.pi, N)
v = np.sqrt(10.0 / r)
data[1:, 0], data[1:, 1] = r * np.cos(phi), r * np.sin(phi)
data[1:, 3], data[1:, 4] = -v * np.sin(phi), v * np.cos(phi)
data[1:, 6] = 1e-5
np.save("my_scene.npy", data)
```

Run it in Rust (automatically saves `sim.nbody` + full-precision `sim.nbody.ckpt`), then continue the trajectory anytime:

```bash
# 1. Run from NumPy .npy (also supports .csv)
cargo run --release --features cuda -- run gpu-bh \
  --scene my_scene.npy --steps 600 --dt 0.02 --softening 0.05 --g 1.0 \
  --output sim.nbody --stride 2

# 2. Resume & append another 600 steps directly onto sim.nbody (and update sim.nbody.ckpt)
cargo run --release --features cuda -- resume gpu-bh sim.nbody --steps 600 --dt 0.02 --stride 2

# Optional: branch into a new .nbody file or export final state back to NumPy .npy
cargo run --release --features cuda -- resume gpu-bh sim.nbody --steps 600 --dt 0.02 \
  --output sim_part2.nbody --save-npy final_state.npy
```

## Large-Scale Adaptive Checkpoint Archive & Compressed Replay (`NBOD v3`)

For 500k–5M+ particle simulations, avoid writing multi-GB raw trajectories during integration. Save sparse physics-adaptive full-precision checkpoints (`--archive`), then replay any time window on demand into a compact quantized + compressed `NBOD v3` file (natively played with on-demand GOP decoding and time-paced playback in `web/index.html`):

```bash
# 1. Run with adaptive checkpoint archive (saves ckpt_*.ckpt + index.csv only at key dynamical states)
cargo run --release --features cuda -- run gpu-bh \
  --scene my_scene.npy --steps 2000 --dt 0.02 --softening 0.05 \
  --archive run_1m --ckpt-min-steps 20 --ckpt-max-steps 200 --ckpt-disp 0.15

# 2. Resume the archive anytime for more steps
cargo run --release --features cuda -- resume gpu-bh run_1m --steps 1000 --dt 0.02

# 3. Replay an interesting window [t=6..14] and export compressed NBOD v3 (with optional subsampling & adaptive frames)
cargo run --release --features cuda -- replay gpu-bh run_1m \
  --t-start 6.0 --t-end 14.0 --stride 1 --viz-particles 200000 \
  --output collision_zoom.nbody

# Direct compressed export during `run` also works via --compress (plus optional --adaptive-frames):
cargo run --release --features cuda -- run gpu-bh \
  --scene collide --n 100000 --steps 1200 --dt 0.02 --stride 2 --compress -o collide_v3.nbody
```
