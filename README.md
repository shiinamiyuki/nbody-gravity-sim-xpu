# Educational High-Performance N-Body Gravity Simulator

A clean, readable, high-performance 3D N-Body gravity simulator written in Rust (`rayon` multi-threaded CPU, with future `cudarc` + double-fp32 GPU support) paired with a zero-dependency WebGL2 HTML visualizer.

## Features

- **Multi-threaded CPU Gravity Solvers** (`#![forbid(unsafe_code)]`, SoA memory layout, shared DFS pre-order flat octree):
  - **Direct ($O(N^2)$)** — exact pairwise reference solver
  - **Barnes-Hut ($O(N \log N)$)** — configurable opening angle $\theta$
  - **3D Solid-Harmonics FMM ($O(N)$)** — arbitrary expansion order $p$, adaptive dual-tree traversal (DTT), branchless unpacked `M2L`, lock-free parallel disjoint-subtree execution
- **Symplectic Time Integration**: Velocity Verlet (Leapfrog) with energy & momentum diagnostics
- **Accuracy Regression Suite**: 18 tests verifying FMM kernel identities, exponential convergence in order $p$, Barnes-Hut convergence in $\theta$, Kepler/Figure-8 conservation, thread determinism, and binary export format
- **WebGL2 HTML Visualizer** ([web/index.html](web/index.html)):
  - Zero-copy `NBOD` v1/v2 binary trajectory streaming
  - GPU vertex-shader frame interpolation, additive starlight glow, velocity/radial palettes
  - Interactive orbit/pan/zoom camera, reference grid, and live $K(t)/U(t)/E(t)$ conservation chart

## Quick Start

```bash
# Run accuracy regression tests
cargo test --release

# Compare Direct, Barnes-Hut, and FMM accuracy & runtime
cargo run --release -- compare 20000 0.0

# Run a colliding disk-galaxy merger simulation and export a binary trajectory
cargo run --release -- run bh 10000 1200 0.02 collide.nbody collide 4

# Start the built-in SSH-friendly visualizer server (browse & load remote .nbody files in browser!)
cargo run --release -- serve 8080
# Then open http://localhost:8080 (with SSH port forwarding: ssh -L 8080:127.0.0.1:8080 <host>)
# Or open web/index.html directly locally and drag & drop collide.nbody
```
