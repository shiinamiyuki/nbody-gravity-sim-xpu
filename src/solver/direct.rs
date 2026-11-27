use rayon::prelude::*;

use crate::parallel::run_in_pool;
use crate::types::{ForceResult, GravitySolver, Particles, SimParams};

/// Exact O(N^2) direct pairwise gravity solver (multi-threaded CPU via Rayon).
///
/// Serves both as a high-throughput solver for small/medium N and as the exact
/// ground-truth reference for Barnes-Hut and FMM accuracy regression tests.
#[derive(Debug, Clone, Copy, Default)]
pub struct DirectSolver;

impl DirectSolver {
    pub const fn new() -> Self {
        Self
    }
}

impl GravitySolver for DirectSolver {
    fn name(&self) -> &'static str {
        "Direct (Brute-Force O(N^2))"
    }

    fn compute_forces(&self, particles: &Particles, params: &SimParams) -> ForceResult {
        let n = particles.len();
        let mut out = ForceResult::zeros(n);
        if n <= 1 {
            return out;
        }

        let px = &particles.x;
        let py = &particles.y;
        let pz = &particles.z;
        let pm = &particles.mass;
        let g = params.g;
        let eps2 = params.softening * params.softening;

        run_in_pool(params.num_threads, || {
            out.ax
                .par_iter_mut()
                .zip(out.ay.par_iter_mut())
                .zip(out.az.par_iter_mut())
                .zip(out.potential.par_iter_mut())
                .enumerate()
                .for_each(|(i, (((ax_out, ay_out), az_out), pot_out))| {
                    let xi = px[i];
                    let yi = py[i];
                    let zi = pz[i];

                    let mut ax = 0.0;
                    let mut ay = 0.0;
                    let mut az = 0.0;
                    let mut pot = 0.0;

                    // Split around `i` to avoid a branch (`if j == i`) inside the inner loop,
                    // enabling LLVM AVX2/FMA auto-vectorization even when `softening == 0`.
                    for j in 0..i {
                        let dx = px[j] - xi;
                        let dy = py[j] - yi;
                        let dz = pz[j] - zi;
                        let r2 = dx * dx + dy * dy + dz * dz + eps2;
                        let inv_r = r2.sqrt().recip();
                        let m_inv_r = pm[j] * inv_r;
                        let factor = m_inv_r * (inv_r * inv_r);
                        ax += dx * factor;
                        ay += dy * factor;
                        az += dz * factor;
                        pot -= m_inv_r;
                    }

                    for j in (i + 1)..n {
                        let dx = px[j] - xi;
                        let dy = py[j] - yi;
                        let dz = pz[j] - zi;
                        let r2 = dx * dx + dy * dy + dz * dz + eps2;
                        let inv_r = r2.sqrt().recip();
                        let m_inv_r = pm[j] * inv_r;
                        let factor = m_inv_r * (inv_r * inv_r);
                        ax += dx * factor;
                        ay += dy * factor;
                        az += dz * factor;
                        pot -= m_inv_r;
                    }

                    *ax_out = g * ax;
                    *ay_out = g * ay;
                    *az_out = g * az;
                    *pot_out = g * pot;
                });
        });

        out
    }
}
