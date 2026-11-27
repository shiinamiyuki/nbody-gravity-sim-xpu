use rayon::prelude::*;

use crate::octree::{MAX_TRAVERSAL_STACK, NO_CHILD, Octree};
use crate::parallel::run_in_pool;
use crate::types::{ForceResult, GravitySolver, Particles, SimParams};

/// Multi-threaded O(N log N) Barnes-Hut octree gravity solver.
///
/// Approximates distant cells by their total mass concentrated at the cell's center of mass
/// whenever the Multipole Acceptance Criterion (MAC) `cell_size / distance < theta` holds.
///
/// Setting `theta = 0.0` opens every internal node and reproduces exact direct summation.
#[derive(Debug, Clone, Copy)]
pub struct BarnesHutSolver {
    /// Opening angle parameter `theta >= 0.0` (typical values: `0.3` - `0.7`).
    pub theta: f64,
    /// Maximum particles per octree leaf cell.
    pub max_leaf_size: usize,
}

impl Default for BarnesHutSolver {
    fn default() -> Self {
        Self {
            theta: 0.5,
            max_leaf_size: 16,
        }
    }
}

impl BarnesHutSolver {
    pub fn new(theta: f64) -> Self {
        assert!(theta >= 0.0, "Barnes-Hut theta must be non-negative");
        Self {
            theta,
            ..Self::default()
        }
    }

    pub fn with_max_leaf_size(mut self, max_leaf_size: usize) -> Self {
        self.max_leaf_size = max_leaf_size.max(1);
        self
    }
}

impl GravitySolver for BarnesHutSolver {
    fn name(&self) -> &'static str {
        "Barnes-Hut (Octree O(N log N))"
    }

    fn compute_forces(&self, particles: &Particles, params: &SimParams) -> ForceResult {
        let n = particles.len();
        let mut out = ForceResult::zeros(n);
        if n <= 1 {
            return out;
        }

        let tree = Octree::build(particles, self.max_leaf_size);
        let nodes = &tree.nodes;
        let tx = &tree.x;
        let ty = &tree.y;
        let tz = &tree.z;
        let tm = &tree.mass;

        let theta2 = self.theta * self.theta;
        let g = params.g;
        let eps2 = params.softening * params.softening;

        // Evaluate forces in tree order for spatial cache locality across nearby particles.
        let mut tree_ax = vec![0.0; n];
        let mut tree_ay = vec![0.0; n];
        let mut tree_az = vec![0.0; n];
        let mut tree_pot = vec![0.0; n];

        run_in_pool(params.num_threads, || {
            tree_ax
                .par_iter_mut()
                .zip(tree_ay.par_iter_mut())
                .zip(tree_az.par_iter_mut())
                .zip(tree_pot.par_iter_mut())
                .enumerate()
                .for_each(|(i, (((ax_out, ay_out), az_out), pot_out))| {
                    let xi = tx[i];
                    let yi = ty[i];
                    let zi = tz[i];

                    let mut ax = 0.0;
                    let mut ay = 0.0;
                    let mut az = 0.0;
                    let mut pot = 0.0;

                    // Fixed-size iterative traversal stack bounded by `MAX_TRAVERSAL_STACK`.
                    let mut stack = [0u32; MAX_TRAVERSAL_STACK];
                    let mut sp = 1usize;

                    while sp > 0 {
                        sp -= 1;
                        let node = &nodes[stack[sp] as usize];

                        if node.is_leaf {
                            for j in node.start..node.end {
                                if j == i {
                                    continue;
                                }
                                let dx = tx[j] - xi;
                                let dy = ty[j] - yi;
                                let dz = tz[j] - zi;
                                let r2 = dx * dx + dy * dy + dz * dz + eps2;
                                let inv_r = r2.sqrt().recip();
                                let m_inv_r = tm[j] * inv_r;
                                let factor = m_inv_r * (inv_r * inv_r);
                                ax += dx * factor;
                                ay += dy * factor;
                                az += dz * factor;
                                pot -= m_inv_r;
                            }
                            continue;
                        }

                        // Never accept a node containing the target particle itself.
                        let contains_self = i >= node.start && i < node.end;
                        if !contains_self {
                            let dx = node.com.x - xi;
                            let dy = node.com.y - yi;
                            let dz = node.com.z - zi;
                            let dist2 = dx * dx + dy * dy + dz * dz;
                            let size = node.size();

                            if size * size < theta2 * dist2 {
                                let r2 = dist2 + eps2;
                                let inv_r = r2.sqrt().recip();
                                let m_inv_r = node.total_mass * inv_r;
                                let factor = m_inv_r * (inv_r * inv_r);
                                ax += dx * factor;
                                ay += dy * factor;
                                az += dz * factor;
                                pot -= m_inv_r;
                                continue;
                            }
                        }

                        for &child in &node.children {
                            if child != NO_CHILD {
                                stack[sp] = child;
                                sp += 1;
                            }
                        }
                    }

                    *ax_out = g * ax;
                    *ay_out = g * ay;
                    *az_out = g * az;
                    *pot_out = g * pot;
                });
        });

        // Scatter results back to original particle indices.
        for tree_i in 0..n {
            let orig_i = tree.perm[tree_i];
            out.ax[orig_i] = tree_ax[tree_i];
            out.ay[orig_i] = tree_ay[tree_i];
            out.az[orig_i] = tree_az[tree_i];
            out.potential[orig_i] = tree_pot[tree_i];
        }

        out
    }
}
