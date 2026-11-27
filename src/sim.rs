use rayon::prelude::*;

use crate::parallel::run_in_pool;
use crate::types::{ForceResult, GravitySolver, Particles, SimParams, Vec3};

const PARALLEL_STEP_THRESHOLD: usize = 16_384;

/// Conservation diagnostics recorded at a simulation instant.
#[derive(Debug, Clone, Copy)]
pub struct SimDiagnostics {
    pub time: f64,
    pub kinetic_energy: f64,
    pub potential_energy: f64,
    pub total_energy: f64,
    pub linear_momentum: Vec3,
    pub angular_momentum: Vec3,
}

/// Symplectic Leapfrog / Velocity-Verlet (Kick-Drift-Kick) N-body simulation driver.
///
/// Each step performs:
/// 1. Half-kick: `v(t + dt/2) = v(t) + (dt / 2) * a(t)`
/// 2. Full-drift: `x(t + dt) = x(t) + dt * v(t + dt/2)`
/// 3. Force evaluation: `a(t + dt) = F(x(t + dt))`
/// 4. Half-kick: `v(t + dt) = v(t + dt/2) + (dt / 2) * a(t + dt)`
///
/// Only one force evaluation per timestep is required by reusing `a(t)` across steps.
pub struct Simulation<S: GravitySolver> {
    pub particles: Particles,
    pub forces: ForceResult,
    pub params: SimParams,
    pub solver: S,
    pub time: f64,
    pub step_count: u64,
}

impl<S: GravitySolver> Simulation<S> {
    pub fn new(particles: Particles, params: SimParams, solver: S) -> Self {
        Self::from_state(particles, params, solver, 0.0, 0)
    }

    /// Construct a simulation starting from an existing state at `time` and `step_count`.
    pub fn from_state(
        particles: Particles,
        params: SimParams,
        solver: S,
        time: f64,
        step_count: u64,
    ) -> Self {
        let forces = solver.compute_forces(&particles, &params);
        Self {
            particles,
            forces,
            params,
            solver,
            time,
            step_count,
        }
    }

    /// Advance the simulation by one Velocity-Verlet timestep `dt`.
    pub fn step(&mut self, dt: f64) {
        let half_dt = 0.5 * dt;
        let n = self.particles.len();

        // 1. Half-kick + 2. Full-drift
        if n >= PARALLEL_STEP_THRESHOLD {
            run_in_pool(self.params.num_threads, || {
                let p = &mut self.particles;
                let f = &self.forces;
                p.x.par_iter_mut()
                    .zip(p.y.par_iter_mut())
                    .zip(p.z.par_iter_mut())
                    .zip(p.vx.par_iter_mut())
                    .zip(p.vy.par_iter_mut())
                    .zip(p.vz.par_iter_mut())
                    .zip(f.ax.par_iter())
                    .zip(f.ay.par_iter())
                    .zip(f.az.par_iter())
                    .for_each(|((((((((x, y), z), vx), vy), vz), &ax), &ay), &az)| {
                        let vx_half = *vx + half_dt * ax;
                        let vy_half = *vy + half_dt * ay;
                        let vz_half = *vz + half_dt * az;
                        *x += dt * vx_half;
                        *y += dt * vy_half;
                        *z += dt * vz_half;
                        *vx = vx_half;
                        *vy = vy_half;
                        *vz = vz_half;
                    });
            });
        } else {
            for i in 0..n {
                let vx_half = self.particles.vx[i] + half_dt * self.forces.ax[i];
                let vy_half = self.particles.vy[i] + half_dt * self.forces.ay[i];
                let vz_half = self.particles.vz[i] + half_dt * self.forces.az[i];

                self.particles.x[i] += dt * vx_half;
                self.particles.y[i] += dt * vy_half;
                self.particles.z[i] += dt * vz_half;

                self.particles.vx[i] = vx_half;
                self.particles.vy[i] = vy_half;
                self.particles.vz[i] = vz_half;
            }
        }

        // 3. Recompute forces at new positions
        self.forces = self.solver.compute_forces(&self.particles, &self.params);

        // 4. Second half-kick
        if n >= PARALLEL_STEP_THRESHOLD {
            run_in_pool(self.params.num_threads, || {
                let p = &mut self.particles;
                let f = &self.forces;
                p.vx.par_iter_mut()
                    .zip(p.vy.par_iter_mut())
                    .zip(p.vz.par_iter_mut())
                    .zip(f.ax.par_iter())
                    .zip(f.ay.par_iter())
                    .zip(f.az.par_iter())
                    .for_each(|(((((vx, vy), vz), &ax), &ay), &az)| {
                        *vx += half_dt * ax;
                        *vy += half_dt * ay;
                        *vz += half_dt * az;
                    });
            });
        } else {
            for i in 0..n {
                self.particles.vx[i] += half_dt * self.forces.ax[i];
                self.particles.vy[i] += half_dt * self.forces.ay[i];
                self.particles.vz[i] += half_dt * self.forces.az[i];
            }
        }

        self.time += dt;
        self.step_count += 1;
    }

    /// Advance by `steps` uniform timesteps of size `dt`.
    pub fn advance(&mut self, steps: usize, dt: f64) {
        for _ in 0..steps {
            self.step(dt);
        }
    }

    /// Compute instantaneous energy and momentum diagnostics.
    pub fn diagnostics(&self) -> SimDiagnostics {
        let k = self.particles.kinetic_energy();
        let u = self.forces.potential_energy(&self.particles);
        SimDiagnostics {
            time: self.time,
            kinetic_energy: k,
            potential_energy: u,
            total_energy: k + u,
            linear_momentum: self.particles.linear_momentum(),
            angular_momentum: self.particles.angular_momentum(),
        }
    }
}
