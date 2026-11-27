use std::f64::consts::PI;

use crate::types::{Body, Particles, Vec3};

/// Fast, deterministic PRNG (SplitMix64) for reproducible initial conditions and regression tests.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Use top 53 bits for full IEEE-754 f64 significand precision, shifted away from 0.0.
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform float in `[min, max)`.
    #[inline]
    pub fn range(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.next_f64()
    }

    /// Uniform random unit vector on the sphere S^2.
    pub fn unit_sphere(&mut self) -> Vec3 {
        let z = self.range(-1.0, 1.0);
        let phi = self.range(0.0, 2.0 * PI);
        let r_xy = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r_xy * phi.cos(), r_xy * phi.sin(), z)
    }
}

/// Circular or elliptical two-body Kepler problem in the center-of-mass frame.
///
/// With `m1`, `m2`, semi-major axis `a`, eccentricity `e`, and gravitational constant `g`:
/// - Bodies start at periapsis (`r = a * (1 - e)`).
/// - Orbital period is `T = 2 * pi * sqrt(a^3 / (G * (m1 + m2)))`.
pub fn two_body_kepler(m1: f64, m2: f64, semi_major_axis: f64, eccentricity: f64, g: f64) -> Particles {
    let total_m = m1 + m2;
    let r = semi_major_axis * (1.0 - eccentricity);
    let v_rel = (g * total_m * (1.0 + eccentricity) / (semi_major_axis * (1.0 - eccentricity))).sqrt();

    let p1 = Vec3::new(-r * (m2 / total_m), 0.0, 0.0);
    let p2 = Vec3::new(r * (m1 / total_m), 0.0, 0.0);
    let v1 = Vec3::new(0.0, -v_rel * (m2 / total_m), 0.0);
    let v2 = Vec3::new(0.0, v_rel * (m1 / total_m), 0.0);

    Particles::from_bodies(&[Body::new(p1, v1, m1), Body::new(p2, v2, m2)])
}

/// Famous Chenciner-Montgomery (2000) planar figure-8 three-body choreography (`G = 1, m = 1`).
///
/// Orbital period `T ≈ 6.32591398`.
pub fn figure_eight_three_body() -> Particles {
    let x1 = 0.97000436;
    let y1 = -0.24308753;
    let vx3 = -0.93240737;
    let vy3 = -0.86473146;

    Particles::from_bodies(&[
        Body::new(
            Vec3::new(x1, y1, 0.0),
            Vec3::new(-0.5 * vx3, -0.5 * vy3, 0.0),
            1.0,
        ),
        Body::new(
            Vec3::new(-x1, -y1, 0.0),
            Vec3::new(-0.5 * vx3, -0.5 * vy3, 0.0),
            1.0,
        ),
        Body::new(Vec3::ZERO, Vec3::new(vx3, vy3, 0.0), 1.0),
    ])
}

/// Uniformly distributed particles in a cube `[-half_extent, half_extent]^3` with zero velocity.
pub fn uniform_cube(n: usize, half_extent: f64, total_mass: f64, seed: u64) -> Particles {
    let mut rng = Rng::new(seed);
    let mut p = Particles::with_capacity(n);
    let m = if n > 0 { total_mass / n as f64 } else { 0.0 };
    for _ in 0..n {
        let pos = Vec3::new(
            rng.range(-half_extent, half_extent),
            rng.range(-half_extent, half_extent),
            rng.range(-half_extent, half_extent),
        );
        p.push(Body::new(pos, Vec3::ZERO, m));
    }
    p
}

/// Self-gravitating Plummer sphere in dynamical (virial) equilibrium (Aarseth, Henon & Wielen 1974).
///
/// Density profile: `rho(r) = (3 M / (4 pi a^3)) (1 + r^2 / a^2)^(-5/2)`.
/// Here `a` is the Plummer scale radius, `total_mass` is `M`, and `g` is the gravitational constant.
/// Positions are clamped to `r <= r_max` (default `20 * a`) to avoid extreme outliers.
pub fn plummer_sphere(n: usize, total_mass: f64, scale_radius: f64, g: f64, seed: u64) -> Particles {
    let mut rng = Rng::new(seed);
    let mut p = Particles::with_capacity(n);
    if n == 0 {
        return p;
    }

    let m = total_mass / n as f64;
    let r_max = 20.0 * scale_radius;
    // Maximum CDF value corresponding to r_max so inverse sampling stays within r_max.
    let u_max = (1.0 + (scale_radius / r_max).powi(2)).powf(-1.5);

    for _ in 0..n {
        // Inverse CDF for radius: M(r)/M = (1 + (a/r)^2)^(-3/2)
        let u = rng.next_f64() * u_max;
        let r = scale_radius / (u.powf(-2.0 / 3.0) - 1.0).sqrt();
        let pos = rng.unit_sphere() * r;

        // Rejection sampling for speed ratio q = v / v_esc in [0, 1] with PDF proportional to q^2 (1 - q^2)^(7/2).
        // Peak of q^2 (1 - q^2)^(7/2) occurs at q^2 = 2/9, value ~ 0.0924 < 0.1.
        let q = loop {
            let x = rng.next_f64();
            let y = 0.1 * rng.next_f64();
            if y < x * x * (1.0 - x * x).powf(3.5) {
                break x;
            }
        };

        let v_esc = (2.0 * g * total_mass / (r * r + scale_radius * scale_radius).sqrt()).sqrt();
        let vel = rng.unit_sphere() * (q * v_esc);

        p.push(Body::new(pos, vel, m));
    }

    p.recenter_com();
    p
}

/// Two Plummer clusters separated by `separation`, approaching with impact parameter `impact`
/// and relative velocity `rel_speed` — ideal for testing adaptive multi-scale octrees.
pub fn colliding_plummer_clusters(
    n_per_cluster: usize,
    cluster_mass: f64,
    scale_radius: f64,
    separation: f64,
    impact: f64,
    rel_speed: f64,
    g: f64,
    seed: u64,
) -> Particles {
    let c1 = plummer_sphere(n_per_cluster, cluster_mass, scale_radius, g, seed);
    let c2 = plummer_sphere(
        n_per_cluster,
        cluster_mass,
        scale_radius,
        g,
        seed.wrapping_add(0x1234_5678_9abc_def0),
    );

    let mut out = Particles::with_capacity(2 * n_per_cluster);
    let offset1 = Vec3::new(-0.5 * separation, -0.5 * impact, 0.0);
    let offset2 = Vec3::new(0.5 * separation, 0.5 * impact, 0.0);
    let v1 = Vec3::new(0.5 * rel_speed, 0.0, 0.0);
    let v2 = Vec3::new(-0.5 * rel_speed, 0.0, 0.0);

    for i in 0..c1.len() {
        out.push(Body::new(c1.pos(i) + offset1, c1.vel(i) + v1, c1.mass[i]));
    }
    for i in 0..c2.len() {
        out.push(Body::new(c2.pos(i) + offset2, c2.vel(i) + v2, c2.mass[i]));
    }
    out.recenter_com();
    out
}
