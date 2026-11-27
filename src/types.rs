use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// 3D vector in double precision (`f64`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

impl Mul<Vec3> for f64 {
    type Output = Vec3;
    #[inline]
    fn mul(self, v: Vec3) -> Vec3 {
        Vec3::new(self * v.x, self * v.y, self * v.z)
    }
}

impl Div<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn div(self, s: f64) -> Self {
        let inv = 1.0 / s;
        Self::new(self.x * inv, self.y * inv, self.z * inv)
    }
}

/// Single massive body (ergonomic AoS representation for setup and inspection).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Body {
    pub pos: Vec3,
    pub vel: Vec3,
    pub mass: f64,
}

impl Body {
    pub const fn new(pos: Vec3, vel: Vec3, mass: f64) -> Self {
        Self { pos, vel, mass }
    }
}

/// Structure-of-Arrays (SoA) particle storage.
///
/// SoA enables CPU SIMD auto-vectorization in inner loops and maps cleanly
/// to coalesced memory accesses for future CUDA kernels.
#[derive(Debug, Clone, Default)]
pub struct Particles {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    pub vz: Vec<f64>,
    pub mass: Vec<f64>,
}

impl Particles {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(n: usize) -> Self {
        Self {
            x: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            z: Vec::with_capacity(n),
            vx: Vec::with_capacity(n),
            vy: Vec::with_capacity(n),
            vz: Vec::with_capacity(n),
            mass: Vec::with_capacity(n),
        }
    }

    pub fn from_bodies(bodies: &[Body]) -> Self {
        let mut p = Self::with_capacity(bodies.len());
        for &b in bodies {
            p.push(b);
        }
        p
    }

    pub fn push(&mut self, body: Body) {
        self.x.push(body.pos.x);
        self.y.push(body.pos.y);
        self.z.push(body.pos.z);
        self.vx.push(body.vel.x);
        self.vy.push(body.vel.y);
        self.vz.push(body.vel.z);
        self.mass.push(body.mass);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.mass.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.mass.is_empty()
    }

    #[inline]
    pub fn pos(&self, i: usize) -> Vec3 {
        Vec3::new(self.x[i], self.y[i], self.z[i])
    }

    #[inline]
    pub fn vel(&self, i: usize) -> Vec3 {
        Vec3::new(self.vx[i], self.vy[i], self.vz[i])
    }

    pub fn total_mass(&self) -> f64 {
        self.mass.iter().sum()
    }

    pub fn center_of_mass(&self) -> Vec3 {
        let mut com = Vec3::ZERO;
        let mut total_m = 0.0;
        for i in 0..self.len() {
            let m = self.mass[i];
            com.x += m * self.x[i];
            com.y += m * self.y[i];
            com.z += m * self.z[i];
            total_m += m;
        }
        if total_m > 0.0 {
            com / total_m
        } else {
            Vec3::ZERO
        }
    }

    /// Total kinetic energy: `K = 1/2 * sum_i m_i |v_i|^2`.
    pub fn kinetic_energy(&self) -> f64 {
        let mut k = 0.0;
        for i in 0..self.len() {
            let v2 = self.vx[i] * self.vx[i] + self.vy[i] * self.vy[i] + self.vz[i] * self.vz[i];
            k += 0.5 * self.mass[i] * v2;
        }
        k
    }

    /// Total linear momentum: `P = sum_i m_i v_i`.
    pub fn linear_momentum(&self) -> Vec3 {
        let mut p = Vec3::ZERO;
        for i in 0..self.len() {
            let m = self.mass[i];
            p.x += m * self.vx[i];
            p.y += m * self.vy[i];
            p.z += m * self.vz[i];
        }
        p
    }

    /// Total angular momentum about the origin: `L = sum_i m_i (r_i x v_i)`.
    pub fn angular_momentum(&self) -> Vec3 {
        let mut l = Vec3::ZERO;
        for i in 0..self.len() {
            l += self.pos(i).cross(self.vel(i)) * self.mass[i];
        }
        l
    }

    /// Shift positions and velocities to the center-of-mass rest frame.
    pub fn recenter_com(&mut self) {
        let total_m = self.total_mass();
        if total_m == 0.0 {
            return;
        }
        let com = self.center_of_mass();
        let v_com = self.linear_momentum() / total_m;
        for i in 0..self.len() {
            self.x[i] -= com.x;
            self.y[i] -= com.y;
            self.z[i] -= com.z;
            self.vx[i] -= v_com.x;
            self.vy[i] -= v_com.y;
            self.vz[i] -= v_com.z;
        }
    }
}

/// Physical and execution parameters shared across all gravity solvers.
#[derive(Debug, Clone, Copy)]
pub struct SimParams {
    /// Gravitational constant `G` (default: `1.0` in N-body units).
    pub g: f64,
    /// Plummer softening length `eps` (force denominator `(r^2 + eps^2)^(3/2)`).
    pub softening: f64,
    /// Optional thread count override (`None` uses all available hardware threads).
    pub num_threads: Option<usize>,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            g: 1.0,
            softening: 0.0,
            num_threads: None,
        }
    }
}

/// Output of a gravity evaluation: per-particle acceleration and gravitational potential.
///
/// Conventions:
/// - Potential: `Phi_i = -G * sum_{j != i} m_j / sqrt(|r_i - r_j|^2 + eps^2)`
/// - Acceleration: `a_i = G * sum_{j != i} m_j (r_j - r_i) / (|r_i - r_j|^2 + eps^2)^(3/2)`
#[derive(Debug, Clone)]
pub struct ForceResult {
    pub ax: Vec<f64>,
    pub ay: Vec<f64>,
    pub az: Vec<f64>,
    pub potential: Vec<f64>,
}

impl ForceResult {
    pub fn zeros(n: usize) -> Self {
        Self {
            ax: vec![0.0; n],
            ay: vec![0.0; n],
            az: vec![0.0; n],
            potential: vec![0.0; n],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.potential.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.potential.is_empty()
    }

    #[inline]
    pub fn acc(&self, i: usize) -> Vec3 {
        Vec3::new(self.ax[i], self.ay[i], self.az[i])
    }

    /// Total gravitational potential energy: `U = 1/2 * sum_i m_i Phi_i`.
    pub fn potential_energy(&self, particles: &Particles) -> f64 {
        let mut u = 0.0;
        for i in 0..particles.len() {
            u += 0.5 * particles.mass[i] * self.potential[i];
        }
        u
    }

    /// Total net force: `F_net = sum_i m_i a_i` (zero for exact momentum-conserving forces).
    pub fn net_force(&self, particles: &Particles) -> Vec3 {
        let mut f = Vec3::ZERO;
        for i in 0..particles.len() {
            let m = particles.mass[i];
            f.x += m * self.ax[i];
            f.y += m * self.ay[i];
            f.z += m * self.az[i];
        }
        f
    }
}

/// Quantitative error metrics comparing an approximate solver against an exact reference.
#[derive(Debug, Clone, Copy)]
pub struct AccuracyMetrics {
    /// Global relative L2 acceleration error: `sqrt(sum |a - a_ref|^2 / sum |a_ref|^2)`.
    pub l2_force_rel: f64,
    /// Per-particle RMS relative acceleration error: `sqrt(mean(|a_i - a_ref_i|^2 / |a_ref_i|^2))`.
    pub rms_force_rel: f64,
    /// Maximum per-particle relative acceleration error: `max_i |a_i - a_ref_i| / |a_ref_i|`.
    pub max_force_rel: f64,
    /// Global relative L2 potential error: `sqrt(sum (Phi - Phi_ref)^2 / sum Phi_ref^2)`.
    pub l2_pot_rel: f64,
    /// Maximum per-particle relative potential error: `max_i |Phi_i - Phi_ref_i| / |Phi_ref_i|`.
    pub max_pot_rel: f64,
}

impl AccuracyMetrics {
    /// Compute relative error metrics between `approx` and `reference`.
    pub fn compute(approx: &ForceResult, reference: &ForceResult) -> Self {
        assert_eq!(approx.len(), reference.len());
        let n = approx.len();
        if n == 0 {
            return Self {
                l2_force_rel: 0.0,
                rms_force_rel: 0.0,
                max_force_rel: 0.0,
                l2_pot_rel: 0.0,
                max_pot_rel: 0.0,
            };
        }

        let mut err_f2_sum = 0.0;
        let mut ref_f2_sum = 0.0;
        let mut rel_f2_sum = 0.0;
        let mut max_f_rel = 0.0_f64;

        let mut err_p2_sum = 0.0;
        let mut ref_p2_sum = 0.0;
        let mut max_p_rel = 0.0_f64;

        let mut valid_f = 0usize;

        for i in 0..n {
            let dax = approx.ax[i] - reference.ax[i];
            let day = approx.ay[i] - reference.ay[i];
            let daz = approx.az[i] - reference.az[i];
            let err2 = dax * dax + day * day + daz * daz;
            let ref2 = reference.ax[i] * reference.ax[i]
                + reference.ay[i] * reference.ay[i]
                + reference.az[i] * reference.az[i];

            err_f2_sum += err2;
            ref_f2_sum += ref2;
            if ref2 > 0.0 {
                let rel2 = err2 / ref2;
                rel_f2_sum += rel2;
                max_f_rel = max_f_rel.max(rel2.sqrt());
                valid_f += 1;
            }

            let dp = approx.potential[i] - reference.potential[i];
            let rp = reference.potential[i];
            err_p2_sum += dp * dp;
            ref_p2_sum += rp * rp;
            if rp.abs() > 0.0 {
                max_p_rel = max_p_rel.max(dp.abs() / rp.abs());
            }
        }

        Self {
            l2_force_rel: if ref_f2_sum > 0.0 {
                (err_f2_sum / ref_f2_sum).sqrt()
            } else {
                0.0
            },
            rms_force_rel: if valid_f > 0 {
                (rel_f2_sum / valid_f as f64).sqrt()
            } else {
                0.0
            },
            max_force_rel: max_f_rel,
            l2_pot_rel: if ref_p2_sum > 0.0 {
                (err_p2_sum / ref_p2_sum).sqrt()
            } else {
                0.0
            },
            max_pot_rel: max_p_rel,
        }
    }
}

/// Unified interface implemented by all gravity solvers (Direct, Barnes-Hut, FMM, future CUDA).
pub trait GravitySolver: Send + Sync {
    fn name(&self) -> &'static str;
    fn compute_forces(&self, particles: &Particles, params: &SimParams) -> ForceResult;
}
