use std::ops::{Add, AddAssign, Mul, Neg, Sub};

use rayon::prelude::*;

use crate::octree::{NO_CHILD, Octree};
use crate::parallel::{current_num_threads, run_in_pool};
use crate::types::{ForceResult, GravitySolver, Particles, SimParams, Vec3};

/// Lightweight double-precision complex number for 3D solid harmonics.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }
}

impl Add for Complex {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl AddAssign for Complex {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl Sub for Complex {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Neg for Complex {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl Mul for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

/// Number of stored complex coefficients for a solid-harmonic expansion of order `p`
/// (storing only `0 <= m <= n`; negative `m` is recovered via conjugate symmetry
/// `C_n^{-m} = (-1)^m conj(C_n^m)`).
#[inline]
pub const fn num_coeffs(p: usize) -> usize {
    (p + 1) * (p + 2) / 2
}

/// Flat index of `(n, m)` with `0 <= m <= n`.
#[inline]
pub const fn harmonic_idx(n: usize, m: usize) -> usize {
    n * (n + 1) / 2 + m
}

/// Retrieve coefficient `(n, m)` for any `-n <= m <= n` from half-triangular storage
/// using conjugate symmetry `C_n^{-k} = (-1)^k conj(C_n^k)`.
#[inline]
pub fn harmonic_get(data: &[Complex], n: usize, m: isize) -> Complex {
    if m >= 0 {
        data[harmonic_idx(n, m as usize)]
    } else {
        let k = (-m) as usize;
        let c = data[harmonic_idx(n, k)].conj();
        if (k & 1) != 0 { -c } else { c }
    }
}

// Precomputed reciprocals for `eval_regular` (eliminates FP divisions in P2M/L2P inner loops).
const MAX_FAST_REG_ORDER: usize = 16;

const fn build_inv_diag() -> [f64; MAX_FAST_REG_ORDER + 1] {
    let mut tbl = [0.0; MAX_FAST_REG_ORDER + 1];
    let mut m = 1;
    while m <= MAX_FAST_REG_ORDER {
        tbl[m] = 0.5 / m as f64;
        m += 1;
    }
    tbl
}

const fn build_inv_nm2() -> [f64; (MAX_FAST_REG_ORDER + 1) * (MAX_FAST_REG_ORDER + 1)] {
    let mut tbl = [0.0; (MAX_FAST_REG_ORDER + 1) * (MAX_FAST_REG_ORDER + 1)];
    let mut n = 0;
    while n <= MAX_FAST_REG_ORDER {
        let mut m = 0;
        while m < n {
            tbl[n * (MAX_FAST_REG_ORDER + 1) + m] = 1.0 / ((n * n - m * m) as f64);
            m += 1;
        }
        n += 1;
    }
    tbl
}

static INV_DIAG: [f64; MAX_FAST_REG_ORDER + 1] = build_inv_diag();
static INV_NM2: [f64; (MAX_FAST_REG_ORDER + 1) * (MAX_FAST_REG_ORDER + 1)] = build_inv_nm2();

/// Evaluate scaled regular solid harmonics `R_n^m(r)` for `0 <= m <= n <= p`.
///
/// Defined by the generating function:
/// `(1/n!) (z + (x + i y) t / 2 - (x - i y) t^{-1} / 2)^n = sum_{m=-n}^n R_n^m(r) t^m`
///
/// Equivalently, `R_n^m(r) = (r^n / (n + m)!) P_n^m(cos theta) e^{i m phi}` for `m >= 0`,
/// where `P_n^m` is the Condon-Shortley-free associated Legendre function.
///
/// This scaling eliminates all factorials and square roots from the recurrences and
/// translation operators:
/// - `R_0^0 = 1`
/// - `R_m^m = ((x + i y) / (2 m)) R_{m-1}^{m-1}`
/// - `R_{m+1}^m = z R_m^m`
/// - `(n^2 - m^2) R_n^m = (2 n - 1) z R_{n-1}^m - r^2 R_{n-2}^m`
pub fn eval_regular(r: Vec3, p: usize, out: &mut [Complex]) {
    let r2 = r.norm_sq();
    let xy = Complex::new(r.x, r.y);

    out[0] = Complex::new(1.0, 0.0);
    if p <= MAX_FAST_REG_ORDER {
        for m in 1..=p {
            let prev = out[harmonic_idx(m - 1, m - 1)];
            out[harmonic_idx(m, m)] = (prev * xy).scale(INV_DIAG[m]);
        }

        for m in 0..=p {
            if m < p {
                out[harmonic_idx(m + 1, m)] = out[harmonic_idx(m, m)].scale(r.z);
            }
            for n in (m + 2)..=p {
                let prev1 = out[harmonic_idx(n - 1, m)].scale((2 * n - 1) as f64 * r.z);
                let prev2 = out[harmonic_idx(n - 2, m)].scale(r2);
                let inv = INV_NM2[n * (MAX_FAST_REG_ORDER + 1) + m];
                out[harmonic_idx(n, m)] = (prev1 - prev2).scale(inv);
            }
        }
    } else {
        for m in 1..=p {
            let prev = out[harmonic_idx(m - 1, m - 1)];
            out[harmonic_idx(m, m)] = (prev * xy).scale(0.5 / m as f64);
        }

        for m in 0..=p {
            if m < p {
                out[harmonic_idx(m + 1, m)] = out[harmonic_idx(m, m)].scale(r.z);
            }
            for n in (m + 2)..=p {
                let prev1 = out[harmonic_idx(n - 1, m)].scale((2 * n - 1) as f64 * r.z);
                let prev2 = out[harmonic_idx(n - 2, m)].scale(r2);
                let inv = 1.0 / ((n * n - m * m) as f64);
                out[harmonic_idx(n, m)] = (prev1 - prev2).scale(inv);
            }
        }
    }
}

/// Evaluate scaled irregular solid harmonics `I_n^m(r)` for `0 <= m <= n <= p`.
///
/// Defined for `m >= 0` as `I_n^m(r) = ((n - m)! / r^{n+1}) P_n^m(cos theta) e^{i m phi}`,
/// satisfying the exact addition theorem for `|a| < |R|`:
/// `1 / |R - a| = sum_{n=0}^inf sum_{m=-n}^n R_n^m(a) conj(I_n^m(R))`.
///
/// Recurrences (factorial-free):
/// - `I_0^0 = 1 / r`
/// - `I_m^m = (2 m - 1) ((x + i y) / r^2) I_{m-1}^{m-1}`
/// - `I_{m+1}^m = (2 m + 1) (z / r^2) I_m^m`
/// - `I_n^m = ((2 n - 1) z I_{n-1}^m - ((n - 1)^2 - m^2) I_{n-2}^m) / r^2`
pub fn eval_irregular(r: Vec3, p: usize, out: &mut [Complex]) {
    let inv_r2 = 1.0 / r.norm_sq();
    let inv_r = inv_r2.sqrt();
    let xy_inv = Complex::new(r.x * inv_r2, r.y * inv_r2);

    out[0] = Complex::new(inv_r, 0.0);
    for m in 1..=p {
        let prev = out[harmonic_idx(m - 1, m - 1)];
        out[harmonic_idx(m, m)] = (prev * xy_inv).scale((2 * m - 1) as f64);
    }

    for m in 0..=p {
        if m < p {
            out[harmonic_idx(m + 1, m)] =
                out[harmonic_idx(m, m)].scale((2 * m + 1) as f64 * r.z * inv_r2);
        }
        for n in (m + 2)..=p {
            let prev1 = out[harmonic_idx(n - 1, m)].scale((2 * n - 1) as f64 * r.z);
            let prev2 = out[harmonic_idx(n - 2, m)].scale(((n - 1) * (n - 1) - m * m) as f64);
            out[harmonic_idx(n, m)] = (prev1 - prev2).scale(inv_r2);
        }
    }
}

/// P2M: Particle-to-Multipole expansion around `center`.
/// `M_n^m += sum_i m_i R_n^m(x_i - center)`.
#[allow(clippy::too_many_arguments)]
pub fn p2m_add(
    px: &[f64],
    py: &[f64],
    pz: &[f64],
    pm: &[f64],
    center: Vec3,
    p: usize,
    multipole: &mut [Complex],
    scratch_reg: &mut [Complex],
) {
    let nc = num_coeffs(p);
    for i in 0..pm.len() {
        let r = Vec3::new(px[i] - center.x, py[i] - center.y, pz[i] - center.z);
        eval_regular(r, p, scratch_reg);
        let m = pm[i];
        for k in 0..nc {
            multipole[k] += scratch_reg[k].scale(m);
        }
    }
}

/// M2M: Translate child multipole `m_child` by `d = child_center - parent_center`
/// and accumulate into `m_parent`.
///
/// Exact addition theorem (zero sign/factorial factors):
/// `M_{n,parent}^m += sum_{k=0}^n sum_l M_{k,child}^l R_{n-k}^{m-l}(d)`.
pub fn m2m_add(
    m_child: &[Complex],
    d: Vec3,
    p: usize,
    m_parent: &mut [Complex],
    scratch_reg: &mut [Complex],
) {
    eval_regular(d, p, scratch_reg);

    for n in 0..=p {
        for m in 0..=n {
            let m_i = m as isize;
            let mut sum = Complex::ZERO;
            for k in 0..=n {
                let rem = (n - k) as isize;
                let k_i = k as isize;
                let l_min = (-k_i).max(m_i - rem);
                let l_max = k_i.min(m_i + rem);
                for l in l_min..=l_max {
                    sum += harmonic_get(m_child, k, l) * harmonic_get(scratch_reg, n - k, m_i - l);
                }
            }
            m_parent[harmonic_idx(n, m)] += sum;
        }
    }
}

/// Unpack half-triangular harmonic coefficients `(0 <= m <= n <= p)` into full
/// `(-n <= m <= n)` storage of length `(p + 1)^2` where `(n, m)` is at `n*n + (m + n)`.
/// If `conjugate` is true, stores `conj(C_n^m)` directly.
#[inline]
pub(crate) fn unpack_full(half: &[Complex], p: usize, conjugate: bool, out: &mut [Complex]) {
    for n in 0..=p {
        let row_start = n * n;
        let c0 = half[harmonic_idx(n, 0)];
        out[row_start + n] = if conjugate { c0.conj() } else { c0 };
        for m in 1..=n {
            let c = half[harmonic_idx(n, m)];
            let pos = if conjugate { c.conj() } else { c };
            // C_n^{-m} = (-1)^m conj(C_n^m); conj(C_n^{-m}) = (-1)^m C_n^m.
            let neg_raw = if conjugate { c } else { c.conj() };
            let neg = if (m & 1) != 0 { -neg_raw } else { neg_raw };
            out[row_start + n + m] = pos;
            out[row_start + n - m] = neg;
        }
    }
}

/// Branchless M2L kernel using pre-unpacked full `m_src_full` (length `(p+1)^2`)
/// and scratch buffers `scratch_irr` (length `num_coeffs(2*p)`) and
/// `scratch_irr_full` (length `(2*p+1)^2`).
#[inline]
fn m2l_add_unpacked(
    m_src_full: &[Complex],
    y: Vec3,
    p: usize,
    l_tgt: &mut [Complex],
    scratch_irr: &mut [Complex],
    scratch_irr_full: &mut [Complex],
) {
    eval_irregular(y, 2 * p, scratch_irr);
    unpack_full(scratch_irr, 2 * p, true, scratch_irr_full);

    for l in 0..=p {
        let sign = if (l & 1) != 0 { -1.0 } else { 1.0 };
        for q in 0..=l {
            let mut re = 0.0;
            let mut im = 0.0;
            for n in 0..=p {
                let nl = n + l;
                let width = 2 * n + 1;
                let m_row = &m_src_full[n * n..n * n + width];
                // For m = idx - n, k = m + q sits at column (k + nl) = idx + l + q.
                let irr_start = nl * nl + l + q;
                let irr_row = &scratch_irr_full[irr_start..irr_start + width];
                for idx in 0..width {
                    let a = m_row[idx];
                    let b = irr_row[idx];
                    re += a.re * b.re - a.im * b.im;
                    im += a.re * b.im + a.im * b.re;
                }
            }
            l_tgt[harmonic_idx(l, q)] += Complex::new(re * sign, im * sign);
        }
    }
}

/// M2L: Translate source multipole `m_src` across `y = tgt_center - src_center`
/// and accumulate into target local expansion `l_tgt`.
///
/// `L_l^q += (-1)^l sum_{n=0}^p sum_{m=-n}^n M_n^m conj(I_{n+l}^{m+q}(y))`.
pub fn m2l_add(
    m_src: &[Complex],
    y: Vec3,
    p: usize,
    l_tgt: &mut [Complex],
    scratch_irr: &mut [Complex],
) {
    let mut m_full = vec![Complex::ZERO; (p + 1) * (p + 1)];
    let mut irr_full = vec![Complex::ZERO; (2 * p + 1) * (2 * p + 1)];
    unpack_full(m_src, p, false, &mut m_full);
    m2l_add_unpacked(&m_full, y, p, l_tgt, scratch_irr, &mut irr_full);
}

/// L2L: Translate parent local expansion `l_parent` by `d = child_center - parent_center`
/// and accumulate into `l_child`.
///
/// `L_{l,child}^q += sum_{n=l}^p sum_m L_{n,parent}^m R_{n-l}^{m-q}(d)`.
pub fn l2l_add(
    l_parent: &[Complex],
    d: Vec3,
    p: usize,
    l_child: &mut [Complex],
    scratch_reg: &mut [Complex],
) {
    eval_regular(d, p, scratch_reg);

    for l in 0..=p {
        for q in 0..=l {
            let q_i = q as isize;
            let mut sum = Complex::ZERO;
            for n in l..=p {
                let diff = (n - l) as isize;
                let n_i = n as isize;
                let m_min = (-n_i).max(q_i - diff);
                let m_max = n_i.min(q_i + diff);
                for m in m_min..=m_max {
                    sum += harmonic_get(l_parent, n, m) * harmonic_get(scratch_reg, n - l, m - q_i);
                }
            }
            l_child[harmonic_idx(l, q)] += sum;
        }
    }
}

/// L2P: Evaluate local expansion `local` at displacement `b = x_target - cell_center`,
/// returning `(phi, grad_phi)` where `Phi = -G * phi` and `a = +G * grad_phi`.
pub fn l2p_eval(
    local: &[Complex],
    b: Vec3,
    p: usize,
    scratch_reg: &mut [Complex],
) -> (f64, Vec3) {
    eval_regular(b, p, scratch_reg);

    // Potential: phi = sum_{n=0}^p sum_{m=-n}^n R_n^m(b) L_n^m.
    // Using conjugate symmetry: term(-m) = conj(term(+m)).
    let mut phi = 0.0;
    for n in 0..=p {
        phi += scratch_reg[harmonic_idx(n, 0)].re * local[harmonic_idx(n, 0)].re;
        for m in 1..=n {
            let prod = scratch_reg[harmonic_idx(n, m)] * local[harmonic_idx(n, m)];
            phi += 2.0 * prod.re;
        }
    }

    // Gradient using exact regular-harmonic derivative identities + conjugate symmetry:
    //   dR_n^m/dz = R_{n-1}^m
    //   dR_n^m/dx = (1/2) (R_{n-1}^{m-1} - R_{n-1}^{m+1})
    //   dR_n^m/dy = (i/2) (R_{n-1}^{m-1} + R_{n-1}^{m+1})
    // Using conjugate symmetry: term(-q) == term(+q) for real outputs gx, gy, gz.
    let mut gx = 0.0;
    let mut gy = 0.0;
    let mut gz = 0.0;
    for k in 0..p {
        // q = 0 term (lp = L_{k+1}^1, lm = -conj(L_{k+1}^1), r = R_k^0 is real)
        let r0 = scratch_reg[harmonic_idx(k, 0)].re;
        let l0 = local[harmonic_idx(k + 1, 0)].re;
        let l1 = local[harmonic_idx(k + 1, 1)];
        gz += r0 * l0;
        // lp - lm = 2 * Re(l1); lp + lm = 2i * Im(l1)
        gx += r0 * l1.re;
        gy -= r0 * l1.im;

        // q = 1..=k terms, doubled by conjugate symmetry
        for q in 1..=k {
            let r = scratch_reg[harmonic_idx(k, q)];
            let l0 = local[harmonic_idx(k + 1, q)];
            let lp = local[harmonic_idx(k + 1, q + 1)];
            let lm = local[harmonic_idx(k + 1, q - 1)];

            gz += 2.0 * (r.re * l0.re - r.im * l0.im);
            let diff_re = lp.re - lm.re;
            let diff_im = lp.im - lm.im;
            let sum_re = lp.re + lm.re;
            let sum_im = lp.im + lm.im;
            gx += r.re * diff_re - r.im * diff_im;
            gy -= r.re * sum_im + r.im * sum_re;
        }
    }

    (phi, Vec3::new(gx, gy, gz))
}

/// Multi-threaded O(N) 3D Solid-Harmonics Fast Multipole Method (FMM) gravity solver
/// with adaptive dual-tree traversal (DTT).
///
/// Convergence rate is exponential in expansion order `order`: `O(theta^(order + 1))`.
#[derive(Debug, Clone, Copy)]
pub struct FmmSolver {
    /// Multipole/local expansion order `p >= 1` (typical: `4` - `10`).
    pub order: usize,
    /// Opening parameter `theta in (0, 1)` for MAC `(r_src + r_tgt) < theta * d`.
    pub theta: f64,
    /// Maximum particles per octree leaf cell.
    pub max_leaf_size: usize,
}

impl Default for FmmSolver {
    fn default() -> Self {
        Self {
            order: 6,
            theta: 0.5,
            max_leaf_size: 64,
        }
    }
}

impl FmmSolver {
    pub fn new(order: usize, theta: f64) -> Self {
        assert!(order >= 1, "FMM expansion order must be >= 1");
        assert!(
            theta > 0.0 && theta < 1.0,
            "FMM theta must be strictly in (0, 1) for harmonic convergence"
        );
        Self {
            order,
            theta,
            ..Self::default()
        }
    }

    pub fn with_max_leaf_size(mut self, max_leaf_size: usize) -> Self {
        self.max_leaf_size = max_leaf_size.max(1);
        self
    }
}

impl GravitySolver for FmmSolver {
    fn name(&self) -> &'static str {
        "FMM (3D Solid Harmonics O(N))"
    }

    fn compute_forces(&self, particles: &Particles, params: &SimParams) -> ForceResult {
        let n = particles.len();
        let mut out = ForceResult::zeros(n);
        if n <= 1 {
            return out;
        }

        let p = self.order;
        let nc = num_coeffs(p);
        let nf = (p + 1) * (p + 1);
        let theta = self.theta;
        let g = params.g;
        let eps = params.softening;
        let eps2 = eps * eps;

        let tree = Octree::build(particles, self.max_leaf_size);
        let num_nodes = tree.nodes.len();

        let mut multipoles = vec![Complex::ZERO; num_nodes * nc];
        let mut multipoles_full = vec![Complex::ZERO; num_nodes * nf];
        let mut locals = vec![Complex::ZERO; num_nodes * nc];
        let mut tree_ax = vec![0.0; n];
        let mut tree_ay = vec![0.0; n];
        let mut tree_az = vec![0.0; n];
        let mut tree_pot = vec![0.0; n];

        run_in_pool(params.num_threads, || {
            let n_threads = current_num_threads();
            // Partition the tree into an antichain of disjoint task subtrees (~8 per thread)
            // for lock-free, 100% safe Rayon parallelism across P2M/M2M and M2L/P2P/L2L/L2P.
            let target_chunk = (n / (n_threads * 8)).max(self.max_leaf_size);
            let mut task_roots = Vec::new();
            collect_task_roots(&tree, 0, target_chunk, &mut task_roots);

            let mut is_task_root = vec![false; num_nodes];
            let mut task_id_of_node = vec![usize::MAX; num_nodes];
            for (tid, &node_idx) in task_roots.iter().enumerate() {
                is_task_root[node_idx as usize] = true;
                task_id_of_node[node_idx as usize] = tid;
            }

            // -----------------------------------------------------------------
            // Phase 1: Parallel P2M + M2M inside each disjoint task subtree
            // -----------------------------------------------------------------
            {
                let mut m_slices = split_node_slices(&mut multipoles, &tree, &task_roots, nc);
                m_slices
                    .par_iter_mut()
                    .zip(task_roots.par_iter())
                    .for_each(|(m_slice, &root_u32)| {
                        let root = root_u32 as usize;
                        let mut scratch_reg = vec![Complex::ZERO; nc];
                        upward_subtree(&tree, root, root, p, nc, m_slice, &mut scratch_reg);
                    });

                // Finish M2M sequentially on the small upper tree strictly above `task_roots`.
                let mut scratch_reg = vec![Complex::ZERO; nc];
                upward_upper(&tree, 0, &is_task_root, p, nc, &mut multipoles, &mut scratch_reg);

                // Unpack multipoles into full (-n..=n) layout once for branchless M2L inner loops.
                multipoles_full
                    .par_chunks_mut(nf)
                    .zip(multipoles.par_chunks(nc))
                    .for_each(|(dst, src)| unpack_full(src, p, false, dst));
            }

            // -----------------------------------------------------------------
            // Phase 2: Upper-tree DTT + upper-tree L2L down into `task_roots`
            // -----------------------------------------------------------------
            let mut task_sources: Vec<Vec<u32>> = vec![Vec::new(); task_roots.len()];
            {
                let mut scratch_irr = vec![Complex::ZERO; num_coeffs(2 * p)];
                let mut scratch_irr_full = vec![Complex::ZERO; (2 * p + 1) * (2 * p + 1)];
                dtt_upper(
                    &tree,
                    0,
                    0,
                    &is_task_root,
                    &task_id_of_node,
                    &multipoles_full,
                    &mut locals,
                    &mut task_sources,
                    p,
                    nc,
                    nf,
                    theta,
                    eps,
                    &mut scratch_irr,
                    &mut scratch_irr_full,
                );

                // Push local expansions from upper-tree nodes down into each task root.
                let mut scratch_reg = vec![Complex::ZERO; nc];
                downward_upper(&tree, 0, &is_task_root, p, nc, &mut locals, &mut scratch_reg);
            }

            // -----------------------------------------------------------------
            // Phase 3: Parallel DTT (M2L + P2P) + L2L + L2P per task subtree
            // -----------------------------------------------------------------
            {
                let l_slices = split_node_slices(&mut locals, &tree, &task_roots, nc);
                let ax_slices = split_particle_slices(&mut tree_ax, &tree, &task_roots);
                let ay_slices = split_particle_slices(&mut tree_ay, &tree, &task_roots);
                let az_slices = split_particle_slices(&mut tree_az, &tree, &task_roots);
                let pot_slices = split_particle_slices(&mut tree_pot, &tree, &task_roots);

                l_slices
                    .into_par_iter()
                    .zip(ax_slices.into_par_iter())
                    .zip(ay_slices.into_par_iter())
                    .zip(az_slices.into_par_iter())
                    .zip(pot_slices.into_par_iter())
                    .zip(task_roots.par_iter())
                    .zip(task_sources.par_iter())
                    .for_each(
                        |((((((l_slice, ax_s), ay_s), az_s), pot_s), &root_u32), sources)| {
                            let root = root_u32 as usize;
                            let p_base = tree.nodes[root].start;
                            let mut scratch_irr = vec![Complex::ZERO; num_coeffs(2 * p)];
                            let mut scratch_irr_full =
                                vec![Complex::ZERO; (2 * p + 1) * (2 * p + 1)];
                            let mut scratch_reg = vec![Complex::ZERO; nc];

                            // Dual-tree traversal for every source cell queued for this target subtree.
                            for &src in sources {
                                dtt_subtree(
                                    &tree,
                                    src as usize,
                                    root,
                                    root,
                                    p_base,
                                    &multipoles_full,
                                    l_slice,
                                    ax_s,
                                    ay_s,
                                    az_s,
                                    pot_s,
                                    p,
                                    nc,
                                    nf,
                                    theta,
                                    g,
                                    eps,
                                    eps2,
                                    &mut scratch_irr,
                                    &mut scratch_irr_full,
                                );
                            }

                            // Downward L2L + L2P inside this disjoint subtree.
                            downward_and_l2p_subtree(
                                &tree,
                                root,
                                root,
                                p_base,
                                p,
                                nc,
                                g,
                                l_slice,
                                ax_s,
                                ay_s,
                                az_s,
                                pot_s,
                                &mut scratch_reg,
                            );
                        },
                    );
            }
        });

        // Scatter forces back into original particle ordering.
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

/// Check the FMM Multipole Acceptance Criterion (MAC) for `(src, tgt)`.
///
/// The solid-harmonic expansion of `1 / |x_tgt - x_src|` converges with ratio `<= theta`
/// whenever `(r_src + r_tgt) < theta * |c_tgt - c_src|`.
///
/// Because Plummer softening `1 / sqrt(r^2 + eps^2)` is non-harmonic
/// (`nabla^2 (r^2 + eps^2)^(-1/2) != 0`), its difference from `1/r` decays as `O((eps/r)^2)`.
/// When `eps > 0`, we therefore scale the separation guard with expansion order `order`
/// (`(2 * order).clamp(4, 20) * eps`) so high-order far-field M2L stays accurate while close
/// pairs remain in softened P2P.
#[inline]
pub(crate) fn fmm_mac(
    tree: &Octree,
    src: usize,
    tgt: usize,
    theta: f64,
    eps: f64,
    order: usize,
) -> Option<Vec3> {
    if src == tgt {
        return None;
    }
    let ns = &tree.nodes[src];
    let nt = &tree.nodes[tgt];
    let y = nt.center - ns.center;
    let d = y.norm();
    if d == 0.0 {
        return None;
    }
    let r_sum = ns.max_radius + nt.max_radius;
    let soft_mult = (2.0 * order as f64).clamp(4.0, 20.0);
    if r_sum < theta * d && (eps == 0.0 || r_sum + soft_mult * eps < d) {
        Some(y)
    } else {
        None
    }
}

/// Collect a DFS pre-order antichain of disjoint task roots covering the entire tree.
pub(crate) fn collect_task_roots(
    tree: &Octree,
    node_idx: usize,
    target_chunk: usize,
    out: &mut Vec<u32>,
) {
    let node = &tree.nodes[node_idx];
    if node.is_leaf || node.count() <= target_chunk {
        out.push(node_idx as u32);
        return;
    }
    for &child in &node.children {
        if child != NO_CHILD {
            collect_task_roots(tree, child as usize, target_chunk, out);
        }
    }
}

/// Split a flat node-indexed buffer (each node has `stride` elements) into disjoint
/// mutable slices corresponding to each DFS pre-order subtree in `task_roots`.
fn split_node_slices<'a>(
    buf: &'a mut [Complex],
    tree: &Octree,
    task_roots: &[u32],
    stride: usize,
) -> Vec<&'a mut [Complex]> {
    let mut slices = Vec::with_capacity(task_roots.len());
    let mut rest = buf;
    let mut cursor = 0usize;

    for &root_u32 in task_roots {
        let root = root_u32 as usize;
        let end = tree.nodes[root].subtree_end;
        let skip = (root - cursor) * stride;
        let len = (end - root) * stride;
        let (_, after_skip) = rest.split_at_mut(skip);
        let (mine, remaining) = after_skip.split_at_mut(len);
        slices.push(mine);
        rest = remaining;
        cursor = end;
    }
    slices
}

/// Split a flat tree-ordered particle buffer into disjoint mutable slices corresponding
/// to each DFS pre-order subtree in `task_roots`.
fn split_particle_slices<'a>(
    buf: &'a mut [f64],
    tree: &Octree,
    task_roots: &[u32],
) -> Vec<&'a mut [f64]> {
    let mut slices = Vec::with_capacity(task_roots.len());
    let mut rest = buf;
    let mut cursor = 0usize;

    for &root_u32 in task_roots {
        let node = &tree.nodes[root_u32 as usize];
        let skip = node.start - cursor;
        let len = node.end - node.start;
        let (_, after_skip) = rest.split_at_mut(skip);
        let (mine, remaining) = after_skip.split_at_mut(len);
        slices.push(mine);
        rest = remaining;
        cursor = node.end;
    }
    slices
}

/// Upward P2M + M2M inside a single disjoint subtree rooted at `base`.
fn upward_subtree(
    tree: &Octree,
    node_idx: usize,
    base: usize,
    p: usize,
    nc: usize,
    m_slice: &mut [Complex],
    scratch_reg: &mut [Complex],
) {
    let node = &tree.nodes[node_idx];
    let local_off = (node_idx - base) * nc;

    if node.is_leaf {
        p2m_add(
            &tree.x[node.start..node.end],
            &tree.y[node.start..node.end],
            &tree.z[node.start..node.end],
            &tree.mass[node.start..node.end],
            node.center,
            p,
            &mut m_slice[local_off..local_off + nc],
            scratch_reg,
        );
        return;
    }

    for &child_u32 in &node.children {
        if child_u32 != NO_CHILD {
            let child = child_u32 as usize;
            upward_subtree(tree, child, base, p, nc, m_slice, scratch_reg);
            let child_off = (child - base) * nc;
            let d = tree.nodes[child].center - node.center;
            // `child > node_idx` in DFS pre-order, so `local_off + nc <= child_off`.
            let (left, right) = m_slice.split_at_mut(child_off);
            m2m_add(
                &right[..nc],
                d,
                p,
                &mut left[local_off..local_off + nc],
                scratch_reg,
            );
        }
    }
}

/// Finish M2M on upper-tree nodes strictly above `task_roots`.
fn upward_upper(
    tree: &Octree,
    node_idx: usize,
    is_task_root: &[bool],
    p: usize,
    nc: usize,
    multipoles: &mut [Complex],
    scratch_reg: &mut [Complex],
) {
    if is_task_root[node_idx] {
        return;
    }
    let node = &tree.nodes[node_idx];
    let parent_off = node_idx * nc;
    for &child_u32 in &node.children {
        if child_u32 != NO_CHILD {
            let child = child_u32 as usize;
            upward_upper(tree, child, is_task_root, p, nc, multipoles, scratch_reg);
            let child_off = child * nc;
            let d = tree.nodes[child].center - node.center;
            let (left, right) = multipoles.split_at_mut(child_off);
            m2m_add(
                &right[..nc],
                d,
                p,
                &mut left[parent_off..parent_off + nc],
                scratch_reg,
            );
        }
    }
}

/// Top-level sequential DTT down to `task_roots`.
#[allow(clippy::too_many_arguments)]
fn dtt_upper(
    tree: &Octree,
    src: usize,
    tgt: usize,
    is_task_root: &[bool],
    task_id_of_node: &[usize],
    multipoles_full: &[Complex],
    locals: &mut [Complex],
    task_sources: &mut [Vec<u32>],
    p: usize,
    nc: usize,
    nf: usize,
    theta: f64,
    eps: f64,
    scratch_irr: &mut [Complex],
    scratch_irr_full: &mut [Complex],
) {
    if is_task_root[tgt] {
        task_sources[task_id_of_node[tgt]].push(src as u32);
        return;
    }

    if let Some(y) = fmm_mac(tree, src, tgt, theta, eps, p) {
        m2l_add_unpacked(
            &multipoles_full[src * nf..(src + 1) * nf],
            y,
            p,
            &mut locals[tgt * nc..(tgt + 1) * nc],
            scratch_irr,
            scratch_irr_full,
        );
        return;
    }

    // `tgt` is strictly above `task_roots`, so `tgt` is guaranteed to be an internal node.
    let ns = &tree.nodes[src];
    let nt = &tree.nodes[tgt];
    let split_src = !ns.is_leaf && ns.half_size > nt.half_size;

    if split_src {
        for &child in &ns.children {
            if child != NO_CHILD {
                dtt_upper(
                    tree,
                    child as usize,
                    tgt,
                    is_task_root,
                    task_id_of_node,
                    multipoles_full,
                    locals,
                    task_sources,
                    p,
                    nc,
                    nf,
                    theta,
                    eps,
                    scratch_irr,
                    scratch_irr_full,
                );
            }
        }
    } else {
        for &child in &nt.children {
            if child != NO_CHILD {
                dtt_upper(
                    tree,
                    src,
                    child as usize,
                    is_task_root,
                    task_id_of_node,
                    multipoles_full,
                    locals,
                    task_sources,
                    p,
                    nc,
                    nf,
                    theta,
                    eps,
                    scratch_irr,
                    scratch_irr_full,
                );
            }
        }
    }
}

/// Push upper-tree local expansions down into `task_roots` before the parallel phase.
fn downward_upper(
    tree: &Octree,
    node_idx: usize,
    is_task_root: &[bool],
    p: usize,
    nc: usize,
    locals: &mut [Complex],
    scratch_reg: &mut [Complex],
) {
    if is_task_root[node_idx] {
        return;
    }
    let node = &tree.nodes[node_idx];
    let parent_off = node_idx * nc;
    for &child_u32 in &node.children {
        if child_u32 != NO_CHILD {
            let child = child_u32 as usize;
            let child_off = child * nc;
            let d = tree.nodes[child].center - node.center;
            let (left, right) = locals.split_at_mut(child_off);
            l2l_add(
                &left[parent_off..parent_off + nc],
                d,
                p,
                &mut right[..nc],
                scratch_reg,
            );
            downward_upper(tree, child, is_task_root, p, nc, locals, scratch_reg);
        }
    }
}

/// Dual-tree traversal (M2L + P2P) executed in parallel on a disjoint target subtree `base`.
#[allow(clippy::too_many_arguments)]
fn dtt_subtree(
    tree: &Octree,
    src: usize,
    tgt: usize,
    base: usize,
    p_base: usize,
    multipoles_full: &[Complex],
    l_slice: &mut [Complex],
    ax_s: &mut [f64],
    ay_s: &mut [f64],
    az_s: &mut [f64],
    pot_s: &mut [f64],
    p: usize,
    nc: usize,
    nf: usize,
    theta: f64,
    g: f64,
    eps: f64,
    eps2: f64,
    scratch_irr: &mut [Complex],
    scratch_irr_full: &mut [Complex],
) {
    if let Some(y) = fmm_mac(tree, src, tgt, theta, eps, p) {
        let tgt_off = (tgt - base) * nc;
        m2l_add_unpacked(
            &multipoles_full[src * nf..(src + 1) * nf],
            y,
            p,
            &mut l_slice[tgt_off..tgt_off + nc],
            scratch_irr,
            scratch_irr_full,
        );
        return;
    }

    let ns = &tree.nodes[src];
    let nt = &tree.nodes[tgt];

    if ns.is_leaf && nt.is_leaf {
        p2p_add(
            tree, src, tgt, p_base, g, eps2, ax_s, ay_s, az_s, pot_s,
        );
        return;
    }

    let split_src = if ns.is_leaf {
        false
    } else if nt.is_leaf {
        true
    } else {
        ns.half_size > nt.half_size
    };

    if split_src {
        for &child in &ns.children {
            if child != NO_CHILD {
                dtt_subtree(
                    tree,
                    child as usize,
                    tgt,
                    base,
                    p_base,
                    multipoles_full,
                    l_slice,
                    ax_s,
                    ay_s,
                    az_s,
                    pot_s,
                    p,
                    nc,
                    nf,
                    theta,
                    g,
                    eps,
                    eps2,
                    scratch_irr,
                    scratch_irr_full,
                );
            }
        }
    } else {
        for &child in &nt.children {
            if child != NO_CHILD {
                dtt_subtree(
                    tree,
                    src,
                    child as usize,
                    base,
                    p_base,
                    multipoles_full,
                    l_slice,
                    ax_s,
                    ay_s,
                    az_s,
                    pot_s,
                    p,
                    nc,
                    nf,
                    theta,
                    g,
                    eps,
                    eps2,
                    scratch_irr,
                    scratch_irr_full,
                );
            }
        }
    }
}

/// P2P: Direct softened particle-to-particle interaction from source leaf `src` to target leaf `tgt`.
#[allow(clippy::too_many_arguments)]
fn p2p_add(
    tree: &Octree,
    src: usize,
    tgt: usize,
    p_base: usize,
    g: f64,
    eps2: f64,
    ax_s: &mut [f64],
    ay_s: &mut [f64],
    az_s: &mut [f64],
    pot_s: &mut [f64],
) {
    let ns = &tree.nodes[src];
    let nt = &tree.nodes[tgt];
    let tx = &tree.x;
    let ty = &tree.y;
    let tz = &tree.z;
    let tm = &tree.mass;

    if src == tgt {
        for i in nt.start..nt.end {
            let xi = tx[i];
            let yi = ty[i];
            let zi = tz[i];
            let mut ax = 0.0;
            let mut ay = 0.0;
            let mut az = 0.0;
            let mut pot = 0.0;

            for j in ns.start..i {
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
            for j in (i + 1)..ns.end {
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

            let li = i - p_base;
            ax_s[li] += g * ax;
            ay_s[li] += g * ay;
            az_s[li] += g * az;
            pot_s[li] += g * pot;
        }
    } else {
        for i in nt.start..nt.end {
            let xi = tx[i];
            let yi = ty[i];
            let zi = tz[i];
            let mut ax = 0.0;
            let mut ay = 0.0;
            let mut az = 0.0;
            let mut pot = 0.0;

            for j in ns.start..ns.end {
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

            let li = i - p_base;
            ax_s[li] += g * ax;
            ay_s[li] += g * ay;
            az_s[li] += g * az;
            pot_s[li] += g * pot;
        }
    }
}

/// Compute all multipole expansions (P2M + M2M) and unpacked full `(-n..=n)` multipoles
/// for `tree` in parallel (shared by CPU and GPU FMM solvers).
#[cfg(feature = "cuda")]
pub(crate) fn build_multipoles_full(
    tree: &Octree,
    p: usize,
    max_leaf_size: usize,
    num_threads: Option<usize>,
) -> Vec<Complex> {
    let nc = num_coeffs(p);
    let nf = (p + 1) * (p + 1);
    let num_nodes = tree.nodes.len();
    let n = tree.x.len();
    let mut multipoles = vec![Complex::ZERO; num_nodes * nc];
    let mut multipoles_full = vec![Complex::ZERO; num_nodes * nf];

    run_in_pool(num_threads, || {
        let n_threads = current_num_threads();
        let target_chunk = (n / (n_threads * 8)).max(max_leaf_size);
        let mut task_roots = Vec::new();
        collect_task_roots(tree, 0, target_chunk, &mut task_roots);

        let mut is_task_root = vec![false; num_nodes];
        for &node_idx in &task_roots {
            is_task_root[node_idx as usize] = true;
        }

        let mut m_slices = split_node_slices(&mut multipoles, tree, &task_roots, nc);
        m_slices
            .par_iter_mut()
            .zip(task_roots.par_iter())
            .for_each(|(m_slice, &root_u32)| {
                let root = root_u32 as usize;
                let mut scratch_reg = vec![Complex::ZERO; nc];
                upward_subtree(tree, root, root, p, nc, m_slice, &mut scratch_reg);
            });

        let mut scratch_reg = vec![Complex::ZERO; nc];
        upward_upper(tree, 0, &is_task_root, p, nc, &mut multipoles, &mut scratch_reg);

        multipoles_full
            .par_chunks_mut(nf)
            .zip(multipoles.par_chunks(nc))
            .for_each(|(dst, src)| unpack_full(src, p, false, dst));
    });

    multipoles_full
}

/// Run downward L2L + L2P from precomputed local expansions (e.g. from GPU M2L)
/// and accumulate into tree-ordered `(tree_ax, tree_ay, tree_az, tree_pot)`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_downward_and_l2p(
    tree: &Octree,
    p: usize,
    max_leaf_size: usize,
    g: f64,
    num_threads: Option<usize>,
    locals: &mut [Complex],
    tree_ax: &mut [f64],
    tree_ay: &mut [f64],
    tree_az: &mut [f64],
    tree_pot: &mut [f64],
) {
    let nc = num_coeffs(p);
    let num_nodes = tree.nodes.len();
    let n = tree.x.len();

    run_in_pool(num_threads, || {
        let n_threads = current_num_threads();
        let target_chunk = (n / (n_threads * 8)).max(max_leaf_size);
        let mut task_roots = Vec::new();
        collect_task_roots(tree, 0, target_chunk, &mut task_roots);

        let mut is_task_root = vec![false; num_nodes];
        for &node_idx in &task_roots {
            is_task_root[node_idx as usize] = true;
        }

        let mut scratch_reg = vec![Complex::ZERO; nc];
        downward_upper(tree, 0, &is_task_root, p, nc, locals, &mut scratch_reg);

        let l_slices = split_node_slices(locals, tree, &task_roots, nc);
        let ax_slices = split_particle_slices(tree_ax, tree, &task_roots);
        let ay_slices = split_particle_slices(tree_ay, tree, &task_roots);
        let az_slices = split_particle_slices(tree_az, tree, &task_roots);
        let pot_slices = split_particle_slices(tree_pot, tree, &task_roots);

        l_slices
            .into_par_iter()
            .zip(ax_slices.into_par_iter())
            .zip(ay_slices.into_par_iter())
            .zip(az_slices.into_par_iter())
            .zip(pot_slices.into_par_iter())
            .zip(task_roots.par_iter())
            .for_each(|(((((l_slice, ax_s), ay_s), az_s), pot_s), &root_u32)| {
                let root = root_u32 as usize;
                let p_base = tree.nodes[root].start;
                let mut scratch_reg = vec![Complex::ZERO; nc];
                downward_and_l2p_subtree(
                    tree,
                    root,
                    root,
                    p_base,
                    p,
                    nc,
                    g,
                    l_slice,
                    ax_s,
                    ay_s,
                    az_s,
                    pot_s,
                    &mut scratch_reg,
                );
            });
    });
}

/// Top-down L2L and leaf L2P inside a single disjoint subtree rooted at `base`.
#[allow(clippy::too_many_arguments)]
fn downward_and_l2p_subtree(
    tree: &Octree,
    node_idx: usize,
    base: usize,
    p_base: usize,
    p: usize,
    nc: usize,
    g: f64,
    l_slice: &mut [Complex],
    ax_s: &mut [f64],
    ay_s: &mut [f64],
    az_s: &mut [f64],
    pot_s: &mut [f64],
    scratch_reg: &mut [Complex],
) {
    let node = &tree.nodes[node_idx];
    let local_off = (node_idx - base) * nc;

    if node.is_leaf {
        let local = &l_slice[local_off..local_off + nc];
        for i in node.start..node.end {
            let b = Vec3::new(
                tree.x[i] - node.center.x,
                tree.y[i] - node.center.y,
                tree.z[i] - node.center.z,
            );
            let (phi, grad) = l2p_eval(local, b, p, scratch_reg);
            let li = i - p_base;
            ax_s[li] += g * grad.x;
            ay_s[li] += g * grad.y;
            az_s[li] += g * grad.z;
            pot_s[li] -= g * phi;
        }
        return;
    }

    for &child_u32 in &node.children {
        if child_u32 != NO_CHILD {
            let child = child_u32 as usize;
            let child_off = (child - base) * nc;
            let d = tree.nodes[child].center - node.center;
            let (left, right) = l_slice.split_at_mut(child_off);
            l2l_add(
                &left[local_off..local_off + nc],
                d,
                p,
                &mut right[..nc],
                scratch_reg,
            );
            downward_and_l2p_subtree(
                tree,
                child,
                base,
                p_base,
                p,
                nc,
                g,
                l_slice,
                ax_s,
                ay_s,
                az_s,
                pot_s,
                scratch_reg,
            );
        }
    }
}
