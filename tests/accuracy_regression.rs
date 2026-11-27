use std::f64::consts::PI;

use nbody_gravity_sim::ic::{self, Rng};
use nbody_gravity_sim::solver::fmm::{
    Complex, l2l_add, l2p_eval, m2l_add, m2m_add, num_coeffs, p2m_add,
};
use nbody_gravity_sim::{
    AccuracyMetrics, BarnesHutSolver, Body, DirectSolver, FmmSolver, GravitySolver, Particles,
    SimParams, Simulation, Vec3,
};

// ============================================================================
// 1. FMM Mathematical Kernel Unit / Identity Regression Tests
// ============================================================================

#[test]
fn fmm_kernels_p2m_m2l_l2p_exponential_convergence() {
    let mut rng = Rng::new(101);
    let src_center = Vec3::new(-2.0, -1.0, 0.5);
    let tgt_center = Vec3::new(2.5, 1.8, -1.2);
    let cell_radius = 0.6;

    let n_src = 25;
    let n_tgt = 15;

    let mut sx = Vec::with_capacity(n_src);
    let mut sy = Vec::with_capacity(n_src);
    let mut sz = Vec::with_capacity(n_src);
    let mut sm = Vec::with_capacity(n_src);
    for _ in 0..n_src {
        let p = src_center + rng.unit_sphere() * (cell_radius * rng.next_f64());
        sx.push(p.x);
        sy.push(p.y);
        sz.push(p.z);
        sm.push(rng.range(0.5, 2.0));
    }

    let mut targets = Vec::with_capacity(n_tgt);
    for _ in 0..n_tgt {
        targets.push(tgt_center + rng.unit_sphere() * (cell_radius * rng.next_f64()));
    }

    // Exact direct potential phi = sum m_j / r and gradient grad_phi = sum m_j (x_j - x_t) / r^3.
    let mut exact_phi = vec![0.0; n_tgt];
    let mut exact_grad = vec![Vec3::ZERO; n_tgt];
    for (ti, &t) in targets.iter().enumerate() {
        for si in 0..n_src {
            let d = Vec3::new(sx[si] - t.x, sy[si] - t.y, sz[si] - t.z);
            let r = d.norm();
            exact_phi[ti] += sm[si] / r;
            exact_grad[ti] += d * (sm[si] / (r * r * r));
        }
    }

    let mut prev_pot_err = f64::INFINITY;
    let mut prev_grad_err = f64::INFINITY;

    for &p in &[2usize, 4, 6, 8, 10, 12] {
        let nc = num_coeffs(p);
        let mut mult = vec![Complex::ZERO; nc];
        let mut local = vec![Complex::ZERO; nc];
        let mut reg = vec![Complex::ZERO; nc];
        let mut irr = vec![Complex::ZERO; num_coeffs(2 * p)];

        p2m_add(&sx, &sy, &sz, &sm, src_center, p, &mut mult, &mut reg);
        m2l_add(&mult, tgt_center - src_center, p, &mut local, &mut irr);

        let mut max_pot_err = 0.0_f64;
        let mut max_grad_err = 0.0_f64;
        for (ti, &t) in targets.iter().enumerate() {
            let (phi, grad) = l2p_eval(&local, t - tgt_center, p, &mut reg);
            let pot_rel = (phi - exact_phi[ti]).abs() / exact_phi[ti].abs();
            let grad_rel = (grad - exact_grad[ti]).norm() / exact_grad[ti].norm();
            max_pot_err = max_pot_err.max(pot_rel);
            max_grad_err = max_grad_err.max(grad_rel);
        }

        assert!(
            max_pot_err < prev_pot_err,
            "P2M-M2L-L2P potential error did not decrease at p={p}: {max_pot_err:e} >= {prev_pot_err:e}"
        );
        assert!(
            max_grad_err < prev_grad_err,
            "P2M-M2L-L2P gradient error did not decrease at p={p}: {max_grad_err:e} >= {prev_grad_err:e}"
        );
        prev_pot_err = max_pot_err;
        prev_grad_err = max_grad_err;
    }

    assert!(
        prev_pot_err < 1e-12,
        "Expected p=12 potential relative error < 1e-12, got {prev_pot_err:e}"
    );
    assert!(
        prev_grad_err < 5e-11,
        "Expected p=12 gradient relative error < 5e-11, got {prev_grad_err:e}"
    );
}

#[test]
fn fmm_kernel_m2m_exact_addition_theorem() {
    let mut rng = Rng::new(202);
    let child_center = Vec3::new(0.4, -0.3, 0.25);
    let parent_center = Vec3::new(-0.1, 0.2, -0.15);
    let p = 8;
    let nc = num_coeffs(p);

    let n = 20;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    let mut m = Vec::with_capacity(n);
    for _ in 0..n {
        let pos = child_center + rng.unit_sphere() * 0.5;
        x.push(pos.x);
        y.push(pos.y);
        z.push(pos.z);
        m.push(rng.range(0.1, 3.0));
    }

    let mut reg = vec![Complex::ZERO; nc];
    let mut direct_parent = vec![Complex::ZERO; nc];
    p2m_add(&x, &y, &z, &m, parent_center, p, &mut direct_parent, &mut reg);

    let mut child_m = vec![Complex::ZERO; nc];
    p2m_add(&x, &y, &z, &m, child_center, p, &mut child_m, &mut reg);
    let mut translated_parent = vec![Complex::ZERO; nc];
    m2m_add(
        &child_m,
        child_center - parent_center,
        p,
        &mut translated_parent,
        &mut reg,
    );

    for k in 0..nc {
        let diff = (direct_parent[k].re - translated_parent[k].re)
            .hypot(direct_parent[k].im - translated_parent[k].im);
        let scale = direct_parent[k].re.hypot(direct_parent[k].im).max(1.0);
        assert!(
            diff / scale < 1e-13,
            "M2M mismatch at coeff {k}: diff={diff:e}, scale={scale:e}"
        );
    }
}

#[test]
fn fmm_kernel_l2l_exact_translation() {
    let mut rng = Rng::new(303);
    let src_center = Vec3::new(-4.0, 2.0, -1.5);
    let parent_center = Vec3::new(2.0, -1.5, 1.0);
    let child_center = parent_center + Vec3::new(0.25, -0.2, 0.15);
    let p = 12;
    let nc = num_coeffs(p);

    let mut mult = vec![Complex::ZERO; nc];
    let mut reg = vec![Complex::ZERO; nc];
    let mut irr = vec![Complex::ZERO; num_coeffs(2 * p)];

    let mut sx = Vec::new();
    let mut sy = Vec::new();
    let mut sz = Vec::new();
    let mut sm = Vec::new();
    for _ in 0..10 {
        let pos = src_center + rng.unit_sphere() * 0.4;
        sx.push(pos.x);
        sy.push(pos.y);
        sz.push(pos.z);
        sm.push(rng.range(0.5, 1.5));
    }
    p2m_add(&sx, &sy, &sz, &sm, src_center, p, &mut mult, &mut reg);

    // Path A: M2L directly to child_center.
    let mut l_direct_child = vec![Complex::ZERO; nc];
    m2l_add(&mult, child_center - src_center, p, &mut l_direct_child, &mut irr);

    // Path B: M2L to parent_center, then L2L to child_center.
    let mut l_parent = vec![Complex::ZERO; nc];
    m2l_add(&mult, parent_center - src_center, p, &mut l_parent, &mut irr);
    let mut l_via_l2l = vec![Complex::ZERO; nc];
    l2l_add(
        &l_parent,
        child_center - parent_center,
        p,
        &mut l_via_l2l,
        &mut reg,
    );

    let eval_pt = child_center + Vec3::new(-0.1, 0.12, 0.08);
    let (phi_a, grad_a) = l2p_eval(&l_direct_child, eval_pt - child_center, p, &mut reg);
    let (phi_b, grad_b) = l2p_eval(&l_via_l2l, eval_pt - child_center, p, &mut reg);

    assert!(
        (phi_a - phi_b).abs() / phi_a.abs() < 1e-11,
        "L2L potential mismatch: {phi_a:e} vs {phi_b:e}"
    );
    assert!(
        (grad_a - grad_b).norm() / grad_a.norm() < 1e-10,
        "L2L gradient mismatch: {grad_a:?} vs {grad_b:?}"
    );
}

// ============================================================================
// 2. Direct Solver Exactness, Symmetry & Determinism Tests
// ============================================================================

#[test]
fn direct_two_body_analytical_exact() {
    let m1 = 2.5;
    let m2 = 4.0;
    let r = 3.0;
    let g = 1.7;
    let particles = Particles::from_bodies(&[
        Body::new(Vec3::new(0.0, 0.0, 0.0), Vec3::ZERO, m1),
        Body::new(Vec3::new(r, 0.0, 0.0), Vec3::ZERO, m2),
    ]);

    for &eps in &[0.0, 0.25] {
        let params = SimParams {
            g,
            softening: eps,
            num_threads: Some(2),
        };
        let res = DirectSolver::new().compute_forces(&particles, &params);
        let denom = (r * r + eps * eps).sqrt();
        let expected_a1x = g * m2 * r / (denom * denom * denom);
        let expected_a2x = -g * m1 * r / (denom * denom * denom);
        let expected_phi1 = -g * m2 / denom;
        let expected_phi2 = -g * m1 / denom;

        assert!((res.ax[0] - expected_a1x).abs() < 1e-14);
        assert!((res.ax[1] - expected_a2x).abs() < 1e-14);
        assert!(res.ay[0].abs() < 1e-15 && res.az[0].abs() < 1e-15);
        assert!((res.potential[0] - expected_phi1).abs() < 1e-14);
        assert!((res.potential[1] - expected_phi2).abs() < 1e-14);
    }
}

#[test]
fn direct_newton_third_law_and_thread_determinism() {
    let particles = ic::plummer_sphere(512, 1.0, 1.0, 1.0, 7);
    let single = DirectSolver::new().compute_forces(
        &particles,
        &SimParams {
            g: 1.0,
            softening: 0.02,
            num_threads: Some(1),
        },
    );
    let multi = DirectSolver::new().compute_forces(
        &particles,
        &SimParams {
            g: 1.0,
            softening: 0.02,
            num_threads: None,
        },
    );

    let net_f = multi.net_force(&particles).norm();
    assert!(net_f < 1e-13, "Newton's 3rd law violated: |F_net| = {net_f:e}");

    let metrics = AccuracyMetrics::compute(&multi, &single);
    assert!(
        metrics.max_force_rel < 1e-14 && metrics.max_pot_rel < 1e-14,
        "Direct 1-thread vs multi-thread mismatch: {metrics:?}"
    );
}

// ============================================================================
// 3. Barnes-Hut Accuracy Regression Tests
// ============================================================================

#[test]
fn barnes_hut_theta_zero_matches_direct_exact() {
    let particles = ic::plummer_sphere(400, 1.0, 1.0, 1.0, 11);
    let params = SimParams {
        g: 1.0,
        softening: 0.05,
        num_threads: None,
    };

    let direct = DirectSolver::new().compute_forces(&particles, &params);
    let bh0 = BarnesHutSolver::new(0.0).compute_forces(&particles, &params);
    let m = AccuracyMetrics::compute(&bh0, &direct);

    assert!(
        m.max_force_rel < 1e-12 && m.max_pot_rel < 1e-12,
        "Barnes-Hut theta=0 must match Direct exactly, got {m:?}"
    );
}

#[test]
fn barnes_hut_theta_monotonic_convergence_plummer() {
    let particles = ic::plummer_sphere(1000, 1.0, 1.0, 1.0, 42);
    let params = SimParams {
        g: 1.0,
        softening: 0.05,
        num_threads: None,
    };
    let direct = DirectSolver::new().compute_forces(&particles, &params);

    let thetas = [0.9, 0.7, 0.5, 0.3, 0.1];
    let mut prev_l2_f = f64::INFINITY;
    let mut prev_l2_p = f64::INFINITY;

    for &theta in &thetas {
        let bh = BarnesHutSolver::new(theta).compute_forces(&particles, &params);
        let m = AccuracyMetrics::compute(&bh, &direct);
        assert!(
            m.l2_force_rel < prev_l2_f,
            "BH L2 force error did not decrease at theta={theta}: {:e} >= {:e}",
            m.l2_force_rel,
            prev_l2_f
        );
        assert!(
            m.l2_pot_rel < prev_l2_p,
            "BH L2 potential error did not decrease at theta={theta}: {:e} >= {:e}",
            m.l2_pot_rel,
            prev_l2_p
        );
        prev_l2_f = m.l2_force_rel;
        prev_l2_p = m.l2_pot_rel;

        if (theta - 0.5).abs() < 1e-9 {
            assert!(
                m.l2_force_rel < 1.5e-2 && m.l2_pot_rel < 3e-3,
                "BH theta=0.5 regression threshold exceeded: {m:?}"
            );
        }
        if (theta - 0.1).abs() < 1e-9 {
            assert!(
                m.l2_force_rel < 5e-4 && m.l2_pot_rel < 1e-4,
                "BH theta=0.1 regression threshold exceeded: {m:?}"
            );
        }
    }
}

#[test]
fn barnes_hut_colliding_clusters_and_determinism() {
    let particles = ic::colliding_plummer_clusters(500, 1.0, 0.5, 10.0, 1.0, 0.5, 1.0, 99);
    let params_1 = SimParams {
        g: 1.0,
        softening: 0.03,
        num_threads: Some(1),
    };
    let params_n = SimParams {
        g: 1.0,
        softening: 0.03,
        num_threads: None,
    };

    let direct = DirectSolver::new().compute_forces(&particles, &params_n);
    let bh_1 = BarnesHutSolver::new(0.4).compute_forces(&particles, &params_1);
    let bh_n = BarnesHutSolver::new(0.4).compute_forces(&particles, &params_n);

    let det = AccuracyMetrics::compute(&bh_n, &bh_1);
    assert!(
        det.max_force_rel < 1e-14 && det.max_pot_rel < 1e-14,
        "BH single vs multi-thread mismatch: {det:?}"
    );

    let acc = AccuracyMetrics::compute(&bh_n, &direct);
    assert!(
        acc.l2_force_rel < 1e-2 && acc.l2_pot_rel < 2e-3,
        "BH colliding clusters accuracy regression: {acc:?}"
    );
}

// ============================================================================
// 4. FMM Accuracy Regression Tests
// ============================================================================

#[test]
fn fmm_exponential_order_convergence_plummer() {
    let particles = ic::plummer_sphere(1000, 1.0, 1.0, 1.0, 42);
    let params = SimParams {
        g: 1.0,
        softening: 0.0,
        num_threads: None,
    };
    let direct = DirectSolver::new().compute_forces(&particles, &params);

    let orders_and_bounds = [
        (2usize, 5e-2, 2e-2),
        (4, 5e-3, 1e-3),
        (6, 5e-4, 1e-4),
        (8, 5e-5, 1e-5),
        (10, 5e-6, 1e-6),
    ];

    let mut prev_f = f64::INFINITY;
    let mut prev_p = f64::INFINITY;

    for &(order, max_l2_f, max_l2_p) in &orders_and_bounds {
        let fmm = FmmSolver::new(order, 0.5).compute_forces(&particles, &params);
        let m = AccuracyMetrics::compute(&fmm, &direct);

        assert!(
            m.l2_force_rel < prev_f && m.l2_pot_rel < prev_p,
            "FMM error failed to decrease monotonically at order={order}: {m:?}"
        );
        assert!(
            m.l2_force_rel < max_l2_f && m.l2_pot_rel < max_l2_p,
            "FMM order={order} regression bound exceeded: {m:?} (bounds: f<{max_l2_f:e}, p<{max_l2_p:e})"
        );
        prev_f = m.l2_force_rel;
        prev_p = m.l2_pot_rel;
    }
}

#[test]
fn fmm_theta_monotonic_convergence_uniform_cube() {
    let particles = ic::uniform_cube(1000, 1.0, 1.0, 123);
    let params = SimParams {
        g: 1.0,
        softening: 0.0,
        num_threads: None,
    };
    let direct = DirectSolver::new().compute_forces(&particles, &params);

    let mut prev_f = f64::INFINITY;
    let mut prev_p = f64::INFINITY;

    for &theta in &[0.75, 0.55, 0.35] {
        let fmm = FmmSolver::new(6, theta).compute_forces(&particles, &params);
        let m = AccuracyMetrics::compute(&fmm, &direct);
        assert!(
            m.l2_force_rel < prev_f && m.l2_pot_rel < prev_p,
            "FMM theta={theta} error failed to decrease monotonically: {m:?}"
        );
        prev_f = m.l2_force_rel;
        prev_p = m.l2_pot_rel;
    }

    assert!(
        prev_f < 1e-6 && prev_p < 1e-7,
        "FMM p=6, theta=0.35 uniform cube accuracy regression: f={prev_f:e}, p={prev_p:e}"
    );
}

#[test]
fn fmm_colliding_clusters_adaptive_multiscale() {
    let particles = ic::colliding_plummer_clusters(500, 1.0, 0.4, 12.0, 1.5, 0.4, 1.0, 77);
    let params = SimParams {
        g: 1.0,
        softening: 0.0,
        num_threads: None,
    };

    let direct = DirectSolver::new().compute_forces(&particles, &params);
    let fmm = FmmSolver::new(8, 0.5).compute_forces(&particles, &params);
    let m = AccuracyMetrics::compute(&fmm, &direct);

    assert!(
        m.l2_force_rel < 2e-5 && m.l2_pot_rel < 2e-6,
        "FMM adaptive multi-scale accuracy regression: {m:?}"
    );
}

#[test]
fn fmm_softened_plummer_beats_barnes_hut() {
    let particles = ic::plummer_sphere(1000, 1.0, 1.0, 1.0, 55);
    let params = SimParams {
        g: 1.0,
        softening: 0.05,
        num_threads: None,
    };

    let direct = DirectSolver::new().compute_forces(&particles, &params);
    let bh = BarnesHutSolver::new(0.5).compute_forces(&particles, &params);
    let fmm = FmmSolver::new(6, 0.5).compute_forces(&particles, &params);

    let m_bh = AccuracyMetrics::compute(&bh, &direct);
    let m_fmm = AccuracyMetrics::compute(&fmm, &direct);

    assert!(
        m_fmm.l2_force_rel < 2e-3 && m_fmm.l2_pot_rel < 1e-3,
        "Softened FMM accuracy regression: {m_fmm:?}"
    );
    assert!(
        m_fmm.l2_force_rel < m_bh.l2_force_rel * 0.5,
        "Expected FMM ({:e}) to be substantially more accurate than BH ({:e})",
        m_fmm.l2_force_rel,
        m_bh.l2_force_rel
    );
}

#[test]
fn fmm_leaf_size_invariance_and_thread_determinism() {
    let particles = ic::plummer_sphere(800, 1.0, 1.0, 1.0, 314);
    let params_1 = SimParams {
        g: 1.0,
        softening: 0.0,
        num_threads: Some(1),
    };
    let params_n = SimParams {
        g: 1.0,
        softening: 0.0,
        num_threads: None,
    };

    let direct = DirectSolver::new().compute_forces(&particles, &params_n);

    for &leaf in &[8usize, 32, 96] {
        let solver = FmmSolver::new(6, 0.5).with_max_leaf_size(leaf);
        let r1 = solver.compute_forces(&particles, &params_1);
        let rn = solver.compute_forces(&particles, &params_n);

        let det = AccuracyMetrics::compute(&rn, &r1);
        assert!(
            det.max_force_rel < 1e-13 && det.max_pot_rel < 1e-13,
            "FMM leaf={leaf} 1-thread vs multi-thread mismatch: {det:?}"
        );

        let acc = AccuracyMetrics::compute(&rn, &direct);
        assert!(
            acc.l2_force_rel < 5e-4 && acc.l2_pot_rel < 1e-4,
            "FMM leaf={leaf} accuracy regression: {acc:?}"
        );
    }
}

// ============================================================================
// 5. Edge Case Regression Tests
// ============================================================================

#[test]
fn all_solvers_handle_small_and_coincident_particles() {
    let params_soft = SimParams {
        g: 1.0,
        softening: 0.1,
        num_threads: None,
    };

    let direct = DirectSolver::new();
    let bh = BarnesHutSolver::new(0.5);
    let fmm = FmmSolver::new(6, 0.5);

    // N = 0, 1, 2
    for n in [0usize, 1, 2] {
        let p = ic::uniform_cube(n, 1.0, 1.0, 5);
        let r_d = direct.compute_forces(&p, &params_soft);
        let r_b = bh.compute_forces(&p, &params_soft);
        let r_f = fmm.compute_forces(&p, &params_soft);
        let m_b = AccuracyMetrics::compute(&r_b, &r_d);
        let m_f = AccuracyMetrics::compute(&r_f, &r_d);
        assert!(m_b.max_force_rel < 1e-13 && m_f.max_force_rel < 1e-13);
    }

    // Coincident particles (tests max_depth guard in octree & softened P2P)
    let mut coincident = Particles::new();
    for _ in 0..40 {
        coincident.push(Body::new(Vec3::new(1.0, -2.0, 3.0), Vec3::ZERO, 1.0));
    }
    coincident.push(Body::new(Vec3::new(-4.0, 5.0, -6.0), Vec3::ZERO, 2.0));

    let r_d = direct.compute_forces(&coincident, &params_soft);
    let r_b = bh.compute_forces(&coincident, &params_soft);
    let r_f = fmm.compute_forces(&coincident, &params_soft);

    for i in 0..coincident.len() {
        assert!(r_d.ax[i].is_finite() && r_b.ax[i].is_finite() && r_f.ax[i].is_finite());
        assert!(r_d.potential[i].is_finite() && r_b.potential[i].is_finite() && r_f.potential[i].is_finite());
    }
    let m_b = AccuracyMetrics::compute(&r_b, &r_d);
    let m_f = AccuracyMetrics::compute(&r_f, &r_d);
    let r_f8 = FmmSolver::new(8, 0.5).compute_forces(&coincident, &params_soft);
    let m_f8 = AccuracyMetrics::compute(&r_f8, &r_d);
    assert!(
        m_b.l2_force_rel < 1e-12 && m_f.l2_force_rel < 2e-3 && m_f8.l2_force_rel < 2e-4,
        "coincident mismatch: bh={m_b:?}, fmm6={m_f:?}, fmm8={m_f8:?}"
    );
}

// ============================================================================
// 6. Symplectic Time Integration & Conservation Regression Tests
// ============================================================================

#[test]
fn integrator_kepler_orbit_conservation_and_periodicity() {
    let m1: f64 = 1.0;
    let m2: f64 = 0.5;
    let a: f64 = 1.0;
    let e: f64 = 0.5;
    let g: f64 = 1.0;
    let period = 2.0 * PI * (a * a * a / (g * (m1 + m2))).sqrt();

    let p0 = ic::two_body_kepler(m1, m2, a, e, g);
    let init_r0 = p0.pos(0);
    let init_r1 = p0.pos(1);

    let mut sim = Simulation::new(
        p0,
        SimParams {
            g,
            softening: 0.0,
            num_threads: Some(1),
        },
        DirectSolver::new(),
    );
    let d0 = sim.diagnostics();

    // Integrate 3 full periods with 2000 steps per period.
    let steps_per_period = 2000;
    let dt = period / steps_per_period as f64;
    sim.advance(3 * steps_per_period, dt);

    let d1 = sim.diagnostics();
    let rel_de = (d1.total_energy - d0.total_energy).abs() / d0.total_energy.abs();
    let rel_dl = (d1.angular_momentum - d0.angular_momentum).norm() / d0.angular_momentum.norm();
    let pos_err = (sim.particles.pos(0) - init_r0)
        .norm()
        .max((sim.particles.pos(1) - init_r1).norm());

    assert!(rel_de < 1e-5, "Kepler energy drift too large: {rel_de:e}");
    assert!(
        rel_dl < 1e-12,
        "Kepler angular momentum drift too large: {rel_dl:e}"
    );
    assert!(
        pos_err < 1e-3,
        "Kepler periodic return error too large: {pos_err:e}"
    );
}

#[test]
fn integrator_figure_eight_three_body_periodicity() {
    let period = 6.32591398;
    let p0 = ic::figure_eight_three_body();
    let init_positions: Vec<Vec3> = (0..3).map(|i| p0.pos(i)).collect();

    let mut sim = Simulation::new(
        p0,
        SimParams {
            g: 1.0,
            softening: 0.0,
            num_threads: Some(1),
        },
        DirectSolver::new(),
    );
    let d0 = sim.diagnostics();

    let steps = 4000;
    sim.advance(steps, period / steps as f64);
    let d1 = sim.diagnostics();

    let rel_de = (d1.total_energy - d0.total_energy).abs() / d0.total_energy.abs();
    let max_pos_err = (0..3)
        .map(|i| (sim.particles.pos(i) - init_positions[i]).norm())
        .fold(0.0_f64, f64::max);

    assert!(rel_de < 1e-5, "Figure-8 energy drift too large: {rel_de:e}");
    assert!(
        max_pos_err < 2e-3,
        "Figure-8 periodic return error too large: {max_pos_err:e}"
    );
}

#[test]
fn integrator_plummer_multi_step_conservation_and_solver_agreement() {
    let n = 256;
    let steps = 40;
    let dt = 0.01;
    let params = SimParams {
        g: 1.0,
        softening: 0.05,
        num_threads: None,
    };
    let p0 = ic::plummer_sphere(n, 1.0, 1.0, 1.0, 2026);

    let mut sim_direct = Simulation::new(p0.clone(), params, DirectSolver::new());
    let mut sim_bh = Simulation::new(p0.clone(), params, BarnesHutSolver::new(0.4));
    let mut sim_fmm = Simulation::new(p0, params, FmmSolver::new(6, 0.5));

    let e0_direct = sim_direct.diagnostics().total_energy;
    let e0_bh = sim_bh.diagnostics().total_energy;
    let e0_fmm = sim_fmm.diagnostics().total_energy;

    sim_direct.advance(steps, dt);
    sim_bh.advance(steps, dt);
    sim_fmm.advance(steps, dt);

    let d_direct = sim_direct.diagnostics();
    let d_bh = sim_bh.diagnostics();
    let d_fmm = sim_fmm.diagnostics();

    let de_direct = (d_direct.total_energy - e0_direct).abs() / e0_direct.abs();
    let de_bh = (d_bh.total_energy - e0_bh).abs() / e0_bh.abs();
    let de_fmm = (d_fmm.total_energy - e0_fmm).abs() / e0_fmm.abs();

    assert!(
        de_direct < 5e-4,
        "Direct energy conservation failed: {de_direct:e}"
    );
    assert!(
        de_bh < 5e-3,
        "Barnes-Hut energy conservation failed: {de_bh:e}"
    );
    assert!(
        de_fmm < 1e-3,
        "FMM energy conservation failed: {de_fmm:e}"
    );

    // Compare RMS position deviation of FMM vs Direct after 40 timesteps.
    let mut fmm_pos_err2 = 0.0;
    let mut bh_pos_err2 = 0.0;
    for i in 0..n {
        fmm_pos_err2 += (sim_fmm.particles.pos(i) - sim_direct.particles.pos(i)).norm_sq();
        bh_pos_err2 += (sim_bh.particles.pos(i) - sim_direct.particles.pos(i)).norm_sq();
    }
    let fmm_rms_pos = (fmm_pos_err2 / n as f64).sqrt();
    let bh_rms_pos = (bh_pos_err2 / n as f64).sqrt();

    assert!(
        fmm_rms_pos < 1e-4,
        "FMM 40-step RMS trajectory drift vs Direct too large: {fmm_rms_pos:e}"
    );
    assert!(
        bh_rms_pos < 2e-3,
        "Barnes-Hut 40-step RMS trajectory drift vs Direct too large: {bh_rms_pos:e}"
    );
}

// ============================================================================
// 7. Binary Trajectory Export Format (NBOD v2) Contract Test
// ============================================================================

#[test]
fn binary_trajectory_export_v2_round_trip() {
    use nbody_gravity_sim::export::{BinaryTrajectoryWriter, NBODY_MAGIC, NBODY_VERSION};
    use std::fs;

    let path = std::env::temp_dir().join("nbody_gravity_sim_export_test.nbody");
    let p0 = ic::two_body_kepler(1.0, 0.5, 1.5, 0.4, 1.0);
    let params = SimParams {
        g: 1.0,
        softening: 0.0,
        num_threads: Some(1),
    };
    let mut sim = Simulation::new(p0, params, DirectSolver::new());
    let d0 = sim.diagnostics();

    let mut writer = BinaryTrajectoryWriter::create(&path, sim.particles.len(), 0).unwrap();
    writer.write_frame(&d0, &sim.particles).unwrap();
    sim.step(0.02);
    let d1 = sim.diagnostics();
    writer.write_frame(&d1, &sim.particles).unwrap();
    let written = writer.finish().unwrap();
    assert_eq!(written, 2);

    let bytes = fs::read(&path).unwrap();
    let _ = fs::remove_file(&path);

    // Header: 24 bytes; each frame: 32 bytes diagnostics + 16 * N bytes particles.
    let expected_len = 24 + 2 * (32 + 16 * 2);
    assert_eq!(bytes.len(), expected_len);
    assert_eq!(&bytes[0..4], NBODY_MAGIC);
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), NBODY_VERSION);
    assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 2);
    assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), 2);

    // Verify frame 1 diagnostics & particle 0 coordinates + speed match.
    let f1_off = 24 + (32 + 32);
    let t1 = f64::from_le_bytes(bytes[f1_off..f1_off + 8].try_into().unwrap());
    let e1 = f64::from_le_bytes(bytes[f1_off + 24..f1_off + 32].try_into().unwrap());
    assert!((t1 - d1.time).abs() < 1e-15);
    assert!((e1 - d1.total_energy).abs() < 1e-15);

    let p_off = f1_off + 32;
    let x0 = f32::from_le_bytes(bytes[p_off..p_off + 4].try_into().unwrap());
    let s0 = f32::from_le_bytes(bytes[p_off + 12..p_off + 16].try_into().unwrap());
    let expected_s0 = sim.particles.vel(0).norm() as f32;
    assert!((x0 - sim.particles.x[0] as f32).abs() < 1e-6);
    assert!((s0 - expected_s0).abs() < 1e-6);
}

// ============================================================================
// 8. Large-Scale Parallel Octree & Initial Condition Regression Tests
// ============================================================================

#[test]
fn octree_parallel_build_large_matches_bh_and_fmm() {
    use nbody_gravity_sim::octree::Octree;

    let n = 20_000;
    let particles = ic::plummer_sphere(n, 1.0, 1.0, 1.0, 9001);
    let tree = Octree::build(&particles, 32);

    assert_eq!(tree.perm.len(), n);
    let mut seen = vec![false; n];
    for &idx in &tree.perm {
        assert!(!seen[idx], "duplicate particle index in octree perm: {idx}");
        seen[idx] = true;
    }
    assert_eq!(tree.nodes[0].start, 0);
    assert_eq!(tree.nodes[0].end, n);
    assert_eq!(tree.nodes[0].subtree_end, tree.nodes.len());

    let params = SimParams {
        g: 1.0,
        softening: 0.05,
        num_threads: None,
    };
    let bh = BarnesHutSolver::new(0.4).compute_forces(&particles, &params);
    let fmm = FmmSolver::new(6, 0.5).compute_forces(&particles, &params);

    for i in 0..n {
        assert!(bh.ax[i].is_finite() && bh.potential[i].is_finite());
        assert!(fmm.ax[i].is_finite() && fmm.potential[i].is_finite());
    }
    let diff = AccuracyMetrics::compute(&bh, &fmm);
    assert!(
        diff.l2_force_rel < 1e-2 && diff.l2_pot_rel < 2e-3,
        "Parallel octree BH vs FMM mismatch: {diff:?}"
    );
}

#[test]
fn disk_galaxy_bulge_has_no_outer_shell_pileup() {
    let n = 4000;
    let disk_radius = 1.8;
    let gal = ic::disk_galaxy(n, 1.0, disk_radius, 1.0, 0.06, 42);
    let n_bulge = ((n as f64) * 0.30).round() as usize;

    let r_lim = 0.85 * disk_radius;
    let mut shell_count = 0usize;
    let mut inner_band_count = 0usize;
    for i in 0..n_bulge {
        let r = gal.pos(i).norm();
        // Allow tiny COM recentering shift.
        assert!(
            r <= r_lim + 0.05,
            "bulge particle {i} exceeds truncation radius: r={r}, r_lim={r_lim}"
        );
        if r >= r_lim - 0.02 && r <= r_lim + 0.02 {
            shell_count += 1;
        } else if r >= 0.5 * r_lim && r <= 0.7 * r_lim {
            inner_band_count += 1;
        }
    }
    assert!(
        shell_count < inner_band_count,
        "outer bulge shell pileup detected: shell={shell_count}, inner_band={inner_band_count}"
    );
}

// ============================================================================
// 9. Custom Scene (.npy / .csv) & Seamless Trajectory Resume Regression Tests
// ============================================================================

#[test]
fn resume_trajectory_matches_uninterrupted_run_byte_for_byte() {
    use nbody_gravity_sim::export::BinaryTrajectoryWriter;
    use nbody_gravity_sim::scene::{
        Checkpoint, load_checkpoint, load_particles_npy, save_checkpoint, save_particles_npy,
    };
    use std::fs;

    let tmp = std::env::temp_dir();
    let pid = std::process::id();
    let npy_path = tmp.join(format!("nbody_resume_scene_{pid}.npy"));
    let full_nbody = tmp.join(format!("nbody_resume_full_{pid}.nbody"));
    let split_nbody = tmp.join(format!("nbody_resume_split_{pid}.nbody"));
    let ckpt_path = tmp.join(format!("nbody_resume_split_{pid}.nbody.ckpt"));

    // 1. Export initial scene to .npy (same layout as Python np.save) and reload it.
    let p0 = ic::plummer_sphere(64, 1.5, 0.9, 1.2, 2026);
    save_particles_npy(&npy_path, &p0).unwrap();
    let loaded_p0 = load_particles_npy(&npy_path).unwrap();

    let params = SimParams {
        g: 1.2,
        softening: 0.04,
        num_threads: Some(1),
    };
    let dt = 0.015;
    let stride: u64 = 3;
    // Deliberately choose part1 not divisible by stride (10 % 3 == 1) to test stride alignment!
    let steps_part1 = 10;
    let steps_part2 = 11;
    let total_steps = steps_part1 + steps_part2;

    // 2. Reference: single uninterrupted run.
    let mut sim_full = Simulation::new(p0, params, DirectSolver::new());
    let mut w_full = BinaryTrajectoryWriter::create(&full_nbody, sim_full.particles.len(), 0).unwrap();
    w_full
        .write_frame(&sim_full.diagnostics(), &sim_full.particles)
        .unwrap();
    for _ in 0..total_steps {
        sim_full.step(dt);
        if sim_full.step_count.is_multiple_of(stride) {
            w_full
                .write_frame(&sim_full.diagnostics(), &sim_full.particles)
                .unwrap();
        }
    }
    let full_frames = w_full.finish().unwrap();

    // 3. Split run: Part 1 from .npy -> save .nbody + .ckpt.
    let mut sim_p1 = Simulation::new(loaded_p0, params, DirectSolver::new());
    let mut w_p1 = BinaryTrajectoryWriter::create(&split_nbody, sim_p1.particles.len(), 0).unwrap();
    w_p1.write_frame(&sim_p1.diagnostics(), &sim_p1.particles)
        .unwrap();
    for _ in 0..steps_part1 {
        sim_p1.step(dt);
        if sim_p1.step_count.is_multiple_of(stride) {
            w_p1.write_frame(&sim_p1.diagnostics(), &sim_p1.particles)
                .unwrap();
        }
    }
    w_p1.finish().unwrap();
    save_checkpoint(
        &ckpt_path,
        &Checkpoint {
            particles: sim_p1.particles,
            time: sim_p1.time,
            step_count: sim_p1.step_count,
            g: sim_p1.params.g,
            softening: sim_p1.params.softening,
        },
    )
    .unwrap();

    // 4. Split run: Part 2 resume from .ckpt & append in-place to .nbody.
    let ckpt = load_checkpoint(&ckpt_path).unwrap();
    let mut sim_p2 = Simulation::from_state(
        ckpt.particles,
        SimParams {
            g: ckpt.g,
            softening: ckpt.softening,
            num_threads: Some(1),
        },
        DirectSolver::new(),
        ckpt.time,
        ckpt.step_count,
    );
    let mut w_p2 = BinaryTrajectoryWriter::open_append(&split_nbody, sim_p2.particles.len()).unwrap();
    assert_eq!(w_p2.frames_written(), 4); // frames at steps 0, 3, 6, 9
    assert!((w_p2.last_frame_time().unwrap() - 9.0 * dt).abs() < 1e-14);
    for _ in 0..steps_part2 {
        sim_p2.step(dt);
        if sim_p2.step_count.is_multiple_of(stride) {
            w_p2.write_frame(&sim_p2.diagnostics(), &sim_p2.particles)
                .unwrap();
        }
    }
    let split_frames = w_p2.finish().unwrap();

    // 5. Verify bit-exact state and byte-for-byte identical .nbody trajectory!
    assert_eq!(split_frames, full_frames);
    assert_eq!(sim_p2.step_count, sim_full.step_count);
    assert_eq!(sim_p2.time.to_bits(), sim_full.time.to_bits());
    assert_eq!(sim_p2.particles.x, sim_full.particles.x);
    assert_eq!(sim_p2.particles.y, sim_full.particles.y);
    assert_eq!(sim_p2.particles.z, sim_full.particles.z);
    assert_eq!(sim_p2.particles.vx, sim_full.particles.vx);
    assert_eq!(sim_p2.particles.vy, sim_full.particles.vy);
    assert_eq!(sim_p2.particles.vz, sim_full.particles.vz);
    assert_eq!(sim_p2.particles.mass, sim_full.particles.mass);

    let full_bytes = fs::read(&full_nbody).unwrap();
    let split_bytes = fs::read(&split_nbody).unwrap();
    assert_eq!(
        split_bytes, full_bytes,
        "resumed .nbody trajectory must be byte-for-byte identical to uninterrupted run"
    );

    let _ = fs::remove_file(&npy_path);
    let _ = fs::remove_file(&full_nbody);
    let _ = fs::remove_file(&split_nbody);
    let _ = fs::remove_file(&ckpt_path);
}

#[test]
fn compressed_nbody_v3_round_trip_accuracy_outliers_and_append() {
    use nbody_gravity_sim::export::{
        CompressedTrajectoryWriter, NBODY_VERSION_COMPRESSED, detect_nbody_version,
        read_compressed_trajectory,
    };
    use std::fs;

    let path = std::env::temp_dir().join(format!(
        "nbody_v3_compress_test_{}.nbody",
        std::process::id()
    ));

    // Plummer sphere + one extreme runaway outlier at x = 500 to verify asinh quantization.
    let mut p0 = ic::plummer_sphere(512, 1.0, 1.0, 1.0, 777);
    p0.push(Body::new(Vec3::new(500.0, -250.0, 100.0), Vec3::new(2.0, 0.0, 0.0), 1e-6));
    let n = p0.len();

    let params = SimParams {
        g: 1.0,
        softening: 0.05,
        num_threads: Some(1),
    };
    let mut sim = Simulation::new(p0, params, BarnesHutSolver::new(0.5));

    // Write 18 frames (with varying step gaps to test time-scaled 2nd-order prediction & GOP=8).
    let mut expected_pos: Vec<(f64, Vec<Vec3>, Vec<f64>)> = Vec::new();
    {
        let mut w = CompressedTrajectoryWriter::create(&path, n, 8).unwrap();
        let d0 = sim.diagnostics();
        w.write_frame(&d0, &sim.particles).unwrap();
        expected_pos.push((
            d0.time,
            (0..n).map(|i| sim.particles.pos(i)).collect(),
            (0..n).map(|i| sim.particles.vel(i).norm()).collect(),
        ));
        for f in 1..18usize {
            let substeps = if f % 3 == 0 { 2 } else { 1 };
            sim.advance(substeps, 0.01);
            let d = sim.diagnostics();
            w.write_frame(&d, &sim.particles).unwrap();
            expected_pos.push((
                d.time,
                (0..n).map(|i| sim.particles.pos(i)).collect(),
                (0..n).map(|i| sim.particles.vel(i).norm()).collect(),
            ));
        }
        assert_eq!(w.finish().unwrap(), 18);
    }

    assert_eq!(detect_nbody_version(&path).unwrap(), NBODY_VERSION_COMPRESSED);

    // Append 12 more frames seamlessly using open_append.
    {
        let mut w = CompressedTrajectoryWriter::open_append(&path, n, 8).unwrap();
        assert_eq!(w.frames_written(), 18);
        for _ in 0..12 {
            sim.step(0.01);
            let d = sim.diagnostics();
            w.write_frame(&d, &sim.particles).unwrap();
            expected_pos.push((
                d.time,
                (0..n).map(|i| sim.particles.pos(i)).collect(),
                (0..n).map(|i| sim.particles.vel(i).norm()).collect(),
            ));
        }
        assert_eq!(w.finish().unwrap(), 30);
    }

    let compressed_bytes = fs::metadata(&path).unwrap().len();
    let raw_v2_bytes = 24u64 + 30u64 * (32u64 + 16u64 * n as u64);
    let ratio = raw_v2_bytes as f64 / compressed_bytes as f64;
    assert!(
        ratio > 3.5,
        "expected NBOD v3 compression ratio > 3.5x, got {ratio:.2}x ({compressed_bytes} vs {raw_v2_bytes} bytes)"
    );

    let decoded = read_compressed_trajectory(&path).unwrap();
    let _ = fs::remove_file(&path);
    assert_eq!(decoded.len(), 30);
    assert!(decoded[0].is_keyframe);
    assert!(decoded[18].is_keyframe); // resumed segment starts cleanly on an I-frame

    let mut max_core_err = 0.0f64;
    let mut max_outlier_rel_err = 0.0f64;
    for (f, frame) in decoded.iter().enumerate() {
        let (exp_t, ref exp_p, ref exp_s) = expected_pos[f];
        assert!((frame.time - exp_t).abs() < 1e-14);
        for i in 0..n - 1 {
            let dp = Vec3::new(
                frame.xyzw[i * 4] as f64 - exp_p[i].x,
                frame.xyzw[i * 4 + 1] as f64 - exp_p[i].y,
                frame.xyzw[i * 4 + 2] as f64 - exp_p[i].z,
            );
            if exp_p[i].norm() < 5.0 {
                max_core_err = max_core_err.max(dp.norm());
            }
            let ds = (frame.xyzw[i * 4 + 3] as f64 - exp_s[i]).abs();
            assert!(ds < 0.02, "frame {f} particle {i} speed err too large: {ds}");
        }
        // Check extreme outlier at ~500 was faithfully preserved without clipping.
        let oi = n - 1;
        let dec_out = Vec3::new(
            frame.xyzw[oi * 4] as f64,
            frame.xyzw[oi * 4 + 1] as f64,
            frame.xyzw[oi * 4 + 2] as f64,
        );
        let rel = (dec_out - exp_p[oi]).norm() / exp_p[oi].norm();
        max_outlier_rel_err = max_outlier_rel_err.max(rel);
    }

    assert!(
        max_core_err < 2e-3,
        "core quantization error too large despite asinh scaling: {max_core_err:e}"
    );
    assert!(
        max_outlier_rel_err < 1e-3,
        "outlier relative quantization error too large: {max_outlier_rel_err:e}"
    );
}

#[test]
fn adaptive_checkpoint_archive_and_on_demand_replay_exactness() {
    use nbody_gravity_sim::archive::CheckpointArchive;
    use nbody_gravity_sim::export::AdaptiveTrigger;
    use nbody_gravity_sim::scene::Checkpoint;
    use std::fs;

    let dir = std::env::temp_dir().join(format!("nbody_archive_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);

    let p0 = ic::colliding_plummer_clusters(32, 1.0, 0.8, 4.0, 0.8, 0.4, 1.0, 42);
    let params = SimParams {
        g: 1.0,
        softening: 0.05,
        num_threads: Some(1),
    };
    let dt = 0.02;
    let total_steps = 40usize;

    // 1. Run with adaptive checkpoint archive.
    let mut archive = CheckpointArchive::open_or_create(&dir).unwrap();
    let mut sim = Simulation::new(p0, params, DirectSolver::new());
    let d0 = sim.diagnostics();
    archive
        .record(
            &Checkpoint {
                particles: sim.particles.clone(),
                time: sim.time,
                step_count: sim.step_count,
                g: params.g,
                softening: params.softening,
            },
            &d0,
            dt,
            "init",
        )
        .unwrap();

    let mut trigger = AdaptiveTrigger::new(&sim.particles, 0, d0.kinetic_energy, 5, 15, 0.08);
    for _ in 0..total_steps {
        sim.step(dt);
        let k = sim.particles.kinetic_energy();
        if let Some(reason) = trigger.should_trigger(&sim.particles, sim.step_count, k) {
            let diag = sim.diagnostics();
            archive
                .record(
                    &Checkpoint {
                        particles: sim.particles.clone(),
                        time: sim.time,
                        step_count: sim.step_count,
                        g: params.g,
                        softening: params.softening,
                    },
                    &diag,
                    dt,
                    reason,
                )
                .unwrap();
            trigger.mark_saved(&sim.particles, sim.step_count, diag.kinetic_energy);
        }
    }
    let d_end = sim.diagnostics();
    archive
        .record(
            &Checkpoint {
                particles: sim.particles.clone(),
                time: sim.time,
                step_count: sim.step_count,
                g: params.g,
                softening: params.softening,
            },
            &d_end,
            dt,
            "final",
        )
        .unwrap();

    // 2. Reopen archive from disk, seek to midpoint time, and replay to final step.
    let reopened = CheckpointArchive::open(&dir).unwrap();
    assert!(reopened.entries().len() >= 4);
    let mid_entry = reopened.find_at_or_before_time(0.45).unwrap();
    assert!(mid_entry.step > 0 && mid_entry.time <= 0.45 + 1e-12);

    let ckpt = reopened.load_entry(mid_entry).unwrap();
    let mut replay_sim = Simulation::from_state(
        ckpt.particles,
        SimParams {
            g: ckpt.g,
            softening: ckpt.softening,
            num_threads: Some(1),
        },
        DirectSolver::new(),
        ckpt.time,
        ckpt.step_count,
    );
    let rem = (total_steps as u64 - replay_sim.step_count) as usize;
    replay_sim.advance(rem, dt);

    // Must match the original uninterrupted simulation bit-for-bit!
    assert_eq!(replay_sim.step_count, sim.step_count);
    assert_eq!(replay_sim.particles.x, sim.particles.x);
    assert_eq!(replay_sim.particles.vx, sim.particles.vx);

    let _ = fs::remove_dir_all(&dir);
}
