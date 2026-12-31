#!/usr/bin/env python3
"""
CertCBF-512 Formal Safety Verification via Z3 SMT Solver
========================================================
Symbolically verifies the complete chain of algebraic safety theorems
underlying CertCBF-512 using Z3 exact real arithmetic (QF_NRA / QF_LRA):

  Lemma 1a: Per-lane Zonotope Generator Bound (|p_j * xi_j| <= |p_j|)
  Theorem 1: 16-Lane AVX-512 Zonotope Directional Support Soundness
  Lemma 2a: 3D Euclidean Cauchy-Schwarz Projection Bound (|n^T d| <= d_max)
  Theorem 2: Disturbance-Robust 2nd-Order HO-CBF Forward Invariance
  Theorem 3: Sensor-Noise-Robust Measurement-to-Truth HO-CBF Soundness
  Theorem 4: Input-Saturated Braking Viability under Thrust Limits
  Theorem 5: Sampled-Data ZOH Inter-Sample Safety via Zonotope Tube Inflation

Every theorem is proved by asserting its negation in Z3 and verifying `unsat`.
"""

import json
import time
from pathlib import Path
from z3 import Real, Reals, Solver, Or, If, unsat, sat, get_version_string


def z3_abs(x):
    return If(x >= 0, x, -x)


def prove_theorem(name, solver, description):
    t0 = time.perf_counter()
    res = solver.check()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    passed = (res == unsat)
    status = "PROVED (UNSAT)" if passed else f"FAILED ({res})"
    print(f"[{status}] {name} ({dt_ms:.2f} ms)", flush=True)
    if not passed and res == sat:
        print("  Counterexample:", solver.model(), flush=True)
    return {
        "name": name,
        "description": description,
        "result": str(res),
        "proved": passed,
        "solve_time_ms": round(dt_ms, 3),
    }


def lemma_1a_per_lane_zonotope():
    """
    Lemma 1a: For any real projection p_j = n^T g_j and latent xi_j in [-1, 1],
      -|p_j| <= p_j * xi_j <= |p_j|.
    """
    s = Solver()
    p, xi = Reals("p xi")
    s.add(xi >= -1, xi <= 1)
    ap = z3_abs(p)
    s.add(Or(p * xi > ap, p * xi < -ap))
    return prove_theorem(
        "Lemma 1a: Per-Lane Zonotope Generator Projection Bound",
        s,
        "Proves -|p_j| <= p_j * xi_j <= |p_j| for all p_j in R and xi_j in [-1, 1]."
    )


def theorem_1_zonotope_support():
    """
    Theorem 1 (16-Lane AVX-512 Zonotope Directional Support Soundness):
    Combining Lemma 1a across all 16 AVX-512F SIMD lanes (each term q_j = (n^T g_j)*xi_j
    satisfying -a_j <= q_j <= a_j where a_j = |n^T g_j| >= 0), the total directional
    zonotope displacement sum_{j=0}^{15} q_j is strictly bounded by the AVX-512
    support function sigma_Z(n) = sum_{j=0}^{15} a_j.
    """
    s = Solver()
    q = [Real(f"q_{j}") for j in range(16)]
    a = [Real(f"a_{j}") for j in range(16)]
    for j in range(16):
        s.add(a[j] >= 0, q[j] >= -a[j], q[j] <= a[j])

    actual_disp = sum(q)
    support_bound = sum(a)
    s.add(Or(actual_disp > support_bound, actual_disp < -support_bound))

    return prove_theorem(
        "Theorem 1: 16-Lane AVX-512 Zonotope Directional Support Soundness",
        s,
        "Proves |sum_{j=0}^{15} (n^T g_j) xi_j| <= sum_{j=0}^{15} |n^T g_j| for all xi in [-1,1]^16."
    )


def lemma_2a_cauchy_schwarz_3d():
    """
    Lemma 2a (3D Euclidean Cauchy-Schwarz Projection Bound):
    For any 3D unit vector n (||n||_2^2 = 1) and bounded disturbance d (||d||_2^2 <= d_max^2, d_max >= 0),
    prove -d_max <= n^T d <= d_max via exact nonlinear real arithmetic (QF_NRA).
    """
    s = Solver()
    nx, ny, nz = Reals("nx ny nz")
    dx, dy, dz, d_max = Reals("dx dy dz d_max")
    s.add(d_max >= 0)
    s.add(nx * nx + ny * ny + nz * nz == 1)
    s.add(dx * dx + dy * dy + dz * dz <= d_max * d_max)
    nd = nx * dx + ny * dy + nz * dz
    s.add(Or(nd > d_max, nd < -d_max))
    return prove_theorem(
        "Lemma 2a: 3D Euclidean Cauchy-Schwarz Disturbance Bound",
        s,
        "Proves ||n||_2 = 1 and ||d||_2 <= d_max implies -d_max <= n^T d <= d_max in exact 3D QF_NRA."
    )


def theorem_2_robust_hocbf_invariance():
    """
    Theorem 2 (Disturbance-Robust Second-Order HO-CBF Forward Invariance):
    Given Lemma 2a (|n^T d| <= d_max, |n^T a_o| <= ao_max), kappa >= 0, alpha1 > 0, alpha2 > 0,
    if control u satisfies:
      n^T u >= -(alpha1 + alpha2) * h_dot - alpha1 * alpha2 * h - kappa + d_max + ao_max
    then true second-order barrier dynamics satisfy:
      psi1_dot + alpha2 * psi1 >= 0.
    """
    s = Solver()
    h, h_dot, kappa = Reals("h h_dot kappa")
    alpha1, alpha2 = Reals("alpha1 alpha2")
    d_max, ao_max = Reals("d_max ao_max")
    nu, nd, nao = Reals("nu nd nao")

    s.add(alpha1 > 0, alpha2 > 0)
    s.add(d_max >= 0, ao_max >= 0, kappa >= 0)
    # From Lemma 2a:
    s.add(nd >= -d_max, nd <= d_max)
    s.add(nao >= -ao_max, nao <= ao_max)

    # Robust HO-CBF half-space constraint enforced by CertCBF-512 QP
    s.add(nu >= -(alpha1 + alpha2) * h_dot - alpha1 * alpha2 * h - kappa + d_max + ao_max)

    h_ddot = nu + nd - nao + kappa
    psi1 = h_dot + alpha1 * h
    psi1_dot = h_ddot + alpha1 * h_dot
    hocbf_lhs = psi1_dot + alpha2 * psi1

    s.add(hocbf_lhs < 0)

    return prove_theorem(
        "Theorem 2: Disturbance-Robust 2nd-Order HO-CBF Forward Invariance",
        s,
        "Proves robust HO-CBF half-space implies psi1_dot + alpha2*psi1 >= 0 for all ||d||<=d_max, ||a_o||<=ao_max."
    )


def theorem_3_sensor_noise_soundness():
    """
    Theorem 3 (Sensor-Noise-Robust Measurement-to-Truth HO-CBF Soundness):
    Under bounded measurement errors |h - h_hat| <= eps_p, |h_dot - h_dot_hat| <= eps_hdot,
    |kappa - kappa_hat| <= eps_kappa, |n^T u - n_hat^T u| <= eps_n * a_max,
    enforcing the measured robust HO-CBF with certified margin:
      delta_noise = alpha1*alpha2*eps_p + (alpha1+alpha2)*eps_hdot + eps_kappa + eps_n*a_max
    provably implies satisfaction of the true HO-CBF inequality.
    """
    s = Solver()
    h, h_hat, h_dot, h_dot_hat, kappa, kappa_hat = Reals("h h_hat h_dot h_dot_hat kappa kappa_hat")
    nu, nu_hat = Reals("nu nu_hat")
    alpha1, alpha2 = Reals("alpha1 alpha2")
    eps_p, eps_hdot, eps_kappa, eps_n, a_max = Reals("eps_p eps_hdot eps_kappa eps_n a_max")
    d_max, ao_max = Reals("d_max ao_max")

    s.add(alpha1 > 0, alpha2 > 0)
    s.add(eps_p >= 0, eps_hdot >= 0, eps_kappa >= 0, eps_n >= 0, a_max >= 0)
    s.add(d_max >= 0, ao_max >= 0)

    s.add(h - h_hat >= -eps_p, h - h_hat <= eps_p)
    s.add(h_dot - h_dot_hat >= -eps_hdot, h_dot - h_dot_hat <= eps_hdot)
    s.add(kappa - kappa_hat >= -eps_kappa, kappa - kappa_hat <= eps_kappa)
    s.add(nu - nu_hat >= -eps_n * a_max, nu - nu_hat <= eps_n * a_max)

    delta_noise = alpha1 * alpha2 * eps_p + (alpha1 + alpha2) * eps_hdot + eps_kappa + eps_n * a_max

    s.add(nu_hat >= -(alpha1 + alpha2) * h_dot_hat - alpha1 * alpha2 * h_hat - kappa_hat + d_max + ao_max + delta_noise)
    s.add(nu < -(alpha1 + alpha2) * h_dot - alpha1 * alpha2 * h - kappa + d_max + ao_max)

    return prove_theorem(
        "Theorem 3: Sensor-Noise-Robust Measurement-to-Truth HO-CBF Soundness",
        s,
        "Proves measured robust HO-CBF with delta_noise implies true HO-CBF satisfaction under bounded IMU/LiDAR noise."
    )


def theorem_4_saturated_braking_viability():
    """
    Theorem 4 (Input-Saturated Braking Viability):
    When a_max > d_max + ao_max (so a_brake = a_max - d_max - ao_max > 0),
    for any approaching obstacle (v_app = -h_dot > 0), the thrust-feasible
    control u = a_max * n (||u||_2 = a_max) guarantees h_b_dot >= 0 for the
    braking barrier h_b = h - v_app^2 / (2 * a_brake).
    """
    s = Solver()
    v_app, kappa = Reals("v_app kappa")
    a_max, d_max, ao_max = Reals("a_max d_max ao_max")
    nd, nao = Reals("nd nao")

    s.add(a_max > 0, d_max >= 0, ao_max >= 0, kappa >= 0)
    s.add(a_max > d_max + ao_max)
    s.add(v_app > 0)
    s.add(nd >= -d_max, nd <= d_max)
    s.add(nao >= -ao_max, nao <= ao_max)

    a_brake = a_max - d_max - ao_max
    h_ddot = a_max + nd - nao + kappa
    scaled_hb_dot = v_app * (h_ddot - a_brake)

    s.add(scaled_hb_dot < 0)

    return prove_theorem(
        "Theorem 4: Input-Saturated Braking Viability (Zero Thrust-Limit Overshoot)",
        s,
        "Proves when a_max > d_max + ao_max, thrust-feasible control ||u||<=a_max guarantees h_b_dot >= 0 under worst-case gusts."
    )


def theorem_5_sampled_data_zoh_safety():
    """
    Theorem 5 (Discrete-Time ZOH Inter-Sample Invariance via Zonotope Tube):
    If discrete control at t_k maintains h(t_k) >= max(0, -h_dot(t_k))*dt + 0.5*a_tot_max*dt^2,
    then for ALL inter-sample times tau in [0, dt], h(t_k + tau) >= 0.
    """
    s = Solver()
    h0, h_dot0, a_tot_max, dt, tau = Reals("h0 h_dot0 a_tot_max dt tau")

    s.add(dt > 0, tau >= 0, tau <= dt, a_tot_max >= 0)
    v_app = If(h_dot0 < 0, -h_dot0, 0)
    delta_zono_dt = v_app * dt + 0.5 * a_tot_max * dt * dt

    s.add(h0 >= delta_zono_dt)
    h_tau_min = h0 + h_dot0 * tau - 0.5 * a_tot_max * tau * tau
    s.add(h_tau_min < 0)

    return prove_theorem(
        "Theorem 5: Sampled-Data ZOH Inter-Sample Invariance via Zonotope Tube",
        s,
        "Proves zonotope inter-sample inflation delta_zono_dt guarantees h(t_k+tau) >= 0 for all tau in [0, dt]."
    )


def main():
    print("=" * 78)
    print(f"CertCBF-512 Formal Safety Verification Suite (Z3 v{get_version_string()})")
    print("=" * 78)

    results = [
        lemma_1a_per_lane_zonotope(),
        theorem_1_zonotope_support(),
        lemma_2a_cauchy_schwarz_3d(),
        theorem_2_robust_hocbf_invariance(),
        theorem_3_sensor_noise_soundness(),
        theorem_4_saturated_braking_viability(),
        theorem_5_sampled_data_zoh_safety(),
    ]

    all_proved = all(r["proved"] for r in results)
    total_ms = sum(r["solve_time_ms"] for r in results)
    print("=" * 78)
    print(f"Summary: {sum(r['proved'] for r in results)}/{len(results)} Lemmas & Theorems PROVED (UNSAT) in {total_ms:.2f} ms")
    print("=" * 78)

    out_path = Path("project/data/z3_verification_certificate.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cert = {
        "z3_version": get_version_string(),
        "all_proved": all_proved,
        "total_solve_time_ms": round(total_ms, 3),
        "theorems": results,
    }
    out_path.write_text(json.dumps(cert, indent=2) + "\n")
    print(f"Certificate saved to {out_path}")
    if not all_proved:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
