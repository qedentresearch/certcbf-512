#pragma once
// ============================================================================
// baselines.hpp — Head-to-Head Baseline Controllers for CertCBF-512 Benchmark
// ============================================================================
//  1. NominalTracker : SE(3) Geometric/PID tracker (no obstacle avoidance)
//  2. APFController  : Khatib Artificial Potential Field + tangential escape
//  3. StandardCBF    : Non-robust 2nd-order HO-CBF-QP (no wind/noise/zonotope)
//  4. NonlinearMPC   : Receding-horizon N-step projected-gradient NMPC
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "certcbf512.hpp"
#include "quadrotor_6dof.hpp"

namespace certcbf {

// (a) Nominal SE(3) Geometric/PID Tracker (passes clamped u_nom)
class NominalTracker {
public:
    double a_max = 11.5;
    double a_z_min = -7.0;
    double a_z_max = 10.5;

    Vec3 compute(const Vec3& u_nom) const noexcept {
        Vec3 u = u_nom;
        u.z = std::clamp(u.z, a_z_min, a_z_max);
        double n = u.norm();
        if (n > a_max) u = u * (a_max / n);
        return u;
    }
};

// (b) Artificial Potential Fields (Khatib 1986 + tangential vortex escape)
class APFController {
public:
    double drone_radius = 0.24;
    double d_influence = 1.60;   // influence zone beyond obstacle surface (m)
    double k_rep = 1.85;         // repulsive gain
    double k_vortex = 0.45;      // tangential escape gain
    double a_max = 11.5;
    double a_z_min = -7.0;
    double a_z_max = 10.5;

    Vec3 compute(const Vec3& p_hat, const Vec3& v_hat,
                 const Vec3& u_nom, const std::vector<Obstacle>& obs) const noexcept {
        Vec3 u = u_nom;
        for (const auto& o : obs) {
            double dx = p_hat.x - o.p.x;
            double dy = p_hat.y - o.p.y;
            double dz = o.is_cylinder ? 0.0 : (p_hat.z - o.p.z);
            double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            double clear = dist - (o.radius + drone_radius);
            if (clear < d_influence) {
                double inv_d = 1.0 / std::max(dist, 1e-3);
                Vec3 n{dx * inv_d, dy * inv_d, dz * inv_d};
                double c_eff = std::max(clear, 0.06);
                double mag = k_rep * (1.0 / c_eff - 1.0 / d_influence) / (c_eff * c_eff);
                mag = std::min(mag, a_max);
                // Add repulsive force + closing-velocity damping
                double v_close = std::max(0.0, -(n.dot(v_hat - o.v)));
                u += n * (mag + 2.5 * v_close);
                // Tangential vortex term in XY to break head-on symmetry
                Vec3 tang{-n.y, n.x, 0.0};
                double tn = tang.norm();
                if (tn > 1e-4) u += tang * (k_vortex * mag / tn);
            }
        }
        u.z = std::clamp(u.z, a_z_min, a_z_max);
        double n = u.norm();
        if (n > a_max) u = u * (a_max / n);
        return u;
    }
};

// (c) Standard Non-Robust HO-CBF-QP (ablated: zero wind/noise/zonotope margins)
class StandardCBF {
public:
    CertCBF512 filter;

    StandardCBF() {
        filter.cfg.use_robust_margins = false;
        filter.cfg.use_zonotope = false;
    }

    Vec3 compute(const Vec3& p_hat, const Vec3& v_hat,
                 const Vec3& u_nom, const ObstacleBatch64& obs) noexcept {
        return filter.filter_avx512(p_hat, v_hat, u_nom, obs).u_safe;
    }
};

// (d) Nonlinear Receding-Horizon MPC (N-step shooting + projected gradient)
// Optimizes control sequence u_0..u_{N-1} minimizing tracking + control + smooth
// nonlinear obstacle barrier penalty over predicted moving obstacles.
class NonlinearMPC {
public:
    static constexpr int N = 10;
    double dt = 0.05;             // 0.50 s prediction horizon
    double drone_radius = 0.24;
    double safety_margin = 0.14;  // nominal NMPC obstacle margin
    double w_p = 5.0;
    double w_v = 1.5;
    double w_u = 0.08;
    double w_obs = 65.0;
    double a_max = 11.5;
    double a_z_min = -7.0;
    double a_z_max = 10.5;
    int max_iters = 14;

    std::array<Vec3, N> u_seq_{};

    void reset() { u_seq_.fill({0.0, 0.0, 0.0}); }

    Vec3 compute(const Vec3& p0, const Vec3& v0,
                 const Vec3& p_ref, const Vec3& v_ref,
                 const Vec3& u_nom, const std::vector<Obstacle>& obs) noexcept {
        // Warm-start shift
        for (int k = 0; k + 1 < N; ++k) u_seq_[k] = u_seq_[k + 1];
        u_seq_[N - 1] = u_nom;

        // Pre-filter nearby obstacles within 4.5 m
        int near_idx[16];
        int n_near = 0;
        for (size_t i = 0; i < obs.size() && n_near < 16; ++i) {
            double dx = p0.x - obs[i].p.x;
            double dy = p0.y - obs[i].p.y;
            double dz = obs[i].is_cylinder ? 0.0 : (p0.z - obs[i].p.z);
            if (dx * dx + dy * dy + dz * dz < (4.5 + obs[i].radius) * (4.5 + obs[i].radius)) {
                near_idx[n_near++] = static_cast<int>(i);
            }
        }

        std::array<Vec3, N + 1> p_traj{}, v_traj{};
        std::array<Vec3, N> grad{};
        double step_size = 0.14;

        for (int it = 0; it < max_iters; ++it) {
            // Forward rollout (nonlinear drag + double integrator)
            p_traj[0] = p0;
            v_traj[0] = v0;
            for (int k = 0; k < N; ++k) {
                double vn = v_traj[k].norm();
                Vec3 a_drag = -(0.067 + 0.017 * vn) * v_traj[k];
                Vec3 a_tot = u_seq_[k] + a_drag;
                p_traj[k + 1] = p_traj[k] + v_traj[k] * dt + a_tot * (0.5 * dt * dt);
                v_traj[k + 1] = v_traj[k] + a_tot * dt;
            }

            // Backward adjoint pass for exact gradient wrt u_k
            Vec3 lam_p{0.0, 0.0, 0.0};
            Vec3 lam_v{0.0, 0.0, 0.0};

            for (int k = N; k >= 1; --k) {
                double tk = k * dt;
                Vec3 pk_ref = p_ref + v_ref * tk;
                // Tracking gradient
                Vec3 g_p = (p_traj[k] - pk_ref) * (2.0 * w_p * (k == N ? 2.0 : 1.0));
                Vec3 g_v = (v_traj[k] - v_ref) * (2.0 * w_v);

                // Smooth nonlinear obstacle barrier gradient at predicted obstacle pos
                for (int j = 0; j < n_near; ++j) {
                    const auto& o = obs[near_idx[j]];
                    Vec3 op = o.p + o.v * tk;
                    double dx = p_traj[k].x - op.x;
                    double dy = p_traj[k].y - op.y;
                    double dz = o.is_cylinder ? 0.0 : (p_traj[k].z - op.z);
                    double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                    double r_lim = o.radius + drone_radius + safety_margin + 0.45;
                    if (dist < r_lim) {
                        double pen = r_lim - dist;
                        double inv_d = 1.0 / std::max(dist, 0.05);
                        double coeff = -2.0 * w_obs * pen * (1.0 + 3.0 * pen) * inv_d;
                        g_p.x += coeff * dx;
                        g_p.y += coeff * dy;
                        g_p.z += coeff * dz;
                    }
                }

                lam_p += g_p;
                lam_v += g_v;

                // Control gradient: dJ/du_{k-1}
                grad[k - 1] = (u_seq_[k - 1] - u_nom) * (2.0 * w_u)
                            + lam_p * (0.5 * dt * dt)
                            + lam_v * dt;

                // Propagate adjoints backward
                lam_v += lam_p * dt;
            }

            // Projected gradient update
            for (int k = 0; k < N; ++k) {
                double gn = grad[k].norm();
                Vec3 g_clip = (gn > 40.0) ? (grad[k] * (40.0 / gn)) : grad[k];
                u_seq_[k] -= g_clip * step_size;
                u_seq_[k].z = std::clamp(u_seq_[k].z, a_z_min, a_z_max);
                double un = u_seq_[k].norm();
                if (un > a_max) u_seq_[k] = u_seq_[k] * (a_max / un);
            }
            step_size *= 0.92;
        }
        return u_seq_[0];
    }
};

} // namespace certcbf
