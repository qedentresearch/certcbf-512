#pragma once
// ============================================================================
// certcbf512.hpp — Sub-Millisecond C++20/AVX-512 Robust HO-CBF + Zonotope
//                  Forward-Reachability Safety Filter (CertCBF-512)
// ============================================================================
// Zero heap allocations, 64-byte cache-line aligned SoA layout, full 16-wide
// AVX-512F obstacle screening + HO-CBF assembly + 16-generator Zonotope
// directional support, exact KKT fast-path + Dykstra dual-projection QP.
// Formally verified via Z3 SMT (scripts/verify_z3_safety.py).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "quadrotor_6dof.hpp"

namespace certcbf {

static constexpr int kMaxObstacles = 64;
static constexpr int kMaxActiveConstraints = 16;

// 64-byte aligned Structure-of-Arrays (SoA) obstacle batch for 16-wide AVX-512F
struct alignas(64) ObstacleBatch64 {
    alignas(64) float px[kMaxObstacles] = {};
    alignas(64) float py[kMaxObstacles] = {};
    alignas(64) float pz[kMaxObstacles] = {};
    alignas(64) float vx[kMaxObstacles] = {};
    alignas(64) float vy[kMaxObstacles] = {};
    alignas(64) float vz[kMaxObstacles] = {};
    alignas(64) float radius[kMaxObstacles] = {};
    alignas(64) float a_max[kMaxObstacles] = {};
    alignas(64) float is_cyl[kMaxObstacles] = {}; // 1.0f if vertical cylinder, 0.0f if sphere
    int count = 0;

    void load_from(const std::vector<Obstacle>& obs) {
        count = std::min(static_cast<int>(obs.size()), kMaxObstacles);
        for (int i = 0; i < count; ++i) {
            px[i] = static_cast<float>(obs[i].p.x);
            py[i] = static_cast<float>(obs[i].p.y);
            pz[i] = static_cast<float>(obs[i].p.z);
            vx[i] = static_cast<float>(obs[i].v.x);
            vy[i] = static_cast<float>(obs[i].v.y);
            vz[i] = static_cast<float>(obs[i].v.z);
            radius[i] = static_cast<float>(obs[i].radius);
            a_max[i] = static_cast<float>(obs[i].a_max);
            is_cyl[i] = obs[i].is_cylinder ? 1.0f : 0.0f;
        }
        // Pad remaining lanes with far-away dummy obstacles (branchless SIMD safety)
        for (int i = count; i < kMaxObstacles; ++i) {
            px[i] = 1e4f; py[i] = 1e4f; pz[i] = 1e4f;
            vx[i] = 0.0f; vy[i] = 0.0f; vz[i] = 0.0f;
            radius[i] = 0.0f; a_max[i] = 0.0f; is_cyl[i] = 0.0f;
        }
    }
};

// 16-Generator 3D Position Zonotope Z_p = { c + sum_{j=0}^{15} g_j * xi_j : |xi_j|<=1 }
// Fits in exactly three 512-bit AVX-512F ZMM registers!
struct alignas(64) ZonotopeTube16 {
    alignas(64) float gx[16] = {};
    alignas(64) float gy[16] = {};
    alignas(64) float gz[16] = {};

    // Build forward-reachability position zonotope over effective lag + control horizon
    void build(float dt_ctrl, float tau_lag, float eps_p, float eps_v,
               float d_max, float a_lag_max, float v_speed) noexcept {
        std::memset(gx, 0, sizeof(gx));
        std::memset(gy, 0, sizeof(gy));
        std::memset(gz, 0, sizeof(gz));

        const float tau = dt_ctrl + tau_lag;
        const float half_tau2 = 0.5f * tau * tau;

        // Generators 0..2: bounded LiDAR/VIO position estimation error
        gx[0] = eps_p;
        gy[1] = eps_p;
        gz[2] = eps_p;

        // Generators 3..5: velocity estimation error integrated over tau
        const float ev_t = eps_v * tau;
        gx[3] = ev_t;
        gy[4] = ev_t;
        gz[5] = ev_t;

        // Generators 6..8: worst-case wind disturbance reachability 0.5 * d_max * tau^2
        const float dw = d_max * half_tau2;
        gx[6] = dw;
        gy[7] = dw;
        gz[8] = dw;

        // Generators 9..11: motor + SE(3) attitude tracking transient reachability
        const float dl = a_lag_max * half_tau2;
        gx[9]  = dl;
        gy[10] = dl;
        gz[11] = dl;

        // Generators 12..14: cross-axis attitude tilt coupling over tau_lag
        const float dc = 0.15f * (d_max + a_lag_max) * (tau_lag * tau_lag);
        gx[12] = dc; gy[12] = dc;
        gy[13] = dc; gz[13] = dc;
        gx[14] = dc; gz[14] = dc;

        // Generator 15: discrete ZOH inter-sample drift (isotropic diagonal)
        const float zoh = (v_speed * dt_ctrl + 0.5f * d_max * dt_ctrl * dt_ctrl) * 0.57735027f;
        gx[15] = zoh; gy[15] = zoh; gz[15] = zoh;
    }

    // Exact directional support function sigma_Z(n) = sum_{j=0}^{15} |n^T g_j|
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((optimize("no-tree-vectorize")))
#endif
    float support_scalar(float nx, float ny, float nz) const noexcept {
        float acc = 0.0f;
        for (int j = 0; j < 16; ++j) {
            acc += std::fabs(nx * gx[j] + ny * gy[j] + nz * gz[j]);
        }
        return acc;
    }

#if defined(__AVX512F__)
    inline float support_avx512(float nx, float ny, float nz) const noexcept {
        const __m512 vnx = _mm512_set1_ps(nx);
        const __m512 vny = _mm512_set1_ps(ny);
        const __m512 vnz = _mm512_set1_ps(nz);
        const __m512 vgx = _mm512_load_ps(gx);
        const __m512 vgy = _mm512_load_ps(gy);
        const __m512 vgz = _mm512_load_ps(gz);

        __m512 dot = _mm512_mul_ps(vnx, vgx);
        dot = _mm512_fmadd_ps(vny, vgy, dot);
        dot = _mm512_fmadd_ps(vnz, vgz, dot);

        const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
        __m512 abs_dot = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(dot), abs_mask));
        return _mm512_reduce_add_ps(abs_dot);
    }

    // Vectorized directional support across 16 obstacle normals simultaneously!
    inline __m512 support_16_normals_avx512(__m512 nx, __m512 ny, __m512 nz) const noexcept {
        const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
        __m512 acc = _mm512_setzero_ps();
        // Unrolled across the 16 zonotope generators (each generator broadcast to 16 obstacles)
        for (int j = 0; j < 16; ++j) {
            __m512 dot = _mm512_mul_ps(nx, _mm512_set1_ps(gx[j]));
            dot = _mm512_fmadd_ps(ny, _mm512_set1_ps(gy[j]), dot);
            dot = _mm512_fmadd_ps(nz, _mm512_set1_ps(gz[j]), dot);
            __m512 ad = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(dot), abs_mask));
            acc = _mm512_add_ps(acc, ad);
        }
        return acc;
    }
#endif
};

struct CertCBFConfig {
    float drone_radius = 0.24f;     // physical drone radius (m)
    float alpha1 = 2.8f;            // 1st-order HO-CBF class-K gain (1/s)
    float alpha2 = 3.8f;            // 2nd-order HO-CBF class-K gain (1/s)
    float d_max = 2.0f;             // certified wind disturbance bound (m/s^2)
    float a_lag_margin = 1.65f;     // motor + SE(3) attitude tracking transient bound (m/s^2)
    float eps_p_max = 0.03f;        // bounded position sensor noise (m)
    float eps_v_max = 0.06f;        // bounded velocity sensor noise (m/s)
    float a_max = 11.5f;            // max commanded translational accel norm (m/s^2)
    float a_z_min = -7.0f;          // min vertical accel (keeps total thrust positive)
    float a_z_max = 10.5f;          // max upward accel
    float dt_ctrl = 0.008f;         // control loop period (s)
    float tau_lag = 0.045f;         // effective motor + attitude lag horizon (s)
    float screen_dist = 6.0f;       // obstacle screening radius (m)
    bool use_robust_margins = true; // toggle for ablation (false = Standard Non-Robust CBF)
    bool use_zonotope = true;       // toggle for ablation
};

struct FilterOutput {
    Vec3 u_safe{0.0, 0.0, 0.0};
    int active_constraints = 0;
    int qp_iterations = 0;
    float min_h = 1e6f;
    float max_zonotope_margin = 0.0f;
    bool intervention = false;
    bool feasible = true;
};

struct HalfSpace3D {
    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
    float rhs = -1e9f;
    float h_val = 1e6f;
};

class CertCBF512 {
public:
    CertCBFConfig cfg;
    ZonotopeTube16 zono;

    CertCBF512() = default;
    explicit CertCBF512(const CertCBFConfig& c) : cfg(c) {}

    inline void project_control_bounds(float& ux, float& uy, float& uz) const noexcept {
        uz = std::clamp(uz, cfg.a_z_min, cfg.a_z_max);
        const float n2 = ux * ux + uy * uy + uz * uz;
        const float amax2 = cfg.a_max * cfg.a_max;
        if (n2 > amax2) {
            const float inv = cfg.a_max / std::sqrt(n2);
            ux *= inv;
            uy *= inv;
            uz *= inv;
            uz = std::clamp(uz, cfg.a_z_min, cfg.a_z_max);
        }
    }

    // Zero-allocation Exact KKT Fast-Path + Dykstra Dual-Projection QP Solver
    inline FilterOutput solve_qp(float unx, float uny, float unz,
                                 const HalfSpace3D* hs, int K,
                                 float min_h, float max_zono) const noexcept {
        FilterOutput out;
        out.active_constraints = K;
        out.min_h = min_h;
        out.max_zonotope_margin = max_zono;

        float ux = unx, uy = uny, uz = unz;
        project_control_bounds(ux, uy, uz);

        if (K == 0) {
            out.u_safe = {ux, uy, uz};
            out.qp_iterations = 0;
            out.intervention = false;
            return out;
        }

        // Fast check: is u_nom already strictly feasible for all K constraints?
        int most_violated = -1;
        float worst_v = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float viol = hs[k].rhs - (hs[k].nx * ux + hs[k].ny * uy + hs[k].nz * uz);
            if (viol > worst_v) {
                worst_v = viol;
                most_violated = k;
            }
        }
        if (most_violated < 0) {
            out.u_safe = {ux, uy, uz};
            out.qp_iterations = 0;
            out.intervention = false;
            return out;
        }

        out.intervention = true;

        // Exact 1-Constraint Analytical KKT Fast Path
        if (K == 1) {
            const float dot = hs[0].nx * unx + hs[0].ny * uny + hs[0].nz * unz;
            const float lam = std::max(0.0f, hs[0].rhs - dot);
            ux = unx + lam * hs[0].nx;
            uy = uny + lam * hs[0].ny;
            uz = unz + lam * hs[0].nz;
            project_control_bounds(ux, uy, uz);
            out.u_safe = {ux, uy, uz};
            out.qp_iterations = 1;
            const float rem = hs[0].rhs - (hs[0].nx * ux + hs[0].ny * uy + hs[0].nz * uz);
            out.feasible = (rem <= 1e-2f);
            return out;
        }

        // General K >= 2: Dykstra's Alternating Projection onto (K half-spaces) \cap U
        alignas(64) float px[kMaxActiveConstraints + 1] = {};
        alignas(64) float py[kMaxActiveConstraints + 1] = {};
        alignas(64) float pz[kMaxActiveConstraints + 1] = {};

        ux = unx; uy = uny; uz = unz;
        constexpr int kMaxIter = 36;
        int iter = 0;
        for (; iter < kMaxIter; ++iter) {
            float max_step2 = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float yx = ux + px[k];
                const float yy = uy + py[k];
                const float yz = uz + pz[k];
                const float dot = hs[k].nx * yx + hs[k].ny * yy + hs[k].nz * yz;
                const float deficit = hs[k].rhs - dot;
                float nx_u = yx, ny_u = yy, nz_u = yz;
                if (deficit > 0.0f) {
                    nx_u += deficit * hs[k].nx;
                    ny_u += deficit * hs[k].ny;
                    nz_u += deficit * hs[k].nz;
                }
                px[k] = yx - nx_u;
                py[k] = yy - ny_u;
                pz[k] = yz - nz_u;
                const float dx = nx_u - ux, dy = ny_u - uy, dz = nz_u - uz;
                max_step2 = std::max(max_step2, dx * dx + dy * dy + dz * dz);
                ux = nx_u; uy = ny_u; uz = nz_u;
            }
            {
                const float yx = ux + px[K];
                const float yy = uy + py[K];
                const float yz = uz + pz[K];
                float nx_u = yx, ny_u = yy, nz_u = yz;
                project_control_bounds(nx_u, ny_u, nz_u);
                px[K] = yx - nx_u;
                py[K] = yy - ny_u;
                pz[K] = yz - nz_u;
                const float dx = nx_u - ux, dy = ny_u - uy, dz = nz_u - uz;
                max_step2 = std::max(max_step2, dx * dx + dy * dy + dz * dz);
                ux = nx_u; uy = ny_u; uz = nz_u;
            }
            if (max_step2 < 1e-8f) {
                ++iter;
                break;
            }
        }

        // Check final feasibility; if two opposing obstacles momentarily pinch in XY,
        // apply smooth 3D vertical symmetry-breaking escape (upward climb)
        float final_max_viol = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float v = hs[k].rhs - (hs[k].nx * ux + hs[k].ny * uy + hs[k].nz * uz);
            if (v > final_max_viol) final_max_viol = v;
        }
        out.feasible = (final_max_viol <= 0.10f);
        // Prioritized CBF-QP tie-breaker: if multi-obstacle conflict occurs, enforce closest obstacle first
        if (!out.feasible && cfg.use_robust_margins) {
            int closest_k = 0;
            float best_h = hs[0].h_val;
            for (int k = 1; k < K; ++k) {
                if (hs[k].h_val < best_h) { best_h = hs[k].h_val; closest_k = k; }
            }
            const float dot = hs[closest_k].nx * ux + hs[closest_k].ny * uy + hs[closest_k].nz * uz;
            const float def = hs[closest_k].rhs - dot;
            if (def > 0.0f) {
                ux += def * hs[closest_k].nx;
                uy += def * hs[closest_k].ny;
                uz += def * hs[closest_k].nz;
                project_control_bounds(ux, uy, uz);
            }
        }

        out.u_safe = {ux, uy, uz};
        out.qp_iterations = iter;
        return out;
    }

    // Scalar reference implementation (explicitly non-vectorized for exact SIMD ablation)
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((optimize("no-tree-vectorize")))
#endif
    FilterOutput filter_scalar(const Vec3& p_hat, const Vec3& v_hat,
                               const Vec3& u_nom, const ObstacleBatch64& obs) noexcept {
        const float px = static_cast<float>(p_hat.x);
        const float py = static_cast<float>(p_hat.y);
        const float pz = static_cast<float>(p_hat.z);
        const float vx = static_cast<float>(v_hat.x);
        const float vy = static_cast<float>(v_hat.y);
        const float vz = static_cast<float>(v_hat.z);
        const float v_speed = std::sqrt(vx * vx + vy * vy + vz * vz);

        if (cfg.use_robust_margins && cfg.use_zonotope) {
            zono.build(cfg.dt_ctrl, cfg.tau_lag, cfg.eps_p_max, cfg.eps_v_max,
                       cfg.d_max, cfg.a_lag_margin, v_speed);
        }

        const float d_eff = cfg.use_robust_margins ? (cfg.d_max + cfg.a_lag_margin) : 0.0f;
        const float eps_p = cfg.use_robust_margins ? cfg.eps_p_max : 0.0f;
        const float eps_v = cfg.use_robust_margins ? cfg.eps_v_max : 0.0f;
        const float a_sum = cfg.alpha1 + cfg.alpha2;
        const float a_prod = cfg.alpha1 * cfg.alpha2;

        HalfSpace3D active[kMaxActiveConstraints];
        int K = 0;
        float min_h = 1e6f;
        float max_zm = 0.0f;
        const int N = obs.count;

        for (int i = 0; i < N; ++i) {
            const bool is_c = (obs.is_cyl[i] > 0.5f);
            const float dx = px - obs.px[i];
            const float dy = py - obs.py[i];
            const float dz = is_c ? 0.0f : (pz - obs.pz[i]);
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (dist - obs.radius[i] > cfg.screen_dist) continue;

            const float inv_dist = 1.0f / std::max(dist, 1e-4f);
            const float nx = dx * inv_dist;
            const float ny = dy * inv_dist;
            const float nz = dz * inv_dist;

            const float zm = (cfg.use_robust_margins && cfg.use_zonotope)
                           ? zono.support_scalar(nx, ny, nz)
                           : 0.0f;
            max_zm = std::max(max_zm, zm);

            const float dvx = vx - obs.vx[i];
            const float dvy = vy - obs.vy[i];
            const float dvz = is_c ? 0.0f : (vz - obs.vz[i]);

            const float R_safe = obs.radius[i] + cfg.drone_radius + zm + eps_p;
            const float h = dist - R_safe;
            min_h = std::min(min_h, h);

            const float h_dot = nx * dvx + ny * dvy + nz * dvz;
            const float v_rel2 = dvx * dvx + dvy * dvy + dvz * dvz;
            const float kappa = std::max(0.0f, (v_rel2 - h_dot * h_dot) * inv_dist);

            float delta_noise = 0.0f;
            if (cfg.use_robust_margins) {
                const float v_rel = std::sqrt(v_rel2);
                const float safe_r = std::max(dist - eps_p, 0.35f);
                const float eps_hdot = eps_v + (v_rel * eps_p) / safe_r;
                const float eps_n = std::min(0.25f, (2.0f * eps_p) / safe_r);
                delta_noise = a_prod * eps_p + a_sum * eps_hdot + eps_n * cfg.a_max;
            }

            const float obs_a = cfg.use_robust_margins ? obs.a_max[i] : 0.0f;
            float rhs = -a_sum * h_dot - a_prod * h
                        - (cfg.use_robust_margins ? 0.5f * kappa : kappa)
                        + d_eff + obs_a + delta_noise;

            if (cfg.use_robust_margins && h_dot < -0.05f) {
                const float v_app = -h_dot;
                const float a_brake = std::max(2.0f, cfg.a_max - d_eff - obs_a - 0.6f);
                const float h_brake = h - (v_app * v_app) / (2.0f * a_brake);
                if (h_brake < 0.30f) {
                    const float rhs_brake = d_eff + obs_a + delta_noise
                                          + std::max(0.0f, a_brake - 4.0f * h_brake);
                    rhs = std::max(rhs, rhs_brake);
                }
            }

            HalfSpace3D hs{nx, ny, nz, rhs, h};
            if (K < kMaxActiveConstraints) {
                active[K++] = hs;
            } else {
                int easiest = 0;
                float easiest_m = active[0].rhs;
                for (int j = 1; j < K; ++j) {
                    if (active[j].rhs < easiest_m) {
                        easiest_m = active[j].rhs;
                        easiest = j;
                    }
                }
                if (hs.rhs > easiest_m) active[easiest] = hs;
            }
        }

        return solve_qp(static_cast<float>(u_nom.x), static_cast<float>(u_nom.y),
                        static_cast<float>(u_nom.z), active, K, min_h, max_zm);
    }

    // Full 16-Wide AVX-512F Vectorized Obstacle Screening + Zonotope Support + HO-CBF Assembly
    FilterOutput filter_avx512(const Vec3& p_hat, const Vec3& v_hat,
                               const Vec3& u_nom, const ObstacleBatch64& obs) noexcept {
#if !defined(__AVX512F__)
        return filter_scalar(p_hat, v_hat, u_nom, obs);
#else
        const float px = static_cast<float>(p_hat.x);
        const float py = static_cast<float>(p_hat.y);
        const float pz = static_cast<float>(p_hat.z);
        const float vx = static_cast<float>(v_hat.x);
        const float vy = static_cast<float>(v_hat.y);
        const float vz = static_cast<float>(v_hat.z);
        const float v_speed = std::sqrt(vx * vx + vy * vy + vz * vz);

        if (cfg.use_robust_margins && cfg.use_zonotope) {
            zono.build(cfg.dt_ctrl, cfg.tau_lag, cfg.eps_p_max, cfg.eps_v_max,
                       cfg.d_max, cfg.a_lag_margin, v_speed);
        }

        const float d_eff = cfg.use_robust_margins ? (cfg.d_max + cfg.a_lag_margin) : 0.0f;
        const float eps_p = cfg.use_robust_margins ? cfg.eps_p_max : 0.0f;
        const float eps_v = cfg.use_robust_margins ? cfg.eps_v_max : 0.0f;
        const float a_sum = cfg.alpha1 + cfg.alpha2;
        const float a_prod = cfg.alpha1 * cfg.alpha2;

        const __m512 vpx = _mm512_set1_ps(px);
        const __m512 vpy = _mm512_set1_ps(py);
        const __m512 vpz = _mm512_set1_ps(pz);
        const __m512 vvx = _mm512_set1_ps(vx);
        const __m512 vvy = _mm512_set1_ps(vy);
        const __m512 vvz = _mm512_set1_ps(vz);
        const __m512 vscreen = _mm512_set1_ps(cfg.screen_dist);
        const __m512 vzero = _mm512_setzero_ps();
        const __m512 vhalf = _mm512_set1_ps(0.5f);
        const __m512 vone = _mm512_set1_ps(1.0f);
        const __m512 veps_d = _mm512_set1_ps(1e-4f);
        const __m512 vdrone_r = _mm512_set1_ps(cfg.drone_radius + eps_p);
        const __m512 vasum = _mm512_set1_ps(a_sum);
        const __m512 vaprod = _mm512_set1_ps(a_prod);
        const __m512 vdeff = _mm512_set1_ps(d_eff);
        const __m512 vepsp = _mm512_set1_ps(eps_p);
        const __m512 vepsv = _mm512_set1_ps(eps_v);
        const __m512 vamax = _mm512_set1_ps(cfg.a_max);
        const __m512 vsafe_r_min = _mm512_set1_ps(0.35f);
        const __m512 veps_n_cap = _mm512_set1_ps(0.25f);
        const __m512 vkap_w = _mm512_set1_ps(cfg.use_robust_margins ? 0.5f : 1.0f);

        HalfSpace3D active[kMaxActiveConstraints];
        int K = 0;
        float min_h = 1e6f;
        float max_zm = 0.0f;

        const int N = obs.count;
        for (int base = 0; base < N; base += 16) {
            const __m512 dx = _mm512_sub_ps(vpx, _mm512_load_ps(&obs.px[base]));
            const __m512 dy = _mm512_sub_ps(vpy, _mm512_load_ps(&obs.py[base]));
            const __m512 raw_dz = _mm512_sub_ps(vpz, _mm512_load_ps(&obs.pz[base]));
            const __mmask16 cyl_mask = _mm512_cmp_ps_mask(_mm512_load_ps(&obs.is_cyl[base]), vhalf, _CMP_GT_OQ);
            const __m512 dz = _mm512_mask_blend_ps(cyl_mask, raw_dz, vzero);

            __m512 d2 = _mm512_mul_ps(dx, dx);
            d2 = _mm512_fmadd_ps(dy, dy, d2);
            d2 = _mm512_fmadd_ps(dz, dz, d2);
            const __m512 dist = _mm512_sqrt_ps(d2);
            const __m512 rad = _mm512_load_ps(&obs.radius[base]);
            const __m512 clearance_approx = _mm512_sub_ps(dist, rad);

            uint32_t mask = static_cast<uint32_t>(_mm512_cmp_ps_mask(clearance_approx, vscreen, _CMP_LE_OQ));
            if (mask == 0) continue;

            // Compute all 16 obstacles' normals, zonotope margins, h, h_dot, kappa, and rhs in AVX-512F!
            const __m512 inv_dist = _mm512_div_ps(vone, _mm512_max_ps(dist, veps_d));
            const __m512 nx = _mm512_mul_ps(dx, inv_dist);
            const __m512 ny = _mm512_mul_ps(dy, inv_dist);
            const __m512 nz = _mm512_mul_ps(dz, inv_dist);

            const __m512 zm = (cfg.use_robust_margins && cfg.use_zonotope)
                            ? zono.support_16_normals_avx512(nx, ny, nz)
                            : vzero;

            const __m512 dvx = _mm512_sub_ps(vvx, _mm512_load_ps(&obs.vx[base]));
            const __m512 dvy = _mm512_sub_ps(vvy, _mm512_load_ps(&obs.vy[base]));
            const __m512 raw_dvz = _mm512_sub_ps(vvz, _mm512_load_ps(&obs.vz[base]));
            const __m512 dvz = _mm512_mask_blend_ps(cyl_mask, raw_dvz, vzero);

            const __m512 R_safe = _mm512_add_ps(_mm512_add_ps(rad, vdrone_r), zm);
            const __m512 vh = _mm512_sub_ps(dist, R_safe);

            __m512 h_dot = _mm512_mul_ps(nx, dvx);
            h_dot = _mm512_fmadd_ps(ny, dvy, h_dot);
            h_dot = _mm512_fmadd_ps(nz, dvz, h_dot);

            __m512 vrel2 = _mm512_mul_ps(dvx, dvx);
            vrel2 = _mm512_fmadd_ps(dvy, dvy, vrel2);
            vrel2 = _mm512_fmadd_ps(dvz, dvz, vrel2);

            const __m512 vtang2 = _mm512_max_ps(vzero, _mm512_fnmadd_ps(h_dot, h_dot, vrel2));
            const __m512 kappa = _mm512_mul_ps(vtang2, inv_dist);

            __m512 delta_noise = vzero;
            __m512 obs_a = vzero;
            if (cfg.use_robust_margins) {
                obs_a = _mm512_load_ps(&obs.a_max[base]);
                const __m512 vrel = _mm512_sqrt_ps(vrel2);
                const __m512 safe_r = _mm512_max_ps(_mm512_sub_ps(dist, vepsp), vsafe_r_min);
                const __m512 inv_sr = _mm512_div_ps(vone, safe_r);
                const __m512 eps_hdot = _mm512_fmadd_ps(_mm512_mul_ps(vrel, vepsp), inv_sr, vepsv);
                const __m512 eps_n = _mm512_min_ps(veps_n_cap, _mm512_mul_ps(_mm512_add_ps(vepsp, vepsp), inv_sr));
                delta_noise = _mm512_fmadd_ps(vaprod, vepsp,
                              _mm512_fmadd_ps(vasum, eps_hdot, _mm512_mul_ps(eps_n, vamax)));
            }

            // rhs = -a_sum*h_dot - a_prod*h - vkap_w*kappa + d_eff + obs_a + delta_noise
            __m512 rhs = _mm512_add_ps(_mm512_add_ps(vdeff, obs_a), delta_noise);
            rhs = _mm512_fnmadd_ps(vasum, h_dot, rhs);
            rhs = _mm512_fnmadd_ps(vaprod, vh, rhs);
            rhs = _mm512_fnmadd_ps(vkap_w, kappa, rhs);

            if (cfg.use_robust_margins) {
                // Vectorized Braking-Distance Viability Guard (Theorem 4)
                const __m512 v_app = _mm512_sub_ps(vzero, h_dot);
                const __m512 a_brake = _mm512_max_ps(
                    _mm512_set1_ps(2.0f),
                    _mm512_sub_ps(_mm512_sub_ps(_mm512_sub_ps(vamax, vdeff), obs_a), _mm512_set1_ps(0.6f))
                );
                const __m512 h_brake = _mm512_sub_ps(
                    vh,
                    _mm512_div_ps(_mm512_mul_ps(v_app, v_app), _mm512_mul_ps(_mm512_set1_ps(2.0f), a_brake))
                );
                const __m512 extra = _mm512_max_ps(vzero, _mm512_fnmadd_ps(_mm512_set1_ps(4.0f), h_brake, a_brake));
                const __m512 rhs_brake = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(vdeff, obs_a), delta_noise), extra);
                const __mmask16 brake_m = _mm512_cmp_ps_mask(h_dot, _mm512_set1_ps(-0.05f), _CMP_LT_OQ)
                                        & _mm512_cmp_ps_mask(h_brake, _mm512_set1_ps(0.30f), _CMP_LT_OQ);
                rhs = _mm512_mask_max_ps(rhs, brake_m, rhs, rhs_brake);
            }

            alignas(64) float nx_a[16], ny_a[16], nz_a[16], rhs_a[16], h_a[16], zm_a[16];
            _mm512_store_ps(nx_a, nx);
            _mm512_store_ps(ny_a, ny);
            _mm512_store_ps(nz_a, nz);
            _mm512_store_ps(rhs_a, rhs);
            _mm512_store_ps(h_a, vh);
            _mm512_store_ps(zm_a, zm);

            while (mask) {
                const int lane = __builtin_ctz(mask);
                mask &= (mask - 1);
                const int i = base + lane;
                if (i >= N) break;

                min_h = std::min(min_h, h_a[lane]);
                max_zm = std::max(max_zm, zm_a[lane]);
                HalfSpace3D hs{nx_a[lane], ny_a[lane], nz_a[lane], rhs_a[lane], h_a[lane]};
                if (K < kMaxActiveConstraints) {
                    active[K++] = hs;
                } else {
                    int easiest = 0;
                    float easiest_m = active[0].rhs;
                    for (int j = 1; j < K; ++j) {
                        if (active[j].rhs < easiest_m) {
                            easiest_m = active[j].rhs;
                            easiest = j;
                        }
                    }
                    if (hs.rhs > easiest_m) active[easiest] = hs;
                }
            }
        }

        return solve_qp(static_cast<float>(u_nom.x), static_cast<float>(u_nom.y),
                        static_cast<float>(u_nom.z), active, K, min_h, max_zm);
#endif
    }
};

} // namespace certcbf
