#pragma once
// ============================================================================
// quadrotor_6dof.hpp — High-Fidelity Deterministic C++20 6-DOF Quadrotor Engine
// ============================================================================
// Features:
//  - Full 6-DOF rigid-body dynamics with unit quaternion attitude (SO(3))
//  - Exact X-configuration rotor mixer, 1st-order motor lag, thrust saturation
//  - Linear + quadratic aerodynamic drag
//  - Continuous-to-discrete MIL-F-8785C Dryden wind turbulence + gust bursts
//  - Bounded IMU/LiDAR/VIO position & velocity estimation noise
//  - Static & dynamic moving obstacles (spheres/vertical cylinders)
//  - SE(3) Geometric Tracking Controller (Lee, Leok, McClamroch 2010)
//  - Real ETH Zurich EuRoC MAV CSV ground-truth trajectory ingestion
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace certcbf {

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;

    constexpr Vec3() = default;
    constexpr Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}

    constexpr Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator-() const { return {-x, -y, -z}; }
    constexpr Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }

    double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    double norm2() const { return x * x + y * y + z * z; }
    double norm() const { return std::sqrt(norm2()); }
    Vec3 normalized(double eps = 1e-12) const {
        double n = norm();
        return (n > eps) ? (*this / n) : Vec3{0.0, 0.0, 1.0};
    }
};

inline constexpr Vec3 operator*(double s, const Vec3& v) { return v * s; }

struct Quat {
    double w = 1.0, x = 0.0, y = 0.0, z = 0.0;

    void normalize() {
        double n = std::sqrt(w * w + x * x + y * y + z * z);
        if (n > 1e-15) {
            w /= n; x /= n; y /= n; z /= n;
        } else {
            w = 1.0; x = y = z = 0.0;
        }
    }

    // Rotate body vector into world frame: v_w = R(q) * v_b
    Vec3 rotate_body_to_world(const Vec3& v) const {
        double r00 = 1.0 - 2.0 * (y * y + z * z);
        double r01 = 2.0 * (x * y - z * w);
        double r02 = 2.0 * (x * z + y * w);
        double r10 = 2.0 * (x * y + z * w);
        double r11 = 1.0 - 2.0 * (x * x + z * z);
        double r12 = 2.0 * (y * z - x * w);
        double r20 = 2.0 * (x * z - y * w);
        double r21 = 2.0 * (y * z + x * w);
        double r22 = 1.0 - 2.0 * (x * x + y * y);
        return {
            r00 * v.x + r01 * v.y + r02 * v.z,
            r10 * v.x + r11 * v.y + r12 * v.z,
            r20 * v.x + r21 * v.y + r22 * v.z
        };
    }

    // World body z-axis (thrust direction in world frame)
    Vec3 body_z_world() const {
        return {
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y)
        };
    }

    // Full 3x3 rotation matrix R(q) row-major
    std::array<double, 9> to_rot_matrix() const {
        return {
            1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
            2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)
        };
    }
};

// Deterministic xoshiro256** PRNG for 100% reproducible simulations
class FastRng {
public:
    explicit FastRng(uint64_t seed = 0xC3CBF512ULL) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s_[i] = z ^ (z >> 31);
        }
    }

    uint64_t next_u64() {
        const uint64_t result = rotl(s_[1] * 5, 7) * 9;
        const uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0]; s_[3] ^= s_[1]; s_[1] ^= s_[2]; s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }

    double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double uniform(double lo, double hi) { return lo + (hi - lo) * uniform01(); }

    double normal() {
        double u1 = std::max(1e-12, uniform01());
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }

    // Uniform sample inside 3D ball of radius R
    Vec3 ball3d(double radius) {
        Vec3 v{normal(), normal(), normal()};
        double n = v.norm();
        if (n < 1e-12) return {0.0, 0.0, 0.0};
        double r = radius * std::cbrt(uniform01());
        return v * (r / n);
    }

private:
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t s_[4];
};

struct QuadParams {
    double mass = 1.2;              // kg
    double g = 9.81;                // m/s^2
    double arm_len = 0.22;          // m (L)
    double k_tau = 0.016;           // m (yaw torque per N thrust)
    Vec3 J = {0.012, 0.012, 0.022}; // kg*m^2 principal inertia
    double tau_motor = 0.015;       // s (15 ms 1st-order motor lag)
    double T_min = 0.20;            // N per rotor
    double T_max = 8.50;            // N per rotor (total 34.0 N, TWR ~ 2.89)
    double c_drag1 = 0.08;          // linear aerodynamic drag N/(m/s)
    double c_drag2 = 0.02;          // quadratic aerodynamic drag N/(m/s)^2
    double drone_radius = 0.24;     // m physical bounding radius (with props)
};

struct QuadState {
    Vec3 p{0.0, 0.0, 1.0};
    Vec3 v{0.0, 0.0, 0.0};
    Quat q{1.0, 0.0, 0.0, 0.0};
    Vec3 omega{0.0, 0.0, 0.0};
    std::array<double, 4> thrust = {2.943, 2.943, 2.943, 2.943}; // hover = mg/4
};

struct Obstacle {
    Vec3 p{0.0, 0.0, 0.0};
    Vec3 v{0.0, 0.0, 0.0};
    Vec3 a{0.0, 0.0, 0.0};       // current acceleration
    double radius = 0.4;         // obstacle physical radius (m)
    double a_max = 0.5;          // known acceleration bound (m/s^2)
    bool is_cylinder = false;    // if true, infinite vertical pillar along Z
    // Optional oscillation/patrol bounds
    Vec3 p_origin{0.0, 0.0, 0.0};
    Vec3 patrol_amp{0.0, 0.0, 0.0};
    double patrol_freq = 0.0;
    double patrol_phase = 0.0;

    void update(double t) {
        if (patrol_freq > 1e-9) {
            double w = patrol_freq;
            double s = std::sin(w * t + patrol_phase);
            double c = std::cos(w * t + patrol_phase);
            p = p_origin + patrol_amp * s;
            v = patrol_amp * (w * c);
            a = patrol_amp * (-w * w * s);
        } else {
            p = p_origin + v * t;
            a = {0.0, 0.0, 0.0};
        }
    }
};

// Realistic MIL-F-8785C Dryden wind turbulence + optional adversarial gust pulse
class DrydenWindModel {
public:
    double sigma_u = 0.8;     // turbulence intensity m/s^2 equivalent
    double L_u = 2.0;         // spatial turbulence scale (m)
    double V_air = 3.0;       // nominal airspeed (m/s)
    double d_max = 2.0;       // certified disturbance acceleration bound (m/s^2)
    bool adversarial_burst = false;
    double burst_start = 2.0;
    double burst_duration = 1.5;
    Vec3 burst_dir{1.0, 0.0, 0.0};
    double burst_mag = 2.0;   // m/s^2

    Vec3 state_{0.0, 0.0, 0.0};

    void reset() { state_ = {0.0, 0.0, 0.0}; }

    // Advance 1st-order Dryden forming filter & return bounded wind accel d(t)
    Vec3 step(double t, double dt, FastRng& rng, double clamp_mag) {
        double tau = std::max(0.15, L_u / std::max(1.0, V_air));
        double alpha = std::exp(-dt / tau);
        double gain = sigma_u * std::sqrt(std::max(0.0, 1.0 - alpha * alpha));
        state_.x = alpha * state_.x + gain * rng.normal();
        state_.y = alpha * state_.y + gain * rng.normal();
        state_.z = alpha * state_.z + 0.6 * gain * rng.normal();

        Vec3 d = state_;
        if (adversarial_burst && t >= burst_start && t <= burst_start + burst_duration) {
            d += burst_dir.normalized() * burst_mag;
        }
        double n = d.norm();
        if (clamp_mag > 0.0 && n > clamp_mag) {
            d = d * (clamp_mag / n);
        }
        return d;
    }
};

struct SensorNoiseModel {
    double eps_p_max = 0.03; // m (3 cm bounded LiDAR/VIO position noise)
    double eps_v_max = 0.06; // m/s (6 cm/s bounded IMU/VIO velocity noise)

    void measure(const QuadState& true_st, FastRng& rng, Vec3& p_hat, Vec3& v_hat) const {
        p_hat = true_st.p + rng.ball3d(eps_p_max);
        v_hat = true_st.v + rng.ball3d(eps_v_max);
    }
};

// SE(3) Geometric Attitude + Motor Allocation Controller (Lee et al. 2010)
class GeometricController {
public:
    double k_p = 6.5;
    double k_v = 4.2;
    double k_R = 1.65;
    double k_omega = 0.28;

    // Nominal desired world acceleration (without gravity)
    Vec3 nominal_accel(const Vec3& p_hat, const Vec3& v_hat,
                       const Vec3& p_ref, const Vec3& v_ref, const Vec3& a_ref,
                       double a_max_norm = 9.0) const {
        Vec3 e_p = p_ref - p_hat;
        Vec3 e_v = v_ref - v_hat;
        Vec3 a_cmd = a_ref + k_p * e_p + k_v * e_v;
        double n = a_cmd.norm();
        if (n > a_max_norm) a_cmd = a_cmd * (a_max_norm / n);
        return a_cmd;
    }

    // Map desired world-frame acceleration a_cmd (excl. gravity) to 4 rotor thrusts
    std::array<double, 4> accel_to_rotors(const QuadState& st, const QuadParams& prm,
                                          const Vec3& a_cmd, double yaw_des = 0.0) const {
        // Desired thrust vector in world frame
        Vec3 f_des = prm.mass * (a_cmd + Vec3{0.0, 0.0, prm.g});
        // Prevent inverted/negative thrust commands
        if (f_des.z < 1.5) f_des.z = 1.5;

        double f_norm = f_des.norm();
        Vec3 b3_des = f_des / std::max(1e-6, f_norm);

        // Clamp max tilt angle to 55 deg for aggressive yet controllable flight
        const double min_b3z = std::cos(55.0 * 3.14159265358979323846 / 180.0);
        if (b3_des.z < min_b3z) {
            double xy = std::sqrt(b3_des.x * b3_des.x + b3_des.y * b3_des.y);
            double scale = std::sqrt(1.0 - min_b3z * min_b3z) / std::max(1e-6, xy);
            b3_des.x *= scale;
            b3_des.y *= scale;
            b3_des.z = min_b3z;
        }

        Vec3 b1_c{std::cos(yaw_des), std::sin(yaw_des), 0.0};
        Vec3 b2_des = b3_des.cross(b1_c).normalized();
        Vec3 b1_des = b2_des.cross(b3_des);

        // Current rotation matrix R
        auto R = st.q.to_rot_matrix();
        // R_des columns = [b1_des, b2_des, b3_des]
        double Rd[9] = {
            b1_des.x, b2_des.x, b3_des.x,
            b1_des.y, b2_des.y, b3_des.y,
            b1_des.z, b2_des.z, b3_des.z
        };

        // Compute M = R_des^T * R
        double M[9];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                M[3 * i + j] = Rd[0 * 3 + i] * R[0 * 3 + j]
                             + Rd[1 * 3 + i] * R[1 * 3 + j]
                             + Rd[2 * 3 + i] * R[2 * 3 + j];
            }
        }
        // Attitude error e_R = 0.5 * (M - M^T)^vee
        Vec3 e_R{
            0.5 * (M[7] - M[5]),
            0.5 * (M[2] - M[6]),
            0.5 * (M[3] - M[1])
        };

        Vec3 Jw{prm.J.x * st.omega.x, prm.J.y * st.omega.y, prm.J.z * st.omega.z};
        Vec3 tau = -k_R * e_R - k_omega * st.omega + st.omega.cross(Jw);

        // Project desired thrust onto current body z-axis
        Vec3 b3 = st.q.body_z_world();
        double F_total = std::clamp(f_des.dot(b3), 4.0 * prm.T_min, 4.0 * prm.T_max);

        // X-configuration mixer:
        //  F = T1 + T2 + T3 + T4
        //  tau_x = (L/sqrt(2)) * ( T1 - T2 - T3 + T4 )
        //  tau_y = (L/sqrt(2)) * ( -T1 - T2 + T3 + T4 )
        //  tau_z = k_tau * ( -T1 + T2 - T3 + T4 )
        double c_xy = 1.0 / (2.0 * std::sqrt(2.0) * prm.arm_len);
        double c_z  = 1.0 / (4.0 * prm.k_tau);
        double f4 = 0.25 * F_total;

        std::array<double, 4> T_cmd = {
            f4 + c_xy * tau.x - c_xy * tau.y - c_z * tau.z,
            f4 - c_xy * tau.x - c_xy * tau.y + c_z * tau.z,
            f4 - c_xy * tau.x + c_xy * tau.y - c_z * tau.z,
            f4 + c_xy * tau.x + c_xy * tau.y + c_z * tau.z
        };
        for (double& ti : T_cmd) {
            ti = std::clamp(ti, prm.T_min, prm.T_max);
        }
        return T_cmd;
    }
};

// Advance 6-DOF quadrotor physics by dt using RK4 with quaternion renormalization
inline void step_quadrotor_rk4(QuadState& st, const QuadParams& prm,
                               const std::array<double, 4>& T_cmd,
                               const Vec3& d_wind, double dt) {
    auto deriv = [&](const QuadState& s) -> QuadState {
        QuadState ds;
        // Motor lag
        for (int i = 0; i < 4; ++i) {
            double tc = std::clamp(T_cmd[i], prm.T_min, prm.T_max);
            ds.thrust[i] = (tc - s.thrust[i]) / prm.tau_motor;
        }
        double F = s.thrust[0] + s.thrust[1] + s.thrust[2] + s.thrust[3];
        double arm_eff = prm.arm_len * 0.7071067811865475244;
        Vec3 tau{
            arm_eff * (s.thrust[0] - s.thrust[1] - s.thrust[2] + s.thrust[3]),
            arm_eff * (-s.thrust[0] - s.thrust[1] + s.thrust[2] + s.thrust[3]),
            prm.k_tau * (-s.thrust[0] + s.thrust[1] - s.thrust[2] + s.thrust[3])
        };

        Vec3 b3 = s.q.body_z_world();
        double v_norm = s.v.norm();
        Vec3 F_drag = -(prm.c_drag1 + prm.c_drag2 * v_norm) * s.v;

        ds.p = s.v;
        ds.v = (b3 * (F / prm.mass)) + Vec3{0.0, 0.0, -prm.g} + (F_drag / prm.mass) + d_wind;

        // Quaternion kinematics: q_dot = 0.5 * q (*) [0, omega]
        ds.q.w = 0.5 * (-s.q.x * s.omega.x - s.q.y * s.omega.y - s.q.z * s.omega.z);
        ds.q.x = 0.5 * ( s.q.w * s.omega.x + s.q.y * s.omega.z - s.q.z * s.omega.y);
        ds.q.y = 0.5 * ( s.q.w * s.omega.y - s.q.x * s.omega.z + s.q.z * s.omega.x);
        ds.q.z = 0.5 * ( s.q.w * s.omega.z + s.q.x * s.omega.y - s.q.y * s.omega.x);

        // Rigid-body Euler equations
        Vec3 Jw{prm.J.x * s.omega.x, prm.J.y * s.omega.y, prm.J.z * s.omega.z};
        Vec3 wxJw = s.omega.cross(Jw);
        ds.omega = {
            (tau.x - wxJw.x) / prm.J.x,
            (tau.y - wxJw.y) / prm.J.y,
            (tau.z - wxJw.z) / prm.J.z
        };
        return ds;
    };

    auto add_scaled = [](const QuadState& a, const QuadState& b, double h) -> QuadState {
        QuadState out;
        out.p = a.p + b.p * h;
        out.v = a.v + b.v * h;
        out.q = {a.q.w + b.q.w * h, a.q.x + b.q.x * h, a.q.y + b.q.y * h, a.q.z + b.q.z * h};
        out.omega = a.omega + b.omega * h;
        for (int i = 0; i < 4; ++i) out.thrust[i] = a.thrust[i] + b.thrust[i] * h;
        return out;
    };

    QuadState k1 = deriv(st);
    QuadState k2 = deriv(add_scaled(st, k1, 0.5 * dt));
    QuadState k3 = deriv(add_scaled(st, k2, 0.5 * dt));
    QuadState k4 = deriv(add_scaled(st, k3, dt));

    st.p += (k1.p + 2.0 * k2.p + 2.0 * k3.p + k4.p) * (dt / 6.0);
    st.v += (k1.v + 2.0 * k2.v + 2.0 * k3.v + k4.v) * (dt / 6.0);
    st.q.w += (k1.q.w + 2.0 * k2.q.w + 2.0 * k3.q.w + k4.q.w) * (dt / 6.0);
    st.q.x += (k1.q.x + 2.0 * k2.q.x + 2.0 * k3.q.x + k4.q.x) * (dt / 6.0);
    st.q.y += (k1.q.y + 2.0 * k2.q.y + 2.0 * k3.q.y + k4.q.y) * (dt / 6.0);
    st.q.z += (k1.q.z + 2.0 * k2.q.z + 2.0 * k3.q.z + k4.q.z) * (dt / 6.0);
    st.q.normalize();
    st.omega += (k1.omega + 2.0 * k2.omega + 2.0 * k3.omega + k4.omega) * (dt / 6.0);
    for (int i = 0; i < 4; ++i) {
        st.thrust[i] += (k1.thrust[i] + 2.0 * k2.thrust[i] + 2.0 * k3.thrust[i] + k4.thrust[i]) * (dt / 6.0);
        st.thrust[i] = std::clamp(st.thrust[i], prm.T_min, prm.T_max);
    }
}

// Compute exact physical clearance (surface-to-surface distance; < 0 means collision)
inline double obstacle_clearance(const Vec3& p, double drone_radius, const Obstacle& obs) {
    double dx = p.x - obs.p.x;
    double dy = p.y - obs.p.y;
    double dz = obs.is_cylinder ? 0.0 : (p.z - obs.p.z);
    return std::sqrt(dx * dx + dy * dy + dz * dz) - (obs.radius + drone_radius);
}

// Real ETH Zurich EuRoC MAV Ground-Truth Trajectory Loader
struct RefSample {
    double t = 0.0;
    Vec3 p{0.0, 0.0, 0.0};
    Vec3 v{0.0, 0.0, 0.0};
    Vec3 a{0.0, 0.0, 0.0};
};

class EurocTrajectory {
public:
    std::vector<RefSample> samples;

    bool load_csv(const std::string& path, double time_scale = 1.0) {
        samples.clear();
        std::ifstream fin(path);
        if (!fin.is_open()) return false;
        std::string line;
        double t0 = -1.0;
        while (std::getline(fin, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::stringstream ss(line);
            std::string tok;
            double vals[11] = {0.0};
            int idx = 0;
            while (idx < 11 && std::getline(ss, tok, ',')) {
                vals[idx++] = std::stod(tok);
            }
            if (idx < 11) continue;
            double t_ns = vals[0];
            if (t0 < 0.0) t0 = t_ns;
            RefSample s;
            s.t = ((t_ns - t0) * 1e-9) / time_scale;
            s.p = {vals[1], vals[2], vals[3]};
            s.v = {vals[8] * time_scale, vals[9] * time_scale, vals[10] * time_scale};
            samples.push_back(s);
        }
        // Central-difference acceleration estimate
        for (size_t i = 1; i + 1 < samples.size(); ++i) {
            double dt = std::max(1e-4, samples[i + 1].t - samples[i - 1].t);
            samples[i].a = (samples[i + 1].v - samples[i - 1].v) / dt;
        }
        return !samples.empty();
    }

    RefSample eval(double t) const {
        if (samples.empty()) return {};
        if (t <= samples.front().t) return samples.front();
        if (t >= samples.back().t) return samples.back();
        auto it = std::lower_bound(samples.begin(), samples.end(), t,
            [](const RefSample& s, double val) { return s.t < val; });
        size_t i1 = static_cast<size_t>(it - samples.begin());
        size_t i0 = (i1 > 0) ? (i1 - 1) : 0;
        double dt = std::max(1e-9, samples[i1].t - samples[i0].t);
        double w = (t - samples[i0].t) / dt;
        RefSample out;
        out.t = t;
        out.p = samples[i0].p * (1.0 - w) + samples[i1].p * w;
        out.v = samples[i0].v * (1.0 - w) + samples[i1].v * w;
        out.a = samples[i0].a * (1.0 - w) + samples[i1].a * w;
        return out;
    }
};

} // namespace certcbf
