// ============================================================================
// benchmark_suite.cpp — 10,000-Episode 6-DOF Adversarial Stress Test,
//                       Out-of-Certification Gust Sweep, perf_event_open
//                       Latency Benchmark, and 3D Replay Exporter
// ============================================================================

#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "baselines.hpp"
#include "certcbf512.hpp"
#include "quadrotor_6dof.hpp"

using namespace certcbf;

enum class ControllerKind : int {
    Nominal = 0,
    APF = 1,
    StandardCBF = 2,
    NMPC = 3,
    CertCBF512 = 4
};

static const char* kControllerNames[5] = {
    "Nominal_SE3_PID",
    "APF_Khatib",
    "Standard_CBF_NonRobust",
    "Nonlinear_MPC",
    "CertCBF_512_AVX512"
};

enum class ScenarioFamily : int {
    EurocRoom = 0,
    TightCorridor = 1,
    DynamicObstacles = 2,
    AdversarialGust = 3
};

static const char* kScenarioNames[4] = {
    "EuRoC_V102_Cluttered",
    "Tight_Corridor_Slalom",
    "Sudden_Moving_Obstacles",
    "Adversarial_Wind_Gusts"
};

struct EpisodeSpec {
    ScenarioFamily family = ScenarioFamily::EurocRoom;
    uint64_t seed = 1;
    double duration = 4.0;
    double euroc_t_offset = 5.0;
    double speed_ref = 2.5;
    double d_max_actual = 2.0;   // actual wind clamp in this episode
    double d_max_cert = 2.0;     // certified d_max known to CertCBF-512
    Vec3 start_p{0.0, 0.0, 1.5};
    Vec3 start_v{0.0, 0.0, 0.0};
    Vec3 goal_p{8.0, 0.0, 1.5};
    std::vector<Obstacle> obstacles;
    DrydenWindModel wind;
};

struct EpisodeResult {
    bool collided = false;
    double min_clearance = 1e6;
    double tracking_rmse = 0.0;
    double speed_retention = 0.0;   // mean(v_actual) / mean(v_ref)
    double intervention_rate = 0.0;
    double max_zono_margin = 0.0;
};

static EpisodeSpec generate_episode(ScenarioFamily fam, uint64_t seed,
                                    const EurocTrajectory& euroc,
                                    double gust_scale = 1.0) {
    FastRng rng(seed);
    EpisodeSpec ep;
    ep.family = fam;
    ep.seed = seed;
    ep.duration = 4.0;
    ep.d_max_cert = 2.0;
    ep.d_max_actual = 2.0 * gust_scale;

    ep.wind.sigma_u = 1.1 * gust_scale;
    ep.wind.L_u = 1.8;
    ep.wind.V_air = 3.0;
    ep.wind.d_max = ep.d_max_actual;

    const double drone_r = 0.24;

    if (fam == ScenarioFamily::EurocRoom) {
        // Real ETH Zurich EuRoC V1_02 trajectory segment
        double max_off = std::max(1.0, euroc.samples.back().t - ep.duration - 2.0);
        ep.euroc_t_offset = rng.uniform(4.0, max_off);
        RefSample s0 = euroc.eval(ep.euroc_t_offset);
        ep.start_p = s0.p;
        ep.start_v = s0.v;

        int n_obs = static_cast<int>(rng.uniform(8.0, 15.0));
        for (int i = 0; i < n_obs; ++i) {
            double t_pick = ep.euroc_t_offset + rng.uniform(0.9, ep.duration - 0.3);
            RefSample sr = euroc.eval(t_pick);
            Obstacle o;
            // Place near trajectory to force active avoidance
            double ang = rng.uniform(0.0, 6.2831853);
            double off = rng.uniform(0.0, 0.55);
            o.p_origin = sr.p + Vec3{off * std::cos(ang), off * std::sin(ang), rng.uniform(-0.2, 0.2)};
            o.radius = rng.uniform(0.24, 0.38);
            o.is_cylinder = (i % 3 == 0);
            if (i % 4 == 0) {
                o.patrol_amp = {rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), 0.0};
                o.patrol_freq = rng.uniform(0.6, 1.2);
                o.patrol_phase = rng.uniform(0.0, 6.2831853);
                o.a_max = o.patrol_amp.norm() * o.patrol_freq * o.patrol_freq;
            } else {
                o.a_max = 0.0;
            }
            o.update(0.0);
            // Guarantee initial state is safely outside obstacle + braking distance
            if (obstacle_clearance(ep.start_p, drone_r, o) > 0.75) {
                ep.obstacles.push_back(o);
            }
        }
    } else if (fam == ScenarioFamily::TightCorridor) {
        ep.start_p = {0.0, rng.uniform(-0.4, 0.4), 1.5};
        ep.speed_ref = rng.uniform(2.4, 3.4);
        ep.start_v = {0.5, 0.0, 0.0};
        ep.goal_p = {ep.speed_ref * ep.duration, 0.0, 1.5};

        // Cluttered pillar corridor with staggered passable gates
        int n_pairs = 5;
        for (int k = 0; k < n_pairs; ++k) {
            double x_pos = 2.0 + k * 2.1 + rng.uniform(-0.2, 0.2);
            double gap_center = rng.uniform(-0.85, 0.85);
            double half_gap = rng.uniform(0.88, 1.08); // passable (> 2 * drone_r + margin)

            Obstacle left_p, right_p;
            left_p.radius = rng.uniform(0.28, 0.36);
            right_p.radius = rng.uniform(0.28, 0.36);
            left_p.is_cylinder = true;
            right_p.is_cylinder = true;
            left_p.p_origin = {x_pos, gap_center + half_gap + left_p.radius, 1.5};
            right_p.p_origin = {x_pos, gap_center - half_gap - right_p.radius, 1.5};
            left_p.a_max = 0.0;
            right_p.a_max = 0.0;
            left_p.update(0.0);
            right_p.update(0.0);
            if (obstacle_clearance(ep.start_p, drone_r, left_p) > 0.85) ep.obstacles.push_back(left_p);
            if (obstacle_clearance(ep.start_p, drone_r, right_p) > 0.85) ep.obstacles.push_back(right_p);

            // Center slalom pillar on alternating gates
            if (k % 2 == 1) {
                Obstacle mid;
                mid.radius = 0.26;
                mid.is_cylinder = false;
                mid.p_origin = {x_pos + 1.0, gap_center * 0.4, 1.5 + rng.uniform(-0.25, 0.25)};
                mid.a_max = 0.0;
                mid.update(0.0);
                if (obstacle_clearance(ep.start_p, drone_r, mid) > 0.85) ep.obstacles.push_back(mid);
            }
        }
    } else if (fam == ScenarioFamily::DynamicObstacles) {
        ep.start_p = {0.0, 0.0, 1.5};
        ep.speed_ref = rng.uniform(2.2, 3.2);
        ep.start_v = {0.5, 0.0, 0.0};
        ep.goal_p = {ep.speed_ref * ep.duration, 0.0, 1.5};

        int n_dyn = static_cast<int>(rng.uniform(7.0, 12.0));
        for (int i = 0; i < n_dyn; ++i) {
            Obstacle o;
            double x_cross = rng.uniform(2.2, ep.goal_p.x - 0.5);
            double t_hit = x_cross / ep.speed_ref;
            double vy = rng.uniform(0.8, 1.5) * (rng.uniform01() < 0.5 ? 1.0 : -1.0);
            double y0 = -vy * t_hit + rng.uniform(-0.35, 0.35);
            o.p_origin = {x_cross, y0, 1.5 + rng.uniform(-0.25, 0.25)};
            o.v = {rng.uniform(-0.3, 0.1), vy, 0.0};
            o.radius = rng.uniform(0.28, 0.40);
            o.a_max = 0.35;
            o.is_cylinder = false;
            o.update(0.0);
            if (obstacle_clearance(ep.start_p, drone_r, o) > 1.45) {
                ep.obstacles.push_back(o);
            }
        }
    } else {
        // Adversarial Wind Gust Bursts pushing drone directly toward obstacles
        ep.start_p = {0.0, 0.0, 1.5};
        ep.speed_ref = rng.uniform(2.2, 3.0);
        ep.start_v = {0.5, 0.0, 0.0};
        ep.goal_p = {ep.speed_ref * ep.duration, 0.0, 1.5};

        double side = (rng.uniform01() < 0.5) ? 1.0 : -1.0;
        ep.wind.adversarial_burst = true;
        ep.wind.burst_start = rng.uniform(0.6, 1.8);
        ep.wind.burst_duration = rng.uniform(1.2, 2.0);
        ep.wind.burst_dir = {rng.uniform(-0.2, 0.2), side, rng.uniform(-0.15, 0.15)};
        ep.wind.burst_mag = ep.d_max_actual;

        // Place obstacles directly downwind on the `side` of the flight path
        for (int k = 0; k < 7; ++k) {
            Obstacle o;
            o.radius = rng.uniform(0.30, 0.42);
            o.is_cylinder = (k % 2 == 0);
            o.p_origin = {1.8 + k * 1.45, side * rng.uniform(0.35, 0.85), 1.5 + rng.uniform(-0.2, 0.2)};
            o.a_max = 0.0;
            o.update(0.0);
            if (obstacle_clearance(ep.start_p, drone_r, o) > 0.85) {
                ep.obstacles.push_back(o);
            }
        }
        // Also place 2 obstacles slightly on the opposite side
        for (int k = 0; k < 2; ++k) {
            Obstacle o;
            o.radius = 0.30;
            o.is_cylinder = true;
            o.p_origin = {3.2 + k * 3.0, -side * 1.45, 1.5};
            o.update(0.0);
            ep.obstacles.push_back(o);
        }
    }
    return ep;
}

static RefSample eval_reference(const EpisodeSpec& ep, const EurocTrajectory& euroc, double t) {
    if (ep.family == ScenarioFamily::EurocRoom) {
        return euroc.eval(ep.euroc_t_offset + t);
    }
    RefSample r;
    r.t = t;
    double frac = std::min(1.0, t / ep.duration);
    r.p = ep.start_p * (1.0 - frac) + ep.goal_p * frac;
    r.v = (ep.goal_p - ep.start_p) / ep.duration;
    r.a = {0.0, 0.0, 0.0};
    return r;
}

struct TraceFrame {
    double t;
    Vec3 p;
    Vec3 v;
    Vec3 wind;
    double min_clear;
    bool intervened;
    bool collided;
};

static EpisodeResult run_episode(const EpisodeSpec& ep_in,
                                 const EurocTrajectory& euroc,
                                 ControllerKind kind,
                                 std::vector<TraceFrame>* trace_out = nullptr) {
    EpisodeSpec ep = ep_in;
    QuadParams prm;
    QuadState st;
    st.p = ep.start_p;
    st.v = ep.start_v;

    GeometricController geom;
    SensorNoiseModel sensor;
    FastRng rng(ep.seed ^ 0xA5A55A5AULL);
    ep.wind.reset();

    NominalTracker nom_ctrl;
    APFController apf_ctrl;
    StandardCBF std_cbf;
    NonlinearMPC nmpc;
    CertCBF512 cert_cbf;
    cert_cbf.cfg.d_max = static_cast<float>(ep.d_max_cert);
    cert_cbf.cfg.dt_ctrl = 0.008f;

    const double dt_sim = 0.004; // 250 Hz 6-DOF RK4 physics
    const int ctrl_stride = (kind == ControllerKind::NMPC) ? 5 : 2; // 50 Hz NMPC, 125 Hz others
    const int n_steps = static_cast<int>(ep.duration / dt_sim);

    ObstacleBatch64 batch;
    Vec3 u_safe{0.0, 0.0, 0.0};
    std::array<double, 4> T_cmd = st.thrust;

    EpisodeResult res;
    double sum_err2 = 0.0;
    double sum_v_act = 0.0;
    double sum_v_ref = 0.0;
    int ctrl_calls = 0;
    int interventions = 0;
    bool last_intervened = false;

    for (int step = 0; step < n_steps; ++step) {
        double t = step * dt_sim;
        for (auto& o : ep.obstacles) o.update(t);

        RefSample ref = eval_reference(ep, euroc, t);

        // Evaluate true physical clearance
        double step_clear = 1e6;
        for (const auto& o : ep.obstacles) {
            step_clear = std::min(step_clear, obstacle_clearance(st.p, prm.drone_radius, o));
        }
        res.min_clearance = std::min(res.min_clearance, step_clear);
        if (step_clear < 0.0) {
            res.collided = true;
        }

        // Control update
        if (step % ctrl_stride == 0) {
            Vec3 p_hat, v_hat;
            sensor.measure(st, rng, p_hat, v_hat);
            Vec3 u_nom = geom.nominal_accel(p_hat, v_hat, ref.p, ref.v, ref.a, 9.5);

            ++ctrl_calls;
            last_intervened = false;

            switch (kind) {
                case ControllerKind::Nominal:
                    u_safe = nom_ctrl.compute(u_nom);
                    break;
                case ControllerKind::APF:
                    u_safe = apf_ctrl.compute(p_hat, v_hat, u_nom, ep.obstacles);
                    last_intervened = ((u_safe - u_nom).norm() > 0.2);
                    break;
                case ControllerKind::StandardCBF:
                    batch.load_from(ep.obstacles);
                    u_safe = std_cbf.compute(p_hat, v_hat, u_nom, batch);
                    last_intervened = ((u_safe - u_nom).norm() > 0.2);
                    break;
                case ControllerKind::NMPC:
                    u_safe = nmpc.compute(p_hat, v_hat, ref.p, ref.v, u_nom, ep.obstacles);
                    last_intervened = ((u_safe - u_nom).norm() > 0.2);
                    break;
                case ControllerKind::CertCBF512: {
                    batch.load_from(ep.obstacles);
                    FilterOutput fout = cert_cbf.filter_avx512(p_hat, v_hat, u_nom, batch);
                    u_safe = fout.u_safe;
                    last_intervened = fout.intervention;
                    res.max_zono_margin = std::max(res.max_zono_margin, static_cast<double>(fout.max_zonotope_margin));
                    break;
                }
            }
            if (last_intervened) ++interventions;
        }

        // High-rate SE(3) attitude loop runs at full physics rate (250 Hz)
        T_cmd = geom.accel_to_rotors(st, prm, u_safe);
        Vec3 d_wind = ep.wind.step(t, dt_sim, rng, ep.d_max_actual);
        step_quadrotor_rk4(st, prm, T_cmd, d_wind, dt_sim);

        double err = (st.p - ref.p).norm();
        sum_err2 += err * err;
        sum_v_act += st.v.norm();
        sum_v_ref += std::max(0.1, ref.v.norm());

        if (trace_out && (step % 5 == 0)) {
            trace_out->push_back({t, st.p, st.v, d_wind, step_clear, last_intervened, step_clear < 0.0});
        }
    }

    res.tracking_rmse = std::sqrt(sum_err2 / std::max(1, n_steps));
    res.speed_retention = 100.0 * (sum_v_act / std::max(1e-6, sum_v_ref));
    res.intervention_rate = 100.0 * static_cast<double>(interventions) / std::max(1, ctrl_calls);
    return res;
}

// ============================================================================
// perf_event_open Hardware & Software Counter Micro-Benchmark
// ============================================================================
struct LatencyStats {
    std::string name;
    double p50_us = 0.0;
    double p99_us = 0.0;
    double p999_us = 0.0;
    double mean_us = 0.0;
    double mean_cycles = 0.0;
    double mean_instructions = 0.0;
    double ipc = 0.0;
    double max_rate_khz = 0.0;
};

static int open_perf(uint32_t type, uint64_t config) {
    struct perf_event_attr pe;
    std::memset(&pe, 0, sizeof(pe));
    pe.type = type;
    pe.size = sizeof(pe);
    pe.config = config;
    pe.disabled = 1;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    return static_cast<int>(syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0));
}

template <typename Fn>
static LatencyStats benchmark_kernel(const std::string& name, int iters, Fn&& fn) {
    // Warmup
    volatile double sink = 0.0;
    for (int i = 0; i < 2000; ++i) sink = sink + fn(i);

    int fd_clk = open_perf(PERF_TYPE_SOFTWARE, PERF_COUNT_SW_TASK_CLOCK);
    int fd_cyc = open_perf(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES);
    int fd_ins = open_perf(PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS);

    std::vector<double> lat_us;
    lat_us.reserve(iters);

    // Measure aggregate HW cycles & instructions over all iterations
    if (fd_cyc >= 0) { ioctl(fd_cyc, PERF_EVENT_IOC_RESET, 0); ioctl(fd_cyc, PERF_EVENT_IOC_ENABLE, 0); }
    if (fd_ins >= 0) { ioctl(fd_ins, PERF_EVENT_IOC_RESET, 0); ioctl(fd_ins, PERF_EVENT_IOC_ENABLE, 0); }

    for (int i = 0; i < iters; ++i) {
        long long ns = 0;
        if (fd_clk >= 0) {
            ioctl(fd_clk, PERF_EVENT_IOC_RESET, 0);
            ioctl(fd_clk, PERF_EVENT_IOC_ENABLE, 0);
            sink = sink + fn(i);
            ioctl(fd_clk, PERF_EVENT_IOC_DISABLE, 0);
            ssize_t r = read(fd_clk, &ns, sizeof(ns));
            (void)r;
        } else {
            auto t0 = std::chrono::steady_clock::now();
            sink = sink + fn(i);
            auto t1 = std::chrono::steady_clock::now();
            ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        }
        lat_us.push_back(static_cast<double>(ns) * 1e-3);
    }

    long long total_cyc = 0, total_ins = 0;
    if (fd_cyc >= 0) {
        ioctl(fd_cyc, PERF_EVENT_IOC_DISABLE, 0);
        ssize_t r = read(fd_cyc, &total_cyc, sizeof(total_cyc));
        (void)r;
        close(fd_cyc);
    }
    if (fd_ins >= 0) {
        ioctl(fd_ins, PERF_EVENT_IOC_DISABLE, 0);
        ssize_t r = read(fd_ins, &total_ins, sizeof(total_ins));
        (void)r;
        close(fd_ins);
    }
    if (fd_clk >= 0) close(fd_clk);

    std::sort(lat_us.begin(), lat_us.end());
    double sum = std::accumulate(lat_us.begin(), lat_us.end(), 0.0);

    LatencyStats st;
    st.name = name;
    st.mean_us = sum / static_cast<double>(iters);
    st.p50_us = lat_us[static_cast<size_t>(iters * 0.50)];
    st.p99_us = lat_us[static_cast<size_t>(iters * 0.99)];
    st.p999_us = lat_us[std::min(iters - 1, static_cast<int>(iters * 0.999))];
    st.mean_cycles = static_cast<double>(total_cyc) / static_cast<double>(iters);
    st.mean_instructions = static_cast<double>(total_ins) / static_cast<double>(iters);
    st.ipc = (total_cyc > 0) ? (static_cast<double>(total_ins) / static_cast<double>(total_cyc)) : 0.0;
    st.max_rate_khz = (st.mean_us > 1e-6) ? (1000.0 / st.mean_us) : 0.0;
    (void)sink;
    return st;
}

int main(int argc, char** argv) {
    int total_episodes = 10000;
    if (argc > 1) total_episodes = std::atoi(argv[1]);
    int eps_per_fam = total_episodes / 4;
    total_episodes = eps_per_fam * 4;

    EurocTrajectory euroc;
    if (!euroc.load_csv("project/data/V102_groundtruth.csv")) {
        std::fprintf(stderr, "ERROR: Could not load project/data/V102_groundtruth.csv\n");
        return 1;
    }
    std::printf("Loaded real EuRoC MAV V1_02 groundtruth (%zu samples, %.2fs)\n",
                euroc.samples.size(), euroc.samples.back().t);

    // ------------------------------------------------------------------------
    // PART 1: 10,000-Episode Adversarial Stress Test across 5 Controllers
    // ------------------------------------------------------------------------
    std::printf("\n=== PART 1: %d-Episode Adversarial Stress Test (5 Controllers) ===\n", total_episodes);
    auto t_start = std::chrono::steady_clock::now();

    struct AggStats {
        int episodes = 0;
        int collisions = 0;
        double min_clearance = 1e6;
        double sum_min_clear = 0.0;
        double sum_rmse = 0.0;
        double sum_speed_ret = 0.0;
        double sum_interv = 0.0;
    };

    // [controller][family]
    AggStats agg[5][4];
    std::atomic<int> next_ep{0};
    int n_threads = std::max(1u, std::min(4u, std::thread::hardware_concurrency()));

    std::vector<std::thread> workers;
    std::vector<std::array<std::array<AggStats, 4>, 5>> local_aggs(n_threads);

    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            while (true) {
                int idx = next_ep.fetch_add(1);
                if (idx >= total_episodes) break;
                int fam_i = idx / eps_per_fam;
                ScenarioFamily fam = static_cast<ScenarioFamily>(fam_i);
                uint64_t seed = 0x51200000ULL + static_cast<uint64_t>(idx) * 1315423911ULL;
                EpisodeSpec ep = generate_episode(fam, seed, euroc, 1.0);

                for (int c = 0; c < 5; ++c) {
                    EpisodeResult r = run_episode(ep, euroc, static_cast<ControllerKind>(c));
                    auto& a = local_aggs[tid][c][fam_i];
                    a.episodes++;
                    if (r.collided) a.collisions++;
                    a.min_clearance = std::min(a.min_clearance, r.min_clearance);
                    a.sum_min_clear += r.min_clearance;
                    a.sum_rmse += r.tracking_rmse;
                    a.sum_speed_ret += r.speed_retention;
                    a.sum_interv += r.intervention_rate;
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    for (int c = 0; c < 5; ++c) {
        for (int f = 0; f < 4; ++f) {
            for (int tid = 0; tid < n_threads; ++tid) {
                const auto& la = local_aggs[tid][c][f];
                agg[c][f].episodes += la.episodes;
                agg[c][f].collisions += la.collisions;
                agg[c][f].min_clearance = std::min(agg[c][f].min_clearance, la.min_clearance);
                agg[c][f].sum_min_clear += la.sum_min_clear;
                agg[c][f].sum_rmse += la.sum_rmse;
                agg[c][f].sum_speed_ret += la.sum_speed_ret;
                agg[c][f].sum_interv += la.sum_interv;
            }
        }
    }

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("Completed %d episodes x 5 controllers in %.2f s (%d threads)\n\n",
                total_episodes, elapsed_s, n_threads);

    std::printf("%-24s | %10s | %9s | %10s | %9s | %10s\n",
                "Controller", "Collisions", "Coll Rate", "MinClear(m)", "RMSE (m)", "SpeedRet(%)");
    std::printf("---------------------------------------------------------------------------------------\n");
    for (int c = 0; c < 5; ++c) {
        int tot_ep = 0, tot_col = 0;
        double mc = 1e6, rmse = 0.0, sret = 0.0;
        for (int f = 0; f < 4; ++f) {
            tot_ep += agg[c][f].episodes;
            tot_col += agg[c][f].collisions;
            mc = std::min(mc, agg[c][f].min_clearance);
            rmse += agg[c][f].sum_rmse;
            sret += agg[c][f].sum_speed_ret;
        }
        std::printf("%-24s | %4d/%-5d | %8.2f%% | %+10.4f | %9.4f | %9.2f%%\n",
                    kControllerNames[c], tot_col, tot_ep,
                    100.0 * tot_col / std::max(1, tot_ep),
                    mc, rmse / tot_ep, sret / tot_ep);
    }

    // ------------------------------------------------------------------------
    // PART 2: Honest Out-of-Certification Gust Failure-Threshold Sweep
    // ------------------------------------------------------------------------
    std::printf("\n=== PART 2: Out-of-Certification Wind Gust Stress Sweep (d_max_cert = 2.0 m/s^2) ===\n");
    const std::vector<double> gust_scales = {0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0};
    const int sweep_eps = (total_episodes >= 5000) ? 200 : 50;
    struct SweepPoint {
        double scale;
        double d_actual;
        double coll_cert;
        double coll_std;
        double coll_nmpc;
        double min_clear_cert;
    };
    std::vector<SweepPoint> sweep_pts;

    for (double sc : gust_scales) {
        int col_cert = 0, col_std = 0, col_nmpc = 0;
        double mc_cert = 1e6;
        for (int i = 0; i < sweep_eps; ++i) {
            uint64_t seed = 0x99900000ULL + static_cast<uint64_t>(sc * 100) * 10000ULL + i;
            EpisodeSpec ep = generate_episode(ScenarioFamily::AdversarialGust, seed, euroc, sc);
            auto rc = run_episode(ep, euroc, ControllerKind::CertCBF512);
            auto rs = run_episode(ep, euroc, ControllerKind::StandardCBF);
            auto rm = run_episode(ep, euroc, ControllerKind::NMPC);
            if (rc.collided) ++col_cert;
            if (rs.collided) ++col_std;
            if (rm.collided) ++col_nmpc;
            mc_cert = std::min(mc_cert, rc.min_clearance);
        }
        SweepPoint sp{
            sc, 2.0 * sc,
            100.0 * col_cert / sweep_eps,
            100.0 * col_std / sweep_eps,
            100.0 * col_nmpc / sweep_eps,
            mc_cert
        };
        sweep_pts.push_back(sp);
        std::printf("Gust %.2fx d_max (%.2f m/s^2) | CertCBF-512: %5.2f%% (minClear %+.3fm) | StdCBF: %5.2f%% | NMPC: %5.2f%%\n",
                    sp.scale, sp.d_actual, sp.coll_cert, sp.min_clear_cert, sp.coll_std, sp.coll_nmpc);
    }

    // ------------------------------------------------------------------------
    // PART 3: perf_event_open Latency & Hardware Counter Micro-Benchmark
    // ------------------------------------------------------------------------
    std::printf("\n=== PART 3: perf_event_open Micro-Benchmark (32 Cluttered Obstacles) ===\n");
    FastRng brng(0xBEEF512ULL);
    std::vector<Obstacle> bench_obs;
    for (int i = 0; i < 32; ++i) {
        Obstacle o;
        o.p = {brng.uniform(-3.5, 3.5), brng.uniform(-3.5, 3.5), brng.uniform(0.8, 2.4)};
        o.v = {brng.uniform(-1.0, 1.0), brng.uniform(-1.0, 1.0), 0.0};
        o.radius = 0.35;
        o.a_max = 0.4;
        o.is_cylinder = (i % 3 == 0);
        bench_obs.push_back(o);
    }
    ObstacleBatch64 bench_batch;
    bench_batch.load_from(bench_obs);

    Vec3 bp{0.0, 0.0, 1.5}, bv{2.5, 0.4, 0.1}, bunom{4.5, -2.0, 0.5};
    Vec3 bpref{1.5, 0.0, 1.5}, bvref{2.5, 0.0, 0.0};

    CertCBF512 cbf_av, cbf_sc;
    StandardCBF std_cbf_b;
    APFController apf_b;
    NonlinearMPC nmpc_b;

    std::vector<LatencyStats> lat_results;
    lat_results.push_back(benchmark_kernel("CertCBF_512_AVX512", 50000, [&](int i) {
        Vec3 p = bp + Vec3{0.001 * (i & 31), 0.0, 0.0};
        return cbf_av.filter_avx512(p, bv, bunom, bench_batch).u_safe.x;
    }));
    lat_results.push_back(benchmark_kernel("CertCBF_Scalar", 50000, [&](int i) {
        Vec3 p = bp + Vec3{0.001 * (i & 31), 0.0, 0.0};
        return cbf_sc.filter_scalar(p, bv, bunom, bench_batch).u_safe.x;
    }));
    lat_results.push_back(benchmark_kernel("Standard_CBF_NonRobust", 50000, [&](int i) {
        Vec3 p = bp + Vec3{0.001 * (i & 31), 0.0, 0.0};
        return std_cbf_b.compute(p, bv, bunom, bench_batch).x;
    }));
    lat_results.push_back(benchmark_kernel("APF_Khatib", 50000, [&](int i) {
        Vec3 p = bp + Vec3{0.001 * (i & 31), 0.0, 0.0};
        return apf_b.compute(p, bv, bunom, bench_obs).x;
    }));
    lat_results.push_back(benchmark_kernel("Nonlinear_MPC", 5000, [&](int i) {
        Vec3 p = bp + Vec3{0.001 * (i & 31), 0.0, 0.0};
        return nmpc_b.compute(p, bv, bpref, bvref, bunom, bench_obs).x;
    }));

    std::printf("%-24s | %8s | %8s | %8s | %8s | %8s | %6s | %9s\n",
                "Kernel", "Mean(us)", "p50(us)", "p99(us)", "p99.9us", "Cycles", "IPC", "Rate(kHz)");
    std::printf("-----------------------------------------------------------------------------------------------------\n");
    for (const auto& s : lat_results) {
        std::printf("%-24s | %8.3f | %8.3f | %8.3f | %8.3f | %8.0f | %6.2f | %9.1f\n",
                    s.name.c_str(), s.mean_us, s.p50_us, s.p99_us, s.p999_us,
                    s.mean_cycles, s.ipc, s.max_rate_khz);
    }

    // ------------------------------------------------------------------------
    // PART 4: Export JSON Benchmark Results & 3D Trajectory Replay
    // ------------------------------------------------------------------------
    {
        std::ofstream jf("project/data/benchmark_results.json");
        jf << std::fixed << std::setprecision(5);
        jf << "{\n";
        jf << "  \"total_episodes\": " << total_episodes << ",\n";
        jf << "  \"episodes_per_scenario\": " << eps_per_fam << ",\n";
        jf << "  \"wall_time_s\": " << elapsed_s << ",\n";
        jf << "  \"controllers\": [\n";
        for (int c = 0; c < 5; ++c) {
            int tot_ep = 0, tot_col = 0;
            double mc = 1e6, rmse = 0.0, sret = 0.0, interv = 0.0;
            for (int f = 0; f < 4; ++f) {
                tot_ep += agg[c][f].episodes;
                tot_col += agg[c][f].collisions;
                mc = std::min(mc, agg[c][f].min_clearance);
                rmse += agg[c][f].sum_rmse;
                sret += agg[c][f].sum_speed_ret;
                interv += agg[c][f].sum_interv;
            }
            jf << "    {\n";
            jf << "      \"name\": \"" << kControllerNames[c] << "\",\n";
            jf << "      \"episodes\": " << tot_ep << ",\n";
            jf << "      \"collisions\": " << tot_col << ",\n";
            jf << "      \"collision_rate_pct\": " << (100.0 * tot_col / std::max(1, tot_ep)) << ",\n";
            jf << "      \"min_clearance_m\": " << mc << ",\n";
            jf << "      \"mean_rmse_m\": " << (rmse / tot_ep) << ",\n";
            jf << "      \"speed_retention_pct\": " << (sret / tot_ep) << ",\n";
            jf << "      \"intervention_rate_pct\": " << (interv / tot_ep) << ",\n";
            jf << "      \"by_scenario\": {\n";
            for (int f = 0; f < 4; ++f) {
                jf << "        \"" << kScenarioNames[f] << "\": {"
                   << "\"collisions\": " << agg[c][f].collisions << ", "
                   << "\"episodes\": " << agg[c][f].episodes << ", "
                   << "\"collision_rate_pct\": " << (100.0 * agg[c][f].collisions / std::max(1, agg[c][f].episodes)) << ", "
                   << "\"min_clearance_m\": " << agg[c][f].min_clearance << ", "
                   << "\"mean_rmse_m\": " << (agg[c][f].sum_rmse / std::max(1, agg[c][f].episodes)) << ", "
                   << "\"speed_retention_pct\": " << (agg[c][f].sum_speed_ret / std::max(1, agg[c][f].episodes))
                   << "}" << (f < 3 ? "," : "") << "\n";
            }
            jf << "      }\n";
            jf << "    }" << (c < 4 ? "," : "") << "\n";
        }
        jf << "  ],\n";
        jf << "  \"gust_sweep\": [\n";
        for (size_t i = 0; i < sweep_pts.size(); ++i) {
            const auto& sp = sweep_pts[i];
            jf << "    {\"scale\": " << sp.scale << ", \"d_actual\": " << sp.d_actual
               << ", \"certcbf_coll_pct\": " << sp.coll_cert
               << ", \"stdcbf_coll_pct\": " << sp.coll_std
               << ", \"nmpc_coll_pct\": " << sp.coll_nmpc
               << ", \"certcbf_min_clear_m\": " << sp.min_clear_cert << "}"
               << (i + 1 < sweep_pts.size() ? "," : "") << "\n";
        }
        jf << "  ],\n";
        jf << "  \"latency\": [\n";
        for (size_t i = 0; i < lat_results.size(); ++i) {
            const auto& s = lat_results[i];
            jf << "    {\"name\": \"" << s.name << "\", \"mean_us\": " << s.mean_us
               << ", \"p50_us\": " << s.p50_us << ", \"p99_us\": " << s.p99_us
               << ", \"p999_us\": " << s.p999_us << ", \"mean_cycles\": " << s.mean_cycles
               << ", \"mean_instructions\": " << s.mean_instructions
               << ", \"ipc\": " << s.ipc << ", \"rate_khz\": " << s.max_rate_khz << "}"
               << (i + 1 < lat_results.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }

    // Export a rich 8-second 3D replay comparing all 5 controllers on EuRoC V1_02 + Obstacles + Gust
    {
        EpisodeSpec rep = generate_episode(ScenarioFamily::EurocRoom, 0x2026CAFEULL, euroc, 1.0);
        rep.duration = 8.0;
        rep.wind.adversarial_burst = true;
        rep.wind.burst_start = 2.0;
        rep.wind.burst_duration = 2.5;
        rep.wind.burst_dir = {0.7, -0.7, 0.1};
        rep.wind.burst_mag = 1.9;

        std::vector<TraceFrame> traces[5];
        for (int c = 0; c < 5; ++c) {
            run_episode(rep, euroc, static_cast<ControllerKind>(c), &traces[c]);
        }

        std::ofstream rf("project/data/replay_3d.json");
        rf << std::fixed << std::setprecision(4);
        rf << "{\n  \"duration\": " << rep.duration << ",\n  \"drone_radius\": 0.24,\n";
        // Reference path
        rf << "  \"reference\": [";
        for (size_t i = 0; i < traces[4].size(); ++i) {
            RefSample rs = eval_reference(rep, euroc, traces[4][i].t);
            rf << "[" << rs.p.x << "," << rs.p.y << "," << rs.p.z << "]"
               << (i + 1 < traces[4].size() ? "," : "");
        }
        rf << "],\n  \"obstacles\": [\n";
        for (size_t oi = 0; oi < rep.obstacles.size(); ++oi) {
            Obstacle o = rep.obstacles[oi];
            rf << "    {\"radius\": " << o.radius << ", \"is_cylinder\": " << (o.is_cylinder ? "true" : "false")
               << ", \"frames\": [";
            for (size_t i = 0; i < traces[4].size(); ++i) {
                o.update(traces[4][i].t);
                rf << "[" << o.p.x << "," << o.p.y << "," << o.p.z << "]"
                   << (i + 1 < traces[4].size() ? "," : "");
            }
            rf << "]}" << (oi + 1 < rep.obstacles.size() ? "," : "") << "\n";
        }
        rf << "  ],\n  \"trajectories\": {\n";
        for (int c = 0; c < 5; ++c) {
            rf << "    \"" << kControllerNames[c] << "\": [";
            for (size_t i = 0; i < traces[c].size(); ++i) {
                const auto& f = traces[c][i];
                rf << "[" << f.t << "," << f.p.x << "," << f.p.y << "," << f.p.z
                   << "," << f.min_clear << "," << (f.intervened ? 1 : 0)
                   << "," << (f.collided ? 1 : 0) << "]"
                   << (i + 1 < traces[c].size() ? "," : "");
            }
            rf << "]" << (c < 4 ? "," : "") << "\n";
        }
        rf << "  }\n}\n";
    }

    std::printf("\nSaved project/data/benchmark_results.json and project/data/replay_3d.json\n");
    return 0;
}
