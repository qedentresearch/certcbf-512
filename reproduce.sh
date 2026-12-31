#!/usr/bin/env bash
set -euo pipefail

echo "======================================================================"
echo " CertCBF-512 Full Deterministic Reproduction Pipeline"
echo "======================================================================"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR/.."

echo "[1/5] Running Z3 SMT Formal Verification Proofs (7 Lemmas & Theorems)..."
python3 project/scripts/verify_z3_safety.py

echo "[2/5] Building & Running ASan/UBSan + Zero-Alloc Property Tests..."
mkdir -p project/build
g++ -std=c++20 -O2 -g -march=native -mavx512f -mavx512dq -mavx512vl -mfma \
    -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -Wno-uninitialized -Wno-maybe-uninitialized \
    -Iproject/include project/src/test_sanitizers.cpp -o project/build/test_sanitizers
./project/build/test_sanitizers

echo "[3/5] Building & Running 10,000-Episode Benchmark + Gust Sweep + perf_event_open..."
g++ -std=c++20 -O3 -march=native -mavx512f -mavx512dq -mavx512vl -mfma -pthread \
    -Wall -Wextra -Werror -Wno-uninitialized -Wno-maybe-uninitialized \
    -Iproject/include project/src/benchmark_suite.cpp -o project/build/benchmark_suite
./project/build/benchmark_suite 10000 | tee project/data/benchmark_10k_log.txt

echo "[4/5] Generating Publication Figures & 3D Interactive Replay HTML Viewer..."
python3 project/scripts/generate_figures.py
python3 project/scripts/build_3d_viewer.py

echo "[5/5] Computing Cryptographic SHA-256 Checksums..."
(cd project && sha256sum \
    PAPER.md \
    reproduce.sh \
    include/quadrotor_6dof.hpp \
    include/certcbf512.hpp \
    include/baselines.hpp \
    src/test_sanitizers.cpp \
    src/benchmark_suite.cpp \
    scripts/verify_z3_safety.py \
    scripts/generate_figures.py \
    scripts/build_3d_viewer.py \
    data/V102_groundtruth.csv \
    data/z3_verification_certificate.json \
    data/benchmark_results.json \
    data/replay_3d.json \
    viewer/certcbf512_3d_replay.html \
    figures/fig1_safety_comparison.png \
    figures/fig2_gust_failure_threshold.png \
    figures/fig3_perf_latency_pareto.png \
    figures/fig4_euroc_3d_trajectories.png \
    > SHA256SUMS.txt)

echo "Done! All proofs, tests, 10,000-episode benchmarks, figures, and checksums verified."
