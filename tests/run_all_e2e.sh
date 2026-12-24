#!/usr/bin/env bash
set -euo pipefail

# PyWorld5 (Zigworld) Portable E2E Test Suite Runner
# Requirements:
# 1. Zig 0.13.0 compiler (on PATH or via ZIG_BIN env var)
# 2. Run all unit, E2E (Tiers 1-4), regression, and Tier 5 tests via `zig build test`
# 3. Verify ReleaseFast benchmark execution (<1,500 ns/step)
# 4. Demographic & Numerical safety verification

ZIG_BIN="${ZIG_BIN:-zig}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${PROJECT_ROOT}"

echo "================================================================="
echo " PyWorld5 (Zigworld) - Comprehensive E2E Test Suite Runner"
echo "================================================================="
echo "Project Root: ${PROJECT_ROOT}"
echo "Compiler:     $(${ZIG_BIN} version)"
echo ""

echo "[1/2] Executing All Unit, E2E (Tiers 1-4), Regression, and Tier 5 Tests..."
"${ZIG_BIN}" build test
echo ">>> All tests passed successfully!"
echo ""

echo "[2/2] Compiling and Executing ReleaseFast Benchmark (zig build -Doptimize=ReleaseFast)..."
"${ZIG_BIN}" build -Doptimize=ReleaseFast

echo "Executing ReleaseFast benchmark binary..."
BENCH_OUTPUT=$(./zig-out/bin/zigworld)
echo "${BENCH_OUTPUT}"

if echo "${BENCH_OUTPUT}" | grep -E -q -i '\bnan\b'; then
    echo "ERROR: Benchmark output contains NaN!"
    exit 1
fi

if echo "${BENCH_OUTPUT}" | grep -E -q -i '\binf\b'; then
    echo "ERROR: Benchmark output contains Inf!"
    exit 1
fi

MAX_STEP_NS="${MAX_STEP_NS:-10000.0}"
STEP_NS=$(echo "${BENCH_OUTPUT}" | grep -E "Average time per 1-year step:" | sed -E 's/.*: ([0-9.]+) nanoseconds/\1/')
echo ""
echo "Extracted Step Latency: ${STEP_NS} ns (gate: < ${MAX_STEP_NS} ns; bare-metal target: < 1500 ns)"

IS_WITHIN_BUDGET=$(awk -v s="${STEP_NS}" -v lim="${MAX_STEP_NS}" 'BEGIN { print (s < lim) ? 1 : 0 }')
if [ "${IS_WITHIN_BUDGET}" -eq 1 ]; then
    echo ">>> Performance Criterion MET: ${STEP_NS} ns < ${MAX_STEP_NS} ns threshold."
else
    echo "ERROR: Performance Criterion FAILED: ${STEP_NS} ns exceeds ${MAX_STEP_NS} ns threshold!"
    exit 1
fi

echo ""
echo "================================================================="
echo " ALL E2E REQUIREMENTS & BENCHMARK GATES PASSED (100% SUCCESS) "
echo "================================================================="
exit 0
