#!/usr/bin/env bash
# aarch64/tests/run_all_tests.sh — Unified end-to-end QA gate for llm.asm_arm64.
# Invoked by: make -f aarch64/Makefile.aarch64 test-all
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

cleanup() {
    rm -f /tmp/test_all_*
}
trap cleanup EXIT

CORE_OBJS=(
    aarch64/build/sys_linux.o
    aarch64/build/strutil.o
    aarch64/build/pretok.o
    aarch64/build/tokenizer.o
    aarch64/build/math.o
    aarch64/build/matmul.o
    aarch64/build/matmul_i8mm.o
    aarch64/build/threads.o
    aarch64/build/tp_hal_linux.o
    aarch64/build/transformer.o
)
PROF_OBJ="aarch64/build-prof/prof.o"
TRAMP="aarch64/tests/abi_trampoline.s"
SYNTH_V2="/tmp/test_all_synth.asmbin"

SUMMARY=()
step_pass() {
    SUMMARY+=("[PASS] $1")
}

echo "=== [1/9] Clean default build (llm, testmath, test1a, prof) ==="
make -f aarch64/Makefile.aarch64 clean
make -f aarch64/Makefile.aarch64 llm testmath test1a prof
step_pass "1/9 Clean default build (llm, testmath, test1a, prof)"

echo "=== [2/9] Stage 1c/1d math kernel gate ==="
python3 scripts/test_math_a64.py aarch64/build/test_math
step_pass "2/9 Stage 1c/1d math gate (test_math_a64.py)"

echo "=== [3/9] Generate synthetic v2 .asmbin ==="
python3 aarch64/tests/gen_synth_asmbin.py --out "${SYNTH_V2}" --variant v2
step_pass "3/9 Synthetic v2 .asmbin generation"

echo "=== [4/9] AAPCS64 ABI contract suite (native + qemu-aarch64 -cpu max --require-i8mm) ==="
gcc -O2 -Wall -Wextra -I aarch64/tests \
    -o /tmp/test_all_contract_a64 \
    aarch64/tests/test_contract_a64.c "${TRAMP}" "${CORE_OBJS[@]}" "${PROF_OBJ}" -lm
/tmp/test_all_contract_a64 "${SYNTH_V2}"
qemu-aarch64 -cpu max /tmp/test_all_contract_a64 "${SYNTH_V2}" --require-i8mm
step_pass "4/9 AAPCS64 ABI contract suite (native + qemu i8mm)"

echo "=== [5/9] Phase 1 kernel & e2e regression suites ==="
gcc -O2 -Wall -Wextra -I aarch64/tests \
    -o /tmp/test_all_kernels_p1 \
    aarch64/tests/test_kernels_p1.c "${TRAMP}" "${CORE_OBJS[@]}" "${PROF_OBJ}" -lm
/tmp/test_all_kernels_p1
python3 aarch64/tests/test_e2e_p1.py
step_pass "5/9 Phase 1 kernel & e2e suites"

echo "=== [6/9] Phase 2 kernel (-ffp-contract=off) & QA gate ==="
gcc -O2 -Wall -Wextra -ffp-contract=off -I aarch64/tests \
    -o /tmp/test_all_phase2_kernels \
    aarch64/tests/test_phase2_kernels.c "${TRAMP}" "${CORE_OBJS[@]}" -lm
/tmp/test_all_phase2_kernels
python3 aarch64/tests/test_phase2.py
step_pass "6/9 Phase 2 kernel (-ffp-contract=off) & QA gate"

echo "=== [7/9] Phase 3 thread pool stress & QA gate ==="
gcc -O2 -Wall -Wextra -I aarch64/tests \
    -o /tmp/test_all_phase3_stress \
    aarch64/tests/test_phase3_stress.c "${TRAMP}" "${CORE_OBJS[@]}" -lm
/tmp/test_all_phase3_stress
python3 aarch64/tests/test_phase3.py
step_pass "7/9 Phase 3 thread pool stress & QA gate"

echo "=== [8/9] Phase 4 kernel (native + qemu i8mm) & QA gate ==="
gcc -O2 -Wall -Wextra -I aarch64/tests \
    -o /tmp/test_all_phase4_kernels \
    aarch64/tests/test_phase4_kernels.c "${TRAMP}" "${CORE_OBJS[@]}" -lm
/tmp/test_all_phase4_kernels --model "${SYNTH_V2}"
qemu-aarch64 -cpu max /tmp/test_all_phase4_kernels --model "${SYNTH_V2}" --require-i8mm
python3 aarch64/tests/test_phase4.py
step_pass "8/9 Phase 4 kernel (native + qemu i8mm) & QA gate"

echo "=== [9/9] Final clean default rebuild & temp cleanup ==="
make -f aarch64/Makefile.aarch64 clean
make -f aarch64/Makefile.aarch64 llm testmath test1a prof
cleanup
step_pass "9/9 Final clean rebuild & temp cleanup"

echo ""
echo "================================================================"
echo "  llm.asm_arm64 test-all SUMMARY (ALL GATES PASSED)"
echo "================================================================"
for line in "${SUMMARY[@]}"; do
    echo "  ${line}"
done
echo "================================================================"
