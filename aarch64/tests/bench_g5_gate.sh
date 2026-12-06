#!/usr/bin/env bash
# aarch64/tests/bench_g5_gate.sh — Paired Graviton5 / ARM64 benchmark gate.
#
# Compares asm-llm variants (exact, --fast, --fast --no-i8mm, THP=1 --fast)
# against llama-bench (when MODEL_GGUF and LLAMA_BENCH are available) across
# thread counts, reporting median prefill and decode tok/s in CSV + Markdown.
#
# Usage:
#   MODEL_ASMBIN=model.asmbin [MODEL_GGUF=model.gguf] bash aarch64/tests/bench_g5_gate.sh
#   bash aarch64/tests/bench_g5_gate.sh <model.asmbin> [model.gguf]
#
# Env overrides:
#   LLAMA_BENCH (default: llama-bench)
#   THREADS     (default: "1 2 4 8 16")
#   N_TOK       (default: 64)
#   N_PROMPT    (default: 512)
#   REPS        (default: 3)
#   WARMUP      (default: 1)
#   OUT_DIR     (default: /tmp/g5_gate_out)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

MODEL_ASMBIN="${MODEL_ASMBIN:-${1:-}}"
MODEL_GGUF="${MODEL_GGUF:-${2:-}}"
LLAMA_BENCH="${LLAMA_BENCH:-llama-bench}"
THREADS="${THREADS:-1 2 4 8 16}"
N_TOK="${N_TOK:-64}"
N_PROMPT="${N_PROMPT:-512}"
REPS="${REPS:-3}"
WARMUP="${WARMUP:-1}"
OUT_DIR="${OUT_DIR:-/tmp/g5_gate_out}"

if [ -z "${MODEL_ASMBIN}" ] || [ ! -f "${MODEL_ASMBIN}" ]; then
    echo "Usage: $0 <model.asmbin> [model.gguf]" >&2
    echo "   or: MODEL_ASMBIN=<model.asmbin> [MODEL_GGUF=<model.gguf>] $0" >&2
    exit 2
fi

mkdir -p "${OUT_DIR}"

echo "=== [1/4] Building default & THP=1 asm-llm binaries ==="
make -f aarch64/Makefile.aarch64 BUILD=aarch64/build llm
make -f aarch64/Makefile.aarch64 BUILD=aarch64/build-thp THP=1 llm

BIN_DEF="aarch64/build/asm-llm"
BIN_THP="aarch64/build-thp/asm-llm"

# Inspect model max_seq_len so prefill prompt never exceeds model context
MAX_SEQ=$(python3 -c '
import struct, sys
with open(sys.argv[1], "rb") as f:
    hdr = f.read(128)
print(struct.unpack_from("<I", hdr, 36)[0])
' "${MODEL_ASMBIN}")

EFF_PROMPT="${N_PROMPT}"
if [ "${EFF_PROMPT}" -ge "${MAX_SEQ}" ]; then
    EFF_PROMPT=$(( MAX_SEQ > 4 ? MAX_SEQ - 2 : 1 ))
fi

DECODE_PROMPT="Write a detailed step by step recipe for baking sourdough bread, including exact measurements and timings"
if [ "${MAX_SEQ}" -lt 64 ]; then
    DECODE_PROMPT="hi"
fi

PREFILL_ARGS=()
if [ "${EFF_PROMPT}" -eq 512 ] && [ -f "scripts/g5_w2_prompt.txt" ]; then
    PREFILL_ARGS=(-p "$(cat scripts/g5_w2_prompt.txt)" --raw)
else
    PREFILL_TOKENS=$(python3 -c 'import sys; n=int(sys.argv[1]); print(",".join(["65"]*n))' "${EFF_PROMPT}")
    PREFILL_ARGS=(--tokens "${PREFILL_TOKENS}")
fi

RAW_CSV="${OUT_DIR}/raw_runs.csv"
echo "variant,threads,rep,prefill_tps,decode_tps" > "${RAW_CSV}"

run_asm_cell() {
    local variant="$1"
    local bin="$2"
    local t="$3"
    shift 3
    local extra=("$@")

    local i out pf_tps dc_tps
    for ((i = 0; i < WARMUP; i++)); do
        "${bin}" -m "${MODEL_ASMBIN}" "${PREFILL_ARGS[@]}" -n 1 -t "${t}" "${extra[@]}" >/dev/null 2>&1 || true
        "${bin}" -m "${MODEL_ASMBIN}" -p "${DECODE_PROMPT}" -n "${N_TOK}" -t "${t}" "${extra[@]}" >/dev/null 2>&1 || true
    done

    for ((i = 1; i <= REPS; i++)); do
        out=$("${bin}" -m "${MODEL_ASMBIN}" "${PREFILL_ARGS[@]}" -n 1 -t "${t}" "${extra[@]}" 2>&1)
        pf_tps=$(printf '%s\n' "${out}" | sed -n 's/.*prefill:.*(\([0-9.]*\) tok\/s).*/\1/p' | tail -n 1)

        out=$("${bin}" -m "${MODEL_ASMBIN}" -p "${DECODE_PROMPT}" -n "${N_TOK}" -t "${t}" "${extra[@]}" 2>&1)
        dc_tps=$(printf '%s\n' "${out}" | sed -n 's/.*decode :.*(\([0-9.]*\) tok\/s.*/\1/p' | tail -n 1)

        echo "${variant},${t},${i},${pf_tps:-NA},${dc_tps:-NA}" >> "${RAW_CSV}"
    done
}

echo "=== [2/4] Running asm-llm variants (THREADS='${THREADS}', N_TOK=${N_TOK}, EFF_PROMPT=${EFF_PROMPT}, REPS=${REPS}) ==="
for t in ${THREADS}; do
    echo "  -> threads=${t}: exact, --fast, --fast --no-i8mm, THP=1 --fast"
    run_asm_cell "exact"        "${BIN_DEF}" "${t}"
    run_asm_cell "fast"         "${BIN_DEF}" "${t}" --fast
    run_asm_cell "fast_no_i8mm" "${BIN_DEF}" "${t}" --fast --no-i8mm
    run_asm_cell "thp_fast"     "${BIN_THP}" "${t}" --fast
done

LLAMA_CSV="${OUT_DIR}/llama_bench.csv"
: > "${LLAMA_CSV}"
HAS_LLAMA=0
if [ -n "${MODEL_GGUF}" ] && [ -f "${MODEL_GGUF}" ] && command -v "${LLAMA_BENCH}" >/dev/null 2>&1; then
    HAS_LLAMA=1
    T_CSV=$(echo "${THREADS}" | tr ' ' ',')
    echo "=== [3/4] Running llama-bench (threads=${T_CSV}, p=${EFF_PROMPT}, n=${N_TOK}, reps=${REPS}) ==="
    "${LLAMA_BENCH}" -m "${MODEL_GGUF}" -t "${T_CSV}" -p "${EFF_PROMPT}" -n 0 -ngl 0 -r "${REPS}" -o csv > "${OUT_DIR}/llama_pp.csv"
    "${LLAMA_BENCH}" -m "${MODEL_GGUF}" -t "${T_CSV}" -p 0 -n "${N_TOK}" -ngl 0 -r "${REPS}" -o csv > "${OUT_DIR}/llama_tg.csv"
    cat "${OUT_DIR}/llama_pp.csv" "${OUT_DIR}/llama_tg.csv" > "${LLAMA_CSV}"
else
    echo "=== [3/4] Skipping llama-bench (MODEL_GGUF or LLAMA_BENCH not available) ==="
fi

echo "=== [4/4] Aggregating CSV & Markdown comparison table ==="
python3 - "${RAW_CSV}" "${LLAMA_CSV}" "${OUT_DIR}/summary.csv" "${THREADS}" "${HAS_LLAMA}" <<'PYEOF'
import csv
import statistics
import sys

raw_csv, llama_csv, summary_csv, threads_str, has_llama = sys.argv[1:6]
threads = [int(x) for x in threads_str.split()]
has_llama = (has_llama == "1")

variants = ["exact", "fast", "fast_no_i8mm", "thp_fast"]
data = {v: {t: {"pp": [], "tg": []} for t in threads} for v in variants}

with open(raw_csv, newline="") as f:
    for row in csv.DictReader(f):
        v = row["variant"]
        t = int(row["threads"])
        if row["prefill_tps"] != "NA":
            data[v][t]["pp"].append(float(row["prefill_tps"]))
        if row["decode_tps"] != "NA":
            data[v][t]["tg"].append(float(row["decode_tps"]))

llama = {t: {"pp": None, "tg": None} for t in threads}
if has_llama:
    with open(llama_csv, newline="") as f:
        reader = csv.reader(f)
        hdr = None
        for row in reader:
            if not row:
                continue
            if row[0] == "build_commit":
                hdr = row
                continue
            if hdr is None:
                continue
            d = dict(zip(hdr, row))
            t = int(d["n_threads"])
            if t not in llama:
                continue
            np_ = int(d["n_prompt"])
            ng_ = int(d["n_gen"])
            ts = float(d["avg_ts"])
            if np_ > 0 and ng_ == 0:
                llama[t]["pp"] = ts
            elif np_ == 0 and ng_ > 0:
                llama[t]["tg"] = ts

def med_str(vals):
    if not vals:
        return "NA"
    return f"{statistics.median(vals):.2f}"

def med_val(vals):
    return statistics.median(vals) if vals else None

with open(summary_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "threads", "prefill_med_tok_s", "decode_med_tok_s"])
    for v in variants:
        for t in threads:
            w.writerow([v, t, med_str(data[v][t]["pp"]), med_str(data[v][t]["tg"])])
    if has_llama:
        for t in threads:
            pp = f"{llama[t]['pp']:.2f}" if llama[t]["pp"] is not None else "NA"
            tg = f"{llama[t]['tg']:.2f}" if llama[t]["tg"] is not None else "NA"
            w.writerow(["llama_bench", t, pp, tg])

print("\n--- Summary CSV ---")
with open(summary_csv) as f:
    print(f.read(), end="")

def fmt(v):
    return f"{v:.2f}" if v is not None else "NA"

def ratio_str(a, b):
    if a is None or b is None or b == 0.0:
        return "NA"
    return f"{a/b:.2f}x"

print("\n--- Decode Throughput (tok/s, median) ---")
print("| Threads | exact | --fast | --fast --no-i8mm | THP=1 --fast | llama-bench | fast/llama |")
print("|---:|---:|---:|---:|---:|---:|---:|")
for t in threads:
    ex = med_val(data["exact"][t]["tg"])
    fa = med_val(data["fast"][t]["tg"])
    ni = med_val(data["fast_no_i8mm"][t]["tg"])
    th = med_val(data["thp_fast"][t]["tg"])
    lb = llama[t]["tg"] if has_llama else None
    print(f"| {t} | {fmt(ex)} | {fmt(fa)} | {fmt(ni)} | {fmt(th)} | {fmt(lb)} | {ratio_str(fa, lb)} |")

print("\n--- Prefill Throughput (tok/s, median) ---")
print("| Threads | exact | --fast | --fast --no-i8mm | THP=1 --fast | llama-bench | fast/llama |")
print("|---:|---:|---:|---:|---:|---:|---:|")
for t in threads:
    ex = med_val(data["exact"][t]["pp"])
    fa = med_val(data["fast"][t]["pp"])
    ni = med_val(data["fast_no_i8mm"][t]["pp"])
    th = med_val(data["thp_fast"][t]["pp"])
    lb = llama[t]["pp"] if has_llama else None
    print(f"| {t} | {fmt(ex)} | {fmt(fa)} | {fmt(ni)} | {fmt(th)} | {fmt(lb)} | {ratio_str(fa, lb)} |")
PYEOF
echo ""
echo "Outputs saved to ${OUT_DIR}/raw_runs.csv and ${OUT_DIR}/summary.csv"
