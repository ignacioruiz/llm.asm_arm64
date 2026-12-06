#!/usr/bin/env bash
# aarch64/tests/bench_g5_gate.sh — Paired ARM64 benchmark gate (Cobalt 100 /
# Cobalt 200 / Graviton5 / generic ARM64, Ubuntu 24.04+).
#
# Captures a self-contained platform & family fingerprint (fingerprint.txt,
# fingerprint.json, lscpu.txt, optional bwprobe.csv), builds default and THP=1
# asm-llm binaries, benchmarks variants (exact, --fast, --fast --no-i8mm,
# THP=1 --fast) against llama-bench (when MODEL_GGUF and LLAMA_BENCH are
# available), verifies greedy GEN_TOKENS determinism across reps & i8mm/sdot
# parity, and writes raw_runs.csv, summary.csv, and report.md.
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
#   RUN_BWPROBE (default: 1; set 0 to skip 2 GiB scripts/g5_bwprobe.c sweep)
#   BW_REPS     (default: 3)
#   FAMILY_TAG  (default: auto-detected from DMI + MIDR_EL1 / lscpu)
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
RUN_BWPROBE="${RUN_BWPROBE:-1}"
BW_REPS="${BW_REPS:-3}"
FAMILY_TAG="${FAMILY_TAG:-}"
OUT_DIR="${OUT_DIR:-/tmp/g5_gate_out}"

if [ -z "${MODEL_ASMBIN}" ] || [ ! -f "${MODEL_ASMBIN}" ]; then
    echo "Usage: $0 <model.asmbin> [model.gguf]" >&2
    echo "   or: MODEL_ASMBIN=<model.asmbin> [MODEL_GGUF=<model.gguf>] $0" >&2
    exit 2
fi

mkdir -p "${OUT_DIR}"

echo "=== [1/5] Capturing platform & CPU family fingerprint ==="
if command -v lscpu >/dev/null 2>&1; then
    lscpu > "${OUT_DIR}/lscpu.txt" 2>&1 || true
else
    printf "lscpu unavailable\n" > "${OUT_DIR}/lscpu.txt"
fi

# Optional 2 GiB memory-bandwidth floor probe (scripts/g5_bwprobe.c)
BW_CSV="${OUT_DIR}/bwprobe.csv"
echo "threads,rep,gb_s" > "${BW_CSV}"
BW_STATUS="skipped"
if [ "${RUN_BWPROBE}" = "1" ] && [ -f "scripts/g5_bwprobe.c" ] && command -v gcc >/dev/null 2>&1; then
    MEM_AVAIL_KB=$(awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo 2>/dev/null || echo 0)
    if [ "${MEM_AVAIL_KB:-0}" -ge 2621440 ]; then
        BW_BIN=$(mktemp /tmp/g5_bwprobe.XXXXXX)
        trap 'rm -f "${BW_BIN:-}"' EXIT
        if gcc -O3 -pthread scripts/g5_bwprobe.c -o "${BW_BIN}" 2>/dev/null; then
            HOST_NCPUS=$(nproc 2>/dev/null || echo 1)
            BW_THREADS="1"
            if [ "${HOST_NCPUS}" -gt 1 ]; then
                BW_THREADS="1 ${HOST_NCPUS}"
            fi
            for bt in ${BW_THREADS}; do
                for ((r = 1; r <= BW_REPS; r++)); do
                    gb=$("${BW_BIN}" "${bt}" 2>/dev/null || echo "")
                    if [ -n "${gb}" ]; then
                        echo "${bt},${r},${gb}" >> "${BW_CSV}"
                    fi
                done
            done
            BW_STATUS="ok"
        else
            BW_STATUS="compile_failed"
        fi
        rm -f "${BW_BIN}"
        BW_BIN=""
    else
        BW_STATUS="skipped_low_mem (${MEM_AVAIL_KB:-0} KiB < 2621440 KiB)"
        echo "  -> skipping g5_bwprobe: ${BW_STATUS}"
    fi
fi

# Capture comprehensive offline fingerprint (JSON + human-readable TXT)
FP_JSON="${OUT_DIR}/fingerprint.json"
FP_TXT="${OUT_DIR}/fingerprint.txt"
FAMILY_ID=$(python3 - "${MODEL_ASMBIN}" "${MODEL_GGUF}" "${LLAMA_BENCH}" "${FAMILY_TAG}" "${OUT_DIR}/lscpu.txt" "${BW_CSV}" "${BW_STATUS}" "${FP_JSON}" "${FP_TXT}" "${THREADS}" "${N_TOK}" "${N_PROMPT}" "${REPS}" "${WARMUP}" <<'PYEOF'
import csv
import ctypes
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import struct
import subprocess
import sys

(
    model_asmbin,
    model_gguf,
    llama_bench,
    family_override,
    lscpu_path,
    bw_csv,
    bw_status,
    fp_json,
    fp_txt,
    threads_str,
    n_tok,
    n_prompt,
    reps,
    warmup,
) = sys.argv[1:15]

def read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None

def run_cmd(argv):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=15)
        out = (p.stdout or "").strip()
        return out if p.returncode == 0 and out else (out or (p.stderr or "").strip() or None)
    except Exception:
        return None

def first_line(s):
    if not s:
        return None
    return s.splitlines()[0].strip()

def sha256_file(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

# 1. OS & kernel
os_release = {}
osr_raw = read_text("/etc/os-release")
if osr_raw:
    for line in osr_raw.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            os_release[k.strip()] = v.strip().strip('"')

uname_str = " ".join(platform.uname())
page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else None
nproc_total = os.cpu_count()
try:
    aff_cpus = sorted(os.sched_getaffinity(0))
    aff_count = len(aff_cpus)
except Exception:
    aff_cpus = None
    aff_count = nproc_total

# 2. Cgroup CPU quota (v2 then v1)
cg_v2_max = read_text("/sys/fs/cgroup/cpu.max")
cg_v1_quota = read_text("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
cg_v1_period = read_text("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
cg_mode = "v2" if os.path.isfile("/sys/fs/cgroup/cgroup.controllers") else ("v1" if cg_v1_quota is not None else "unknown")

# 3. Cloud / DMI identifiers (strictly local sysfs, no network metadata calls)
dmi = {
    "sys_vendor": read_text("/sys/devices/virtual/dmi/id/sys_vendor"),
    "product_name": read_text("/sys/devices/virtual/dmi/id/product_name"),
    "product_version": read_text("/sys/devices/virtual/dmi/id/product_version"),
    "board_vendor": read_text("/sys/devices/virtual/dmi/id/board_vendor"),
    "board_name": read_text("/sys/devices/virtual/dmi/id/board_name"),
    "chassis_vendor": read_text("/sys/devices/virtual/dmi/id/chassis_vendor"),
    "chassis_asset_tag": read_text("/sys/devices/virtual/dmi/id/chassis_asset_tag"),
    "bios_vendor": read_text("/sys/devices/virtual/dmi/id/bios_vendor"),
}
dmi_blob = " ".join((v or "") for v in dmi.values()).lower()

# 4. lscpu & MIDR_EL1 decoding (with /proc/cpuinfo fallback for containers)
lscpu_raw = read_text(lscpu_path) or ""
lscpu_kv = {}
for line in lscpu_raw.splitlines():
    if ":" in line:
        k, v = line.split(":", 1)
        k = k.strip()
        if k not in lscpu_kv:
            lscpu_kv[k] = v.strip()

arm_parts = {
    0xD0C: "Neoverse-N1",
    0xD40: "Neoverse-V1",
    0xD49: "Neoverse-N2",
    0xD4F: "Neoverse-V2",
    0xD83: "Neoverse-V3AE",
    0xD84: "Neoverse-V3",
    0xD8E: "Neoverse-N3",
}
midr_raw = read_text("/sys/devices/system/cpu/cpu0/regs/identification/midr_el1")
midr_info = {"raw": midr_raw, "implementer": None, "variant": None, "partnum": None, "revision": None, "core_guess": None}
if midr_raw:
    try:
        mv = int(midr_raw, 16)
        imp = (mv >> 24) & 0xFF
        var = (mv >> 20) & 0xF
        part = (mv >> 4) & 0xFFF
        rev = mv & 0xF
        core_guess = arm_parts.get(part) if imp == 0x41 else ("Apple-Silicon" if imp == 0x61 else None)
        midr_info.update({
            "implementer": f"0x{imp:02x}",
            "variant": f"r{var}",
            "partnum": f"0x{part:03x}",
            "revision": f"p{rev}",
            "stepping": f"r{var}p{rev}",
            "core_guess": core_guess,
        })
    except ValueError:
        pass
else:
    cpuinfo = read_text("/proc/cpuinfo") or ""
    m_imp = re.search(r"^CPU implementer\s*:\s*(0x[0-9a-fA-F]+)", cpuinfo, re.M)
    m_var = re.search(r"^CPU variant\s*:\s*(0x[0-9a-fA-F]+|\d+)", cpuinfo, re.M)
    m_part = re.search(r"^CPU part\s*:\s*(0x[0-9a-fA-F]+)", cpuinfo, re.M)
    m_rev = re.search(r"^CPU revision\s*:\s*(0x[0-9a-fA-F]+|\d+)", cpuinfo, re.M)
    if m_imp and m_part:
        imp = int(m_imp.group(1), 0)
        part = int(m_part.group(1), 0)
        var = int(m_var.group(1), 0) if m_var else 0
        rev = int(m_rev.group(1), 0) if m_rev else 0
        core_guess = arm_parts.get(part) if imp == 0x41 else ("Apple-Silicon" if imp == 0x61 else None)
        midr_info.update({
            "implementer": f"0x{imp:02x}",
            "variant": f"r{var}",
            "partnum": f"0x{part:03x}",
            "revision": f"p{rev}",
            "stepping": f"r{var}p{rev}",
            "core_guess": core_guess,
        })

# Parse CPU L2 size per core from sysfs if exposed
l2_size_sysfs = None
for idx in range(8):
    lvl = read_text(f"/sys/devices/system/cpu/cpu0/cache/index{idx}/level")
    if lvl == "2":
        l2_size_sysfs = read_text(f"/sys/devices/system/cpu/cpu0/cache/index{idx}/size")
        break

l3_size_sysfs = None
for idx in range(8):
    lvl = read_text(f"/sys/devices/system/cpu/cpu0/cache/index{idx}/level")
    if lvl == "3":
        l3_size_sysfs = read_text(f"/sys/devices/system/cpu/cpu0/cache/index{idx}/size")
        break

# Cloud provider + family classification (offline)
model_name = (lscpu_kv.get("Model name") or midr_info.get("core_guess") or "").strip()
mn_low = model_name.lower()
hv_vendor = (lscpu_kv.get("Hypervisor vendor") or "").lower()

if (
    "microsoft" in dmi_blob
    or "7783-7084-3265-9085-8269-3286-77" in dmi_blob
    or "microsoft" in hv_vendor
    or "hyper-v" in hv_vendor
):
    cloud = "azure"
elif "amazon" in dmi_blob or "ec2" in dmi_blob or "amazon" in hv_vendor or "nitro" in hv_vendor:
    cloud = "aws"
elif "google" in dmi_blob or "google" in hv_vendor:
    cloud = "gcp"
elif "apple" in dmi_blob or "apple" in hv_vendor or midr_info.get("implementer") == "0x61":
    cloud = "apple"
else:
    cloud = "generic"

partnum = midr_info.get("partnum")
if family_override:
    family_id = family_override
elif cloud == "azure" and (partnum == "0xd49" or "neoverse-n2" in mn_low):
    family_id = "azure-cobalt100"
elif cloud == "azure" and (partnum in ("0xd84", "0xd83") or "neoverse-v3" in mn_low):
    family_id = "azure-cobalt200"
elif cloud == "aws" and (partnum in ("0xd84", "0xd83") or "neoverse-v3" in mn_low):
    family_id = "aws-graviton5"
elif cloud == "aws" and (partnum == "0xd4f" or "neoverse-v2" in mn_low):
    family_id = "aws-graviton4"
elif cloud == "aws" and (partnum == "0xd40" or "neoverse-v1" in mn_low):
    family_id = "aws-graviton3"
elif cloud == "aws" and (partnum == "0xd0c" or "neoverse-n1" in mn_low):
    family_id = "aws-graviton2"
elif cloud == "gcp" and (partnum == "0xd4f" or "neoverse-v2" in mn_low):
    family_id = "gcp-axion"
elif partnum in ("0xd84", "0xd83") or "neoverse-v3" in mn_low:
    family_id = f"{cloud}-neoverse-v3"
elif partnum == "0xd49" or "neoverse-n2" in mn_low:
    family_id = f"{cloud}-neoverse-n2"
elif partnum == "0xd4f" or "neoverse-v2" in mn_low:
    family_id = f"{cloud}-neoverse-v2"
elif cloud == "apple":
    family_id = "apple-silicon-vm"
else:
    slug = re.sub(r"[^a-z0-9]+", "-", mn_low).strip("-") or platform.machine().lower()
    family_id = f"{cloud}-{slug}"

# 5. AT_HWCAP / AT_HWCAP2 via libc getauxval
hwcap = None
hwcap2 = None
try:
    libc = ctypes.CDLL(None)
    libc.getauxval.argtypes = [ctypes.c_ulong]
    libc.getauxval.restype = ctypes.c_ulong
    hwcap = int(libc.getauxval(16))   # AT_HWCAP
    hwcap2 = int(libc.getauxval(26))  # AT_HWCAP2
except Exception:
    pass

hwcap_decoded = {}
if hwcap is not None and hwcap2 is not None:
    hwcap_decoded = {
        "atomics_lse": bool(hwcap & (1 << 8)),
        "fphp": bool(hwcap & (1 << 9)),
        "asimdhp": bool(hwcap & (1 << 10)),
        "asimddp_dotprod": bool(hwcap & (1 << 20)),
        "sve": bool(hwcap & (1 << 22)),
        "sve2": bool(hwcap2 & (1 << 1)),
        "i8mm": bool(hwcap2 & (1 << 13)),
        "bf16": bool(hwcap2 & (1 << 14)),
    }

# 6. Frequency / governor / timer (useful for Cobalt 200 deterministic vs boost)
cpufreq = {
    "governor": read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
    "scaling_cur_khz": read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
    "scaling_min_khz": read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq"),
    "scaling_max_khz": read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"),
    "cpuinfo_max_khz": read_text("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq"),
}

# 7. Memory, THP, NUMA, and model mount options (detects tmpfs huge=always)
meminfo_raw = read_text("/proc/meminfo") or ""
mem_kv = {}
for key in ("MemTotal", "MemFree", "MemAvailable", "AnonHugePages", "ShmemHugePages", "HugePages_Total", "Hugepagesize"):
    m = re.search(rf"^{key}:\s+(.+)$", meminfo_raw, re.M)
    if m:
        mem_kv[key] = m.group(1).strip()

thp = {
    "enabled": read_text("/sys/kernel/mm/transparent_hugepage/enabled"),
    "defrag": read_text("/sys/kernel/mm/transparent_hugepage/defrag"),
    "shmem_enabled": read_text("/sys/kernel/mm/transparent_hugepage/shmem_enabled"),
}

numa_online = read_text("/sys/devices/system/node/online")
numa_hw = run_cmd(["numactl", "--hardware"]) if shutil.which("numactl") else None
numa_nodes_count = None
if numa_online:
    nodes = set()
    for part in numa_online.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            if a.isdigit() and b.isdigit():
                nodes.update(range(int(a), int(b) + 1))
        elif part.isdigit():
            nodes.add(int(part))
    numa_nodes_count = len(nodes)

def mount_info_for(path):
    if not path or not os.path.exists(path):
        return None
    rp = os.path.realpath(path)
    if shutil.which("findmnt"):
        out = run_cmd(["findmnt", "-n", "-o", "TARGET,FSTYPE,OPTIONS", "--target", rp])
        if out:
            return out
    # Fallback: parse /proc/mounts longest matching prefix
    mounts = read_text("/proc/mounts") or ""
    best = None
    for line in mounts.splitlines():
        cols = line.split()
        if len(cols) >= 4:
            tgt, fstype, opts = cols[1], cols[2], cols[3]
            if rp == tgt or rp.startswith(tgt.rstrip("/") + "/"):
                if best is None or len(tgt) > len(best[0]):
                    best = (tgt, fstype, opts)
    return " ".join(best) if best else None

# 8. Bandwidth probe medians
bw_medians = {}
if os.path.isfile(bw_csv):
    by_t = {}
    with open(bw_csv, newline="") as f:
        for row in csv.DictReader(f):
            try:
                bt = int(row["threads"])
                by_t.setdefault(bt, []).append(float(row["gb_s"]))
            except (KeyError, ValueError):
                pass
    for bt, vals in sorted(by_t.items()):
        bw_medians[str(bt)] = round(statistics.median(vals), 2)

# 9. Toolchain & repo state
git_sha = run_cmd(["git", "rev-parse", "HEAD"])
git_short = run_cmd(["git", "rev-parse", "--short", "HEAD"])
git_dirty = bool(run_cmd(["git", "status", "--porcelain"]))
toolchain = {
    "as": first_line(run_cmd(["aarch64-linux-gnu-as", "--version"]) or run_cmd(["as", "--version"])),
    "ld": first_line(run_cmd(["aarch64-linux-gnu-ld", "--version"]) or run_cmd(["ld", "--version"])),
    "gcc": first_line(run_cmd(["gcc", "--version"])),
    "clang": first_line(run_cmd(["clang", "--version"])),
    "python3": platform.python_version(),
    "llama_bench_path": shutil.which(llama_bench) or (llama_bench if os.path.isfile(llama_bench) else None),
}

# 10. Model metadata (.asmbin header + sha256)
asmbin_meta = {"path": os.path.abspath(model_asmbin), "size_bytes": os.path.getsize(model_asmbin)}
asmbin_meta["mount"] = mount_info_for(model_asmbin)
asmbin_meta["sha256"] = sha256_file(model_asmbin)
with open(model_asmbin, "rb") as f:
    hdr = f.read(128)
if len(hdr) == 128 and hdr[:4] == b"ASML":
    vals = struct.unpack_from("<4sIIIIIIIIIffIIIIQQQQQQ", hdr, 0)
    ver, dim, hdim, n_lay, n_h, n_kvh, hd, vocab, mseq = vals[1:10]
    flags = vals[15]
    is_fp16 = (ver >= 2) or bool(flags & 4)
    asmbin_meta["header"] = {
        "version": ver,
        "dim": dim,
        "hidden_dim": hdim,
        "n_layers": n_lay,
        "n_heads": n_h,
        "n_kv_heads": n_kvh,
        "head_dim": hd,
        "vocab_size": vocab,
        "max_seq_len": mseq,
        "flags": f"0x{flags:x}",
        "scale_dtype": "fp16" if is_fp16 else "fp32",
    }

gguf_meta = None
if model_gguf and os.path.isfile(model_gguf):
    gguf_meta = {
        "path": os.path.abspath(model_gguf),
        "size_bytes": os.path.getsize(model_gguf),
        "mount": mount_info_for(model_gguf),
        "sha256": sha256_file(model_gguf),
    }

# Estimate active weight bytes read per decode token (embed/lm_head + layers)
# Using total asmbin file_size minus off_embed as a tight upper bound for streaming bytes.
decode_weight_gb = None
if len(hdr) == 128 and hdr[:4] == b"ASML":
    off_embed = struct.unpack_from("<Q", hdr, 72)[0]
    hdr_fsize = struct.unpack_from("<Q", hdr, 104)[0]
    if hdr_fsize > off_embed:
        decode_weight_gb = round((hdr_fsize - off_embed) / 1e9, 6)

fp = {
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "family_id": family_id,
    "cloud_detected": cloud,
    "hostname": platform.node(),
    "os": {
        "pretty_name": os_release.get("PRETTY_NAME"),
        "id": os_release.get("ID"),
        "version_id": os_release.get("VERSION_ID"),
        "codename": os_release.get("VERSION_CODENAME"),
        "kernel_uname": uname_str,
        "page_size_bytes": page_size,
    },
    "cpu": {
        "arch": platform.machine(),
        "model_name": model_name or None,
        "nproc_total": nproc_total,
        "affinity_count": aff_count,
        "threads_per_core": lscpu_kv.get("Thread(s) per core"),
        "l1d_lscpu": lscpu_kv.get("L1d"),
        "l1i_lscpu": lscpu_kv.get("L1i"),
        "l2_lscpu": lscpu_kv.get("L2"),
        "l3_lscpu": lscpu_kv.get("L3"),
        "l2_per_core_sysfs": l2_size_sysfs,
        "l3_sysfs": l3_size_sysfs,
        "midr_el1": midr_info,
        "hwcap_hex": f"0x{hwcap:x}" if hwcap is not None else None,
        "hwcap2_hex": f"0x{hwcap2:x}" if hwcap2 is not None else None,
        "features": hwcap_decoded,
        "cpufreq": cpufreq,
    },
    "dmi": dmi,
    "cgroup": {
        "mode": cg_mode,
        "v2_cpu_max": cg_v2_max,
        "v1_cfs_quota_us": cg_v1_quota,
        "v1_cfs_period_us": cg_v1_period,
    },
    "numa": {
        "online": numa_online,
        "node_count": numa_nodes_count,
        "auto_interleave_eligible": bool(numa_nodes_count and numa_nodes_count >= 2),
    },
    "memory": mem_kv,
    "thp": thp,
    "bwprobe": {
        "status": bw_status,
        "median_gb_s": bw_medians,
        "decode_weight_gb_est": decode_weight_gb,
    },
    "repo": {
        "git_sha": git_sha,
        "git_short": git_short,
        "git_dirty": git_dirty,
    },
    "toolchain": toolchain,
    "models": {
        "asmbin": asmbin_meta,
        "gguf": gguf_meta,
    },
    "bench_config": {
        "threads": [int(x) for x in threads_str.split()],
        "n_tok": int(n_tok),
        "n_prompt_requested": int(n_prompt),
        "reps": int(reps),
        "warmup": int(warmup),
    },
}

with open(fp_json, "w", encoding="utf-8") as f:
    json.dump(fp, f, indent=2)
    f.write("\n")

lines = [
    f"=== llm.asm_arm64 Platform Fingerprint ({family_id}) ===",
    f"Timestamp (UTC) : {fp['timestamp_utc']}",
    f"Family ID       : {family_id} (cloud={cloud})",
    f"Hostname        : {fp['hostname']}",
    f"OS              : {fp['os']['pretty_name']} ({fp['os']['codename']})",
    f"Kernel          : {uname_str}",
    f"Page Size       : {page_size} B",
    f"CPU Model       : {model_name or 'unknown'} (nproc={nproc_total}, affinity={aff_count}, threads/core={lscpu_kv.get('Thread(s) per core')})",
    f"MIDR_EL1        : {midr_raw or 'unavailable'} (imp={midr_info['implementer']} part={midr_info['partnum']} {midr_info.get('stepping', '')} guess={midr_info['core_guess']})",
    f"Caches          : L1d={lscpu_kv.get('L1d')} | L2={lscpu_kv.get('L2')} (per-core sysfs={l2_size_sysfs}) | L3={lscpu_kv.get('L3')} (sysfs={l3_size_sysfs})",
    f"HWCAP / HWCAP2  : {fp['cpu']['hwcap_hex']} / {fp['cpu']['hwcap2_hex']}",
    f"ISA Active      : dotprod={hwcap_decoded.get('asimddp_dotprod')} lse={hwcap_decoded.get('atomics_lse')} i8mm={hwcap_decoded.get('i8mm')} bf16={hwcap_decoded.get('bf16')} sve={hwcap_decoded.get('sve')} sve2={hwcap_decoded.get('sve2')}",
    f"CPUFreq         : gov={cpufreq['governor']} cur={cpufreq['scaling_cur_khz']} kHz max={cpufreq['scaling_max_khz'] or cpufreq['cpuinfo_max_khz']} kHz",
    f"DMI             : vendor={dmi['sys_vendor']} product={dmi['product_name']} board={dmi['board_name']}",
    f"Cgroup          : mode={cg_mode} v2_cpu_max={cg_v2_max} v1_quota={cg_v1_quota}/{cg_v1_period}",
    f"NUMA            : online={numa_online} (nodes={numa_nodes_count}, auto_MPOL_INTERLEAVE={fp['numa']['auto_interleave_eligible']})",
    f"Memory          : total={mem_kv.get('MemTotal')} avail={mem_kv.get('MemAvailable')} hugepagesize={mem_kv.get('Hugepagesize')}",
    f"THP             : enabled={thp['enabled']} | defrag={thp['defrag']} | shmem={thp['shmem_enabled']}",
    f"BW Probe (2 GB) : status={bw_status} medians_GB_s={bw_medians} est_weight_GB={decode_weight_gb}",
    f"Repo Commit     : {git_sha} (dirty={git_dirty})",
    f"Toolchain (as)  : {toolchain['as']}",
    f"Toolchain (gcc) : {toolchain['gcc']}",
    f"Toolchain(clang): {toolchain['clang']}",
    f"Model (.asmbin) : {asmbin_meta['path']} ({asmbin_meta['size_bytes']} B, sha256={asmbin_meta['sha256']})",
    f"  mount         : {asmbin_meta['mount']}",
    f"  header        : {asmbin_meta.get('header')}",
]
if gguf_meta:
    lines.extend([
        f"Model (.gguf)   : {gguf_meta['path']} ({gguf_meta['size_bytes']} B, sha256={gguf_meta['sha256']})",
        f"  mount         : {gguf_meta['mount']}",
    ])
if numa_hw:
    lines.extend(["", "--- numactl --hardware ---", numa_hw])

with open(fp_txt, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(family_id)
PYEOF
)
echo "  -> Detected family: ${FAMILY_ID}"
echo "  -> Saved: ${FP_TXT}, ${FP_JSON}, ${OUT_DIR}/lscpu.txt"

echo "=== [2/5] Building default & THP=1 asm-llm binaries ==="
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
echo "family,variant,threads,rep,prefill_tps,decode_tps,gen_tokens_sha" > "${RAW_CSV}"

run_asm_cell() {
    local variant="$1"
    local bin="$2"
    local t="$3"
    shift 3
    local extra=("$@")

    local i out pf_tps dc_tps gtoks gsha
    for ((i = 0; i < WARMUP; i++)); do
        "${bin}" -m "${MODEL_ASMBIN}" "${PREFILL_ARGS[@]}" -n 1 -t "${t}" "${extra[@]}" >/dev/null 2>&1 || true
        "${bin}" -m "${MODEL_ASMBIN}" -p "${DECODE_PROMPT}" -n "${N_TOK}" -t "${t}" "${extra[@]}" >/dev/null 2>&1 || true
    done

    for ((i = 1; i <= REPS; i++)); do
        out=$("${bin}" -m "${MODEL_ASMBIN}" "${PREFILL_ARGS[@]}" -n 1 -t "${t}" "${extra[@]}" 2>&1)
        pf_tps=$(printf '%s\n' "${out}" | sed -n 's/.*prefill:.*(\([0-9.]*\) tok\/s).*/\1/p' | tail -n 1)

        out=$("${bin}" -m "${MODEL_ASMBIN}" -p "${DECODE_PROMPT}" -n "${N_TOK}" -t "${t}" --print-tokens "${extra[@]}" 2>&1)
        dc_tps=$(printf '%s\n' "${out}" | sed -n 's/.*decode :.*(\([0-9.]*\) tok\/s.*/\1/p' | tail -n 1)
        gtoks=$(printf '%s\n' "${out}" | sed -n 's/^GEN_TOKENS://p' | tail -n 1)
        if [ -n "${gtoks}" ]; then
            gsha=$(printf '%s' "${gtoks}" | sha256sum | cut -c1-12)
        else
            gsha="NA"
        fi

        echo "${FAMILY_ID},${variant},${t},${i},${pf_tps:-NA},${dc_tps:-NA},${gsha}" >> "${RAW_CSV}"
    done
}

echo "=== [3/5] Running asm-llm variants (FAMILY='${FAMILY_ID}', THREADS='${THREADS}', N_TOK=${N_TOK}, EFF_PROMPT=${EFF_PROMPT}, REPS=${REPS}) ==="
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
    echo "=== [4/5] Running llama-bench (threads=${T_CSV}, p=${EFF_PROMPT}, n=${N_TOK}, reps=${REPS}) ==="
    "${LLAMA_BENCH}" -m "${MODEL_GGUF}" -t "${T_CSV}" -p "${EFF_PROMPT}" -n 0 -ngl 0 -r "${REPS}" -o csv > "${OUT_DIR}/llama_pp.csv"
    "${LLAMA_BENCH}" -m "${MODEL_GGUF}" -t "${T_CSV}" -p 0 -n "${N_TOK}" -ngl 0 -r "${REPS}" -o csv > "${OUT_DIR}/llama_tg.csv"
    cat "${OUT_DIR}/llama_pp.csv" "${OUT_DIR}/llama_tg.csv" > "${LLAMA_CSV}"
else
    echo "=== [4/5] Skipping llama-bench (MODEL_GGUF or LLAMA_BENCH not available) ==="
fi

echo "=== [5/5] Aggregating CSV & Markdown report ==="
python3 - "${RAW_CSV}" "${LLAMA_CSV}" "${OUT_DIR}/summary.csv" "${OUT_DIR}/report.md" "${FP_JSON}" "${THREADS}" "${HAS_LLAMA}" "${BIN_DEF}" "${BIN_THP}" "${EFF_PROMPT}" <<'PYEOF'
import csv
import json
import os
import statistics
import sys

(
    raw_csv,
    llama_csv,
    summary_csv,
    report_md,
    fp_json,
    threads_str,
    has_llama,
    bin_def,
    bin_thp,
    eff_prompt,
) = sys.argv[1:11]
threads = [int(x) for x in threads_str.split()]
has_llama = (has_llama == "1")

with open(fp_json, "r", encoding="utf-8") as f:
    fp = json.load(f)

family = fp["family_id"]
fp["binaries"] = {
    "default_bytes": os.path.getsize(bin_def) if os.path.isfile(bin_def) else None,
    "thp_bytes": os.path.getsize(bin_thp) if os.path.isfile(bin_thp) else None,
}
fp["bench_config"]["n_prompt_effective"] = int(eff_prompt)

variants = ["exact", "fast", "fast_no_i8mm", "thp_fast"]
data = {v: {t: {"pp": [], "tg": [], "sha": set()} for t in threads} for v in variants}

with open(raw_csv, newline="") as f:
    for row in csv.DictReader(f):
        v = row["variant"]
        t = int(row["threads"])
        if row["prefill_tps"] != "NA":
            data[v][t]["pp"].append(float(row["prefill_tps"]))
        if row["decode_tps"] != "NA":
            data[v][t]["tg"].append(float(row["decode_tps"]))
        if row.get("gen_tokens_sha") and row["gen_tokens_sha"] != "NA":
            data[v][t]["sha"].add(row["gen_tokens_sha"])

llama = {t: {"pp": None, "tg": None} for t in threads}
llama_commit = None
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
            if llama_commit is None and d.get("build_commit"):
                llama_commit = d["build_commit"]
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

if llama_commit:
    fp["toolchain"]["llama_bench_commit"] = llama_commit

# Re-save fingerprint.json with binary sizes, eff_prompt, and llama_bench_commit
with open(fp_json, "w", encoding="utf-8") as f:
    json.dump(fp, f, indent=2)
    f.write("\n")

def med_val(vals):
    return statistics.median(vals) if vals else None

def med_str(vals):
    v = med_val(vals)
    return f"{v:.2f}" if v is not None else "NA"

def fmt(v):
    return f"{v:.2f}" if v is not None else "NA"

def ratio_str(a, b):
    if a is None or b is None or b == 0.0:
        return "NA"
    return f"{a/b:.2f}x"

bw_med = fp.get("bwprobe", {}).get("median_gb_s") or {}
wt_gb = fp.get("bwprobe", {}).get("decode_weight_gb_est")

def bw_pct(dc_tps, t):
    if dc_tps is None or not wt_gb or not bw_med:
        return "NA"
    bw = bw_med.get("1") if t == 1 else max(bw_med.values())
    if not bw or bw <= 0.0:
        return "NA"
    floor_tps = bw / wt_gb
    return f"{(dc_tps / floor_tps) * 100.0:.1f}%"

# Check determinism & fast == fast_no_i8mm == thp_fast token-chain identity
det_notes = []
for v in variants:
    shas = set().union(*(data[v][t]["sha"] for t in threads))
    if len(shas) > 1:
        det_notes.append(f"WARN: {v} GEN_TOKENS varied across reps/threads: {sorted(shas)}")
fast_shas = set().union(*(data[v][t]["sha"] for v in ("fast", "fast_no_i8mm", "thp_fast") for t in threads))
if len(fast_shas) == 1:
    det_notes.append(f"PASS: fast == fast_no_i8mm == thp_fast identical across all reps/threads (sha={next(iter(fast_shas))})")
elif len(fast_shas) > 1:
    det_notes.append(f"WARN: fast variants diverged: {sorted(fast_shas)}")

with open(summary_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["family", "variant", "threads", "prefill_med_tok_s", "decode_med_tok_s", "decode_bw_floor_pct", "det_ok"])
    for v in variants:
        for t in threads:
            dc = med_val(data[v][t]["tg"])
            det = "1" if len(data[v][t]["sha"]) <= 1 else "0"
            w.writerow([family, v, t, med_str(data[v][t]["pp"]), med_str(data[v][t]["tg"]), bw_pct(dc, t), det])
    if has_llama:
        for t in threads:
            pp = f"{llama[t]['pp']:.2f}" if llama[t]["pp"] is not None else "NA"
            tg = f"{llama[t]['tg']:.2f}" if llama[t]["tg"] is not None else "NA"
            w.writerow([family, "llama_bench", t, pp, tg, bw_pct(llama[t]["tg"], t), "NA"])

feats = fp["cpu"].get("features") or {}
midr = fp["cpu"].get("midr_el1") or {}
asm_hdr = fp["models"]["asmbin"].get("header") or {}
md = [
    f"# Gate-5 Benchmark Report — `{family}`",
    "",
    "## Platform Fingerprint",
    "| Field | Value |",
    "|---|---|",
    f"| **Family / Cloud** | `{family}` (`{fp['cloud_detected']}`) |",
    f"| **Timestamp (UTC)** | `{fp['timestamp_utc']}` |",
    f"| **OS / Kernel** | {fp['os'].get('pretty_name')} — `{fp['os'].get('kernel_uname')}` |",
    f"| **Page Size / THP** | `{fp['os'].get('page_size_bytes')} B` / `{fp['thp'].get('enabled')}` |",
    f"| **CPU / MIDR** | `{fp['cpu'].get('model_name')}` (`{midr.get('raw') or 'n/a'}`, `nproc={fp['cpu'].get('nproc_total')}`, `aff={fp['cpu'].get('affinity_count')}`) |",
    f"| **Caches** | L1d `{fp['cpu'].get('l1d_lscpu')}`, L2 `{fp['cpu'].get('l2_lscpu')}` (sysfs `{fp['cpu'].get('l2_per_core_sysfs')}`), L3 `{fp['cpu'].get('l3_lscpu')}` |",
    f"| **HWCAP / ISA** | `{fp['cpu'].get('hwcap_hex')}` / `{fp['cpu'].get('hwcap2_hex')}` (`dotprod={feats.get('asimddp_dotprod')}`, `lse={feats.get('atomics_lse')}`, **`i8mm={feats.get('i8mm')}`**, `sve2={feats.get('sve2')}`) |",
    f"| **NUMA / Cgroup** | nodes=`{fp['numa'].get('online')}` (count=`{fp['numa'].get('node_count')}`, auto-interleave=`{fp['numa'].get('auto_interleave_eligible')}`) / cgroup `{fp['cgroup'].get('mode')}` (`cpu.max={fp['cgroup'].get('v2_cpu_max')}`) |",
    f"| **BW Probe (2 GB)** | status=`{fp['bwprobe'].get('status')}`, medians(GB/s)=`{bw_med}`, est_weights=`{wt_gb} GB` |",
    f"| **Repo / Binaries** | `{fp['repo'].get('git_short')}` (dirty=`{fp['repo'].get('git_dirty')}`), `asm-llm={fp['binaries']['default_bytes']} B`, `thp={fp['binaries']['thp_bytes']} B` |",
    f"| **Model (.asmbin)** | `v{asm_hdr.get('version')}` `{asm_hdr.get('scale_dtype')}` (`dim={asm_hdr.get('dim')}`, `layers={asm_hdr.get('n_layers')}`, `sha256={(fp['models']['asmbin'].get('sha256') or '')[:16]}…`) |",
    f"| **Model Mount** | `{fp['models']['asmbin'].get('mount')}` |",
    f"| **llama-bench** | `{fp['toolchain'].get('llama_bench_commit') or ('present' if has_llama else 'skipped')}` |",
    "",
    "## Decode Throughput (tok/s, median)",
    "| Threads | exact | --fast | --fast --no-i8mm | THP=1 --fast | i8mm/sdot | llama-bench | fast/llama | fast %BW |",
    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for t in threads:
    ex = med_val(data["exact"][t]["tg"])
    fa = med_val(data["fast"][t]["tg"])
    ni = med_val(data["fast_no_i8mm"][t]["tg"])
    th = med_val(data["thp_fast"][t]["tg"])
    lb = llama[t]["tg"] if has_llama else None
    md.append(f"| {t} | {fmt(ex)} | {fmt(fa)} | {fmt(ni)} | {fmt(th)} | {ratio_str(fa, ni)} | {fmt(lb)} | {ratio_str(fa, lb)} | {bw_pct(fa, t)} |")

md.extend([
    "",
    "## Prefill Throughput (tok/s, median)",
    "| Threads | exact | --fast | --fast --no-i8mm | THP=1 --fast | i8mm/sdot | llama-bench | fast/llama |",
    "|---:|---:|---:|---:|---:|---:|---:|---:|",
])
for t in threads:
    ex = med_val(data["exact"][t]["pp"])
    fa = med_val(data["fast"][t]["pp"])
    ni = med_val(data["fast_no_i8mm"][t]["pp"])
    th = med_val(data["thp_fast"][t]["pp"])
    lb = llama[t]["pp"] if has_llama else None
    md.append(f"| {t} | {fmt(ex)} | {fmt(fa)} | {fmt(ni)} | {fmt(th)} | {ratio_str(fa, ni)} | {fmt(lb)} | {ratio_str(fa, lb)} |")

if det_notes:
    md.extend(["", "## Determinism & Parity Guard"])
    for note in det_notes:
        md.append(f"- {note}")

report_text = "\n".join(md) + "\n"
with open(report_md, "w", encoding="utf-8") as f:
    f.write(report_text)

print("\n--- Summary CSV ---")
with open(summary_csv, encoding="utf-8") as f:
    print(f.read(), end="")
print("\n" + report_text, end="")
PYEOF

echo ""
echo "Outputs saved to ${OUT_DIR}/:"
echo "  - fingerprint.txt  (human-readable platform/family capture)"
echo "  - fingerprint.json (machine-readable metadata for cross-family diffs)"
echo "  - lscpu.txt        (raw lscpu dump)"
echo "  - bwprobe.csv      (2 GiB sequential read bandwidth probe)"
echo "  - raw_runs.csv     (per-rep prefill/decode tok/s + GEN_TOKENS sha256)"
echo "  - summary.csv      (median tok/s tagged with family=${FAMILY_ID})"
echo "  - report.md        (combined Markdown report)"
