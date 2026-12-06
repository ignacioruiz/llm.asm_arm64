#!/usr/bin/env python3
"""
aarch64/tests/test_phase3.py — Phase 3 QA Gate Verification Suite.

Covers:
  1. Opcode, cache-line alignment, dual-assembler & bare-metal seam verification:
     - Default threads.o: LSE (ldaddal, casal, swpal) present, 0 ldaxr/stlxr,
       0 yield, isb present, dmb ish present, 128B .bss alignment via nm -n &
       readelf -SW, 0 svc, 0 sys_* in nm -u, 0 x18/w18.
     - A64_PORTABLE=1 threads.o: 0 ldaddal/casal/swpal, ldaxr/stlxr present,
       0 yield, isb present, 0 svc, 0 sys_* in nm -u.
     - Dual-assembler clean build under BOTH GNU as and clang for default,
       A64_PORTABLE=1, and SPIN_LIMIT=2.
     - tp_hal_linux.o private futexes in tp_hal_sleep/wake + shared FUTEX_WAIT
       in tp_hal_join.
     - ELF hardening (GNU_STACK=RW, no RWE, no .dynsym, stripped).
  2. Multi-thread stress & determinism across -t 1, 2, 4, 8, 16, 33:
     - Default LSE build: byte-identical logits & tokens vs -t 1 (exact & --fast)
       + strace -c -f low futex count on -t 4 -n 8.
     - SPIN_LIMIT=2 LSE build: 3 rounds across -t 1, 2, 4, 8, 16, 33 with 0
       deadlocks, active futex usage verified, byte-identical logits & tokens.
     - A64_PORTABLE=1 SPIN_LIMIT=2 LL/SC build: 3 rounds across -t 1, 2, 4, 8,
       16, 33 with 0 deadlocks & byte-identical logits & tokens.
     - qemu-aarch64: -t 2 and -t 4 succeed with byte-identical outputs on BOTH
       default LSE and A64_PORTABLE=1 builds.
  3. Auto thread count & NUMA verification:
     - Default asm-llm (no -t) prints threads=<min(32, usable_cpus)>.
     - taskset -c 0-1 prints threads=2; taskset -c 0 prints threads=1;
       taskset -c 0-1 -t 4 overrides to threads=4.
     - strace verifies -t 4 (and -t 3) probes /sys/devices/system/node/online
       BEFORE model_init opens the model, while -t 2 (and -t 1) skips it.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_synth_asmbin import generate_synth_asmbin


def parse_gen_tokens(stderr_text: str):
    m = re.search(r"GEN_TOKENS:\s*(.*)", stderr_text)
    if not m:
        return None
    raw = m.group(1).strip()
    if not raw:
        return []
    return [int(x) for x in raw.split(",") if x.strip()]


def parse_threads(stderr_text: str):
    m = re.search(r"threads=(\d+)", stderr_text)
    return int(m.group(1)) if m else None


def parse_strace_futex_count(stderr_text: str):
    if "Operation not permitted" in stderr_text or "ptrace" in stderr_text.lower():
        return None, stderr_text.strip().splitlines()[0]
    for line in stderr_text.splitlines():
        m = re.match(r"^\s*[\d.]+\s+[\d.]+\s+\d+\s+(\d+)\s+(?:\d+\s+)?futex\s*$", line)
        if m:
            return int(m.group(1)), None
    return 0, None


def run_infer(binary: str, model_path: str, threads: int, n_toks: int = 4,
              extra_args=None, qemu: bool = False, timeout: int = 30):
    fd, logits_path = tempfile.mkstemp(prefix="p3_logits_", suffix=".bin", dir="/tmp")
    os.close(fd)
    try:
        cmd = []
        if qemu:
            cmd.extend(["qemu-aarch64", "-cpu", "max"])
        cmd.extend([
            binary, "-m", model_path, "-p", "hi", "-n", str(n_toks),
            "-t", str(threads), "--print-tokens", "--dump-logits", logits_path,
        ])
        if extra_args:
            cmd.extend(extra_args)
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        logits = b""
        if os.path.exists(logits_path):
            with open(logits_path, "rb") as f:
                logits = f.read()
        toks = parse_gen_tokens(p.stderr)
        thr = parse_threads(p.stderr)
        return p.returncode, logits, toks, thr, p.stderr
    finally:
        if os.path.exists(logits_path):
            os.unlink(logits_path)


def build_variant(build_dir: str, extra_make_args):
    if os.path.exists(build_dir):
        shutil.rmtree(build_dir)
    cmd = ["make", "-f", "aarch64/Makefile.aarch64", f"BUILD={build_dir}"] + extra_make_args + ["llm"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return p.returncode == 0, p.stderr.strip() or p.stdout.strip()


def expected_usable_cpus():
    # Match sys_usable_cpus: min(sched_getaffinity popcount, cgroup quota ceil)
    aff = len(os.sched_getaffinity(0))
    cg = None
    try:
        with open("/sys/fs/cgroup/cpu.max", "r", encoding="utf-8") as f:
            parts = f.read().strip().split()
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                q, p = int(parts[0]), int(parts[1])
                if q > 0 and p > 0:
                    cg = max(1, (q - 1) // p + 1)
    except OSError:
        pass
    if cg is None:
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r", encoding="utf-8") as fq, \
                 open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r", encoding="utf-8") as fp:
                q_s, p_s = fq.read().strip(), fp.read().strip()
                if q_s.isdigit() and p_s.isdigit():
                    q, p = int(q_s), int(p_s)
                    if q > 0 and p > 0:
                        cg = max(1, (q - 1) // p + 1)
        except OSError:
            pass
    usable = min(aff, cg) if cg is not None else aff
    return max(1, min(32, usable))


def main():
    ap = argparse.ArgumentParser(description="Phase 3 QA Gate Suite")
    ap.add_argument("--bin", default="aarch64/build/asm-llm")
    ap.add_argument("--threads-obj", default="aarch64/build/threads.o")
    ap.add_argument("--hal-obj", default="aarch64/build/tp_hal_linux.o")
    args = ap.parse_args()

    results = []

    def record(name: str, ok: bool, detail: str):
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name:<50s} {detail}", flush=True)
        results.append((name, ok, detail))

    tmp_dirs = [
        "/tmp/p3_build_spin2",
        "/tmp/p3_build_port_spin2",
        "/tmp/p3_build_port",
    ]
    model_path = "/tmp/p3_synth_v2.asmbin"

    try:
        # ==================== 1. Opcode, Alignment & Seam Verification ====================
        dis_def = subprocess.run(
            ["aarch64-linux-gnu-objdump", "-d", args.threads_obj],
            capture_output=True, text=True, check=True,
        ).stdout

        n_ldaddal = len(re.findall(r"\bldaddal\b", dis_def))
        n_casal   = len(re.findall(r"\bcasal\b", dis_def))
        n_swpal   = len(re.findall(r"\bswpal\b", dis_def))
        n_ldaxr   = len(re.findall(r"\bldaxr\b", dis_def))
        n_stlxr   = len(re.findall(r"\bstlxr\b", dis_def))
        n_yield   = len(re.findall(r"\byield\b", dis_def))
        n_isb     = len(re.findall(r"\bisb\b", dis_def))
        n_dmb     = len(re.findall(r"\bdmb\s+ish\b", dis_def))
        n_svc     = len(re.findall(r"\bsvc\b", dis_def))
        n_x18     = len(re.findall(r"\b[xw]18\b", dis_def))

        ok_lse = (
            n_ldaddal >= 1 and n_casal >= 1 and n_swpal >= 1
            and n_ldaxr == 0 and n_stlxr == 0
            and n_yield == 0 and n_isb >= 2 and n_dmb >= 6
            and n_svc == 0 and n_x18 == 0
        )
        record(
            "default threads.o opcodes (LSE/isb/dmb/0 yield)",
            ok_lse,
            f"ldaddal={n_ldaddal} casal={n_casal} swpal={n_swpal} "
            f"ldaxr={n_ldaxr} stlxr={n_stlxr} yield={n_yield} isb={n_isb} "
            f"dmb_ish={n_dmb} svc={n_svc} x18={n_x18}",
        )

        # Bare-metal seam: 0 sys_* in nm -u threads.o
        nm_u = subprocess.run(
            ["aarch64-linux-gnu-nm", "-u", args.threads_obj],
            capture_output=True, text=True, check=True,
        ).stdout
        undef_syms = [ln.split()[-1] for ln in nm_u.splitlines() if ln.strip()]
        sys_refs = [s for s in undef_syms if s.startswith("sys_")]
        record(
            "seam: 0 sys_* undefined symbols in threads.o",
            len(sys_refs) == 0 and "tp_hal_usable_cpus" in undef_syms and "tp_hal_join" in undef_syms,
            f"sys_refs={sys_refs} undef_count={len(undef_syms)}",
        )

        # 128B .bss alignment via nm -n and readelf -SW
        nm_n = subprocess.run(
            ["aarch64-linux-gnu-nm", "-n", args.threads_obj],
            capture_output=True, text=True, check=True,
        ).stdout
        bss_addrs = {}
        for ln in nm_n.splitlines():
            parts = ln.split()
            if len(parts) == 3 and parts[1].lower() == "b":
                bss_addrs[parts[2]] = int(parts[0], 16)
        required_aligned = [
            "tp_gen", "tp_waiters", "tp_claim_word",
            "tp_claim_done", "tp_join_wait", "tp_stacks", "tp_ctids",
        ]
        missing_bss = [s for s in required_aligned if s not in bss_addrs]
        misaligned = [f"{s}=0x{bss_addrs[s]:x}" for s in required_aligned
                      if s in bss_addrs and (bss_addrs[s] % 128) != 0]
        distinct_lines = len({bss_addrs[s] // 128 for s in required_aligned if s in bss_addrs})

        re_sec = subprocess.run(
            ["aarch64-linux-gnu-readelf", "-SW", args.threads_obj],
            capture_output=True, text=True, check=True,
        ).stdout
        bss_align = 0
        for ln in re_sec.splitlines():
            if " .bss " in ln:
                bss_align = int(ln.split()[-1])
                break
        ok_align = (
            len(missing_bss) == 0 and len(misaligned) == 0
            and distinct_lines == len(required_aligned) and bss_align == 128
        )
        record(
            "threads.o 128B .bss cache-line separation",
            ok_align,
            f"sec_align={bss_align} distinct_lines={distinct_lines}/{len(required_aligned)} "
            f"missing={missing_bss} misaligned={misaligned}",
        )

        # tp_hal_linux.o private vs shared futex check
        dis_hal = subprocess.run(
            ["aarch64-linux-gnu-objdump", "-d", args.hal_obj],
            capture_output=True, text=True, check=True,
        ).stdout
        def extract_fn(dis_txt, fname):
            m = re.search(rf"<{re.escape(fname)}>:\n(.*?)(?:\n[0-9a-f]+\s+<[A-Za-z0-9_]+>:|\Z)", dis_txt, re.S)
            return m.group(1) if m else ""
        fn_sleep = extract_fn(dis_hal, "tp_hal_sleep")
        fn_wake  = extract_fn(dis_hal, "tp_hal_wake")
        fn_join  = extract_fn(dis_hal, "tp_hal_join")
        sleep_priv = bool(re.search(r"mov\s+x1,\s+#0x80\b", fn_sleep))
        wake_priv  = bool(re.search(r"mov\s+x1,\s+#0x81\b", fn_wake))
        join_shared = bool(re.search(r"mov\s+x1,\s+#0x0\b", fn_join))
        join_ldar  = ("ldar" in fn_join)
        hal_ok = sleep_priv and wake_priv and join_shared and join_ldar
        record(
            "tp_hal_linux.o private hot-path + shared join",
            hal_ok,
            f"sleep_priv={sleep_priv} wake_priv={wake_priv} "
            f"join_shared={join_shared} join_ldar={join_ldar}",
        )

        # Dual-assembler check (GNU as + clang) for default, A64_PORTABLE=1, SPIN_LIMIT=2
        p3_files = [
            "aarch64/threads.s",
            "aarch64/tp_hal_linux.s",
            "aarch64/sys_linux.s",
            "aarch64/main.s",
        ]
        gas_errs, cl_errs = [], []
        for src in p3_files:
            base = os.path.basename(src)[:-2]
            r1 = subprocess.run(
                ["aarch64-linux-gnu-as", "-I", "aarch64", "-o", f"/tmp/p3_gas_{base}.o", src],
                capture_output=True, text=True,
            )
            if r1.returncode != 0:
                gas_errs.append(f"{src}: {r1.stderr.strip()}")
            r2 = subprocess.run(
                ["clang", "--target=aarch64-linux-gnu", "-march=armv8.2-a+dotprod",
                 "-I", "aarch64", "-c", "-o", f"/tmp/p3_cl_{base}.o", src],
                capture_output=True, text=True,
            )
            if r2.returncode != 0:
                cl_errs.append(f"{src}: {r2.stderr.strip()}")

        # A64_PORTABLE=1 & SPIN_LIMIT=2 dual-assembler checks on threads.s
        r_gp = subprocess.run(
            ["aarch64-linux-gnu-as", "-I", "aarch64", "--defsym", "A64_PORTABLE=1",
             "-o", "/tmp/p3_gas_threads_port.o", "aarch64/threads.s"],
            capture_output=True, text=True,
        )
        if r_gp.returncode != 0:
            gas_errs.append(f"threads.s(PORTABLE): {r_gp.stderr.strip()}")

        r_cp = subprocess.run(
            ["clang", "--target=aarch64-linux-gnu", "-march=armv8.2-a+dotprod",
             "-I", "aarch64", "-Wa,-defsym,A64_PORTABLE=1", "-c",
             "-o", "/tmp/p3_cl_threads_port.o", "aarch64/threads.s"],
            capture_output=True, text=True,
        )
        if r_cp.returncode != 0:
            cl_errs.append(f"threads.s(PORTABLE): {r_cp.stderr.strip()}")

        r_gs = subprocess.run(
            ["aarch64-linux-gnu-as", "-I", "aarch64", "--defsym", "A64_PORTABLE=1",
             "--defsym", "SPIN_LIMIT=2", "-o", "/tmp/p3_gas_threads_ps.o", "aarch64/threads.s"],
            capture_output=True, text=True,
        )
        if r_gs.returncode != 0:
            gas_errs.append(f"threads.s(PORTABLE+SPIN2): {r_gs.stderr.strip()}")

        r_cs = subprocess.run(
            ["clang", "--target=aarch64-linux-gnu", "-march=armv8.2-a+dotprod",
             "-I", "aarch64", "-Wa,-defsym,A64_PORTABLE=1", "-Wa,-defsym,SPIN_LIMIT=2", "-c",
             "-o", "/tmp/p3_cl_threads_ps.o", "aarch64/threads.s"],
            capture_output=True, text=True,
        )
        if r_cs.returncode != 0:
            cl_errs.append(f"threads.s(PORTABLE+SPIN2): {r_cs.stderr.strip()}")

        record("dual-assembler: GNU as (default/PORTABLE/SPIN2)", len(gas_errs) == 0,
               "clean" if not gas_errs else "; ".join(gas_errs))
        record("dual-assembler: clang (default/PORTABLE/SPIN2)", len(cl_errs) == 0,
               "clean" if not cl_errs else "; ".join(cl_errs))

        # Verify A64_PORTABLE=1 opcodes on BOTH GNU as and clang objects
        for label, objp in [
            ("A64_PORTABLE=1 threads.o (GAS) LL/SC opcodes", "/tmp/p3_gas_threads_port.o"),
            ("A64_PORTABLE=1 threads.o (clang) LL/SC opcodes", "/tmp/p3_cl_threads_port.o"),
        ]:
            dis_p = subprocess.run(
                ["aarch64-linux-gnu-objdump", "-d", objp],
                capture_output=True, text=True, check=True,
            ).stdout
            p_lse = (
                len(re.findall(r"\bldaddal\b", dis_p))
                + len(re.findall(r"\bcasal\b", dis_p))
                + len(re.findall(r"\bswpal\b", dis_p))
            )
            p_ldaxr = len(re.findall(r"\bldaxr\b", dis_p))
            p_stlxr = len(re.findall(r"\bstlxr\b", dis_p))
            p_yield = len(re.findall(r"\byield\b", dis_p))
            p_isb   = len(re.findall(r"\bisb\b", dis_p))
            p_svc   = len(re.findall(r"\bsvc\b", dis_p))
            ok_p = (p_lse == 0 and p_ldaxr >= 4 and p_stlxr >= 4
                    and p_yield == 0 and p_isb >= 2 and p_svc == 0)
            record(label, ok_p,
                   f"lse={p_lse} ldaxr={p_ldaxr} stlxr={p_stlxr} yield={p_yield} isb={p_isb} svc={p_svc}")

        # ELF hardening on default asm-llm
        rl = subprocess.run(["readelf", "-lW", args.bin], capture_output=True, text=True, check=True).stdout
        rs = subprocess.run(["readelf", "-SW", args.bin], capture_output=True, text=True, check=True).stdout
        has_rw = bool(re.search(r"GNU_STACK.*\bRW\b", rl))
        has_rwe = bool(re.search(r"GNU_STACK.*RWE", rl))
        has_dynsym = ".dynsym" in rs
        has_symtab = ".symtab" in rs
        elf_ok = has_rw and (not has_rwe) and (not has_dynsym) and (not has_symtab)
        record("ELF hardening: GNU_STACK=RW, no .dynsym/symtab", elf_ok,
               f"rw={has_rw} rwe={has_rwe} dynsym={has_dynsym} symtab={has_symtab}")

        # ==================== 2. Build Stress Variants & Synth Model ====================
        generate_synth_asmbin(model_path, variant="v2", seed=31415, force_eos=False, max_seq_len=64)

        ok_b1, msg_b1 = build_variant("/tmp/p3_build_spin2", ["EXTRA_AFLAGS=--defsym SPIN_LIMIT=2"])
        record("build SPIN_LIMIT=2 LSE variant", ok_b1, "ok" if ok_b1 else msg_b1[:120])

        ok_b2, msg_b2 = build_variant(
            "/tmp/p3_build_port_spin2",
            ["A64_PORTABLE=1", "EXTRA_AFLAGS=--defsym SPIN_LIMIT=2"],
        )
        record("build A64_PORTABLE=1 SPIN_LIMIT=2 variant", ok_b2, "ok" if ok_b2 else msg_b2[:120])

        ok_b3, msg_b3 = build_variant("/tmp/p3_build_port", ["A64_PORTABLE=1"])
        record("build A64_PORTABLE=1 variant", ok_b3, "ok" if ok_b3 else msg_b3[:120])

        bin_def        = args.bin
        bin_spin2      = "/tmp/p3_build_spin2/asm-llm"
        bin_port_spin2 = "/tmp/p3_build_port_spin2/asm-llm"
        bin_port       = "/tmp/p3_build_port/asm-llm"

        # 1-thread baselines (exact and --fast)
        rc1, base_logits_exact, base_toks_exact, _, err1 = run_infer(bin_def, model_path, 1, n_toks=4)
        rc1f, base_logits_fast, base_toks_fast, _, err1f = run_infer(
            bin_def, model_path, 1, n_toks=4, extra_args=["--fast"],
        )
        ok_base = (
            rc1 == 0 and rc1f == 0
            and len(base_logits_exact) > 0 and len(base_logits_fast) > 0
            and base_toks_exact is not None and len(base_toks_exact) == 4
            and base_toks_fast is not None and len(base_toks_fast) == 4
        )
        record(
            "1-thread baselines (exact & --fast)",
            ok_base,
            f"exact_toks={base_toks_exact} fast_toks={base_toks_fast} logits_bytes={len(base_logits_exact)}",
        )

        # 2a. Default LSE determinism across -t 1, 2, 4, 8, 16, 33 (both exact and --fast)
        t_list = [1, 2, 4, 8, 16, 33]
        for mode_label, extra, ref_l, ref_t in [
            ("default LSE exact", None, base_logits_exact, base_toks_exact),
            ("default LSE --fast", ["--fast"], base_logits_fast, base_toks_fast),
        ]:
            bad = []
            for t in t_list:
                try:
                    rc, lg, tk, thr, _ = run_infer(bin_def, model_path, t, n_toks=4, extra_args=extra, timeout=20)
                    if rc != 0 or lg != ref_l or tk != ref_t or thr != t:
                        bad.append(f"t={t}(rc={rc},thr={thr},lg_eq={lg==ref_l},tk_eq={tk==ref_t})")
                except subprocess.TimeoutExpired:
                    bad.append(f"t={t}(DEADLOCK/TIMEOUT)")
            record(
                f"{mode_label}: byte-exact -t {t_list}",
                len(bad) == 0,
                "all 6 thread counts byte-identical" if not bad else ", ".join(bad),
            )

        # 2b. Default LSE strace -c -f low futex count on -t 4 -n 8
        p_st = subprocess.run(
            ["strace", "-c", "-f", bin_def, "-m", model_path, "-p", "hi", "-t", "4", "-n", "8"],
            capture_output=True, text=True, timeout=30,
        )
        f_cnt, f_err = parse_strace_futex_count(p_st.stderr)
        if f_err:
            record("default LSE strace -c -f low futex (-t 4 -n 8)", False, f_err)
        else:
            record(
                "default LSE strace -c -f low futex (-t 4 -n 8)",
                p_st.returncode == 0 and f_cnt <= 50,
                f"futex_calls={f_cnt} (threshold<=50, rc={p_st.returncode})",
            )

        # 2c. SPIN_LIMIT=2 LSE: 3 rounds x -t 1,2,4,8,16,33 + verify futex paths exercised
        if ok_b1:
            bad = []
            total_runs = 0
            for rnd in range(3):
                for t in t_list:
                    total_runs += 1
                    try:
                        rc, lg, tk, thr, _ = run_infer(bin_spin2, model_path, t, n_toks=4, timeout=20)
                        if rc != 0 or lg != base_logits_exact or tk != base_toks_exact or thr != t:
                            bad.append(f"r{rnd}/t={t}(rc={rc},lg={lg==base_logits_exact},tk={tk==base_toks_exact})")
                    except subprocess.TimeoutExpired:
                        bad.append(f"r{rnd}/t={t}(DEADLOCK)")
            record(
                f"SPIN_LIMIT=2 LSE: 3x{t_list} 0 deadlocks & exact",
                len(bad) == 0,
                f"{total_runs}/{total_runs} byte-identical" if not bad else ", ".join(bad[:6]),
            )

            # Confirm SPIN_LIMIT=2 actively exercises futex sleep/wake paths
            p_st2 = subprocess.run(
                ["strace", "-c", "-f", bin_spin2, "-m", model_path, "-p", "hi", "-t", "8", "-n", "6"],
                capture_output=True, text=True, timeout=30,
            )
            f2_cnt, f2_err = parse_strace_futex_count(p_st2.stderr)
            record(
                "SPIN_LIMIT=2 LSE exercises Dekker futex paths",
                f2_err is None and p_st2.returncode == 0 and f2_cnt > 10,
                f"futex_calls={f2_cnt} (rc={p_st2.returncode})" if f2_err is None else f2_err,
            )

        # 2d. A64_PORTABLE=1 SPIN_LIMIT=2 LL/SC: 3 rounds x -t 1,2,4,8,16,33
        if ok_b2:
            bad = []
            total_runs = 0
            for rnd in range(3):
                for t in t_list:
                    total_runs += 1
                    try:
                        rc, lg, tk, thr, _ = run_infer(bin_port_spin2, model_path, t, n_toks=4, timeout=20)
                        if rc != 0 or lg != base_logits_exact or tk != base_toks_exact or thr != t:
                            bad.append(f"r{rnd}/t={t}(rc={rc},lg={lg==base_logits_exact},tk={tk==base_toks_exact})")
                    except subprocess.TimeoutExpired:
                        bad.append(f"r{rnd}/t={t}(DEADLOCK)")
            record(
                f"PORTABLE+SPIN_LIMIT=2: 3x{t_list} 0 deadlocks",
                len(bad) == 0,
                f"{total_runs}/{total_runs} byte-identical" if not bad else ", ".join(bad[:6]),
            )

        # 2e. qemu-aarch64: -t 2 and -t 4 on BOTH default LSE and A64_PORTABLE=1
        for label, bpath in [
            ("qemu-aarch64 default LSE", bin_def),
            ("qemu-aarch64 A64_PORTABLE=1", bin_port),
        ]:
            bad = []
            for t in (2, 4):
                try:
                    rc, lg, tk, thr, _ = run_infer(bpath, model_path, t, n_toks=4, qemu=True, timeout=60)
                    if rc != 0 or lg != base_logits_exact or tk != base_toks_exact or thr != t:
                        bad.append(f"t={t}(rc={rc},thr={thr},lg={lg==base_logits_exact},tk={tk==base_toks_exact})")
                except subprocess.TimeoutExpired:
                    bad.append(f"t={t}(DEADLOCK/TIMEOUT)")
            record(
                f"{label} -t 2 & -t 4 byte-exact",
                len(bad) == 0,
                "t=2 & t=4 byte-identical to native -t 1" if not bad else ", ".join(bad),
            )

        # ==================== 3. Auto Thread Count & NUMA Verification ====================
        exp_def = expected_usable_cpus()
        p_def = subprocess.run(
            [bin_def, "-m", model_path, "-p", "hi", "-n", "1"],
            capture_output=True, text=True, timeout=20,
        )
        got_def = parse_threads(p_def.stderr)
        record(
            f"auto-threads default (no -t) == {exp_def}",
            p_def.returncode == 0 and got_def == exp_def,
            f"got threads={got_def} expected={exp_def} (rc={p_def.returncode})",
        )

        # taskset -c 0-1 (requires >=2 CPUs available)
        avail_cpus = sorted(os.sched_getaffinity(0))
        if len(avail_cpus) >= 2:
            c0, c1 = avail_cpus[0], avail_cpus[1]
            p_ts2 = subprocess.run(
                ["taskset", "-c", f"{c0},{c1}", bin_def, "-m", model_path, "-p", "hi", "-n", "1"],
                capture_output=True, text=True, timeout=20,
            )
            got_ts2 = parse_threads(p_ts2.stderr)
            record(
                f"taskset -c {c0},{c1} (no -t) -> threads=2",
                p_ts2.returncode == 0 and got_ts2 == 2,
                f"got threads={got_ts2} (rc={p_ts2.returncode})",
            )

            p_ts2_ov = subprocess.run(
                ["taskset", "-c", f"{c0},{c1}", bin_def, "-m", model_path, "-p", "hi", "-n", "1", "-t", "4"],
                capture_output=True, text=True, timeout=20,
            )
            got_ts2_ov = parse_threads(p_ts2_ov.stderr)
            record(
                f"taskset -c {c0},{c1} -t 4 overrides -> threads=4",
                p_ts2_ov.returncode == 0 and got_ts2_ov == 4,
                f"got threads={got_ts2_ov} (rc={p_ts2_ov.returncode})",
            )

            p_ts1 = subprocess.run(
                ["taskset", "-c", f"{c0}", bin_def, "-m", model_path, "-p", "hi", "-n", "1"],
                capture_output=True, text=True, timeout=20,
            )
            got_ts1 = parse_threads(p_ts1.stderr)
            record(
                f"taskset -c {c0} (no -t) -> threads=1",
                p_ts1.returncode == 0 and got_ts1 == 1,
                f"got threads={got_ts1} (rc={p_ts1.returncode})",
            )
        else:
            record("taskset affinity tests (>=2 CPUs)", False, f"only {len(avail_cpus)} CPU available")

        # NUMA probe check via strace: -t 4 & -t 3 probe /sys/devices/system/node/online before model_init;
        # -t 2 & -t 1 skip it completely.
        for t, expect_probe in [(4, True), (3, True), (2, False), (1, False)]:
            p_n = subprocess.run(
                ["strace", "-e", "trace=openat", bin_def, "-m", model_path, "-p", "hi", "-n", "1", "-t", str(t)],
                capture_output=True, text=True, timeout=20,
            )
            lines = p_n.stderr.splitlines()
            node_idx = next((i for i, ln in enumerate(lines) if "/sys/devices/system/node/online" in ln), None)
            model_idx = next((i for i, ln in enumerate(lines) if model_path in ln), None)
            if expect_probe:
                ok_n = (p_n.returncode == 0 and node_idx is not None and model_idx is not None and node_idx < model_idx)
                detail = f"node_line={node_idx} model_line={model_idx} (probe_before_model={ok_n})"
            else:
                ok_n = (p_n.returncode == 0 and node_idx is None and model_idx is not None)
                detail = f"node_line={node_idx} model_line={model_idx} (skipped={node_idx is None})"
            record(
                f"NUMA strace -t {t} ({'probes before model_init' if expect_probe else 'skips node/online'})",
                ok_n,
                detail,
            )

    finally:
        for d in tmp_dirs:
            if os.path.exists(d):
                shutil.rmtree(d, ignore_errors=True)
        for pat in (
            model_path,
            "/tmp/p3_gas_threads.o", "/tmp/p3_cl_threads.o",
            "/tmp/p3_gas_tp_hal_linux.o", "/tmp/p3_cl_tp_hal_linux.o",
            "/tmp/p3_gas_sys_linux.o", "/tmp/p3_cl_sys_linux.o",
            "/tmp/p3_gas_main.o", "/tmp/p3_cl_main.o",
            "/tmp/p3_gas_threads_port.o", "/tmp/p3_cl_threads_port.o",
            "/tmp/p3_gas_threads_ps.o", "/tmp/p3_cl_threads_ps.o",
        ):
            if os.path.exists(pat):
                os.unlink(pat)

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"\n=== Phase 3 QA Gate Summary: {n_pass} PASS, {n_fail} FAIL ===", flush=True)
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
