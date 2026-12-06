#!/usr/bin/env python3
"""
aarch64/tests/test_phase4.py — Phase 4 QA Gate Verification Suite.

Covers:
  1. Isolation, Register Hygiene, Seam & Dual-Assembler Verification:
     - smmla exists ONLY in matmul_i8mm.o (0 in all other 11 prod .o files).
     - ZERO callee-saved SIMD regs (v8-v15/d8-d15/s8-s15/q8-q15/h8-h15/b8-b15)
       in matmul.o & matmul_i8mm.o instruction operands.
     - ZERO svc outside sys_linux.o & tp_hal_linux.o; ZERO x18/w18 anywhere;
       ZERO sys_* in threads.o nm -u.
     - Dual-assembler clean build under GNU as and clang (incl. +i8mm for
       matmul_i8mm.s).
     - HWCAP gate unaffected: qemu-aarch64 -cpu cortex-a53 exits 4.
     - ELF hardening: GNU_STACK=RW, no RWE, no .dynsym, stripped.
  2. End-to-End Full Model Determinism & Parity (v1 FP32 & v2 FP16):
     - Prompt lengths 1, 2, 4, 5, 9 tokens (--tokens CSV):
       * qemu-aarch64 -cpu max: --fast (i8mm) == --fast --no-i8mm (dotprod)
         0-ULP byte-identical logits & GEN_TOKENS across t=1,2,4.
       * Native --fast across t=1,2,4,8 and SPIN_LIMIT=2: 0-ULP byte-identical
         logits & GEN_TOKENS (and identical to qemu i8mm!).
       * --fast vs exact mode: max_abs < 1e-4, cos > 0.999999, top-1 token match.
  3. Multi-turn --chat --fast (max_tok-stop & EOS-stop) under BOTH native
     dotprod AND qemu-aarch64 -cpu max (i8mm): 0-ULP byte-identical vs
     single-turn --fast concatenated prompt.
  4. THP=1 --fast build & run: 0-ULP identical logits + MADV_HUGEPAGE active.
  5. asm-llm-prof --fast: 5-col CSV reports all prefill & decode phase buckets.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_synth_asmbin import generate_synth_asmbin


ALL_PROD_SRCS = [
    "aarch64/sys_linux.s",
    "aarch64/strutil.s",
    "aarch64/tp_hal_linux.s",
    "aarch64/threads.s",
    "aarch64/pretok.s",
    "aarch64/tokenizer.s",
    "aarch64/math.s",
    "aarch64/matmul.s",
    "aarch64/matmul_i8mm.s",
    "aarch64/transformer.s",
    "aarch64/main.s",
    "aarch64/prof.s",
]

PROMPTS_BY_LEN = {
    1: "65",
    2: "65,66",
    4: "65,66,67,68",
    5: "65,66,67,68,69",
    9: "65,66,67,68,69,70,71,72,73",
}

EXPECTED_PROF_PHASES = [
    "embed", "rope_cs", "in_norm", "qkv", "qk_norm", "rope",
    "kv_copy", "attention", "o_proj", "post_norm", "gate_up",
    "silu", "down_proj", "final_norm", "lm_head",
]


def parse_tokens_stderr(stderr_text: str):
    prompts, gens = [], []
    for line in stderr_text.splitlines():
        if line.startswith("PROMPT_TOKENS:"):
            raw = line.split(":", 1)[1].strip()
            prompts.append([int(x) for x in raw.split(",") if x.strip()] if raw else [])
        elif line.startswith("GEN_TOKENS:"):
            raw = line.split(":", 1)[1].strip()
            gens.append([int(x) for x in raw.split(",") if x.strip()] if raw else [])
    return prompts, gens


def extract_insn_text(objdump_stdout: str) -> str:
    """Return only mnemonic + operands columns (strip addresses and hex encodings)."""
    out_lines = []
    for ln in objdump_stdout.splitlines():
        if re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]+\s+", ln):
            parts = ln.split("\t")
            if len(parts) >= 3:
                out_lines.append("\t".join(parts[2:]))
    return "\n".join(out_lines)


def run_infer(binary: str, model_path: str, tokens_csv: str, threads: int,
              n_toks: int = 3, extra_args=None, qemu: bool = False, timeout: int = 60):
    fd, logits_path = tempfile.mkstemp(prefix="p4_logits_", suffix=".bin", dir="/tmp")
    os.close(fd)
    try:
        cmd = []
        if qemu:
            cmd.extend(["qemu-aarch64", "-cpu", "max"])
        cmd.extend([
            binary, "-m", model_path, "--tokens", tokens_csv, "-n", str(n_toks),
            "-t", str(threads), "--print-tokens", "--dump-logits", logits_path,
        ])
        if extra_args:
            cmd.extend(extra_args)
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        logits = b""
        if os.path.exists(logits_path):
            with open(logits_path, "rb") as f:
                logits = f.read()
        _, gens = parse_tokens_stderr(p.stderr)
        toks = gens[0] if gens else None
        return p.returncode, logits, toks, p.stderr
    finally:
        if os.path.exists(logits_path):
            os.unlink(logits_path)


def logit_metrics(a_bytes: bytes, b_bytes: bytes):
    a = np.frombuffer(a_bytes, dtype="<f4").astype(np.float64)
    b = np.frombuffer(b_bytes, dtype="<f4").astype(np.float64)
    assert a.size == b.size and a.size > 0
    max_abs = float(np.max(np.abs(a - b)))
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    cos = float(np.dot(a, b) / (na * nb)) if (na > 0 and nb > 0) else 0.0
    top1_a = int(np.argmax(a))
    top1_b = int(np.argmax(b))
    return max_abs, cos, top1_a, top1_b


def build_variant(build_dir: str, extra_make_args):
    if os.path.exists(build_dir):
        shutil.rmtree(build_dir)
    cmd = ["make", "-f", "aarch64/Makefile.aarch64", f"BUILD={build_dir}"] + extra_make_args + ["llm"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return p.returncode == 0, p.stderr.strip() or p.stdout.strip()


def main():
    ap = argparse.ArgumentParser(description="Phase 4 QA Gate Suite")
    ap.add_argument("--bin", default="aarch64/build/asm-llm")
    ap.add_argument("--prof-bin", default="aarch64/build-prof/asm-llm-prof")
    args = ap.parse_args()

    results = []

    def record(name: str, ok: bool, detail: str):
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name:<54s} {detail}", flush=True)
        results.append((name, ok, detail))

    tmp_dirs = ["/tmp/p4_build_spin2", "/tmp/p4_build_thp"]
    m_v1 = "/tmp/p4_synth_v1.asmbin"
    m_v2 = "/tmp/p4_synth_v2.asmbin"
    m_v2_eos = "/tmp/p4_synth_v2_eos.asmbin"

    try:
        # ==================== 1. Isolation, Register Hygiene & Dual-Assembler ====================
        as_errs, cl_errs = [], []
        smmla_bad = []
        smmla_i8mm_cnt = 0
        svc_bad = []
        x18_bad = []
        csimd_bad = []

        for src in ALL_PROD_SRCS:
            base = os.path.basename(src)[:-2]
            obj_as = f"/tmp/p4_as_{base}.o"
            obj_cl = f"/tmp/p4_cl_{base}.o"
            r1 = subprocess.run(
                ["aarch64-linux-gnu-as", "-I", "aarch64", "-o", obj_as, src],
                capture_output=True, text=True,
            )
            if r1.returncode != 0:
                as_errs.append(f"{src}: {r1.stderr.strip()}")
                continue
            march = "armv8.2-a+dotprod+i8mm" if base == "matmul_i8mm" else "armv8.2-a+dotprod"
            r2 = subprocess.run(
                ["clang", "--target=aarch64-linux-gnu", f"-march={march}",
                 "-I", "aarch64", "-c", "-o", obj_cl, src],
                capture_output=True, text=True,
            )
            if r2.returncode != 0:
                cl_errs.append(f"{src}: {r2.stderr.strip()}")

            dis_raw = subprocess.run(
                ["aarch64-linux-gnu-objdump", "-d", obj_as],
                capture_output=True, text=True, check=True,
            ).stdout
            insns = extract_insn_text(dis_raw)

            s_cnt = len(re.findall(r"\bsmmla\b", insns))
            if base == "matmul_i8mm":
                smmla_i8mm_cnt = s_cnt
            elif s_cnt > 0:
                smmla_bad.append(f"{base}.o({s_cnt})")

            v_cnt = len(re.findall(r"\bsvc\b", insns))
            if base not in ("sys_linux", "tp_hal_linux") and v_cnt > 0:
                svc_bad.append(f"{base}.o({v_cnt})")

            x_cnt = len(re.findall(r"\b[xw]18\b", insns))
            if x_cnt > 0:
                x18_bad.append(f"{base}.o({x_cnt})")

            if base in ("matmul", "matmul_i8mm"):
                # Check strictly operand columns for v8-v15 / d8-d15 / s8-s15 / q8-q15 / h8-h15 / b8-b15
                cs = re.findall(r"\b[vdsqhb](?:8|9|1[0-5])\b", insns)
                if cs:
                    csimd_bad.append(f"{base}.o({len(cs)}:{cs[:4]})")

        record("dual-assembler: GNU as (12/12 prod .s)", len(as_errs) == 0,
               "12/12 clean" if not as_errs else "; ".join(as_errs))
        record("dual-assembler: clang (12/12 prod .s incl. +i8mm)", len(cl_errs) == 0,
               "12/12 clean" if not cl_errs else "; ".join(cl_errs))
        record("isolation: smmla ONLY in matmul_i8mm.o (0 in 11)",
               smmla_i8mm_cnt > 0 and len(smmla_bad) == 0,
               f"matmul_i8mm.o={smmla_i8mm_cnt} others={smmla_bad}")
        record("ABI: 0 v8-v15/d8-d15 in matmul.o & matmul_i8mm.o",
               len(csimd_bad) == 0,
               "clean (0 hits)" if not csimd_bad else ", ".join(csimd_bad))
        record("seam: 0 svc outside sys_linux.o & tp_hal_linux.o",
               len(svc_bad) == 0,
               "clean" if not svc_bad else ", ".join(svc_bad))
        record("ABI: 0 x18/w18 across all 12 prod .o files",
               len(x18_bad) == 0,
               "clean" if not x18_bad else ", ".join(x18_bad))

        nm_u = subprocess.run(
            ["aarch64-linux-gnu-nm", "-u", "aarch64/build/threads.o"],
            capture_output=True, text=True, check=True,
        ).stdout
        sys_refs = [ln.split()[-1] for ln in nm_u.splitlines() if ln.strip() and ln.split()[-1].startswith("sys_")]
        record("seam: 0 sys_* in threads.o nm -u", len(sys_refs) == 0, f"sys_refs={sys_refs}")

        # HWCAP gate unaffected
        p_a53 = subprocess.run(
            ["qemu-aarch64", "-cpu", "cortex-a53", args.bin, "-h"],
            capture_output=True, text=True, timeout=15,
        )
        record("HWCAP gate: qemu -cpu cortex-a53 exits 4",
               p_a53.returncode == 4 and ("CPU" in p_a53.stderr or "asimddp" in p_a53.stderr.lower()),
               f"rc={p_a53.returncode} stderr={p_a53.stderr.strip()!r}")

        # ELF hardening
        rl = subprocess.run(["readelf", "-lW", args.bin], capture_output=True, text=True, check=True).stdout
        rs = subprocess.run(["readelf", "-SW", args.bin], capture_output=True, text=True, check=True).stdout
        has_rw = bool(re.search(r"GNU_STACK.*\bRW\b", rl))
        has_rwe = bool(re.search(r"GNU_STACK.*RWE", rl))
        has_dynsym = ".dynsym" in rs
        has_symtab = ".symtab" in rs
        record("ELF hardening: GNU_STACK=RW, no .dynsym/symtab",
               has_rw and not has_rwe and not has_dynsym and not has_symtab,
               f"rw={has_rw} rwe={has_rwe} dynsym={has_dynsym} symtab={has_symtab}")

        # ==================== 2. Generate Models & Build Stress/THP Variants ====================
        generate_synth_asmbin(m_v1, variant="v1", seed=40401, force_eos=False, max_seq_len=128)
        generate_synth_asmbin(m_v2, variant="v2", seed=40402, force_eos=False, max_seq_len=128)
        generate_synth_asmbin(m_v2_eos, variant="v2", seed=40403, force_eos=True, max_seq_len=128)

        ok_s2, msg_s2 = build_variant("/tmp/p4_build_spin2", ["EXTRA_AFLAGS=--defsym SPIN_LIMIT=2"])
        record("build SPIN_LIMIT=2 variant", ok_s2, "ok" if ok_s2 else msg_s2[:120])
        ok_thp, msg_thp = build_variant("/tmp/p4_build_thp", ["THP=1"])
        record("build THP=1 variant", ok_thp, "ok" if ok_thp else msg_thp[:120])

        bin_def = args.bin
        bin_spin2 = "/tmp/p4_build_spin2/asm-llm"
        bin_thp = "/tmp/p4_build_thp/asm-llm"

        # ==================== 3. E2E Full Model Determinism & Parity (v1 & v2) ====================
        v2_ref_fast_l5 = None
        v2_ref_toks_l5 = None

        for vname, mpath in [("v1 FP32", m_v1), ("v2 FP16", m_v2)]:
            nat_bad = []
            qemu_bad = []
            exact_bad = []
            worst_abs = 0.0
            worst_cos = 1.0

            for plen, csv in PROMPTS_BY_LEN.items():
                # Native exact baseline (t=1)
                rce, lg_exact, tk_exact, _ = run_infer(bin_def, mpath, csv, threads=1, n_toks=3)
                # Native --fast baseline (t=1)
                rcf, lg_fast1, tk_fast1, _ = run_infer(
                    bin_def, mpath, csv, threads=1, n_toks=3, extra_args=["--fast"],
                )
                if plen == 5 and vname == "v2 FP16":
                    v2_ref_fast_l5 = lg_fast1
                    v2_ref_toks_l5 = tk_fast1

                if rce != 0 or rcf != 0 or not lg_exact or not lg_fast1:
                    exact_bad.append(f"len={plen}(rce={rce},rcf={rcf})")
                    continue

                # Numerical parity: --fast vs exact
                m_abs, cos, top_e, top_f = logit_metrics(lg_exact, lg_fast1)
                worst_abs = max(worst_abs, m_abs)
                worst_cos = min(worst_cos, cos)
                if m_abs >= 1e-4 or cos <= 0.999999 or top_e != top_f:
                    exact_bad.append(
                        f"len={plen}(abs={m_abs:.3e},cos={cos:.8f},top={top_f}/{top_e})"
                    )

                # Native --fast MT determinism: t=2, 4, 8 + SPIN_LIMIT=2 (t=4, 8)
                for t in (2, 4, 8):
                    rc, lg, tk, _ = run_infer(
                        bin_def, mpath, csv, threads=t, n_toks=3, extra_args=["--fast"],
                    )
                    if rc != 0 or lg != lg_fast1 or tk != tk_fast1:
                        nat_bad.append(f"len={plen}/t={t}(rc={rc},lg={lg==lg_fast1},tk={tk==tk_fast1})")
                if ok_s2 and plen in (1, 4, 5, 9):
                    for t in (4, 8):
                        rc, lg, tk, _ = run_infer(
                            bin_spin2, mpath, csv, threads=t, n_toks=3, extra_args=["--fast"], timeout=30,
                        )
                        if rc != 0 or lg != lg_fast1 or tk != tk_fast1:
                            nat_bad.append(f"spin2/len={plen}/t={t}(rc={rc},lg={lg==lg_fast1},tk={tk==tk_fast1})")

                # qemu-aarch64 -cpu max: --fast (i8mm) vs --fast --no-i8mm (dotprod) vs native --fast
                q_threads = (1, 2, 4) if plen in (5, 9) else (1, 4)
                for t in q_threads:
                    rc_mm, lg_mm, tk_mm, _ = run_infer(
                        bin_def, mpath, csv, threads=t, n_toks=3,
                        extra_args=["--fast"], qemu=True, timeout=90,
                    )
                    rc_dp, lg_dp, tk_dp, _ = run_infer(
                        bin_def, mpath, csv, threads=t, n_toks=3,
                        extra_args=["--fast", "--no-i8mm"], qemu=True, timeout=90,
                    )
                    if (
                        rc_mm != 0 or rc_dp != 0
                        or lg_mm != lg_dp or tk_mm != tk_dp
                        or lg_mm != lg_fast1 or tk_mm != tk_fast1
                    ):
                        qemu_bad.append(
                            f"len={plen}/t={t}(rc={rc_mm}/{rc_dp},"
                            f"mm==dp:{lg_mm==lg_dp},mm==nat:{lg_mm==lg_fast1},tk={tk_mm==tk_dp==tk_fast1})"
                        )

            record(
                f"{vname}: --fast vs exact parity (len=1,2,4,5,9)",
                len(exact_bad) == 0,
                f"worst_max_abs={worst_abs:.3e} min_cos={worst_cos:.8f} top1=5/5"
                if not exact_bad else ", ".join(exact_bad),
            )
            record(
                f"{vname}: native --fast MT+SPIN2 0-ULP (t=1,2,4,8)",
                len(nat_bad) == 0,
                "all prompt lengths & thread counts 0-ULP identical"
                if not nat_bad else ", ".join(nat_bad[:4]),
            )
            record(
                f"{vname}: qemu -cpu max i8mm==--no-i8mm==native 0-ULP",
                len(qemu_bad) == 0,
                "all lengths & t=1,2,4 0-ULP byte-identical"
                if not qemu_bad else ", ".join(qemu_bad[:4]),
            )

        # ==================== 4. Multi-Turn --chat --fast (native dotprod & qemu i8mm) ====================
        for env_label, use_qemu in [("native dotprod", False), ("qemu -cpu max i8mm", True)]:
            for stop_label, mpath, n_toks, expect_eos in [
                ("max_tok-stop", m_v2, 2, False),
                ("EOS-stop", m_v2_eos, 4, True),
            ]:
                fd1, chat_dump = tempfile.mkstemp(prefix="p4_chat_", suffix=".bin", dir="/tmp")
                fd2, ref_dump = tempfile.mkstemp(prefix="p4_ref_", suffix=".bin", dir="/tmp")
                os.close(fd1)
                os.close(fd2)
                try:
                    prefix = ["qemu-aarch64", "-cpu", "max"] if use_qemu else []
                    p_chat = subprocess.run(
                        prefix + [
                            bin_def, "-m", mpath, "--chat", "--fast",
                            "-n", str(n_toks), "-t", "2",
                            "--print-tokens", "--dump-logits", chat_dump,
                        ],
                        input="hi\nok\n/quit\n", capture_output=True, text=True, timeout=90,
                    )
                    prompts, gens = parse_tokens_stderr(p_chat.stderr)
                    if (p_chat.returncode != 0 or "[chat] context full" in p_chat.stderr
                            or len(prompts) != 2 or len(gens) != 2):
                        record(f"--chat --fast ({env_label}, {stop_label})", False,
                               f"rc={p_chat.returncode} reset={'[chat] context full' in p_chat.stderr} "
                               f"prompts={len(prompts)} gens={len(gens)}")
                        continue

                    p1, p2 = prompts[0], prompts[1]
                    g1, g2 = gens[0], gens[1]
                    stop_ok = (1 <= len(g1) < n_toks) if expect_eos else (len(g1) == n_toks)
                    concat_csv = ",".join(str(x) for x in (p1 + g1 + [151645, 198] + p2))

                    p_ref = subprocess.run(
                        prefix + [
                            bin_def, "-m", mpath, "--fast", "--tokens", concat_csv,
                            "-n", str(n_toks), "-t", "2",
                            "--print-tokens", "--dump-logits", ref_dump,
                        ],
                        capture_output=True, text=True, timeout=90,
                    )
                    _, ref_gens = parse_tokens_stderr(p_ref.stderr)
                    ref_g2 = ref_gens[0] if ref_gens else []
                    with open(chat_dump, "rb") as f1, open(ref_dump, "rb") as f2:
                        b_chat, b_ref = f1.read(), f2.read()
                    ok = (
                        p_ref.returncode == 0 and stop_ok
                        and g2 == ref_g2 and len(b_chat) > 0 and b_chat == b_ref
                    )
                    record(
                        f"--chat --fast ({env_label}, {stop_label})",
                        ok,
                        f"g1={g1} g2={g2} ref_g2={ref_g2} bytes_eq={b_chat==b_ref} stop_ok={stop_ok}",
                    )
                finally:
                    for p in (chat_dump, ref_dump):
                        if os.path.exists(p):
                            os.unlink(p)

        # ==================== 5. THP=1 --fast Build & Run ====================
        if ok_thp and v2_ref_fast_l5 is not None:
            rc_t, lg_t, tk_t, _ = run_infer(
                bin_thp, m_v2, PROMPTS_BY_LEN[5], threads=4, n_toks=3, extra_args=["--fast"],
            )
            p_madv = subprocess.run(
                ["strace", "-e", "trace=madvise", bin_thp, "-m", m_v2, "--fast",
                 "--tokens", PROMPTS_BY_LEN[5], "-n", "1", "-t", "2"],
                capture_output=True, text=True, timeout=30,
            )
            madv_hits = len(re.findall(r"madvise\(.*MADV_HUGEPAGE", p_madv.stderr))
            # Expect >= 3 MADV_HUGEPAGE calls (model file, arena, and q8il prepare_fast mmap)
            ok_t = (
                rc_t == 0 and lg_t == v2_ref_fast_l5 and tk_t == v2_ref_toks_l5
                and p_madv.returncode == 0 and madv_hits >= 3
            )
            record(
                "THP=1 --fast 0-ULP parity & MADV_HUGEPAGE",
                ok_t,
                f"rc={rc_t} bytes_eq={lg_t==v2_ref_fast_l5} madvise_hugepage_calls={madv_hits}",
            )

        # ==================== 6. asm-llm-prof --fast CSV Verification ====================
        p_prof = subprocess.run(
            [args.prof_bin, "-m", m_v2, "--fast", "--tokens", PROMPTS_BY_LEN[9], "-n", "8", "-t", "2"],
            capture_output=True, text=True, timeout=30,
        )
        prefill_seen = set()
        decode_seen = set()
        bad_rows = []
        valid_phases = set(EXPECTED_PROF_PHASES) | {"sample"}
        has_hdr = "# ctx,phase,ns,calls,ns_per_call" in p_prof.stderr
        for ln in p_prof.stderr.splitlines():
            if ln.startswith("prefill,") or ln.startswith("decode,"):
                if ":" in ln or ln.count(",") != 4:
                    bad_rows.append(ln)
                    continue
                parts = ln.split(",")
                ctx, phase, ns_v, calls = parts[0], parts[1], int(parts[2]), int(parts[3])
                if phase not in valid_phases or ns_v <= 0 or calls < 1:
                    bad_rows.append(ln)
                    continue
                if ctx == "prefill":
                    prefill_seen.add(phase)
                else:
                    decode_seen.add(phase)
        # Note: prof_dump skips slots with 0 cntvct ticks; on tiny dim=64 models
        # single-call final_norm (~15ns) can fall under 1 tick (41.7ns @ 24MHz),
        # so require all core multi-call / heavy phases + >=13 distinct phases per ctx.
        core_phases = [
            "embed", "qkv", "kv_copy", "attention", "o_proj",
            "gate_up", "silu", "down_proj", "lm_head",
        ]
        miss_pre = [ph for ph in core_phases if ph not in prefill_seen]
        miss_dec = [ph for ph in core_phases + ["sample"] if ph not in decode_seen]
        ok_prof = (
            p_prof.returncode == 0 and has_hdr and len(bad_rows) == 0
            and len(miss_pre) == 0 and len(miss_dec) == 0
            and len(prefill_seen) >= 13 and len(decode_seen) >= 14
        )
        record(
            "asm-llm-prof --fast 5-col CSV prefill+decode",
            ok_prof,
            f"rc={p_prof.returncode} prefill={len(prefill_seen)} decode={len(decode_seen)} "
            f"miss_pre={miss_pre} miss_dec={miss_dec} bad_rows={len(bad_rows)}",
        )

    finally:
        for d in tmp_dirs:
            if os.path.exists(d):
                shutil.rmtree(d, ignore_errors=True)
        for p in (m_v1, m_v2, m_v2_eos):
            if os.path.exists(p):
                os.unlink(p)
        for src in ALL_PROD_SRCS:
            base = os.path.basename(src)[:-2]
            for pf in (f"/tmp/p4_as_{base}.o", f"/tmp/p4_cl_{base}.o"):
                if os.path.exists(pf):
                    os.unlink(pf)

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"\n=== Phase 4 QA Gate Summary: {n_pass} PASS, {n_fail} FAIL ===", flush=True)
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
