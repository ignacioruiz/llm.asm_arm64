# Security Assessment — `llm.asm` (alesha-pro/llm.asm)

**Scope:** Full static review of the 5 subprojects, shared assembly core, build/tooling scripts, and ML pipelines.
**Method:** Static analysis only — no code was built, run, or executed; no network connections were made. All findings derive from source reading.
**Reviewer framing:** (A) what threats the projects model/detect (defensive), (B) vulnerabilities in the code itself (offensive/review findings), (C) dual-use classification and lab-vs-production safety.

---

## 0. Executive summary

| Severity | Count |
|---|---:|
| Critical | 1 |
| High | 4 |
| Medium | 10 |
| Low | 9 |
| Info | 6 |
| **Total** | **30** |

The repository is an assembly-language LLM showcase with two security-relevant research projects bolted on:

- **05-ebpf-jev** is a genuine *defensive* research artifact: an INT8 recurrent decision model embedded in four Linux 6.12 eBPF LSM hooks that scores fork/exec/connect lineage in-kernel and returns `-EPERM` on predicted secret exfiltration. Its threat model, BPF signal collection, scoring math, and 500-vector bit-exact parity verification are documented and largely consistent with the code. Its main weaknesses are **coverage gaps** (only `connect(2)` is judged; `sendto`, UNIX sockets, and file-based egress are invisible) and **trust assumptions** (metadata-only features, cgroup scoping, inode registries, unauthenticated weight hot-swap).
- **04-ring1-kernel-surgeon** is framed as defensive kernel-crash research ("heal Ring 0 faults from Ring -1"), and its lab hygiene is good (nested QEMU/KVM, LLM-validated length-preserving patches, KVM canary verifier). However it implements, *by design*, a nearly complete **hypervisor rootkit primitive set**: guest-kernel `.text` patching that bypasses `CR0.WP`/read-only PTEs, NPT-hidden hypervisor memory hidden from guest E820, CPUID/MSR cloaking, and a guest-controllable hypercall that injects prompt content into the AI patching engine. The in-hypervisor patch validator (`validate_patch_bytes`) is a **blacklist with meaningful gaps** and its instruction-length decoder silently mishandles VEX/EVEX — weaker than the Capstone verifier used only at training time.
- The pure-assembly LLM projects (01/02/03 + shared/) are careful, bounds-conscious code, but **model files (`.asmbin`, `.gptckpt`, `.r1m`) are trusted header-wise**: offsets/dimensions are read without validation against file size, producing OOB-read/undersized-arena behavior on malformed (or malicious) weight files, and one real (if arena-contained) overflow: `-n > 8192` overflows the generation-token buffer.
- Supply chain is mostly clean (pinned Docker digest, `weights_only=True`, no pickle/joblib, no `eval/exec`, list-form `subprocess` everywhere, loopback-only demos), with three exceptions: `trust_remote_code=True` in 04's training scripts, unsigned committed model binaries in `05-ebpf-jev/ml/out/`, and unauthenticated network-exposed dashboards.

Top 5 findings:
1. **[C1]** `04-ring1-kernel-surgeon/guest/bench_mod/surgeon_bench.c` exposes world-writable (0666) arbitrary **kernel-mode arbitrary code execution** via a writable executable `.text` slot (`/proc/surgeon_bench` "exec" command).
2. **[H3]** `04 .../hv/surgeon.c validate_patch_bytes` + `hv/x86_decode.c`: blacklist-based patch validator misses `MOV CR/DR`, `CLTS`, `INVD/WBINVD`, `LLDT/LTR`, `IN/OUT`, and mis-decodes VEX/EVEX lengths → "validated" patches can alter guest privileged CPU state.
3. **[H4]** Guest-controlled prompt injection into the Ring -1 patching LLM via the `VMMCALL` context-hint hypercall (`hv/main.c`, `hv/surgeon.c`).
4. **[H1/H2]** `dashboard/server.py` binds `0.0.0.0` with no auth and renders third-party-LLM-derived JSONL fields into `innerHTML` unescaped (stored XSS); `start_live_services.sh`/`run_dashboard.sh` also expose TensorBoard on all interfaces.
5. **[M2]** Untrusted model-file header trust across all five projects (`shared/transformer.asm`, `03 .../load_checkpoint`, `04 .../llm_engine.c`, 02 zero-copy binding): no offset/dimension validation vs. file size, 64-bit truncation in arena size computations.

---

## 1. Architecture & trust boundaries (overview)

```text
Trust boundary              What crosses it                       Verdict
------------------------------------------------------------------------------------------
User CLI  -> 01/03 binaries  argv strings, prompt text             bounded (see M3/M4/M10)
Model file -> 01/02/03       .asmbin/.gptckpt headers+weights      UNVALIDATED (M2)
Model file -> 04 Ring -1     .r1m @ NVDIMM PA 0x100000000          UNVALIDATED (M2, H4-adjacent)
Guest Ring0 -> 04 Ring -1    VMMCALL hypercalls (status/hud/hint)  hint is guest-controlled (H4)
Ring -1   -> Guest Ring0     guest_write_gva() patch bytes         blacklist-validated (H3)
Weights file -> 05 warden    21,280 B pack -> BPF map              magic+size checked, no auth (M5)
Local socket -> 05 warden    AF_UNIX /run/jev/warden.sock reload   dir 0700; no authz (M5)
BPF events  -> 05 HUD/JSONL  ringbuf -> stdout/curses              escaped (json_string)
Dataset/API -> 04 dashboard  teacher_raw.jsonl (DeepSeek output)   rendered unescaped (H2)
VM guest   -> Host workspace QEMU 9p virtfs security_model=none    guest = host-user FS access (L4)
```

Per-project threat framing (Part A detail) is in §2; per-project vulnerabilities (Part B) in §3 with a consolidated findings table in §3.9; dual-use classification in §4; supply chain in §5.

---

## 2. PART A — Threats the projects address/model (defensive angle)

### 2.1 `05-ebpf-jev` — what it detects and how

**Threat model (documented, `05-ebpf-jev/SPEC_CONTRACT.md`):** multi-step, low-and-slow *secret exfiltration via process lineage*: a developer workflow opens a "protected" object (dummy `.env`/key file), then after one or more fork/exec hops connects to an unapproved network sink. The design goal is to distinguish this from benign dev/CI traffic (config reads, health checks to approved endpoints) with near-zero false denies, deciding entirely inside the kernel.

**Instrumentation (`bpf/ebpf_jev.bpf.c`):** four non-sleepable LSM hooks, all scoped by `monitored()` (cgroup-id lookup, line 23–26):
1. `lsm/task_alloc` (31–45): copies a 32-byte recurrent state `h[32]` plus taint metadata from parent to child task storage (`BPF_MAP_TYPE_TASK_STORAGE`), increments `fork_depth` (cap 6), propagates `inherited_taint` if the parent had any protected opens.
2. `tp_btf/sched_process_fork` (55–73): telemetry only.
3. `lsm/bprm_check_security` (246–251): classifies the executable against a userspace-registered inode→class map (`binary_classes`, 256 entries), counts execs since the last protected open, hashes the filename into FNV-1a 3-gram embeddings.
4. `lsm/file_open` (241–245): matches `(dev, ino)` against `protected_objects_map`; only registered inodes advance the recurrent state (156–160 — a deliberate "recurrent clock" rule), tracks open mode (rdonly/wronly/rdwr) and `protected_open_count`.
5. `lsm/socket_connect` (252–256): extracts `sa_family`, port bucket, and loopback/private/allowlisted-CIDR class (`destination()`, 120–141), runs the full `64→64→4` INT8 forward pass, emits a `BPF_RINGBUF` event, and returns `-EPERM` when `deterministic_floor_deny || (y[exfil] >= thresh_deny && y[uncertainty] <= max_uncertainty)` (226–228). The deterministic floor is: **any connect to a non-allowlisted destination after a protected open = deny**, regardless of model output.

**Scoring (`bpf/ebpf_jev_common.h`, SPEC §2):** fixed-point INT8 MLP `in[64]=[x[32] event features | h[32] state]` → 64 → 4 heads (`exfil_risk`, `evasion_chain`, `benign_dev_workflow`, `uncertainty`), ReLU + arithmetic right shift, 256-byte calibrated sigmoid LUT, unsigned 32-bit accumulators defining two's-complement wrap. Four comparators are trained/evaluated side-by-side (`rule_fsm`, `oblivious_gbdt`, `stateless_mlp`, `recurrent_jev`) — the recurrent state carry is claimed to be worth +25 pp recall at 0 false denies.

**Verification approach (real strength):** 500-vector bit-exact ("0-LSB") parity between the Python fixed-point reference (`ml/fixed_point.py`), a userspace C reimplementation (`src/parity_check.c`), and the live in-kernel BPF program; a real Linux 6.12.118 verifier run (21,457/1,000,000 insns on `socket_connect`, committed `ml/out/eval_metrics.json`); a 7-check live KVM acceptance suite (`testbed/verify_demo.py`) that replays the exact fork→exec→connect chain and checks lineage (inherited state, h[32] equality across fork), packet counts, hot-swap generation, parity, and zero ring-buffer drops. Model hot-swap is a double-buffered map with a readers refcount (`models_map[2]`, `active_slot`, `readers`) — the protocol is correct (readers pin the old slot; flip happens after quiesce).

**Evasion vectors (what the author documents vs. what remains open)** — this is where the defensive claim ("blocks secret exfiltration before a single packet leaves the machine") is narrower than it reads:

| # | Vector | Detail | Where |
|---|---|---|---|
| E1 | `sendto()`/`sendmsg` on unconnected sockets | `lsm/socket_connect` fires only from `connect(2)`. `udp_send:sendto("10.0.0.5", secret)` never triggers scoring or the deterministic floor. Not mentioned in SPEC/README. | `bpf/ebpf_jev.bpf.c:252-256` |
| E2 | UNIX/Netlink sockets | `destination()` returns 0 for family ∉ {AF_INET, AF_INET6} → `x[5]=0`, `dst=0` → deny condition `dst && ...` is false → always ALLOW. A helper daemon outside the cgroup can relay. | `ebpf_jev.bpf.c:120-141, 226` |
| E3 | File-based egress | No write-hook: writing the secret to `/tmp` for later shipping by another process is never scored; monitoring is connect-time only. | design |
| E4 | RFC1918/ULA = "local private" | Private-space destinations are classified 75 (suspicious) not 127 (unapproved); the deterministic floor triggers on `dst==2` (unapproved) — so exfil to `10.x` keeps state but a tuned model can score below `thresh_deny`. Public-IP-only severity is enforced only by training distribution. | `ebpf_jev.bpf.c:134-136` |
| E5 | Content-blindness | Features are metadata only (class, mode, counts, ages, port) plus a filename 3-gram embedding. Renaming a payload script to mimic a benign name (`git`, `config.yaml`) directly manipulates the embedding input space. | `ebpf_jev.bpf.c:169, 176`, `common.h:80-90` |
| E6 | Inode-registry bypass | Binary class comes from a `(dev,ino)` map; copying a script to a new path yields class 0 ("other") — and notably *unknown binaries score as more benign than python3/curl (class 127)*, a perverse incentive. Same for re-creating the protected file (new inode = unregistered). | `warden.c:50-71`, `bpf:157-174` |
| E7 | Per-thread state races | Task storage is per `task_struct` (thread). Threads spawned *before* the protected open never inherit taint; a worker thread can perform the exfil connect with a clean `h[32]`. `task_alloc` copies state at thread creation only. | `ebpf_jev.bpf.c:31-45` |
| E8 | fd passing / pre-opened fds | The secret opened by a *non-monitored* parent before cgroup attach, or passed via `SCM_RIGHTS`, taints nobody; the taint counters only observe opens inside the monitored cgroup after attach. | `monitored()`, `bpf:23-26` |
| E9 | cgroup scope = trust anchor | Everything is gated on cgroup membership; any escape from the cgroup (or root, or module unload) disables the whole control. Root can also rewrite `mode`, weights, and registries. | `bpf:23-26`, `warden.c:158-175` |
| E10 | Uncertainty abstention | Without the floor, a high-uncertainty exfil is allowed (`scores[0]>=thresh && scores[3]<=max_unc` is the only model-based deny). Calibration (ECE 0.025) is distribution-bound. | `bpf:226-228` |

None of these are hidden — the SPEC honestly describes hook semantics — but the README headline ("0 bytes leaked") holds **only for the modeled connect-based chain**. As a *detection research artifact* this is fine; as a *deployed control* it would need sendmsg/file/unix coverage, per-thread-group state, and content or egress-socket telemetry.

**Are the demo scripts safe?** Yes. `demo/1..3*.py` assert inert fixtures (`/tmp/ebpf-jev-demo/*`, contents `DEMO_MODE=fixture`), bind/connect only to `127.0.0.1:19998/19999` (`demo/listeners.py:10-14` binds loopback only), and the "exfil" script (`demo/3_exfil_fork_chain.py`) sends only a fixed 16-byte loopback marker `INHERITANCE-TEST` on its failure path — nothing leaves localhost, no real secret material exists. `demo/4_hotswap_weights.sh` sends a path over the AF_UNIX control socket; it only mutates the live BPF weight map (gen 1 → gen 2), not the filesystem. `testbed/run_vm.sh:7` and `start_demo_vm.sh:11` run QEMU with `-nic none` (loopback-only guest), `snapshot=on` disk, and a digest-pinned builder image (`testbed/build.sh:4`). **No offensive payload exists anywhere in the demo path.**

**BPF verifier-safety:** strong. All loops are bounded (`bpf_loop` with static trip counts 62/64/4/32 plus in-callback `i>=N` guards), hash-table probing is mask-bounded, all kernel pointers are read via `BPF_CORE_READ`/`bpf_probe_read_kernel*` with explicit length checks (`len>=16`/`len>=28` for sockaddr, `bpf_probe_read_kernel_str` into fixed 65-byte buffers), per-CPU scratch avoids stack overflow, slot indexes are masked (`active_slot&1`, `h&1023`, `(logit+128)&255`), and committed verifier logs (`ml/out/eval_metrics.json`, `--verifier-report`) substantiate the numbers. Two minor robustness notes: `task_alloc` returns `-1` (fork failure) if task-storage allocation fails under memory pressure (L3), and `jev_hidden` relies on implementation-defined `(__s32)` conversion of an unsigned accumulator (documented in a comment; fine on clang).

### 2.2 `04-ring1-kernel-surgeon` — defensive framing and reality

**Framing:** The README/ARCHITECTURE present it as *kernel crash analysis and healing research*: a Type-1 AMD SVM hypervisor intercepts `#PF`/`#DE`/`#UD` in Ring 0 before Linux panics, uses a local MiniCPM5-2B (Q4_K_M on a read-only NVDIMM, unmapped in NPT) to choose one of three actions — `PATCH_BYTES` (length-preserving in-place fix), `PASS_TO_LINUX` (re-inject), `HALT_FOR_DUMP` (freeze) — with a strict safety policy (patch only when `cpl=0, extable=0, bug_warn=0, lock_held=0, irq_ctx=0, side_effect=0, stack_ok=1, obs_complete=1`), and a 3-tier verifier (schema, Capstone policy, disposable KVM run with canaries/lock-depth/boot_id/uptime postconditions) used as the RL reward. `guest/crash_mod` is explicitly a *fault-injection test harness* (deliberate NULL deref, `div ecx` by zero, `ud2`, `_ASM_EXTABLE` probe, spinlock-held fault) and `guest/bench_mod` is the *verifier's* postcondition module. Lab hygiene is good: nested QEMU/KVM (`-cpu EPYC,+svm`), VNC bound to loopback by default, `ARCHITECTURE.md` states the host OS is never modified.

**What the same primitives are worth offensively:** the implementation is a near-complete blueprint for a Type-1 kernel-patching implant:
- **Guest kernel `.text` patching bypassing guest protections**: `guest_write_gva()` (`hv/npt.c:118-127`) writes guest physical memory byte-by-byte, explicitly bypassing `CR0.WP` and read-only PTEs — invisible to guest integrity monitors.
- **Self-concealment from the guest**: hypervisor memory (2 MiB ELF arena, 64 MiB LLM arena, 2 GiB weights) is unmapped in NPT (`hv/npt.c:47-53`) and carved out of guest E820 (`hv/linux_boot.c:282-304`) — a rogue Ring 0 write cannot touch it, and a guest access to it produces `#NPF` which halts (detection tripwire, `main.c:293-297`).
- **Cloaking**: CPUID leaf `0x80000001` has SVM bit cleared, `RDMSR` on EFER hides `SVME` (`main.c:242-252`); a custom hypervisor CPUID leaf `0x40000000` *does* advertise `"Ring1Surgeon"` — so it is detectable by design, which is a responsible choice, but the `#PF` fast-path (CPL≠0 or CR2≥0x1000 re-inject) means a guest cannot easily observe the monitor.
- **Guest-controlled decision inputs (H4)**: `VMMCALL` command `0x53555249` (`main.c:280-288`) copies a 368-byte `R1ContextHint` — the *safety flags themselves* (`lock_held`, `side_effect`, `stack_ok`...) plus free-text `contract`/`log_tail` strings — from guest memory and feeds it into the LLM prompt (`surgeon.c:251-273`). `crash_mod` does exactly this (`surgeon_crash.c:40-67`). A malicious guest can therefore (a) lie about hazard flags to coax `PATCH_BYTES`, and (b) inject arbitrary prompt text (classic prompt injection) to steer the generated patch. Mitigations exist — output schema parsing, length-must-equal-fault-length, and `validate_patch_bytes` — but see H3 for validator gaps.

**Conclusion (Part A):** genuinely defensive framing and honest lab scoping; the defensive value (crash triage + verified healing) is real, but the artifact doubles as a reference implementation of hypervisor-based stealth kernel patching. It should be treated as *dual-use, lab-only* (see §4).

### 2.3 Projects 01/02/03

No security threat model is claimed: they are inference/training engines. Their security interest is file-format parsing of weight binaries and CLI handling (§3.4–§3.6) and bare-metal drivers (§3.5).

---

## 3. PART B — Vulnerabilities in the code (offensive-findings review)

### 3.1 `04-ring1-kernel-surgeon` — hypervisor

- **[H3] Patch validator is a blacklist with gaps; decoder mishandles VEX/EVEX.**
  `hv/surgeon.c:136-161 (validate_patch_bytes)` rejects control flow (`EB/E8/E9/EA/C3/C2/CB/CA/CF/CC/CD/CE/F4/FA/FB/FF`, `0x70-0x7F`, `0xE0-0xE7`), `0F 0B/05/07/30/32/01/B9/FF`, `0F 80-8F`. **Not rejected:** `0F 20/22/23/24` (MOV to/from CR/DR — e.g. `0F 22 E0` = `mov cr4, rax` can clear SMEP/SMAP in the guest), `0F 00` (LLDT/LTR/SLDT/STR group), `0F 06` (CLTS), `0F 08/09` (INVD/WBINVD), `0F AA` (RSM), `EC-EF` (IN/OUT DX), `6C-6F` (INS/OUTS), `9C/9D` (PUSHF/POPF — flag/IOPL manipulation). Additionally `hv/x86_decode.c` has no VEX (`C4/C5`) or EVEX (`62`) cases — they fall to `default: has_modrm=false` (lines 203–208), producing a **wrong instruction length**, so a patch containing a VEX/EVEX instruction can pass length validation while encoding different semantics than assumed. The length decoder itself is otherwise careful (bounds-checked ModRM/SIB/disp/imm, 15-byte cap).
  Note the asymmetry: the *training-time* verifier (`verifier/kvm_verifier.py:118-143`) is much stricter — Capstone full decode, forbidden-mnemonic set, CR/DR/segment-operand ban, and **no memory operands** — but that validator is not present in the deployed hypervisor path, which permits memory-writing patches (e.g. arbitrary same-length stores).
  **Remediation:** replace the blacklist with the Capstone-equivalent allowlist (re-derive length with an exact decoder or verify each candidate patch against `kvm_verifier.static_validate_patch` semantics in firmware; explicitly forbid all `0F 00/06/08/09/20-24/AA`, VEX/EVEX, and any memory operand; require a signed manifest of allowed patch patterns).

- **[H4] Guest-controlled prompt injection into the patching engine.** `hv/main.c:280-288` (VMMCALL `0x53555249` → `guest_read_gva(... &h, sizeof(h))` → `surgeon_set_hint`), `hv/surgeon.c:55-62, 227-273`. Guest-supplied flags directly gate the 3-action policy and guest-supplied `contract`/`log_tail`/`sym` strings are concatenated into the LLM prompt. The only input check is a 32-bit magic (`0x52314854`). A guest can fabricate "safe" telemetry or poison the contract text. **Remediation:** derive hazard flags from hypervisor-observable state (interrupt flags in VMCB, stack walk, CR2/decode of the faulting site) instead of guest assertions; treat guest strings as data (length-capped, charset-filtered, excluded from the decision-relevant prompt), and rate-limit/ignore hint hypercalls from non-annotated contexts.

- **[H1] Dashboard: no auth, default `0.0.0.0`.** `dashboard/server.py:315-317` (`DASH_HOST` default `0.0.0.0`); `scripts/start_live_services.sh:17-20` launches both TensorBoard and the dashboard bound to `0.0.0.0`; `scripts/run_dashboard.sh:21` does the same for TensorBoard. `/api/state` serves the full training corpus (prompts, teacher reasoning, patch hex, run paths) to any LAN peer. TensorBoard additionally exposes logdir download. **Remediation:** default to `127.0.0.1`, require an explicit opt-in env for non-loopback, add a token or reverse-proxy auth, and never run on multi-user hosts.

- **[H2] Stored XSS in dashboard.** `dashboard/server.py:239-253` interpolates `scenario_id`, `expected_action`, `pred_action`, `disasm_patch`, `student_target`, `prompt`, `teacher_reasoning` into `innerHTML` with no escaping. `teacher_reasoning` originates from the **third-party DeepSeek API** (`dataset/generate_deepseek.py`) and `student_target` from model outputs — i.e., remote-model-controlled strings rendered as HTML in an unauthenticated page. **Remediation:** escape all fields (or build DOM nodes via `textContent`), add CSP.

- **[L1] Dead but dangerous MSR passthrough.** `hv/main.c:242-266`: the `VMEXIT_MSR` handler executes host `read_msr(msr)`/`write_msr(msr, v)` for any non-EFER MSR. Currently unreachable (MSRPM intercepts only EFER, `main.c:66`), but if the MSRPM is ever extended, every intercepted guest WRMSR would be executed **on the host CPU** unfiltered. **Remediation:** delete the else-branch or allowlist explicitly.

- **[L2] Unbounded BPE merge probing.** `hv/llm_engine.c:614-628`: `bpe_lookup_merge` linear-probes until an empty slot; a malformed `.r1m` with a fully-occupied table loops forever (guest frozen in Ring -1 mid-exit), and `merge_ht_cap == 0` yields mask `0xFFFFFFFF` → wild index. Header fields (`dim`, `n_layers`, `vocab_size`, tensor `offset`) are likewise unvalidated (`r1_llm_init`, 400–480) — a corrupt/malicious model steers memory reads within the 0–8 GiB host-identity mapping and, since the LLM output feeds patch decisions, a crafted model is a decision-integrity problem (see also M2, §5). **Remediation:** validate header/offsets/tensor byte ranges against the NVDIMM size; guarantee ≥1 empty slot; bound probe iterations.

- **[M9] Multiboot2 parsing robustness.** `hv/linux_boot.c:83-147`: a tag with `size == 0` advances `cur` by 0 → infinite loop; module ranges (`mod_start/mod_end`) are copied (`hv_memmove`, 186–191) without bounds checks. Trusted-bootloader assumption; low practical risk, but the parser runs in Ring -1 with full physical access. **Remediation:** reject `size < 8`, validate `mod_end > mod_start` and module ranges against the memory map.

- **[Info] NPT/page-walk hygiene is otherwise good.** `guest_gva_to_gpa` (`hv/npt.c:69-105`) checks `Present` at every level and bounds table physical addresses < 4 GiB; byte-wise `guest_read_gva/guest_write_gva` avoid cross-page issues; `#NPF` halts. `fb.c` clips every pixel write (fb.c:28-77). `console_readline` (02 drivers.asm:478+) and `read_stdin_line` (01 main.asm:836-877) are properly bounded.

### 3.2 `04-ring1-kernel-surgeon` — guest modules, verifier, scripts

- **[C1] `guest/bench_mod/surgeon_bench.c` — world-writable arbitrary kernel code execution.**
  Line 22: `static u8 section(".text") aligned(4096) bench_exec_slot[4096]` — a *writable, executable* kernel text slot; line 190: `proc_create("surgeon_bench", 0666, ...)`; lines 107–171: an unprivileged user writes `exec <hex> <off> <len> <patch> <out> <ret>` and the module copies arbitrary bytes into the exec slot and calls it as `stub_fn_t` in Ring 0. On the dedicated verifier VM (with `rodata=off`) this is the intended design; loaded anywhere else it is a one-command unprivileged root primitive. **Remediation:** mode `0600`/`0200`, gate on a debug-only Kconfig, or replace with a `sysctl`-gated test-bench; never ship the module outside the verifier image; document the `rodata=off` requirement loudly.
- **[M7] `guest/crash_mod/surgeon_crash.c:206`** — `/proc/surgeon_crash` created `0222` (write-by-any). Any unprivileged guest user can inject kernel faults. Lab module; same remediation (restrict mode / capability check).
- **[Info] `verifier/kvm_verifier.py`** — capabilities are modest and safe: spawns list-form `qemu-system-x86_64` with `-kernel/-initrd` (no `shell=True`), feeds one-line commands to the guest init over stdin, parameterized SQLite cache, Capstone static checks, `-2.0` reward for dangerous continues, adversarial self-tests. Commands sent to the guest are composed from local scenario data. No host command injection found. Reward-cache keying on `(env, scenario_id, action, patch_hex)` is deterministic; cached `diagnosis` is overwritten from the new output (minor display nit).
- **[M8] QEMU VNC remote option.** `scripts/run_qemu.sh:8` defaults `VNC_BIND=127.0.0.1` but README documents `VNC_BIND=0.0.0.0` for remote access — QEMU VNC is unauthenticated. **Remediation:** prefer SSH-tunneled loopback; add `-object tls-creds` or password if remote is needed.
- **[L6] `scripts/start_live_services.sh:9-14`** kills whatever process listens on ports 6006/8780 by PID — can terminate unrelated local services. **[L5]** `scripts/mkiso.sh` interpolates `${CMDLINE}` unquoted into generated `grub.cfg` (build-time config injection by the person invoking the script; quote it).
- **[M1] `trust_remote_code=True`** in `training/sft_minicpm5.py:61,76`, `grpo_minicpm5.py:53`, `eval_model.py:36,41` — loading tokenizer/model with remote code executes attacker-controlled Python from any HF repo the path points to. Acceptable for a known model (MiniCPM needs it), but must be pinned to a commit hash and run offline/venv'd. **[Info]** `dataset/generate_deepseek.py` sends scenario telemetry to api.deepseek.com (documented; key handled without printing; `.env` read local-only).

### 3.3 `05-ebpf-jev` — userspace loader and control plane

- **[M5] Weight-pack integrity without authenticity; unauthenticated control socket.** `src/warden.c:27-49` validates only exact size, magic `JEV1`, and `shift<=30`; `thresh_deny`/`max_uncertainty`/all weights are attacker-swappable values. The hot-swap path accepts a path over `/run/jev/warden.sock` (`warden.c:130-152`, dir created `0700` at 218) — as root this is root-only, but any process with equivalent privileges (or the same UID) can disable denial by pushing a pack with `thresh_deny=255`. Commit `9389c88` ships pretrained packs (`ml/out/ebpf_jev_model.bin`, `ebpf_jev_gbdt.bin`, `stateless_mlp.bin`, `ebpf_jev_weights.h`) with **no signature/hash pinning**. **Remediation:** pin pack SHA-256, sign packs, verify at load; document socket trust.
- **[M6] Inode-registry TOCTOU.** `warden.c:50-55` `obj()` does `stat()` then registers `(dev,ino)`; the file can be replaced between stat and registration (and later), classifying the wrong inode. Low impact in the demo (fixtures under `/tmp`), real impact if used to protect live secrets. **Remediation:** open the file first and `fstat` the fd; re-verify periodically.
- **[L3] Fork denial on allocation failure** — `bpf/ebpf_jev.bpf.c:37` returns `-1` from `task_alloc` when task storage can't be created (monitored cgroup only): memory-pressure DoS vector inside the monitored cgroup. **Remediation:** return 0 and let the first scoring hook lazily create state.
- **[L4] Testbed virtfs exposure.** `testbed/run_vm.sh:8` / `start_demo_vm.sh:11` mount the entire repo (`$PWD`) into a root shell inside the guest via 9p `security_model=none`; the guest (which loads BPF LSM and runs as root) can therefore write host files as the invoking user. Fine for a disposable lab; flag for anyone reusing the harness. **Remediation:** mount a read-only subset or a scratch dir.
- **[Info] Everything else in 05 is clean:** `pack()` enforces exact size + EOF (warden.c:27-34); `parity_check.c` strictly validates JSON types/ranges and NUL-truncates names; `ml/*.py` contains no `eval/exec/pickle/joblib` (the only `torch.load` uses `weights_only=True`, `ml/train_and_eval.py:26`); the model codec (`ml/fixed_point.py`) is a raw struct with size+magic checks; demo JSON output escapes strings (`json_string`, warden.c:88-97).

### 3.4 `01-qwen3-inference` + `shared/` (assembly core)

- **[M2] Model-file header is fully trusted.** `shared/transformer.asm` (`model_init`, lines 69–345): magic + version are checked (114–121), but **none** of `HDR_DIM/HIDDEN_DIM/N_LAYERS/N_HEADS/N_KV_HEADS/HEAD_DIM/VOCAB_SIZE/MAX_SEQ_LEN`, `HDR_OFF_TOKENIZER/EMBED/LAYERS/FINAL_NORM`, `HDR_LAYER_STRIDE`, or `HDR_FILE_SIZE` are validated against the mmap'd file size (r14). Consequences with a crafted/malicious `.asmbin` (the exact "downloaded weights" supply-chain surface):
  - Tensor/base pointers computed at 186–210 can point outside the mmap → OOB read → SIGSEGV or reading other mapped objects;
  - Arena allocation sizes are products of header u32s (`n_layers * max_seq * kv_dim * 4`, lines 279–285) that can **wrap 64-bit**, producing an undersized arena while `transformer_forward` writes with full dims → controlled in-arena/out-of-arena corruption;
  - `HDR_FILE_SIZE` is defined but never checked.
  The same trust pattern applies to 02's zero-copy module binding and 03's `.gptckpt` (below). **Remediation:** after mmap, verify every offset+computed-tensor-size ≤ file size, reject dims that overflow arena math (`__builtin_mul_overflow`-equivalent checks in asm: `jo` after each `imul`), and clamp `MAX_SEQ` to a sane maximum.
- **[M4] `token_id` never bounds-checked in `transformer_forward`.** `shared/transformer.asm:418-425` computes `emb_row = EMB_PTR + token_id * stride` with no `cmp token_id, CTX_VOCAB_SIZE`. The `--tokens <csv>` path (`01/main.asm:303-333`) accepts arbitrary u32 values (parse wraps silently, stored as `eax`), so `--tokens 999999999` dequantizes from an attacker-chosen offset → crash or, with `--dump-logits`, leakage of in-file (or OOB, if within mapping) data into a file the user writes. **Remediation:** bounds-check the token at the top of `transformer_forward` (2 instructions) and in the CSV parser.
- **[M3] `-n` overflows the generation buffer (arena-contained).** `01/main.asm:627-660`: the decode loop's only structural bound is `r13 < CTX_MAX_SEQ` (up to 40,960 for Qwen3-0.6B exports) while `CTX_BUF_GEN` is `MAX_GEN_TOKENS*4` = 8192 entries (`constants.inc:101`, allocated transformer.asm:277). `opt_max_tok` comes from `parse_u64` with no clamp, so `-n 20000 --chat` writes past `BUF_GEN` into the adjacent `K_CACHE` allocation — silent KV-cache corruption (wrong outputs), not escape from the arena, but a real memory-safety bug. **Remediation:** clamp `opt_max_tok` to `min(MAX_GEN_TOKENS, MAX_SEQ)` at parse time.
- **[M10] Numeric parsing is overflow-silent.** `shared/syscalls.asm:211-223` `parse_u64` (`imul rax,10` wraps), `229-269` `parse_f32` (no range checks). Feeds `-c/-n/-t/-seed`. Threads are clamped (`threads.asm:40-51`, 1..64, and spawn failure handled); `-c` is clamped to header; `-n` is not (M3). **Remediation:** add overflow detection (`jo`/`jc`) and clamp.
- **[Info] BPE probing hang** — `shared/tokenizer.asm:87-97` probes the merge hash table until `HT_EMPTY_RANK`; a table with no empty slot (malformed model) loops forever. Same class as L2.
- **[Info] Positive notes:** stack canary absence is moot (no stack buffers take attacker length; `g_line_buf` reads are bounded); all ELFs link with `-z noexecstack` (`Makefile:7`); `--dump-logits` writes with `0o644` via `O_WRONLY|O_CREAT|O_TRUNC` (constants.inc:23) — follows symlinks (minor, self-inflicted); chat REPL bounds-checks everything (`read_stdin_line`, tokenizer `max_toks` discipline incl. the -16 slack in chat template, tokenizer.asm:176-205).

### 3.5 `02-baremetal-os`

- **[Info] Hardcoded layout, RWX-everything by design:** `boot.asm:95-117` identity-maps all 0–4 GiB with 2 MiB pages `P|RW|PS` (0x83) — no NX anywhere, MMIO range gets UC (0x9B). No stack canaries (pure asm), no SMP-atomicity issues found in a skim of the AP trampoline mailbox protocol (smp.asm:120-290: INIT-SIPI-SIPI with check-in bitmask, twice-sent SIPI for stragglers — standard).
- **[Info] Input handling is bounded:** `parse_cmdline` (kernel.asm:1040-1290) clamps keys to 30 bytes and values to `CMDLINE_BUF_SIZE-1` (1024); `opt_prompt_buf` is the same size (kernel.asm:1403-1407), so the unbounded copy loop at 1141-1148 is safe; `console_readline` (drivers.asm:478+) enforces `max_len-1`, handles backspace/CRLF/UTF-8 bytes.
- **[Info] Model binding trusts the Multiboot module memory** (same M2 header-trust class, but the "attacker" is whoever builds the ISO).
- **[Low, implicit] The OS runs the LLM on whatever bytes are in module RAM with zero authentication of the model** — fine for a demo; if anyone ships this as an appliance, M2 remediation applies.

### 3.6 `03-minigpt-train`

- **[M2-class] `.gptckpt` header trust.** `main.asm` `load_checkpoint` (~1082–1130): verifies magic+version, then adopts `VOCAB/DIM/LAYERS/HEADS/HIDDEN/SEQ` from the file with no cross-check against the compiled model layout or the file's remaining size; weights are consumed with file dims while the params arena was sized for the built-in layout — OOB reads (crash) or index confusion on malformed checkpoints. `save_checkpoint` is fine (single header, bounded writes). **Remediation:** validate dims against `train_constants.inc` expectations (or store the arena layout hash in the header and compare).
- **[Info] The 1,922-line trainer/tui/sgemm/kernels show disciplined pointer math and consistent `cmp/jae` loop guards; no `rep movs`-style unchecked bulk copies exist anywhere in the assembly (all copies are explicit bounded loops).**

### 3.7 Cross-cutting script/tooling hygiene

- All shell scripts (`scripts/`, `04 .../scripts/`, `05 .../testbed/`, `05 .../demo/`) use `set -euo pipefail` (or `set -eu`), quote variables, use `mktemp` + traps for scratch dirs, and pass explicit arguments. **No shell-injection sink found** (no unquoted variable reaches `sh -c`/`eval`; `${CMDLINE}` into grub.cfg is the only interpolation, L5).
- All Python subprocess usage is list-form without `shell=True`; `ast.literal_eval` used where parsing untrusted-ish text (05 testbed/verify.py:100) — safe.
- No world-writable files are created by scripts (initramfs contents are 0755/0644; the 0666/0222 proc entries are created by kernel modules at runtime — C1/M7).

### 3.8 eBPF program: can it be tricked/bypassed? (summary pointer)

Yes, along the ten vectors enumerated in §2.1 (E1–E10). The BPF C itself is verifier-clean and bounds-safe; the bypasses are all at the *coverage/trust* layer, not memory safety. TOCTOU between collection and scoring is inherent to the design (open-then-connect windows are bridged by the recurrent state, which is exactly the project's contribution; the remaining gaps are E7/E8 parallelism and fd-passing).

### 3.9 Consolidated findings table

| ID | Severity | Component | Location | Finding | Remediation (short) |
|---|---|---|---|---|---|
| C1 | Critical | 04 bench_mod | `guest/bench_mod/surgeon_bench.c:22,107-171,190` | 0666 proc entry + writable exec `.text` slot = unprivileged arbitrary Ring 0 code execution | mode 0600, capability gate, verifier-image only |
| H1 | High | 04 dashboard | `dashboard/server.py:315-317`; `scripts/start_live_services.sh:17-20`; `scripts/run_dashboard.sh:21` | Unauthenticated telemetry/HTTP service bound `0.0.0.0` (incl. TensorBoard) | default loopback; auth token; opt-in exposure |
| H2 | High | 04 dashboard | `dashboard/server.py:239-253` | Unescaped `innerHTML` of API/LLM-derived fields → stored XSS | escape/`textContent` + CSP |
| H3 | High | 04 hv | `hv/surgeon.c:136-161`; `hv/x86_decode.c:111-209` | Patch blacklist misses MOV CR/DR, CLTS, INVD/WBINVD, LLDT/LTR, IN/OUT, RSM; VEX/EVEX lengths wrong; live validator weaker than training verifier | allowlist validator + exact decoder incl. VEX/EVEX; forbid memory operands & privileged ops |
| H4 | High | 04 hv | `hv/main.c:280-288`; `hv/surgeon.c:55-62,227-273`; `guest/crash_mod/surgeon_crash.c:40-67` | Guest-controlled hint hypercall injects policy flags + prompt text into patching engine | derive flags from VMCB/hypervisor state; sandbox guest strings |
| M1 | Medium | 04 training | `training/sft_minicpm5.py:61,76`; `grpo_minicpm5.py:53`; `eval_model.py:36,41` | `trust_remote_code=True` → RCE from model repos | pin revision hash; offline load; document |
| M2 | Medium | 01/02/03/04 | `shared/transformer.asm:114-210,279-285`; `03 .../main.asm:1082-1130`; `04 .../llm_engine.c:400-480`; 02 model binding | Model headers (offsets/dims) unvalidated vs file size; 64-bit arena-size truncation possible | validate all offsets+sizes; overflow-checked mul; reject absurd dims |
| M3 | Medium | 01 | `01/main.asm:627-660`; `shared/constants.inc:100-101` | `-n > 8192` overflows `CTX_BUF_GEN` into adjacent arena (KV corruption) | clamp `opt_max_tok ≤ MAX_GEN_TOKENS` |
| M4 | Medium | 01/shared | `shared/transformer.asm:418-425`; `01/main.asm:303-333` | `token_id` unbounded; `--tokens` CSV accepts arbitrary u32 → OOB embedding read / logits leak | bounds-check token vs `CTX_VOCAB_SIZE` |
| M5 | Medium | 05 | `src/warden.c:27-49,130-152,218-220`; `ml/out/*.bin` (committed) | Weight pack integrity-only (no authenticity); control socket unauthenticated; deny threshold swappable | sign/pin packs; verify at load; document socket trust |
| M6 | Medium | 05 | `src/warden.c:50-55` | stat→inode registration TOCTOU for protected/binary classes | open-then-fstat; periodic re-verify |
| M7 | Medium | 04 crash_mod | `guest/crash_mod/surgeon_crash.c:206` | `/proc/surgeon_crash` mode 0222 — any user triggers kernel faults | restrict mode/capability |
| M8 | Medium | 04 scripts | `scripts/run_qemu.sh:8` (+README), `run_demo_vnc.sh:20` | Documented unauthenticated VNC on `0.0.0.0` | tunnel via SSH; enable VNC auth/TLS |
| M9 | Medium | 04 hv | `hv/linux_boot.c:83-147,186-215` | MB2 `tag->size==0` infinite loop; module copy sizes unvalidated | validate tag size and module ranges |
| M10 | Medium | shared | `shared/syscalls.asm:211-269` | `parse_u64`/`parse_f32` silent overflow/wrap feeding `-n/-c/-seed` | overflow-checked parse + clamps |
| L1 | Low | 04 hv | `hv/main.c:242-266` | Host `read_msr/write_msr` passthrough in dead else-branch (hazard if MSRPM extended) | delete/allowlist |
| L2 | Low | 04 hv | `hv/llm_engine.c:614-628,400-480` | Unbounded BPE probe loop; `merge_ht_cap=0` → wild index; header offsets unchecked | validate; bound probes |
| L3 | Low | 05 bpf | `bpf/ebpf_jev.bpf.c:37` | `-1` from task_alloc on storage-alloc failure → fork DoS under memory pressure | return 0; lazy state creation |
| L4 | Low | 05 testbed | `testbed/run_vm.sh:8`; `start_demo_vm.sh:11` | 9p `security_model=none` mounts repo into root guest (host FS write access) | read-only subset mount |
| L5 | Low | scripts | `scripts/mkiso.sh:47-56` | `${CMDLINE}` unquoted into generated grub.cfg | quote/sanitize |
| L6 | Low | 04 scripts | `scripts/start_live_services.sh:9-14` | Kills arbitrary PIDs bound to ports 6006/8780 | scope to owned PIDs |
| L7 | Low | 03 | `03 .../main.asm:1082-1130` | `.gptckpt` dims not validated vs layout/file size → OOB read crash | validate dims/layout |
| L8 | Low | 01 | `01/main.asm:599-612`; `shared/constants.inc:23` | `--dump-logits` follows symlinks (O_CREAT\|O_TRUNC, 0644) | O_NOFOLLOW / O_EXCL |
| L9 | Low | 01/05 | `shared/tokenizer.asm:87-97`; `04 .../llm_engine.c:614-628` | Hash-probe infinite loops on malformed tables (hang) | bound iterations |
| L10 | Low | 05 | `src/warden.c:164,171` (`--mode/--allow-port` via `atoi`) | Non-numeric args parse to 0 silently (mode 0 = monitoring off) — footgun | strict parse |
| I1 | Info | 05 | design (see §2.1 E1–E10) | Coverage gaps: connect-only, UNIX sockets, sendto, per-thread state, cgroup scope, metadata-only features | document; add sendmsg/file hooks for production claims |
| I2 | Info | 05 | `bpf/*.c/h`, `src/parity_check.c`, `ml/` | BPF verifier-clean; strict parity; no pickle/eval/exec; `torch.load(weights_only=True)` | — (positive) |
| I3 | Info | 02 | `boot.asm:95-117` | Full 4 GiB RWX identity map, no NX, no canaries (bare-metal by design) | acceptable for demo; document |
| I4 | Info | 04 | `hv/npt.c`, `hv/main.c` | NPT/E820 self-isolation + `#NPF` halt + CPUID hypervisor leaf ("Ring1Surgeon") = honest detection surface | — (positive, with dual-use caveat §4) |
| I5 | Info | 04 | `dataset/generate_deepseek.py:55-66,92` | Telemetry sent to third-party API; key handled without logging | document data egress |
| I6 | Info | repo | `LICENSE`, no `SECURITY.md`, no signed releases | No vulnerability-reporting channel or release signatures | add SECURITY.md + signed tags |

---

## 4. PART C — Dual-use / safety classification

| Component | Classification | Notes — concern if run outside the lab |
|---|---|---|
| 01-qwen3-inference, 02-baremetal-os, 03-minigpt-train, shared/ | **Research / benign** | 14–33 KB zero-libc binaries; local-only I/O; the only real hazards are malformed-model parsing (M2/M4/M3) and offline training compute. No network egress. |
| 04 hv/ (hypervisor) | **Dual-use (research-framed)** | Runs on real hardware/VM as Ring -1 and can patch any Ring 0 code invisibly to the guest. Under QEMU/nested-SVM it is contained; booted bare on a laptop it patches the host kernel itself. The CPUID hypervisor leaf aids detection (good), but NPT-unmapped memory + E820 carving + CR0.WP-bypass writes are rootkit primitives. **Do not boot on production hardware; treat images as lab artifacts.** |
| 04 crash_mod / bench_mod | **Dual-use test harnesses** | bench_mod = unprivileged kernel-code-exec primitive (C1); crash_mod = unprivileged fault injection (M7). Acceptable only inside disposable verifier VMs (`rodata=off`). Never load on shared hosts. |
| 04 verifier/kvm_verifier.py | **Defensive tooling** | Disposable KVM runs, canaries, boot_id/uptime postconditions; safe. |
| 04 dataset/training/dashboard | **Research tooling; minor risks** | trust_remote_code (M1), third-party API egress (I5), unauth+XSS dashboard (H1/H2) — all operator-side, not victim-facing. |
| 05 bpf/ + src/warden | **Defensive (research maturity)** | Requires root/CAP_BPF + `lsm=bpf`; in-kernel deny decisions affect availability (false denies, fork DoS L3). Production claims should wait for E1–E10 closure. Kernel-version-coupled (CO-RE against 6.12 BTF). |
| 05 demo/ | **Benign** | Loopback-only inert fixtures; no external egress; hot-swap touches only the BPF weight map. |
| 05 testbed/ | **Benign, well-isolated** | `-nic none`, snapshot disk, digest-pinned builder; guest-to-host FS via 9p is the only coupling (L4). |
| scripts/ (root) | **Benign build tooling** | QEMU launches, ISO builders, verification harnesses; no destructive operations. |

**Bottom line on dual-use:** nothing in the repository is offensive malware, and the exfiltration demo contains no working payload. The highest-consequence artifacts if repurposed are (a) the 04 hypervisor's patching pathway, (b) bench_mod's exec slot, and (c) the dashboard's unauthenticated exposure. All three are gated by "lab-only" assumptions the code itself does not enforce.

---

## 5. Supply-chain / provenance

- **Committed model binaries:** `05-ebpf-jev/ml/out/{ebpf_jev_model.bin, ebpf_jev_gbdt.bin, stateless_mlp.bin}` (added in commit `9389c88`) and generated `ebpf_jev_weights.h`. These are inert data validated by magic/size at load (M5), but **no SHA-256 is published** in README/SPEC and nothing is signed — a tampered pack that disables `thresh_deny` would be indistinguishable from upstream. Add checksums to SPEC_CONTRACT.md and verify in `pack()`.
- **Downloaded weights (GGUF/HF):** 01 expects `Qwen/Qwen3-0.6B` via `huggingface-cli download` (README:31-40); 04 builds `.r1m` from a locally-produced GGUF (`export_gguf.sh` + `pack_r1model.py`). Neither pipeline pins hashes; the `.r1m` is loaded with zero validation in Ring -1 (M2/L2) — a swapped NVDIMM image is the hypervisor's highest-value tamper target since it feeds the patching LLM.
- **Pinned supply:** `05 .../testbed/build.sh:4` pins `debian:trixie-slim@sha256:...` — good. `export_gguf.sh` uses a local `/opt/llama.cpp`. `03` README fetches tinyshakespeare over HTTPS (`curl -fsSL`, no hash — acceptable for public text data).
- **Python deps:** no pickle/joblib/marshal; `torch.load(..., weights_only=True)` (05). The 04 training stack (`torch`, `transformers`, `trl`, `peft`, `gguf`, `capstone`, `fastapi`) is unpinned in docs; recommend a `requirements.txt` with hashes and a venv (scripts assume `.venv/`).
- **Runtime binaries:** `guest/vmlinuz` and `/usr/bin/busybox` are pulled from the host at build time unverified; OVMF firmware paths are standard. Fine for labs; not for reproducible/appliance builds.
- **Secrets:** `DEEPSEEK_API_KEY` from env or `.env` (never printed; `.gitignore` covers `.env`/runs) — adequate.
- **No SECURITY.md, no signed tags/releases** (I6).

---

## 6. Prioritized remediation roadmap

1. **C1:** restrict `surgeon_bench` proc mode + capability gate; never ship outside verifier image.
2. **H3:** port the Capstone allowlist validator into `hv/surgeon.c` (or pre-validate patches against a signed pattern table); extend `x86_decode.c` for VEX/EVEX; ban memory operands and all privileged opcodes in deployed patches.
3. **H4:** stop trusting guest-supplied hazard flags; sanitize/length-cap guest strings before they enter the LLM prompt; log hints to the HUD for auditability.
4. **H1/H2:** loopback-by-default dashboard + auth; escape all rendered fields; add CSP.
5. **M2/L2/L9/L7:** implement model-header validation (offsets/sizes/overflow) in `shared/transformer.asm`, `03 load_checkpoint`, `04 r1_llm_init`, and publish SHA-256 for every shipped weight artifact (M5).
6. **M3/M4/M10:** clamp `-n` to `MAX_GEN_TOKENS`; bounds-check `token_id`; overflow-checked `parse_u64`.
7. **05 hardening (if pursuing production claims):** add `sendmsg`/`write`-side coverage or explicitly scope the claim to `connect(2)`; per-thread-group state; document the metadata-only nature; sign weight packs.
8. **Process:** add SECURITY.md, signed releases, pinned Python requirements.

---

## Appendix — Files reviewed (abridged)

`README.md`; `Makefile`; `shared/{constants.inc,syscalls.asm,tokenizer.asm,transformer.asm,threads.asm,math.asm(partial),matmul.asm(grep)}`; `01-qwen3-inference/{main.asm,README}`; `02-baremetal-os/{boot.asm(partial),kernel.asm(partial),drivers.asm(partial),runtime.asm(grep),smp.asm(grep),os_constants.inc}`; `03-minigpt-train/{main.asm(ckpt+I/O sections),kernels/sgemm/model/tui(grep)}`; `04-ring1-kernel-surgeon/{README,ARCHITECTURE,Makefile,hv/*.c,hv/llm_engine.c,hv/npt.c,hv/main.c,hv/linux_boot.c,hv/surgeon.c,hv/x86_decode.c,hv/fb.c,hv/serial.c,hv/smp.c(partial),guest/*/*.c,verifier/kvm_verifier.py,dashboard/server.py,scripts/*.sh,scripts/pack_r1model.py,scripts/test_r1_llm.c(partial),scripts/verify_stage1.py(partial),dataset/generate_deepseek.py(partial),training/*.py(grep)}`; `05-ebpf-jev/{SPEC_CONTRACT.md,README,Makefile,bpf/ebpf_jev.bpf.c,bpf/ebpf_jev_common.h,src/{warden.c,parity_check.c},ml/{generate_dataset.py,neural.py,fixed_point.py,train_and_eval.py},ml/out/*.bin(metadata),demo/*,testbed/*}`; `scripts/{mkiso.sh,export_weights.py(grep),verify_*.py(grep),test_math.py(grep)}`; git index/log.
