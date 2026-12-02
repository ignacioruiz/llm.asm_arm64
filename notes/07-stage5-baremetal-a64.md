# Stage 5 execution plan — bare-metal AArch64 LLM OS (`asm-llm-os`)

Draft 2026-12-01, after release 0.1. Expands `PORT-PLAN.md` §1 "Stage 5 — Phase 2:
`02-baremetal-os` for AArch64" into an executable plan.
**Status: DRAFT — nothing started; needs the decisions in §9.**
Facts marked *(verified)* were read from the sources or probed on 2026-12-01;
everything marked *verify* is a hardware/venue fact to confirm in step 5.0/5.7.

---

## 0. Goal in one paragraph

Boot a board (or QEMU) straight into Qwen3-0.6B with no OS underneath: the
firmware loads two files — our `Image` and the `.asmbin` payload — into RAM and
jumps; our kernel sets up EL1, page tables, console and the other cores, then
runs the **unchanged** Stage-2 engine (tokenizer → transformer → `--chat`
REPL) bit-for-bit as on Linux. Deliverables: `aarch64/build/asm-llm-os.img`
(ARM64 Linux-Image format, also bootable by U-Boot `booti` and the Raspberry
Pi firmware), a serial harness, and three measurements Linux cannot give
cleanly — the true huge-page effect, the exact RAM footprint without an OS,
and time-to-first-token with zero page faults.

This is the stage that matches the project's stated purpose ("closer to the
metal": the footprint buys room for the model; boot straight to it). G5 stays
FAIL (non-blocking) and does not gate this stage.

## 1. What carries over unchanged — the bet

*(verified from `repo/aarch64/` today)*

| file | lines | platform imports | bare metal |
|---|---|---|---|
| `math.s` | 925 | none | unchanged |
| `matmul.s` | 927 | none | unchanged — the G2-proven kernels |
| `tokenizer.s` | 264 | `sys_write_all`, `str_len` | unchanged |
| `transformer.s` | 847 | `sys_openat_ro/close/fstat/mmap_file/mmap_anon/munmap` (10 call sites), `tp_*` | unchanged, **zero `ifdef`** (§4.6) |
| `prof.s` | 315 | `sys_write_all`, `write_u64` | unchanged |
| `main.s` | 1,155 | 16 `sys_*` call sites, `tp_init/shutdown`, `read_stdin_line` (its only inline `svc`, lines 972–1010) | unchanged except that `read_stdin_line` moves to the platform layer |
| `threads.s` | 538 | `sys_mmap_anon`; 6 inline `svc` (clone, futex wait, 3× futex wake, exit) | partitioning + done-slot protocol unchanged; 3 blocking primitives factored out (§4.6) |
| `syscalls.s` | 386 | — the platform layer itself | split (§4.6) |

The complete platform surface of the 5,357-line core is **17 symbols in
`syscalls.s` (10 syscall wrappers + 7 formatting helpers) + 4 `tp_*` symbols +
`read_stdin_line` + the initial stack layout `_start` expects**. Upstream
relies on the same split (`-DBARE_METAL`: 3 conditional sites, all in
`shared/transformer.asm`; `02-baremetal-os/{boot,drivers,runtime,smp,kernel}.asm`
supply the platform symbols — ≈ 4,000 lines on x86). We go one step further:
supply *virtual* versions of the five file syscalls so the core needs no
conditional code at all.

## 2. Scope

**MVP (release 0.2):** QEMU `-M virt` (hvf on m2; tcg for correctness) **and**
Raspberry Pi 5; UART console REPL (`--chat`, `/clear`, `/think`, `--temp`);
model delivered as a RAM payload by the loader; SMP 1..N via PSCI; batch mode
through bootargs with the same CLI flags as Linux.

**Non-goals for the MVP:** filesystem/SD/USB drivers; framebuffer and USB
keyboard; any interrupt controller (no IRQs at all); power management; EL0;
boards without FEAT_DotProd + FEAT_FP16; the ARMv8.0 fallback kernel.

**Optional 5b:** framebuffer text console (VideoCore mailbox on the Pi,
virtio-gpu on QEMU), USB keyboard, Odroid A55 boards, a Qwen3-1.7B footprint
demo on an 8 GB Pi 5.

## 3. Targets and ISA triage

Required ISA: **FEAT_DotProd + FEAT_FP16** (the port's baseline since Stage 0).

| board | cores | ISA | RAM | role |
|---|---|---|---|---|
| QEMU `-M virt` (m2, hvf) | ≤ 8 vCPU | host passthrough — M2 has asimddp/asimdhp *(verified)* | `-m 2G` | **primary dev + gate venue** |
| Raspberry Pi 5 (BCM2712) | 4× Cortex-A76 @ 2.4 GHz | ARMv8.2-A, DotProd+FP16 expected *verify* | 2–16 GB | **first board** |
| Odroid M1 / C5 (Cortex-A55) | 4 | ARMv8.2-A; DotProd/FP16 implementation-dependent *verify* | 4–8 GB | second board |
| Odroid N2 / M1S (Cortex-A73) | 4 (+2 A53) | ARMv8.0: no DotProd, no FP16 | 4 GB | needs the fallback kernel (D9) |
| Arduino Uno Q (QRB2210, Cortex-A53) | 4 | ARMv8.0: no DotProd, no FP16 | small | out of Stage 5: smaller model + fallback kernel |

ISA rows are read from the cores' architecture, not measured on a board. Verify
before relying on them: `grep -o -w 'asimddp\|asimdhp' /proc/cpuinfo`, or on
bare metal `ID_AA64ISAR0_EL1.DP ≥ 1`, `ID_AA64PFR0_EL1.ASIMDHP ≥ 1`, `.FPHP ≥ 1`.

**Prediction for the Pi 5** (to be scored later, as for every host): the A76
is an N2-lineage core at a lower clock on LPDDR4X (~6–8 GB/s aggregate), so
the engine should be **bandwidth-bound at every `t`**, like the Apple hosts,
not compute-bound like the server cores. Rough guess 8–10 tok/s at t=1 and
11–14 at t=4, with an engine/llama.cpp ratio nearer M2's (0.8–0.9) than N2's
(0.58–0.65).

## 4. Architecture

### 4.1 Boot protocol and entry
- Image = ARM64 Linux Image (56-byte header, magic `ARMd64`, LE flag),
  PC-relative code only until the MMU is on; never assume the load address.
  The same file boots through QEMU `-kernel`, U-Boot `booti`, and the Pi
  firmware (`kernel_2712.img`, `arm_64bit=1`) *verify in 5.7*.
- Entry with MMU off, `x0` = DTB pointer. Read `CurrentEL`. If EL2 (QEMU
  `virtualization=on`, Pi firmware hand-off): `CNTHCTL_EL2`, `CNTVOFF_EL2 = 0`,
  `HCR_EL2.RW = 1`, drop to EL1h through `SPSR_EL2`/`ELR_EL2`/`eret` (the
  Linux `el2_setup` sequence). If already EL1, skip.
- Save the DTB pointer, zero `.bss`, set SP (16-byte aligned), point
  `VBAR_EL1` at a minimal vector table (sync/irq/fiq/serror at current EL)
  that prints `ESR_EL1`, `FAR_EL1`, `ELR_EL1` and halts. ≈ 120 lines that pay
  for themselves on day 1.
- NEON: `CPACR_EL1.FPEN = 0b11` — one write, replacing the x86 CR0/CR4/XCR0
  dance. Feature check for the banner and as a hard stop.

### 4.2 Machine description: a small DTB walker (≈ 250 lines)
Needed because the Pi's RAM size varies by variant and QEMU moves the initrd;
the DTB is already in `x0`. A flattened DTB is big-endian u32 tokens in the
structure block (`FDT_BEGIN_NODE=1`, `FDT_END_NODE=2`, `FDT_PROP=3`,
`FDT_NOP=4`, `FDT_END=9`) plus a strings block. Read exactly: `/memory/reg`
(root `#address-cells`/`#size-cells`), `/chosen/bootargs`,
`/chosen/linux,initrd-start|end`, `/psci/method` (`hvc`/`smc`),
`/cpus/cpu@N/reg` and `/status`. Everything else is ignored. QEMU virt's fixed
map (RAM `0x4000_0000`, PL011 `0x0900_0000`, GIC `0x0800_0000`) is only the
default board table.

### 4.3 Page tables — the huge-page decision, made once
4 KiB granule, 39-bit VA (3 levels), identity map, TTBR0 only. One L1 table
(4 KiB): entries that lie entirely in RAM → **1 GiB block**; the first GiB
(MMIO + RAM) → an L2 table of **2 MiB blocks** with per-region attributes.
MAIR: Normal WB `0xFF`, Device-nGnRE `0x44`, Normal-NC `0x44`. `TCR_EL1`:
TG0 = 4K, SH0 = IS, ORGN/IRGN = WB-WA, T0SZ = 25. `SCTLR_EL1`: M, C, I, SA.
Per core: same TTBR0/TCR/MAIR, own `CPACR`/`SCTLR`/SP; the usual
`dsb ish; tlbi vmalle1is; dsb ish; isb` before enabling.

- The whole 614 MiB model is covered by **≤ 308 TLB entries** (2 MiB blocks) or
  **one** (1 GiB block — when the payload sits at a 1 GiB-aligned physical
  address: `-device loader,file=…,addr=0x80000000` on a 2 GiB guest, or the
  Pi firmware's `initramfs <file> <addr>` directive). Measurement §7.1 decides
  whether the 1 GiB placement is worth keeping.
- The KV/activation arena comes from `sys_mmap_anon` = a bump allocator over
  RAM after the payload, mapped with the same blocks, so the arena is
  huge-page backed too. Today it is not on the m2 venue *(verified: kernel
  6.8, THP `enabled = [madvise]`, and the engine never calls `MADV_HUGEPAGE`)*.
- Upstream x86 does the equivalent: identity map of 0–4 GiB with 2 MiB pages,
  MMIO uncached (`02-baremetal-os/boot.asm`). Our block sizes are the AArch64
  equivalents — plus the 1 GiB option ARM64 has and x86-64 rarely uses.

### 4.4 Model delivery
The loader places `.asmbin` in RAM: QEMU `-initrd` (address in the DTB) or
`-device loader`; on the Pi the firmware `initramfs` directive or U-Boot
`booti <kernel> <initrd> <fdt>`. The kernel never copies the model. The five
file syscalls become virtual: `sys_openat_ro` returns a fake fd (path matched
against a `model=` bootarg as a sanity check), `sys_fstat` reports the payload
size, `sys_mmap_file` returns the payload base (VA = PA), `sys_close` and
`sys_munmap` on it are no-ops. The header validation (loader bounds checks,
Stage 1f) runs exactly as on Linux.

### 4.5 SMP without an interrupt controller
- The boot core runs the kernel; APs are off (QEMU's built-in PSCI; the Pi
  firmware parks them). `tp_init(n)`: PSCI `CPU_ON` (`0xC400_0003`: target
  MPIDR, entry PA, cookie) per AP through the conduit named by `/psci/method`
  (HVC, else SMC). AP stub (MMU off, EL1): SP, `CPACR`, page tables + MMU,
  `isb`, publish "online" (`stlr`), `sev`, enter the worker loop. Any non-boot
  core that reaches the entry directly parks in `wfe`.
- Blocking primitives replace the futex pair: sleep = today's `tp_waiters`
  protocol (recheck before sleeping), then `wfe` until the generation changes;
  wake = `dsb ish; sev`; worker exit = park or PSCI `CPU_OFF`. Events are an
  Inner-Shareable broadcast and need no GIC. **No IRQs, no timer interrupts,
  no GICv3-vs-GIC-400 difference between QEMU and the Pi** — the single most
  board-specific item leaves the MVP.
- Memory model: the Stage-1e rules apply unchanged (`ldar`/`stlr`/`dmb ish`
  pairing for the work descriptor and the per-worker done slots); the
  cold-boot determinism sweep (≥ 50 boots × every `-smp`) is the stress test.
  Weak memory in the pool and the barriers is the hazard `notes/03` ranks #1
  for this phase.

### 4.6 The seam in the source tree
- `syscalls.s` splits without moving a line: the 10 syscall wrappers occupy
  the first part, the 7 formatting helpers (`str_len … write_f64_2dp`) the
  rest. → `strutil.s` (shared) + `sys_linux.s` (10 wrappers) + `hal_bm.s` (the
  same 10 symbols with bare-metal bodies: write → UART, `mmap_anon`/`munmap`
  → bump allocator, the five file calls per §4.4, clock → generic counter,
  exit → PSCI `SYSTEM_OFF`). Linux link order kept, so the Linux `.text` bytes
  do not change.
- `read_stdin_line` moves from `main.s` to `sys_linux.s`; `hal_bm.s` supplies
  a UART-RX version (PL011 data register, echo). `main.s` then has zero
  platform inline code.
- `threads.s`: the 6 inline syscall sites collapse into 3 primitives —
  `tp_boot_workers`, `tp_sleep`, `tp_wake` — each with a Linux and a bare-metal
  body. The hybrid spin-then-sleep protocol, the Dekker fence and the
  partitioning stay single-source.
- `_start`: the bare-metal `kernel.s` builds the Linux initial stack (argc,
  `argv[]`, NULL, empty envp, `AT_NULL`) from `/chosen/bootargs` (whitespace
  split, double quotes honoured) and jumps to the **unmodified** `_start`, so
  every CLI flag (`-p -n -t --chat --think --temp --topp --seed --tokens
  --print-tokens`) behaves as on Linux. `--dump-logits` writes the buffer to
  RAM and prints its address; the QEMU monitor's `pmemsave` can fetch it, which
  makes "bare-metal logits == m2 oracle" a checkable gate (G-OS-2b).
- New files, all under `repo/aarch64/os/`: `boot.S`, `vectors.S`, `mmu.S`,
  `dtb.s`, `uart.s`, `timer.S`, `psci.S`, `kernel.s`, `hal_bm.s`,
  `tp_hal_bm.s`, `os_constants.s.inc`, `linker_os.ld`, plus Makefile targets
  `os`, `os-run`, `os-check`. Estimate 1,600–2,000 lines against upstream's
  ≈ 4,000 on x86 (no VGA/PS/2/PIT/APIC, no 16→32→64 trampoline, no second
  REPL).

## 5. Work plan

| step | what | done when | effort |
|---|---|---|---|
| 5.0 Prep | `brew install qemu` on m2 (opt-in); dump the QEMU virt and Pi 5 DTBs; **Linux huge-page A/B on m2** (§7.1) | DTBs in `golden/os/`; A/B number recorded | 2–3 d |
| 5.1 Boot | Image header, EL normalization, `.bss`, vectors, page tables, MMU on, `hello` on PL011 | `-kernel` prints PC/EL/DTB pointer on hvf and tcg | 3–4 d |
| 5.2 Runtime | DTB walker, board table, bump allocator, console write/readline, timer, PSCI conduit + `SYSTEM_OFF`, banner | banner shows RAM, cores, ISA features, payload range | 3–4 d |
| 5.3 Seam | split `syscalls.s`; move `read_stdin_line`; factor the pool primitives — **done 2026-12-01, all gates green (§11)** | Linux regression gates green (G-OS-5) | done |
| 5.4 Engine on metal | `hal_bm.s` + `tp_hal_bm.s` at t=1, batch mode | **first token-exact chain vs Stage 2** (`Hi`, `-n 9`) | 2–3 d |
| 5.5 SMP | PSCI `CPU_ON`, AP stub, `wfe`/`sev` pool, `-smp 1..8` sweep | identical chains for every `-smp` | 3–4 d |
| 5.6 Harness | `scripts/verify_os_a64.py`, modelled on `verify_os.py`: Stage-2 reference chains, batch parity on the 5-prompt suite (English, Russian UTF-8, arithmetic, `--think`), REPL + multi-turn `/clear` over a `-serial unix:` socket, SMP sweep, ≥ 50 cold boots, boot-time | all §6 gates green on m2/hvf; tcg run green | 3 d |
| 5.7 Pi 5 | Linux facts dump (ISA, `PAGE_SIZE`, DTB, UART); U-Boot `booti` path; EL2 hand-off; PSCI vs VideoCore spin-table; watchdog | the same harness green on the board | 4–7 d, hardware-dependent |
| 5.8 Measure + write | §7 measurements; `aarch64/BAREMETAL.md`; README, RELAY, PORT-PLAN; release 0.2 | numbers in `golden/os/`, docs updated | 3 d |

≈ 4–5 weeks of focused work. **MVP (QEMU, token-exact, SMP, harness) completes
at the end of 5.6, ≈ 3 weeks.** The Pi comes after QEMU so hardware never
blocks the boot loop; 5.7 starts with a one-day spike that can reorder D2–D7.

## 6. Gates (Stage 5 pass/fail)

| id | gate | criterion |
|---|---|---|
| G-OS-1 | boot | banner ≤ 1 s on hvf/kvm (x86 bar 74–94 ms; stretch ≤ 300 ms), measured |
| G-OS-2 | token-exact vs Stage 2 | 5-prompt suite + multi-turn `/clear` recall, 100 % identical token IDs — the repo's Phase1↔Phase2 bar |
| G-OS-2b | logits *(optional)* | bare-metal logits byte-identical to the m2 oracle at t=1/2/4 (`pmemsave`) |
| G-OS-3 | SMP determinism | bit-identical chains for `-smp 1..N` (8 on m2, 4 on the Pi) and across ≥ 50 cold boots per venue |
| G-OS-4 | harness | `verify_os_a64.py` green on hvf and on tcg (CI-able) |
| G-OS-5 | no Stage-2 regression | Linux build unchanged in behaviour: `verify_fast.sh`, kernel gates, one cooled m2 matrix per variant within noise of the release-0.1 table |

A G-OS-2/3 failure is a stop: it would mean the platform layer leaked into the
compute path — the one thing the seam design exists to prevent.

## 7. Measurements this stage adds

1. **Huge pages, measured instead of assumed.**
   - *Linux — measured 2026-12-01/02 (§7.1; `scripts/hp_ab_run.sh`,
     `scripts/hp_ab_build.sh`, `golden/hp_ab/`).* "No engine change" was
     wrong. Kernel 6.8 maps a tmpfs file with 2 MiB entries only when
     (a) its folios are huge — tmpfs `huge=always` **and** huge-page-sized,
     aligned writes (`dd bs=2M`; a `cp` leaves 4 KiB pages) — and (b) the VMA
     starts on a 2 MiB boundary (`thp_vma_suitable_order`; `do_set_pmd` in
     `mm/memory.c` creates the entry during fault-around, only if the first
     fault of a region lands in its first 64 KiB and the PMD is still empty).
     `MADV_HUGEPAGE` plays no part for the file mapping; the anonymous arena
     needs it (lazy 2 MiB pages on first touch). The default engine maps at a
     page-aligned address, so it never gets 2 MiB entries. The `THP=1`
     opt-in build (§11) reserves L + 2 MiB, re-maps the file with `MAP_FIXED`
     at the 2 MiB boundary, trims head and tail, then advises. `MADV_COLLAPSE`
     was tried and removed: it forces huge folios for *any* tmpfs file
     regardless of the mount option (`shmem_is_huge(force)` through
     `__thp_vma_allowable_orders`), which would have destroyed the control
     arm. `smaps` `KernelPageSize` stays `4 kB` under THP — the indicator is
     `ShmemPmdMapped`. Fixture: `dd bs=2M` into the 4 GB VM gave huge folios
     for only ≈ 76 % of the model (allocation failures under memory
     pressure), so the B arm had 466 of 613 MiB under 2 MiB entries; the A
     arm is a plain ext4 copy (`ShmemPmdMapped 0`). KV is 112 KiB/token, so
     at 4 K context the KV stream is ≈ 450 MiB per token — as large as the
     weights — which is where the arena's `MADV_HUGEPAGE` matters.
   - *Bare metal:* everything on 2 MiB/1 GiB blocks, no walks, no faults. Three
     A/Bs: bare metal vs Linux on the same Pi 5; within bare metal, model
     mapped with 4 KiB pages on purpose (isolates the TLB effect from the
     "no OS" effect); 1 GiB vs 2 MiB blocks.
   - *Expected size (to be replaced):* small on Linux. The model's page tables
     are only ≈ 1.2 MB and stay in L2/L3, so 4 KiB pages cost walk **latency
     and walker slots**, not bandwidth — and our kernel already prefetches
     deep. Upstream credits "another ~10 %" to 2 MiB pages (the table shows
     +10–14 %) but measured bare metal against Linux *inside KVM*, so that
     number includes everything the OS costs.
   - *Where the other platforms stand (verified 2026-12-01):* macOS has no
     user-space huge pages — Apple Silicon uses 16 KiB base pages
     (`hw.pagesize 16384`), and the Mach superpage flag (an x86-only define)
     returned a 16 KiB-aligned mapping on the M1, i.e. it is not implemented
     there. Moot for the port: the engine is Linux-only and the Apple G5
     numbers come from 4 KiB-page Linux guests. A regular ext4 file gets huge
     pages only on kernels/filesystems with large-folio read-only THP, which
     mainline is still settling (LWN 1066582) — hence tmpfs/hugetlbfs as the
     reliable Linux path.
2. **Footprint without an OS.** Bytes of RAM in use after load: kernel image +
   stacks + page tables + payload + arena (expected 614 MiB + arena + < 1 MiB),
   against engine RSS ≈ 1.06 GiB and `llama-bench` ≈ 1.67 GiB *on top of
   Linux*. This yields the "which model fits on a 2/4/8 GB board" table the
   project's rationale needs.
3. **Time-to-first-token.** Linux takes ≈ 9,700 minor faults to map the model
   on first use (154,600 pages; fault-around maps 16 per fault; 7,848 measured
   in a short run) — bare metal none. Measure first-token latency after boot.
4. **Pi 5 table** — tok/s at t=1..4 against the §3 prediction, and against the
   pinned `llama.cpp` build on the same board under Linux: the first
   small-board datapoint for G5.

### 7.1 Result — Linux, m2 VM (2026-12-02): +3.1 % / +4.9 % / +2.7 % at t=1/2/4

`scripts/hp_ab_run.sh`, run natively in the colima VM (kernel 6.8, 4 KiB
pages, THP `madvise`), `THP=1` engine, **same binary both arms**, A/B/A/B
with 120 s cooldowns, 3 warm-ups + 10 measured runs per cell, W1 chat 64
tokens. Confirmed by `smaps` 3 s into a decode before any timing was taken:
A = plain ext4 copy, `ShmemPmdMapped 0 kB`; B = tmpfs `huge=always`,
`ShmemPmdMapped 477,184 kB` = **466 of 613 MiB (76 %) of the model under
2 MiB entries**. The anonymous arena ran under THP in *both* arms
(`AnonHugePages` 70–100 MiB at 3 s), so this isolates the model mapping.

| t | A pass 1 (tok/s) | A pass 2 | B pass 1 | B pass 2 | pooled A → B | gain |
|---|---|---|---|---|---|---|
| 1 | 55.3 ± 0.9 | 54.5 ± 1.6 | 56.6 ± 0.5 | 56.8 ± 0.5 | 55.0 → 56.7 | **+3.1 %** |
| 2 | 80.5 ± 1.0 | 82.5 ± 2.0 | 85.1 ± 1.0 | 85.7 ± 1.6 | 81.4 → 85.4 | **+4.9 %** |
| 4 | 79.2 ± 1.9 | 78.3 ± 0.2 | 80.5 ± 1.2 | 80.7 ± 0.6 | 78.4 → 80.6 | **+2.7 %** |

(`scripts/g5_gain.py`; median ± IQR; pass agreement within 2.4 %, GEN_TOKENS
identical across arms.) Artifacts: `golden/hp_ab/hp_{never,always2}_pass{1,2}.csv`,
`golden/hp_ab/run.log`.

1. **Positive, consistent, modest.** With 76 % coverage the gain is +3–5 %;
   a linear extrapolation to full coverage would be ≈ +4 / +6 / +4 % — an
   extrapolation, not a measurement (a fresh VM with free memory should get
   full coverage; this one had 1.8 GiB of tmpfs fixtures pinned). Same order
   as upstream's "another ~10 %" from 2 MiB pages (bare metal vs Linux inside
   KVM, which bundles the whole OS cost), somewhat smaller.
2. **The prediction "small on Linux" holds, and the gain is not only at t=1.**
   The bandwidth-bound t ≥ 2 cells gain as much as the instruction-bound t=1
   cell: consistent with the mechanism being page-walk latency and walker
   slots (154,600 PTEs for 4 KiB pages; a 1,536-entry L2 TLB covers 6 MiB)
   rather than bandwidth.
3. **Indicative cross-reference — not a G5 re-measurement** (`llama.cpp` was
   not re-run, and this ran VM-native rather than in the container): against
   the G5 M2 `llama.cpp` rates (76.7 / 90.3 / 95.0 tok/s) the default ratio
   would read 0.717 / 0.901 / 0.825 (A) → 0.739 / 0.946 / 0.848 (B).
   G5 stays decided as recorded (release 0.1); the number belongs to this
   stage's question, not to that gate.
4. **What it means for D5.** It supports mapping RAM with 2 MiB/1 GiB blocks,
   and it caps the expectation: huge pages are worth a few percent on this
   core and do not close the port's gap to `llama.cpp` at t=1 (≈ 30 %). The
   bare-metal A/Bs in item 1 remain the real test.
5. **How to get it on Linux today:** `THP=1` build + the model on a tmpfs
   mounted `huge=always`, written with `dd bs=2M` (hugetlbfs would be the
   alternative); nothing else in the engine changes.

## 8. Risks

| risk | mitigation |
|---|---|
| Pi 5 boot-chain specifics: EL at hand-off, PSCI vs VideoCore spin-table for APs, watchdog, DTB memory node, image naming | QEMU first; a one-day hardware spike at the start of 5.7 *before* board code; U-Boot `booti` keeps the Linux boot protocol as the fallback |
| m2 memory: colima VM (4 GB) + QEMU (2 GB) on an 8 GB machine | `-m 2G`; `colima stop` on m2 during bare-metal sessions (user's call); the M4 (24 GB) when it is free |
| Cache/TLB attribute mistakes (MMIO mapped cacheable, wrong shareability) | device regions nGnRE + IS from day 1; the vector table prints ELR/FAR on any fault |
| `wfe`/`sev` wake behaviour without a GIC on real silicon | cold-boot sweep on the board; `yield` spin as the fallback if a core ever oversleeps |
| Weak-memory bug in the new pool primitives — silent, SMP-only | G-OS-3 (≥ 50 boots × every `-smp`) plus a stress mode with random generation counts; Stage-1e checklist |
| Linux regression from the seam refactor | G-OS-5; `.text` byte-identical for the syscalls split; cooled matrix for the pool factoring |
| 614 MB payload load on every QEMU boot slows the loop | `Hi -n 9` chains (~2 s on hvf); long suites run unattended |
| Boards without DotProd/FP16 (Odroid N2/M1S, Arduino Uno Q) | outside the MVP; the fallback kernel is its own item (D9) |

## 9. Decisions needed before 5.0

| # | decision | recommendation |
|---|---|---|
| D1 | Start Stage 5 before Stage 3? | **Yes.** It is the stage that matches the project's stated purpose, reuses the G2-proven core untouched, and needs no new silicon to start |
| D2 | First board | **Raspberry Pi 5** (DotProd+FP16, 2–16 GB, best-documented path); Odroid M1/C5 second |
| D3 | MVP console | **UART only**; framebuffer + USB keyboard deferred to 5b |
| D4 | Seam design | **Syscall ABI as the HAL** (zero `ifdef` in the core); upstream's 3-site `ifdef` only as a fallback |
| D5 | Page-table shape | **4 KiB granule, 39-bit VA, 1 GiB blocks for RAM**, 2 MiB where MMIO shares a GiB; 1 GiB-aligned payload as the measured option |
| D6 | Model delivery | **RAM payload from the loader**; no filesystem drivers |
| D7 | Interrupts | **None in MVP** (no GIC); revisit with a framebuffer/USB |
| D8 | Host changes (each opt-in) | `brew install qemu` on m2; two tmpfs mounts in the colima VM; `colima stop` on m2 during sessions |
| D9 | Fallback kernel for ARMv8.0 boards | separate item after 5.6, only if those boards matter |

## 10. Deliverables (release 0.2)

`repo/aarch64/os/*` + Makefile targets; `aarch64/BAREMETAL.md`;
`scripts/verify_os_a64.py`; `golden/os/` (DTBs, harness logs, boot-time,
footprint, huge-page A/B, Pi 5 matrices); README/RELAY/PORT-PLAN updates; tag
`v0.2`.

---

## 11. Step 5.3 executed — the seam holds on Linux (2026-12-01)

Run on repo branch **`exp/baremetal-seam`** (from `aarch64-port` @ `6db99c0`;
committed 2026-12-02 as `45a31cb`), gates by `scripts/seam_gates.sh` in the
`a64-perf` container on a scratch copy on m2 (nothing in m2's workspace tree
touched). Log: `golden/seam/seam_gates.log`.

**What changed (6 files, +353/−252):**

| file | change |
|---|---|
| `syscalls.s` → `sys_linux.s` | the 10 syscall wrappers — the only Linux-dependent code in the core — plus `read_stdin_line`, moved out of `main.s` |
| `strutil.s` (new) | the 7 formatting helpers; **no `svc`** — shared verbatim by Linux and bare-metal builds |
| `threads.s` | the 6 inline syscall sites → 4 HAL calls; spin-then-sleep protocol, Dekker fence and partitioning untouched; `tp_worker_entry` is now global (entered by the HAL's worker start) |
| `tp_hal_linux.s` (new) | `tp_hal_spawn(tid, stack_top)` = clone (child never returns, enters `tp_worker_entry` with SP = stack top), `tp_hal_sleep`, `tp_hal_wake`, `tp_hal_exit_worker` |
| `main.s` | −42 lines (`read_stdin_line`), one `.extern` — now free of inline syscalls |
| `Makefile.aarch64` | `SYS_OBJS`, `ASFLAGS` with `EXTRA_AFLAGS`, make variable `THP=1` → `--defsym THP=1` (opt-in `madvise(MADV_HUGEPAGE)` after both `mmap`s in `sys_linux.s`; default build unchanged) |

**Gates — all passed:**

| gate | result |
|---|---|
| `svc` sites per object | `sys_linux 11`, `tp_hal_linux 4`, **`threads 0`, `main 0`**, tokenizer/math/matmul/transformer 0 |
| `verify_fast.sh` | ALL CHECKS PASSED — kernel gates; default logits **byte-identical to the m2 oracle** at t=1/2/4; `--fast` banner exactly once; `--fast` chain identical across t |
| `--chat` REPL smoke (stdin path moved) | rc = 0, 4 prompts answered |
| GEN_TOKENS vs the canonical engine | identical for default and `--fast` at t=1/2/4 (64 tokens, W1) |
| byte-identity of the split | old `syscalls.o` `.text` 916 B == first 328 B of `sys_linux.o` + `strutil.o` 588 B; `.rodata` 32 B identical; `read_stdin_line` = 136 B |

Reading: the bet of §1 is now evidence, not design — the G2-proven core stays
byte-for-byte the same on Linux, and bare metal replaces exactly two objects
(`sys_linux.o` → `hal_bm.o`, `tp_hal_linux.o` → `tp_hal_bm.o`). G-OS-5 (no
Stage-2 regression) is satisfied for the seam itself; the cooled-matrix timing
check is still owed once the bare-metal objects exist.

Observation, not investigated: the new default binary is 67,576 B against the
canonical 61,080 B with identical code — link layout / symbol table, not
behaviour (every gate above is behavioural).

**`THP=1` opt-in path (finished 2026-12-02; default build byte-identical
throughout — `scripts/hp_ab_build.sh` re-proves it on every build).** Inside
`.ifdef THP` in the two `mmap` wrappers of `sys_linux.s` (19 `svc` sites in
the THP object against 11 in the default one): `sys_mmap_file` reserves
L + 2 MiB, re-maps the file with `MAP_PRIVATE|MAP_FIXED` at the 2 MiB
boundary inside the reservation (a trimmed file mapping would otherwise
start mid-file), `munmap`s head and tail, then `madvise(MADV_HUGEPAGE)`;
`sys_mmap_anon` does the same without the re-map (zero-filled memory can be
trimmed freely). Scratch registers x9–x11, as in `sys_clock_ns`; no caller
keeps them live (checked at all six call sites). Two bugs on the way, both
mine and both caught by the B2 gate of `scripts/hp_ab_run.sh` before any
number was taken: the first version returned `madvise`'s `0` instead of the
mapping (SIGSEGV on the first weight read), the second trimmed the model
mapping without re-mapping offset 0 (header check failed, `-3`). Build:
`make -f aarch64/Makefile.aarch64 BUILD=aarch64/build-thp THP=1 llm`.

**Status:** committed 2026-12-02 as `45a31cb` on `exp/baremetal-seam` (parent
`6db99c0` = `aarch64-port`); not merged. The canonical branch `aarch64-port`
is untouched. Gates log of the committed tree: `golden/seam/seam_gates.log`.
