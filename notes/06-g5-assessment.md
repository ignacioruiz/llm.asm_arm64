# G5 Assessment — Options to Close the Performance Gap (2026-11-30)

Status (release 0.1, 2026-12-01): **G5 FAIL (non-blocking)** against the
≥0.90 criterion, measured at true equal bytes (§12): the bit-exact default
kernel reaches 71–93 % of `llama.cpp` on Apple M2/M4 and Graviton 5 (V3), and
58–65 % on Cobalt-100 (N2). This memo re-derives the cause from the artifacts
and measurements, corrects earlier claims (§2C, §10, §12), and ranks the
options. Everything below is measured, not estimated. §1–§11 predate the
byte-accounting audit and quote ratios under the historical 1.2611 factor;
§12 is the final word on the numbers. §13 adds the paired x86 run (the
Q-table): the x86-64 original is 1.30× `llama.cpp` single-threaded under the
same protocol.

---

## 1. What the gap actually is

Required engine throughput for 0.90 (raw), and the multiple we are short:

| host | t=1 | t=2 | t=4 |
|---|---|---|---|
| m2 (NEON, VZ) | 69.0 (have 54.1, **×1.28**) | 81.3 (have 81.6, **×1.00 met**) | 85.5 (have 77.0, ×1.11) |
| Cobalt N2 (bare) | 24.4 (have 17.1, **×1.43**) | 44.2 (have 32.4, ×1.36) | 77.5 (have 58.3, ×1.33) |

Bandwidth view (bytes/token streamed, tensor-shape derived: ours 633 MB tied,
llama 799 MB untied; see `scripts/g5_collect.py` — an earlier draft used
808 MB for llama without a recorded derivation, corrected 2026-11-30):

| host | t | engine GB/s | llama GB/s | engine tok/s/core | llama tok/s/core |
|---|---|---|---|---|---|
| m2 | 1 | 34.3 | 61.2 | 54.1 | 76.7 |
| m2 | 4 | 48.8 | 75.9 | 19.2 | 23.8 |
| N2 | 1 | 10.8 | 21.6 | 17.1 | 27.1 |
| N2 | 4 | 36.9 | 68.7 | 14.6 | 21.5 |

Two facts follow: (a) llama streams **2× the bytes** per second on N2 at t=1
— we are far from the memory roofline; (b) our per-thread scaling is
comparable to llama's (1.4–3.4× vs 1.1–3.2×), so the thread pool is **not**
the problem. The deficit is inside the single-threaded kernel.

## 2. Measurements that changed the diagnosis

**(A) i8mm/SMMLA is NOT llama's advantage.** Rebuilt llama on the same box
without `+i8mm` (SDOT-only, the same instruction class we use):
27.2–28.3 / 50.2–51.8 / 88.0–90.0 tok/s vs 27.1 / 49.1 / 86.1 with i8mm.
SDOT-only is equal or faster. → *An SMMLA port would not close the gap.*

**(B) More ILP in the dot chains does NOT help.** A 4-block unrolled kernel
(4 independent chains; bit-exact; gates pass) measured 17.0/32.0/56.0 on N2
vs 17.1/32.4/58.3 for the 2-block kernel. Zero gain. Branch
`exp/matmul-4block` @ a0f23c3. → *The serial dot chain is not the limiter.*

**(C) The kernel is COMPUTE-bound, not memory-bound.** C intrinsics probe
over the real weights (`scripts/roofprobe.c`, Cobalt, caches dropped):

| weights | engine scheme (FP reduce every block) | llama scheme (fmla into 4-lane acc, 1 reduce/row) |
|---|---|---|
| lm-head, DRAM-cold | 16.1–16.8 GB/s | 18.0–18.8 GB/s (**+12%**) |
| gate_proj, L2-resident | 21.8 GB/s | 25.9 GB/s (**+19%**) |

On L2-resident weights we run at ~half the achievable rate: the per-block
`faddp×2 → mov → fadd` horizontal reduce is pure overhead llama avoids.

## 3. Corrections to earlier claims

- ~~"Gap is structural vs ggml's register-blocked tiling."~~ The winning
  llama kernel for decode (GEMV, `ggml_vec_dot_q8_0_q8_0`) is **not**
  register-blocked — it is a row-streaming loop like ours. The difference
  is the accumulation scheme (4-lane vector acc, reduce once per row).
- ~~"Higher DRAM latency on N2 punishes our serial chain."~~ Partly, but
  (B) shows more chain-level ILP doesn't recover it; (C) shows the cost is
  the reduce, which is latency-tolerant but throughput-consuming.

## 4. The hard constraint: G2 vs G5 are in tension

The llama accumulation scheme (and any 4-lane accumulator) changes the
**floating-point summation tree**, so it is **not bit-exact** with the x86
engine. *Verified empirically* (NumPy emulation on q_proj, 2048 rows):
**1756/2048 output values differ** (86%), max 1.9e-6 ≈ 1 ulp — enough to
flip greedy token chains (the G2 analysis showed flips at ≤0.27-logit
margins). G2 (cross-arch token exactness) and a faster kernel conflict:

| scheme | bit-exact w/ x86? | kernel gain (measured) |
|---|---|---|
| ours (ordered per-block scalar adds) | **yes** | baseline |
| llama-style 4-lane acc | no | +12–19% per kernel |
| int32-accumulate, 1 convert/row | no (and mathematically wrong: per-block scales are non-uniform) | n/a |

Even the llama scheme's +12–19% at the kernel level translates to roughly
+10–17% end-to-end (matmuls are 96% of decode) → N2 ratio ~0.68–0.73,
m2 t1 ~0.77. **Still short of 0.90.** No single bit-exact kernel change we
have found closes the gap; no single non-exact change does either.

## 5. Options, ranked

### Option A — Re-scope the gate honestly (recommended; zero engineering)
G5's "≥90% of llama.cpp" was set before measuring. The port's purpose is a
*bit-exact, zero-libc, pure-asm* reimplementation; llama.cpp is a
*numerically different* C++ engine. Propose: **G5 = "≥90% of llama.cpp's
bandwidth-normalized throughput at t≥2, and ≥60% raw at t=1"**, or report
G5 as an informational table with the gate removed. Current numbers already
satisfy the t≥2 normalized criterion on m2 (1.10/1.01) *under the 1.2611
normalization factor assumed at the time — later invalidated by direct
measurement in §12 (both engines stream 633.2 MB/token; true factor = 1.0)*.
- Cost: none. Risk: none. Honest: yes — the numbers are what they are.

### Option B — Two kernels: `--fast` (llama-style acc) + default (bit-exact)
Keep the bit-exact kernel as default (G2 intact), add an opt-in flag for the
4-lane-accumulator kernel. Measured ceiling **+10–17% end-to-end**; N2 ratio
→ ~0.68–0.73. Does **not** pass G5 anywhere except possibly m2 t=2.
- Cost: ~1 day (kernel + flag + gates + matrices). Risk: low.
- Value: real speedup for users who don't need x86 bit-exactness.

### Option C — Thread the lm-head differently / fuse across layers
lm_head is 24% of decode on N2 and is a single 151936×1024 matmul. It already
parallelizes by rows; no structural win visible. **Not recommended** — the
profile shows no phase with exploitable idle (attention 2.7%, sampler 0.1%).

### Option D — Close the *remaining* gap with a different algorithm
What would actually reach 0.90 on N2 needs ×1.33–1.43. The measured llama
kernel advantage is only ~1.12–1.19×. The rest of llama's lead comes from
**not reading the extra 175 MB/token** (its GGUF is untied — but that *hurts*
llama, so this isn't it) and from framework-level effects we have not
isolated (memory prefetch tuning, page-cache warmth, thread wake latency).
Honest status: **unknown, and not reachable by kernel work alone.**
- Cost: open-ended investigation. Risk: may not converge.

### Option E — Accept FAIL, document, move on
The gap is measured, characterized, and bounded. Correctness (G2) is proven
on three architectures. G5 is a performance aspiration, not a correctness
gate. Commit the memo, update PORT-PLAN, proceed to Stage 3.

## 6. Recommendation

**A + B, in that order.** A is the honest fix for the gate's definition
(it was unachievable by construction for a bit-exact port). B is worth a
day because the +10–17% is real and opt-in. Do **not** pursue C or D without
a specific hypothesis. Record E as the outcome if A is declined.

## 7. Artifacts
- `scripts/roofprobe.c` — C roofline/scheme probe (modes: engine vs llama)
- `golden/cobalt/llama_bench_sdot_r{1,2}.csv` — llama without i8mm
- repo branch `exp/matmul-4block` @ a0f23c3 — negative-result kernel
- this memo: `notes/06-g5-assessment.md`

## 8. Decision record (2026-11-30) and the open Cobalt question

**Decided by the user:** A + B, with D kept as a wildcard. C and E declined.

**A — gate re-scoped** (protocol §9, PORT-PLAN G5 row). Evaluated on the
default (bit-exact) engine, pass-2 medians, bandwidth factor 1.2611:

| venue | raw t1 (≥0.60) | bw-norm t2 (≥0.90) | bw-norm t4 (≥0.90) | verdict |
|---|---|---|---|---|
| m2 (M2, colima VZ) — the protocol's venue E-A | 0.70 ✓ | **1.14** ✓ | **1.02** ✓ | **PASS** |
| Cobalt-100 (Neoverse-N2, bare metal) — extension | 0.62 ✓ | **0.82** ✗ | **0.85** ✗ | **FAIL** |

Robustness: the verdict is the same for pass 1 alone (m2 0.90/1.14/1.02;
Cobalt 0.84/0.86) and under either normalization factor ever used at the time
(1.2507 file-size based, 1.2611 shape based). **Update 2026-12-01 (§12):**
direct memory-access measurement disproved both factors — both engines stream
633.2 MB/token (`--bw 1.0`), under which every host fails ≥0.90 at `t∈{2,4}`.
The §8 table below is preserved as recorded under 1.2611; see §12 for the
corrected table and decision.

**Why N2 differs from M2 (measured, not explained):** the same kernel loses
more per thread on N2 (raw t1 0.62 vs 0.70; engine streams 10.8 GB/s vs
llama's 21.6 on N2, but 34.3 vs 61.2 on M2 — half vs 56 %). Removing the
per-block reduce is worth more on N2 (+12–19 % kernel-level, §2C) than on
m2 (+8–11 % end-to-end probes). The microarchitectural cause is not
established; what is established is that no bit-exact kernel variant we
tested (1-row, 4-row ×2, 2-block) moves it (§2).

**The open decision — how to treat Cobalt under the re-scoped gate** *(historical,
2026-11-30 — superseded by §12.3: under equal bytes every host fails the ≥0.90
criterion and the user recorded G5 = FAIL, non-blocking)*:

| option | what it means | assessment |
|---|---|---|
| **A1. Mixed verdict** | G5 = PASS on the protocol's venue (m2); bare-metal N2 recorded as FAIL on criterion (i) and kept visible in every table | **Recommended.** The venue was fixed by the protocol before any measurement. One honest metric correction is defensible; the bare-metal shortfall stays on the record instead of being defined away. |
| A2. Lower the t≥2 floor to 0.80 | Cobalt would pass (0.82/0.85) | Not recommended. A second post-hoc loosening, fitted to the data; after that the gate no longer constrains anything. |
| A3. Keep G5 = FAIL overall | strictest reading: any venue failing fails the gate | Defensible, but then G5 must be declared non-blocking (it gates no correctness property) or Stage 3 never starts. |
| A4. Evaluate the perf gate with `--fast` | perf gate on the fast kernel, G2 on the default kernel | **Measured (§9–10): m2 PASS (0.96/1.13/1.02); M4 PASS but `--fast` is a no-op there; N2 at the threshold — t2 0.924 [0.901, 0.951] on the paired 3-pass design (98 %), 0.917 [0.890, 0.951] pooled over all 5 passes (82 %).** Possible on every venue, but on bare metal the margin (~2–3 %) is smaller than the host's boot-to-boot variance, and it certifies a non-bit-exact mode. Defensible; not robust; and the M4 result removes most of its motivation. |
| D (wildcard) | algorithmic change that is bit-exact AND closes ×1.2 on N2 | The only route to a clean bare-metal PASS. No hypothesis yet; open-ended. |

**B — `--fast` kernel** (opt-in, llama-style 4-lane accumulator): see §9.

**E (status if nothing further is done):** correctness is proven on three
architectures; performance is 15–21 % short of bandwidth-normalized parity
on bare metal (15–18 % at t ≥ 2) and at/above parity on m2 at t ≥ 2; the
residual is characterized and bounded, not mysterious.

## 9. Option B result — `--fast` (measured 2026-11-30, repo `9b406ed`)

Implementation: `matmul_q8_0_range_fast` (same ABI), selected by a single
`cbnz` on `g_fast` at the top of `matmul_q8_0_range` (tail call), set by
`--fast` via `matmul_set_fast(1)` after `tp_init`. One stderr banner per run.
Default path byte-identical to the logits oracle at t=1/2/4; gates green
(`scripts/verify_fast.sh`).

m2, cooled and **interleaved** with a same-session default control
(`scripts/g5_matrix.sh dflt fast:--fast`, 180 s cooldown before every matrix):

| t | default (p1/p2 med) | `--fast` (p1/p2 med) | pooled gain | bw-norm ratio default → `--fast` |
|---|---|---|---|---|
| 1 | 54.7 / 53.9 | 59.4 / 58.6 | **+7.8 %** | 0.89 → **0.96** |
| 2 | 80.8 / 80.3 | 82.1 / 81.0 | +1.7 % | 1.12 → 1.13 |
| 4 | 77.0 / 77.1 | 77.7 / 77.0 | +0.5 % | 1.02 → 1.02 |

**What this says about the §5 estimate.** §5 predicted "+10–17 % end-to-end"
from the kernel-level probe. That was wrong for m2 at t ≥ 2: the M2 is
bandwidth-bound there (~49–51 GB/s), so removing compute changes nothing.
The gain is real but lives only in the compute-bound regime — t=1 on m2,
where raw ratio rises 0.70 → 0.76. The default control reproduced the
Nov-29 record (0.70/0.89/0.81), so the comparison is sound. An earlier
uncooled probe claiming +8–11 % at t=2 was a thermal artifact.

Tokens: the 64-token W1 chain is identical for both kernels at every t;
divergence is prompt-dependent (chat-long / raw-life diverge at token 9–10),
as expected for a different summation tree.

**Bare-metal N2: measured 2026-11-30 (second Cobalt session).** Same protocol,
fully same-session (`scripts/g5_host_session.sh`: interleaved default/`--fast`
× 2 passes, then llama-bench re-measured after cooldown — the VM had been
deallocated and came back on different silicon or under different neighbour
load; see below). Guards OK; the 64-token W1 chain is identical for both
kernels at every t.

| Cobalt-100 N2, same session | t=1 | t=2 | t=4 |
|---|---|---|---|
| default (pooled med) | 15.5 | 29.2 | 52.8 |
| `--fast` (pooled med) | 18.3 | 34.8 | 60.8 |
| gain | **+17.6 %** | **+19.2 %** | **+15.3 %** |

As predicted from the kernel probe (+12–19 %): the gain shows at every t on
N2 because the engine is compute-bound at every t there. Ratios (pass-2
medians vs the session's llama-bench):

| Cobalt N2 | raw t1 (≥0.60) | bw-norm t2 (≥0.90) | bw-norm t4 (≥0.90) | criterion |
|---|---|---|---|---|
| default | 0.59 ✗ | 0.78 ✗ | 0.82 ✗ | FAIL |
| `--fast` | 0.69 ✓ | **0.92** ✓ | **0.93** ✓ | **PASS (marginal)** |

**Margin analysis** (every engine pass × both llama-bench runs of the
session): `--fast` bw-norm t2 ∈ **[0.899, 0.929]**, t4 ∈ [0.912, 0.953];
5 of 6 combinations pass, one misses at t2 by 0.001. Raw t1 0.67–0.70. So on
bare metal `--fast` sits *on* the 0.90 line at t=2 — not a robust pass.
Default: t2 ∈ [0.751, 0.783], t4 ∈ [0.804, 0.821], raw t1 0.57–0.60 — fails
every combination, including (ii) today (it passed (ii) last session at 0.62).

**Bootstrap (scripts/g5_stats.py; engine runs resampled over all passes,
llama drawn from its runs ± sd/√7; 10 000 resamples):**

| criterion holds in … of resamples | default | `--fast` |
|---|---|---|
| m2 | 100 % → PASS | 100 % → PASS |
| Cobalt session 1 | 0 % → FAIL | **78.8 % → INCONCLUSIVE** (t2: 0.914, 95 % CI [0.882, 0.947]; t4 and raw t1: 100 %) |

**The 3-pass re-run (`cobalt2`, same boot as session 1, same protocol plus
llama paired inside every pass; 10 runs/cell; guards OK, tokens identical
across all passes).** `--fast` gain over default, pooled: **+19.4 % / +20.4 %
/ +16.4 %** at t=1/2/4.

| `--fast`, N2 | session 1 (2 passes, llama at end) | `cobalt2` (3 paired passes) | all 5 passes × all 5 llama runs |
|---|---|---|---|
| bw-norm t2 | 0.914 [0.882, 0.947] | **0.924 [0.901, 0.951]** | 0.917 [0.890, 0.951] |
| bw-norm t4 | 0.937 [0.915, 0.963] | 0.948 [0.913, 1.051] | 0.946 [0.915, 1.040] |
| raw t1 | 0.686 [0.664, 0.709] | 0.691 [0.674, 0.715] | 0.690 [0.672, 0.712] |
| criterion holds in | 78.8 % → INCONCLUSIVE | **98.0 % → PASS** | 82.2 % → INCONCLUSIVE |

Default kernel, same three analyses: 0 % in all of them (norm t2 0.77, t4
0.82; raw t1 0.58) → **FAIL**, robustly, on criterion (i) and (ii).

What the extra data settled. The point estimate at t=2 is stable at 0.91–0.92
in every analysis; more passes narrowed the CI (half-width 0.033 → 0.025) but
its lower edge keeps landing at 0.89–0.90. Within one boot, `--fast` on N2
passes t=2 by ~2–3 % with roughly 95 % confidence (the paired 3-pass design
scores 98 %; pooling the earlier, less well-paired session scores 82 % — the
difference is llama's run-to-run spread, 46.2–48.6 tok/s across five runs).
More passes will not change that picture: the true value sits about one
CI-half-width above the line. Across boots it is a coin flip (below).

**Host variance (affects how much weight a cloud verdict deserves).** The
default engine came back 8–10 % slower than in the first Cobalt session
(t1 17.1 → 15.5, t2 32.4 → 29.2, t4 58.3 → 52.8) while llama was unchanged at
t1 (27.08 both) and 4–6 % lower at t4 (86.1 → 81.0–82.8). Same VM disk, same
binaries, same model sha256. Cloud bare-metal numbers are reproducible to
roughly ±10 % per boot; any PASS/FAIL within that band of a threshold is
fragile, in either direction. The dedicated M2 does not show this.

Implication for the Cobalt decision (§8): A4 ("evaluate the perf gate with
`--fast`") is *possible* — within a boot it clears t=2 by ~2–3 % at ~95 %
confidence — but the margin is smaller than the host's own boot-to-boot
variance, and it certifies a non-bit-exact mode. A1 (mixed verdict on the
default engine) remains the recommendation; report `--fast` as an
informational row ("at the threshold on bare N2"), not as the basis of the
gate. The M4 result (§10) removes most of A4's motivation: on the newest
Apple core the default kernel is already at parity and `--fast` buys nothing.

## 10. Fourth host: Apple M4 (Mac mini, Mac16,10) — measured 2026-11-30

Same venue as m2 (colima VZ, 6 vCPU / 4 GB; `infra/Dockerfile.a64-perf`
image; llama.cpp f6d944f6 with the m2 flags), same protocol
(`scripts/g5_host_session.sh`: 2 paired passes, 10 runs/cell, llama-bench
paired per pass). Pre-checks: `verify_fast.sh` ALL PASSED — the default
kernel's logits on the M4 are byte-identical to the m2 oracle at t=1/2/4
(G2 identity now spans x86/AVX2, M2, N2, M4). W1 64-token chain identical for
both kernels. Setup took 14 min end to end on a fresh machine.

| M4, 2 passes (pooled) | t=1 | t=2 | t=4 |
|---|---|---|---|
| default engine (p1 / p2 med) | 70.7 / 70.1 | 95.4 / 95.5 | 91.6 / 91.7 |
| `--fast` engine | 71.6 / 71.2 | 95.7 / 95.9 | 90.5 / 90.5 |
| `--fast` gain | **+1.6 %** | +0.2 % | −1.2 % |
| llama.cpp (p1 / p2) | 90.6 / 90.8 | 102.4 / 102.5 | 104.2 / 104.3 |
| default: raw [95 % CI] | 0.774 [0.768, 0.778] | 0.932 [0.928, 0.936] | 0.879 [0.878, 0.880] |
| default: bw-norm [95 % CI] | **0.976** [0.969, 0.982] | **1.176** [1.171, 1.181] | **1.108** [1.107, 1.110] |
| `--fast`: bw-norm | 0.991 [0.985, 0.997] | 1.178 [1.176, 1.183] | 1.095 [1.093, 1.096] |

Criterion holds in 100 % of bootstrap resamples for **both** kernels → PASS.
The retired stricter criterion (bw-norm ≥ 0.90 at *every* t) also holds for
the default kernel on the M4 (0.976 / 1.176 / 1.108).

**The finding.** Same default kernel, same container recipe, three ARM hosts:

| host | engine t1 | llama t1 | single-thread ratio (bw-norm) | `--fast` gain at t=1 |
|---|---|---|---|---|
| Cobalt N2 | 15.6 | 27.1 | 0.73 | +17.6 % |
| M2 | 54.7 | 76.7 | 0.90 | +7.8 % |
| **M4** | **70.7** | **90.6** | **0.98** | **+1.6 %** |

M2 → M4: our engine gained **+30 %** single-threaded, llama.cpp +18 %. The
per-block horizontal reduce — the one thing `--fast` removes — costs
12–19 % of the kernel on N2, ~8 % on M2, and ≈0 on the M4 core, which hides
it behind the loads and SDOTs. Three consequences:

1. **The G2/G5 tension (§4) is a property of the host, not of the
   algorithm.** On the newest Apple core there is nothing for a non-bit-exact
   kernel to buy: `--fast` is a no-op within noise at t=1 and slightly
   negative at t=4.
2. **The bit-exact default is at bandwidth parity single-threaded on the
   M4** (0.976) and 11–18 % above it at t≥2. The "single-thread gap" that
   motivated the re-scope (0.88 on M2) is 2 % on the M4.
3. **Against SME-style rewrites for a base M4** (parking lot, RELAY §9): the
   kernel is no longer compute-limited there — both engines saturate beyond
   two threads (llama 90.6 → 102.4 → 104.2; ours 70.7 → 95.4 → 91.6 tok/s,
   i.e. per-thread throughput *falls* with more threads: a shared resource —
   LPDDR bandwidth or the 4 P-cores the VM shares — is exhausted, and ours is
   already above normalized parity). What remains is 2 % at t=1, which cannot
   justify a non-bit-exact kernel. The M4's SME2 might matter for Pro/Max
   (2.3–4.5× the bandwidth per core → compute-bound again) — untested.

Prediction check: I predicted an M2-like pattern with higher absolute numbers.
Absolute numbers: right (+30 %). Pattern: wrong in the interesting direction —
the single-thread ratio improved substantially rather than staying at ~0.90.
Caveat: the base M4 (120 GB/s) is the only M4 tested; the compute-bound
regime needs a Pro/Max (273–546 GB/s) to show up.

Artifacts: `golden/m4/` (m4_{dflt,fast}_pass{1,2}.csv, m4_llama_pass{1,2}.csv,
m4_session.log). Reproduce: `python3 scripts/g5_stats.py golden/m4 m4`.

## 11. Fifth host: AWS Graviton 5 (Neoverse-V3) — measured 2026-11-30/12-01

**Host.** AWS EC2 Graviton 5 instance, 4 vCPU / 8 GiB, Neoverse-V3 r0p1, L1d
64 KiB, L2 2 MiB per core, L3 48 MiB (`golden/graviton/lscpu.txt`); Ubuntu
26.04.1, gcc 15.2.0; ISA asimddp, asimdhp, i8mm, bf16, sve, sve2, svei8mm,
svebf16. It is a **Nitro VM** (`systemd-detect-virt` = `amazon`; `lscpu`
prints no hypervisor line — that is not evidence of bare metal); the instance
type is not exposed by the metadata service, and no cpufreq interface is
exported. Venue: native Linux, no container. llama.cpp f6d944f6 built on the
host with the same flags as on Cobalt (`-march=armv8.2-a+dotprod+fp16+i8mm`,
GGML_NATIVE OFF, METAL/OPENMP OFF); CMake's feature tests report `HAVE_DOTPROD`
success and `HAVE_SVE` failed, so the pairing build contains no SVE code (the
SVE build is in "Follow-ups" below).

**Provisioning.** New `scripts/host_up_linux.sh` (idempotent; RELAY §6) on the
pushed tree: apt build tools, a venv, HF download → `export_weights.py` on the
host (asmbin sha256 `14dc92c18dfd4182…` = the m2 golden — the exporter is
deterministic across Python/torch versions), llama.cpp at the pin, GGUF,
engine + gates, `verify_fast.sh`, boot-time quiescence wait. Pre-checks passed:
kernel gates and `verify_fast.sh` ALL CHECKS PASSED — the default kernel's
logits are byte-identical to the m2 oracle at t=1/2/4. **G2 identity now spans
x86 AVX2, M2, N2, M4 and V3.**

*GGUF provenance.* The on-host `convert_hf_to_gguf.py` + `llama-quantize`
(gguf-py 0.19.0, transformers 5.24.1) produced 804,753,344 bytes with sha256
`54a352712052cd02…` instead of the canonical 804,753,248 / `563db96e8c701013…`.
New `scripts/gguf_diff.py` shows why (`golden/graviton/graviton_gguf_diff.txt`):
3 extra KV fields (`general.sampling.temp` 0.6, `top_k` 20, `top_p` 0.95, from
`generation_config.json`), header +96 bytes, all 311 tensors shifted by 96
bytes, tensor bytes identical (798,801,920 = Q8_0 798,539,776 + F32 262,144).
Functionally equivalent; the session still used the canonical file copied from
m2 so that every host reads the same bytes. The script now keeps a foreign
conversion as `*.vmconvert` and stops with instructions.

**Host characterisation** (`scripts/roofprobe_run.sh`, new;
`golden/graviton/graviton_roofprobe*.txt`; full text, including the clean
re-run, under "Follow-ups"):

| probe on the V3 | value | N2 for comparison |
|---|---|---|
| read bandwidth, 1 thread (dependent-chain sweep → a lower bound) | 32.2–32.6 GB/s | not measured |
| read bandwidth, 4 threads | 124–136 GB/s | not measured |
| scheme probe mode 1 (loads + SDOT only), warm | 51.4 GB/s (24.1 on its first, still-cold iteration) | 42.8 GB/s |
| lm_head, DRAM-cold: engine scheme / llama scheme | 30.5–32.5 / 32.3–34.2 GB/s → llama +4–9 % | +10–13 % |
| gate_proj L0, cache-resident | 36.8–37.1 / 41.9–42.2 GB/s → llama +13–15 % | +23 % |

**Protocol.** `scripts/g5_host_session.sh`: 3 paired passes, 10 runs/cell,
llama-bench paired inside every pass, 180 s cooldown before every matrix;
session 00:40–01:30 UTC, started 33 min after boot; model and GGUF sha256
checked by the script. Guards: the W1 64-token chain is identical for both
kernels at every t in all 6 matrices.

| Graviton 5 V3, 3 passes | t=1 | t=2 | t=4 |
|---|---|---|---|
| default engine (p1 / p2 / p3 med) | 39.06 / 37.89 / 38.94 | 71.67 / 65.09 / 70.76 | 119.63 / 115.21 / 116.59 |
| `--fast` engine | 45.54 / 45.15 / 45.13 | 79.65 / 79.55 / 79.80 | 135.17 / 136.17 / 137.93 |
| `--fast` gain (p1 / p2 / p3) | +16.6 / +19.2 / +15.9 % | +11.1 / +22.5 / +12.8 % | +13.0 / +18.2 / +18.3 % |
| llama.cpp | 52.27 / 53.03 / 52.51 | 86.33 / 94.63 / 93.38 | 149.93 / 148.84 / 147.52 |
| default: raw [95 % CI] | 0.737 [0.728, 0.746] | 0.774 [0.742, 0.824] | 0.796 [0.775, 0.809] |
| default: bw-norm [95 % CI] | **0.930** [0.918, 0.940] | **0.976** [0.935, 1.038] | **1.004** [0.977, 1.020] |
| `--fast`: raw [95 % CI] | 0.862 [0.851, 0.870] | 0.871 [0.838, 0.925] | 0.919 [0.907, 0.932] |
| `--fast`: bw-norm [95 % CI] | 1.087 [1.073, 1.098] | 1.098 [1.057, 1.167] | 1.159 [1.144, 1.175] |

Paired per pass, default kernel, bw-norm t1 / t2 / t4: pass 1 **0.942 / 1.047 /
1.006**, pass 2 0.901 / 0.867 / 0.976, pass 3 **0.935 / 0.956 / 0.997**.

Criterion holds in **100 %** of bootstrap resamples for both kernels → **PASS**.
For the default kernel the retired stricter criterion (bw-norm ≥ 0.90 at every
t, t=1 included) holds as well (0.930, lower CI edge 0.918).

**The finding.** The prediction in RELAY §8.4 was "Cobalt-like: `--fast`
+12–19 %". The gain was predicted right (+12–19 % in the clean passes, as on
N2); the default kernel was not Cobalt-like — it passes, with margin. Same
default kernel, same session protocol, four ARM hosts:

| host | engine t1 | llama t1 | single-thread ratio (bw-norm) | `--fast` gain at t=1 |
|---|---|---|---|---|
| Cobalt N2 (session 1) | 15.5 | 27.1 | 0.73 | +17.6 % |
| M2 | 54.7 | 76.7 | 0.90 | +7.8 % |
| M4 | 70.7 | 90.6 | 0.98 | +1.6 % |
| **Graviton 5 V3** | **38.9** | **52.6** | **0.93** | **+15.9 %** |

Two things separate cleanly on the V3:

1. **What `--fast` removes (the per-block reduce) costs as much on the V3 as
   on the N2** (+12–19 % end-to-end; probe +4–15 %) — and yet the default kernel
   is 26 % better off in ratio terms (raw t=1 0.737 vs 0.58). N2 → V3,
   single-threaded: default engine ×2.51 (15.5 → 38.9 tok/s), `--fast` ×2.47
   (18.3 → 45.2), llama ×1.94 (27.1 → 52.6). Our kernel gains far more from
   the V3 core than llama's does.
2. **The engine is compute-bound at every t on the V3, as on N2** (t4/t1:
   engine 3.0×, llama 2.8×; at t=4 llama streams ≈118 GB/s of the ≈124–136 the
   4-thread probe reaches, the default engine 74 GB/s). What differs is how
   far the compute-bound kernel is from llama: 26 % at t=1 on V3, 42 % on N2.

**Kernel-cost account** (from the source, `repo/aarch64/matmul.s`,
`matmul_q8_0_range` block `blk_v2`): one iteration covers 2 blocks (64 K) and
issues ≈24 ASIMD ops — 4 SDOT, 2 SCVTF, 2 FCVT, 4 FMUL, 2 DUP, 4 FADDP, 2 FADD,
2 INS, 2 MOVI. llama's scheme (a 4-lane FP accumulator per row, one reduce at
row end) needs ≈16 for the same 2 blocks. The +8 are the per-block horizontal
reduce (DUP, 2× FADDP, FADD, INS per block) and the per-block rescale that
bit-exactness forces (x86 folds every block into the scalar row sum, in
order). Consequences, all measured or derivable:
- bit-exact scheduling that keeps the summation tree (e.g. pairing the two
  blocks' reduces with one `faddp v8, v8, v9`) removes at most 2 of the 24 ops
  per iteration: a ceiling of ~8 % of the kernel's issue slots, against a 26 %
  single-thread gap on V3 and 42 % on N2. That is why the bit-exact kernel
  variants plateaued (§2) and why `--fast` is the only thing that reached
  parity on N2 (§9).
- **The C probe is not a model of either engine.** Its mode 2 is a lighter
  engine scheme (x-scale fixed at 1.0 → no fp16→fp32 convert, no scale×scale
  product), so its absolute rate is optimistic for the engine kernel: on N2 it
  reports 16.5–22 GB/s where the engine streams 9.8; on V3 30.5–32.5 vs 24.6.
  And under the old 798.5 MB/token accounting, llama.cpp's real kernel appeared
  to outrun the probe's llama-scheme loop (V3: 42.0 GB/s at t=1 vs 32–34 for
  mode 3, and vs 32 for the bandwidth probe). With the corrected 633.2 MB/token
  accounting (§12), llama.cpp streams **33.3 GB/s** at t=1 on V3 — matching the
  32.8–33.2 GB/s bandwidth probe and mode 3 directly. Still use `roofprobe` for
  the mode 2 vs mode 3 *difference* on a host, not as a model of our engine's
  absolute rate.
- Per-core stream rates at t=1 (633.2 MB/token for **both** engines, §12;
  historical 798.5 MB/token figure for llama in brackets): V3 engine 24.6 GB/s,
  llama 33.3 GB/s [42.0]; N2 engine 9.8, llama 17.2 [21.6].

**Per-pass transparency.** Pass 2 of the default kernel carries a transient:
its W1-t2 cell is bimodal (925–938 ms ×5, 1033–1112 ms ×5) and t=1 is ~3 %
slower across the cell; the `--fast` matrix that followed 3 minutes later was
normal. Separately, llama's t=2 moves between passes — 86.3 tok/s in pass 1 vs
93.4–94.6 in passes 2–3, with only ±0.4–0.9 *within* each pass — so the paired
t=2 ratio of the default kernel reads 1.047 / 0.867 / 0.956 although the
engine's own t=2 medians of passes 1 and 3 agree to within 1.3 %. That is
llama.cpp's 2-thread run on this host, not our kernel. The boot's journal
(persisted across the stop/start) shows nothing else over the session window
besides `sysstat-collect` every 10 min, the SSM agent's credential retries and
the two ssh pollers (mine and a runner's; an ssh round trip from the Mac is
0.68 s, network-bound, and the login runs no motd scripts there —
`pam_motd noupdate`): the pass-2 cause is unidentified, and the host is
multi-tenant. Pass 2 alone would fail (i) at t=2 (0.867).

**Margins.** bw-norm t=2 is 0.976 (+8.4 % over the 0.90 floor), t=4 1.004
(+11.6 %), raw t=1 0.737 (+23 % over 0.60). Against llama's higher t=2 state
(passes 2–3) the t=2 margin is +6–8 % (0.956–0.968). It lies inside the ±10 %
boot-to-boot band measured on Cobalt (§9) — and the cross-boot control below
(§11.1) confirmed it: the next boot reads 0.913 paired against llama's faster
t=2 run.

**Implication for the §8 decision (under the historical 1.2611 factor; superseded
by §12).** Under the re-scoped 1.2611 criterion the bit-exact default passes on
three of four hosts (M2, M4, Graviton 5) and fails only on Cobalt-100 (N2),
robustly in both directions (0 % there, 100 % here). Cloud ARM splits by core
generation, not by venue: the newest server core (V3) passes with margin and
`--fast` adds a further 12–19 % on top of parity; N2-class cores need the
non-bit-exact kernel (at the threshold) or the wildcard. **However, §12 shows
that the 1.2611 factor double-counted `token_embd.weight`: under the true
equal-bytes ratio (`--bw 1.0`), the default kernel fails ≥0.90 at `t∈{2,4}` on
all four hosts.** See §12 for the corrected numbers and the updated gate choice.

Artifacts: `golden/graviton/` (graviton_{dflt,fast}_pass{1,2,3}.csv,
graviton_llama_pass{1,2,3}.csv, graviton_session.log, lscpu.txt, probes).
Reproduce — session: `python3 scripts/g5_stats.py golden/graviton graviton
--passes 1 2 3`; control boot: `… --variants dflt --passes 4 --llama
golden/graviton/graviton_llama_native2.csv`; both pooled: `… golden/graviton
graviton` (the `--passes` filter was added for this).

### 11.1 Follow-ups in the next boot (`golden/graviton/post_session*.sh`)

The instance was stopped at 01:34Z and started again at 05:12Z (new public IP,
same disk; model and GGUF sha256 re-checked). After quiescence (load 0.09, no
package work):

*Clean roofprobe* (`graviton_roofprobe2.txt`, host idle): read bandwidth
32.8–33.2 GB/s (1 thread) and 116–139 GB/s (4 threads); lm_head DRAM-cold
engine/llama scheme 33.5–33.6 / 32.7–36.6 GB/s (llama +8.8 / +6.7 / −2.6 %);
gate_proj cache-resident 37.0–37.2 / 41.7–42.8 GB/s (+12 / +16 %); mode 1 warm
52.2 GB/s. The pre-session run (taken while the GGUF was still being copied
in) read a few % lower; same picture.

*Cross-boot control* — one more paired pass (default engine matrix +
llama-bench, 180 s cooldowns), run distributions tight, W1 chain identical:

| | t=1 | t=2 | t=4 |
|---|---|---|---|
| default engine, boot B | 39.86 | 73.65 | 124.03 |
| llama.cpp, boot B (run 1 / run 2) | 56.48 / 56.16 | 101.69 / 89.63 | 154.56 / 155.27 |
| paired, boot B: raw t1 / bw-norm t2 / bw-norm t4 | 0.706 | **0.913** | 1.012 |
| boot B alone, bootstrap (2 llama runs): bw-norm [95 % CI] | 0.892 [0.887, 0.902] | 0.971 [0.910, 1.042] | 1.010 [1.002, 1.019] → criterion 100 % |

Boot A → boot B: default engine +2.2 / +3.4 / +5.0 % (t=1/2/4, vs the clean
passes); llama.cpp +7.1 / +4.6 / +4.1 %. The criterion holds in boot B too, but
against llama's faster t=2 run it clears the floor by 1.4 % only. Pooled over
the four paired passes: t2 bw-norm 0.953 [0.878, 1.044], criterion in 74.5 % of
resamples → INCONCLUSIVE (the pool mixes two llama levels). Every same-boot
pairing passes (t2 1.047 / 0.956 / 0.913); of all 15 engine-pass × llama-run
pairings 13 pass — the two that fail pair a boot-A engine pass with llama's
fastest t=2 run (101.7 tok/s → 0.877 / 0.889).

llama.cpp's t=2 is bimodal on this host — 86.3 and 89.6 tok/s in its low state,
93.4 / 94.6 / 101.7 in its high state, ±0.4–0.9 *within* each 7-rep run — while
our engine's t=2 is stable (`--fast` 79.65 / 79.55 / 79.80; default 70.8–71.7,
73.7 in boot B). Cause not investigated (thread placement on the 4 vCPUs is the
obvious suspect).

*SVE build of llama.cpp* — would a "native" build move the baseline on a V3?
`-march=armv9-a+sve2+i8mm+bf16+sve-b16b16` (gcc's feature names; cmake then
reports `HAVE_SVE` success and libggml-cpu carries 7,430 SVE-register
instruction lines against 0 in the pairing build), same boot, ABAB with the
pairing build, 180 s cooldowns (`post_session2.sh`):

| llama.cpp, boot B | t=1 | t=2 | t=4 |
|---|---|---|---|
| SVE build (2 runs) | 56.56 / 56.51 | 101.58 / 89.25 | 151.91 / 153.31 |
| pairing build (3 runs) | 56.48 / 56.16 / 56.43 | 101.69 / 89.63 / 89.78 | 154.56 / 155.27 / 155.60 |
| SVE / pairing | 1.003 | (same two states) | 0.984 |

No: +0.3 % at t=1, −1.6 % at t=4, and the same 90/102 two-state at t=2 in
both builds (so that is not a build property either). The pairing flags are not
a handicap for llama.cpp on this host.

**Verdict, with its margin (under historical 1.2611; see §12 for equal-bytes):**
the default kernel clears the 1.2611 gate on the Graviton 5 in both boots
measured (session 100 %; control boot 100 %), but its t=2 margin ranges from
+1 % to +17 % depending on which state llama.cpp's 2-thread run is in. That is
a pass on the margin — not the robust pass of M2 and M4 (CI lower edges ≥ 0.97
at t ≥ 2) — and unlike Cobalt N2, where the default never reaches the floor
(0.77 / 0.82). Under the true equal-bytes factor 1.0 (§12), both boots fail
(0.0 % of resamples; t2 0.774 / 0.770, t4 0.796 / 0.801).

*Profile* (instrumented default kernel, `make prof`, W1 n=64,
`golden/graviton/prof/`): t=1 decode 1620.7 ms = 38.9 tok/s, identical to the
uninstrumented session median (the profiler costs nothing measurable): matmuls
94.7 % (qkv 18.7, gate_up 27.8, down_proj 14.3, o_proj 9.6, lm_head 24.4),
attention 3.8 %; prefill 594.7 ms, matmuls 96.9 %. t=4: decode 510.2 ms,
matmuls 91.9 %, attention 3.9 %; prefill 195.8 ms, 93.3 %. The informative
number is the per-matmul stream rate: **every** matmul runs at 25.3–26.6 GB/s
per core at t=1 (qkv 25.9, gate_up 26.1, down_proj 25.5, o_proj 25.3, lm_head
26.6) — the same rate for a 2.2 MB tile and an 82 MB one. A rate that does not
depend on tile size is a limit of the kernel's instruction stream, not of load
latency or prefetch: the compute-bound picture, directly. At t=4: 76–96 GB/s
aggregate (lm_head, the largest tile, parallelises best), 78 GB/s per token —
both engines stay well below the 4-thread bandwidth probe here.

---

## 12. Byte-accounting audit: the 1.2611 factor is invalid (2026-12-01)

The re-scoped criterion (§8–11) multiplied every raw ratio by `1.2611 = 798.5 / 633.2`
on the premise that `llama.cpp` streams *both* 151,936 × 1024 Q8_0 tables
(`token_embd.weight` + duplicated `output.weight`, 165.3 MB each) per decode
token, whereas our tied asmbin streams only one (633.2 MB/token). Two red flags
prompted a direct audit: (1) `scripts/g5_collect.py`'s own comment admitted that
decode never streams `token_embd.weight`, yet line 19 added 165.3 MB to
`MODEL_BYTES_LLAMA`; and (2) under 798.5 MB/token, `llama.cpp` at t=1 on
Graviton 5 appeared to stream 42.0 GB/s on a core whose 1-thread read-bandwidth
probe measured 32.8–33.2 GB/s.

### 12.1 Direct measurement on Graviton 5 (`golden/graviton/post_session3..11.sh`)

Source inspection (`llama.cpp` @ `f6d944f6`) shows decode indexes one row of
`token_embd.weight` (`ggml_get_rows`, 1,088 B/token) and streams the 28
transformer blocks plus `output.weight`. Because the Nitro guest does not expose
hardware PMU counters, we tested the live running processes directly on
Graviton 5 (t=1 decode, `-n 4096`):

- **Methods that failed or were inconclusive (preserved in `post_session3..7.log`):**
  - `post_session3.sh` (cold `drop_caches` + `mincore`): the entire 767.5 MiB
    GGUF became 100 % resident during model load/repack, so page residency
    cannot separate load-time reads from per-token decode reads.
  - `post_session4.sh` (PMUv3 `perf_event_open`): every hardware event returns
    `EINVAL` in the Nitro VM (`perf_event_paranoid = 4`, vPMU absent).
  - `post_session5.sh` (`posix_fadvise(DONTNEED)` evictor): cannot evict pages
    mapped in active VMAs (0 major faults on both `token_embd` and `output`).
  - `post_session6.sh` (`process_madvise(MADV_PAGEOUT)` evictor): argv-substring
    lookup matched the `/tmp/ru` wrapper instead of `llama-bench` → 0 passes;
    superseded (lesson: always use `pgrep -x`, never argv substring matching).
  - `post_session7.sh` (first `MADV_COLD` + `smaps` attempt): smaps parser
    assumed indented field lines and read 0; it did reveal `llama-bench`'s VMA
    layout — a 601 MiB `r--s` GGUF mapping from offset `0x0a352000` (end of
    `output.weight` to EOF) plus large anonymous `rw-p` regions.
- **Working method (`post_session8..11.sh`):** `process_madvise(MADV_COLD=20)`
  (syscall 440, via `pidfd_open` syscall 434) clears the PTE accessed bits of a
  VMA (or a 16 MiB slice of it); `/proc/<pid>/smaps` `Referenced:` counts the
  pages touched after the clear. Every decode token reads the same weight pages,
  so the weight count saturates within one token (~20–35 ms).

**Whole-VMA counts (`post_session10.sh`, two independent runs each):**

| process & VMA | Size / Rss | `Referenced` after `MADV_COLD` | interpretation |
|---|---|---|---|
| **our engine** (`asm-llm`, `r--p` asmbin) | 613.7 / 609.1 MiB | saturates by +25 ms at **154,664 → 154,681–154,683 pages** (604.2 MiB = **633.5 MB**), flat to +3.2 s | **exact match** to shape prediction (154,598 pages = 633.23 MB); method validated |
| **`llama-bench`** (`r--s` GGUF, `token_embd` + 28 blocks) | 601.0 / 601.0 MiB | 176–240 pg immediately → ~1,574 pg (+0.05 s) → **3,735–3,752 pg** (+3.2 s), linear ~25–26 pg/token | **not streamed**; ~1–2 × 64 KiB `cont-pte` blocks per token = one `token_embd` row lookup |
| **`llama-bench`** (`rw-p` merged anon VMA) | 1,364.7 / 1,071.9 MiB | jumps by +25 ms to **193,039–193,041 pg** (754 MiB), then climbs in **+512 / +1,024 pg** steps to 212,575–220,248 pg (+3.2 s) | weights + active KV cache (rounded up to 2 MiB THP = 512 pages); resolved by `post_session11.sh` |

**Per-16 MiB chunk map (`post_session11.sh`, `graviton_chunkmap_*.txt`):**
clearing one 16 MiB chunk (4,096 pages) at a time and reading the `Referenced`
recovery 80 ms (~2–4 tokens) later cleanly decomposes every VMA:

| region inside `llama-bench`'s 1,364.7 MiB anon VMA | chunks (offset MiB) | span | `drop_pg` (resident) | `touched_pg` per 80 ms | what it is |
|---|---|---|---|---|---|
| compute / scratch | 0–1 (0–32) | 32.0 MiB | 2,561 pg (10.0 MiB) | 2,198 pg (8.6 MiB) | scratch / graph buffers |
| unpopulated gap | 2–18 (32–304) | 272.0 MiB | 0 pg | 0 pg | reserved, untouched virtual space (`Size − Rss ≈ 293 MiB`) |
| **KV cache (`n_ctx=4096`)** | **19–47 (304–768)** | **464.0 MiB** | **115,514 pg (451.2 MiB)** | **1,024–2,560 pg/chunk** (multiples of 512) | **28-layer fp16 KV cache** (`28 × 2 × 8 × 128 × 2 × 4096 = 448.0 MiB = 114,688 pg`). Active prefix touches 2–4 × 2 MiB transparent hugepages per layer (~38–45k pages total), explaining both the ~38.4k pages above 154.6k in `post_session10` and its exact 512-page growth steps |
| **streamed weights** | **tail of 47 + 48–85 (~760–1,365)** | **~604 MiB (633.2 MB)** | **149,946 pg** (+ partial-window chunks ≈ **154.6k pg**) | **4,096 / 4,096 every chunk** (+512/+1,024 KV THP growth during the 80 ms sleep) | **repacked/private copy of 28 blocks (467.9 MB) + ONE `output.weight` (165.3 MB) = 633.23 MB (603.90 MiB = 154,598 pg)** |

The two control maps confirm the reading:
- **`llama-bench` GGUF mapping (`graviton_chunkmap_llama_gguf.txt`):** **0 full
  chunks** across all 38 chunks (601 MiB). Chunks 0–11 (the 158 MiB
  `token_embd.weight` region) ramp 5 → 128 pages/80 ms as `token_embd` is
  progressively chilled; chunks 12–37 stay flat at 96–144 pages/80 ms from
  ongoing random lookups (~4–5 tokens × ~25 pages/token) into the already-cold
  `token_embd` region, with zero streaming of the 28-block region.
- **Our engine (`graviton_chunkmap_engine.txt`):** chunk 0 touches **1,665 /
  4,096 pages** — matching the exact asmbin layout (`lm_head` starts at
  `0x9830c0` = 9.51 MiB → `16 − 9.51 = 6.49 MiB = 1,661 pages` of weights in
  chunk 0) to 4 pages; chunks 1–38 touch 100 % of every chunk (except 4 chunks
  swept during the ~1 ms `MADV_COLD → smaps` read window).

**Independent sanity check:** at 633.2 MB/token, `llama.cpp`'s single-thread
stream rate on Graviton 5 is `52.6 × 0.6332 = 33.3 GB/s` (boot B: `35.7 GB/s`),
matching the 32.8–33.2 GB/s 1-thread bandwidth probe (`graviton_roofprobe2.txt`)
and 32.7–36.6 GB/s `roofprobe` mode 3 — removing the earlier 42.0 GB/s anomaly.
Similarly on M2, `llama.cpp` at t=1 drops from an anomalous 61.2 GB/s to
**48.6 GB/s** (t=2: 57.2, t=4: 60.2 GB/s).

**Conclusion:** **both engines stream 633.2 MB of weights per decode token.**
The 798.5 MB/token premise (factor `1.2611`) double-counted `token_embd.weight`
(+26.1 %) and is invalid. Two tables + blocks (798.5 MB = 761.6 MiB) does not
even fit inside `llama.cpp`'s 604 MiB weight span.

### 12.2 Corrected table at equal bytes (`scripts/g5_stats.py --bw 1.0`, 10k resamples)

Re-evaluating every recorded session at `--bw 1.0` (raw `tok/s` ratio = true
per-byte bandwidth ratio) **flips every default-kernel verdict to FAIL**:

| host | variant | t=1 ratio [95 % CI] | t=2 ratio [95 % CI] | t=4 ratio [95 % CI] | P(t1≥0.60 & t2,t4≥0.90) | verdict (95%/5%) |
|---|---|---|---|---|---|---|
| **Apple M2** (VZ, 2 passes) | **default** | 0.710 [0.701, 0.716] | 0.891 [0.886, 0.898] | 0.811 [0.760, 0.868] | **0.1 %** | **FAIL** |
| Apple M2 | `--fast` | 0.765 [0.757, 0.776] | 0.906 [0.898, 0.909] | 0.816 [0.765, 0.871] | 0.2 % | FAIL |
| **Apple M4** (VZ, 2 passes) | **default** | 0.774 [0.768, 0.778] | **0.932** [0.928, 0.936] | 0.879 [0.878, 0.880] | **0.0 %** | **FAIL** (t2 passes; t4 misses by 2.1 pp) |
| Apple M4 | `--fast` | 0.786 [0.781, 0.791] | 0.934 [0.932, 0.938] | 0.868 [0.867, 0.869] | 0.0 % | FAIL |
| **Graviton 5** (V3, session 1–3) | **default** | 0.737 [0.728, 0.746] | 0.774 [0.742, 0.824] | 0.796 [0.775, 0.809] | **0.0 %** | **FAIL** |
| Graviton 5 (V3, boot B pass 4) | default | 0.708 [0.703, 0.715] | 0.770 [0.721, 0.827] | 0.801 [0.794, 0.808] | 0.0 % | FAIL |
| Graviton 5 (V3, all 4 passes) | default | 0.728 [0.687, 0.748] | 0.756 [0.696, 0.828] | 0.793 [0.766, 0.813] | 0.0 % | FAIL |
| Graviton 5 (V3, session 1–3) | `--fast` | 0.862 [0.851, 0.870] | 0.871 [0.838, 0.925] | 0.919 [0.907, 0.932] | 33.7 % | INCONCLUSIVE (pooled 4 llama: 24.7 %) |
| **Cobalt-100** (N2, `cobalt2` 3 passes) | **default** | 0.578 [0.563, 0.599] | 0.612 [0.598, 0.633] | 0.653 [0.629, 0.725] | **0.0 %** | **FAIL** (also fails t1≥0.60) |
| Cobalt-100 (N2, `cobalt2` 3 passes) | `--fast` | 0.691 [0.674, 0.715] | 0.733 [0.715, 0.754] | 0.752 [0.724, 0.833] | 0.0 % | FAIL |

Note on the M4 t=4 drop (`0.932 → 0.879` default, `0.934 → 0.868` `--fast`): on
the base M4 (4 P-cores), our engine's decode peaks at t=2 (95.5 tok/s) and dips
4 % at t=4 (91.6 tok/s), whereas `llama.cpp` inches up from 102.5 to 104.3
tok/s. Both engines are already bandwidth-saturated there, so `--fast` does not
help; the small t=4 gap is thread-synchronisation / barrier overhead, not
per-block compute.

### 12.3 Decision (2026-12-01): G5 = FAIL (non-blocking), recorded as measured

Because the 1.2611 factor was invalid, the earlier "default passes on 3 of 4
hosts, decide Cobalt only" framing no longer holds. At true equal bytes
(`--bw 1.0`), the bit-exact pure-asm engine delivers **71–93 %** of `llama.cpp`
on Apple Silicon, **73–80 %** on Graviton 5 (V3), and **58–65 %** on Cobalt-100
(N2). Even `--fast` (non-bit-exact) does not clear ≥0.90 at `t∈{2,4}` on any
host (M4 misses at t=4 by 3.2 pp; Graviton V3 sits at 0.87 / 0.92 INCONCLUSIVE;
M2 and N2 fail).

**Decided by the user (2026-12-01, release 0.1):** overall G5 is recorded as
**FAIL** against the ≥0.90 criterion, non-blocking — G5 gates no correctness
property (G1, G2 do). The four-host equal-bytes table (§12.2) is the benchmark
record. No third post-hoc criterion is introduced. Individual cells that do
clear 0.90 are kept visible: default kernel — **M4 t=2 (0.932)**; `--fast` —
**M4 t=2 (0.934)**, **Graviton 5 t=4 (0.919, session 1–3)**, and M2 t=2 at
the line (0.906, P = 94.7 %).

What remains open is parked in `RELAY.md` §9 (wildcard D, the paired x86 run,
ISA-generation exploitation), not re-litigated.

Reproduce: `python3 scripts/g5_stats.py golden/g5 arm --llama golden/g5/llama_bench.csv --bw 1.0`,
`python3 scripts/g5_stats.py golden/m4 m4 --bw 1.0`,
`python3 scripts/g5_stats.py golden/graviton graviton --passes 1 2 3 --bw 1.0`,
`python3 scripts/g5_stats.py golden/cobalt cobalt2 --bw 1.0`.
Artifacts: `golden/graviton/post_session{3..11}.{sh,log}`,
`golden/graviton/graviton_coldref{,3,4}_{llama,engine}.txt`,
`golden/graviton/graviton_chunkmap_{llama_anon,llama_gguf,engine}.txt`.

### 12.4 M4 roofprobe — the reduce costs ≈ 0 on the M4 core (2026-12-01)

The §10 claim ("the M4 core hides the per-block reduce") was inferred from
end-to-end numbers (`--fast` = +1.6 % at t=1, ≈ 0 at t ≥ 2). Measured directly
now with `scripts/roofprobe.c`, **natively on macOS** (the probe is portable:
`mmap` + NEON only), Apple clang 17, `-O3 -march=armv8.2-a+dotprod+fp16`,
host quiet, AC power; artifact `golden/m4/roofprobe_m4_native.txt`.

| probe on the M4 | mode 2 — engine scheme (reduce per block) | mode 3 — llama scheme (one reduce per row) | llama − engine |
|---|---|---|---|
| gate_proj, 3.3 MB, cache-resident — run 1 | 60.01 GB/s | 59.70 GB/s | −0.5 % |
| run 2 | 71.20 | 76.71 | +7.7 % |
| run 3 (steady state) | **82.82** | **82.86** | **+0.0 %** |
| lm_head, 158 MiB, DRAM-warm — run 1 | 70.24 | 72.98 | +3.9 % |
| run 2 | 71.41 | 65.82 | −7.8 % |

- **Steady state: no difference.** Cache-resident the two schemes are equal to
  the fourth digit; on the DRAM-warm lm_head the differences are ±4–8 % with no
  consistent sign (mean +1.8 %), inside the run-to-run spread. With the same
  probe the reduce costs **+23 % on N2** and **+14 % on V3** (cache-resident).
  The M4 core retires the per-block reduce for free: that is the whole reason
  `--fast` is a no-op there and the G2/G5 tension does not exist on it.
- **Methodology note:** on macOS the three cache-resident runs climbed
  60 → 71 → 83 GB/s (frequency ramp / core placement while the desktop was
  settling); a transient larger than the effect being measured. Read the
  steady-state run only, or warm up first. Mode 1 (loads + SDOT) is not a rate
  on a first touch (page faults: 1.86 GB/s), as on Linux.
- Side effect: a single M4 P-core streams the probe's engine scheme at
  **82.8 GB/s** cache-resident and 70–71 GB/s from DRAM (the real kernel does
  44.8 GB/s in-engine at t=1, 70.7 tok/s — the probe is lighter, §11).


---

## 13. Paired x86 run — the Q-table (2026-12-01/02, VirtualBox VM)

The protocol's missing venue (§6 of `notes/05`, "E-X"): the same paired
measurement on the x86-64 original, next to the AArch64 port. It answers two
questions the ARM hosts cannot: does upstream's "+18–36 % vs `llama.cpp`"
survive our protocol, and is the port as efficient *relative to the common
baseline* as the original?

**Venue.** `golden/x86/lscpu.txt`: Intel Core i5-8265U (Whiskey Lake-U, 4 vCPU
without SMT flag, AVX2+fma+f16c, **no AVX-512/VNNI**), Ubuntu 24.04, kernel
6.8.0-151, VirtualBox, 3,915 MB. A 15 W laptop SoC behind a hypervisor — the
weakest host in the campaign.

**Builds.** Engine: upstream `asm-llm`, 14,712 B, `make inference FAST_Q8=1`
— the G2 binary: the kernel the AArch64 default reproduces (G2 token-exact
on every high-margin position; logits differ only by f32 reduction order).
`llama.cpp`: pinned `f6d944f6` (`git archive` of the m2 clone), built with
`GGML_NATIVE=OFF GGML_AVX2=ON GGML_OPENMP=OFF` — the mirror of the ARM pairing
build. **Protocol:** unchanged (`scripts/g5_host_session.sh`: 3 passes, 180 s
cooldowns, NWARM=3 NRUNS=10, W1 31 prompt tokens / 64 generated; prep in
`scripts/g5_x86_prep.sh`).

| t | engine, tok/s per pass | `llama-bench`, tok/s per pass | ratio [95 % CI] |
|---|---|---|---|
| 1 | 22.46 / 21.90 / 21.94 | 16.84 / 17.19 / 16.92 | **1.298 [1.272, 1.329]** |
| 2 | 23.76 / 23.66 / 23.30 | 22.45 / 22.27 / 21.27 | 1.074 [1.031, 1.135] |
| 4 | 23.43 / 23.43 / 23.08 | 22.66 / 22.09 / 22.03 | 1.048 [1.020, 1.071] |

**The Q-table** (decode ratio vs the same `llama.cpp` pin, same protocol):

| host | engine | t=1 | t=2 | t=4 |
|---|---|---|---|---|
| i5-8265U VM (x86-64, AVX2) | upstream `FAST_Q8=1` | **1.298** | 1.074 | 1.048 |
| Apple M2 | AArch64 default / `--fast` | 0.710 / 0.765 | 0.891 / 0.906 | 0.811 / 0.816 |
| Apple M4 | AArch64 default / `--fast` | 0.774 / 0.786 | 0.932 / 0.934 | 0.879 / 0.868 |
| Graviton 5 (V3) | AArch64 default / `--fast` | 0.737 / 0.862 | 0.774 / 0.871 | 0.796 / 0.919 |
| Cobalt-100 (N2) | AArch64 default / `--fast` | 0.578 / 0.691 | 0.612 / 0.733 | 0.653 / 0.752 |

1. **Upstream's single-thread claim reproduces.** +29.8 % [27.2, 32.9 %] here
   against +24.5 % claimed on an EPYC 7642 with an unpinned `llama.cpp` and a
   3-run mean: same direction, same magnitude, on an unrelated CPU.
2. **The multi-thread claim does not reproduce here, and the venue is why.**
   +7.4 % / +4.8 % at t=2/4 against +35.6 % (t4) claimed on a 24-core EPYC.
   In this VM neither engine scales (engine t4/t1 = 1.06×, `llama.cpp` 1.31×):
   four vCPUs on a 15 W laptop are a thread-scaling ceiling for both. The
   t ≥ 2 cells are venue-limited; the t=1 cell is the robust one. Re-running
   on bare multi-core x86 is the only way to test the t4 claim.
3. **Bytes.** 22.0 tok/s × 633.2 MB = 13.9 GB/s from one core for the engine,
   10.7 GB/s for `llama.cpp` — the x86 kernel sits near the single-core DRAM
   ceiling of this SoC (DDR4-2400, dual channel, practical ≈ 14–17 GB/s).
4. **What the table says about the port.** The ratios do *not* agree within
   ±10 %: the original is 1.30× the common baseline single-threaded, the port
   0.58–0.77× (default) / 0.69–0.86× (`--fast`). The hand-written-assembly,
   zero-dependency approach is not what is slow on ARM — the AArch64 kernel
   is (instruction-stream-bound, §11–§12). The x86 kernel is the existence
   proof that the *design* (Q8 dot + per-block scale) can beat `llama.cpp`.
5. **Cross-check.** The x86 engine's W1 chains (64 tokens at t=1/2/4) and its
   W2 token are identical to all 30 committed ARM engine matrices (default and
   `--fast`, M2 / M4 / V3 / N2): the paired run measured the same computation.

Artifacts: `golden/x86/` (`x86_{dflt,llama}_pass{1,2,3}.{csv,txt}`,
`x86_session.log`, `prep.log`, `build-llama.log`, `lscpu.txt`, smoke runs);
statistics: `python3 scripts/g5_stats.py golden/x86 x86 --bw 1.0`.
