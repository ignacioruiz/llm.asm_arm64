# G2 gate — prompts and exact invocations

The G2 gate (`G2_GATE.txt`, 2026-11-29) compares greedy tokens of the x86-64
original (`FAST_Q8=1`) with the AArch64 port. The prompt strings lived only in
scripts on the x86 VM; they are archived here verbatim next to this file:

| file | what |
|---|---|
| `x86vm_g2_run.sh` | first x86 capture (2026-11-29 20:07) — chat mode for every prompt |
| `x86vm_g2_run2.sh` | second x86 capture (2026-11-29 20:19) — "flags now match the ARM captures exactly": `--raw` on the `raw-*` prompts. **This is the one the gate compares.** |
| `arm_tokens.txt` | the ARM captures (m2) |
| `x86_tokens.txt` | the x86 captures (`~/g2_x86_tokens.txt` on the VM; fetch when the VM is up) |

sha256: `x86vm_g2_run.sh` 8396c5fd10d63d7acc6a60e245e18c9592f4a26abd35dddbd4c0e37eb22034ae,
`x86vm_g2_run2.sh` f86a6f6af64bbfd621d2d07f995b8f65529cca2033f7fd34dbc8a1b26a79c72a
(VM copies identical).

## The suite (`x86vm_g2_run2.sh`)

Every run is `asm-llm -m <model> -p "<prompt>" -n <n> -t <t> [--raw] --print-tokens`,
one `GEN_TOKENS` line per run, tagged `x86-<tag>`.

| tag | n | t | mode | prompt |
|---|---|---|---|---|
| hi-t1 | 9 | 1 | chat | `Hi` |
| hi-t2 | 9 | 2 | chat | `Hi` |
| hi-t4 | 9 | 4 | chat | `Hi` |
| raw-paris | 12 | 1 | `--raw` | `The capital of France is` |
| raw-math | 6 | 1 | `--raw` | `1+1=` |
| raw-life | 24 | 1 | `--raw` | `The meaning of life is` |
| chat-long | 32 | 1 | chat | `Explain gravity to a five year old` |
| det1 … det5 | 9 | 2 | chat | `Hi` — five repeats, byte-identical required |

Reproduce on the x86 VM: `~/g2_run2.sh ~/models-qwen3.asmbin ~/g2_x86_tokens.txt`
(engine `~/llm-asm/build/asm-llm`, 14,712 B, sha256 8808d61c738761b8…; model
sha256 14dc92c18dfd4182…). The ARM side uses the same strings with the
`--fast`-less default kernel; see `G2_GATE.txt` for the result (9/9 `Hi`,
24/24 raw-life, 5× determinism; three chains flip only at coin-flip positions).
