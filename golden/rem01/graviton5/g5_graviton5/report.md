# Gate-5 Benchmark Report — `aws-graviton5`

## Platform Fingerprint
| Field | Value |
|---|---|
| **Family / Cloud** | `aws-graviton5` (`aws`) |
| **Timestamp (UTC)** | `2026-12-06T19:10:12Z` |
| **OS / Kernel** | Ubuntu 24.04.5 LTS — `Linux ip-172-31-5-16 7.0.0-1021-aws #22~24.04.1-Ubuntu SMP PREEMPT Wed Dec  2 14:44:05 UTC 2026 aarch64 aarch64` |
| **Page Size / THP** | `4096 B` / `always [madvise] never` |
| **CPU / MIDR** | `Neoverse-V3` (`0x00000000410fd841`, `nproc=16`, `aff=16`) |
| **Caches** | L1d `None`, L2 `None` (sysfs `2048K`), L3 `None` |
| **HWCAP / ISA** | `0xeff3ffff` / `0x801bf3bf` (`dotprod=True`, `lse=True`, **`i8mm=True`**, `sve2=True`) |
| **NUMA / Cgroup** | nodes=`0` (count=`1`, auto-interleave=`False`) / cgroup `v2` (`cpu.max=None`) |
| **BW Probe (2 GB)** | status=`ok`, medians(GB/s)=`{'1': 30.87, '16': 88.77}`, est_weights=`0.633496 GB` |
| **Repo / Binaries** | `9b0a4e0` (dirty=`False`), `asm-llm=29120 B`, `thp=29232 B` |
| **Model (.asmbin)** | `v2` `fp16` (`dim=1024`, `layers=28`, `sha256=14dc92c18dfd4182…`) |
| **Model Mount** | `/mnt/huge tmpfs  rw,relatime,size=4194304k,inode64,huge=always` |
| **llama-bench** | `f6d944f6d` |

## Decode Throughput (tok/s, median)
| Threads | exact | --fast | --fast --no-i8mm | THP=1 --fast | i8mm/sdot | llama-bench | fast/llama | fast %BW |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.89 | 48.64 | 48.93 | 48.31 | 0.99x | 46.07 | 1.06x | 99.8% |
| 2 | 57.62 | 83.87 | 85.50 | 82.37 | 0.98x | 77.86 | 1.08x | 59.9% |
| 4 | 101.63 | 137.80 | 135.41 | 146.08 | 1.02x | 132.91 | 1.04x | 98.3% |
| 8 | 167.40 | 196.15 | 190.79 | 204.67 | 1.03x | 183.44 | 1.07x | 140.0% |
| 16 | 202.22 | 192.14 | 191.04 | 193.98 | 1.01x | 186.75 | 1.03x | 137.1% |

## Prefill Throughput (tok/s, median)
| Threads | exact | --fast | --fast --no-i8mm | THP=1 --fast | i8mm/sdot | llama-bench | fast/llama |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39.88 | 144.47 | 124.05 | 144.40 | 1.16x | 55.33 | 2.61x |
| 2 | 69.54 | 252.66 | 217.65 | 250.26 | 1.16x | 110.47 | 2.29x |
| 4 | 121.66 | 410.88 | 358.63 | 419.68 | 1.15x | 217.11 | 1.89x |
| 8 | 200.50 | 573.00 | 529.60 | 607.14 | 1.08x | 377.07 | 1.52x |
| 16 | 240.15 | 634.49 | 658.70 | 663.62 | 0.96x | 733.21 | 0.87x |

## Determinism & Parity Guard
- PASS: fast == fast_no_i8mm == thp_fast identical across all reps/threads (sha=f3f8c124e17e)
