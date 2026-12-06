// ============================================================================
// aarch64/constants.s.inc — port of shared/constants.inc for AArch64 Linux
//
//  * Syscall NUMBERS are the AArch64 (asm-generic unified) table — see the
//    mapping table in PORTING.md §5. A stale x86-64 number here fails SILENTLY
//    (e.g. 60 = getsockname, not exit, on arm64).
//  * Memory-management constants, clone flags, futex ops, header offsets,
//    tokenizer constants and runtime-struct offsets are arch-independent and
//    carried over verbatim.
// ============================================================================

// --- Linux AArch64 syscall numbers (asm-generic table) ---
// (x86-64 value in comment for review convenience)
        .equ    SYS_read,           63      // x86: 0
        .equ    SYS_write,          64      // x86: 1
        .equ    SYS_close,          57      // x86: 3
        .equ    SYS_fstat,          80      // x86: 5
        .equ    SYS_mmap,           222     // x86: 9
        .equ    SYS_munmap,         215     // x86: 11
        .equ    SYS_clone,          220     // x86: 56  (NOTE: arm64 arg order has tls/child_tid swapped vs x86-64)
        .equ    SYS_exit,           93      // x86: 60
        .equ    SYS_futex,          98      // x86: 202
        .equ    SYS_clock_gettime,  113     // x86: 228
        .equ    SYS_sched_getaffinity, 123  // x86: 204
        .equ    SYS_exit_group,     94      // x86: 231
        .equ    SYS_openat,         56      // x86: 257
        .equ    SYS_madvise,        233     // x86: 28
        .equ    SYS_set_mempolicy,  237     // x86: 238

// --- Linux file / mmap / clone / futex / NUMA constants (arch-independent) ---
        .equ    AT_FDCWD,           -100
        .equ    O_RDONLY,           0
        .equ    O_WRONLY_CREAT_TR,  0x241       // O_WRONLY | O_CREAT | O_TRUNC
        .equ    MODE_0644,          0x1a4       // 0644 octal
        .equ    PROT_READ,          1
        .equ    PROT_RW,            3           // PROT_READ | PROT_WRITE
        .equ    MAP_PRIVATE,        2
        .equ    MAP_FIXED,          0x10
        .equ    MAP_PRIV_FIXED,     0x12        // MAP_PRIVATE | MAP_FIXED
        .equ    MAP_PRIV_ANON,      0x22        // MAP_PRIVATE | MAP_ANONYMOUS
        .equ    MADV_HUGEPAGE,      14
        .equ    MPOL_DEFAULT,       0
        .equ    MPOL_INTERLEAVE,    3
        .equ    CLOCK_MONOTONIC,    1

        .equ    CLONE_THREAD_FLAGS, 0x00050F00  // CLONE_VM|FS|FILES|SIGHAND|THREAD|SYSVSEM
        .equ    FUTEX_WAIT,         0
        .equ    FUTEX_WAKE,         1
        .equ    FUTEX_WAIT_PRIVATE, 128
        .equ    FUTEX_WAKE_PRIVATE, 129
        .equ    FUTEX_WAKE_ALL,     0x7FFFFFFF

// --- struct stat: AArch64 layout — AUDIT before use (differs from x86-64!) ---
// arm64 stat: st_size at offset 48 too, but st_mode sits at 16 (x86-64: 24);
// st_nlink at 20 (x86-64: 24). Only st_size consumers verified so far.
        .equ    STAT_SIZE,          128         // arm64 struct stat is 128 bytes
        .equ    STAT_ST_SIZE,       48          // st_size — coincidentally same offset as x86-64

// --- .asmbin Header Offsets (128 bytes) — format is arch-independent ---
        .equ    ASMBIN_MAGIC,       0x4C4D5341  // "ASML"
        .equ    ASMBIN_VERSION,     1
        .equ    ASMBIN_VERSION_V2,  2
        .equ    HDR_FLAG_TIED_EMB,  1
        .equ    HDR_FLAG_QK_NORM,   2
        .equ    HDR_FLAG_FP16_SCALES, 4

        .equ    HDR_MAGIC,          0
        .equ    HDR_VERSION,        4
        .equ    HDR_DIM,            8
        .equ    HDR_HIDDEN_DIM,     12
        .equ    HDR_N_LAYERS,       16
        .equ    HDR_N_HEADS,        20
        .equ    HDR_N_KV_HEADS,     24
        .equ    HDR_HEAD_DIM,       28
        .equ    HDR_VOCAB_SIZE,     32
        .equ    HDR_MAX_SEQ_LEN,    36
        .equ    HDR_RMS_EPS,        40
        .equ    HDR_ROPE_THETA,     44
        .equ    HDR_EOS_1,          48
        .equ    HDR_EOS_2,          52
        .equ    HDR_HT_MASK,        56
        .equ    HDR_FLAGS,          60
        .equ    HDR_OFF_TOKENIZER,  64
        .equ    HDR_OFF_EMBED,      72
        .equ    HDR_OFF_LAYERS,     80
        .equ    HDR_LAYER_STRIDE,   88
        .equ    HDR_OFF_FINAL_NORM, 96
        .equ    HDR_FILE_SIZE,      104

// --- Tokenizer Section Header Offsets ---
        .equ    TOKH_OFF_B2T,       0
        .equ    TOKH_OFF_OFFSETS,   8
        .equ    TOKH_OFF_BYTES,     16
        .equ    TOKH_OFF_HT,        24

        .equ    HT_KEY,             0
        .equ    HT_MERGED,          8
        .equ    HT_RANK,            12
        .equ    HT_EMPTY_RANK,      0xFFFFFFFF
        .equ    HT_SHIFT,           45          // 64 - 19 (524,288 slots)
        .equ    FIB_MULT_64,        0x9E3779B97F4A7C15  // needs ldr =, not mov

// --- Qwen3 Chat Template Special Token IDs ---
        .equ    TOK_ENDOFTEXT,      151643
        .equ    TOK_IM_START,       151644
        .equ    TOK_IM_END,         151645
        .equ    TOK_THINK_START,    151667
        .equ    TOK_THINK_END,      151668
        .equ    TOK_USER,           872
        .equ    TOK_ASSISTANT,      77091
        .equ    TOK_NL,             198
        .equ    TOK_NL2,            271

// --- Linux auxv / HWCAP constants (AArch64) ---
        .equ    AT_NULL,            0
        .equ    AT_PAGESZ,          6
        .equ    AT_HWCAP,           16
        .equ    AT_HWCAP2,          26
        .equ    HWCAP_ATOMICS,      0x100       // bit 8  (FEAT_LSE)
        .equ    HWCAP_ASIMDDP,      0x100000    // bit 20 (FEAT_DotProd)
        .equ    HWCAP2_I8MM,        0x2000      // bit 13 (FEAT_I8MM)

// --- Limits ---
        .equ    MAX_THREADS,        64
        .equ    MAX_LAYERS,         255
        .equ    Q8_MAX_K,           16384
        .equ    WORKER_STACK_SIZE,  65536
        .equ    MAX_PROMPT_TOKENS,  8192
        .equ    MAX_GEN_TOKENS,     8192
        .equ    BPE_SCRATCH_TOKS,   16384
        .equ    TOK_TOO_LONG,       -1

// --- Runtime Context Struct (g_ctx) — offsets are arch-independent ---
        .equ    CTX_MMAP_BASE,      0
        .equ    CTX_MMAP_SIZE,      8
        .equ    CTX_ARENA_BASE,     16
        .equ    CTX_ARENA_SIZE,     24
        .equ    CTX_B2T_PTR,        32
        .equ    CTX_TOK_OFFS_PTR,   40
        .equ    CTX_TOK_BYTES_PTR,  48
        .equ    CTX_HT_PTR,         56
        .equ    CTX_EMB_PTR,        64
        .equ    CTX_LAYERS_PTR,     72
        .equ    CTX_FINAL_NORM_PTR, 80
        .equ    CTX_DIM,            88
        .equ    CTX_HIDDEN_DIM,     96
        .equ    CTX_N_LAYERS,       104
        .equ    CTX_N_HEADS,        112
        .equ    CTX_N_KV_HEADS,     120
        .equ    CTX_HEAD_DIM,       128
        .equ    CTX_Q_DIM,          136
        .equ    CTX_KV_DIM,         144
        .equ    CTX_VOCAB_SIZE,     152
        .equ    CTX_MAX_SEQ,        160
        .equ    CTX_LAYER_STRIDE,   168
        .equ    CTX_HT_MASK,        176
        .equ    CTX_EOS_1,          184
        .equ    CTX_EOS_2,          192
        .equ    CTX_RMS_EPS,        200         // float32 (4B)
        .equ    CTX_ROPE_THETA,     204         // float32 (4B)
        .equ    CTX_BUF_X,          208
        .equ    CTX_BUF_XB,         216
        .equ    CTX_BUF_Q,          224
        .equ    CTX_BUF_K,          232
        .equ    CTX_BUF_V,          240
        .equ    CTX_BUF_ATT_OUT,    248
        .equ    CTX_BUF_ATT_SCR,    256
        .equ    CTX_BUF_GATE,       264
        .equ    CTX_BUF_UP,         272
        .equ    CTX_BUF_LOGITS,     280
        .equ    CTX_BUF_XQ,         288
        .equ    CTX_BUF_XS,         296
        .equ    CTX_BUF_INV_FREQ,   304
        .equ    CTX_BUF_COS,        312
        .equ    CTX_BUF_SIN,        320
        .equ    CTX_BUF_K_CACHE,    328
        .equ    CTX_BUF_V_CACHE,    336
        .equ    CTX_BUF_PROMPT,     344
        .equ    CTX_BUF_GEN,        352
        .equ    CTX_BUF_PROBS,      360
        .equ    CTX_FP16_SCALES,    368         // uint32: 0 = v1 fp32 scales, 1 = v2 fp16 scales
        .equ    CTX_SCALE_SHIFT,    372         // uint32: 3 = fp32 (K>>3), 4 = fp16 (K>>4)
        .equ    CTX_FLAGS,          376         // uint32: HDR_FLAGS
        .equ    CTX_TOK_IM_START,   380         // uint32: special token <|im_start|>
        .equ    CTX_TOK_IM_END,     384         // uint32: special token <|im_end|>
        .equ    CTX_TOK_THINK_START,388         // uint32: special token <think>
        .equ    CTX_TOK_THINK_END,  392         // uint32: special token </think>
        .equ    CTX_TOK_USER,       396         // uint32: token "user"
        .equ    CTX_TOK_ASSISTANT,  400         // uint32: token "assistant"
        .equ    CTX_TOK_NL,         404         // uint32: token "\n"
        .equ    CTX_TOK_NL2,        408         // uint32: token "\n\n"
        .equ    CTX_LAYER_TAB,      416         // void* : precomputed layer pointer table (n_layers * LTAB_STRIDE)
        .equ    CTX_TOK_BYTES_LEN,  424         // uint64: validated tok_bytes length
        .equ    CTX_IL_BASE,        432         // void* : mmap base of repacked q8il weights + batch bufs (--fast)
        .equ    CTX_IL_SIZE,        440         // uint64: mmap byte size of CTX_IL_BASE
        .equ    CTX_EMB_IL_PTR,     448         // void* : repacked q8il tied lm_head weights
        .equ    CTX_BUF_BX,         456         // float*: [4, dim] prefill residual stream
        .equ    CTX_BUF_BXB,        464         // float*: [4, dim] prefill scratch
        .equ    CTX_BUF_BQ,         472         // float*: [4, q_dim + 2*kv_dim] prefill QKV output
        .equ    CTX_BUF_BATT,       480         // float*: [4, q_dim] prefill attention output
        .equ    CTX_BUF_BGATE,      488         // float*: [4, 2*hidden_dim] prefill gate+up output
        .equ    CTX_BUF_BCOS,       496         // float*: [4, head_dim/2] prefill RoPE cos
        .equ    CTX_BUF_BSIN,       504         // float*: [4, head_dim/2] prefill RoPE sin
        .equ    CTX_SIZE,           512

// --- Interleaved Q8_0 (q8il) Block Sizes (4 rows x 32 elements + 4 inline scales) ---
        .equ    Q8IL_BLK_V1,        144         // 128B weights + 4*4B fp32 scales
        .equ    Q8IL_BLK_V2,        136         // 128B weights + 4*2B fp16 scales
        .equ    Q8B_MAX_BATCH,      4           // 4x4 tiled prefill batch size

// --- Precomputed Layer Pointer Table Entry (128 bytes per layer) ---
        .equ    LTAB_IN_NORM,       0
        .equ    LTAB_Q_NORM,        8
        .equ    LTAB_K_NORM,        16
        .equ    LTAB_POST_NORM,     24
        .equ    LTAB_Q_PROJ,        32
        .equ    LTAB_K_PROJ,        40
        .equ    LTAB_V_PROJ,        48
        .equ    LTAB_O_PROJ,        56
        .equ    LTAB_GATE_PROJ,     64
        .equ    LTAB_UP_PROJ,       72
        .equ    LTAB_DOWN_PROJ,     80
        .equ    LTAB_QKV_IL,        88          // Phase 4: interleaved Q+K+V weights
        .equ    LTAB_O_IL,          96          // Phase 4: interleaved o_proj weights
        .equ    LTAB_GATEUP_IL,     104         // Phase 4: interleaved gate+up weights
        .equ    LTAB_DOWN_IL,       112         // Phase 4: interleaved down_proj weights
        .equ    LTAB_STRIDE,        128
        .equ    LTAB_SHIFT,         7
