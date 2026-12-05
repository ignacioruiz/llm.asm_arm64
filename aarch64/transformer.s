// ============================================================================
// aarch64/transformer.s — Full Qwen3-0.6B forward pass & model loader.
// Port of shared/transformer.asm (+ loader hardening from the security review:
// findings M2/M4 — header offsets are now validated against the file size and
// token_id is bounds-checked before the embedding lookup).
// ============================================================================
        .arch   armv8.2-a+dotprod+fp16
        .include "constants.s.inc"
        .include "prof.s.inc"

        .extern sys_openat_ro
        .extern sys_close
        .extern sys_fstat
        .extern sys_mmap_file
        .extern sys_mmap_anon
        .extern sys_munmap
        .extern init_rope_freqs
        .extern compute_rope_cs
        .extern rope_apply
        .extern rmsnorm
        .extern softmax
        .extern silu_mul
        .extern vec_add
        .extern matmul_set_fp16
        .extern dequant_row_q8_0
        .extern dot_f32
        .extern saxpy_f32
        .extern tp_matmul_q8_0
        .extern tp_gqa_attn

        .text

        .global g_ctx
        .global model_init
        .ifdef PROF_ENABLED
        .extern prof_lap
        .endif

        .global model_free
        .global transformer_forward
        .global gqa_attn_range

        .macro ldr_const reg, sym
        adrp    x8, \sym
        add     x8, x8, :lo12:\sym
        ldr     \reg, [x8]
        .endm

        .macro ALIGN64 reg
        add     \reg, \reg, #63
        and     \reg, \reg, #-64
        .endm

// ----------------------------------------------------------------------------
// int64 model_init(const char *path, uint64 max_seq_override)
// x0=path, x1=override -> x0 = 0 ok / negative errno-style failure code
// Frame: 192 = x29/x30 @0, statbuf(128) @16 (st_size @64), x19-x24 @144..184
// ----------------------------------------------------------------------------
model_init:
        stp     x29, x30, [sp, #-192]!
        stp     x19, x20, [sp, #144]
        stp     x21, x22, [sp, #160]
        stp     x23, x24, [sp, #176]

        mov     x21, x1                         // max_seq_override
        bl      sys_openat_ro                   // x0 = path
        tbnz    x0, #63, model_init.err_open    // fd < 0 -> -1 (no fd to close)
        mov     x19, x0                         // fd
        // statbuf at sp+16 — the frame's x29/x30 save slots live at sp+0/8
        // and a kernel fstat writing 128 bytes at sp+0 would overwrite x30
        // with inode bytes (the 0x5d SIGBUS mystery).
        add     x1, sp, #16                     // statbuf
        mov     x0, x19
        bl      sys_fstat
        tbnz    x0, #63, model_init.err_close
        // st_size lives at struct offset 48 — struct base is sp+16, so the
        // field is at sp+64 (the old [sp,#48] read st_rdev = 0 for files!)
        ldr     x20, [sp, #64]                  // file size
        cbz     x20, model_init.err_close

        mov     x0, x20                         // size
        mov     x1, x19                         // fd
        bl      sys_mmap_file
        mov     x22, x0                         // mmap base
        mov     x0, x19
        bl      sys_close
        tbnz    x22, #63, model_init.err_mmap

        // ---- header validation (hardened: M2) ----
        cmp     x20, #128
        b.lo    model_init.bad_hdr
        ldr     w3, [x22, #HDR_MAGIC]
        ldr     w4, =ASMBIN_MAGIC
        cmp     w3, w4
        b.ne    model_init.bad_hdr
        ldr     w3, [x22, #HDR_VERSION]
        cmp     w3, #ASMBIN_VERSION
        b.eq    model_init.ver_ok
        cmp     w3, #ASMBIN_VERSION_V2
        b.ne    model_init.bad_hdr
model_init.ver_ok:
        // hardening: all section offsets must fit file size (64-bit overflow-safe)
        ldr     x9, [x22, #HDR_OFF_TOKENIZER]
        cmp     x9, x20
        b.hs    model_init.bad_hdr
        sub     x14, x20, x9
        cmp     x14, #32                        // tokenizer header (4x u64)
        b.lo    model_init.bad_hdr
        ldr     x10, [x22, #HDR_OFF_EMBED]
        cmp     x10, x20
        b.hs    model_init.bad_hdr
        ldr     x11, [x22, #HDR_OFF_LAYERS]
        cmp     x11, x20
        b.hs    model_init.bad_hdr
        ldr     x12, [x22, #HDR_OFF_FINAL_NORM]
        cmp     x12, x20
        b.hs    model_init.bad_hdr
        ldr     x13, [x22, #HDR_LAYER_STRIDE]
        cmp     x13, #64
        b.lo    model_init.bad_hdr              // stride must at least cover dims
        ldr     w9, [x22, #HDR_DIM]
        cbz     w9, model_init.bad_hdr
        // off_layers + n_layers*layer_stride <= file_size (overflow-safe)
        ldr     w9, [x22, #HDR_N_LAYERS]
        cbz     w9, model_init.bad_hdr
        sub     x14, x20, x11                   // rem = file_size - off_layers
        udiv    x15, x14, x9                    // max_stride = rem / n_layers
        cmp     x13, x15
        b.hi    model_init.bad_hdr
        ldr     w9, [x22, #HDR_HEAD_DIM]
        cbz     w9, model_init.bad_hdr

        adrp    x23, g_ctx
        add     x23, x23, :lo12:g_ctx           // x23 = g_ctx (through init)

        // scale mode: fp16 iff version >= 2 || (flags & HDR_FLAG_FP16_SCALES)
        mov     w9, #0
        cmp     w3, #ASMBIN_VERSION_V2
        b.hs    model_init.sc_fp16
        ldr     w10, [x22, #HDR_FLAGS]
        tst     w10, #HDR_FLAG_FP16_SCALES
        b.eq    model_init.sc_store
model_init.sc_fp16:
        mov     w9, #1
model_init.sc_store:
        str     w9, [x23, #CTX_FP16_SCALES]
        add     w10, w9, #3                     // 3 (fp32) / 4 (fp16)
        str     w10, [x23, #CTX_SCALE_SHIFT]
        mov     w0, w9                          // 0/1 flag (w0 zero-extends x0)
        bl      matmul_set_fp16

        str     x22, [x23, #CTX_MMAP_BASE]
        str     x20, [x23, #CTX_MMAP_SIZE]

        // dims from header (u32 -> u64 stores)
        ldr     w9, [x22, #HDR_DIM]
        str     x9, [x23, #CTX_DIM]
        ldr     w9, [x22, #HDR_HIDDEN_DIM]
        str     x9, [x23, #CTX_HIDDEN_DIM]
        ldr     w9, [x22, #HDR_N_LAYERS]
        str     x9, [x23, #CTX_N_LAYERS]
        ldr     w9, [x22, #HDR_N_HEADS]
        str     x9, [x23, #CTX_N_HEADS]
        ldr     w9, [x22, #HDR_N_KV_HEADS]
        str     x9, [x23, #CTX_N_KV_HEADS]
        ldr     w9, [x22, #HDR_HEAD_DIM]
        str     x9, [x23, #CTX_HEAD_DIM]

        ldr     x8, [x23, #CTX_N_HEADS]
        ldr     x9, [x23, #CTX_HEAD_DIM]
        mul     x8, x8, x9
        str     x8, [x23, #CTX_Q_DIM]
        ldr     x8, [x23, #CTX_N_KV_HEADS]
        mul     x8, x8, x9
        str     x8, [x23, #CTX_KV_DIM]

        ldr     w9, [x22, #HDR_VOCAB_SIZE]
        str     x9, [x23, #CTX_VOCAB_SIZE]
        ldr     w9, [x22, #HDR_MAX_SEQ_LEN]
        cbz     x21, model_init.use_hdr_seq
        cmp     x21, x9
        b.hs    model_init.use_hdr_seq
        mov     x9, x21
model_init.use_hdr_seq:
        str     x9, [x23, #CTX_MAX_SEQ]

        ldr     x8, [x22, #HDR_LAYER_STRIDE]
        str     x8, [x23, #CTX_LAYER_STRIDE]
        ldr     w9, [x22, #HDR_HT_MASK]
        str     x9, [x23, #CTX_HT_MASK]
        ldr     w9, [x22, #HDR_EOS_1]
        str     x9, [x23, #CTX_EOS_1]
        ldr     w9, [x22, #HDR_EOS_2]
        str     x9, [x23, #CTX_EOS_2]
        ldr     w9, [x22, #HDR_RMS_EPS]
        str     w9, [x23, #CTX_RMS_EPS]
        ldr     w9, [x22, #HDR_ROPE_THETA]
        str     w9, [x23, #CTX_ROPE_THETA]

        // tokenizer pointers
        ldr     x8, [x22, #HDR_OFF_TOKENIZER]
        add     x8, x8, x22                     // tok base
        ldr     x9, [x8, #TOKH_OFF_B2T]
        add     x9, x9, x8
        str     x9, [x23, #CTX_B2T_PTR]
        ldr     x9, [x8, #TOKH_OFF_OFFSETS]
        add     x9, x9, x8
        str     x9, [x23, #CTX_TOK_OFFS_PTR]
        ldr     x9, [x8, #TOKH_OFF_BYTES]
        add     x9, x9, x8
        str     x9, [x23, #CTX_TOK_BYTES_PTR]
        ldr     x9, [x8, #TOKH_OFF_HT]
        add     x9, x9, x8
        str     x9, [x23, #CTX_HT_PTR]

        ldr     x8, [x22, #HDR_OFF_EMBED]
        add     x8, x8, x22
        str     x8, [x23, #CTX_EMB_PTR]
        ldr     x8, [x22, #HDR_OFF_LAYERS]
        add     x8, x8, x22
        str     x8, [x23, #CTX_LAYERS_PTR]
        ldr     x8, [x22, #HDR_OFF_FINAL_NORM]
        add     x8, x8, x22
        str     x8, [x23, #CTX_FINAL_NORM_PTR]

        // ---- arena size computation (20 activation/KV buffers) ----
        mov     x24, #0                         // running offset
        .macro ALLOC64 slot, size
        add     x24, x24, #63
        and     x24, x24, #-64
        str     x24, [x23, #\slot]
        add     x24, x24, #\size
        .endm

        ldr     x8, [x23, #CTX_DIM]
        lsl     x8, x8, #2                      // dim*4
        ALLOC64 CTX_BUF_X, 0
        add     x24, x24, x8
        ALLOC64 CTX_BUF_XB, 0
        add     x24, x24, x8
        ldr     x8, [x23, #CTX_Q_DIM]
        lsl     x8, x8, #2
        ALLOC64 CTX_BUF_Q, 0
        add     x24, x24, x8
        ldr     x8, [x23, #CTX_KV_DIM]
        lsl     x8, x8, #2
        ALLOC64 CTX_BUF_K, 0
        add     x24, x24, x8
        ALLOC64 CTX_BUF_V, 0
        add     x24, x24, x8
        ldr     x8, [x23, #CTX_Q_DIM]
        lsl     x8, x8, #2
        ALLOC64 CTX_BUF_ATT_OUT, 0
        add     x24, x24, x8
        ldr     x8, [x23, #CTX_N_HEADS]
        ldr     x9, [x23, #CTX_MAX_SEQ]
        mul     x8, x8, x9
        lsl     x8, x8, #2
        ALLOC64 CTX_BUF_ATT_SCR, 0
        add     x24, x24, x8
        ldr     x8, [x23, #CTX_HIDDEN_DIM]
        lsl     x8, x8, #2
        ALLOC64 CTX_BUF_GATE, 0
        add     x24, x24, x8
        ALLOC64 CTX_BUF_UP, 0
        add     x24, x24, x8
        ldr     x8, [x23, #CTX_VOCAB_SIZE]
        lsl     x8, x8, #2
        ALLOC64 CTX_BUF_LOGITS, 0
        add     x24, x24, x8
        ALLOC64 CTX_BUF_PROBS, 0
        add     x24, x24, x8
        // activation Q8 buffers: max_K = max(hidden_dim, q_dim)
        ldr     x8, [x23, #CTX_HIDDEN_DIM]
        ldr     x9, [x23, #CTX_Q_DIM]
        cmp     x8, x9
        b.hs    model_init.kmax_ok
        mov     x8, x9
model_init.kmax_ok:
        ALLOC64 CTX_BUF_XQ, 0
        add     x24, x24, x8
        lsr     x9, x8, #3                      // (max_K/32)*4
        ALLOC64 CTX_BUF_XS, 0
        add     x24, x24, x9
        // rope buffers
        ldr     x8, [x23, #CTX_HEAD_DIM]
        lsl     x8, x8, #2                      // (hd/2)*8
        ALLOC64 CTX_BUF_INV_FREQ, 0
        add     x24, x24, x8
        lsr     x8, x8, #1
        ALLOC64 CTX_BUF_COS, 0
        add     x24, x24, x8
        ALLOC64 CTX_BUF_SIN, 0
        add     x24, x24, x8
        // prompt/gen
        ldr_const x9, sz_prompt_buf
        ALLOC64 CTX_BUF_PROMPT, 0
        add     x24, x24, x9
        ldr_const x9, sz_gen_buf
        ALLOC64 CTX_BUF_GEN, 0
        add     x24, x24, x9
        // KV caches: n_layers * max_seq * kv_dim * 4
        ldr     x8, [x23, #CTX_N_LAYERS]
        ldr     x9, [x23, #CTX_MAX_SEQ]
        mul     x8, x8, x9
        ldr     x9, [x23, #CTX_KV_DIM]
        mul     x8, x8, x9
        lsl     x8, x8, #2
        ALLOC64 CTX_BUF_K_CACHE, 0
        add     x24, x24, x8
        ALLOC64 CTX_BUF_V_CACHE, 0
        add     x24, x24, x8

        add     x24, x24, #63
        and     x24, x24, #-64
        str     x24, [x23, #CTX_ARENA_SIZE]

        mov     x0, x24
        bl      sys_mmap_anon
        tbnz    x0, #63, model_init.err_arena
        str     x0, [x23, #CTX_ARENA_BASE]

        // relocate the 20 consecutive CTX_BUF_* offset slots -> pointers
        add     x9, x23, #CTX_BUF_X
        mov     x10, #20
model_init.reloc_lp:
        ldr     x11, [x9]
        add     x11, x11, x0
        str     x11, [x9], #8
        sub     x10, x10, #1
        cbnz    x10, model_init.reloc_lp

        // precompute FP64 rope inverse frequencies
        ldr     x0, [x23, #CTX_BUF_INV_FREQ]
        ldr     x1, [x23, #CTX_HEAD_DIM]
        ldr     s0, [x23, #CTX_ROPE_THETA]
        bl      init_rope_freqs

        mov     x0, #0                          // success
        b       model_init.ret
model_init.err_arena:
        mov     x0, x22
        mov     x1, x20
        bl      sys_munmap
        mov     x0, #-4
        b       model_init.ret
model_init.bad_hdr:
        mov     x0, x22
        mov     x1, x20
        bl      sys_munmap
        mov     x0, #-3
        b       model_init.ret
model_init.err_mmap:
        mov     x0, #-2
        b       model_init.ret
model_init.err_close:
        mov     x0, x19
        bl      sys_close
model_init.err_open:
        mov     x0, #-1
model_init.ret:
        ldp     x23, x24, [sp, #176]
        ldp     x21, x22, [sp, #160]
        ldp     x19, x20, [sp, #144]
        ldp     x29, x30, [sp], #192
        ret

// ----------------------------------------------------------------------------
// void model_free(void)
// ----------------------------------------------------------------------------
model_free:
        stp     x29, x30, [sp, #-16]!
        adrp    x8, g_ctx
        add     x8, x8, :lo12:g_ctx
        ldr     x0, [x8, #CTX_ARENA_BASE]
        cbz     x0, model_free.unmap_model
        ldr     x1, [x8, #CTX_ARENA_SIZE]
        bl      sys_munmap
model_free.unmap_model:
        // x8 was clobbered by the arena munmap call (syscall wrappers use x8
        // for the syscall number) — reload the ctx address before the second
        // load, exactly like the [sp,#20] gqa_ratio bug: caller-saved regs die
        // across bl.
        adrp    x8, g_ctx
        add     x8, x8, :lo12:g_ctx
        ldr     x0, [x8, #CTX_MMAP_BASE]
        cbz     x0, model_free.done
        ldr     x1, [x8, #CTX_MMAP_SIZE]
        bl      sys_munmap
model_free.done:
        ldp     x29, x30, [sp], #16
        ret

// ----------------------------------------------------------------------------
// void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
// x0=token_id, x1=pos, x2=compute_logits
// Frame 208: locals [16..143] + save x19/x20 @144, x21/x22 @160, x23/x24 @176, x25/x26 @192
// ----------------------------------------------------------------------------
transformer_forward:
        stp     x29, x30, [sp, #-208]!
        stp     x19, x20, [sp, #144]
        stp     x21, x22, [sp, #160]
        stp     x23, x24, [sp, #176]
        stp     x25, x26, [sp, #192]

        str     x1, [sp, #16]                    // pos
        str     x2, [sp, #24]                   // compute_logits
        adrp    x25, g_ctx
        add     x25, x25, :lo12:g_ctx

        // hardening (M4): token_id must be < vocab_size
        ldr     x8, [x25, #CTX_VOCAB_SIZE]
        cmp     x0, x8
        b.hs    transformer_forward.done

        // att_scale = 1/sqrt(head_dim); gqa_ratio = n_heads/n_kv_heads
        ldr     x8, [x25, #CTX_HEAD_DIM]
        ucvtf   s0, x8
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s1, s1, s0
        str     s1, [sp, #128]
        ldr     x8, [x25, #CTX_N_HEADS]
        ldr     x9, [x25, #CTX_N_KV_HEADS]
        udiv    x9, x8, x9
        str     w9, [sp, #132]

        // 1. embedding lookup (dequant row token_id)
        ldr     x8, [x25, #CTX_DIM]
        ldr     w9, [x25, #CTX_SCALE_SHIFT]
        lsr     x10, x8, x9
        add     x10, x10, x8                    // emb row stride
        mul     x0, x0, x10
        ldr     x11, [x25, #CTX_EMB_PTR]
        add     x0, x0, x11
        ldr     x1, [x25, #CTX_BUF_X]
        mov     x2, x8
        bl      dequant_row_q8_0
        PROF_LAP P_EMBED

        // 2. rope cos/sin for this position (shared by all layers)
        ldr     x0, [x25, #CTX_BUF_COS]
        ldr     x1, [x25, #CTX_BUF_SIN]
        ldr     x2, [x25, #CTX_BUF_INV_FREQ]
        ldr     x3, [x25, #CTX_HEAD_DIM]
        lsr     x3, x3, #1
        ldr     x4, [sp, #16]
        bl      compute_rope_cs
        PROF_LAP P_ROPECS

        // 3. layer loop
        str     xzr, [sp, #32]                  // l = 0
transformer_forward.layer_lp:
        ldr     x8, [sp, #32]
        ldr     x9, [x25, #CTX_N_LAYERS]
        cmp     x8, x9
        b.hs    transformer_forward.layers_done

        // 11 layer tensor pointers
        ldr     x9, [x25, #CTX_LAYER_STRIDE]
        mul     x8, x8, x9
        ldr     x10, [x25, #CTX_LAYERS_PTR]
        add     x10, x10, x8
        str     x10, [sp, #40]                  // in_norm
        ldr     x8, [x25, #CTX_DIM]
        lsl     x8, x8, #2
        add     x10, x10, x8
        str     x10, [sp, #48]                  // q_norm
        ldr     x8, [x25, #CTX_HEAD_DIM]
        lsl     x8, x8, #2
        add     x10, x10, x8
        str     x10, [sp, #56]                  // k_norm
        add     x10, x10, x8
        str     x10, [sp, #64]                  // post_norm
        ldr     x8, [x25, #CTX_DIM]
        lsl     x8, x8, #2
        add     x10, x10, x8
        // row strides
        ldr     w9, [x25, #CTX_SCALE_SHIFT]
        ldr     x20, [x25, #CTX_DIM]
        mov     x11, x20
        lsr     x11, x11, x9
        add     x20, x20, x11                   // x20 = dim_stride
        ALIGN64 x10
        str     x10, [sp, #72]                  // q_proj
        ldr     x8, [x25, #CTX_Q_DIM]
        mul     x8, x8, x20
        add     x10, x10, x8
        ALIGN64 x10
        str     x10, [sp, #80]                  // k_proj
        ldr     x8, [x25, #CTX_KV_DIM]
        mul     x11, x8, x20                    // x11 = kv rows size
        add     x10, x10, x11
        ALIGN64 x10
        str     x10, [sp, #88]                  // v_proj
        add     x10, x10, x11
        ALIGN64 x10
        str     x10, [sp, #96]                  // o_proj
        // o_proj is [dim, q_dim]: total bytes = dim * q_dim_stride
        ldr     w9, [x25, #CTX_SCALE_SHIFT]
        ldr     x21, [x25, #CTX_Q_DIM]
        mov     x11, x21
        lsr     x11, x11, x9
        add     x21, x21, x11                   // q_dim_stride
        ldr     x11, [x25, #CTX_DIM]
        mul     x21, x21, x11
        add     x10, x10, x21
        ALIGN64 x10
        str     x10, [sp, #104]                  // gate_proj
        ldr     x8, [x25, #CTX_HIDDEN_DIM]
        mul     x8, x8, x20
        add     x10, x10, x8
        ALIGN64 x10
        str     x10, [sp, #112]                  // up_proj
        add     x10, x10, x8
        ALIGN64 x10
        str     x10, [sp, #120]                 // down_proj

        // 3a. input RMSNorm
        ldr     x0, [x25, #CTX_BUF_XB]
        ldr     x1, [x25, #CTX_BUF_X]
        ldr     x2, [sp, #40]
        ldr     x3, [x25, #CTX_DIM]
        ldr     s0, [x25, #CTX_RMS_EPS]
        bl      rmsnorm
        PROF_LAP P_INNORM

        // 3b. fused Q+K+V projection: M = q_dim + 2*kv_dim, K = dim
        ldr     x0, [sp, #72]
        ldr     x1, [x25, #CTX_BUF_XB]
        ldr     x2, [x25, #CTX_BUF_Q]
        ldr     x3, [x25, #CTX_Q_DIM]
        ldr     x4, [x25, #CTX_KV_DIM]
        add     x3, x3, x4
        add     x3, x3, x4
        ldr     x4, [x25, #CTX_DIM]
        bl      tp_matmul_q8_0
        PROF_LAP P_QKV

        // 3c. QK-norm per head (in-place)
        ldr     x20, [x25, #CTX_BUF_Q]
        ldr     x21, [x25, #CTX_N_HEADS]
        ldr     x22, [x25, #CTX_HEAD_DIM]
        lsl     x22, x22, #2                    // head_bytes
transformer_forward.qnorm_lp:
        mov     x0, x20
        mov     x1, x20
        ldr     x2, [sp, #48]
        ldr     x3, [x25, #CTX_HEAD_DIM]
        ldr     s0, [x25, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x20, x20, x22
        sub     x21, x21, #1
        cbnz    x21, transformer_forward.qnorm_lp
        ldr     x20, [x25, #CTX_BUF_K]
        ldr     x21, [x25, #CTX_N_KV_HEADS]
transformer_forward.knorm_lp:
        mov     x0, x20
        mov     x1, x20
        ldr     x2, [sp, #56]
        ldr     x3, [x25, #CTX_HEAD_DIM]
        ldr     s0, [x25, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x20, x20, x22
        sub     x21, x21, #1
        cbnz    x21, transformer_forward.knorm_lp
        PROF_LAP P_QKNORM

        // 3d. split-half RoPE on Q and K
        ldr     x0, [x25, #CTX_BUF_Q]
        ldr     x1, [x25, #CTX_BUF_COS]
        ldr     x2, [x25, #CTX_BUF_SIN]
        ldr     x3, [x25, #CTX_N_HEADS]
        ldr     x4, [x25, #CTX_HEAD_DIM]
        bl      rope_apply
        ldr     x0, [x25, #CTX_BUF_K]
        ldr     x1, [x25, #CTX_BUF_COS]
        ldr     x2, [x25, #CTX_BUF_SIN]
        ldr     x3, [x25, #CTX_N_KV_HEADS]
        ldr     x4, [x25, #CTX_HEAD_DIM]
        bl      rope_apply
        PROF_LAP P_ROPE

        // 3e. KV-cache store (head-major: cache[l, kv_h, pos, head_dim])
        ldr     x8, [sp, #32]                   // l
        ldr     x9, [x25, #CTX_MAX_SEQ]
        mul     x8, x8, x9
        ldr     x9, [x25, #CTX_KV_DIM]
        mul     x8, x8, x9
        lsl     x8, x8, #2
        str     x8, [sp, #136]                  // layer_kv_base bytes
        ldr     x22, [x25, #CTX_HEAD_DIM]
        lsl     x22, x22, #2                    // head_bytes
        ldr     x23, [x25, #CTX_MAX_SEQ]
        mul     x23, x23, x22                   // kv_head_stride
        ldr     x10, [sp, #16]                   // pos
        mul     x10, x10, x22                   // pos_off
        add     x8, x8, x10

        ldr     x0, [x25, #CTX_BUF_K_CACHE]
        add     x0, x0, x8
        ldr     x2, [x25, #CTX_BUF_V_CACHE]
        add     x2, x2, x8
        ldr     x1, [x25, #CTX_BUF_K]
        ldr     x3, [x25, #CTX_BUF_V]
        mov     x4, x23                         // kv_head_stride
        mov     x5, x22                         // head_bytes
        ldr     x6, [x25, #CTX_N_KV_HEADS]
transformer_forward.kv_head_lp:
        mov     x9, #0
transformer_forward.kv_copy_lp:
        cmp     x9, x5
        b.hs    transformer_forward.kv_head_next
        ldr     q0, [x1, x9]
        ldr     q1, [x3, x9]
        str     q0, [x0, x9]
        str     q1, [x2, x9]
        add     x9, x9, #16
        b       transformer_forward.kv_copy_lp
transformer_forward.kv_head_next:
        add     x1, x1, x5
        add     x3, x3, x5
        add     x0, x0, x4
        add     x2, x2, x4
        sub     x6, x6, #1
        cbnz    x6, transformer_forward.kv_head_lp

        // 3f. parallel GQA attention: packed = (gqa_ratio << 32) | att_scale_bits
        PROF_LAP P_KVCOPY               // lap BEFORE any arg loads: clobbers x0-x4
        ldr     x0, [sp, #136]
        ldr     x1, [sp, #16]                    // pos
        ldr     w2, [sp, #132]                  // gqa_ratio
        lsl     x2, x2, #32
        ldr     w3, [sp, #128]                  // att_scale bits
        orr     x2, x2, x3
        ldr     x3, [x25, #CTX_N_HEADS]
        bl      tp_gqa_attn
        PROF_LAP P_ATTN

        // 3g. o_proj + residual
        ldr     x0, [sp, #96]
        ldr     x1, [x25, #CTX_BUF_ATT_OUT]
        ldr     x2, [x25, #CTX_BUF_XB]
        ldr     x3, [x25, #CTX_DIM]
        ldr     x4, [x25, #CTX_Q_DIM]
        bl      tp_matmul_q8_0
        ldr     x0, [x25, #CTX_BUF_X]
        ldr     x1, [x25, #CTX_BUF_XB]
        ldr     x2, [x25, #CTX_DIM]
        bl      vec_add
        PROF_LAP P_OPROJ

        // 3h. post-norm + fused gate/up + SwiGLU + down + residual
        ldr     x0, [x25, #CTX_BUF_XB]
        ldr     x1, [x25, #CTX_BUF_X]
        ldr     x2, [sp, #64]
        ldr     x3, [x25, #CTX_DIM]
        ldr     s0, [x25, #CTX_RMS_EPS]
        bl      rmsnorm
        PROF_LAP P_POSTNORM
        ldr     x0, [sp, #104]
        ldr     x1, [x25, #CTX_BUF_XB]
        ldr     x2, [x25, #CTX_BUF_GATE]
        ldr     x3, [x25, #CTX_HIDDEN_DIM]
        add     x3, x3, x3
        ldr     x4, [x25, #CTX_DIM]
        bl      tp_matmul_q8_0
        PROF_LAP P_GATEUP
        ldr     x0, [x25, #CTX_BUF_GATE]
        ldr     x1, [x25, #CTX_BUF_UP]
        ldr     x2, [x25, #CTX_HIDDEN_DIM]
        bl      silu_mul
        PROF_LAP P_SILU
        ldr     x0, [sp, #120]
        ldr     x1, [x25, #CTX_BUF_GATE]
        ldr     x2, [x25, #CTX_BUF_XB]
        ldr     x3, [x25, #CTX_DIM]
        ldr     x4, [x25, #CTX_HIDDEN_DIM]
        bl      tp_matmul_q8_0
        ldr     x0, [x25, #CTX_BUF_X]
        ldr     x1, [x25, #CTX_BUF_XB]
        ldr     x2, [x25, #CTX_DIM]
        bl      vec_add
        PROF_LAP P_DOWN

        ldr     x8, [sp, #32]
        add     x8, x8, #1
        str     x8, [sp, #32]
        b       transformer_forward.layer_lp

transformer_forward.layers_done:
        ldr     x8, [sp, #24]
        cbz     x8, transformer_forward.done

        // 4. final RMSNorm + tied LM head
        ldr     x0, [x25, #CTX_BUF_X]
        ldr     x1, [x25, #CTX_BUF_X]
        ldr     x2, [x25, #CTX_FINAL_NORM_PTR]
        ldr     x3, [x25, #CTX_DIM]
        ldr     s0, [x25, #CTX_RMS_EPS]
        bl      rmsnorm
        PROF_LAP P_FINALNORM
        ldr     x0, [x25, #CTX_EMB_PTR]
        ldr     x1, [x25, #CTX_BUF_X]
        ldr     x2, [x25, #CTX_BUF_LOGITS]
        ldr     x3, [x25, #CTX_VOCAB_SIZE]
        ldr     x4, [x25, #CTX_DIM]
        bl      tp_matmul_q8_0
        PROF_LAP P_LMHEAD

transformer_forward.done:
        ldp     x25, x26, [sp, #192]
        ldp     x23, x24, [sp, #176]
        ldp     x21, x22, [sp, #160]
        ldp     x19, x20, [sp, #144]
        ldp     x29, x30, [sp], #208
        ret

// ----------------------------------------------------------------------------
// void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                     uint64 h0, uint64 h1)
// x0=layer_kv_base, x1=pos, x2=(gqa_ratio<<32)|att_scale_bits, x3=h0, x4=h1
// Frame 112: locals [0..40] + save x19/x30@48, x20/x21@64, x22/x23@80, x24/x25@96
// ----------------------------------------------------------------------------
gqa_attn_range:
        // NOTE: x29/x30 are saved at [sp+0/8] — locals MUST start at sp+16
        // (storing a local at sp+0 would overwrite the saved return address,
        // exactly like the fstat/statbuf bug — SIGSEGV at garbage PC).
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #48]
        stp     x21, x22, [sp, #64]
        stp     x23, x24, [sp, #80]
        stp     x25, x26, [sp, #96]

        str     x0, [sp, #16]                   // layer_kv_base
        str     x1, [sp, #24]                   // pos
        str     w2, [sp, #32]                   // att_scale bits
        lsr     x2, x2, #32
        str     w2, [sp, #36]                   // gqa_ratio
        str     x4, [sp, #40]                   // h1

        adrp    x25, g_ctx
        add     x25, x25, :lo12:g_ctx
        ldr     x22, [x25, #CTX_HEAD_DIM]
        lsl     x22, x22, #2                    // head_bytes
        ldr     x8, [x25, #CTX_MAX_SEQ]
        mul     x23, x8, x22                    // kv_head_stride

        mov     x19, x3                         // h = h0
gqa_attn_range.h_lp:
        ldr     x8, [sp, #40]
        cmp     x19, x8
        b.hs    gqa_attn_range.h_done

        // kv_h = h / gqa_ratio; r13 = layer_kv_base + kv_h * kv_head_stride
        // NOTE: gqa_ratio lives at [sp,#36]; [sp,#20] is the HIGH HALF of the
        // 8-byte layer_kv_base slot — for any layer > 0 it is 0, making udiv
        // return 0 and every head read kv head 0's K rows.
        ldr     w8, [sp, #36]
        udiv    x9, x19, x8                     // kv_h
        mul     x9, x9, x23
        ldr     x10, [sp, #16]
        add     x9, x9, x10                     // x9 = kv row base (per kv_h)
        // q_head = buf_q + h * head_bytes
        mul     x10, x19, x22
        ldr     x20, [x25, #CTX_BUF_Q]
        add     x20, x20, x10                   // x20 = q_head (callee-saved across bl)
        // private scores: buf_att_scr + h * max_seq * 4
        ldr     x10, [x25, #CTX_MAX_SEQ]
        mul     x10, x19, x10
        lsl     x10, x10, #2
        ldr     x13, [x25, #CTX_BUF_ATT_SCR]
        add     x21, x13, x10                   // x21 = scores ptr (callee-saved across bl)

        // scores[0..pos]
        ldr     x24, [x25, #CTX_BUF_K_CACHE]
        add     x24, x24, x9                    // x24 = k ptr for t=0 (callee-saved across bl)
        mov     x26, #0                         // x26 = t (callee-saved across bl)
gqa_attn_range.sc_lp:
        ldr     x8, [sp, #24]
        cmp     x26, x8
        b.hi    gqa_attn_range.sc_done
        mov     x0, x20                         // q_head
        mov     x1, x24                         // k vec
        ldr     x2, [x25, #CTX_HEAD_DIM]
        bl      dot_f32
        ldr     s2, [sp, #32]
        fmul    s0, s0, s2
        str     s0, [x21, x26, lsl #2]
        add     x24, x24, x22                   // +512B contiguous
        add     x26, x26, #1
        b       gqa_attn_range.sc_lp

gqa_attn_range.sc_done:
        mov     x0, x21                         // scores
        ldr     x1, [sp, #24]
        add     x1, x1, #1                      // len = pos + 1
        bl      softmax

        // zero att_head = buf_att_out + h * head_bytes
        mul     x10, x19, x22
        ldr     x20, [x25, #CTX_BUF_ATT_OUT]
        add     x20, x20, x10                   // x20 = att_head (callee-saved across bl)
        movi    v0.4s, #0
        // x9 still holds the kv row base here — using it as the zero-loop
        // counter would store zeros up to 7 MB past att_out (arena smash!).
        mov     x10, #0
gqa_attn_range.z_lp:
        cmp     x10, x22
        b.hs    gqa_attn_range.v_acc
        str     q0, [x20, x10]
        add     x10, x10, #16
        b       gqa_attn_range.z_lp

gqa_attn_range.v_acc:
        // NOTE: x9 was clobbered by the z_lp zero loop — recompute the V row
        // base from scratch (kv_h = h / gqa_ratio, × kv_head_stride + the
        // per-layer cache base). Missing layer_kv_base here made every layer
        // > 0 accumulate layer 0's V rows (layer 0 passed by luck: base == 0).
        ldr     w8, [sp, #36]                   // gqa_ratio
        udiv    x9, x19, x8                     // kv_h
        mul     x9, x9, x23                     // × kv_head_stride
        ldr     x10, [sp, #16]                  // layer_kv_base
        add     x9, x9, x10
        ldr     x24, [x25, #CTX_BUF_V_CACHE]
        add     x24, x24, x9                    // x24 = v ptr (callee-saved across bl)
        mov     x26, #0                         // x26 = t (callee-saved across bl)
gqa_attn_range.v_lp:
        ldr     x8, [sp, #24]
        cmp     x26, x8
        b.hi    gqa_attn_range.h_next
        ldr     s0, [x21, x26, lsl #2]          // prob[t]
        mov     x0, x20                         // att_head
        mov     x1, x24                         // v vec
        ldr     x2, [x25, #CTX_HEAD_DIM]
        bl      saxpy_f32
        add     x24, x24, x22
        add     x26, x26, #1
        b       gqa_attn_range.v_lp

gqa_attn_range.h_next:
        add     x19, x19, #1
        b       gqa_attn_range.h_lp

gqa_attn_range.h_done:
        ldp     x25, x26, [sp, #96]
        ldp     x23, x24, [sp, #80]
        ldp     x21, x22, [sp, #64]
        ldp     x19, x20, [sp, #48]
        ldp     x29, x30, [sp], #112
        ret

// ----------------------------------------------------------------------------
        .section .rodata
        .balign 8
sz_prompt_buf:  .quad MAX_PROMPT_TOKENS * 4
sz_gen_buf:     .quad MAX_GEN_TOKENS * 4

        .bss
        .balign 64
        .global g_ctx
g_ctx:          .space CTX_SIZE
