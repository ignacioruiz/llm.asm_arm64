// ============================================================================
// aarch64/transformer.s — Full Qwen3-0.6B forward pass & model loader.
// Port of shared/transformer.asm with exhaustive overflow-safe model_check,
// precomputed layer pointer table (CTX_LAYER_TAB), and ELF metadata hygiene.
// ============================================================================
        .arch   armv8.2-a+dotprod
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
        .extern repack_q8_0_to_q8il
        .extern tp_matmul_q8_0
        .extern tp_matmul_q8il
        .extern tp_matmul_q8b
        .extern tp_gqa_attn

        .text

        .global g_ctx
        .global model_init
        .global model_prepare_fast
        .ifdef PROF_ENABLED
        .extern prof_lap
        .endif

        .global model_free
        .global transformer_forward
        .global transformer_prefill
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
// Frame: 208 = x29/x30 @0, scratch(128: statbuf then 10 rel layer offs) @16,
//              x19-x26 @144..200
// ----------------------------------------------------------------------------
        .type   model_init, %function
model_init:
        stp     x29, x30, [sp, #-208]!
        mov     x29, sp
        stp     x19, x20, [sp, #144]
        stp     x21, x22, [sp, #160]
        stp     x23, x24, [sp, #176]
        stp     x25, x26, [sp, #192]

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
        tbnz    x20, #63, model_init.err_close

        mov     x0, x20                         // size
        mov     x1, x19                         // fd
        bl      sys_mmap_file
        mov     x22, x0                         // mmap base
        mov     x0, x19
        bl      sys_close
        tbnz    x22, #63, model_init.err_mmap

        // ---- exhaustive model_check (64-bit unsigned overflow-safe) ----
        // After sys_close, x19 is free (used for is_fp16); x25 = bound_size,
        // x26 = tok_bytes_avail. All checks run before mutating g_ctx.
        cmp     x20, #128
        b.lo    model_init.bad_hdr
        ldr     x25, [x22, #HDR_FILE_SIZE]
        cmp     x25, #128
        b.lo    model_init.bad_hdr
        cmp     x25, x20
        b.hi    model_init.bad_hdr

        ldr     w3, [x22, #HDR_MAGIC]
        mov     w4, #(ASMBIN_MAGIC & 0xFFFF)
        movk    w4, #(ASMBIN_MAGIC >> 16), lsl #16
        cmp     w3, w4
        b.ne    model_init.bad_hdr
        ldr     w3, [x22, #HDR_VERSION]
        cmp     w3, #ASMBIN_VERSION
        b.eq    model_init.ver_ok
        cmp     w3, #ASMBIN_VERSION_V2
        b.ne    model_init.bad_hdr
model_init.ver_ok:
        // Validate all 8 dimensions + ht_mask
        ldr     w4, [x22, #HDR_DIM]             // x4 = dim
        cbz     x4, model_init.bad_hdr
        tst     x4, #31
        b.ne    model_init.bad_hdr
        cmp     x4, #Q8_MAX_K
        b.hi    model_init.bad_hdr

        ldr     w5, [x22, #HDR_HIDDEN_DIM]      // x5 = hidden_dim
        cbz     x5, model_init.bad_hdr
        tst     x5, #31
        b.ne    model_init.bad_hdr
        cmp     x5, #Q8_MAX_K
        b.hi    model_init.bad_hdr

        ldr     w6, [x22, #HDR_N_LAYERS]        // x6 = n_layers
        cbz     x6, model_init.bad_hdr
        cmp     x6, #MAX_LAYERS
        b.hi    model_init.bad_hdr

        ldr     w7, [x22, #HDR_N_HEADS]         // x7 = n_heads
        cbz     x7, model_init.bad_hdr
        ldr     w8, [x22, #HDR_N_KV_HEADS]      // x8 = n_kv_heads
        cbz     x8, model_init.bad_hdr
        cmp     x7, x8
        b.lo    model_init.bad_hdr
        udiv    x9, x7, x8
        msub    x9, x9, x8, x7
        cbnz    x9, model_init.bad_hdr

        ldr     w9, [x22, #HDR_HEAD_DIM]        // x9 = head_dim
        cbz     x9, model_init.bad_hdr
        tst     x9, #31
        b.ne    model_init.bad_hdr

        mul     x10, x7, x9                     // x10 = q_dim (64-bit safe u32*u32)
        cmp     x10, #Q8_MAX_K
        b.hi    model_init.bad_hdr
        mul     x11, x8, x9                     // x11 = kv_dim (<= q_dim <= Q8_MAX_K)

        ldr     w12, [x22, #HDR_VOCAB_SIZE]     // x12 = vocab_size
        cbz     x12, model_init.bad_hdr
        mov     w13, #0xFFFF
        movk    w13, #0x1FFF, lsl #16           // 0x1FFFFFFF
        cmp     x12, x13
        b.hi    model_init.bad_hdr

        ldr     w13, [x22, #HDR_MAX_SEQ_LEN]
        cbz     x13, model_init.bad_hdr

        ldr     w14, [x22, #HDR_HT_MASK]        // x14 = ht_mask
        cbz     x14, model_init.bad_hdr
        add     x15, x14, #1
        tst     x14, x15
        b.ne    model_init.bad_hdr
        mov     w15, #0xFFFF
        movk    w15, #0x00FF, lsl #16           // 0x00FFFFFF
        cmp     x14, x15
        b.hi    model_init.bad_hdr

        // scale mode: is_fp16 = (version >= 2) || ((flags & HDR_FLAG_FP16_SCALES) != 0)
        mov     w19, #0
        cmp     w3, #ASMBIN_VERSION_V2
        b.hs    model_init.chk_fp16
        ldr     w15, [x22, #HDR_FLAGS]
        tst     w15, #HDR_FLAG_FP16_SCALES
        b.eq    model_init.chk_scale_done
model_init.chk_fp16:
        mov     w19, #1
model_init.chk_scale_done:
        add     w17, w19, #3                    // scale_shift = 3 (fp32) or 4 (fp16)
        lsr     x0, x4, x17
        add     x0, x4, x0                      // x0 = dim_stride
        lsr     x1, x10, x17
        add     x1, x10, x1                     // x1 = q_dim_stride
        lsr     x2, x5, x17
        add     x2, x5, x2                      // x2 = hidden_stride

        // Embed section bounds: off_embed <= bound_size && dim_stride <= rem / vocab_size
        ldr     x3, [x22, #HDR_OFF_EMBED]
        cmp     x3, x25
        b.hi    model_init.bad_hdr
        sub     x14, x25, x3
        udiv    x15, x14, x12
        cmp     x0, x15
        b.hi    model_init.bad_hdr

        // Layers: compute exact relative tensor offsets (saved to [sp, #16..#88])
        // and computed_layer_bytes; verify fused Q+K+V and gate+up contiguity.
        lsl     x14, x4, #2                     // dim * 4 -> rel_q_norm
        str     x14, [sp, #16]
        lsl     x15, x9, #2                     // head_dim * 4
        add     x13, x14, x15                   // rel_k_norm
        str     x13, [sp, #24]
        add     x13, x13, x15                   // rel_post_norm
        str     x13, [sp, #32]
        add     x13, x13, x14                   // + dim * 4
        ALIGN64 x13
        str     x13, [sp, #40]                  // rel_q_proj
        mul     x14, x10, x0                    // q_dim * dim_stride
        tst     x14, #63
        b.ne    model_init.bad_hdr
        add     x13, x13, x14
        ALIGN64 x13
        str     x13, [sp, #48]                  // rel_k_proj
        mul     x14, x11, x0                    // kv_dim * dim_stride
        tst     x14, #63
        b.ne    model_init.bad_hdr
        add     x13, x13, x14
        ALIGN64 x13
        str     x13, [sp, #56]                  // rel_v_proj
        add     x13, x13, x14                   // + kv_dim * dim_stride
        ALIGN64 x13
        str     x13, [sp, #64]                  // rel_o_proj
        mul     x14, x4, x1                     // dim * q_dim_stride
        add     x13, x13, x14
        ALIGN64 x13
        str     x13, [sp, #72]                  // rel_gate_proj
        mul     x14, x5, x0                     // hidden_dim * dim_stride
        tst     x14, #63
        b.ne    model_init.bad_hdr
        add     x13, x13, x14
        ALIGN64 x13
        str     x13, [sp, #80]                  // rel_up_proj
        add     x13, x13, x14                   // + hidden_dim * dim_stride
        ALIGN64 x13
        str     x13, [sp, #88]                  // rel_down_proj
        mul     x14, x4, x2                     // dim * hidden_stride
        add     x13, x13, x14
        ALIGN64 x13                             // x13 = computed_layer_bytes

        ldr     x14, [x22, #HDR_LAYER_STRIDE]
        cmp     x14, x13
        b.lo    model_init.bad_hdr
        ldr     x15, [x22, #HDR_OFF_LAYERS]
        cmp     x15, x25
        b.hi    model_init.bad_hdr
        sub     x16, x25, x15
        udiv    x16, x16, x6
        cmp     x14, x16
        b.hi    model_init.bad_hdr

        // Final norm bounds: off_final_norm <= bound_size && dim*4 <= rem
        ldr     x14, [x22, #HDR_OFF_FINAL_NORM]
        cmp     x14, x25
        b.hi    model_init.bad_hdr
        sub     x15, x25, x14
        lsl     x16, x4, #2
        cmp     x16, x15
        b.hi    model_init.bad_hdr

        // Tokenizer section bounds + structural validation
        ldr     x8, [x22, #HDR_OFF_TOKENIZER]
        cmp     x8, x25
        b.hi    model_init.bad_hdr
        sub     x9, x25, x8                     // x9 = tok_avail
        cmp     x9, #32
        b.lo    model_init.bad_hdr
        add     x8, x22, x8                     // x8 = tok_base

        // byte_to_tok[0..255]: fits & every entry is < vocab_size or 0xFFFFFFFF (-1)
        ldr     x10, [x8, #TOKH_OFF_B2T]
        cmp     x10, x9
        b.hi    model_init.bad_hdr
        sub     x11, x9, x10
        cmp     x11, #1024
        b.lo    model_init.bad_hdr
        add     x10, x8, x10                    // b2t_ptr
        mov     x13, #0
model_init.chk_b2t_lp:
        ldr     w14, [x10, x13, lsl #2]
        cmp     w14, #-1
        b.eq    model_init.chk_b2t_next
        cmp     x14, x12                        // w14 zero-extended; x12 = vocab_size
        b.hs    model_init.bad_hdr
model_init.chk_b2t_next:
        add     x13, x13, #1
        cmp     x13, #256
        b.lo    model_init.chk_b2t_lp

        // tok_offs[0..vocab_size] & tok_bytes bounds
        ldr     x10, [x8, #TOKH_OFF_OFFSETS]
        cmp     x10, x9
        b.hi    model_init.bad_hdr
        sub     x11, x9, x10
        add     x13, x12, #1
        lsl     x13, x13, #2                    // (vocab_size + 1) * 4
        cmp     x13, x11
        b.hi    model_init.bad_hdr
        add     x10, x8, x10                    // tok_offs_ptr

        ldr     x11, [x8, #TOKH_OFF_BYTES]
        cmp     x11, x9
        b.hi    model_init.bad_hdr
        sub     x26, x9, x11                    // x26 = tok_bytes_avail

        // Monotonic tok_offs[0..vocab_size] and final offs[vocab_size] <= tok_bytes_avail
        ldr     w14, [x10]                      // prev = offs[0]
        add     x11, x10, #4                    // &offs[1]
        mov     x13, x12                        // count = vocab_size
model_init.chk_offs_lp:
        ldr     w15, [x11], #4
        cmp     w14, w15
        b.hi    model_init.bad_hdr
        mov     w14, w15
        sub     x13, x13, #1
        cbnz    x13, model_init.chk_offs_lp
        cmp     x14, x26                        // w14 zero-extended into x14
        b.hi    model_init.bad_hdr

        // Merge HT bounds & entry validation
        ldr     w14, [x22, #HDR_HT_MASK]
        add     x14, x14, #1                    // ht_slots
        lsl     x15, x14, #4                    // ht_bytes = ht_slots << 4
        ldr     x10, [x8, #TOKH_OFF_HT]
        cmp     x10, x9
        b.hi    model_init.bad_hdr
        sub     x11, x9, x10
        cmp     x15, x11
        b.hi    model_init.bad_hdr
        add     x10, x8, x10                    // ht_ptr
        mov     w11, #0                         // has_empty = 0
model_init.chk_ht_lp:
        ldp     x15, x16, [x10], #16            // x15=key, x16=(rank<<32)|merged_id
        lsr     x17, x16, #32                   // rank
        cmp     w17, #-1                        // HT_EMPTY_RANK (0xFFFFFFFF)
        b.ne    model_init.chk_ht_used
        mov     w11, #1                         // has_empty = 1
        b       model_init.chk_ht_next
model_init.chk_ht_used:
        mov     w16, w16                        // merged_id (zero-extended to x16)
        cmp     x16, x12
        b.hs    model_init.bad_hdr
        mov     w17, w15                        // key_lo (zero-extended to x17)
        cmp     x17, x12
        b.hs    model_init.bad_hdr
        lsr     x17, x15, #32                   // key_hi
        cmp     x17, x12
        b.hs    model_init.bad_hdr
model_init.chk_ht_next:
        sub     x14, x14, #1
        cbnz    x14, model_init.chk_ht_lp
        cbz     w11, model_init.bad_hdr         // full HT would spin forever on lookup

        // ---- all validations passed: populate g_ctx ----
        adrp    x23, g_ctx
        add     x23, x23, :lo12:g_ctx           // x23 = g_ctx (through init)

        // Ensure --fast state starts clean (exact mode / re-init safety)
        stp     xzr, xzr, [x23, #CTX_IL_BASE]   // CTX_IL_BASE, CTX_IL_SIZE
        stp     xzr, xzr, [x23, #CTX_EMB_IL_PTR]// CTX_EMB_IL_PTR, CTX_BUF_BX
        stp     xzr, xzr, [x23, #CTX_BUF_BXB]   // CTX_BUF_BXB, CTX_BUF_BQ
        stp     xzr, xzr, [x23, #CTX_BUF_BATT]  // CTX_BUF_BATT, CTX_BUF_BGATE
        stp     xzr, xzr, [x23, #CTX_BUF_BCOS]  // CTX_BUF_BCOS, CTX_BUF_BSIN

        str     w19, [x23, #CTX_FP16_SCALES]
        add     w10, w19, #3                    // 3 (fp32) / 4 (fp16)
        str     w10, [x23, #CTX_SCALE_SHIFT]
        mov     w0, w19                         // 0/1 flag (w0 zero-extends x0)
        bl      matmul_set_fp16

        str     x22, [x23, #CTX_MMAP_BASE]
        str     x20, [x23, #CTX_MMAP_SIZE]
        str     x26, [x23, #CTX_TOK_BYTES_LEN]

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
        ldr     w9, [x22, #HDR_FLAGS]
        str     w9, [x23, #CTX_FLAGS]

        // special token IDs in g_ctx
        mov     w9, #(TOK_IM_START & 0xFFFF)
        movk    w9, #(TOK_IM_START >> 16), lsl #16
        str     w9, [x23, #CTX_TOK_IM_START]
        ldr     w9, [x22, #HDR_EOS_1]
        cbnz    w9, model_init.tok_im_end_ok
        mov     w9, #(TOK_IM_END & 0xFFFF)
        movk    w9, #(TOK_IM_END >> 16), lsl #16
model_init.tok_im_end_ok:
        str     w9, [x23, #CTX_TOK_IM_END]
        mov     w9, #(TOK_THINK_START & 0xFFFF)
        movk    w9, #(TOK_THINK_START >> 16), lsl #16
        str     w9, [x23, #CTX_TOK_THINK_START]
        mov     w9, #(TOK_THINK_END & 0xFFFF)
        movk    w9, #(TOK_THINK_END >> 16), lsl #16
        str     w9, [x23, #CTX_TOK_THINK_END]
        mov     w9, #TOK_USER
        str     w9, [x23, #CTX_TOK_USER]
        mov     w9, #(TOK_ASSISTANT & 0xFFFF)
        movk    w9, #(TOK_ASSISTANT >> 16), lsl #16
        str     w9, [x23, #CTX_TOK_ASSISTANT]
        mov     w9, #TOK_NL
        str     w9, [x23, #CTX_TOK_NL]
        mov     w9, #TOK_NL2
        str     w9, [x23, #CTX_TOK_NL2]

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
        // activation Q8 buffers: max_K = max(dim, hidden_dim, q_dim)
        ldr     x8, [x23, #CTX_HIDDEN_DIM]
        ldr     x9, [x23, #CTX_Q_DIM]
        cmp     x8, x9
        csel    x8, x8, x9, hs
        ldr     x9, [x23, #CTX_DIM]
        cmp     x8, x9
        csel    x8, x8, x9, hs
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
        // precomputed layer pointer table: n_layers * LTAB_STRIDE (64B aligned)
        ldr     x8, [x23, #CTX_N_LAYERS]
        lsl     x8, x8, #LTAB_SHIFT
        ALLOC64 CTX_LAYER_TAB, 0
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
        // relocate CTX_LAYER_TAB
        ldr     x11, [x23, #CTX_LAYER_TAB]
        add     x11, x11, x0
        str     x11, [x23, #CTX_LAYER_TAB]

        // populate precomputed layer pointer table (0..n_layers-1)
        ldr     x8, [x23, #CTX_LAYERS_PTR]
        mov     x9, x11                         // CTX_LAYER_TAB
        ldr     x10, [x23, #CTX_N_LAYERS]
        ldr     x11, [x23, #CTX_LAYER_STRIDE]
model_init.ltab_lp:
        str     x8, [x9, #LTAB_IN_NORM]
        ldp     x12, x13, [sp, #16]             // rel_q_norm, rel_k_norm
        add     x12, x8, x12
        add     x13, x8, x13
        stp     x12, x13, [x9, #LTAB_Q_NORM]
        ldp     x12, x13, [sp, #32]             // rel_post_norm, rel_q_proj
        add     x12, x8, x12
        add     x13, x8, x13
        stp     x12, x13, [x9, #LTAB_POST_NORM]
        ldp     x12, x13, [sp, #48]             // rel_k_proj, rel_v_proj
        add     x12, x8, x12
        add     x13, x8, x13
        stp     x12, x13, [x9, #LTAB_K_PROJ]
        ldp     x12, x13, [sp, #64]             // rel_o_proj, rel_gate_proj
        add     x12, x8, x12
        add     x13, x8, x13
        stp     x12, x13, [x9, #LTAB_O_PROJ]
        ldp     x12, x13, [sp, #80]             // rel_up_proj, rel_down_proj
        add     x12, x8, x12
        add     x13, x8, x13
        stp     x12, x13, [x9, #LTAB_UP_PROJ]
        stp     xzr, xzr, [x9, #LTAB_QKV_IL]
        stp     xzr, xzr, [x9, #LTAB_GATEUP_IL]
        str     xzr, [x9, #120]
        add     x8, x8, x11
        add     x9, x9, #LTAB_STRIDE
        sub     x10, x10, #1
        cbnz    x10, model_init.ltab_lp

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
        ldp     x25, x26, [sp, #192]
        ldp     x23, x24, [sp, #176]
        ldp     x21, x22, [sp, #160]
        ldp     x19, x20, [sp, #144]
        ldp     x29, x30, [sp], #208
        ret
        .size   model_init, . - model_init

// ----------------------------------------------------------------------------
// Internal helper: uint64 q8il_matrix_bytes(uint64 M, uint64 K, uint64 blk_bytes)
// Computes align64(((M + 3) >> 2) * (K >> 5) * blk_bytes). Frameless leaf.
// ----------------------------------------------------------------------------
        .type   q8il_matrix_bytes, %function
q8il_matrix_bytes:
        add     x0, x0, #3
        lsr     x0, x0, #2                      // panels = (M + 3) >> 2
        lsr     x1, x1, #5                      // nb = K >> 5
        mul     x0, x0, x1
        mul     x0, x0, x2
        ALIGN64 x0
        ret
        .size   q8il_matrix_bytes, . - q8il_matrix_bytes

// ----------------------------------------------------------------------------
// Internal helper: void copy_aligned32(void *dst, const void *src, uint64 bytes)
// x0=dst, x1=src, x2=bytes (multiple of 32). Uses caller-saved q0, q1 only.
// ----------------------------------------------------------------------------
        .type   copy_aligned32, %function
copy_aligned32:
        add     x3, x1, x2
copy_aligned32.lp:
        cmp     x1, x3
        b.hs    copy_aligned32.done
        ldp     q0, q1, [x1], #32
        stp     q0, q1, [x0], #32
        b       copy_aligned32.lp
copy_aligned32.done:
        ret
        .size   copy_aligned32, . - copy_aligned32

// ----------------------------------------------------------------------------
// int64 model_prepare_fast(void) -> x0 = 0 ok, -4 on mmap error
// Idempotent: returns 0 immediately if CTX_IL_BASE != 0.
// Allocates repacked q8il weight storage + 7 prefill batch buffers, then
// repacks all layer weights and tied lm_head via repack_q8_0_to_q8il.
// Frame 192: x29/x30 @0, locals [16..111], x19-x28 @112..191.
// ----------------------------------------------------------------------------
        .type   model_prepare_fast, %function
model_prepare_fast:
        adrp    x8, g_ctx
        add     x8, x8, :lo12:g_ctx
        ldr     x9, [x8, #CTX_IL_BASE]
        cbz     x9, model_prepare_fast.init
        mov     x0, #0
        ret

model_prepare_fast.init:
        stp     x29, x30, [sp, #-192]!
        mov     x29, sp
        stp     x19, x20, [sp, #112]
        stp     x21, x22, [sp, #128]
        stp     x23, x24, [sp, #144]
        stp     x25, x26, [sp, #160]
        stp     x27, x28, [sp, #176]

        adrp    x25, g_ctx
        add     x25, x25, :lo12:g_ctx

        ldr     w8, [x25, #CTX_FP16_SCALES]
        mov     x9, #Q8IL_BLK_V1
        mov     x10, #Q8IL_BLK_V2
        cmp     w8, #0
        csel    x28, x10, x9, ne                // x28 = blk_bytes (136 or 144)

        ldr     x21, [x25, #CTX_DIM]            // x21 = dim
        ldr     x22, [x25, #CTX_HIDDEN_DIM]     // x22 = hidden_dim
        ldr     x23, [x25, #CTX_Q_DIM]          // x23 = q_dim
        ldr     x8, [x25, #CTX_KV_DIM]
        add     x26, x23, x8
        add     x26, x26, x8                    // x26 = qkv_M = q_dim + 2*kv_dim
        add     x27, x22, x22                   // x27 = gateup_M = 2*hidden_dim

        // Per-layer q8il matrix sizes (each individually 64B-aligned)
        mov     x0, x26
        mov     x1, x21
        mov     x2, x28
        bl      q8il_matrix_bytes
        str     x0, [sp, #16]                   // sz_qkv
        mov     x19, x0

        mov     x0, x21
        mov     x1, x23
        mov     x2, x28
        bl      q8il_matrix_bytes
        str     x0, [sp, #24]                   // sz_o
        add     x19, x19, x0

        mov     x0, x27
        mov     x1, x21
        mov     x2, x28
        bl      q8il_matrix_bytes
        str     x0, [sp, #32]                   // sz_gateup
        add     x19, x19, x0

        mov     x0, x21
        mov     x1, x22
        mov     x2, x28
        bl      q8il_matrix_bytes
        str     x0, [sp, #40]                   // sz_down
        add     x19, x19, x0                    // x19 = per_layer_il

        ldr     x8, [x25, #CTX_N_LAYERS]
        mul     x24, x8, x19                    // x24 = n_layers * per_layer_il

        // Tied lm_head size: [vocab_size, dim]
        ldr     x0, [x25, #CTX_VOCAB_SIZE]
        mov     x1, x21
        mov     x2, x28
        bl      q8il_matrix_bytes
        str     x0, [sp, #48]                   // sz_emb
        add     x24, x24, x0

        // 7 prefill batch buffers (Q8B_MAX_BATCH = 4, each 64B-aligned)
        .macro IL_ALLOC64 slot_off, byte_reg
        ALIGN64 x24
        str     x24, [sp, #\slot_off]
        add     x24, x24, \byte_reg
        .endm

        lsl     x8, x21, #4                     // 4 * dim * 4
        IL_ALLOC64 56, x8                       // off_bx
        IL_ALLOC64 64, x8                       // off_bxb
        lsl     x8, x26, #4                     // 4 * (q_dim + 2*kv_dim) * 4
        IL_ALLOC64 72, x8                       // off_bq
        lsl     x8, x23, #4                     // 4 * q_dim * 4
        IL_ALLOC64 80, x8                       // off_batt
        lsl     x8, x27, #4                     // 4 * 2 * hidden_dim * 4
        IL_ALLOC64 88, x8                       // off_bgate
        ldr     x8, [x25, #CTX_HEAD_DIM]
        lsr     x8, x8, #1                      // half_dim
        lsl     x8, x8, #4                      // 4 * half_dim * 4
        IL_ALLOC64 96, x8                       // off_bcos
        IL_ALLOC64 104, x8                      // off_bsin
        ALIGN64 x24                             // total allocation size

        mov     x0, x24
        bl      sys_mmap_anon
        tbnz    x0, #63, model_prepare_fast.err_mmap

        str     x0, [x25, #CTX_IL_BASE]
        str     x24, [x25, #CTX_IL_SIZE]
        mov     x24, x0                         // x24 = cur destination ptr (starts at base)

        // Relocate the 7 batch buffer offsets -> pointers in g_ctx
        add     x9, sp, #56
        add     x10, x25, #CTX_BUF_BX
        mov     x11, #7
model_prepare_fast.reloc_lp:
        ldr     x12, [x9], #8
        add     x12, x12, x24
        str     x12, [x10], #8
        sub     x11, x11, #1
        cbnz    x11, model_prepare_fast.reloc_lp

        // Repack all layers l = 0..n_layers-1
        mov     x19, #0                         // l = 0
        ldr     x20, [x25, #CTX_N_LAYERS]
        ldr     x28, [x25, #CTX_LAYER_TAB]      // l_ptr
model_prepare_fast.layer_lp:
        cmp     x19, x20
        b.hs    model_prepare_fast.layers_done

        // QKV: [q_dim + 2*kv_dim, dim]
        str     x24, [x28, #LTAB_QKV_IL]
        ldr     x0, [x28, #LTAB_Q_PROJ]
        mov     x1, x24
        mov     x2, x26
        mov     x3, x21
        ldr     w4, [x25, #CTX_FP16_SCALES]
        bl      repack_q8_0_to_q8il
        ldr     x8, [sp, #16]
        add     x24, x24, x8

        // O: [dim, q_dim]
        str     x24, [x28, #LTAB_O_IL]
        ldr     x0, [x28, #LTAB_O_PROJ]
        mov     x1, x24
        mov     x2, x21
        mov     x3, x23
        ldr     w4, [x25, #CTX_FP16_SCALES]
        bl      repack_q8_0_to_q8il
        ldr     x8, [sp, #24]
        add     x24, x24, x8

        // GATEUP: [2*hidden_dim, dim]
        str     x24, [x28, #LTAB_GATEUP_IL]
        ldr     x0, [x28, #LTAB_GATE_PROJ]
        mov     x1, x24
        mov     x2, x27
        mov     x3, x21
        ldr     w4, [x25, #CTX_FP16_SCALES]
        bl      repack_q8_0_to_q8il
        ldr     x8, [sp, #32]
        add     x24, x24, x8

        // DOWN: [dim, hidden_dim]
        str     x24, [x28, #LTAB_DOWN_IL]
        ldr     x0, [x28, #LTAB_DOWN_PROJ]
        mov     x1, x24
        mov     x2, x21
        mov     x3, x22
        ldr     w4, [x25, #CTX_FP16_SCALES]
        bl      repack_q8_0_to_q8il
        ldr     x8, [sp, #40]
        add     x24, x24, x8

        add     x28, x28, #LTAB_STRIDE
        add     x19, x19, #1
        b       model_prepare_fast.layer_lp

model_prepare_fast.layers_done:
        // Tied lm_head: [vocab_size, dim]
        str     x24, [x25, #CTX_EMB_IL_PTR]
        ldr     x0, [x25, #CTX_EMB_PTR]
        mov     x1, x24
        ldr     x2, [x25, #CTX_VOCAB_SIZE]
        mov     x3, x21
        ldr     w4, [x25, #CTX_FP16_SCALES]
        bl      repack_q8_0_to_q8il

        mov     x0, #0
        b       model_prepare_fast.ret
model_prepare_fast.err_mmap:
        mov     x0, #-4
model_prepare_fast.ret:
        ldp     x27, x28, [sp, #176]
        ldp     x25, x26, [sp, #160]
        ldp     x23, x24, [sp, #144]
        ldp     x21, x22, [sp, #128]
        ldp     x19, x20, [sp, #112]
        ldp     x29, x30, [sp], #192
        ret
        .size   model_prepare_fast, . - model_prepare_fast

// ----------------------------------------------------------------------------
// void model_free(void)
// ----------------------------------------------------------------------------
        .type   model_free, %function
model_free:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        adrp    x8, g_ctx
        add     x8, x8, :lo12:g_ctx
        ldr     x0, [x8, #CTX_IL_BASE]
        cbz     x0, model_free.unmap_arena
        ldr     x1, [x8, #CTX_IL_SIZE]
        stp     xzr, xzr, [x8, #CTX_IL_BASE]
        stp     xzr, xzr, [x8, #CTX_EMB_IL_PTR]
        stp     xzr, xzr, [x8, #CTX_BUF_BXB]
        stp     xzr, xzr, [x8, #CTX_BUF_BATT]
        stp     xzr, xzr, [x8, #CTX_BUF_BCOS]
        bl      sys_munmap
model_free.unmap_arena:
        adrp    x8, g_ctx
        add     x8, x8, :lo12:g_ctx
        ldr     x0, [x8, #CTX_ARENA_BASE]
        cbz     x0, model_free.unmap_model
        ldr     x1, [x8, #CTX_ARENA_SIZE]
        str     xzr, [x8, #CTX_ARENA_BASE]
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
        str     xzr, [x8, #CTX_MMAP_BASE]
        bl      sys_munmap
model_free.done:
        ldp     x29, x30, [sp], #16
        ret
        .size   model_free, . - model_free

// ----------------------------------------------------------------------------
// void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
// x0=token_id, x1=pos, x2=compute_logits
// Frame 128: locals [16..55] + save x19/x20 @64, x21/x22 @80, x23/x24 @96, x25/x26 @112
// ----------------------------------------------------------------------------
        .type   transformer_forward, %function
transformer_forward:
        stp     x29, x30, [sp, #-128]!
        mov     x29, sp
        stp     x19, x20, [sp, #64]
        stp     x21, x22, [sp, #80]
        stp     x23, x24, [sp, #96]
        stp     x25, x26, [sp, #112]

        adrp    x25, g_ctx
        add     x25, x25, :lo12:g_ctx

        // hardening (M4): token_id < vocab_size and pos < max_seq
        mov     w0, w0                          // zero-extend uint32 token_id
        ldr     x8, [x25, #CTX_VOCAB_SIZE]
        cmp     x0, x8
        b.hs    transformer_forward.done
        ldr     x8, [x25, #CTX_MAX_SEQ]
        cmp     x1, x8
        b.hs    transformer_forward.done

        str     x1, [sp, #16]                   // pos
        str     x2, [sp, #24]                   // compute_logits

        // att_scale = 1/sqrt(head_dim); gqa_ratio = n_heads/n_kv_heads
        ldr     x8, [x25, #CTX_HEAD_DIM]
        ucvtf   s0, x8
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s1, s1, s0
        str     s1, [sp, #40]
        ldr     x8, [x25, #CTX_N_HEADS]
        ldr     x9, [x25, #CTX_N_KV_HEADS]
        udiv    x9, x8, x9
        str     w9, [sp, #44]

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

        // 3. layer loop (x19 = l, x24 = &layer_tab[l])
        mov     x19, #0                         // l = 0
transformer_forward.layer_lp:
        ldr     x9, [x25, #CTX_N_LAYERS]
        cmp     x19, x9
        b.hs    transformer_forward.layers_done

        // precomputed layer pointer table lookup
        ldr     x10, [x25, #CTX_LAYER_TAB]
        add     x24, x10, x19, lsl #LTAB_SHIFT

        // 3a. input RMSNorm
        ldr     x0, [x25, #CTX_BUF_XB]
        ldr     x1, [x25, #CTX_BUF_X]
        ldr     x2, [x24, #LTAB_IN_NORM]
        ldr     x3, [x25, #CTX_DIM]
        ldr     s0, [x25, #CTX_RMS_EPS]
        bl      rmsnorm
        PROF_LAP P_INNORM

        // 3b. fused Q+K+V projection: M = q_dim + 2*kv_dim, K = dim
        ldr     x1, [x25, #CTX_BUF_XB]
        ldr     x2, [x25, #CTX_BUF_Q]
        ldr     x3, [x25, #CTX_Q_DIM]
        ldr     x4, [x25, #CTX_KV_DIM]
        add     x3, x3, x4
        add     x3, x3, x4
        ldr     x4, [x25, #CTX_DIM]
        ldr     x8, [x25, #CTX_IL_BASE]
        cbz     x8, transformer_forward.qkv_raw
        ldr     x0, [x24, #LTAB_QKV_IL]
        bl      tp_matmul_q8il
        b       transformer_forward.qkv_done
transformer_forward.qkv_raw:
        ldr     x0, [x24, #LTAB_Q_PROJ]
        bl      tp_matmul_q8_0
transformer_forward.qkv_done:
        PROF_LAP P_QKV

        // 3c. QK-norm per head (in-place)
        ldr     x20, [x25, #CTX_BUF_Q]
        ldr     x21, [x25, #CTX_N_HEADS]
        ldr     x22, [x25, #CTX_HEAD_DIM]
        lsl     x22, x22, #2                    // head_bytes
transformer_forward.qnorm_lp:
        mov     x0, x20
        mov     x1, x20
        ldr     x2, [x24, #LTAB_Q_NORM]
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
        ldr     x2, [x24, #LTAB_K_NORM]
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
        ldr     x9, [x25, #CTX_MAX_SEQ]
        mul     x8, x19, x9
        ldr     x9, [x25, #CTX_KV_DIM]
        mul     x8, x8, x9
        lsl     x8, x8, #2
        str     x8, [sp, #48]                   // layer_kv_base bytes
        ldr     x22, [x25, #CTX_HEAD_DIM]
        lsl     x22, x22, #2                    // head_bytes
        ldr     x23, [x25, #CTX_MAX_SEQ]
        mul     x23, x23, x22                   // kv_head_stride
        ldr     x10, [sp, #16]                  // pos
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
        PROF_LAP P_KVCOPY                       // lap BEFORE any arg loads: clobbers x0-x4
        ldr     x0, [sp, #48]
        ldr     x1, [sp, #16]                   // pos
        ldr     w2, [sp, #44]                   // gqa_ratio
        lsl     x2, x2, #32
        ldr     w3, [sp, #40]                   // att_scale bits
        orr     x2, x2, x3
        ldr     x3, [x25, #CTX_N_HEADS]
        bl      tp_gqa_attn
        PROF_LAP P_ATTN

        // 3g. o_proj + residual
        ldr     x1, [x25, #CTX_BUF_ATT_OUT]
        ldr     x2, [x25, #CTX_BUF_XB]
        ldr     x3, [x25, #CTX_DIM]
        ldr     x4, [x25, #CTX_Q_DIM]
        ldr     x8, [x25, #CTX_IL_BASE]
        cbz     x8, transformer_forward.o_raw
        ldr     x0, [x24, #LTAB_O_IL]
        bl      tp_matmul_q8il
        b       transformer_forward.o_done
transformer_forward.o_raw:
        ldr     x0, [x24, #LTAB_O_PROJ]
        bl      tp_matmul_q8_0
transformer_forward.o_done:
        ldr     x0, [x25, #CTX_BUF_X]
        ldr     x1, [x25, #CTX_BUF_XB]
        ldr     x2, [x25, #CTX_DIM]
        bl      vec_add
        PROF_LAP P_OPROJ

        // 3h. post-norm + fused gate/up + SwiGLU + down + residual
        ldr     x0, [x25, #CTX_BUF_XB]
        ldr     x1, [x25, #CTX_BUF_X]
        ldr     x2, [x24, #LTAB_POST_NORM]
        ldr     x3, [x25, #CTX_DIM]
        ldr     s0, [x25, #CTX_RMS_EPS]
        bl      rmsnorm
        PROF_LAP P_POSTNORM
        ldr     x1, [x25, #CTX_BUF_XB]
        ldr     x2, [x25, #CTX_BUF_GATE]
        ldr     x3, [x25, #CTX_HIDDEN_DIM]
        add     x3, x3, x3
        ldr     x4, [x25, #CTX_DIM]
        ldr     x8, [x25, #CTX_IL_BASE]
        cbz     x8, transformer_forward.gu_raw
        ldr     x0, [x24, #LTAB_GATEUP_IL]
        bl      tp_matmul_q8il
        b       transformer_forward.gu_done
transformer_forward.gu_raw:
        ldr     x0, [x24, #LTAB_GATE_PROJ]
        bl      tp_matmul_q8_0
transformer_forward.gu_done:
        PROF_LAP P_GATEUP
        ldr     x0, [x25, #CTX_BUF_GATE]
        ldr     x1, [x25, #CTX_BUF_UP]
        ldr     x2, [x25, #CTX_HIDDEN_DIM]
        bl      silu_mul
        PROF_LAP P_SILU
        ldr     x1, [x25, #CTX_BUF_GATE]
        ldr     x2, [x25, #CTX_BUF_XB]
        ldr     x3, [x25, #CTX_DIM]
        ldr     x4, [x25, #CTX_HIDDEN_DIM]
        ldr     x8, [x25, #CTX_IL_BASE]
        cbz     x8, transformer_forward.dn_raw
        ldr     x0, [x24, #LTAB_DOWN_IL]
        bl      tp_matmul_q8il
        b       transformer_forward.dn_done
transformer_forward.dn_raw:
        ldr     x0, [x24, #LTAB_DOWN_PROJ]
        bl      tp_matmul_q8_0
transformer_forward.dn_done:
        ldr     x0, [x25, #CTX_BUF_X]
        ldr     x1, [x25, #CTX_BUF_XB]
        ldr     x2, [x25, #CTX_DIM]
        bl      vec_add
        PROF_LAP P_DOWN

        add     x19, x19, #1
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
        ldr     x1, [x25, #CTX_BUF_X]
        ldr     x2, [x25, #CTX_BUF_LOGITS]
        ldr     x3, [x25, #CTX_VOCAB_SIZE]
        ldr     x4, [x25, #CTX_DIM]
        ldr     x8, [x25, #CTX_IL_BASE]
        cbz     x8, transformer_forward.lm_raw
        ldr     x0, [x25, #CTX_EMB_IL_PTR]
        bl      tp_matmul_q8il
        b       transformer_forward.lm_done
transformer_forward.lm_raw:
        ldr     x0, [x25, #CTX_EMB_PTR]
        bl      tp_matmul_q8_0
transformer_forward.lm_done:
        PROF_LAP P_LMHEAD

transformer_forward.done:
        ldp     x25, x26, [sp, #112]
        ldp     x23, x24, [sp, #96]
        ldp     x21, x22, [sp, #80]
        ldp     x19, x20, [sp, #64]
        ldp     x29, x30, [sp], #128
        ret
        .size   transformer_forward, . - transformer_forward

// ----------------------------------------------------------------------------
// void transformer_prefill(const uint32 *toks, uint64 pos0, uint64 n_toks,
//                          uint64 compute_last_logits)
// x0=toks, x1=pos0, x2=n_toks, x3=compute_last_logits
// Batches up to Q8B_MAX_BATCH (4) tokens at a time via tp_matmul_q8b when
// CTX_IL_BASE != 0 && n_toks >= 2; falls back to sequential transformer_forward
// in exact mode, for n_toks < 2, rem == 1 tail, or bounds-check fallback.
// Frame 176: x29/x30 @0, locals [16..95], x19-x28 @96..175.
// ----------------------------------------------------------------------------
        .type   transformer_prefill, %function
transformer_prefill:
        cbz     x2, transformer_prefill.early_ret

        stp     x29, x30, [sp, #-176]!
        mov     x29, sp
        stp     x19, x20, [sp, #96]
        stp     x21, x22, [sp, #112]
        stp     x23, x24, [sp, #128]
        stp     x25, x26, [sp, #144]
        stp     x27, x28, [sp, #160]

        mov     x19, x0                         // toks
        mov     x20, #0                         // idx = 0
        mov     x21, x1                         // cur_pos = pos0
        mov     x22, x2                         // n_toks
        str     x3, [sp, #16]                   // compute_last_logits

        adrp    x25, g_ctx
        add     x25, x25, :lo12:g_ctx

        // Exact mode (CTX_IL_BASE == 0) or n_toks < 2 -> sequential transformer_forward
        ldr     x8, [x25, #CTX_IL_BASE]
        cbz     x8, transformer_prefill.fallback_lp
        cmp     x22, #2
        b.lo    transformer_prefill.fallback_lp

        // Precompute loop-invariant constants for batched prefill
        ldr     x8, [x25, #CTX_HEAD_DIM]
        ucvtf   s0, x8
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s1, s1, s0                      // att_scale = 1/sqrt(head_dim)
        fmov    w2, s1                          // att_scale_bits (zero-extended)
        ldr     x8, [x25, #CTX_N_HEADS]
        ldr     x9, [x25, #CTX_N_KV_HEADS]
        udiv    x9, x8, x9                      // gqa_ratio
        orr     x2, x2, x9, lsl #32             // (gqa_ratio << 32) | att_scale_bits
        str     x2, [sp, #24]

        ldr     x8, [x25, #CTX_Q_DIM]
        lsl     x9, x8, #2
        str     x9, [sp, #64]                   // q_dim_bytes
        ldr     x9, [x25, #CTX_KV_DIM]
        add     x8, x8, x9
        add     x8, x8, x9
        str     x8, [sp, #40]                   // qkv_M = q_dim + 2*kv_dim
        lsl     x8, x8, #2
        str     x8, [sp, #48]                   // qkv_bytes
        ldr     x8, [x25, #CTX_DIM]
        lsl     x8, x8, #2
        str     x8, [sp, #56]                   // dim_bytes
        ldr     x8, [x25, #CTX_HIDDEN_DIM]
        lsl     x8, x8, #2
        str     x8, [sp, #72]                   // hidden_bytes

transformer_prefill.batch_lp:
        sub     x8, x22, x20                    // rem = n_toks - idx
        cbz     x8, transformer_prefill.done
        cmp     x8, #1
        b.eq    transformer_prefill.fallback_lp

        cmp     x8, #Q8B_MAX_BATCH
        mov     x9, #Q8B_MAX_BATCH
        csel    x23, x9, x8, hi                 // x23 = B = min(4, rem)

        // Overflow-safe bounds check: cur_pos < max_seq && B <= max_seq - cur_pos
        ldr     x8, [x25, #CTX_MAX_SEQ]
        cmp     x21, x8
        b.hs    transformer_prefill.fallback_lp
        sub     x9, x8, x21
        cmp     x23, x9
        b.hi    transformer_prefill.fallback_lp

        // Token ID bounds check: every toks[idx + t] < vocab_size
        ldr     x8, [x25, #CTX_VOCAB_SIZE]
        mov     x9, #0
transformer_prefill.chk_tok_lp:
        add     x10, x20, x9
        ldr     w11, [x19, x10, lsl #2]         // zero-extended uint32 tok
        cmp     x11, x8
        b.hs    transformer_prefill.fallback_lp
        add     x9, x9, #1
        cmp     x9, x23
        b.lo    transformer_prefill.chk_tok_lp

        // Step 1a: dequant embeddings for t = 0..B-1 -> BX[t]
        mov     x27, #0
transformer_prefill.emb_lp:
        add     x8, x20, x27
        ldr     w0, [x19, x8, lsl #2]           // tok = toks[idx + t]
        ldr     x8, [x25, #CTX_DIM]
        ldr     w9, [x25, #CTX_SCALE_SHIFT]
        lsr     x10, x8, x9
        add     x10, x10, x8                    // emb row stride
        mul     x0, x0, x10
        ldr     x11, [x25, #CTX_EMB_PTR]
        add     x0, x0, x11
        ldr     x11, [sp, #56]                  // dim_bytes
        ldr     x1, [x25, #CTX_BUF_BX]
        madd    x1, x27, x11, x1
        mov     x2, x8
        bl      dequant_row_q8_0
        add     x27, x27, #1
        cmp     x27, x23
        b.lo    transformer_prefill.emb_lp
        PROF_LAP P_EMBED

        // Step 1b: RoPE cos/sin for t = 0..B-1 -> BCOS[t], BSIN[t]
        mov     x27, #0
transformer_prefill.ropecs_lp:
        ldr     x3, [x25, #CTX_HEAD_DIM]
        lsr     x3, x3, #1                      // half_dim
        lsl     x8, x3, #2                      // half_dim * 4 bytes
        ldr     x0, [x25, #CTX_BUF_BCOS]
        madd    x0, x27, x8, x0
        ldr     x1, [x25, #CTX_BUF_BSIN]
        madd    x1, x27, x8, x1
        ldr     x2, [x25, #CTX_BUF_INV_FREQ]
        add     x4, x21, x27                    // cur_pos + t
        bl      compute_rope_cs
        add     x27, x27, #1
        cmp     x27, x23
        b.lo    transformer_prefill.ropecs_lp
        PROF_LAP P_ROPECS

        // Step 2: layer loop l = 0..n_layers-1
        mov     x26, #0                         // l = 0
transformer_prefill.layer_lp:
        ldr     x8, [x25, #CTX_N_LAYERS]
        cmp     x26, x8
        b.hs    transformer_prefill.layers_done

        ldr     x10, [x25, #CTX_LAYER_TAB]
        add     x24, x10, x26, lsl #LTAB_SHIFT  // l_ptr

        // layer_kv_base = l * max_seq * kv_dim * 4
        ldr     x9, [x25, #CTX_MAX_SEQ]
        mul     x8, x26, x9
        ldr     x9, [x25, #CTX_KV_DIM]
        mul     x8, x8, x9
        lsl     x8, x8, #2
        str     x8, [sp, #32]                   // layer_kv_base

        // 2a. input RMSNorm for t = 0..B-1
        mov     x27, #0
transformer_prefill.innorm_lp:
        ldr     x8, [sp, #56]                   // dim_bytes
        ldr     x0, [x25, #CTX_BUF_BXB]
        madd    x0, x27, x8, x0
        ldr     x1, [x25, #CTX_BUF_BX]
        madd    x1, x27, x8, x1
        ldr     x2, [x24, #LTAB_IN_NORM]
        ldr     x3, [x25, #CTX_DIM]
        ldr     s0, [x25, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x27, x27, #1
        cmp     x27, x23
        b.lo    transformer_prefill.innorm_lp
        PROF_LAP P_INNORM

        // 2b. batched QKV: M = q_dim + 2*kv_dim, K = dim
        ldr     x0, [x24, #LTAB_QKV_IL]
        ldr     x1, [x25, #CTX_BUF_BXB]
        ldr     x2, [x25, #CTX_BUF_BQ]
        ldr     x3, [sp, #40]                   // qkv_M
        orr     x3, x3, x23, lsl #32            // (B << 32) | qkv_M
        ldr     x4, [x25, #CTX_DIM]
        bl      tp_matmul_q8b
        PROF_LAP P_QKV

        // 2c-2f. strict causal per-token QK-norm, RoPE, KV store, and GQA attention
        mov     x27, #0
transformer_prefill.tok_attn_lp:
        ldr     x8, [sp, #48]                   // qkv_bytes
        ldr     x9, [x25, #CTX_BUF_BQ]
        madd    x28, x27, x8, x9                // qkv_t
        str     x28, [sp, #80]

        // 2c. QK-norm on Q_t (n_heads) and K_t (n_kv_heads)
        ldr     x8, [x25, #CTX_N_HEADS]
        str     x8, [sp, #88]                   // h_rem
transformer_prefill.qnorm_lp:
        mov     x0, x28
        mov     x1, x28
        ldr     x2, [x24, #LTAB_Q_NORM]
        ldr     x3, [x25, #CTX_HEAD_DIM]
        ldr     s0, [x25, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x8, [x25, #CTX_HEAD_DIM]
        lsl     x8, x8, #2
        add     x28, x28, x8
        ldr     x9, [sp, #88]
        sub     x9, x9, #1
        str     x9, [sp, #88]
        cbnz    x9, transformer_prefill.qnorm_lp

        ldr     x8, [sp, #80]                   // qkv_t
        ldr     x9, [sp, #64]                   // q_dim_bytes
        add     x28, x8, x9                     // K_t
        ldr     x8, [x25, #CTX_N_KV_HEADS]
        str     x8, [sp, #88]
transformer_prefill.knorm_lp:
        mov     x0, x28
        mov     x1, x28
        ldr     x2, [x24, #LTAB_K_NORM]
        ldr     x3, [x25, #CTX_HEAD_DIM]
        ldr     s0, [x25, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x8, [x25, #CTX_HEAD_DIM]
        lsl     x8, x8, #2
        add     x28, x28, x8
        ldr     x9, [sp, #88]
        sub     x9, x9, #1
        str     x9, [sp, #88]
        cbnz    x9, transformer_prefill.knorm_lp
        PROF_LAP P_QKNORM

        // 2d. RoPE on Q_t and K_t using BCOS[t], BSIN[t]
        ldr     x0, [sp, #80]                   // Q_t
        ldr     x8, [x25, #CTX_HEAD_DIM]
        lsl     x9, x8, #1                      // half_dim * 4 bytes
        mul     x9, x27, x9
        ldr     x10, [x25, #CTX_BUF_BCOS]
        add     x1, x10, x9
        ldr     x10, [x25, #CTX_BUF_BSIN]
        add     x2, x10, x9
        ldr     x3, [x25, #CTX_N_HEADS]
        mov     x4, x8
        bl      rope_apply

        ldr     x0, [sp, #80]
        ldr     x8, [sp, #64]                   // q_dim_bytes
        add     x0, x0, x8                      // K_t
        ldr     x8, [x25, #CTX_HEAD_DIM]
        lsl     x9, x8, #1                      // half_dim * 4 bytes
        mul     x9, x27, x9
        ldr     x10, [x25, #CTX_BUF_BCOS]
        add     x1, x10, x9
        ldr     x10, [x25, #CTX_BUF_BSIN]
        add     x2, x10, x9
        ldr     x3, [x25, #CTX_N_KV_HEADS]
        mov     x4, x8
        bl      rope_apply
        PROF_LAP P_ROPE

        // 2e. KV-cache store at cur_pos + t (using caller-saved q0, q1 only!)
        ldr     x10, [sp, #32]                  // layer_kv_base
        ldr     x5, [x25, #CTX_HEAD_DIM]
        lsl     x5, x5, #2                      // head_bytes
        ldr     x4, [x25, #CTX_MAX_SEQ]
        mul     x4, x4, x5                      // kv_head_stride
        add     x8, x21, x27                    // cur_pos + t
        madd    x8, x8, x5, x10                 // layer_kv_base + (cur_pos + t) * head_bytes

        ldr     x0, [x25, #CTX_BUF_K_CACHE]
        add     x0, x0, x8
        ldr     x2, [x25, #CTX_BUF_V_CACHE]
        add     x2, x2, x8
        ldr     x1, [sp, #80]                   // qkv_t
        ldr     x8, [sp, #64]                   // q_dim_bytes
        add     x1, x1, x8                      // K_t
        ldr     x8, [x25, #CTX_KV_DIM]
        lsl     x8, x8, #2                      // kv_bytes
        add     x3, x1, x8                      // V_t
        ldr     x6, [x25, #CTX_N_KV_HEADS]
transformer_prefill.kv_head_lp:
        mov     x9, #0
transformer_prefill.kv_copy_lp:
        cmp     x9, x5
        b.hs    transformer_prefill.kv_head_next
        ldr     q0, [x1, x9]
        ldr     q1, [x3, x9]
        str     q0, [x0, x9]
        str     q1, [x2, x9]
        add     x9, x9, #16
        b       transformer_prefill.kv_copy_lp
transformer_prefill.kv_head_next:
        add     x1, x1, x5
        add     x3, x3, x5
        add     x0, x0, x4
        add     x2, x2, x4
        sub     x6, x6, #1
        cbnz    x6, transformer_prefill.kv_head_lp
        PROF_LAP P_KVCOPY

        // 2f. copy Q_t -> CTX_BUF_Q, run tp_gqa_attn, copy CTX_BUF_ATT_OUT -> BATT[t]
        ldr     x0, [x25, #CTX_BUF_Q]
        ldr     x1, [sp, #80]
        ldr     x2, [sp, #64]                   // q_dim_bytes
        bl      copy_aligned32

        ldr     x0, [sp, #32]                   // layer_kv_base
        add     x1, x21, x27                    // pos = cur_pos + t
        ldr     x2, [sp, #24]                   // packed_gqa_scale
        ldr     x3, [x25, #CTX_N_HEADS]
        bl      tp_gqa_attn

        ldr     x2, [sp, #64]                   // q_dim_bytes
        ldr     x0, [x25, #CTX_BUF_BATT]
        madd    x0, x27, x2, x0
        ldr     x1, [x25, #CTX_BUF_ATT_OUT]
        bl      copy_aligned32
        PROF_LAP P_ATTN

        add     x27, x27, #1
        cmp     x27, x23
        b.lo    transformer_prefill.tok_attn_lp

        // 2g. batched o_proj + residual vec_add
        ldr     x0, [x24, #LTAB_O_IL]
        ldr     x1, [x25, #CTX_BUF_BATT]
        ldr     x2, [x25, #CTX_BUF_BXB]
        ldr     x3, [x25, #CTX_DIM]
        orr     x3, x3, x23, lsl #32            // (B << 32) | dim
        ldr     x4, [x25, #CTX_Q_DIM]
        bl      tp_matmul_q8b

        mov     x27, #0
transformer_prefill.oadd_lp:
        ldr     x8, [sp, #56]                   // dim_bytes
        ldr     x0, [x25, #CTX_BUF_BX]
        madd    x0, x27, x8, x0
        ldr     x1, [x25, #CTX_BUF_BXB]
        madd    x1, x27, x8, x1
        ldr     x2, [x25, #CTX_DIM]
        bl      vec_add
        add     x27, x27, #1
        cmp     x27, x23
        b.lo    transformer_prefill.oadd_lp
        PROF_LAP P_OPROJ

        // 2h. post-norm for t = 0..B-1
        mov     x27, #0
transformer_prefill.postnorm_lp:
        ldr     x8, [sp, #56]                   // dim_bytes
        ldr     x0, [x25, #CTX_BUF_BXB]
        madd    x0, x27, x8, x0
        ldr     x1, [x25, #CTX_BUF_BX]
        madd    x1, x27, x8, x1
        ldr     x2, [x24, #LTAB_POST_NORM]
        ldr     x3, [x25, #CTX_DIM]
        ldr     s0, [x25, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x27, x27, #1
        cmp     x27, x23
        b.lo    transformer_prefill.postnorm_lp
        PROF_LAP P_POSTNORM

        // batched gate+up: M = 2*hidden_dim, K = dim
        ldr     x0, [x24, #LTAB_GATEUP_IL]
        ldr     x1, [x25, #CTX_BUF_BXB]
        ldr     x2, [x25, #CTX_BUF_BGATE]
        ldr     x3, [x25, #CTX_HIDDEN_DIM]
        add     x3, x3, x3
        orr     x3, x3, x23, lsl #32            // (B << 32) | (2*hidden_dim)
        ldr     x4, [x25, #CTX_DIM]
        bl      tp_matmul_q8b
        PROF_LAP P_GATEUP

        // silu_mul + non-overlapping in-place compaction in BGATE
        mov     x27, #0
transformer_prefill.silu_lp:
        ldr     x8, [sp, #72]                   // hidden_bytes
        lsl     x9, x8, #1                      // 2 * hidden_bytes
        ldr     x10, [x25, #CTX_BUF_BGATE]
        madd    x0, x27, x9, x10                // gate_t
        add     x1, x0, x8                      // up_t
        ldr     x2, [x25, #CTX_HIDDEN_DIM]
        bl      silu_mul
        cbz     x27, transformer_prefill.silu_next
        ldr     x2, [sp, #72]                   // hidden_bytes
        lsl     x9, x2, #1
        ldr     x10, [x25, #CTX_BUF_BGATE]
        madd    x1, x27, x9, x10                // src = gate_t
        madd    x0, x27, x2, x10                // dst = BGATE + t * hidden_bytes
        bl      copy_aligned32
transformer_prefill.silu_next:
        add     x27, x27, #1
        cmp     x27, x23
        b.lo    transformer_prefill.silu_lp
        PROF_LAP P_SILU

        // batched down_proj + residual vec_add
        ldr     x0, [x24, #LTAB_DOWN_IL]
        ldr     x1, [x25, #CTX_BUF_BGATE]
        ldr     x2, [x25, #CTX_BUF_BXB]
        ldr     x3, [x25, #CTX_DIM]
        orr     x3, x3, x23, lsl #32            // (B << 32) | dim
        ldr     x4, [x25, #CTX_HIDDEN_DIM]
        bl      tp_matmul_q8b

        mov     x27, #0
transformer_prefill.dadd_lp:
        ldr     x8, [sp, #56]                   // dim_bytes
        ldr     x0, [x25, #CTX_BUF_BX]
        madd    x0, x27, x8, x0
        ldr     x1, [x25, #CTX_BUF_BXB]
        madd    x1, x27, x8, x1
        ldr     x2, [x25, #CTX_DIM]
        bl      vec_add
        add     x27, x27, #1
        cmp     x27, x23
        b.lo    transformer_prefill.dadd_lp
        PROF_LAP P_DOWN

        add     x26, x26, #1
        b       transformer_prefill.layer_lp

transformer_prefill.layers_done:
        // Step 3: advance batch; compute final logits if rem == 0 && compute_last_logits != 0
        add     x20, x20, x23
        add     x21, x21, x23
        sub     x8, x22, x20
        cbnz    x8, transformer_prefill.batch_lp

        ldr     x8, [sp, #16]                   // compute_last_logits
        cbz     x8, transformer_prefill.done

        sub     x9, x23, #1                     // B - 1
        ldr     x8, [sp, #56]                   // dim_bytes
        ldr     x1, [x25, #CTX_BUF_BX]
        madd    x1, x9, x8, x1                  // BX[B - 1]
        ldr     x0, [x25, #CTX_BUF_X]
        ldr     x2, [x25, #CTX_FINAL_NORM_PTR]
        ldr     x3, [x25, #CTX_DIM]
        ldr     s0, [x25, #CTX_RMS_EPS]
        bl      rmsnorm
        PROF_LAP P_FINALNORM

        ldr     x0, [x25, #CTX_EMB_IL_PTR]
        ldr     x1, [x25, #CTX_BUF_X]
        ldr     x2, [x25, #CTX_BUF_LOGITS]
        ldr     x3, [x25, #CTX_VOCAB_SIZE]
        ldr     x4, [x25, #CTX_DIM]
        bl      tp_matmul_q8il
        PROF_LAP P_LMHEAD
        b       transformer_prefill.done

transformer_prefill.fallback_lp:
        cmp     x20, x22
        b.hs    transformer_prefill.done
        ldr     w0, [x19, x20, lsl #2]          // toks[idx]
        mov     x1, x21                         // cur_pos
        add     x8, x20, #1
        cmp     x8, x22
        b.ne    transformer_prefill.fb_no_logits
        ldr     x2, [sp, #16]                   // compute_last_logits
        b       transformer_prefill.fb_call
transformer_prefill.fb_no_logits:
        mov     x2, #0
transformer_prefill.fb_call:
        bl      transformer_forward
        add     x20, x20, #1
        add     x21, x21, #1
        b       transformer_prefill.fallback_lp

transformer_prefill.done:
        ldp     x27, x28, [sp, #160]
        ldp     x25, x26, [sp, #144]
        ldp     x23, x24, [sp, #128]
        ldp     x21, x22, [sp, #112]
        ldp     x19, x20, [sp, #96]
        ldp     x29, x30, [sp], #176
transformer_prefill.early_ret:
        ret
        .size   transformer_prefill, . - transformer_prefill

// ----------------------------------------------------------------------------
// void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                     uint64 h0, uint64 h1)
// x0=layer_kv_base, x1=pos, x2=(gqa_ratio<<32)|att_scale_bits, x3=h0, x4=h1
// Frame 112: locals [0..40] + save x19/x30@48, x20/x21@64, x22/x23@80, x24/x25@96
// ----------------------------------------------------------------------------
        .type   gqa_attn_range, %function
gqa_attn_range:
        // NOTE: x29/x30 are saved at [sp+0/8] — locals MUST start at sp+16
        // (storing a local at sp+0 would overwrite the saved return address,
        // exactly like the fstat/statbuf bug — SIGSEGV at garbage PC).
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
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
        .size   gqa_attn_range, . - gqa_attn_range

// ----------------------------------------------------------------------------
        .section .rodata
        .balign 8
sz_prompt_buf:  .quad MAX_PROMPT_TOKENS * 4
sz_gen_buf:     .quad MAX_GEN_TOKENS * 4

        .bss
        .balign 64
        .global g_ctx
        .type   g_ctx, %object
g_ctx:          .space CTX_SIZE
        .size   g_ctx, CTX_SIZE

        .section .note.GNU-stack,"",@progbits
