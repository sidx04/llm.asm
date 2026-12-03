# ============================================================================
# matmul.s -- Q8_0 matmul (exact), quantize/dequantize, f32 dot/saxpy.
# riscv64 scalar port of the A64_EXACT=1 part of aarch64/matmul.s, with the
# order of shared/matmul.asm (FAST_Q8=1, AVX2). Bit-exact with x86 for any
# weight byte, including -128.
#
# ABI: LP64D. Globals (exported directly; A64 globalizes them with objcopy):
# g_fp16_scales : u32, 0 = v1 fp32 row scales, 1 = v2 fp16 row scales
# q8_xq : int8 activation codes, Q8_MAX_K bytes
# q8_xs : f32 activation scales, one per 32-element block
#
# Row layouts: v1 = K int8 codes, then K/32 f32 scales (stride K + K/8);
# v2 = K int8 codes, then K/32 fp16 scales (stride K + K/16).
# Rows of a v2 matrix are only 2-byte aligned: codes are read by byte,
# fp16 scales by halfword, f32 scales by word (v1 rows are 4-byte aligned).
#
# Threads (stage 4) may run matmul_q8_0_range, dot_f32_avx2 and
# saxpy_f32_avx2 concurrently: they write nothing but their outputs and
# their own stack. quantize_x_q8_0 and matmul_set_fp16 write the globals
# and run before a parallel section.
# ============================================================================

        .option  norelax                                  # no gp: nothing may be relaxed to gp-relative
        .include "constants.inc"

        .equ     Q8_MAX_K, 16384

        .text

        .global  matmul_set_fp16
        .global  quantize_x_q8_0
        .global  dequant_row_q8_0
        .global  matmul_q8_0_range
        .global  dot_f32_avx2
        .global  saxpy_f32_avx2
        .global  g_fp16_scales
        .global  q8_xq
        .global  q8_xs

# ----------------------------------------------------------------------------
# F16 fd, h: fd = (float) of the IEEE half in the low 16 bits of integer
# register h, exactly as x86 vcvtph2ps (subnormals, +-0, Inf; a NaN keeps
# its payload, widened, and becomes quiet). Clobbers h, t4-t6, ft11.
# ----------------------------------------------------------------------------
        .macro   F16 fd, h
        srli     t4, \h, 15
        andi     t4, t4, 1
        slli     t4, t4, 31                               # sign
        srli     t5, \h, 10
        andi     t5, t5, 0x1F                             # exponent
        andi     \h, \h, 0x3FF                            # mantissa
        beqz     t5, .Lf16_sub\@
        li       t6, 0x1F
        beq      t5, t6, .Lf16_inf\@
        addi     t5, t5, 112                              # rebias 15 -> 127
        slli     t5, t5, 23
        slli     \h, \h, 13
        or       t4, t4, t5
        or       t4, t4, \h
        fmv.w.x  \fd, t4
        j        .Lf16_end\@
.Lf16_inf\@: # Inf / NaN
        li       t5, 0x7F800000
        or       t4, t4, t5
        beqz     \h, .Lf16_inf2\@
        li       t5, 0x00400000                           # quiet a NaN
        or       t4, t4, t5
.Lf16_inf2\@:
        slli     \h, \h, 13
        or       t4, t4, \h
        fmv.w.x  \fd, t4
        j        .Lf16_end\@
.Lf16_sub\@: # zero / subnormal: mant * 2^-24, exact
        fcvt.s.w \fd, \h, rne
        li       t5, 0x33800000                           # 2^-24
        fmv.w.x  ft11, t5
        fmul.s   \fd, \fd, ft11, rne
        fmv.w.x  ft11, t4
        fsgnj.s  \fd, \fd, ft11
.Lf16_end\@:
        .endm

# a = (a > b) ? a : b (x86 vmaxps a, a, b / vmaxss). Clobbers t3.
        .macro   MAXSEL a, b
        flt.s    t3, \b, \a
        bnez     t3, .Lmaxsel\@
        fmv.s    \a, \b
.Lmaxsel\@:
        .endm

# ----------------------------------------------------------------------------
# void matmul_set_fp16(uint64 is_fp16)
# a0 = 0 for v1 FP32 scales, non-zero for v2 FP16 scales.
# ----------------------------------------------------------------------------
        .type    matmul_set_fp16, %function
matmul_set_fp16:
        snez     a0, a0
        lla      t0, g_fp16_scales
        sw       a0, 0(t0)
        ret
        .size    matmul_set_fp16, . - matmul_set_fp16

# ----------------------------------------------------------------------------
# void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
# a0 = row_ptr, a1 = out, a2 = K (multiple of 32): out = float(q) * scale
# ----------------------------------------------------------------------------
        .type    dequant_row_q8_0, %function
dequant_row_q8_0:
        add      a3, a0, a2                               # scales_ptr = row + K
        srli     a4, a2, 5                                # nb
        lla      t0, g_fp16_scales
        lw       a5, 0(t0)
        li       a6, 0                                    # b
1:
        bgeu     a6, a4, 4f
        bnez     a5, 2f
        slli     t0, a6, 2
        add      t0, a3, t0
        flw      ft0, 0(t0)                               # v1 fp32 scale[b]
        j        3f
2:
        slli     t0, a6, 1
        add      t0, a3, t0
        lhu      t1, 0(t0)
        F16      ft0, t1                                  # v2 fp16 scale[b]
3:
        slli     t0, a6, 5
        add      t0, a0, t0                               # q
        slli     t1, a6, 7
        add      t1, a1, t1                               # out
        li       t2, 0
5:
        add      t3, t0, t2
        lb       t3, 0(t3)
        fcvt.s.w ft1, t3, rne
        fmul.s   ft1, ft1, ft0, rne
        slli     t3, t2, 2
        add      t3, t1, t3
        fsw      ft1, 0(t3)
        addi     t2, t2, 1
        li       t3, 32
        bltu     t2, t3, 5b
        addi     a6, a6, 1
        j        1b
4:
        ret
        .size    dequant_row_q8_0, . - dequant_row_q8_0

# ----------------------------------------------------------------------------
# void quantize_x_q8_0(const float *x, uint64 K)
# a0 = x (f32), a1 = K (multiple of 32, <= Q8_MAX_K)
# q8_xq[0..K-1] : int8 in [-127, 127]
# q8_xs[0..K/32] : float32 scale = max_abs * (1/127)
# Per block of 32 (x86 ymm0..ymm3 = x[0..7], x[8..15], x[16..23], x[24..31]):
# max_abs = the x86 vmaxps tree over |x|; inv = 127/max_abs if max_abs > 0,
# else 0; code = vcvtps2dq(x * inv) (RNE; INT_MIN where !(v < 2^31)),
# saturated to int8, then >= -127.
# The block sums for Q4 (q8_xsum, q8_xi8 in A64) come with the Q4 stage.
# ----------------------------------------------------------------------------
        .macro   QX_M j, f
        flw      \f, (4 * \j)(a0)
        fabs.s   \f, \f                                   # |x| (bitwise, as vandps)
        flw      ft9, (4 * (\j + 8))(a0)
        fabs.s   ft9, ft9
        MAXSEL   \f, ft9                                  # ymm4 = max(|ymm0|, |ymm1|)
        flw      ft9, (4 * (\j + 16))(a0)
        fabs.s   ft9, ft9
        flw      ft10, (4 * (\j + 24))(a0)
        fabs.s   ft10, ft10
        MAXSEL   ft9, ft10                                # ymm6 = max(|ymm2|, |ymm3|)
        MAXSEL   \f, ft9                                  # ymm4 = max(ymm4, ymm6)
        .endm

        .type    quantize_x_q8_0, %function
quantize_x_q8_0:
        srli     a2, a1, 5                                # nb
        lla      a3, q8_xq
        lla      a4, q8_xs
        lla      t0, .Lq8c
        flw      fa1, 0(t0)                               # 1/127
        flw      fa2, 4(t0)                               # 127.0
        li       t0, 0x4F000000
        fmv.w.x  fa3, t0                                  # 2^31
        li       a5, 0                                    # b
1:
        bgeu     a5, a2, 9f
        QX_M     0, ft0
        QX_M     1, ft1
        QX_M     2, ft2
        QX_M     3, ft3
        QX_M     4, ft4
        QX_M     5, ft5
        QX_M     6, ft6
        QX_M     7, ft7
        MAXSEL   ft0, ft4                                 # xmm4 = max(lo, hi)
        MAXSEL   ft1, ft5
        MAXSEL   ft2, ft6
        MAXSEL   ft3, ft7
        MAXSEL   ft0, ft2                                 # vshufps 0x0E: lanes 0,1 = max(l0,l2), max(l1,l3)
        MAXSEL   ft1, ft3
        MAXSEL   ft0, ft1                                 # vmaxss -> max_abs

        fmul.s   ft1, ft0, fa1, rne                       # scale_x = max_abs * (1/127)
        feq.s    t0, ft0, ft0
        bnez     t0, 11f
        fmv.x.w  t0, ft0                                  # NaN max_abs: x86 vmulss returns it,
        li       t1, 0x00400000                           # quieted, with its payload; RISC-V
        or       t0, t0, t1                               # would give the canonical NaN
        fmv.w.x  ft1, t0
11:
        slli     t0, a5, 2
        add      t0, a4, t0
        fsw      ft1, 0(t0)

        fmv.w.x  ft2, zero                                # inv_scale = 0 if !(max_abs > 0)
        flt.s    t0, ft2, ft0
        beqz     t0, 2f                                   # x86 jbe (incl. unordered)
        fdiv.s   ft2, fa2, ft0, rne                       # 127 / max_abs
2:
        slli     t1, a5, 5
        add      t1, a3, t1                               # codes of block b
        li       t2, 0
3:
        slli     t0, t2, 2
        add      t0, a0, t0
        flw      ft3, 0(t0)
        fmul.s   ft3, ft3, ft2, rne                       # x * inv_scale
        li       t5, -1
        slli     t5, t5, 31                               # INT_MIN (x86 indefinite)
        flt.s    t0, ft3, fa3
        beqz     t0, 4f                                   # !(v < 2^31): NaN or too large
        fcvt.w.s t5, ft3, rne
4:
        li       t0, 127                                  # saturate to int8 (vpackssdw,
        ble      t5, t0, 5f                               # vpacksswb), then >= -127
        mv       t5, t0
5:
        li       t0, -127
        bge      t5, t0, 6f
        mv       t5, t0
6:
        add      t0, t1, t2
        sb       t5, 0(t0)
        addi     t2, t2, 1
        li       t0, 32
        bltu     t2, t0, 3b
        addi     a0, a0, 128
        addi     a5, a5, 1
        j        1b
9:
        ret
        .size    quantize_x_q8_0, . - quantize_x_q8_0

# ----------------------------------------------------------------------------
# void matmul_q8_0_range(const void *W, const float *x, float *out,
# uint64 K, uint64 r0, uint64 r1)
# a0 = W, a1 = x (unused: activations come from q8_xq / q8_xs), a2 = out,
# a3 = K (multiple of 32, <= Q8_MAX_K), a4 = r0, a5 = r1.
# out[r] for r in [r0, r1); nothing if (int64)(r1 - r0) <= 0.
# q8e_range_x is the same kernel on a6 = activation codes, a7 = scales
# (kept for prompt chunks; the public entry points them at q8_xq / q8_xs).
#
# x86 keeps four 8-lane accumulators acc0..acc3 (ymm0..ymm3), here a
# 128-byte stack array (acc j lane l at sp + 32j + 4l). Per row: groups of 4
# blocks (128 B), block j of a group into acc j, then a 1-block tail into
# acc0. Per block, lane l is the sum of the 4 products of bytes 4l..4l+3
# (vpmaddubsw + vpmaddwd: |x| * psign(w, x)), converted and multiply-added
# with the block's scale_w * scale_x (fused). Row result: y = (acc0+acc1) +
# (acc2+acc3) lane-wise, then vhaddps twice per 128-bit half, then lo + hi.
# A NaN result (canonical 0x7FC00000) is stored as x86's 0xFFC00000.
# Registers: s0 = w_cur, s1 = rows_left, s2 = row_stride, s3 = K_128,
# s4 = fp16 flag, s5 = byte offset in the row, s6 = block index, s7 = out_ptr.
# ----------------------------------------------------------------------------

# Q8BLK j: block s6 + j at byte offset s5 + 32j of the row, into acc j.
        .macro   Q8BLK j
        addi     t0, s6, \j                               # block index
        add      t1, s0, a3                               # row scales
        beqz     s4, .Lq8b_f32\@
        slli     t2, t0, 1
        add      t1, t1, t2
        lhu      t2, 0(t1)
        F16      ft0, t2                                  # scale_w (fp16)
        j        .Lq8b_sx\@
.Lq8b_f32\@:
        slli     t2, t0, 2
        add      t1, t1, t2
        flw      ft0, 0(t1)                               # scale_w (fp32)
.Lq8b_sx\@:
        slli     t2, t0, 2
        add      t2, a7, t2
        flw      ft1, 0(t2)                               # scale_x
        fmul.s   ft0, ft0, ft1, rne                       # scale_w * scale_x
        addi     t0, s5, (32 * \j)
        add      t1, s0, t0                               # w bytes
        add      t0, a6, t0                               # x codes
        li       t2, 0                                    # lane
.Lq8b_lane\@:
        li       t3, 0                                    # int32 lane sum
        li       a1, 4
.Lq8b_k\@:
        lb       t4, 0(t0)                                # x (never -128)
        lb       t5, 0(t1)                                # w
        bgez     t4, .Lq8b_pos\@
        neg      t4, t4                                   # |x|
        neg      t5, t5                                   # psign(w, x): -w, wrapping in 8 bits
        slli     t5, t5, 56
        srai     t5, t5, 56
.Lq8b_pos\@:
        mul      t4, t4, t5
        add      t3, t3, t4
        addi     t0, t0, 1
        addi     t1, t1, 1
        addi     a1, a1, -1
        bnez     a1, .Lq8b_k\@
        fcvt.s.w ft1, t3, rne
        slli     t4, t2, 2
        add      t4, sp, t4
        flw      ft2, (32 * \j)(t4)
        fmadd.s  ft2, ft1, ft0, ft2, rne                  # acc += float(dot) * scale
        fsw      ft2, (32 * \j)(t4)
        addi     t2, t2, 1
        li       t4, 8
        bltu     t2, t4, .Lq8b_lane\@
        .endm

        .type    matmul_q8_0_range, %function
matmul_q8_0_range:
        lla      a6, q8_xq
        lla      a7, q8_xs
q8e_range_x:
        sub      t0, a5, a4                               # rows_left
        blez     t0, 99f
        addi     sp, sp, -192
        sd       s0, 184(sp)
        sd       s1, 176(sp)
        sd       s2, 168(sp)
        sd       s3, 160(sp)
        sd       s4, 152(sp)
        sd       s5, 144(sp)
        sd       s6, 136(sp)
        sd       s7, 128(sp)
        mv       s1, t0
        slli     s7, a4, 2
        add      s7, a2, s7                               # out_ptr = out + r0*4
        andi     s3, a3, -128                             # K_128
        lla      t0, g_fp16_scales
        lw       s4, 0(t0)
        srli     s2, a3, 3                                # v1: K/8 bytes of fp32 scales
        beqz     s4, 1f
        srli     s2, a3, 4                                # v2: K/16 bytes of fp16 scales
1:
        add      s2, s2, a3                               # row_stride
        mul      t0, a4, s2
        add      s0, a0, t0                               # w_cur = W + r0*row_stride
2: # per row
        li       t0, 0
3:
        add      t1, sp, t0
        sw       zero, 0(t1)
        addi     t0, t0, 4
        li       t1, 128
        bltu     t0, t1, 3b
        li       s5, 0                                    # byte offset
        li       s6, 0                                    # block index
        beqz     s3, 5f
4: # 4-block groups
        Q8BLK    0
        Q8BLK    1
        Q8BLK    2
        Q8BLK    3
        addi     s5, s5, 128
        addi     s6, s6, 4
        bltu     s5, s3, 4b
5: # 1-block tail into acc0
        bgeu     s5, a3, 6f
        Q8BLK    0
        addi     s5, s5, 32
        addi     s6, s6, 1
        j        5b
6:
        li       t0, 0                                    # y[l] = (acc0+acc1) + (acc2+acc3)
7:
        add      t1, sp, t0
        flw      ft0, 0(t1)
        flw      ft1, 32(t1)
        fadd.s   ft0, ft0, ft1, rne
        flw      ft1, 64(t1)
        flw      ft2, 96(t1)
        fadd.s   ft1, ft1, ft2, rne
        fadd.s   ft0, ft0, ft1, rne
        fsw      ft0, 0(t1)
        addi     t0, t0, 4
        li       t1, 32
        bltu     t0, t1, 7b
        flw      ft0, 0(sp)                               # low half: (y0+y1) + (y2+y3)
        flw      ft1, 4(sp)
        fadd.s   ft0, ft0, ft1, rne
        flw      ft1, 8(sp)
        flw      ft2, 12(sp)
        fadd.s   ft1, ft1, ft2, rne
        fadd.s   ft0, ft0, ft1, rne
        flw      ft1, 16(sp)                              # high half: (y4+y5) + (y6+y7)
        flw      ft2, 20(sp)
        fadd.s   ft1, ft1, ft2, rne
        flw      ft2, 24(sp)
        flw      ft3, 28(sp)
        fadd.s   ft2, ft2, ft3, rne
        fadd.s   ft1, ft1, ft2, rne
        fadd.s   ft0, ft0, ft1, rne                       # lo + hi
        fmv.x.w  t0, ft0
        li       t1, 0x7FC00000                           # RISC-V canonical NaN
        bne      t0, t1, 8f
        li       t0, 0xFFC00000                           # x86 default NaN
8:
        sw       t0, 0(s7)
        addi     s7, s7, 4
        add      s0, s0, s2
        addi     s1, s1, -1
        bnez     s1, 2b
        ld       s7, 128(sp)
        ld       s6, 136(sp)
        ld       s5, 144(sp)
        ld       s4, 152(sp)
        ld       s3, 160(sp)
        ld       s2, 168(sp)
        ld       s1, 176(sp)
        ld       s0, 184(sp)
        addi     sp, sp, 192
99:
        ret
        .size    matmul_q8_0_range, . - matmul_q8_0_range

# ----------------------------------------------------------------------------
# float dot_f32_avx2(const float *a, const float *b, uint64 n) -> fa0
# a0 = a, a1 = b, a2 = n (multiple of 32). Four 8-lane accumulators over
# 32-float steps (stack array, lane L of the step into acc[L]), fused a*b +
# acc; then (acc0+acc1) + (acc2+acc3), the two halves added, vhaddps twice.
# ----------------------------------------------------------------------------
        .type    dot_f32_avx2, %function
dot_f32_avx2:
        addi     sp, sp, -128
        li       t0, 0
1:
        add      t1, sp, t0
        sw       zero, 0(t1)
        addi     t0, t0, 4
        li       t1, 128
        bltu     t0, t1, 1b
        slli     a2, a2, 2
        li       t0, 0                                    # step offset
2:
        bgeu     t0, a2, 4f
        li       t2, 0                                    # lane byte offset 0..124
3:
        add      t3, t0, t2
        add      t4, a0, t3
        flw      ft0, 0(t4)
        add      t4, a1, t3
        flw      ft1, 0(t4)
        add      t4, sp, t2
        flw      ft2, 0(t4)
        fmadd.s  ft2, ft0, ft1, ft2, rne
        fsw      ft2, 0(t4)
        addi     t2, t2, 4
        li       t3, 128
        bltu     t2, t3, 3b
        addi     t0, t0, 128
        j        2b
4:
        li       t2, 0                                    # y[j] = (acc0+acc1) + (acc2+acc3)
5:
        add      t4, sp, t2
        flw      ft0, 0(t4)
        flw      ft1, 32(t4)
        fadd.s   ft0, ft0, ft1, rne
        flw      ft1, 64(t4)
        flw      ft2, 96(t4)
        fadd.s   ft1, ft1, ft2, rne
        fadd.s   ft0, ft0, ft1, rne
        fsw      ft0, 0(t4)
        addi     t2, t2, 4
        li       t3, 32
        bltu     t2, t3, 5b
        flw      ft0, 0(sp)                               # s[j] = y[j] + y[j+4]
        flw      ft1, 16(sp)
        fadd.s   ft0, ft0, ft1, rne
        flw      ft1, 4(sp)
        flw      ft2, 20(sp)
        fadd.s   ft1, ft1, ft2, rne
        flw      ft2, 8(sp)
        flw      ft3, 24(sp)
        fadd.s   ft2, ft2, ft3, rne
        flw      ft3, 12(sp)
        flw      ft4, 28(sp)
        fadd.s   ft3, ft3, ft4, rne
        fadd.s   ft0, ft0, ft1, rne                       # vhaddps
        fadd.s   ft2, ft2, ft3, rne
        fadd.s   fa0, ft0, ft2, rne                       # vhaddps -> lane 0
        addi     sp, sp, 128
        fmv.x.w  t0, fa0
        li       t1, 0x7FC00000
        bne      t0, t1, 6f
        li       t0, 0xFFC00000                           # default NaN -> x86 default NaN
        fmv.w.x  fa0, t0
6:
        ret
        .size    dot_f32_avx2, . - dot_f32_avx2

# ----------------------------------------------------------------------------
# void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
# a0 = dst, a1 = src, a2 = n (multiple of 32), fa0 = alpha
# dst[i] += alpha * src[i] (fused, as vfmadd231ps). x86 steps 32 floats.
# ----------------------------------------------------------------------------
        .type    saxpy_f32_avx2, %function
saxpy_f32_avx2:
        slli     a2, a2, 2
        li       t0, 0
1:
        bgeu     t0, a2, 3f
        addi     t1, t0, 128
2:
        bgeu     t0, t1, 1b
        add      t2, a0, t0
        add      t3, a1, t0
        flw      ft0, 0(t2)
        flw      ft1, 0(t3)
        fmadd.s  ft0, ft1, fa0, ft0, rne
        fsw      ft0, 0(t2)
        addi     t0, t0, 4
        j        2b
3:
        ret
        .size    saxpy_f32_avx2, . - saxpy_f32_avx2

# ============================================================================
        .section .rodata
        .balign  16
.Lq8c:
        .word    0x3C010204                               # +0 q8_inv_127 = 1/127
        .word    0x42FE0000                               # +4 q8_f127 = 127.0

        .bss
        .balign  64
g_fp16_scales:
        .skip    4
        .balign  64
q8_xq:
        .skip    Q8_MAX_K
        .balign  64
q8_xs:
        .skip    (Q8_MAX_K / 32) * 4
