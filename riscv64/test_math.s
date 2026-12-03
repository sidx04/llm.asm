# ============================================================================
# test_math.s -- riscv64 port of 01-qwen3-inference/test_math.asm (via
# aarch64/test_math.s). Zero-libc standalone binary that runs the pure-asm
# math primitives (fast_expf_avx2, fast_sincosf, init_rope_freqs,
# rmsnorm_avx2, silu_mul_avx2, quantize_x_q8_0, matmul_q8_0_range) for
# scripts/test_math.py and the test_math golden group.
# Identical stdin/stdout protocol to the x86 binary:
# stdin : [64 f32 exp] [64 f32 sincos] [128 f32 x + 128 f32 w rmsnorm]
# [64 f32 gate + 64 f32 up silu] [160 f32 x_vec + 8x160 Q8_0 v1 rows
# (8*180 = 1440 B) + 8x160 Q8_0 v2 rows (8*170 = 1360 B)]
# K = 160 = one 128-byte 4-block body plus one 32-byte tail block
# stdout: [64 exp] [64 sin] [64 cos] [64 rope_inv_freq f64] [128 rmsnorm]
# [64 silu] [8 matmul_v1] [8 matmul_v2]
# The matmuls run rows 0..5 then 5..8, as the x86 binary does.
# ============================================================================

        .option  norelax                                    # no gp: nothing may be relaxed to gp-relative
        .include "constants.inc"

        .equ     IN_TOTAL_BYTES, (2048 + 640 + 1440 + 1360)

        .text
        .global  _start

# read_all(a0 is buf, a1 is len) from fd 0; retries on EINTR
read_all:
        mv       t0, a0
        mv       t1, a1
        li       t2, -4
1:
        beqz     t1, 2f
        li       a0, 0
        mv       a1, t0
        mv       a2, t1
        li       a7, SYS_read
        ecall
        beq      a0, t2, 1b
        blez     a0, 2f
        add      t0, t0, a0
        sub      t1, t1, a0
        j        1b
2:
        ret

        .macro   WRITE sym, len
        li       a0, 1
        lla      a1, \sym
        li       a2, \len
        call     sys_write_all
        .endm

# MM w, out, r0, r1: matmul_q8_0_range(w, in_mm_x, out, 160, r0, r1)
        .macro   MM w, out, r0, r1
        lla      a0, \w
        lla      a1, in_mm_x
        lla      a2, \out
        li       a3, 160
        li       a4, \r0
        li       a5, \r1
        call     matmul_q8_0_range
        .endm

_start:
        andi     sp, sp, -16
        lla      a0, in_exp
        li       a1, IN_TOTAL_BYTES
        call     read_all

# 1. fast_expf_avx2 on 64 floats (8 x 8 lanes in fa0..fa7)
        li       s0, 0
1:
        li       t0, 256
        bgeu     s0, t0, 2f
        lla      t1, in_exp
        add      t1, t1, s0
        flw      fa0, 0(t1)
        flw      fa1, 4(t1)
        flw      fa2, 8(t1)
        flw      fa3, 12(t1)
        flw      fa4, 16(t1)
        flw      fa5, 20(t1)
        flw      fa6, 24(t1)
        flw      fa7, 28(t1)
        call     fast_expf_avx2
        lla      t1, out_exp
        add      t1, t1, s0
        fsw      fa0, 0(t1)
        fsw      fa1, 4(t1)
        fsw      fa2, 8(t1)
        fsw      fa3, 12(t1)
        fsw      fa4, 16(t1)
        fsw      fa5, 20(t1)
        fsw      fa6, 24(t1)
        fsw      fa7, 28(t1)
        addi     s0, s0, 32
        j        1b
2:
# 2. fast_sincosf on 64 floats
        li       s0, 0
3:
        li       t0, 256
        bgeu     s0, t0, 4f
        lla      t1, in_sc
        add      t1, t1, s0
        flw      fa0, 0(t1)
        call     fast_sincosf
        lla      t1, out_sin
        add      t1, t1, s0
        fsw      fa0, 0(t1)
        lla      t1, out_cos
        add      t1, t1, s0
        fsw      fa1, 0(t1)
        addi     s0, s0, 4
        j        3b
4:
# 3. init_rope_freqs(out_rope, 128, 1000000.0f)
        lla      a0, out_rope
        li       a1, 128
        lla      t0, f_theta
        flw      fa0, 0(t0)
        call     init_rope_freqs

# 4. rmsnorm_avx2(out_rms, in_rms_x, in_rms_w, 128, 1e-6f)
        lla      a0, out_rms
        lla      a1, in_rms_x
        lla      a2, in_rms_w
        li       a3, 128
        lla      t0, f_eps
        flw      fa0, 0(t0)
        call     rmsnorm_avx2

# 5. silu_mul_avx2(in_gate, in_up, 64)
        lla      a0, in_gate
        lla      a1, in_up
        li       a2, 64
        call     silu_mul_avx2

# 6. matmul_q8_0_range (8 rows x 160 cols): v1 fp32 + v2 fp16 scales
        lla      a0, in_mm_x
        li       a1, 160
        call     quantize_x_q8_0
        li       a0, 0
        call     matmul_set_fp16
        MM       in_mm_w, out_mm, 0, 5
        MM       in_mm_w, out_mm, 5, 8
        li       a0, 1
        call     matmul_set_fp16
        MM       in_mm_w16, out_mm16, 0, 5
        MM       in_mm_w16, out_mm16, 5, 8

        WRITE    out_exp, 256
        WRITE    out_sin, 256
        WRITE    out_cos, 256
        WRITE    out_rope, 512
        WRITE    out_rms, 512
        WRITE    in_gate, 256
        WRITE    out_mm, 32
        WRITE    out_mm16, 32

        li       a0, 0
        call     sys_exit_group

        .section .rodata
        .balign  4
f_theta:
        .word    0x49742400                                 # 1000000.0f
f_eps:
        .word    0x358637BD                                 # 1.0e-6f

        .bss
        .balign  64
# Contiguous input block (read in one read_all)
in_exp:
        .skip    256
in_sc:
        .skip    256
in_rms_x:
        .skip    512
in_rms_w:
        .skip    512
in_gate:
        .skip    256
in_up:
        .skip    256
in_mm_x:
        .skip    640
in_mm_w:
        .skip    1440
in_mm_w16:
        .skip    1360

        .balign  64
out_exp:
        .skip    256
out_sin:
        .skip    256
out_cos:
        .skip    256
out_rope:
        .skip    512
out_rms:
        .skip    512
out_mm:
        .skip    32
out_mm16:
        .skip    32
