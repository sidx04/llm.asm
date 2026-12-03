# ============================================================================
# kt_rv64.s -- golden-vector kernel driver for the riscv64 port.
# Static, zero libc. Same record protocol as kt_x86.asm and kt_a64.s:
# +0 op, +8 rec_len, +16 out_off, +24 out_len, +32 a[12]
# Pointer arguments are stored as offsets from the record start.
#
# Every kernel call goes through call_checked, which loads canaries into
# s0-s11 and fs0-fs11, calls the kernel and verifies they (and sp) are
# unchanged afterwards (LP64D callee-saved contract).
# Ops the port does not have yet point at L_bad.
# Exit codes: 0 ok, 2 bad op, 3 callee-saved violation, 4 input too large,
#: 5 sp moved.
# ============================================================================

        .option  norelax                                                   # no gp, as nothing may be relaxed to gp-relative
        .include "constants.inc"

        .equ     IN_MAX, (96 * 1024 * 1024)
        .equ     R_OPLEN, 8
        .equ     R_OUTOFF, 16
        .equ     R_OUTLEN, 24
        .equ     A0, 32
        .equ     A1, 40
        .equ     A2, 48
        .equ     A3, 56
        .equ     A4, 64
        .equ     A5, 72
        .equ     NOPS, 51

# Registers kept across handlers: s0 = record, s1 = cursor, s2 = end.
# s3-s5 are handler scratch (h_file).
# P reg, field : reg = rec + [rec + field]
        .macro   P reg, field
        ld       \reg, \field(s0)
        add      \reg, \reg, s0
        .endm
        .macro   OUTP reg
        ld       \reg, R_OUTOFF(s0)
        add      \reg, \reg, s0
        .endm
        .macro   CALLK fn
        lla      t0, \fn
        call     call_checked
        .endm

        .text
        .global  _start
_start:
        lla      s1, inbuf                                                 # write pointer
        li       t4, IN_MAX
        add      t4, s1, t4                                                # buffer end
        li       t5, -4                                                    # -EINTR
1:
        sub      a2, t4, s1
        beqz     a2, L_too_big
        li       a0, 0
        mv       a1, s1
        li       a7, SYS_read
        ecall
        beq      a0, t5, 1b
        blez     a0, 2f
        add      s1, s1, a0
        j        1b
2:
        mv       s2, s1                                                    # end
        lla      s1, inbuf                                                 # cursor
L_rec:
        bgeu     s1, s2, L_end
        mv       s0, s1
        ld       t1, 0(s0)
        li       t2, NOPS
        bgeu     t1, t2, L_bad
        lla      t2, jt
        slli     t1, t1, 3
        add      t2, t2, t1
        ld       t2, 0(t2)
        jr       t2
L_after:
        ld       a2, R_OUTLEN(s0)
        beqz     a2, 3f
        li       a0, 1
        OUTP     a1
        call     sys_write_all
3:
        ld       t1, R_OPLEN(s0)
        add      s1, s1, t1
        j        L_rec
L_end:
        li       a0, 0
        call     sys_exit_group
L_bad:
        li       a0, 2
        call     sys_exit_group
L_too_big:
        li       a0, 4
        call     sys_exit_group

# ---------------------------------------------------------------- math ----
h_expf8:
        P        t1, A0
        flw      fa0, 0(t1)
        flw      fa1, 4(t1)
        flw      fa2, 8(t1)
        flw      fa3, 12(t1)
        flw      fa4, 16(t1)
        flw      fa5, 20(t1)
        flw      fa6, 24(t1)
        flw      fa7, 28(t1)
        CALLK    fast_expf_avx2
        OUTP     t1
        fsw      fa0, 0(t1)
        fsw      fa1, 4(t1)
        fsw      fa2, 8(t1)
        fsw      fa3, 12(t1)
        fsw      fa4, 16(t1)
        fsw      fa5, 20(t1)
        fsw      fa6, 24(t1)
        fsw      fa7, 28(t1)
        j        L_after
h_expf1:
        flw      fa0, A0(s0)
        CALLK    fast_expf_scalar
        OUTP     t1
        fsw      fa0, 0(t1)
        j        L_after
h_sincos64:
        fld      fa0, A0(s0)
        CALLK    fast_sincos_f64
        OUTP     t1
        fsd      fa0, 0(t1)
        fsd      fa1, 8(t1)
        j        L_after
h_sincosf:
        flw      fa0, A0(s0)
        CALLK    fast_sincosf
        OUTP     t1
        fsw      fa0, 0(t1)
        fsw      fa1, 4(t1)
        j        L_after
h_log64:
        fld      fa0, A0(s0)
        CALLK    log_f64
        OUTP     t1
        fsd      fa0, 0(t1)
        j        L_after
h_exp64:
        fld      fa0, A0(s0)
        CALLK    exp_f64
        OUTP     t1
        fsd      fa0, 0(t1)
        j        L_after

h_initrope:
        OUTP     a0
        ld       a1, A0(s0)
        flw      fa0, A1(s0)
        CALLK    init_rope_freqs
        j        L_after
h_ropecs:
        OUTP     a0
        P        a1, A3
        P        a2, A0
        ld       a3, A1(s0)
        ld       a4, A2(s0)
        CALLK    compute_rope_cs
        j        L_after
h_ropeapply:
        OUTP     a0
        P        a1, A0
        P        a2, A1
        ld       a3, A2(s0)
        ld       a4, A3(s0)
        CALLK    rope_apply_avx2
        j        L_after
h_silu:
        OUTP     a0
        P        a1, A0
        ld       a2, A1(s0)
        CALLK    silu_mul_avx2
        j        L_after
h_vecadd:
        OUTP     a0
        P        a1, A0
        ld       a2, A1(s0)
        CALLK    vec_add_avx2
        j        L_after
h_scalef:
        OUTP     a0
        ld       a1, A0(s0)
        flw      fa0, A1(s0)
        CALLK    scale_f32_avx2
        j        L_after

h_rms:
        OUTP    a0
        P       a1, A0
        P       a2, A1
        ld      a3, A2(s0)
        flw     fa0, A3(s0)
        CALLK   rmsnorm_avx2
        j       L_after
h_softmax:
        OUTP    a0
        ld      a1, A0(s0)
        CALLK   softmax_avx2
        j       L_after
# rv64-only op 38: softmax_ml_avx2 on the output buffer (n floats, then ml[2])
h_softmax_ml:
        OUTP    a0
        ld      a1, A0(s0)
        slli    a2, a1, 2
        add     a2, a0, a2
        CALLK   softmax_ml_avx2
        j       L_after
h_argmax:
        P       a0, A0
        ld      a1, A1(s0)
        CALLK   argmax_f32
        OUTP    t1
        sd      a0, 0(t1)
        j       L_after
h_sample:
        P       a0, A0
        OUTP    a1
        addi    a1, a1, 16
        ld      a2, A1(s0)
        flw     fa0, A2(s0)
        flw     fa1, A3(s0)
        OUTP    a3
        addi    a3, a3, 8
        CALLK   sample_top_p
        OUTP    t1
        sd      a0, 0(t1)
        j       L_after
# -------------------------------------------------------------- matmul ----
h_setfp16:
        ld      a0, A0(s0)
        CALLK   matmul_set_fp16
        lla     t1, g_fp16_scales
        lw      t1, 0(t1)
        OUTP    t2
        sw      t1, 0(t2)
        j       L_after
h_quant:
        P       a0, A0
        ld      a1, A1(s0)
        CALLK   quantize_x_q8_0
        OUTP    a0
        lla     a1, q8_xq
        ld      a2, A1(s0)
        call    memcpy_
        ld      a2, A1(s0)
        OUTP    a0
        add     a0, a0, a2
        lla     a1, q8_xs
        srli    a2, a2, 3
        call    memcpy_
        j       L_after
h_dequant:
        ld      a0, A0(s0)
        CALLK   matmul_set_fp16
        P       a0, A1
        OUTP    a1
        ld      a2, A2(s0)
        CALLK   dequant_row_q8_0
        j       L_after
h_matmul:
        ld      a0, A0(s0)
        CALLK   matmul_set_fp16
        P       a0, A2
        ld      a1, A3(s0)
        CALLK   quantize_x_q8_0
        P       a0, A1
        P       a1, A2
        OUTP    a2
        ld      a3, A3(s0)
        ld      a4, A4(s0)
        ld      a5, A5(s0)
        CALLK   matmul_q8_0_range
        j       L_after
h_dot:
        P       a0, A0
        P       a1, A1
        ld      a2, A2(s0)
        CALLK   dot_f32_avx2
        OUTP    t1
        fsw     fa0, 0(t1)
        j       L_after
h_saxpy:
        OUTP    a0
        P       a1, A0
        ld      a2, A1(s0)
        flw     fa0, A2(s0)
        CALLK   saxpy_f32_avx2
        j       L_after

# memcpy_(a0 dst, a1 src, a2 n) bytewise
memcpy_:
        beqz    a2, 2f
1:
        lbu     t1, 0(a1)
        sb      t1, 0(a0)
        addi    a0, a0, 1
        addi    a1, a1, 1
        addi    a2, a2, -1
        bnez    a2, 1b
2:
        ret

# ------------------------------------------------------------ syscalls ----
h_strlen:
        P        a0, A0
        CALLK    str_len
        OUTP     t1
        sd       a0, 0(t1)
        j        L_after
h_streq:
        P        a0, A0
        P        a1, A1
        CALLK    str_eq
        OUTP     t1
        sd       a0, 0(t1)
        j        L_after
h_parseu64:
        P        a0, A0
        CALLK    parse_u64
        OUTP     t1
        sd       a0, 0(t1)
        j        L_after
h_parsef32:
        P        a0, A0
        CALLK    parse_f32
        OUTP     t1
        fsw      fa0, 0(t1)
        j        L_after
h_writeu64:
        li       a0, 1
        ld       a1, A0(s0)
        CALLK    write_u64
        j        L_after
h_writef64:
        li       a0, 1
        fld      fa0, A0(s0)
        CALLK    write_f64_2dp
        j        L_after
h_writecstr:
        li       a0, 1
        P        a1, A0
        CALLK    write_cstr
        j        L_after
# h_file: write a file, read it back (fstat size, mmap), check a fresh
# anonymous mapping is zero, check the clock moves forward. s3-s5 scratch.
h_file:
        P        a0, A0
        CALLK    sys_openat_wr
        mv       s3, a0
        mv       a0, s3
        P        a1, A1
        ld       a2, A2(s0)
        CALLK    sys_write_all
        mv       a0, s3
        CALLK    sys_close
        P        a0, A0
        CALLK    sys_openat_ro
        mv       s3, a0
        lla      a1, statbuf
        CALLK    sys_fstat
        lla      t1, statbuf
        ld       s4, STAT_ST_SIZE(t1)
        mv       a0, s4
        call     write_q
        mv       a0, s4
        mv       a1, s3
        CALLK    sys_mmap_file
        mv       s5, a0
        li       a0, 1
        mv       a1, s5
        mv       a2, s4
        CALLK    sys_write_all
        mv       a0, s5
        mv       a1, s4
        CALLK    sys_munmap
        mv       a0, s3
        CALLK    sys_close
        li       a0, 65536
        CALLK    sys_mmap_anon
        mv       s5, a0
        li       t1, 0                                                     # OR of every word
        li       t2, 0                                                     # offset
        li       t4, 65536
4:
        add      t3, s5, t2
        ld       t3, 0(t3)
        or       t1, t1, t3
        addi     t2, t2, 8
        bltu     t2, t4, 4b
        li       t3, 4096
        add      t3, s5, t3
        sd       t1, 0(t3)
        mv       a0, t1
        call     write_q
        mv       a0, s5
        li       a1, 65536
        CALLK    sys_munmap
        CALLK    sys_clock_ns
        mv       s3, a0
        CALLK    sys_clock_ns
        li       t1, 0
        beqz     s3, 5f
        bltu     a0, s3, 5f
        li       t1, 1
5:
        mv       a0, t1
        call     write_q
        j        L_after

# ----------------------------------------------------------------------------
# write_q(a0 = u64): write the 8 bytes of a0 to stdout.
# ----------------------------------------------------------------------------
write_q:
        addi     sp, sp, -16
        sd       ra, 8(sp)
        lla      t1, tmpq
        sd       a0, 0(t1)
        li       a0, 1
        mv       a1, t1
        li       a2, 8
        call     sys_write_all
        ld       ra, 8(sp)
        addi     sp, sp, 16
        ret

# ----------------------------------------------------------------------------
# call_checked: t0 = kernel; args in a0-a7 / fa0-fa7 pass through untouched,
# results in a0/a1/fa0/fa1 come back untouched. Only t1/t2 are used here.
# ----------------------------------------------------------------------------
        .equ     CC_FRAME, 208
call_checked:
        addi     sp, sp, -CC_FRAME
        sd       ra, 0(sp)
        .irp     r, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
        sd       s\r, (8 + 8 * \r)(sp)
        fsd      fs\r, (104 + 8 * \r)(sp)
        .endr
        lla      t1, cc_sp
        sd       sp, 0(t1)
        .irp     r, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
        li       s\r, (0xCA5E000000000000 | \r)
        li       t1, (0xD00D000000000000 | \r)
        fmv.d.x  fs\r, t1
        .endr
        jalr     ra, t0, 0
        lla      t1, cc_sp
        ld       t1, 0(t1)
        bne      sp, t1, cc_sp_fail
        .irp     r, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
        li       t1, (0xCA5E000000000000 | \r)
        bne      s\r, t1, cc_fail
        li       t1, (0xD00D000000000000 | \r)
        fmv.x.d  t2, fs\r
        bne      t2, t1, cc_fail
        .endr
        .irp     r, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
        ld       s\r, (8 + 8 * \r)(sp)
        fld      fs\r, (104 + 8 * \r)(sp)
        .endr
        ld       ra, 0(sp)
        addi     sp, sp, CC_FRAME
        ret
cc_fail:
        lla      a0, msg_abi
        call     str_len
        mv       a2, a0
        li       a0, 2
        lla      a1, msg_abi
        call     sys_write_all
        li       a0, 3
        call     sys_exit_group
cc_sp_fail:
        li       a0, 5
        call     sys_exit_group

        .section .rodata
        .balign  8
jt:
        .quad    L_bad                                                     # 0
        .quad    h_expf8, h_expf1, h_sincos64, h_sincosf, h_log64, h_exp64 # 1-6
        .quad   h_initrope, h_ropecs, h_ropeapply, h_rms, h_softmax, h_silu   # 7-12
        .quad   h_vecadd, h_argmax, h_sample, h_setfp16, h_quant, h_dequant, h_matmul, h_dot # 13-20
        .quad   h_saxpy, L_bad, h_scalef                                    # 21-23
        .rept    6
        .quad    L_bad                                                     # 24-29: not ported yet
        .endr
        .quad    h_strlen, h_streq, h_parseu64, h_parsef32                 # 30-33
        .quad    h_writeu64, h_writef64, h_writecstr, h_file               # 34-37
        .quad   h_softmax_ml                                       # 38: rv64-only
        .rept    12
        .quad    L_bad                                                     # 39-50
        .endr
        .if      (. - jt) / 8 - NOPS
        .error   "jump table size != NOPS"
        .endif

msg_abi:
        .asciz  "kt_rv64: LP64D callee-saved register violated\n"

        .bss
        .balign  64
inbuf:
        .skip    IN_MAX
        .balign  64
statbuf:
        .skip    256
tmpq:
        .skip    8
cc_sp:
        .skip    8
