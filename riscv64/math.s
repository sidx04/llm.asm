# ============================================================================
# math.s -- scalar FP math primitives (zero libm), riscv64 port of
# aarch64/math.s (itself a port of shared/math.asm). Bit-exact with the x86
# AVX2/FMA original: every lane sees the x86 sequence of operations.
#
# ABI: LP64D for every function (no NON-STANDARD register contracts). An x86
# ymm argument or result of 8 floats is passed in fa0..fa7, lane i in fa<i>.
#
# Functions:
# fast_expf_avx2 : fa0..fa7 -> fa0..fa7 8 x f32 exp
# fast_expf_scalar : fa0 -> fa0
# fast_sincos_f64 : fa0 -> fa0 (sin), fa1 (cos) f64
# fast_sincosf : fa0 -> fa0 (sin), fa1 (cos) f32
# log_f64 : fa0 -> fa0 (defined for every bit pattern)
# exp_f64 : fa0 -> fa0
# init_rope_freqs : (a0 double *out, a1 head_dim, fa0 rope_theta)
# compute_rope_cs : (a0 cos_out, a1 sin_out, a2 const double *inv_freq,
# a3 half_dim, a4 pos)
# rope_apply_avx2 : (a0 float *vec, a1 cos_b, a2 sin_b, a3 n_heads, a4 head_dim)
# silu_mul_avx2 : (a0 float *gate_inout, a1 const float *up, a2 n)
# scale_f32_avx2 : (a0 float *x_inout, a1 n, fa0 alpha)
# vec_add_avx2 : (a0 float *dst_inout, a1 const float *src, a2 n)
#   rmsnorm_avx2     : (a0 out, a1 x, a2 w, a3 n, fa0 eps)
#   softmax_avx2     : (a0 float *x, a1 n)
#   softmax_ml_avx2  : (a0 float *x, a1 n, a2 float ml[2] or 0)
#   argmax_f32       : (a0 const float *x, a1 n) -> a0
#   sample_top_p     : (a0 logits, a1 probs, a2 vocab, fa0 temp, fa1 topp,
#                       a3 uint64 *rng_state) -> a0
# ============================================================================

        .option      norelax                                # no gp: nothing may be relaxed to gp-relative
        .include     "constants.inc"

        .text

        .global      fast_expf_avx2
        .global      fast_expf_scalar
        .global      fast_sincos_f64
        .global      fast_sincosf
        .global      log_f64
        .global      exp_f64
        .global      init_rope_freqs
        .global      compute_rope_cs
        .global      rope_apply_avx2
        .global      silu_mul_avx2
        .global      scale_f32_avx2
        .global      vec_add_avx2
        .global rmsnorm_avx2
        .global softmax_avx2
        .global softmax_ml_avx2
        .global argmax_f32
        .global sample_top_p

# ----------------------------------------------------------------------------
# RNDD fd, fs: fd = round-to-nearest-even of the double fs, as x86
# vroundsd mode 0 / A64 frintn: values with |fs| >= 2^52, Inf and NaN come
# back unchanged, and a zero result keeps the sign of fs. fd may be fs.
# Clobbers t3, t4, ft11.
# ----------------------------------------------------------------------------
        .macro       RNDD fd, fs
        fmv.x.d      t3, \fs
        srli         t3, t3, 52
        andi         t3, t3, 0x7FF
        li           t4, 1075                               # biased exponent of 2^52
        bgeu         t3, t4, .Lrndd_big\@
        fcvt.l.d     t3, \fs, rne
        fcvt.d.l     ft11, t3, rne                          # exact: |value| < 2^53
        fsgnj.d      \fd, ft11, \fs                         # sign of fs (fs may be fd)
        j            .Lrndd_end\@
.Lrndd_big\@:
        fmv.d        \fd, \fs
.Lrndd_end\@:
        .endm

# x86 vcvtsd2si / vcvttsd2si give INT64_MIN for NaN and overflow; RISC-V
# fcvt.l.d gives INT64_MAX for NaN and +overflow (INT64_MIN for -overflow).
# No double converts to exactly INT64_MAX, so mapping it covers both.
        .macro       X86_I64 r, tmp
        li           \tmp, -1
        srli         \tmp, \tmp, 1                          # INT64_MAX
        bne          \r, \tmp, .Lx86i64\@
        addi         \r, \tmp, 1                            # INT64_MIN
.Lx86i64\@:
        .endm

# ----------------------------------------------------------------------------
# EXPF x: one lane of fast_expf_avx2, in place on the float register x.
# t0 = .Lexpc. Clobbers t1, t2, ft0-ft3.
# mask = (x >= exp_lo) (_CMP_GE_OS: false on NaN)
# x = vmaxps(x, lo) = (x > lo) ? x : lo ; x = vminps(x, hi) = (x < hi) ? x : hi
# k = rne(x * log2e) ; r = (x - k*ln2_hi) - k*ln2_lo (both fused)
# p = Horner c6..c2, 1, 1 (fused) ; result = p * 2^k, +0.0 where !mask
# ----------------------------------------------------------------------------
        .macro       EXPF x
        flw          ft0, 0(t0)                             # exp_lo
        fle.s        t1, ft0, \x                            # mask
        fmv.s        ft1, \x
        flt.s        t2, ft0, ft1
        bnez         t2, .Lexpf_a\@
        fmv.s        ft1, ft0
.Lexpf_a\@:
        flw          ft0, 4(t0)                             # exp_hi
        flt.s        t2, ft1, ft0
        bnez         t2, .Lexpf_b\@
        fmv.s        ft1, ft0
.Lexpf_b\@:
        flw          ft0, 8(t0)                             # log2e
        fmul.s       ft2, ft1, ft0, rne
        fcvt.w.s     t2, ft2, rne                           # k (|x * log2e| < 2^8 after the clamp)
        fcvt.s.w     ft3, t2, rne
        fsgnj.s      ft3, ft3, ft2                          # k_f = frintn(x * log2e)
        flw          ft0, 12(t0)                            # ln2_hi
        fnmsub.s     ft1, ft3, ft0, ft1, rne
        flw          ft0, 16(t0)                            # ln2_lo
        fnmsub.s     ft1, ft3, ft0, ft1, rne                # r
        flw          ft2, 20(t0)                            # c6
        flw          ft0, 24(t0)                            # c5
        fmadd.s      ft2, ft2, ft1, ft0, rne
        flw          ft0, 28(t0)                            # c4
        fmadd.s      ft2, ft2, ft1, ft0, rne
        flw          ft0, 32(t0)                            # c3
        fmadd.s      ft2, ft2, ft1, ft0, rne
        flw          ft0, 36(t0)                            # c2
        fmadd.s      ft2, ft2, ft1, ft0, rne
        flw          ft0, 40(t0)                            # 1.0
        fmadd.s      ft2, ft2, ft1, ft0, rne
        fmadd.s      ft2, ft2, ft1, ft0, rne                # poly
        addi         t2, t2, 127
        slli         t2, t2, 23
        fmv.w.x      ft0, t2                                # 2^k
        fmul.s       \x, ft2, ft0, rne
        bnez         t1, .Lexpf_c\@
        fmv.w.x      \x, zero                               # flush underflowed / NaN lanes to +0.0
.Lexpf_c\@:
        .endm

# ----------------------------------------------------------------------------
# fa0..fa7 = fast_expf_avx2(fa0..fa7)
# ----------------------------------------------------------------------------
        .type        fast_expf_avx2, %function
fast_expf_avx2:
        lla          t0, .Lexpc
        EXPF         fa0
        EXPF         fa1
        EXPF         fa2
        EXPF         fa3
        EXPF         fa4
        EXPF         fa5
        EXPF         fa6
        EXPF         fa7
        ret
        .size        fast_expf_avx2, . - fast_expf_avx2

# ----------------------------------------------------------------------------
# fa0 = fast_expf_scalar(fa0)
# x86 broadcasts xmm0 to all 8 lanes and calls fast_expf_avx2; every lane is
# independent, so one lane gives the same result.
# ----------------------------------------------------------------------------
        .type        fast_expf_scalar, %function
fast_expf_scalar:
        lla          t0, .Lexpc
        EXPF         fa0
        ret
        .size        fast_expf_scalar, . - fast_expf_scalar

# ----------------------------------------------------------------------------
# (fa0 = sin, fa1 = cos) = fast_sincos_f64(fa0 = angle)
# Cody-Waite FP64 reduction by pi/2 + degree-11/10 Taylor polynomial.
# Clobbers t0-t4, ft1-ft4, ft11.
# ----------------------------------------------------------------------------
        .type        fast_sincos_f64, %function
fast_sincos_f64:
        lla          t0, .Ld
        fld          ft1, 56(t0)                            # inv_pio2
        fmul.d       ft1, fa0, ft1, rne
        RNDD         ft1, ft1                               # q_d = round(x * 2/pi)
        fcvt.l.d     t1, ft1, rne                           # q
        X86_I64      t1, t2

        fld          ft2, 64(t0)                            # pio2_hi
        fnmsub.d     fa0, ft1, ft2, fa0, rne                # r = x - q_d*pio2_hi (fused)
        fld          ft2, 72(t0)                            # pio2_lo
        fnmsub.d     fa0, ft1, ft2, fa0, rne                # r -= q_d*pio2_lo (fused)

        fmul.d       ft2, fa0, fa0, rne                     # r^2

# sin(r) = r * (1 + r2*(s1 + r2*(s2 + r2*(s3 + r2*(s4 + r2*s5)))))
        fld          ft3, 112(t0)                           # s5
        fld          ft4, 104(t0)                           # s4
        fmadd.d      ft3, ft3, ft2, ft4, rne
        fld          ft4, 96(t0)                            # s3
        fmadd.d      ft3, ft3, ft2, ft4, rne
        fld          ft4, 88(t0)                            # s2
        fmadd.d      ft3, ft3, ft2, ft4, rne
        fld          ft4, 80(t0)                            # s1
        fmadd.d      ft3, ft3, ft2, ft4, rne
        fld          ft4, 0(t0)                             # 1.0
        fmadd.d      ft3, ft3, ft2, ft4, rne
        fmul.d       ft3, ft3, fa0, rne                     # sin(r)

# cos(r) = 1 + r2*(c1 + r2*(c2 + r2*(c3 + r2*(c4 + r2*c5))))
        fld          ft4, 152(t0)                           # c5
        fld          ft1, 144(t0)                           # c4
        fmadd.d      ft4, ft4, ft2, ft1, rne
        fld          ft1, 136(t0)                           # c3
        fmadd.d      ft4, ft4, ft2, ft1, rne
        fld          ft1, 128(t0)                           # c2
        fmadd.d      ft4, ft4, ft2, ft1, rne
        fld          ft1, 120(t0)                           # c1
        fmadd.d      ft4, ft4, ft2, ft1, rne
        fld          ft1, 0(t0)                             # 1.0
        fmadd.d      ft4, ft4, ft2, ft1, rne                # cos(r)

        andi         t1, t1, 3
        beqz         t1, 1f
        li           t2, 1
        beq          t1, t2, 2f
        li           t2, 2
        beq          t1, t2, 3f
        fneg.d       fa0, ft4                               # q == 3: sin = -cos_r, cos = sin_r
        fmv.d        fa1, ft3
        ret
1:
        fmv.d        fa0, ft3                               # q == 0
        fmv.d        fa1, ft4
        ret
2:
        fmv.d        fa0, ft4                               # q == 1: sin = cos_r, cos = -sin_r
        fneg.d       fa1, ft3
        ret
3:
        fneg.d       fa0, ft3                               # q == 2: sin = -sin_r, cos = -cos_r
        fneg.d       fa1, ft4
        ret
        .size        fast_sincos_f64, . - fast_sincos_f64

# ----------------------------------------------------------------------------
# (fa0 = sin_f32, fa1 = cos_f32) = fast_sincosf(fa0 = angle_f32)
# ----------------------------------------------------------------------------
        .type        fast_sincosf, %function
fast_sincosf:
        addi         sp, sp, -16
        sd           ra, 8(sp)
        fcvt.d.s     fa0, fa0
        call         fast_sincos_f64
        fcvt.s.d     fa0, fa0, rne
        fcvt.s.d     fa1, fa1, rne
        ld           ra, 8(sp)
        addi         sp, sp, 16
        ret
        .size        fast_sincosf, . - fast_sincosf

# ----------------------------------------------------------------------------
# fa0 = log_f64(fa0 = x > 0)
# Exact range reduction x = m * 2^e with m in [sqrt(2)/2, sqrt(2)], then
# ln(m) = 2*u*(1 + u^2/3 + ... + u^12/13), u = (m-1)/(m+1).
# Defined (bit-exact with x86) for every 64-bit input pattern: m is built
# from the mantissa bits, so it is never NaN. Clobbers t0-t3, ft1-ft4.
# ----------------------------------------------------------------------------
        .type        log_f64, %function
log_f64:
        fmv.x.d      t1, fa0
        srli         t2, t1, 52
        andi         t2, t2, 0x7FF
        addi         t2, t2, -1023                          # e
        slli         t1, t1, 12
        srli         t1, t1, 12                             # mantissa
        li           t3, 0x3FF0000000000000
        or           t1, t1, t3
        fmv.d.x      fa0, t1                                # m in [1, 2)

        lla          t0, .Ld
        fld          ft1, 16(t0)                            # sqrt2
        flt.d        t3, fa0, ft1
        bnez         t3, 1f                                 # x86 jb (below)
        fld          ft1, 8(t0)                             # 0.5
        fmul.d       fa0, fa0, ft1, rne
        addi         t2, t2, 1
1:
        fld          ft1, 0(t0)                             # 1.0
        fsub.d       ft2, fa0, ft1, rne
        fadd.d       ft3, fa0, ft1, rne
        fdiv.d       fa0, ft2, ft3, rne                     # u
        fmul.d       ft2, fa0, fa0, rne                     # u^2

        fld          ft3, 200(t0)                           # 1/13
        fld          ft4, 192(t0)                           # 1/11
        fmadd.d      ft3, ft3, ft2, ft4, rne
        fld          ft4, 184(t0)                           # 1/9
        fmadd.d      ft3, ft3, ft2, ft4, rne
        fld          ft4, 176(t0)                           # 1/7
        fmadd.d      ft3, ft3, ft2, ft4, rne
        fld          ft4, 168(t0)                           # 1/5
        fmadd.d      ft3, ft3, ft2, ft4, rne
        fld          ft4, 160(t0)                           # 1/3
        fmadd.d      ft3, ft3, ft2, ft4, rne
        fld          ft4, 0(t0)                             # 1.0
        fmadd.d      ft3, ft3, ft2, ft4, rne
        fmul.d       ft3, ft3, fa0, rne
        fadd.d       ft3, ft3, ft3, rne                     # ln(m)

        fcvt.d.l     ft4, t2, rne                           # (double)e
        fld          ft1, 24(t0)                            # ln2
        fmadd.d      fa0, ft4, ft1, ft3, rne                # ln(m) + e*ln2 (fused)
        ret
        .size        log_f64, . - log_f64

# ----------------------------------------------------------------------------
# fa0 = exp_f64(fa0 = x)
# Range reduction + degree-10 Taylor polynomial in FP64.
# Clobbers t0-t4, ft1-ft3, ft11.
# ----------------------------------------------------------------------------
        .type        exp_f64, %function
exp_f64:
        lla          t0, .Ld
        fld          ft1, 32(t0)                            # log2e
        fmul.d       ft1, fa0, ft1, rne
        RNDD         ft1, ft1                               # k_d
        fcvt.l.d     t1, ft1, rne                           # k
        X86_I64      t1, t2

        fld          ft2, 40(t0)                            # ln2_hi
        fnmsub.d     fa0, ft1, ft2, fa0, rne
        fld          ft2, 48(t0)                            # ln2_lo (0.0)
        fnmsub.d     fa0, ft1, ft2, fa0, rne                # r

        fld          ft3, 264(t0)                           # e10
        fld          ft2, 256(t0)                           # e9
        fmadd.d      ft3, ft3, fa0, ft2, rne
        fld          ft2, 248(t0)                           # e8
        fmadd.d      ft3, ft3, fa0, ft2, rne
        fld          ft2, 240(t0)                           # e7
        fmadd.d      ft3, ft3, fa0, ft2, rne
        fld          ft2, 232(t0)                           # e6
        fmadd.d      ft3, ft3, fa0, ft2, rne
        fld          ft2, 224(t0)                           # e5
        fmadd.d      ft3, ft3, fa0, ft2, rne
        fld          ft2, 216(t0)                           # e4
        fmadd.d      ft3, ft3, fa0, ft2, rne
        fld          ft2, 208(t0)                           # e3
        fmadd.d      ft3, ft3, fa0, ft2, rne
        fld          ft2, 8(t0)                             # 0.5
        fmadd.d      ft3, ft3, fa0, ft2, rne
        fld          ft2, 0(t0)                             # 1.0
        fmadd.d      ft3, ft3, fa0, ft2, rne
        fmadd.d      ft3, ft3, fa0, ft2, rne

        addi         t1, t1, 1023
        slli         t1, t1, 52
        fmv.d.x      ft2, t1                                # 2^k
        fmul.d       fa0, ft3, ft2, rne
# |x| near DBL_MAX: x*log2e overflows to inf and the ln2_lo step makes
# inf*0 -> default NaN: 0xFFF8.. on x86, canonical 0x7FF8.. here. For
# finite x no other NaN can reach here, so map it to x86's.
        fmv.x.d      t1, fa0
        li           t2, 0x7FF8000000000000
        bne          t1, t2, 1f
        li           t2, 0xFFF8000000000000
        fmv.d.x      fa0, t2
1:
        ret
        .size        exp_f64, . - exp_f64

# ----------------------------------------------------------------------------
# void init_rope_freqs(double *out, uint64 head_dim, float rope_theta)
# a0 = out (head_dim/2 doubles), a1 = head_dim, fa0 = rope_theta
# inv_freq[i] = exp_f64( -ln(rope_theta) * (2*i) / head_dim )
# ----------------------------------------------------------------------------
        .type        init_rope_freqs, %function
init_rope_freqs:
        addi         sp, sp, -48
        sd           ra, 40(sp)
        sd           s0, 32(sp)
        sd           s1, 24(sp)
        sd           s2, 16(sp)
        fsd          fs0, 8(sp)
        mv           s0, a0                                 # out
        mv           s1, a1                                 # head_dim
        fcvt.d.s     fa0, fa0
        call         log_f64                                # ln(rope_theta)
        fcvt.d.l     ft0, s1, rne                           # (double)head_dim (signed, as cvtsi2sd)
        fdiv.d       fa0, fa0, ft0, rne
        fneg.d       fs0, fa0                               # step = -ln(theta) / head_dim
        srli         s1, s1, 1                              # half_dim
        li           s2, 0
1:
        bgeu         s2, s1, 2f
        slli         t0, s2, 1                              # 2*i
        fcvt.d.l     fa0, t0, rne
        fmul.d       fa0, fa0, fs0, rne
        call         exp_f64
        slli         t0, s2, 3
        add          t0, s0, t0
        fsd          fa0, 0(t0)
        addi         s2, s2, 1
        j            1b
2:
        fld          fs0, 8(sp)
        ld           s2, 16(sp)
        ld           s1, 24(sp)
        ld           s0, 32(sp)
        ld           ra, 40(sp)
        addi         sp, sp, 48
        ret
        .size        init_rope_freqs, . - init_rope_freqs

# ----------------------------------------------------------------------------
# void compute_rope_cs(float *cos_out, float *sin_out, const double *inv_freq,
# uint64 half_dim, uint64 pos)
# a0 = cos_out, a1 = sin_out, a2 = inv_freq, a3 = half_dim, a4 = pos
# ----------------------------------------------------------------------------
        .type        compute_rope_cs, %function
compute_rope_cs:
        addi         sp, sp, -64
        sd           ra, 56(sp)
        sd           s0, 48(sp)
        sd           s1, 40(sp)
        sd           s2, 32(sp)
        sd           s3, 24(sp)
        sd           s4, 16(sp)
        fsd          fs0, 8(sp)
        mv           s0, a0                                 # cos_out
        mv           s1, a1                                 # sin_out
        mv           s2, a2                                 # inv_freq
        mv           s3, a3                                 # half_dim
        fcvt.d.l     fs0, a4, rne                           # (double)pos
        li           s4, 0
1:
        bgeu         s4, s3, 2f
        slli         t0, s4, 3
        add          t0, s2, t0
        fld          ft0, 0(t0)
        fmul.d       fa0, fs0, ft0, rne                     # angle = pos * inv_freq[i]
        call         fast_sincos_f64
        fcvt.s.d     fa0, fa0, rne
        fcvt.s.d     fa1, fa1, rne
        slli         t0, s4, 2
        add          t1, s1, t0
        fsw          fa0, 0(t1)                             # sin_out[i]
        add          t1, s0, t0
        fsw          fa1, 0(t1)                             # cos_out[i]
        addi         s4, s4, 1
        j            1b
2:
        fld          fs0, 8(sp)
        ld           s4, 16(sp)
        ld           s3, 24(sp)
        ld           s2, 32(sp)
        ld           s1, 40(sp)
        ld           s0, 48(sp)
        ld           ra, 56(sp)
        addi         sp, sp, 64
        ret
        .size        compute_rope_cs, . - compute_rope_cs

# ----------------------------------------------------------------------------
# void rope_apply_avx2(float *vec, const float *cos_b, const float *sin_b,
# uint64 n_heads, uint64 head_dim)
# a0 = vec [n_heads, head_dim], a1 = cos_b [half], a2 = sin_b [half],
# a3 = n_heads, a4 = head_dim. x86 steps 8 lanes over the half (half_dim a
# multiple of 8); every lane is independent, so 8 elements per step here.
# Split-half (NeoX / Qwen3) RoPE:
# out1 = x1 * cos - x2 * sin (vmulps + vfnmadd231ps)
# out2 = x2 * cos + x1 * sin (vmulps + vfmadd231ps)
# ----------------------------------------------------------------------------
        .type        rope_apply_avx2, %function
rope_apply_avx2:
        srli         t0, a4, 1
        slli         t0, t0, 2                              # half_bytes
        add          t1, t0, t0                             # head_bytes
1:
        beqz         a3, 4f
        add          t2, a0, t0                             # x2_ptr
        li           t3, 0                                  # byte offset
2:
        bgeu         t3, t0, 3f
        add          t4, a0, t3
        flw          ft0, 0(t4)                             # x1
        add          t6, t2, t3
        flw          ft1, 0(t6)                             # x2
        add          a5, a1, t3
        flw          ft2, 0(a5)                             # cos
        add          a5, a2, t3
        flw          ft3, 0(a5)                             # sin
        fmul.s       ft4, ft0, ft2, rne
        fnmsub.s     ft4, ft1, ft3, ft4, rne                # x1*cos - x2*sin
        fmul.s       ft5, ft1, ft2, rne
        fmadd.s      ft5, ft0, ft3, ft5, rne                # x2*cos + x1*sin
        fsw          ft4, 0(t4)
        fsw          ft5, 0(t6)
        addi         t3, t3, 4
        j            2b
3:
        add          a0, a0, t1                             # next head
        addi         a3, a3, -1
        j            1b
4:
        ret
        .size        rope_apply_avx2, . - rope_apply_avx2

# ----------------------------------------------------------------------------
# void silu_mul_avx2(float *gate_inout, const float *up, uint64 n)
# a0 = gate, a1 = up, a2 = n (multiple of 8)
# Overflow-free branchless SiLU * up, per lane:
# e = exp(-|x|) in [0, 1]
# num = (x sign bit set) ? e : 1.0 (vblendvps on sign bit of x)
# out = (num * x / (1.0 + e)) * up
# Calls fast_expf_avx2 on 8 lanes per step; state in s0-s3, fs0 = 1.0.
# ----------------------------------------------------------------------------
        .macro       SILU_LANE i, e
        flw          ft0, (4 * \i)(t1)                      # x
        fmv.x.w      t3, ft0
        fmv.s        ft2, fs0                               # num = 1.0
        bgez         t3, .Lsilu\@                           # sign bit clear (as a 32-bit int)
        fmv.s        ft2, \e                                # num = e
.Lsilu\@:
        fadd.s       ft3, \e, fs0, rne                      # 1 + e
        fmul.s       ft2, ft2, ft0, rne                     # num * x
        fdiv.s       ft2, ft2, ft3, rne                     # silu(x)
        flw          ft1, (4 * \i)(t2)                      # up
        fmul.s       ft2, ft2, ft1, rne                     # * up
        fsw          ft2, (4 * \i)(t1)
        .endm
        .macro       NEG_ABS_LANE i, f
        flw          \f, (4 * \i)(t1)
        fabs.s       \f, \f                                 # |x| (bitwise, as vandps)
        fneg.s       \f, \f                                 # -|x| (bitwise, as vxorps)
        .endm

        .type        silu_mul_avx2, %function
silu_mul_avx2:
        addi         sp, sp, -48
        sd           ra, 40(sp)
        sd           s0, 32(sp)
        sd           s1, 24(sp)
        sd           s2, 16(sp)
        sd           s3, 8(sp)
        fsd          fs0, 0(sp)
        mv           s0, a0                                 # gate
        mv           s1, a1                                 # up
        slli         s2, a2, 2                              # n_bytes
        li           t0, 0x3F800000
        fmv.w.x      fs0, t0                                # 1.0
        li           s3, 0
1:
        bgeu         s3, s2, 2f
        add          t1, s0, s3
        NEG_ABS_LANE 0, fa0
        NEG_ABS_LANE 1, fa1
        NEG_ABS_LANE 2, fa2
        NEG_ABS_LANE 3, fa3
        NEG_ABS_LANE 4, fa4
        NEG_ABS_LANE 5, fa5
        NEG_ABS_LANE 6, fa6
        NEG_ABS_LANE 7, fa7
        call         fast_expf_avx2                         # e
        add          t1, s0, s3
        add          t2, s1, s3
        SILU_LANE    0, fa0
        SILU_LANE    1, fa1
        SILU_LANE    2, fa2
        SILU_LANE    3, fa3
        SILU_LANE    4, fa4
        SILU_LANE    5, fa5
        SILU_LANE    6, fa6
        SILU_LANE    7, fa7
        addi         s3, s3, 32
        j            1b
2:
        fld          fs0, 0(sp)
        ld           s3, 8(sp)
        ld           s2, 16(sp)
        ld           s1, 24(sp)
        ld           s0, 32(sp)
        ld           ra, 40(sp)
        addi         sp, sp, 48
        ret
        .size        silu_mul_avx2, . - silu_mul_avx2

# ----------------------------------------------------------------------------
# void scale_f32_avx2(float *x, uint64 n, float alpha) x[i] = alpha * x[i]
# a0 = x, a1 = n (multiple of 8), fa0 = alpha. 8 lanes per x86 step.
# ----------------------------------------------------------------------------
        .type        scale_f32_avx2, %function
scale_f32_avx2:
        slli         a1, a1, 2
        li           t0, 0
1:
        bgeu         t0, a1, 3f
        addi         t1, t0, 32
2:
        bgeu         t0, t1, 1b
        add          t2, a0, t0
        flw          ft0, 0(t2)
        fmul.s       ft0, fa0, ft0, rne
        fsw          ft0, 0(t2)
        addi         t0, t0, 4
        j            2b
3:
        ret
        .size        scale_f32_avx2, . - scale_f32_avx2

# ----------------------------------------------------------------------------
# void vec_add_avx2(float *dst, const float *src, uint64 n)
# a0 = dst, a1 = src, a2 = n (multiple of 32). x86 steps 32 floats (4 ymm).
# ----------------------------------------------------------------------------
        .type        vec_add_avx2, %function
vec_add_avx2:
        slli         a2, a2, 2
        li           t0, 0
1:
        bgeu         t0, a2, 3f
        addi         t1, t0, 128
2:
        bgeu         t0, t1, 1b
        add          t2, a0, t0
        add          t3, a1, t0
        flw          ft0, 0(t2)
        flw          ft1, 0(t3)
        fadd.s       ft0, ft0, ft1, rne
        fsw          ft0, 0(t2)
        addi         t0, t0, 4
        j            2b
3:
        ret
        .size        vec_add_avx2, . - vec_add_avx2

# ----------------------------------------------------------------------------
# void rmsnorm_avx2(float *out, const float *x, const float *w, uint64 n, float eps)
# a0 = out, a1 = x, a2 = w, a3 = n (multiple of 32), fa0 = eps. out may be x.
# x86 keeps four 8-lane accumulators (ymm1..ymm4) over 32-float steps: lane
# L of the 32-float step adds into acc[L] (a 128-byte stack array), fused
# x*x + acc. Then (acc0+acc1) + (acc2+acc3) lane-wise, the two 128-bit
# halves added, and vhaddps twice: (s0+s1) + (s2+s3).
# ----------------------------------------------------------------------------
        .type rmsnorm_avx2, %function
rmsnorm_avx2:
        addi    sp, sp, -128
        li      t0, 0
1:
        add     t1, sp, t0
        sw      zero, 0(t1)
        addi    t0, t0, 4
        li      t1, 128
        bltu    t0, t1, 1b
        slli    a3, a3, 2               # n_bytes
        li      t0, 0                   # step offset
2:
        bgeu    t0, a3, 4f
        li      t2, 0                   # lane byte offset 0..124
3:
        add     t3, a1, t0
        add     t3, t3, t2
        flw     ft0, 0(t3)
        add     t4, sp, t2
        flw     ft1, 0(t4)
        fmadd.s ft1, ft0, ft0, ft1, rne
        fsw     ft1, 0(t4)
        addi    t2, t2, 4
        li      t3, 128
        bltu    t2, t3, 3b
        addi    t0, t0, 128
        j       2b
4:
        # y[j] = (acc0[j] + acc1[j]) + (acc2[j] + acc3[j]), j = 0..7, into acc0
        li      t2, 0
5:
        add     t4, sp, t2
        flw     ft0, 0(t4)
        flw     ft1, 32(t4)
        fadd.s  ft0, ft0, ft1, rne
        flw     ft1, 64(t4)
        flw     ft2, 96(t4)
        fadd.s  ft1, ft1, ft2, rne
        fadd.s  ft0, ft0, ft1, rne
        fsw     ft0, 0(t4)
        addi    t2, t2, 4
        li      t3, 32
        bltu    t2, t3, 5b
        flw     ft0, 0(sp)              # s[j] = y[j] + y[j+4]
        flw     ft1, 16(sp)
        fadd.s  ft0, ft0, ft1, rne
        flw     ft1, 4(sp)
        flw     ft2, 20(sp)
        fadd.s  ft1, ft1, ft2, rne
        flw     ft2, 8(sp)
        flw     ft3, 24(sp)
        fadd.s  ft2, ft2, ft3, rne
        flw     ft3, 12(sp)
        flw     ft4, 28(sp)
        fadd.s  ft3, ft3, ft4, rne
        fadd.s  ft0, ft0, ft1, rne      # vhaddps
        fadd.s  ft2, ft2, ft3, rne
        fadd.s  ft0, ft0, ft2, rne      # vhaddps -> sum
        addi    sp, sp, 128

        srli    t0, a3, 2               # n
        fcvt.s.l ft1, t0, rne
        fdiv.s  ft0, ft0, ft1, rne      # mean(x^2)
        fadd.s  ft0, ft0, fa0, rne      # + eps
        fsqrt.s ft0, ft0, rne           # rms
        li      t0, 0x3F800000
        fmv.w.x ft1, t0
        fdiv.s  ft0, ft1, ft0, rne      # inv_rms

        li      t0, 0
6:
        bgeu    t0, a3, 7f
        add     t1, a1, t0
        flw     ft1, 0(t1)
        fmul.s  ft1, ft1, ft0, rne      # x * inv_rms
        add     t1, a2, t0
        flw     ft2, 0(t1)
        fmul.s  ft1, ft1, ft2, rne      # * w
        add     t1, a0, t0
        fsw     ft1, 0(t1)
        addi    t0, t0, 4
        j       6b
7:
        ret
        .size rmsnorm_avx2, . - rmsnorm_avx2

# ----------------------------------------------------------------------------
# void softmax_avx2(float *x, uint64 n)                       a0 = x, a1 = n >= 1
# void softmax_ml_avx2(float *x, uint64 n, float ml[2])      a2 = ml or 0
# softmax_ml_avx2 also stores ml[0] = max(x), ml[1] = the sum of exp(x - max)
# that it divides by, just before the division.
# State: s0 = x, s1 = n, s2 = i, s3 = ml; fs0 = max, fs1..fs8 = the 8 lanes
# of the exp accumulator (x86 ymm), fs9 = sum.
# ----------------------------------------------------------------------------
.macro  SM_SUB i, f
        flw     \f, (4 * \i)(t1)
        fsub.s  \f, \f, fs0, rne        # x - max
.endm
.macro  SM_ACC i, f, acc
        fsw     \f, (4 * \i)(t1)
        fadd.s  \acc, \acc, \f, rne
.endm

        .type softmax_avx2, %function
softmax_avx2:
        li      a2, 0
        .type softmax_ml_avx2, %function
softmax_ml_avx2:
        addi    sp, sp, -128
        sd      ra, 120(sp)
        sd      s0, 112(sp)
        sd      s1, 104(sp)
        sd      s2, 96(sp)
        sd      s3, 88(sp)
        fsd     fs0, 80(sp)
        fsd     fs1, 72(sp)
        fsd     fs2, 64(sp)
        fsd     fs3, 56(sp)
        fsd     fs4, 48(sp)
        fsd     fs5, 40(sp)
        fsd     fs6, 32(sp)
        fsd     fs7, 24(sp)
        fsd     fs8, 16(sp)
        fsd     fs9, 8(sp)
        mv      s0, a0
        mv      s1, a1
        mv      s3, a2

        # Pass 1: max = vmaxss chain: m = (m > x[i]) ? m : x[i]
        flw     fs0, 0(s0)
        li      s2, 1
1:
        bgeu    s2, s1, 2f
        slli    t0, s2, 2
        add     t0, s0, t0
        flw     ft0, 0(t0)
        flt.s   t1, ft0, fs0
        bnez    t1, 11f
        fmv.s   fs0, ft0
11:
        addi    s2, s2, 1
        j       1b
2:
        fmv.w.x fs1, zero
        fmv.s   fs2, fs1
        fmv.s   fs3, fs1
        fmv.s   fs4, fs1
        fmv.s   fs5, fs1
        fmv.s   fs6, fs1
        fmv.s   fs7, fs1
        fmv.s   fs8, fs1
        li      s2, 0

        # Pass 2a: 8-wide exp(x - max)
3:
        addi    t0, s2, 8
        bgtu    t0, s1, 4f
        slli    t1, s2, 2
        add     t1, s0, t1
        SM_SUB  0, fa0
        SM_SUB  1, fa1
        SM_SUB  2, fa2
        SM_SUB  3, fa3
        SM_SUB  4, fa4
        SM_SUB  5, fa5
        SM_SUB  6, fa6
        SM_SUB  7, fa7
        call    fast_expf_avx2
        slli    t1, s2, 2
        add     t1, s0, t1
        SM_ACC  0, fa0, fs1
        SM_ACC  1, fa1, fs2
        SM_ACC  2, fa2, fs3
        SM_ACC  3, fa3, fs4
        SM_ACC  4, fa4, fs5
        SM_ACC  5, fa5, fs6
        SM_ACC  6, fa6, fs7
        SM_ACC  7, fa7, fs8
        addi    s2, s2, 8
        j       3b
4:
        fadd.s  fs1, fs1, fs5, rne      # lo + hi
        fadd.s  fs2, fs2, fs6, rne
        fadd.s  fs3, fs3, fs7, rne
        fadd.s  fs4, fs4, fs8, rne
        fadd.s  fs1, fs1, fs2, rne      # vhaddps
        fadd.s  fs3, fs3, fs4, rne
        fadd.s  fs9, fs1, fs3, rne      # vhaddps -> sum

        # Pass 2b: scalar tail
5:
        bgeu    s2, s1, 6f
        slli    t1, s2, 2
        add     t1, s0, t1
        flw     fa0, 0(t1)
        fsub.s  fa0, fa0, fs0, rne
        call    fast_expf_scalar
        slli    t1, s2, 2
        add     t1, s0, t1
        fsw     fa0, 0(t1)
        fadd.s  fs9, fs9, fa0, rne
        addi    s2, s2, 1
        j       5b

        # Pass 3: multiply by 1/sum
6:
        beqz    s3, 10f
        fsw     fs0, 0(s3)              # ml: max, sum
        fsw     fs9, 4(s3)
10:
        li      t0, 0x3F800000
        fmv.w.x ft0, t0
        fdiv.s  ft0, ft0, fs9, rne      # inv_sum
        li      t0, 0
        slli    t2, s1, 2
7:
        bgeu    t0, t2, 9f
        add     t1, s0, t0
        flw     ft1, 0(t1)
        fmul.s  ft1, ft1, ft0, rne
        fsw     ft1, 0(t1)
        addi    t0, t0, 4
        j       7b
9:
        fld     fs9, 8(sp)
        fld     fs8, 16(sp)
        fld     fs7, 24(sp)
        fld     fs6, 32(sp)
        fld     fs5, 40(sp)
        fld     fs4, 48(sp)
        fld     fs3, 56(sp)
        fld     fs2, 64(sp)
        fld     fs1, 72(sp)
        fld     fs0, 80(sp)
        ld      s3, 88(sp)
        ld      s2, 96(sp)
        ld      s1, 104(sp)
        ld      s0, 112(sp)
        ld      ra, 120(sp)
        addi    sp, sp, 128
        ret
        .size softmax_avx2, . - softmax_avx2
        .size softmax_ml_avx2, . - softmax_ml_avx2

# ----------------------------------------------------------------------------
# uint64 argmax_f32(const float *x, uint64 n)
# a0 = x, a1 = n -> a0 = index of maximum float (first index on tie)
# 8-wide scan (strict >, vcmpps GT_OS) + ordered lane reduction, exactly as
# x86, including NaN (NaN never wins a compare; ties on +0/-0 by index).
# The 8 lanes' best values and indices live in a 64-byte stack array.
# ----------------------------------------------------------------------------
        .type argmax_f32, %function
argmax_f32:
        li      t0, 8
        bltu    a1, t0, 5f

        addi    sp, sp, -64             # 32 B vals + 32 B idxs (u32)
        li      t0, 0
1:
        slli    t1, t0, 2
        add     t2, a0, t1
        lw      t3, 0(t2)
        add     t2, sp, t1
        sw      t3, 0(t2)               # best_vals = x[0..7]
        sw      t0, 32(t2)              # best_idxs = [0..7]
        addi    t0, t0, 1
        li      t1, 8
        bltu    t0, t1, 1b
        li      a2, 8                   # i
        andi    a3, a1, -8              # n8
2:
        bgeu    a2, a3, 3f
        li      t0, 0                   # lane
21:
        add     t1, a2, t0
        slli    t2, t1, 2
        add     t2, a0, t2
        flw     ft0, 0(t2)              # x[i + lane]
        slli    t3, t0, 2
        add     t3, sp, t3
        flw     ft1, 0(t3)
        flt.s   t4, ft1, ft0            # strict >, false on NaN
        beqz    t4, 22f
        fsw     ft0, 0(t3)
        sw      t1, 32(t3)
22:
        addi    t0, t0, 1
        li      t1, 8
        bltu    t0, t1, 21b
        addi    a2, a2, 8
        j       2b
3:
        flw     ft0, 0(sp)              # best_val
        lwu     t5, 32(sp)              # best_idx
        li      t0, 1
31:
        li      t1, 8
        bgeu    t0, t1, 4f
        slli    t3, t0, 2
        add     t3, sp, t3
        flw     ft1, 0(t3)
        lwu     t6, 32(t3)
        flt.s   t4, ft0, ft1            # x86 ja: greater
        bnez    t4, 32f
        feq.s   t4, ft1, ft0            # not equal: less or unordered (x86 jb)
        beqz    t4, 33f
        bgeu    t6, t5, 33f             # tie: keep the smaller index
32:
        fmv.s   ft0, ft1
        mv      t5, t6
33:
        addi    t0, t0, 1
        j       31b
4:
        addi    sp, sp, 64
        mv      t2, a3                  # continue at n8
        j       6f

5:
        li      t5, 0                   # best_idx = 0
        flw     ft0, 0(a0)              # best_val = x[0]
        li      t2, 1
6:
        bgeu    t2, a1, 8f
        slli    t3, t2, 2
        add     t3, a0, t3
        flw     ft1, 0(t3)
        flt.s   t4, ft0, ft1            # take only if greater (x86 jbe skips)
        beqz    t4, 7f
        fmv.s   ft0, ft1
        mv      t5, t2
7:
        addi    t2, t2, 1
        j       6b
8:
        mv      a0, t5
        ret
        .size argmax_f32, . - argmax_f32

# ----------------------------------------------------------------------------
# uint64 sample_top_p(float *logits, float *probs, uint64 vocab,
#                     float temp, float topp, uint64 *rng_state)
# a0 = logits, a1 = probs, a2 = vocab, fa0 = temp, fa1 = topp, a3 = &rng
# Scales logits by 1/temp into probs, runs softmax_avx2, then samples with
# xorshift64* either from the full CDF (1 - topp <= 1e-5) or from the
# min-p-filtered CDF (keep p >= max_p * 1.0 * (1 - topp)). Returns token ID.
# State: s0 = logits, s1 = probs, s2 = vocab, s3 = &rng, fs0 = topp.
# ----------------------------------------------------------------------------
        .type sample_top_p, %function
sample_top_p:
        addi    sp, sp, -48
        sd      ra, 40(sp)
        sd      s0, 32(sp)
        sd      s1, 24(sp)
        sd      s2, 16(sp)
        sd      s3, 8(sp)
        fsd     fs0, 0(sp)
        mv      s0, a0
        mv      s1, a1
        mv      s2, a2
        mv      s3, a3
        fmv.s   fs0, fa1                # topp

        li      t0, 0x3F800000
        fmv.w.x ft0, t0
        fdiv.s  ft0, ft0, fa0, rne      # inv_temp
        slli    t2, s2, 2
        li      t0, 0
1:
        bgeu    t0, t2, 3f
        add     t1, s0, t0
        flw     ft1, 0(t1)
        fmul.s  ft1, ft1, ft0, rne
        add     t1, s1, t0
        fsw     ft1, 0(t1)
        addi    t0, t0, 4
        j       1b
3:
        mv      a0, s1
        mv      a1, s2
        call    softmax_avx2

        # xorshift64* -> uniform u in [0, 1)
        ld      t0, 0(s3)
        srli    t1, t0, 12
        xor     t0, t0, t1
        slli    t1, t0, 25
        xor     t0, t0, t1
        srli    t1, t0, 27
        xor     t0, t0, t1
        sd      t0, 0(s3)
        li      t1, 0x2545F4914F6CDD1D
        mul     t0, t0, t1
        srli    t0, t0, 40              # top 24 bits
        fcvt.s.w ft0, t0, rne
        lla     t3, .Lf
        flw     ft1, 36(t3)             # 2^-24
        fmul.s  ft0, ft0, ft1, rne      # u

        li      t0, 0x3F800000
        fmv.w.x ft5, t0
        fsub.s  ft5, ft5, fs0, rne      # 1 - topp
        flw     ft1, 40(t3)             # 1e-5
        flt.s   t0, ft1, ft5            # x86 jbe (<= or unordered) -> full CDF
        beqz    t0, 20f

        # max prob (vmaxss chain)
        flw     ft3, 0(s1)
        li      t0, 1
10:
        bgeu    t0, s2, 11f
        slli    t1, t0, 2
        add     t1, s1, t1
        flw     ft1, 0(t1)
        flt.s   t2, ft1, ft3
        bnez    t2, 101f
        fmv.s   ft3, ft1
101:
        addi    t0, t0, 1
        j       10b
11:
        flw     ft1, 44(t3)             # f_min_p = 1.0
        fmul.s  ft3, ft3, ft1, rne
        fmul.s  ft3, ft3, ft5, rne      # threshold
        fmv.w.x ft6, zero
        li      t0, 0
12:
        bgeu    t0, s2, 14f
        slli    t1, t0, 2
        add     t1, s1, t1
        flw     ft7, 0(t1)
        fle.s   t2, ft3, ft7            # x86 jb skips (less or unordered)
        beqz    t2, 13f
        fadd.s  ft6, ft6, ft7, rne
13:
        addi    t0, t0, 1
        j       12b
14:
        fmul.s  ft0, ft0, ft6, rne      # target = u * kept_sum
        fmv.w.x ft6, zero
        li      a0, 0
        li      t4, 0                   # last valid index
15:
        bgeu    a0, s2, 17f
        slli    t1, a0, 2
        add     t1, s1, t1
        flw     ft7, 0(t1)
        fle.s   t2, ft3, ft7
        beqz    t2, 16f
        mv      t4, a0
        fadd.s  ft6, ft6, ft7, rne
        fle.s   t2, ft0, ft6            # x86 jae (ordered >=)
        bnez    t2, 30f
16:
        addi    a0, a0, 1
        j       15b
17:
        mv      a0, t4
        j       30f

20:     # full CDF
        fmv.w.x ft6, zero
        li      a0, 0
21:
        bgeu    a0, s2, 22f
        slli    t1, a0, 2
        add     t1, s1, t1
        flw     ft7, 0(t1)
        fadd.s  ft6, ft6, ft7, rne
        fle.s   t2, ft0, ft6
        bnez    t2, 30f
        addi    a0, a0, 1
        j       21b
22:
        addi    a0, s2, -1
30:
        fld     fs0, 0(sp)
        ld      s3, 8(sp)
        ld      s2, 16(sp)
        ld      s1, 24(sp)
        ld      s0, 32(sp)
        ld      ra, 40(sp)
        addi    sp, sp, 48
        ret
        .size sample_top_p, . - sample_top_p

# ============================================================================
        .section     .rodata
        .balign      16
.Lexpc:
        .word        0xC2AEAC50                             # +0 f_exp_lo = -87.3365447504
        .word        0x42B0C0A5                             # +4 f_exp_hi = 88.3762626647949
        .word        0x3FB8AA3B                             # +8 f_log2e
        .word        0x3F318000                             # +12 f_ln2_hi
        .word        0xB95E8083                             # +16 f_ln2_lo
        .word        0x3AB60B61                             # +20 f_exp_c6
        .word        0x3C088889                             # +24 f_exp_c5
        .word        0x3D2AAAAB                             # +28 f_exp_c4
        .word        0x3E2AAAAB                             # +32 f_exp_c3
        .word        0x3F000000                             # +36 f_exp_c2
        .word        0x3F800000                             # +40 f_one
        .word        0x0000007F                             # +44 i_127

        .balign      16
.Lf:
        .word        0, 1, 2, 3, 4, 5, 6, 7                 # +0 i_iota8
        .word        0x00000008                             # +32 i_eight
        .word        0x33800000                             # +36 f_inv_2p24
        .word        0x3727C5AC                             # +40 f_tiny = 1e-5
        .word        0x3F800000                             # +44 f_min_p = 1.0

        .balign      16
.Ld:
        .quad        0x3FF0000000000000                     # +0 d_one
        .quad        0x3FE0000000000000                     # +8 d_half
        .quad        0x3FF6A09E667F3BCD                     # +16 d_sqrt2
        .quad        0x3FE62E42FEFA39EF                     # +24 d_ln2_full
        .quad        0x3FF71547652B82FE                     # +32 d_log2e
        .quad        0x3FE62E42FEFA39EF                     # +40 d_ln2_hi
        .quad        0x0000000000000000                     # +48 d_ln2_lo
        .quad        0x3FE45F306DC9C883                     # +56 d_inv_pio2
        .quad        0x3FF921FB54400000                     # +64 d_pio2_hi
        .quad        0x3DD0B4611A626331                     # +72 d_pio2_lo
        .quad        0xBFC5555555555555                     # +80 d_sin_s1
        .quad        0x3F81111111111111                     # +88 d_sin_s2
        .quad        0xBF2A01A01A01A01A                     # +96 d_sin_s3
        .quad        0x3EC71DE3A556C736                     # +104 d_sin_s4
        .quad        0xBE5AE64567F542DC                     # +112 d_sin_s5
        .quad        0xBFE0000000000000                     # +120 d_cos_c1
        .quad        0x3FA5555555555555                     # +128 d_cos_c2
        .quad        0xBF56C16C16C16C17                     # +136 d_cos_c3
        .quad        0x3EFA01A01A01A01A                     # +144 d_cos_c4
        .quad        0xBE927E4FB7789F71                     # +152 d_cos_c5
        .quad        0x3FD5555555555555                     # +160 d_inv3
        .quad        0x3FC999999999999A                     # +168 d_inv5
        .quad        0x3FC2492492492492                     # +176 d_inv7
        .quad        0x3FBC71C71C71C71C                     # +184 d_inv9
        .quad        0x3FB745D1745D1746                     # +192 d_inv11
        .quad        0x3FB3B13B13B13B14                     # +200 d_inv13
        .quad        0x3FC5555555555555                     # +208 d_e3
        .quad        0x3FA5555555555555                     # +216 d_e4
        .quad        0x3F81111111111111                     # +224 d_e5
        .quad        0x3F56C16C16C16C17                     # +232 d_e6
        .quad        0x3F2A01A01A01A01A                     # +240 d_e7
        .quad        0x3EFA01A01A01A01A                     # +248 d_e8
        .quad        0x3EC71DE3A556C736                     # +256 d_e9
        .quad        0x3E927E4FB7789F71                     # +264 d_e10
