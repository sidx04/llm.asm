# ============================================================================
# syscalls.s -- Raw Linux riscv64 syscall wrappers & tiny formatting helpers
# Port of aarch64/syscalls.s (itself a port of shared/syscalls.asm).
# Zero libc, zero external libraries.
#
# Calling convention: LP64D. Integer args a0..a7, FP args fa0..fa7, result in
# a0 / fa0. Callee-saved s0-s11, fs0-fs11, sp; ra holds the return address.
# The Linux riscv64 `ecall` preserves every register except a0, so the
# wrappers below need no frames of their own unless they call. gp and tp are
# never touched.
# ============================================================================

        .option  norelax                            # no gp: nothing may be relaxed to gp-relative
        .include "constants.inc"

        .text

        .global  sys_openat_ro
        .global  sys_openat_wr
        .global  sys_close
        .global  sys_fstat
        .global  sys_mmap_file
        .global  sys_mmap_anon
        .global  sys_munmap
        .global  sys_write_all
        .global  sys_clock_ns
        .global  sys_exit_group
        .global  str_len
        .global  str_eq
        .global  parse_u64
        .global  parse_f32
        .global  write_cstr
        .global  write_u64
        .global  write_f64_2dp

# ----------------------------------------------------------------------------
# int64 sys_openat_ro(const char *path)
# a0 = path -> a0 = fd (or negative errno). Clobbers a1-a3, a7.
# ----------------------------------------------------------------------------
        .type    sys_openat_ro, %function
sys_openat_ro:
        mv       a1, a0
        li       a0, AT_FDCWD
        li       a2, O_RDONLY
        li       a3, 0
        li       a7, SYS_openat
        ecall
        ret
        .size    sys_openat_ro, . - sys_openat_ro

# ----------------------------------------------------------------------------
# int64 sys_openat_wr(const char *path) (O_WRONLY|O_CREAT|O_TRUNC, 0644)
# a0 = path -> a0 = fd (or negative errno). Clobbers a1-a3, a7.
# ----------------------------------------------------------------------------
        .type    sys_openat_wr, %function
sys_openat_wr:
        mv       a1, a0
        li       a0, AT_FDCWD
        li       a2, O_WRONLY_CREAT_TR
        li       a3, MODE_0644
        li       a7, SYS_openat
        ecall
        ret
        .size    sys_openat_wr, . - sys_openat_wr

# ----------------------------------------------------------------------------
# int64 sys_close(int fd) a0 = fd. Clobbers a7.
# ----------------------------------------------------------------------------
        .type    sys_close, %function
sys_close:
        li       a7, SYS_close
        ecall
        ret
        .size    sys_close, . - sys_close

# ----------------------------------------------------------------------------
# int64 sys_fstat(int fd, void *statbuf) a0 = fd, a1 = buf (128 bytes,
# st_size at +48). Clobbers a7.
# ----------------------------------------------------------------------------
        .type    sys_fstat, %function
sys_fstat:
        li       a7, SYS_fstat
        ecall
        ret
        .size    sys_fstat, . - sys_fstat

# ----------------------------------------------------------------------------
# void *sys_mmap_file(uint64 size, int fd)
# a0 = size, a1 = fd -> a0 = mapped addr (or negative errno). PROT_READ,
# MAP_PRIVATE, offset 0. Clobbers a1-a5, a7.
# ----------------------------------------------------------------------------
        .type    sys_mmap_file, %function
sys_mmap_file:
        mv       a4, a1                             # fd
        mv       a1, a0                             # length
        li       a0, 0                              # addr = NULL
        li       a2, PROT_READ
        li       a3, MAP_PRIVATE
        li       a5, 0                              # offset = 0
        li       a7, SYS_mmap
        ecall
        ret
        .size    sys_mmap_file, . - sys_mmap_file

# ----------------------------------------------------------------------------
# void *sys_mmap_anon(uint64 size)
# a0 = size -> a0 = mapped addr (zeroed, page-aligned). Clobbers a1-a5, a7.
# ----------------------------------------------------------------------------
        .type    sys_mmap_anon, %function
sys_mmap_anon:
        mv       a1, a0                             # length
        li       a0, 0                              # addr = NULL
        li       a2, PROT_RW
        li       a3, MAP_PRIV_ANON
        li       a4, -1                             # fd = -1
        li       a5, 0                              # offset = 0
        li       a7, SYS_mmap
        ecall
        ret
        .size    sys_mmap_anon, . - sys_mmap_anon

# ----------------------------------------------------------------------------
# int64 sys_munmap(void *addr, uint64 size) Clobbers a7.
# ----------------------------------------------------------------------------
        .type    sys_munmap, %function
sys_munmap:
        li       a7, SYS_munmap
        ecall
        ret
        .size    sys_munmap, . - sys_munmap

# ----------------------------------------------------------------------------
# uint64 sys_clock_ns(void)
# Returns CLOCK_MONOTONIC time in nanoseconds. Clobbers a1, a7, t0-t2.
# ----------------------------------------------------------------------------
        .type    sys_clock_ns, %function
sys_clock_ns:
        addi     sp, sp, -16                        # struct timespec { int64 tv_sec; int64 tv_nsec; }
        li       a0, CLOCK_MONOTONIC
        mv       a1, sp
        li       a7, SYS_clock_gettime
        ecall
        ld       t0, 0(sp)
        ld       t1, 8(sp)
        li       t2, 1000000000
        mul      a0, t0, t2
        add      a0, a0, t1                         # tv_sec * 1e9 + tv_nsec (mod 2^64, as imul/add)
        addi     sp, sp, 16
        ret
        .size    sys_clock_ns, . - sys_clock_ns

# ----------------------------------------------------------------------------
# int64 sys_write_all(int fd, const void *buf, uint64 len)
# Handles partial writes and EINTR. Returns 0 on success, <0 on error, and
# (exactly like the x86 version) the 0 from a write() that returned 0.
# Clobbers a1, a2, a7, t0-t3.
# ----------------------------------------------------------------------------
        .type    sys_write_all, %function
sys_write_all:
        slli     t0, a0, 32
        srli     t0, t0, 32                         # fd (32-bit, as x86 `mov ebx, edi`)
        mv       t1, a1                             # buf
        mv       t2, a2                             # remaining
        li       t3, -4                             # -EINTR
1:
        beqz     t2, 3f
        mv       a0, t0
        mv       a1, t1
        mv       a2, t2
        li       a7, SYS_write
        ecall
        beq      a0, t3, 1b                         # EINTR: retry
        blez     a0, 2f                             # error (or 0): return a0
        add      t1, t1, a0
        sub      t2, t2, a0
        j        1b
3:
        li       a0, 0
2:
        ret
        .size    sys_write_all, . - sys_write_all

# ----------------------------------------------------------------------------
# void sys_exit_group(int code) Does not return.
# ----------------------------------------------------------------------------
        .type    sys_exit_group, %function
sys_exit_group:
        li       a7, SYS_exit_group
        ecall
        ebreak
        .size    sys_exit_group, . - sys_exit_group

# ----------------------------------------------------------------------------
# uint64 str_len(const char *s) a0 = s -> a0. Clobbers t0, t1.
# ----------------------------------------------------------------------------
        .type    str_len, %function
str_len:
        mv       t0, a0
1:
        lbu      t1, 0(t0)
        beqz     t1, 2f
        addi     t0, t0, 1
        j        1b
2:
        sub      a0, t0, a0
        ret
        .size    str_len, . - str_len

# ----------------------------------------------------------------------------
# int str_eq(const char *a, const char *b) -> 1 if equal, 0 otherwise
# a0 = a, a1 = b -> a0. Clobbers a1, t0, t1.
# ----------------------------------------------------------------------------
        .type    str_eq, %function
str_eq:
1:
        lbu      t0, 0(a0)
        lbu      t1, 0(a1)
        bne      t0, t1, 3f
        beqz     t0, 2f
        addi     a0, a0, 1
        addi     a1, a1, 1
        j        1b
2:
        li       a0, 1
        ret
3:
        li       a0, 0
        ret
        .size    str_eq, . - str_eq

# ----------------------------------------------------------------------------
# uint64 parse_u64(const char *s)
# Parses unsigned decimal integer until non-digit (wraps mod 2^64 like x86).
# a0 = s -> a0. Clobbers t0-t3.
# ----------------------------------------------------------------------------
        .type    parse_u64, %function
parse_u64:
        mv       t0, a0
        li       a0, 0
        li       t2, 10
        li       t3, 9
1:
        lbu      t1, 0(t0)
        addi     t1, t1, -'0'
        bgtu     t1, t3, 2f                         # not a digit (below '0' wraps high)
        mul      a0, a0, t2
        add      a0, a0, t1                         # rax*10 + digit
        addi     t0, t0, 1
        j        1b
2:
        ret
        .size    parse_u64, . - parse_u64

# ----------------------------------------------------------------------------
# float parse_f32(const char *s) -> fa0
# Parses simple decimal float like "0.0", "0.6", "-0.95", "1.25".
# Same FP64 operation sequence as x86 (unfused mul then add), final RNE
# narrowing to float. a0 = s. Clobbers a0, t0-t3, ft0-ft4.
# ----------------------------------------------------------------------------
        .type    parse_f32, %function
parse_f32:
        fmv.d.x  ft0, zero                          # accumulator (+0.0, double)
        lla      t0, .Lsc_d
        fld      ft1, 0(t0)                         # 10.0
        fld      ft4, 8(t0)                         # 0.1
        li       t3, 9
        li       t2, 0                              # sign flag
        lbu      t1, 0(a0)
        li       t0, '-'
        bne      t1, t0, 1f
        li       t2, 1
        addi     a0, a0, 1
1: # integer part
        lbu      t1, 0(a0)
        addi     t1, t1, -'0'
        bgtu     t1, t3, 2f
        fmul.d   ft0, ft0, ft1, rne                 # acc * 10
        fcvt.d.w ft2, t1
        fadd.d   ft0, ft0, ft2, rne                 # + digit
        addi     a0, a0, 1
        j        1b
2:
        lbu      t1, 0(a0)
        li       t0, '.'
        bne      t1, t0, 4f
        addi     a0, a0, 1
        fmv.d    ft3, ft4                           # weight = 0.1
3: # fractional part
        lbu      t1, 0(a0)
        addi     t1, t1, -'0'
        bgtu     t1, t3, 4f
        fcvt.d.w ft2, t1
        fmul.d   ft2, ft2, ft3, rne                 # digit * weight
        fadd.d   ft0, ft0, ft2, rne
        fmul.d   ft3, ft3, ft4, rne                 # weight * 0.1
        addi     a0, a0, 1
        j        3b
4:
        beqz     t2, 5f
        fneg.d   ft0, ft0                           # x86: vxorpd with sign bit
5:
        fcvt.s.d fa0, ft0, rne
        ret
        .size    parse_f32, . - parse_f32

# ----------------------------------------------------------------------------
# void write_cstr(int fd, const char *s)
# ----------------------------------------------------------------------------
        .type    write_cstr, %function
write_cstr:
        addi     sp, sp, -32
        sd       ra, 24(sp)
        sd       s0, 16(sp)
        sd       s1, 8(sp)
        mv       s0, a0
        mv       s1, a1
        mv       a0, a1
        call     str_len
        mv       a2, a0
        mv       a0, s0
        mv       a1, s1
        call     sys_write_all
        ld       s1, 8(sp)
        ld       s0, 16(sp)
        ld       ra, 24(sp)
        addi     sp, sp, 32
        ret
        .size    write_cstr, . - write_cstr

# ----------------------------------------------------------------------------
# void write_u64(int fd, uint64 val) Decimal, no padding.
# Digits go backwards into [sp, sp+32); a0 (fd) is left untouched for the
# write. Clobbers a1, a2, a7, t0-t4.
# ----------------------------------------------------------------------------
        .type    write_u64, %function
write_u64:
        addi     sp, sp, -48
        sd       ra, 40(sp)
        addi     t0, sp, 32                         # end ptr (exclusive)
        mv       t1, t0                             # write ptr
        li       t2, 10
        bnez     a1, 1f
        li       t3, '0'
        addi     t1, t1, -1
        sb       t3, 0(t1)
        j        2f
1:
        remu     t3, a1, t2                         # digit = val % 10
        divu     a1, a1, t2
        addi     t3, t3, '0'
        addi     t1, t1, -1
        sb       t3, 0(t1)
        bnez     a1, 1b
2:
        sub      a2, t0, t1                         # length
        mv       a1, t1
        call     sys_write_all                      # a0 still = fd
        ld       ra, 40(sp)
        addi     sp, sp, 48
        ret
        .size    write_u64, . - write_u64

# ----------------------------------------------------------------------------
# void write_f64_2dp(int fd, double val) (val in fa0)
# Formats non-negative double with 2 decimal places (e.g., "123.45").
# Mirrors x86: t = trunc(val*100 + 0.5) (unfused); if t is "negative" -> 0.
# x86 vcvttsd2si returns INT64_MIN for NaN/out-of-range; RISC-V fcvt.l.d
# saturates (+big -> INT64_MAX, -big -> INT64_MIN) and gives INT64_MAX for
# NaN. INT64_MAX is mapped to INT64_MIN, so NaN and +big reach the
# "negative -> 0" path as on x86.
# ----------------------------------------------------------------------------
        .type    write_f64_2dp, %function
write_f64_2dp:
        addi     sp, sp, -48
        sd       ra, 40(sp)
        sd       s0, 32(sp)
        sd       s1, 24(sp)
        mv       s0, a0                             # fd
        lla      t0, .Lsc_d
        fld      ft1, 16(t0)                        # 100.0
        fld      ft2, 24(t0)                        # 0.5
        fmul.d   ft0, fa0, ft1, rne
        fadd.d   ft0, ft0, ft2, rne
        fcvt.l.d t0, ft0, rtz
        li       t1, -1
        srli     t1, t1, 1                          # INT64_MAX
        bne      t0, t1, 1f
        addi     t0, t1, 1                          # INT64_MAX -> INT64_MIN (x86 indefinite)
1:
        bgez     t0, 2f
        li       t0, 0
2:
        li       t2, 100
        divu     a1, t0, t2                         # int part
        remu     s1, t0, t2                         # frac 0..99
        mv       a0, s0
        call     write_u64
        li       t0, '.'
        sb       t0, 0(sp)
        li       t2, 10
        divu     t0, s1, t2                         # tens
        remu     t1, s1, t2                         # ones
        addi     t0, t0, '0'
        addi     t1, t1, '0'
        sb       t0, 1(sp)
        sb       t1, 2(sp)
        mv       a0, s0
        mv       a1, sp
        li       a2, 3
        call     sys_write_all
        ld       s1, 24(sp)
        ld       s0, 32(sp)
        ld       ra, 40(sp)
        addi     sp, sp, 48
        ret
        .size    write_f64_2dp, . - write_f64_2dp

        .section .rodata
        .balign  16
.Lsc_d:
# Exact bit patterns copied from the x86 object (shared/syscalls.asm .rodata)
        .quad    0x4024000000000000                 # +0 d_ten = 10.0
        .quad    0x3FB999999999999A                 # +8 d_tenth = 0.1
        .quad    0x4059000000000000                 # +16 d_100 = 100.0
        .quad    0x3FE0000000000000                 # +24 d_half = 0.5
