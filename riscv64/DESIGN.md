# riscv64 Linux port of 01-qwen3-inference: design

The design decisions and their reasons are in
[`docs/superpowers/specs/2026-12-02-riscv64-port-design.md`](../docs/superpowers/specs/2026-12-02-riscv64-port-design.md).
This file records the mapping rules the code follows. Each stage adds its
rules here.

## Layout

`riscv64/` holds one file per `aarch64/` file, with the same function names
and argument order:

    riscv64/constants.inc   <- aarch64/constants.inc (numbers unchanged: asm-generic)
    riscv64/syscalls.s      <- aarch64/syscalls.s
    riscv64/math.s          <- aarch64/math.s (scalar; Qwen3 kernels so far)
    riscv64/matmul.s        <- aarch64/matmul.s, A64_EXACT=1 Q8_0 part only
    riscv64/test_math.s     <- aarch64/test_math.s
    riscv64/tests/kt_rv64.s <- aarch64/tests/kt_a64.s (golden-vector driver)
    riscv64/tests/kt_smoke.py  driver cases the golden groups do not cover
    riscv64/dev/            dev containers (arm64 for qemu-riscv64, amd64 for x86 goldens)

## ABI mapping from A64

| AArch64 (AAPCS64)            | riscv64 (LP64D)               |
|------------------------------|-------------------------------|
| x0-x7 arguments, x0 result   | a0-a7 arguments, a0 result    |
| v0-v7 / s0 / d0              | fa0-fa7 / fa0                 |
| x19-x28 callee-saved         | s0-s11 callee-saved           |
| d8-d15 (low 64 bits) saved   | fs0-fs11 callee-saved         |
| x30 link register            | ra                            |
| x8 syscall number, `svc #0`  | a7 syscall number, `ecall`    |
| x18 never used               | gp and tp never used          |

Scratch registers are t0-t6 and ft0-ft11. `ecall` preserves every register
except a0. Syscall numbers, flags and `struct stat` (128 bytes, `st_size` at
+48) are identical to aarch64.

## Assembler and linker

- Comments are `#` only. RISC-V GAS does not accept `//`, and `;` separates
  statements, so comments copied from `aarch64/` must be converted. A `#` in
  column 0 followed by a digit is read as a line marker; such comment lines
  start with `#:` instead.
- Every source has `.option norelax`, and the link uses `--no-relax`. No
  startup code sets `__global_pointer$`, so nothing may become gp-relative.
  `.option norelax` also lets GAS evaluate label differences (for example the
  jump-table size check in `kt_rv64.s`).
- `-march=rv64gc -mabi=lp64d`. `make check-isa-rv64` fails if a binary has an
  instruction naming `gp` or `tp`, or if its `Tag_RISCV_arch` lists an
  extension outside RV64GC (binutils also lists zmmul, zaamo, zalrsc, zca,
  zcd, which are subsets of RV64GC).
- Addresses of local data use `lla` (auipc + addi).

## Floating point

- Explicit `rne` on arithmetic and narrowing that x86 does in round-to-
  nearest-even mode (the default `frm` is also RNE; the explicit mode keeps
  the code independent of `frm`).
- Float -> int conversions (`fcvt.w.s`, `fcvt.l.d`, ...) saturate: +overflow
  and NaN give INT_MAX, -overflow gives INT_MIN. x86 (`vcvtps2dq`,
  `vcvttsd2si`, ...) gives INT_MIN for NaN and for overflow either way. At
  every conversion, compare the RISC-V result for NaN and +overflow with
  x86's and add a mapping where they differ, whether or not the A64 code has
  one there: A64 `fcvtz*`/`fcvtn*` give 0 for NaN, so A64 needed no NaN code
  at sites where 0 happened to lead to x86's answer, and those sites need
  one on RISC-V. Example: `write_f64_2dp` maps INT64_MAX to INT64_MIN, which
  covers NaN and +big together (no double converts to exactly INT64_MAX).

## Kernels (stage 2: scalar)

Every kernel follows plain LP64D. A64's NON-STANDARD register contracts
(`fast_expf_*`, `fast_sincos*`, `log_f64`, `exp_f64` preserving most vector
registers) are not carried over: callers keep live values in s/fs
registers instead, and the A64-only contract test (driver op 50,
`contract_a64`) is not ported.

- **8-lane values.** An x86 ymm argument or result of 8 floats is passed in
  fa0..fa7, lane i in fa<i> (`fast_expf_avx2`). Lane-wise kernels run each
  element through the x86 sequence and keep x86's step bounds (8 or 32
  floats) where a step could overrun n.
- **Accumulators.** Where x86 keeps several ymm accumulators, every lane is
  kept: `rmsnorm_avx2`, `dot_f32_avx2` and `matmul_q8_0_range` use a
  128-byte stack array (accumulator j lane l at +32j+4l); `softmax_avx2`
  keeps its 8 exp-sum lanes in fs1..fs8 across the `fast_expf_avx2` calls.
  The reductions follow each kernel's x86 order: rmsnorm, softmax and dot
  add the two 128-bit halves first, then pairwise; the matmul row adds
  pairwise within each half, then the halves.
- **frintn.** RV64GC has no float round-to-integral instruction (Zfa).
  `RNDD` in `math.s` rounds a double with `fcvt.l.d`/`fcvt.d.l` (rne),
  returns |x| >= 2^52, Inf and NaN unchanged and copies the sign of the
  input, so a zero result keeps its sign as x86 `vroundsd` does
  (`fast_sincos_f64` at x = -0.0 depends on it). `fast_expf` rounds floats
  the same way through `fcvt.w.s`.
- **NaN.** `fast_expf_*` and `log_f64` need no NaN code: the expf mask turns
  every NaN lane into +0.0 and log builds its mantissa from integer bits.
  `quantize_x_q8_0` returns x86's scale for a NaN block maximum (the same
  NaN, quiet bit set, payload kept), because a RISC-V multiply returns the
  canonical NaN. `matmul_q8_0_range`, `dot_f32_avx2` (0xFFC00000) and
  `exp_f64` (0xFFF8000000000000) map the canonical NaN result to x86's
  default NaN.
- **Q8 dot.** Per 32-byte block, lane l is the int32 sum of the 4 products
  of bytes 4l..4l+3, `|x| * (x < 0 ? -w : w)` with -w wrapping in 8 bits
  (x86 `vpabsb`/`vpsignb`/`vpmaddubsw`/`vpmaddwd`, so weight byte -128 is
  exact), then `fcvt.s.w` and `fmadd.s` with the block's
  `scale_w * scale_x`.
- **fp16 scales.** `F16` in `matmul.s` converts in integer code, exact for
  every half (subnormals via `mant * 2^-24`; NaN quieted, payload kept).
- **Alignment.** v2 rows (stride K + K/16) are only 2-byte aligned: codes
  are read by byte, fp16 scales by halfword, f32 scales by word.
- **Limits.** `Q8_MAX_K` = 16384 (`q8_xq`), as A64.
- **Prompt chunks.** `matmul_q8_0_range` has an internal second entry
  `q8e_range_x` taking the activation codes in a6 and scales in a7, as
  A64's; nothing calls it yet.
- `quantize_x_q8_0` writes `q8_xq` and `q8_xs` only; the block sums used by
  the Q4 kernels come with Q4.

## kt_rv64 driver

Same record protocol as `kt_x86.asm` / `kt_a64.s`. Every kernel call goes
through `call_checked` (canaries in s0-s11, fs0-fs11; sp checked). Ops not
ported yet point at `L_bad`. Op 38 is rv64-only (unused by x86/A64):
`softmax_ml_avx2` on the record's output buffer (n floats, then ml[2]),
a0 = n; `kt_smoke.py` checks it against op 11. Exit codes: 0 ok, 2 bad op, 3 callee-saved
violation, 4 input too large, 5 sp moved.

## Tests

    riscv64/dev/run.sh make test-kt-smoke-rv64
    riscv64/dev/run.sh make test-kernels-rv64 GOLDEN=build/golden-native/golden
    riscv64/dev/run.sh make check-isa-rv64
    riscv64/dev/run.sh make test-math-rv64      # NumPy accuracy (scripts/test_math.py)

`RV_RUN` defaults to `qemu-riscv64 -cpu rv64,v=false`; `RV_KERNELS` selects
the golden groups. The default list (stage 2) is every group the Qwen3 Q8
engine needs: syscalls_str, syscalls_write, the 6 transcendental helpers,
the 6 RoPE and element-wise kernels, rmsnorm, softmax, argmax, sampling,
the 6 Q8 / dot / saxpy kernels and test_math: 26618 cases. They pass on
the scalar model and with `RV_RUN="qemu-riscv64 -cpu rv64,v=true,vlen=128"`.
