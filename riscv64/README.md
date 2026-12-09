# riscv64 port

A port of the Phase 01 Qwen3 engine to 64-bit RISC-V Linux, in pure riscv64
assembly: RV64GC, LP64D ABI, static, no libc. It follows the AArch64 engine in
[`aarch64/`](../aarch64/) file by file, with the same function names and
argument order, and checks every kernel against the x86 engine's golden
vectors, byte for byte.

The port lives on the `riscv` branch of
[sidx04/llm.asm](https://github.com/sidx04/llm.asm/tree/riscv), rebased on
[jpr5/llm.asm](https://github.com/jpr5/llm.asm) `main`.

## Status

The port does not run a model yet. It has the kernels the Qwen3 Q8_0 engine
calls, scalar only, each tested against x86.

| Part | State |
|---|---|
| Syscalls, `.asmbin` constants, kernel test driver (`kt_rv64`) | done |
| Scalar math: exp/log/sincos helpers, RoPE, SiLU, rmsnorm, softmax, argmax, top-p sampling | done, matches x86 |
| Q8_0 matmul, exact mode (`A64_EXACT=1` equivalent), quantize, dequant, dot, saxpy | done, matches x86 |
| Model loading, transformer forward pass, tokenizer, `asm-llm` binary | not started |
| Threads | not started |
| Q4 kernels, Qwen3.5 | not started |
| Vector kernels (RVV) | not started |

The golden comparison covers 26618 cases. They pass on the scalar CPU model
(`qemu-riscv64 -cpu rv64,v=false`) and with the V extension enabled
(`v=true,vlen=128`). No real RISC-V hardware has been tested.

## Files

    constants.inc       syscall numbers, .asmbin header and Runtime struct (from aarch64/constants.inc)
    syscalls.s          raw Linux syscalls through ecall
    math.s              scalar math kernels
    matmul.s            exact Q8_0 matmul, quantize, dequant, dot, saxpy
    test_math.s         test_math binary for the accuracy suite
    tests/kt_rv64.s     kernel test driver, same record protocol as kt_x86 / kt_a64
    tests/kt_smoke.py   driver cases the golden groups do not cover
    dev/                dev containers and helper scripts
    DESIGN.md           ABI mapping, assembler rules, floating-point rules, kernel notes

The rules the code follows (registers, `.option norelax`, NaN and rounding
behaviour, accumulator order) are in [DESIGN.md](DESIGN.md).

## Building and testing

The binaries need a RISC-V cross toolchain (`riscv64-linux-gnu-as`, `ld`) and
`qemu-riscv64` in user mode. On a riscv64 Linux host the Makefile uses the
native tools and runs the binaries directly.

On macOS, or any host without those tools, use the arm64 dev container. It has
the RISC-V binutils, `qemu-user` and NumPy. `riscv64/dev/run.sh` builds the
image on first use and runs a command in it with the repository at `/work`:

    riscv64/dev/run.sh make check-isa-rv64        # no gp/tp, nothing beyond RV64GC
    riscv64/dev/run.sh make test-kt-smoke-rv64    # driver smoke tests
    riscv64/dev/run.sh make test-math-rv64        # accuracy against NumPy references
    riscv64/dev/run.sh make test-kernels-rv64     # byte equality with x86 goldens

`test-kernels-rv64` needs the x86 kernel goldens in `build/golden/`. They are
recorded by running the x86 engine's test driver, so they are made in the
amd64 container (`riscv64/dev/x86.sh`), under `qemu-x86_64`:

    riscv64/dev/x86.sh make build/golden/MANIFEST.json X86_RUN="qemu-x86_64 -cpu max"

Useful variables:

- `RV_RUN`: how to run a riscv64 binary. Default
  `qemu-riscv64 -cpu rv64,v=false`; empty on a riscv64 host.
- `RV_KERNELS`: the golden groups `test-kernels-rv64` checks. Default: every
  group listed under Status.
- `RV_PREFIX`: toolchain prefix. Default `riscv64-linux-gnu-`.

## Keeping up with upstream

The `riscv` branch is rebased onto jpr5's `main`; the commands are in
[dev/sync.txt](dev/sync.txt). Changes stay inside `riscv64/` where possible,
plus the rv64 block at the end of the top-level `Makefile`.
