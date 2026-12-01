# Native arm64 dev container for the riscv64 port.
# Runs the aarch64 suites natively and riscv64 binaries under qemu-user.
# Build: docker build --platform linux/arm64 -t llmasm-dev riscv64/dev
# arm64v8/debian, not debian: the legacy builder ignores --platform and would reuse whatever debian:trixie is local
FROM arm64v8/debian:trixie

RUN apt-get update && apt-get install -y --no-install-recommends \
        make binutils file ca-certificates git \
        binutils-riscv64-linux-gnu \
        qemu-user \
        python3 python3-numpy \
        gdb-multiarch \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
