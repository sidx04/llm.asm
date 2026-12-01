#!/bin/sh
# Run a command in an amd64 (x86-64) container, with the repo mounted at /work.
# Use it only for steps that need an x86-64 host: building the x86 engine and `make golden-pack`.
# The x86 engine needs FMA/F16C, so run it under `qemu-x86_64 -cpu max` (X86_RUN).
# Usage (from anywhere in the repo, on macOS):
#   riscv64/dev/x86.sh make golden-pack X86_RUN="qemu-x86_64 -cpu max"
#   riscv64/dev/x86.sh            # interactive shell
set -e
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
IMAGE=llmasm-x86
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    # amd64/debian, not debian: the legacy builder ignores --platform and would reuse a local arm64 debian:trixie
    printf 'FROM amd64/debian:trixie\nRUN apt-get update && apt-get install -y --no-install-recommends nasm binutils make python3 python3-numpy qemu-user && rm -rf /var/lib/apt/lists/*\nWORKDIR /work\n' \
        | docker build --platform linux/amd64 -t "$IMAGE" -
fi
TTY=""
[ -t 0 ] && TTY="-it"
[ $# -eq 0 ] && set -- bash
exec docker run --rm $TTY --platform linux/amd64 -v "$ROOT":/work -w /work "$IMAGE" "$@"
