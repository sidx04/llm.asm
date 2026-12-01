#!/bin/sh
# Run a command in the native arm64 dev container, with the repo mounted at /work.
# Usage (from anywhere in the repo, on macOS):
#   riscv64/dev/run.sh make test-a64-native GOLDEN=build/golden-a64.tar.gz
#   riscv64/dev/run.sh            # interactive shell
set -e
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
IMAGE=llmasm-dev
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker build --platform linux/arm64 -t "$IMAGE" "$ROOT/riscv64/dev"
fi
TTY=""
[ -t 0 ] && TTY="-it"
[ $# -eq 0 ] && set -- bash
exec docker run --rm $TTY --platform linux/arm64 -v "$ROOT":/work -w /work "$IMAGE" "$@"
