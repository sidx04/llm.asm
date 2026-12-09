#!/bin/sh
# Download the golden-a64 artifact of a "Record goldens" run, resuming after
# dropped connections (gh run download restarts a 1.6 GB file from zero).
# Each attempt asks GitHub for a fresh signed URL (they expire after about a
# minute) and continues the partial zip with an HTTP range request.
# Usage: riscv64/dev/fetch_goldens.sh <run-id> [repo]
#   -> build/golden-a64.tar.gz
set -eu
RUN=${1:?usage: fetch_goldens.sh <run-id> [owner/repo]}
REPO=${2:-sidx04/llm.asm}
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
OUT=$ROOT/build
ZIP=$OUT/golden-a64.zip
mkdir -p "$OUT"

set -- $(gh api "repos/$REPO/actions/runs/$RUN/artifacts" \
    --jq '.artifacts[] | select(.name == "golden-a64" and .expired == false) | "\(.id) \(.size_in_bytes)"')
ID=${1:?no unexpired golden-a64 artifact on run $RUN}
SIZE=$2
TOKEN=$(gh auth token)

have() { [ -f "$ZIP" ] && wc -c < "$ZIP" | tr -d ' ' || echo 0; }

tries=0
while [ "$(have)" -lt "$SIZE" ]; do
    tries=$((tries + 1))
    [ $tries -le 50 ] || { echo "giving up after 50 attempts ($(have) of $SIZE bytes)"; exit 1; }
    URL=$(curl -sS -o /dev/null -w '%{redirect_url}' \
        -H "Authorization: Bearer $TOKEN" -H "Accept: application/vnd.github+json" \
        "https://api.github.com/repos/$REPO/actions/artifacts/$ID/zip")
    [ -n "$URL" ] || { echo "no download URL from GitHub; retrying"; sleep 5; continue; }
    echo "attempt $tries: $(have) of $SIZE bytes"
    curl -sS -C - --speed-limit 1024 --speed-time 60 -o "$ZIP" "$URL" || sleep 3
done
[ "$(have)" -eq "$SIZE" ] || { echo "size mismatch: $(have) != $SIZE"; exit 1; }

unzip -tq "$ZIP"
rm -f "$OUT/golden-a64.tar.gz"
unzip -o -q "$ZIP" golden-a64.tar.gz -d "$OUT"
gzip -t "$OUT/golden-a64.tar.gz"
rm -f "$ZIP"
ls -la "$OUT/golden-a64.tar.gz"
