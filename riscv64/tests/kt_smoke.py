#!/usr/bin/env python3
"""Smoke test for the riscv64 golden-vector driver (kt_rv64).

Builds record streams in the kt_x86.asm format with gen_golden.py's Rec class
and checks the driver's output and exit codes for a few cases that the golden
groups do not cover: an empty stream and ops the driver does not implement.

Usage: kt_smoke.py --kt build/rv64/kt_rv64 [--run "qemu-riscv64 -cpu rv64,v=false"]
"""

import argparse
import os
import shlex
import struct
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "aarch64", "tests"))
from gen_golden import OP, Rec, cstr  # noqa: E402


def rec_strlen(s):
    r = Rec(OP["strlen"], "str_len")
    r.args[0] = r.add(cstr(s))
    r.out_new(8)
    return r.bytes()


def rec_streq(a, b):
    r = Rec(OP["streq"], "str_eq")
    r.args[0] = r.add(cstr(a))
    r.args[1] = r.add(cstr(b))
    r.out_new(8)
    return r.bytes()


def rec_op(op):
    r = Rec(op, f"op {op}")
    r.out_new(8)
    return r.bytes()


CASES = [
    # (name, input bytes, expected exit code, expected stdout or None to ignore)
    ("str_len hello", rec_strlen("hello"), 0, struct.pack("<Q", 5)),
    ("str_eq equal", rec_streq("abc", "abc"), 0, struct.pack("<Q", 1)),
    ("str_eq differ", rec_streq("abc", "abd"), 0, struct.pack("<Q", 0)),
    ("empty input", b"", 0, b""),
    ("op 99 out of range", rec_op(99), 2, None),
    ("op 1 not ported", rec_op(OP["expf8"]), 2, None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kt", required=True)
    ap.add_argument("--run", default="")
    args = ap.parse_args()
    cmd = shlex.split(args.run) + [os.path.abspath(args.kt)]
    for name, blob, want_rc, want_out in CASES:
        p = subprocess.run(cmd, input=blob, capture_output=True)
        if p.returncode != want_rc or (want_out is not None and p.stdout != want_out):
            print(f"kt_smoke: FAIL {name}: exit {p.returncode} (want {want_rc}), "
                  f"stdout {p.stdout[:32].hex()} (want {want_out.hex() if want_out is not None else 'any'}), "
                  f"stderr {p.stderr[:200]!r}")
            return 1
    print(f"kt_smoke: {len(CASES)} cases ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
