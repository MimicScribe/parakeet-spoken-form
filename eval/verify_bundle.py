#!/usr/bin/env python3
"""Verify downloaded MimicScribe/parakeet-ultra-spoken-coreml bundle files against pinned SHA-256s.

Usage:
  python3 eval/verify_bundle.py <bundle-dir>
  python3 eval/verify_bundle.py --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import tempfile

REVISION = "e2061ca242a3b59960ebb615041217ec6c69e4f1"
JOINT_WEIGHTS_SHA256 = "76a4383f8ebc4ea1e1e0ff43fa5fdbbea1343f1336fd6eec2a40f420d53470ab"

# Exact 20 files for MimicScribe/parakeet-ultra-spoken-coreml @ e2061ca242a3b59960ebb615041217ec6c69e4f1
FILES: list[tuple[str, int, str]] = [
    ("config.json", 413, "7a8e300ce24ba873a0ccb1ce3c4bfdef945646696d3f8d699a6d6eabf3381010"),
    ("parakeet_v3_vocab.json", 151_122, "7ec60e05f1b24480736ec0eed40900f4626bce1fa9a60fd700ec7e2a59198735"),
    ("parakeet_vocab.json", 151_122, "7ec60e05f1b24480736ec0eed40900f4626bce1fa9a60fd700ec7e2a59198735"),
    ("Preprocessor.mlmodelc/analytics/coremldata.bin", 243, "c9beeb989c8d66f8be11df59bc6df277ec76cee404f6865b46243835ef562f6d"),
    ("Preprocessor.mlmodelc/coremldata.bin", 486, "dbde3f2300842c1fd51ef3ff948a0bcffe65ffd2dca10707f2509f32c1d65b1d"),
    ("Preprocessor.mlmodelc/metadata.json", 2_841, "2a98699e22d279dd37fa1d238aeb1c6db1df0d6fad687775324157689d8f3acf"),
    ("Preprocessor.mlmodelc/model.mil", 28_181, "4b8518a956450fec57f06c2a21bdffc26973f7f1fa6842fb38fe917f896b6b93"),
    ("Preprocessor.mlmodelc/weights/weight.bin", 491_072, "129b76e3aeafa8afa3ea76d995b964b145fe83700d579f6ff42c4c38fa0968ea"),
    ("Encoder.mlmodelc/analytics/coremldata.bin", 243, "d87101d824d6723cf95304da33755c3c60e762663b9ef2b0c4bd0aa166a09a0d"),
    ("Encoder.mlmodelc/coremldata.bin", 514, "397a84a4062f563cbc5f56077c674f09a61d85be5090f61d2f1932afb92ac0fe"),
    ("Encoder.mlmodelc/model.mil", 985_997, "b0209e199d0536af6ea86bf729e536095155adc5ea6913bd47a1165c79f77287"),
    ("Encoder.mlmodelc/weights/weight.bin", 692_099_584, "6276274842deef268b79c658ae1afb999b3f0463645fede8c3e0f1024528c157"),
    ("Decoder.mlmodelc/analytics/coremldata.bin", 243, "fe92b6cfaa012abd5248c0bc877832f19807015abffc60d87b8ccc8ccb48b3b5"),
    ("Decoder.mlmodelc/coremldata.bin", 560, "3b06e66768f0df7e21795f50e2b29300e33eeb1a2579dc42c695279c2d308497"),
    ("Decoder.mlmodelc/model.mil", 13_110, "956f600207f88396017ca5c96cfa3acd5bfee60835a5b44b762e033a8fb28955"),
    ("Decoder.mlmodelc/weights/weight.bin", 23_604_992, "1b1fc60628ef49882e161cb62d9e5c9ae44f5dbfc563fb3704b3f47d0a6a315e"),
    ("JointDecisionv3.mlmodelc/analytics/coremldata.bin", 243, "68d38ca646aebafa7a9329e2efda50f5767c49e89fdb5f77f212072bb66f97c4"),
    ("JointDecisionv3.mlmodelc/coremldata.bin", 592, "5e3af5a4ce686f6c237cadbd9284e10d333bc0e1546633cd0e430e6194044bc4"),
    ("JointDecisionv3.mlmodelc/model.mil", 11_777, "791b3c3cf3eb2079c84623fc880f6bba008d1366e5f8b03e9a8ed8bd4d7194a0"),
    ("JointDecisionv3.mlmodelc/weights/weight.bin", 12_642_764, JOINT_WEIGHTS_SHA256),
]

TOTAL_BYTES = sum(size for _, size, _ in FILES)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dir(bundle_dir: str) -> list[str]:
    errors: list[str] = []
    for rel, want_size, want_sha in FILES:
        full = os.path.join(bundle_dir, rel)
        if not os.path.isfile(full):
            errors.append(f"MISSING {rel}")
            continue
        got_size = os.path.getsize(full)
        if got_size != want_size:
            errors.append(f"SIZE {rel}: got {got_size}, expected {want_size}")
            continue
        got_sha = sha256_file(full)
        if got_sha != want_sha:
            errors.append(f"SHA256 {rel}: got {got_sha[:12]}..., expected {want_sha[:12]}...")
    return errors


def selftest() -> int:
    assert len(FILES) == 20, f"expected 20 files, got {len(FILES)}"
    assert TOTAL_BYTES == 730_186_099, f"unexpected total bytes: {TOTAL_BYTES}"
    for rel, size, sha in FILES:
        assert size > 0, f"non-positive size for {rel}"
        assert re.fullmatch(r"[0-9a-f]{64}", sha), f"invalid sha256 for {rel}"
    with tempfile.TemporaryDirectory() as tmp:
        errs = verify_dir(tmp)
        assert len(errs) == 20, f"expected 20 missing errors on empty dir, got {len(errs)}"
    print(f"verify_bundle selftest OK ({len(FILES)} files, {TOTAL_BYTES:,} bytes)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle_dir", nargs="?", help="Downloaded Core ML bundle directory")
    ap.add_argument("--selftest", action="store_true", help="Run built-in manifest self-tests")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if not args.bundle_dir:
        ap.error("bundle_dir is required unless --selftest is given")

    errors = verify_dir(args.bundle_dir)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(f"FAIL ({len(errors)}/{len(FILES)} checks failed)", file=sys.stderr)
        return 1
    print(f"OK ({len(FILES)}/{len(FILES)} files, {TOTAL_BYTES:,} bytes, rev {REVISION[:8]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
