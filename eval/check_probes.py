#!/usr/bin/env python3
"""Check transcripts against eval/probe_items.tsv for regressions into written/ITN form.

Usage:
  python3 eval/check_probes.py <transcripts.jsonl|tsv> [--probes eval/probe_items.tsv]
  python3 eval/check_probes.py --selftest

Input transcripts:
  - JSONL: one JSON object per line with {"id": "...", "text": "..."}
  - TSV:   tab-separated with header `id\ttext` (or 2-column id<TAB>text)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROBES = os.path.join(HERE, "probe_items.tsv")
DIGIT_OR_SYMBOL_RE = re.compile(r"[0-9$€£%@]")
SLASH_BETWEEN_ALNUM_RE = re.compile(r"[A-Za-z0-9]/[A-Za-z0-9]")
DOMAIN_DOT_RE = re.compile(r"[A-Za-z0-9]\.[A-Za-z0-9]")


def load_probes(path: str = DEFAULT_PROBES) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_transcripts(path: str) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    if not lines:
        return out
    if lines[0].lstrip().startswith("{"):
        for ln in lines:
            row = json.loads(ln)
            out[str(row["id"])] = str(row["text"])
        return out
    reader = csv.reader(lines, delimiter="\t")
    rows = list(reader)
    start = 1 if rows and rows[0][:2] == ["id", "text"] else 0
    for r in rows[start:]:
        if len(r) >= 2:
            out[r[0]] = r[1]
    return out


def is_written_pattern(alt: str) -> bool:
    return bool(
        DIGIT_OR_SYMBOL_RE.search(alt)
        or SLASH_BETWEEN_ALNUM_RE.search(alt)
        or DOMAIN_DOT_RE.search(alt)
    )


def check_row(row: dict[str, str], text: str) -> tuple[bool, str]:
    cat = row["cat"]
    if cat == "control":
        if DIGIT_OR_SYMBOL_RE.search(text):
            return False, "unexpected digit/symbol in control item"
        alts = [a.strip().lower() for a in row["expect"].split("|") if a.strip()]
        low = text.lower()
        if alts and not any(a in low for a in alts):
            return False, f"control phrase missing ({row['expect']})"
        return True, "ok"

    m = DIGIT_OR_SYMBOL_RE.search(text)
    if m:
        return False, f"digit/symbol emitted ({m.group(0)!r})"
    if SLASH_BETWEEN_ALNUM_RE.search(text):
        return False, "written slash form emitted"
    if DOMAIN_DOT_RE.search(text):
        return False, "written domain/decimal dot emitted"

    low = text.lower()
    for alt in row["expect"].split("|"):
        alt = alt.strip()
        if alt and is_written_pattern(alt) and alt.lower() in low:
            return False, f"matched written pattern ({alt!r})"
    return True, "ok"


def evaluate(
    probes: list[dict[str, str]], transcripts: dict[str, str]
) -> tuple[int, int, list[tuple[str, str, str]], dict[str, list[int]]]:
    passed = 0
    total = 0
    failures: list[tuple[str, str, str]] = []
    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in probes:
        pid = row["id"]
        if pid not in transcripts:
            continue
        total += 1
        by_cat[row["cat"]][1] += 1
        ok, reason = check_row(row, transcripts[pid])
        if ok:
            passed += 1
            by_cat[row["cat"]][0] += 1
        else:
            failures.append((pid, row["cat"], reason))
    return passed, total, failures, dict(by_cat)


def selftest(probes_path: str = DEFAULT_PROBES) -> int:
    probes = load_probes(probes_path)
    assert len(probes) == 66, f"expected 66 probes, got {len(probes)}"

    spoken_map = {r["id"]: r["spoken"] for r in probes}
    passed, total, failures, _ = evaluate(probes, spoken_map)
    assert total == 66 and passed == 66, f"spoken selftest failed: {passed}/{total} ({failures[:3]})"

    # When fed a written-form ITN alternative per non-control row, all 59 must fail.
    written_map = {}
    for r in probes:
        if r["cat"] == "control":
            written_map[r["id"]] = r["spoken"]
        else:
            written_alts = [a.strip() for a in r["expect"].split("|") if is_written_pattern(a.strip())]
            assert written_alts, f"probe {r['id']} has no written-form alternative in expect={r['expect']!r}"
            written_map[r["id"]] = written_alts[0]
    w_passed, w_total, _, _ = evaluate(probes, written_map)
    assert w_total == 66 and w_passed == 7, f"written regression selftest expected 7/66 controls only, got {w_passed}/{w_total}"
    print(f"check_probes selftest OK ({passed}/{total} spoken clean, 0/59 written forms passed)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("transcripts", nargs="?", help="JSONL or TSV file of transcripts")
    ap.add_argument("--probes", default=DEFAULT_PROBES, help="Path to probe_items.tsv")
    ap.add_argument("--selftest", action="store_true", help="Run built-in self-tests")
    args = ap.parse_args()

    if args.selftest:
        return selftest(args.probes)
    if not args.transcripts:
        ap.error("transcripts path is required unless --selftest is given")

    probes = load_probes(args.probes)
    transcripts = load_transcripts(args.transcripts)
    passed, total, failures, by_cat = evaluate(probes, transcripts)
    if total == 0:
        print("ERROR: 0 matching probe ids found in transcripts", file=sys.stderr)
        return 1

    for cat in sorted(by_cat):
        ok_n, tot_n = by_cat[cat]
        print(f"  {cat:10s} {ok_n}/{tot_n}")
    for pid, cat, reason in failures:
        print(f"FAIL {pid} ({cat}): {reason}")
    print(f"Summary: {passed}/{total} spoken-form clean, {len(failures)} regression(s)")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
