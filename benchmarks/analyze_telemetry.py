#!/usr/bin/env python3
"""Summarize privacy-safe v0.2.1 routing telemetry JSONL and optional Strata GPU engine logs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

_ENGINE_RE = re.compile(
    r"strata serve: q4lp profile=(?P<profile>\S+)\s+rows=(?P<rows>\d+)\s+"
    r"fast_greedy=(?P<fast_greedy>\d+)\s+gpu_masked=(?P<gpu_masked>\d+)\s+"
    r"forbid_top1_blocked=(?P<forbid>\d+)\s+mthr_triggered=(?P<mthr_hits>\d+)\s+"
    r"extra_allow=(?P<extra_allow>\d+)\s+mthr=(?P<mthr>[0-9.]+)\s+margin=(?P<margin>[0-9.]+)"
    r"(?:\s+tool_rows=(?P<tool_rows>\d+))?(?:\s+tool_ch=(?P<tool_ch>\d+))?"
)


def summarize_telemetry(path: Path) -> dict:
    total = 0
    bad_lines = 0
    first_ts: str | None = None
    last_ts: str | None = None
    by_profile: Counter[str] = Counter()
    by_reason: Counter[str] = Counter()
    by_header: Counter[str] = Counter()
    tools_by_profile: Counter[str] = Counter()
    tools_by_reason: Counter[str] = Counter()
    plain_by_profile: Counter[str] = Counter()
    scripts_counter: Counter[str] = Counter()
    wrapper_count = 0
    mthr_on_count = 0
    tools_count = 0
    inferred_en_under_tools = 0

    if not path.is_file():
        return {"exists": False, "path": str(path), "total": 0}

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                continue
            total += 1
            ts = rec.get("ts")
            if isinstance(ts, str):
                if first_ts is None:
                    first_ts = ts
                last_ts = ts
            prof = rec.get("profile") or "off"
            reason = rec.get("reason") or "unknown"
            hdr = rec.get("header") or "unknown"
            tools = bool(rec.get("tools"))
            by_profile[prof] += 1
            by_reason[reason] += 1
            by_header[hdr] += 1
            if rec.get("wrapper_stripped"):
                wrapper_count += 1
            if rec.get("use_mthr") and prof != "off":
                mthr_on_count += 1
            if tools:
                tools_count += 1
                tools_by_profile[prof] += 1
                tools_by_reason[reason] += 1
                if prof == "en" and reason not in ("authoritative", "explicit-directive", "prior-user-directive"):
                    inferred_en_under_tools += 1
            else:
                plain_by_profile[prof] += 1
            sc = rec.get("scripts_seen") or []
            scripts_counter[",".join(sc) if sc else "latin-only"] += 1

    return {
        "exists": True,
        "path": str(path),
        "total": total,
        "bad_lines": bad_lines,
        "first_ts": first_ts,
        "last_ts": last_ts,
        "tools_requests": tools_count,
        "wrapper_stripped_requests": wrapper_count,
        "mthr_enabled_requests": mthr_on_count,
        "inferred_en_under_tools": inferred_en_under_tools,
        "by_profile": dict(by_profile.most_common()),
        "by_reason": dict(by_reason.most_common()),
        "by_header": dict(by_header.most_common()),
        "tools_by_profile": dict(tools_by_profile.most_common()),
        "tools_by_reason": dict(tools_by_reason.most_common()),
        "plain_by_profile": dict(plain_by_profile.most_common()),
        "scripts_seen": dict(scripts_counter.most_common()),
    }


def summarize_engine_log(path: Path) -> dict:
    if not path.is_file():
        return {"exists": False, "path": str(path), "total_gpu_requests": 0}
    per_prof: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "requests": 0,
            "rows": 0,
            "fast_greedy": 0,
            "gpu_masked": 0,
            "forbid_top1_blocked": 0,
            "requests_with_blocks": 0,
            "max_forbid_single_req": 0,
            "mthr_triggered": 0,
            "mthr_enabled_reqs": 0,
            "extra_allow_reqs": 0,
        }
    )
    total = 0
    duplicate_rows_skipped = 0
    prev_sig: tuple | None = None
    prev_was_dedup = False
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _ENGINE_RE.search(line)
            if not m:
                continue
            prof = m.group("profile")
            rows = int(m.group("rows"))
            fg = int(m.group("fast_greedy"))
            gm = int(m.group("gpu_masked"))
            fb = int(m.group("forbid"))
            mh = int(m.group("mthr_hits"))
            ea = int(m.group("extra_allow"))
            mthr_v = m.group("mthr")
            margin_v = m.group("margin")
            sig = (prof, rows, fg, gm, ea, mthr_v, margin_v)
            # Deduplicate 2nd identical flush line emitted per request on --pipeline-windows 2 (already zeroed counters)
            if prev_sig == sig and not prev_was_dedup and fb == 0 and mh == 0:
                duplicate_rows_skipped += 1
                prev_was_dedup = True
                continue
            prev_sig = sig
            prev_was_dedup = False
            total += 1
            d = per_prof[prof]
            d["requests"] += 1
            d["rows"] += rows
            d["fast_greedy"] += fg
            d["gpu_masked"] += gm
            d["forbid_top1_blocked"] += fb
            if fb > 0:
                d["requests_with_blocks"] += 1
            if fb > d["max_forbid_single_req"]:
                d["max_forbid_single_req"] = fb
            d["mthr_triggered"] += mh
            if float(mthr_v) > 0.0:
                d["mthr_enabled_reqs"] += 1
            if ea > 0:
                d["extra_allow_reqs"] += 1
    return {
        "exists": True,
        "path": str(path),
        "total_gpu_requests": total,
        "duplicate_rows_skipped": duplicate_rows_skipped,
        "by_profile": dict(per_prof),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze Strata language-policy v0.2.1 routing & GPU telemetry.")
    ap.add_argument("--telemetry", type=Path, required=True, help="Path to routing-telemetry.jsonl")
    ap.add_argument("--engine-log", type=Path, default=None, help="Optional path to engine-mainstream.log")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    args = ap.parse_args(argv)

    rt = summarize_telemetry(args.telemetry)
    eng = summarize_engine_log(args.engine_log) if args.engine_log else None

    if args.as_json:
        print(json.dumps({"routing": rt, "engine": eng}, indent=2, ensure_ascii=False))
        return 0

    print("=== Routing Telemetry (v0.2.1) ===")
    if not rt["exists"]:
        print(f"File not found: {rt['path']}")
    else:
        print(f"Path: {rt['path']}")
        print(f"Total requests: {rt['total']} (bad lines: {rt['bad_lines']})")
        print(f"Window: {rt['first_ts']} .. {rt['last_ts']}")
        print(
            f"Tools active: {rt['tools_requests']} | Wrapper stripped: {rt['wrapper_stripped_requests']} "
            f"| MTHR enabled: {rt['mthr_enabled_requests']} | Inferred-en under tools: {rt['inferred_en_under_tools']}"
        )
        print(f"Profiles: {rt['by_profile']}")
        print(f"Reasons: {rt['by_reason']}")
        print(f"Tools profiles: {rt['tools_by_profile']}")
        print(f"Tools reasons: {rt['tools_by_reason']}")
        print(f"Scripts seen: {rt['scripts_seen']}")

    if eng is not None:
        print("\n=== Strata GPU Engine Telemetry ===")
        if not eng["exists"]:
            print(f"File not found: {eng['path']}")
        else:
            print(
                f"Path: {eng['path']} | Total GPU-protected requests: {eng['total_gpu_requests']} "
                f"(duplicate flush lines skipped: {eng['duplicate_rows_skipped']})"
            )
            for prof, st in sorted(eng["by_profile"].items()):
                fg_pct = (100.0 * st["fast_greedy"] / st["rows"]) if st["rows"] else 0.0
                print(
                    f"  [{prof}] reqs={st['requests']} rows={st['rows']} fast_greedy={fg_pct:.1f}% "
                    f"forbid_top1_blocked={st['forbid_top1_blocked']} (reqs_with_blocks={st['requests_with_blocks']}, max={st['max_forbid_single_req']}) "
                    f"mthr_triggered={st['mthr_triggered']} (mthr_reqs={st['mthr_enabled_reqs']}, extra_allow_reqs={st['extra_allow_reqs']})"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
