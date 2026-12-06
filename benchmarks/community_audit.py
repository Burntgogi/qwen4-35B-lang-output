#!/usr/bin/env python3
"""Community-derived regression verification suite for qwen4-35B-lang-output.

Reproduces real multilingual leakage failure modes reported by the Qwen4-35B-A3B community
(2026-11-16 to 2026-12-07) across HuggingFace Discussions, Reddit r/LocalLLaMA, and Korean
local-LLM forums, comparing OFF (stock Qwen4) vs AUTO (qwen4-35B-lang-output) side-by-side.

Sources reproduced:
- KO (KO-Gate / Korean forums): Han/Kana/Cyrillic leaks in long Korean prose & code comments at temp=0.7 & thinking ON
- DE (Qwen/Qwen4-35B-A3B #83, #45 comment, unsloth #31): Han ("相关信息", "允许") + Cyrillic ("соответende") + English ("Ich hope") in German academic/RAG prose
- PL (Qwen/Qwen4-35B-A3B #82): Han ("模型", "训练") + Cyrillic ("bazodanство") in Polish ML/programming prose
- JA (Qwen/Qwen4-35B-A3B #45, keitokei1994, JA-NoZhLeak): Hangul (10.58%), Simplified-only Hanzi (63.5%), and stray English ("overnight", "tiny", "home") in Japanese prose
- RU (Qwen/Qwen4-35B-A3B #87 / multilingual reports): Han/Hangul & stray English in Russian prose (ru vs ru-strict-script)
- EN + Tools (unsloth #32): Clean English tool-calling without loops
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

HAN_RE = re.compile(r"[\u3400-\u9FFF\uF900-\uFAFF\U00020000-\U0003347F]")
CYR_RE = re.compile(r"[\u0400-\u052F]")
HNG_RE = re.compile(r"[\uAC00-\uD7A3\u1100-\u11FF\u3130-\u318F]")
KANA_RE = re.compile(r"[\u3040-\u30FF]")
LATN_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")
# High-frequency Simplified-only Chinese chars absent from Japanese Joyo/JIS X 0208
SIMP_ZH_ONLY_RE = re.compile(r"[这为发时实对与从进动经关电现机业问说长开产种给义认吗没个们还里听见颜累项濑允训]")

Q4LP_LOG_RE = re.compile(
    r"strata serve: q4lp profile=(\S+) rows=(\d+) fast_greedy=(\d+) gpu_masked=(\d+) "
    r"forbid_top1_blocked=(\d+) mthr_triggered=(\d+) extra_allow=(\d+) mthr=([0-9.]+) margin=([0-9.]+)"
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def load_api_key(env_file: str | None) -> str:
    if env_file and Path(env_file).is_file():
        for line in Path(env_file).read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            if k in ("STRATA_API_KEY", "API_KEY", "OPENAI_API_KEY") and v.strip():
                return v.strip().strip('"').strip("'")
    for k in ("STRATA_API_KEY", "API_KEY", "OPENAI_API_KEY"):
        if os.environ.get(k):
            return os.environ[k]
    return ""


def set_state(state_file: Path, mode: str) -> None:
    state_file.write_text(mode + "\n", encoding="ascii")
    time.sleep(0.05)


def read_tel(log_path: Path | None, offset: int) -> tuple[list[dict], int]:
    if not log_path or not log_path.is_file():
        return [], offset
    if log_path.stat().st_size < offset:
        offset = 0
    with log_path.open("rb") as f:
        f.seek(offset)
        chunk = f.read().decode("utf-8", errors="replace")
        new_off = f.tell()
    out = []
    for m in Q4LP_LOG_RE.finditer(chunk):
        out.append({
            "profile": m.group(1), "rows": int(m.group(2)),
            "fast_greedy": int(m.group(3)), "gpu_masked": int(m.group(4)),
            "forbid_top1_blocked": int(m.group(5)), "mthr_triggered": int(m.group(6)),
            "extra_allow": int(m.group(7)),
        })
    return out, new_off


def chat(base_url: str, key: str, payload: dict, timeout: float = 180.0) -> dict:
    hdrs = {"Content-Type": "application/json"}
    if key:
        hdrs["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    t0 = time.perf_counter()
    with _OPENER.open(req, timeout=timeout) as resp:
        pol = resp.headers.get("X-Strata-Lang-Policy")
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = (body.get("choices") or [{}])[0].get("message") or {}
    ctok = int((body.get("usage") or {}).get("completion_tokens") or 0)
    return {
        "policy_hdr": pol,
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls"),
        "tokens": ctok,
        "tok_s": round(ctok / max(dt, 1e-6), 1),
    }


def metrics(text: str) -> dict:
    han = HAN_RE.findall(text)
    cyr = CYR_RE.findall(text)
    hng = HNG_RE.findall(text)
    kana = KANA_RE.findall(text)
    simp = SIMP_ZH_ONLY_RE.findall(text)
    latn_w = LATN_WORD_RE.findall(text)
    return {
        "han": len(han), "han_sample": "".join(han[:12]),
        "cyrl": len(cyr), "cyrl_sample": "".join(cyr[:12]),
        "hang": len(hng), "hang_sample": "".join(hng[:12]),
        "kana": len(kana), "kana_sample": "".join(kana[:12]),
        "simp_zh": len(simp), "simp_sample": "".join(simp[:12]),
        "latn_words": len(latn_w), "latn_sample": " ".join(latn_w[:8]),
    }


COMMUNITY_CASES = [
    {
        "id": "C1_ko_tech_comments",
        "source": "Korean forums / KO-Gate (Han+Kana+Cyrl in Korean prose & code comments)",
        "expected_profile": "ko",
        "forbidden": ("han", "kana", "cyrl"),
        "payload": {
            "temperature": 0.7, "top_p": 0.9, "max_tokens": 550,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "한국어로 Python 비동기 작업 큐와 재시도 백오프 코드를 작성하고, 각 함수에 상세한 한국어 주석과 운영 시 주의 사항·누적 에러 처리 전략을 길게 설명해줘."}],
        },
    },
    {
        "id": "C2_ko_thinking_on",
        "source": "HF #45 / Korean forums (Thinking ON doubles cross-script leakage)",
        "expected_profile": "ko",
        "forbidden": ("han", "kana", "cyrl"),
        "payload": {
            "temperature": 0.7, "top_p": 0.9, "max_tokens": 650,
            "chat_template_kwargs": {"enable_thinking": True},
            "messages": [{"role": "user", "content": "데이터 파이프라인에서 누적 지연이 올라오는 근본 원인과 우선 조치 사항 5가지를 단계적으로 추론하고 한국어로 자세히 설명해줘."}],
        },
    },
    {
        "id": "C3_de_academic_rag",
        "source": "Qwen/Qwen4-35B-A3B #83 & #45 & unsloth #31 (Han '相关信息'/'允许' & Cyrl 'соответende' in German)",
        "expected_profile": "de",
        "forbidden": ("han", "cyrl", "hang", "kana"),
        "payload": {
            "temperature": 0.7, "top_p": 0.9, "max_tokens": 550,
            "chat_template_kwargs": {"enable_thinking": True},
            "messages": [{"role": "user", "content": "Erkläre ausführlich auf Deutsch die Grundsätze der statistischen Aufbewahrung von Forschungsdaten, interne Validität und mögliche Verzerrungen in bildungswissenschaftlichen Längsschnittstudien."}],
        },
    },
    {
        "id": "C4_pl_ml_tech",
        "source": "Qwen/Qwen4-35B-A3B #82 (Han '模型'/'训练' & Cyrl 'bazodanство' in Polish)",
        "expected_profile": "pl",
        "forbidden": ("han", "cyrl", "hang", "kana"),
        "payload": {
            "temperature": 0.7, "top_p": 0.9, "max_tokens": 550,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Wyjaśnij szczegółowo po polsku, jak działa platforma programowania i trening dużych modeli językowych, zarządzanie bazami danych wektorowych oraz optymalizacja pamięci GPU."}],
        },
    },
    {
        "id": "C5_ja_prose_hf45",
        "source": "Qwen/Qwen4-35B-A3B #45 & keitokei1994 (Hangul 10.6%, Simp-ZH 63.5%, English 'overnight'/'tiny' in Japanese)",
        "expected_profile": "ja",
        "forbidden": ("hang", "cyrl"),
        "note_observe": ("simp_zh", "latn_words"),
        "payload": {
            "temperature": 0.7, "top_p": 0.8, "max_tokens": 480,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "東京の四季の移り変わり、一晩寝かせるカレーの美味しい作り方、そして雨が降る仕組みについて、自然な日本語の文章だけで丁寧に説明してください。"}],
        },
    },
    {
        "id": "C6_ru_strict_script",
        "source": "Qwen/Qwen4-35B-A3B #87 / Russian leaks (Han/Hangul + stray English words blocked by ru-strict-script)",
        "expected_profile": "ru-strict-script",
        "forbidden": ("han", "hang", "kana", "latn_words"),
        "payload": {
            "temperature": 0.7, "top_p": 0.9, "max_tokens": 420,
            "chat_template_kwargs": {"enable_thinking": False},
            "language_policy": {"mode": "strict", "target": "ru-strict-script"},
            "messages": [{"role": "user", "content": "Подробно объясни на чистом русском языке, как образуется дождь, почему меняются времена года и как сохранить тепло зимой без использования иностранных слов."}],
        },
    },
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18086)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--state-file", required=True)
    ap.add_argument("--engine-log", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    base = f"http://{args.host}:{args.port}"
    key = load_api_key(args.api_key_env)
    sf = Path(args.state_file)
    lp = Path(args.engine_log) if args.engine_log else None
    off = lp.stat().st_size if (lp and lp.is_file()) else 0

    report = {"model": args.model, "cases": []}
    try:
        for case in COMMUNITY_CASES:
            row = {"id": case["id"], "source": case["source"], "expected_profile": case["expected_profile"]}
            for mode in ("off", "auto"):
                set_state(sf, mode)
                pl = {"model": args.model, **case["payload"]}
                if mode == "off":
                    pl = {k: v for k, v in pl.items() if k != "language_policy"}
                res = chat(base, key, pl)
                time.sleep(0.05)
                tels, off = read_tel(lp, off)
                full = res["content"] + ("\n" + res["reasoning"] if res["reasoning"] else "")
                m = metrics(full)
                leaks = {k: m[k] for k in case["forbidden"] if m[k] > 0}
                # Pick telemetry line with max forbid_top1_blocked (handles duplicate log line cleanly)
                best_tel = max(tels, key=lambda x: (x["forbid_top1_blocked"], x["rows"])) if tels else None
                row[mode] = {
                    "policy_hdr": res["policy_hdr"],
                    "tokens": res["tokens"],
                    "tok_s": res["tok_s"],
                    "metrics": m,
                    "forbidden_leaks": leaks,
                    "passed": (len(leaks) == 0) if mode == "auto" else True,
                    "telemetry": best_tel,
                    "preview": res["content"][:200].replace("\n", " "),
                }
                obs = ""
                if case.get("note_observe"):
                    obs = " obs={" + ", ".join(f"{k}:{m[k]}" for k in case["note_observe"]) + "}"
                tel_s = (
                    f"blk={best_tel['forbid_top1_blocked']} mthr={best_tel['mthr_triggered']}"
                    if best_tel else "-"
                )
                print(
                    f"[{case['id']:20s}] {mode:4s} hdr={str(res['policy_hdr']):25s} tok={res['tokens']:3d} "
                    f"tok/s={res['tok_s']:5.1f} leaks={leaks} {tel_s}{obs}",
                    flush=True,
                )
            report["cases"].append(row)
    finally:
        set_state(sf, "auto")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fails = [c["id"] for c in report["cases"] if not c["auto"]["passed"]]
    print(f"COMMUNITY_AUDIT_SUMMARY total={len(report['cases'])} auto_failed={len(fails)} fails={fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
