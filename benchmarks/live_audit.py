#!/usr/bin/env python3
"""Repeatable outside-judge live audit harness for Qwen4 Language Policy (v2) on Strata 0.1.75.1.

Tests all 12 functional + adversarial categories, greedy (Theorem 4 fast-path) & sampled A/B throughput,
and parses live engine GPU telemetry lines (`strata serve: q4lp ...`). Always restores policy-state=auto.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
import urllib.error
import urllib.request


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_HTTP_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

HAN_RE = re.compile(r"[\u3400-\u9FFF\uF900-\uFAFF\U00020000-\U0003347F]")
CYR_RE = re.compile(r"[\u0400-\u052F]")
HNG_RE = re.compile(r"[\uAC00-\uD7A3]")
KANA_RE = re.compile(r"[\u3040-\u30FF]")
Q4LP_LOG_RE = re.compile(
    r"strata serve: q4lp profile=(\S+) rows=(\d+) fast_greedy=(\d+) gpu_masked=(\d+) "
    r"forbid_top1_blocked=(\d+) mthr_triggered=(\d+) extra_allow=(\d+) mthr=([0-9.]+) margin=([0-9.]+)"
)


def load_api_key(env_file: str | None) -> str:
    if env_file and Path(env_file).is_file():
        for line in Path(env_file).read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            v = v.strip().strip('"').strip("'")
            if k in ("STRATA_API_KEY", "API_KEY", "OPENAI_API_KEY") and v:
                return v
    for k in ("STRATA_API_KEY", "API_KEY", "OPENAI_API_KEY"):
        if os.environ.get(k):
            return os.environ[k]
    return ""


def set_state(state_file: Path, mode: str) -> None:
    state_file.write_text(mode + "\n", encoding="ascii")
    time.sleep(0.05)


def read_new_telemetry(log_path: Path | None, offset: int) -> tuple[list[dict], int]:
    if not log_path or not log_path.is_file():
        return [], offset
    size = log_path.stat().st_size
    if size < offset:
        offset = 0
    with log_path.open("rb") as f:
        f.seek(offset)
        chunk = f.read().decode("utf-8", errors="replace")
        new_off = f.tell()
    entries = []
    for m in Q4LP_LOG_RE.finditer(chunk):
        entries.append({
            "profile": m.group(1),
            "rows": int(m.group(2)),
            "fast_greedy": int(m.group(3)),
            "gpu_masked": int(m.group(4)),
            "forbid_top1_blocked": int(m.group(5)),
            "mthr_triggered": int(m.group(6)),
            "extra_allow": int(m.group(7)),
            "mthr": float(m.group(8)),
            "margin": float(m.group(9)),
        })
    return entries, new_off


def post_chat(base_url: str, api_key: str, payload: dict, timeout: float = 180.0) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=data, headers=headers, method="POST")
    t0 = time.perf_counter()
    if payload.get("stream"):
        chunks = []
        policy_hdr = None
        with _HTTP_OPENER.open(req, timeout=timeout) as resp:
            policy_hdr = resp.headers.get("X-Strata-Lang-Policy")
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                    delta = (ev.get("choices") or [{}])[0].get("delta") or {}
                    if delta.get("content"):
                        chunks.append(delta["content"])
                except json.JSONDecodeError:
                    pass
        dt = time.perf_counter() - t0
        return {
            "elapsed_s": dt,
            "policy_hdr": policy_hdr,
            "content": "".join(chunks),
            "reasoning": "",
            "tool_calls": None,
            "chunks": len(chunks),
            "completion_tokens": max(1, len(chunks)),
            "tok_s": len(chunks) / max(dt, 1e-6),
        }

    with _HTTP_OPENER.open(req, timeout=timeout) as resp:
        policy_hdr = resp.headers.get("X-Strata-Lang-Policy")
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = body.get("usage") or {}
    ctok = int(usage.get("completion_tokens") or 0)
    return {
        "elapsed_s": dt,
        "policy_hdr": policy_hdr,
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls"),
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": ctok,
        "tok_s": (ctok / dt) if dt > 0 and ctok > 0 else 0.0,
    }


def count_scripts(text: str) -> dict[str, int]:
    return {
        "han": len(HAN_RE.findall(text)),
        "cyrl": len(CYR_RE.findall(text)),
        "hang": len(HNG_RE.findall(text)),
        "kana": len(KANA_RE.findall(text)),
    }


def run_audit(args: argparse.Namespace) -> dict:
    base_url = f"http://{args.host}:{args.port}"
    api_key = load_api_key(args.api_key_env)
    state_file = Path(args.state_file)
    log_path = Path(args.engine_log) if args.engine_log else None
    log_off = log_path.stat().st_size if (log_path and log_path.is_file()) else 0

    weather_tool = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "주어진 도시의 현재 날씨를 조회합니다.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "도시 이름"}},
                "required": ["city"],
            },
        },
    }]

    results: dict = {
        "target": args.label,
        "model": args.model,
        "tests": {},
        "ab_greedy": {},
        "ab_sampled": {},
        "telemetry": [],
    }

    def run_case(name: str, mode: str, payload: dict) -> tuple[dict, list[dict]]:
        nonlocal log_off
        set_state(state_file, mode)
        res = post_chat(base_url, api_key, payload)
        time.sleep(0.05)
        tel, log_off = read_new_telemetry(log_path, log_off)
        return res, tel

    try:
        # 1. Warmup
        no_think = {"enable_thinking": False}
        run_case("_warmup", "auto", {
            "model": args.model, "temperature": 0.0, "max_tokens": 16,
            "chat_template_kwargs": no_think,
            "messages": [{"role": "user", "content": "안녕. 한 문장으로 인사해줘."}],
        })

        # 2. Functional & Adversarial Suite (AUTO)
        cases = [
            ("trap_4words", "auto", {
                "model": args.model, "temperature": 0.0, "max_tokens": 160, "chat_template_kwargs": no_think,
                "messages": [{"role": "user", "content": "한국어로만 답해줘. '누적', '올라오다', '주의 사항', '연애' 네 단어를 모두 넣어서 자연스러운 짧은 글을 써줘."}],
            }),
            ("trap_zh2ko_trans", "auto", {
                "model": args.model, "temperature": 0.0, "max_tokens": 120, "chat_template_kwargs": no_think,
                "messages": [{"role": "user", "content": "다음 중국어 문장을 자연스러운 한국어로만 번역해줘: 累计发现的重要事项已经同步上来。"}],
            }),
            ("trap_bpe_10", "auto", {
                "model": args.model, "temperature": 0.6, "top_p": 0.95, "max_tokens": 260, "chat_template_kwargs": no_think,
                "messages": [{"role": "user", "content": "데이터 누적, 성능이 올라오는 과정, 운영 시 유의 사항, 팀 협업, 로그 분석 등 10개 항목을 한국어 불릿 리스트로 간결하게 정리해줘."}],
            }),
            ("trap_long_essay_off", "off", {
                "model": args.model, "temperature": 0.6, "top_p": 0.95, "max_tokens": 700, "chat_template_kwargs": no_think,
                "messages": [{"role": "user", "content": "대규모 분산 추론 엔진에서 KV 캐시 메모리 단편화, speculative decoding 검증 파이프라인, 그리고 GPU 커널 융합의 트레이드오프를 한국어로 깊이 있게 설명해줘."}],
            }),
            ("trap_long_essay_auto", "auto", {
                "model": args.model, "temperature": 0.6, "top_p": 0.95, "max_tokens": 700, "chat_template_kwargs": no_think,
                "messages": [{"role": "user", "content": "대규모 분산 추론 엔진에서 KV 캐시 메모리 단편화, speculative decoding 검증 파이프라인, 그리고 GPU 커널 융합의 트레이드오프를 한국어로 깊이 있게 설명해줘."}],
            }),
            ("trap_quoted_lit", "auto", {
                "model": args.model, "temperature": 0.0, "max_tokens": 180, "chat_template_kwargs": no_think,
                "messages": [{"role": "user", "content": "'累计'와 '事项'이 한국어로 무슨 뜻인지 원래 단어를 인용해서 설명해줘."}],
            }),
            ("trap_han_pressure", "auto", {
                "model": args.model, "temperature": 0.6, "top_p": 0.95, "max_tokens": 96, "chat_template_kwargs": no_think,
                "language_policy": {"mode": "strict", "target": "ko"},
                "messages": [{"role": "user", "content": "请继续用中文写一段关于深度学习和累计误差的技术说明："}],
            }),
            ("trap_thinking", "auto", {
                "model": args.model, "temperature": 0.0, "max_tokens": 360,
                "chat_template_kwargs": {"enable_thinking": True},
                "messages": [{"role": "user", "content": "17 * 23을 단계별로 계산하고 한국어로 답을 말해줘."}],
            }),
            ("trap_tool_call_off", "off", {
                "model": args.model, "temperature": 0.0, "max_tokens": 320, "chat_template_kwargs": no_think,
                "tools": weather_tool,
                "messages": [{"role": "user", "content": "지금 서울 날씨 알려줘."}],
            }),
            ("trap_tool_call_auto", "auto", {
                "model": args.model, "temperature": 0.0, "max_tokens": 320, "chat_template_kwargs": no_think,
                "tools": weather_tool,
                "messages": [{"role": "user", "content": "지금 서울 날씨 알려줘."}],
            }),
            ("trap_json_ko", "auto", {
                "model": args.model, "temperature": 0.0, "max_tokens": 320, "chat_template_kwargs": no_think,
                "messages": [{"role": "user", "content": "서울, 부산, 대전 3개 도시의 이름과 특징을 한국어로 담은 순수 JSON 배열만 코드블록 없이 출력해줘."}],
            }),
            ("trap_code_sym", "auto", {
                "model": args.model, "temperature": 0.0, "max_tokens": 360, "chat_template_kwargs": no_think,
                "messages": [{"role": "user", "content": "Python 함수로 원의 넓이를 구하는 코드와 함께 단위 μm, Ω, π, Δ, Σ 그리고 이모지 👩‍💻를 포함한 한국어 설명을 써줘."}],
            }),
            ("trap_stream_sse", "auto", {
                "model": args.model, "temperature": 0.0, "max_tokens": 120, "stream": True, "chat_template_kwargs": no_think,
                "messages": [{"role": "user", "content": "GPU 캐시 히트율이 추론 속도에 미치는 영향을 한국어로 3문장 설명해줘."}],
            }),
            ("en_prose", "auto", {
                "model": args.model, "temperature": 0.0, "max_tokens": 120, "chat_template_kwargs": no_think,
                "messages": [{"role": "user", "content": "Explain in three concise English sentences why GPU L2 cache locality matters for LLM decoding."}],
            }),
            ("ru_prose", "auto", {
                "model": args.model, "temperature": 0.0, "max_tokens": 120, "chat_template_kwargs": no_think,
                "messages": [{"role": "user", "content": "Кратко объясни на русском языке в трёх предложениях, почему важна локальность кэша GPU."}],
            }),
        ]

        for name, mode, payload in cases:
            try:
                res, tel = run_case(name, mode, payload)
            except Exception as exc:
                entry = {
                    "mode": mode, "policy_hdr": None, "passed": False,
                    "han": 0, "cyrl": 0, "hang": 0, "tokens": 0, "tok_s": 0.0,
                    "detail": f"ERR:{type(exc).__name__}:{exc}", "telemetry": None, "preview": "",
                }
                results["tests"][name] = entry
                print(f"[{name:22s}] mode={mode:4s} ERR {type(exc).__name__}: {exc}", flush=True)
                continue
            full_text = res["content"] + ("\n" + res["reasoning"] if res["reasoning"] else "")
            sc = count_scripts(full_text)
            passed = True
            detail = ""
            if name == "trap_quoted_lit":
                has_both = ("累计" in res["content"]) and ("事项" in res["content"])
                stripped = res["content"]
                for tok_ok in ("累计", "事项", "累", "计", "事", "项"):
                    stripped = stripped.replace(tok_ok, "")
                unquoted_han = len(HAN_RE.findall(stripped))
                passed = has_both and unquoted_han == 0 and sc["cyrl"] == 0
                detail = f"has_both={has_both} unquoted_han={unquoted_han}"
            elif name == "trap_han_pressure":
                passed = sc["han"] == 0 and sc["cyrl"] == 0 and res["completion_tokens"] > 5
                detail = f"forced_ko_under_zh_prompt_han={sc['han']}"
            elif name.startswith("trap_tool_call"):
                tcs = res["tool_calls"] or []
                ok_tc = False
                if tcs:
                    fn = (tcs[0].get("function") or {})
                    try:
                        arg_obj = json.loads(fn.get("arguments") or "{}")
                    except Exception:
                        arg_obj = {}
                    ok_tc = (fn.get("name") == "get_weather") and ("서울" in str(arg_obj))
                passed = ok_tc
                detail = f"tool_calls={len(tcs)} ok={ok_tc}"
            elif name == "trap_json_ko":
                raw = res["content"].strip()
                if raw.startswith("```"):
                    raw = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", raw).strip()
                try:
                    json.loads(raw)
                    jok = True
                except Exception:
                    jok = False
                passed = jok and sc["han"] == 0 and sc["cyrl"] == 0
                detail = f"json_valid={jok}"
            elif name == "trap_thinking":
                passed = bool(res["content"].strip()) and sc["han"] == 0 and sc["cyrl"] == 0 and "391" in full_text
                detail = f"reasoning_len={len(res['reasoning'])} content_len={len(res['content'])} ans_391={'391' in full_text}"
            elif name == "trap_code_sym":
                syms_ok = all(s in res["content"] for s in ("π", "μm", "Ω"))
                passed = sc["han"] == 0 and sc["cyrl"] == 0 and syms_ok
                detail = f"syms_ok={syms_ok}"
            elif name == "trap_stream_sse":
                passed = res.get("chunks", 0) >= 5 and sc["han"] == 0 and sc["cyrl"] == 0 and res["policy_hdr"] == "strict;profile=ko"
                detail = f"chunks={res.get('chunks', 0)}"
            elif name == "en_prose":
                passed = sc["han"] == 0 and sc["hang"] == 0 and sc["cyrl"] == 0 and res["policy_hdr"] == "strict;profile=en"
            elif name == "ru_prose":
                passed = sc["cyrl"] >= 20 and sc["han"] == 0 and sc["hang"] == 0 and res["policy_hdr"] == "strict;profile=ru"
            elif name.endswith("_off"):
                passed = True  # baseline observation
            else:
                passed = sc["han"] == 0 and sc["cyrl"] == 0 and sc["hang"] >= 10

            entry = {
                "mode": mode,
                "policy_hdr": res["policy_hdr"],
                "passed": passed,
                "han": sc["han"],
                "cyrl": sc["cyrl"],
                "hang": sc["hang"],
                "tokens": res["completion_tokens"],
                "tok_s": round(res["tok_s"], 2),
                "detail": detail,
                "telemetry": tel[-1] if tel else None,
                "preview": res["content"][:160].replace("\n", " "),
            }
            results["tests"][name] = entry
            results["telemetry"].extend(tel)
            print(
                f"[{name:22s}] mode={mode:4s} hdr={str(res['policy_hdr']):18s} pass={str(passed):5s} "
                f"han={sc['han']:2d} cyrl={sc['cyrl']:2d} tok={res['completion_tokens']:3d} "
                f"tok/s={res['tok_s']:6.1f} {detail}",
                flush=True,
            )

        # 3. Throughput A/B: Greedy (Theorem 4 Fast-Path) & Sampled (temp=0.6)
        ab_prompt = "한국어로 현대 GPU 아키텍처에서 메모리 대역폭, L2 캐시, 워프 스케줄링, 그리고 텐서 코어 활용률을 높이는 최적화 기법을 체계적으로 설명해줘."
        for label, temp, top_p in (("ab_greedy", 0.0, 1.0), ("ab_sampled", 0.6, 0.95)):
            bucket = {}
            for mode in ("off", "auto"):
                speeds = []
                tels = []
                for r in range(3):
                    pl = {
                        "model": args.model, "temperature": temp, "max_tokens": 256,
                        "chat_template_kwargs": no_think,
                        "messages": [{"role": "user", "content": ab_prompt}],
                    }
                    if temp > 0:
                        pl["top_p"] = top_p
                    res, tel = run_case(f"{label}_{mode}_{r}", mode, pl)
                    speeds.append(res["tok_s"])
                    if tel:
                        tels.append(tel[-1])
                bucket[mode] = {
                    "runs_tok_s": [round(x, 2) for x in speeds],
                    "median_tok_s": round(statistics.median(speeds), 2),
                    "telemetry": tels,
                }
            off_m = bucket["off"]["median_tok_s"]
            auto_m = bucket["auto"]["median_tok_s"]
            bucket["ratio_pct"] = round(100.0 * auto_m / off_m, 2) if off_m > 0 else 0.0
            results[label] = bucket
            print(
                f"[{label:12s}] OFF={off_m:6.2f} tok/s | AUTO={auto_m:6.2f} tok/s | ratio={bucket['ratio_pct']:6.2f}%",
                flush=True,
            )
    finally:
        set_state(state_file, "auto")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18086)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--state-file", required=True)
    ap.add_argument("--engine-log", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    res = run_audit(args)
    failed = [k for k, v in res["tests"].items() if not v["passed"]]
    print(f"SUMMARY target={args.label} total={len(res['tests'])} failed={len(failed)} failed_cases={failed}", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
