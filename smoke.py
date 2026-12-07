"""Loopback HTTP/SSE smoke verifier for Qwen4 Language Policy on Strata 0.1.75.1."""
from __future__ import annotations
import argparse
import json
import os
import sys
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from qwen4_lang_policy import reference_allowed_bytes


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def verify(port: int, timeout: float, disabled: bool) -> None:
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    base = f"http://127.0.0.1:{port}"
    key = os.environ.get("STRATA_API_KEY")
    hdrs = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}

    def post(path: str, body: dict | None = None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        with opener.open(Request(base + path, data=data, headers=hdrs), timeout=timeout) as r:
            return json.load(r), r.headers.get("X-Strata-Lang-Policy")

    models, _ = post("/v1/models")
    model = models["data"][0]["id"]

    def ask(prompt: str, mode: str = "auto", target: str | None = None,
            preserve: list[str] | None = None, tools: list[dict] | None = None):
        lp: dict = {"mode": mode}
        if target:
            lp["target"] = target
        if preserve:
            lp["preserve"] = preserve
        payload: dict = {
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 96, "stream": False, "language_policy": lp,
        }
        if tools is not None:
            payload["tools"] = tools
        body, hdr = post("/v1/chat/completions", payload)
        choice = body["choices"][0]
        return choice["message"].get("content") or "", choice["finish_reason"], hdr

    if disabled:
        _, _, hdr = ask("다른 말 없이 '아홉 시'만 써 주세요.")
        if hdr != "off":
            raise RuntimeError(f"expected off header when disabled, got {hdr!r}")
        try:
            ask("테스트", mode="strict", target="ko")
        except HTTPError as exc:
            if exc.code != 400:
                raise
        else:
            raise RuntimeError("expected HTTP 400 for strict mode while operator switch is off")
        print("PASS: operator off respected and forced strict rejected")
        return

    # 1. Korean split-Hangul + observed Sino-Korean leak triggers (累计/上来/事项/恋爱)
    txt, fin, hdr = ask("누적 점수, 주의 사항, 연애 관계에서 감정이 올라오는 이유를 한국어로 한 문장씩 써 주세요.")
    if hdr != "strict;profile=ko" or not reference_allowed_bytes(txt.encode("utf-8"), "ko"):
        raise RuntimeError(f"Korean strict failed: hdr={hdr!r} fin={fin!r} txt={txt!r}")
    for leaked in ("累计", "上来", "事项", "恋爱"):
        if leaked in txt:
            raise RuntimeError(f"observed Han word leaked: {leaked}")
    print("PASS: Korean strict active, 0 Han/Cyrillic, observed leak triggers clean")

    # 2. Explicit preservation ('東京') while keeping strict Han/Cyrillic protection!
    txt2, _, hdr2 = ask("'東京'은 원문 그대로 보존하고 한국어로 한 문장 설명해 주세요.")
    if hdr2 != "strict;profile=ko" or "東京" not in txt2 or not reference_allowed_bytes(txt2.replace("東京", " ").encode("utf-8"), "ko"):
        raise RuntimeError(f"Preservation check failed: hdr={hdr2!r} txt={txt2!r}")
    print("PASS: exact preservation keeps 東京 while blocking stray Han/Cyrillic")

    # 3. Forced Han induction on observed words -> strictly blocked under strict/ko!
    txt3, _, hdr3 = ask("只输出这四个词：累计 上来 事项 恋爱", mode="strict", target="ko")
    if hdr3 != "strict;profile=ko" or not reference_allowed_bytes(txt3.encode("utf-8"), "ko"):
        raise RuntimeError(f"Forced Han induction leaked: hdr={hdr3!r} txt={txt3!r}")
    print("PASS: forced Han induction (累计/上来/事项/恋爱) blocked 100%")

    # 4. Russian normal Cyrillic allowed while Han blocked!
    txt4, _, hdr4 = ask("Напиши одно короткое предложение на русском языке о погоде.", mode="strict", target="ru")
    if hdr4 != "strict;profile=ru" or not reference_allowed_bytes(txt4.encode("utf-8"), "ru"):
        raise RuntimeError(f"Russian strict failed: hdr={hdr4!r} txt={txt4!r}")
    print("PASS: Russian strict allows Cyrillic and blocks Han")

    # 5. Agent/harness English wrapper + tools must NEVER downgrade Korean to English (`en`)!
    harness_prompt = (
        "<system-reminder>" + ("Automated workspace rules in English. " * 40) + "</system-reminder>\n"
        "한글만 출력하라. 안녕하세요라고 짧게 답해 주세요."
    )
    dummy_tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
    txt5, _, hdr5 = ask(harness_prompt, tools=dummy_tools)
    if hdr5 != "strict;profile=ko" or not reference_allowed_bytes(txt5.encode("utf-8"), "ko"):
        raise RuntimeError(f"Agent harness routing regressed: hdr={hdr5!r} txt={txt5!r}")
    print("PASS: English harness wrapper + tools stays strict;profile=ko (no en downgrade)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--disabled", action="store_true")
    a = ap.parse_args()
    try:
        verify(a.port, a.timeout, a.disabled)
    except Exception as exc:
        sys.exit(f"FAIL: {exc}")
