"""Tests for MTHR quality recovery on observed Han words (累计/上来/事项/恋爱) + full E2E HTTP/SSE smoke."""
from __future__ import annotations
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
import numpy as np
import pytest

from qwen4_lang_policy import (
    STATUS_OK,
    PolicyEngine,
    VisibleStreamGuard,
    VisibleStreamViolation,
    VocabPack,
    patch_strata_01751,
    resolve_language_plan,
)
import smoke

import os

TEMP_ASSETS = Path(os.environ.get("QWEN4_ASSETS_DIR", ""))
QWEN4_TIKTOKEN = TEMP_ASSETS / "tiktoken.model" if str(TEMP_ASSETS) else Path("__missing__")
QWEN4_TOK_CFG = TEMP_ASSETS / "tokenizer_config.json" if str(TEMP_ASSETS) else Path("__missing__")
STRATA_ROOT = TEMP_ASSETS / "strata" if str(TEMP_ASSETS) else Path("__missing__")


@pytest.mark.skipif(not (QWEN4_TIKTOKEN.is_file() and QWEN4_TOK_CFG.is_file()), reason="Qwen4 tokenizer not cached")
def test_mthr_rescues_korean_over_english_on_observed_4_han_words():
    """Verify MTHR rescues natural Hangul ('누'/'올'/'사항'/'연') over stray English fallback
    when 累计/上来/事项/恋爱 spikes to #1, while leaving genuine English ('HTTP'/'Python') 100% untouched!"""
    vocab = VocabPack.from_qwen4_tiktoken(QWEN4_TIKTOKEN, QWEN4_TOK_CFG)
    eng = PolicyEngine("ko", vocab)
    tmap = {raw: i for i, raw in enumerate(vocab.tokens) if int(vocab.token_types[i]) == 1}

    cases = [
        ("累计", "total", "누"),
        ("上来", "up", "올"),
        ("事项", "item", "사항"),
        ("恋爱", "love", "연"),
    ]
    for han_w, en_fallback, ko_target in cases:
        tid_han = tmap[han_w.encode()]
        tid_en = tmap[en_fallback.encode()]
        tid_ko = tmap[ko_target.encode()]
        assert not eng.is_allowed(0, tid_han, 5)
        assert eng.is_allowed(0, tid_en, 5) and eng.is_allowed(0, tid_ko, 5)

        logits = np.full(eng.vocab_size, -20.0, dtype=np.float32)
        logits[tid_han] = 12.0   # Observed Qwen4 1-token Chinese shortcut spikes to #1!
        logits[tid_en] = 4.2     # Stray English runner-up
        logits[tid_ko] = 3.5     # Fragmented Korean syllable slightly below English (-0.7)

        # Pure hard masking blocks Han -> falls into awkward English!
        sc_hard, tok_hard = eng.sample_greedy(logits, 0, 5)
        assert sc_hard == STATUS_OK and tok_hard == tid_en

        # With MTHR (+2.0): detects max_forbidden (12.0) > max_valid (4.2) -> rescues natural Korean!
        sc_m, tok_m, trig = eng.sample_greedy_mthr(logits, 0, 5, mthr_delta=2.0)
        assert sc_m == STATUS_OK and trig is True and tok_m == tid_ko

    # ZERO PERTURBATION INVARIANT on genuine English technical terms ('HTTP', 'Python', 'API'):
    for tech in ("HTTP", "Python", "API"):
        tid_tech = tmap[tech.encode()]
        tid_ko = tmap["한".encode()]
        logits = np.full(eng.vocab_size, -20.0, dtype=np.float32)
        logits[tid_tech] = 11.0
        logits[tid_ko] = 10.5
        logits[tmap["累计".encode()]] = 2.0  # Forbidden Han is NOT top argmax!
        sc_m, tok_m, trig = eng.sample_greedy_mthr(logits, 0, 5, mthr_delta=2.0)
        assert sc_m == STATUS_OK and trig is False and tok_m == tid_tech  # 100% untouched!


@pytest.mark.skipif(not STRATA_ROOT.is_dir(), reason="Strata 0.1.75.1 not cached")
def test_full_5_file_strata_01751_gpu_patch_anchors():
    """Verify complete 5-file zero-copy GPU patch applies cleanly to Strata 0.1.75.1."""
    patched = patch_strata_01751(STRATA_ROOT)
    assert set(patched.keys()) == {
        "engine/include/strata/kernels/sampler.hpp",
        "engine/src/kernels/cuda/sampler.cu",
        "engine/src/core/verify.cpp",
        "engine/src/program/generate.cpp",
        "terminal/serve/server.py",
    }
    assert "bool q4lp_strict = false;" in patched["engine/include/strata/kernels/sampler.hpp"]
    assert "q4lp_mask_head_logits_gpu(" in patched["engine/src/kernels/cuda/sampler.cu"]
    assert "q4lp_mask_and_stats_indexed_kernel<<<" in patched["engine/src/kernels/cuda/sampler.cu"]
    assert patched["engine/src/core/verify.cpp"].count("q4lp_mask_head_logits_gpu(") == 2  # BOTH run() AND pl_finish()!
    assert patched["engine/src/core/verify.cpp"].count("q4lp_sentinel_guard_and_reset_gpu(") == 2
    assert "lang_profile" in patched["engine/src/program/generate.cpp"]
    assert "lang_allow" in patched["engine/src/program/generate.cpp"]
    assert "lang_margin" in patched["engine/src/program/generate.cpp"]
    assert "q4lp_read_and_reset_gpu_telemetry(" in patched["engine/src/program/generate.cpp"]
    assert patched["engine/src/core/verify.cpp"].count("greedy_fast_path_all_valid(") == 2
    assert "commit_barrier(*q4lp_active_policy" in patched["engine/src/program/generate.cpp"]
    assert "_q4lp_admit_and_guard(" in patched["terminal/serve/server.py"]
    assert "_strata_lang_allow" in patched["terminal/serve/server.py"]
    assert "<tool_call>" in patched["terminal/serve/server.py"]
    assert "_qguard.feed(_qp.text)" in patched["terminal/serve/server.py"]


def test_quoted_foreign_literal_preserve_intent():
    """Verify Korean quoting phrases ('원래 단어를 인용해서') extract quoted Han literals into preserve_literals."""
    plan = resolve_language_plan(
        {},
        [{"role": "user", "content": "'累计'와 '事项'이 한국어로 무슨 뜻인지 원래 단어를 인용해서 설명해줘."}],
        operator_enabled=True,
        engine_certified=True,
    )
    assert plan.profile == "ko"
    assert plan.preserve_literals == ("累计", "事项")


def test_e2e_mock_strata_http_server_and_smoke():
    """Run real loopback HTTP server exercising resolve_language_plan + VisibleStreamGuard + smoke.py."""
    state = {"enabled": False}

    class _MockStrataHandler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def _send_json(self, code: int, obj: dict, policy_hdr: str | None = None):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if policy_hdr is not None:
                self.send_header("X-Strata-Lang-Policy", policy_hdr)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": "qwen4-35b-a3b-mock"}]})

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(ln).decode("utf-8"))
            try:
                plan = resolve_language_plan(
                    req, req.get("messages", []),
                    operator_enabled=state["enabled"], engine_certified=True,
                    tools_present=bool(req.get("tools")),
                )
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
                return

            prompt = req["messages"][-1]["content"]
            if plan.profile == "ru":
                reply = "Сегодня в Москве ясная и тёплая погода."
            elif "東京" in prompt:
                reply = "東京은 일본의 수도입니다."
            elif "累计" in prompt and plan.profile == "ko":
                reply = "누적, 올라오다, 사항, 연애로 자연스럽게 표현합니다."
            else:
                reply = "누적 점수와 주의 사항, 연애에서 감정이 올라오는 이유를 한국어로 설명합니다."

            if plan.profile:
                g = VisibleStreamGuard(plan.profile, allowed_literals=plan.preserve_literals)
                g.feed(reply); g.finish()
                reply = g.emitted_visible

            self._send_json(200, {
                "choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}]
            }, policy_hdr=plan.header_value)

    srv = HTTPServer(("127.0.0.1", 0), _MockStrataHandler)
    port = srv.server_address[1]
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    try:
        smoke.verify(port, timeout=5.0, disabled=True)
        state["enabled"] = True
        smoke.verify(port, timeout=5.0, disabled=False)
    finally:
        srv.shutdown()
        srv.server_close()
