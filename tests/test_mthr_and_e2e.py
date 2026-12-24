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
    assert "_qguard.feed_typed_visible(_qp.text)" in patched["terminal/serve/server.py"]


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


def _make_synthetic_strata_tree(root: Path, *, mode: str) -> None:
    """Create minimal synthetic Strata 5-file tree matching 0.1.75.1–0.1.77 or 0.1.81 anchors."""
    files: dict[str, str] = {
        "engine/include/strata/kernels/sampler.hpp": (
            "struct SamplerParams {\n"
            "    bool gumbel = false;         // STRATA_SPEC_GUMBEL=1: Gumbel-max pick keyed by (seed, counter, token id) - see sampler.cu\n"
            "};\n"
            "void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,\n"
            "                   const SamplerParams& p, int* out, void* stream);\n"
        ),
        "engine/src/kernels/cuda/sampler.cu": (
            "namespace strata::kernels {\n"
            "void f() {\n"
            "    const cudaError_t e = cudaGetLastError();\n"
            "    if (e != cudaSuccess) {\n"
            "        std::fprintf(stderr, \"sample_tokens launch: %s\\n\", cudaGetErrorString(e));\n"
            "    }\n"
            "    if (p.greedy || p.temperature <= 0.0f) {\n"
            "        // Without penalties (shmem == 0: no window) on sm_90+\n"
            "        // A tie between two `-inf` candidates leaves `wi == n_vocab`, and the serial version answered 0.\n"
            "        if (lane == 0) out[t] = (wi < n_vocab) ? wi : 0;\n"
            "    }\n"
            "}\n"
            "}  // namespace strata::kernels\n"
        ),
        "engine/src/core/verify.cpp": (
            "bool Verifier::run() {\n"
            "    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;\n"
            "    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {\n"
            "        ensure_full_logits(T, false);\n"
            "        ensure_head_logits(T);\n"
            "        SamplerParams sp = sampling_;\n"
            "        sp.counter = (uint64_t) pos0;\n"
            "        if (judged) ++spec_windows;\n"
            "        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);\n"
            "        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable\n"
            "            err = \"verify: the head sampling failed\";\n"
            "            return false;\n"
            "        }\n"
            "    }\n"
            "    return true;\n"
            "}\n"
            "bool Verifier::pl_finish() {\n"
            "    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {\n"
            "        ensure_full_logits(T, false);   // run()'s host-side sampling, Philox(seed, pos0 + t)\n"
            "        SamplerParams sp = sampling_;\n"
            "        sp.counter = (uint64_t) last_pos0_;\n"
            "        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);\n"
            "        if (cudaStreamSynchronize(cs_) != cudaSuccess) {\n"
            "            err = \"verify: the head sampling failed\";\n"
            "            return false;\n"
            "        }\n"
            "    }\n"
            "    return true;\n"
            "}\n"
        ),
        "terminal/serve/server.py": (
            "import os\nfrom pathlib import Path\n"
            "from serve import logit_bias as bias_api  # noqa: E402\n"
            "class StrataEngine:\n"
            "    def _update_info(self, fields):\n"
            "        self.info.update(fields)\n"
            "    def restart(self, info):\n"
            "        self.info = {**info, **self.info}\n"
            "    @staticmethod\n"
            "    def projection_key(s): return ''\n"
            "    def _k(self, keys, sampling):\n"
            "        return keys + StrataEngine.projection_key(sampling) + bias_api.engine_key(sampling.get(\"logit_bias\"))\n"
            "class Service:\n"
            "    def prepare(self, req, messages, tools, kwargs):\n"
            "        fetched = self._note_unreadable_tool_images(messages, cancel)\n"
            "        return req\n"
            "    def run(self, ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred):\n"
            "        if inkling_images:\n"
            "            sampling = {**(sampling or {}), \"strata_inkling_images\": list(inkling_images)}\n"
            "        if True:\n"
            "            yield from self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred)\n"
            "class H:\n"
            "        def end_headers(self):\n"
            "            # HTTP/1.0 without keep-alive:\n"
            "            pass\n"
            "        def d(self, req, messages, tools, max_new, thinking, ids):\n"
            "            _debug_req(\"openai\", req, messages, tools, max_new, thinking, len(ids))\n"
            "            _debug_req(\"responses\", req, messages, tools, max_new, thinking, len(ids))\n"
            "            _debug_req(\"anthropic\", req, messages, tools, max_new, thinking, len(ids))\n"
        ),
    }

    if mode == "0.1.75.1":
        ver_block = (
            "                if (!ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err) || drive.d.failed) {\n"
            "                    return 1;\n"
            "                }\n"
        )
    elif mode == "0.1.77":
        ver_block = (
            "                bool run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
            "                while (!run_ok && !drive.d.failed && req_df2 && T > 1 && !first_window && !merged && !gated_proposal &&\n"
            "                       err.find(\"out of memory\") != std::string::npos) {\n"
            "                    --T;\n"
            "                    run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
            "                }\n"
            "                if (!run_ok || drive.d.failed) {\n"
            "                    return 1;\n"
            "                }\n"
        )
    elif mode == "0.1.77_missing_retry":
        ver_block = (
            "                bool run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
            "                if (!run_ok || drive.d.failed) return 1;\n"
        )
    elif mode == "0.1.77_bad_order":
        ver_block = (
            "                    run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
            "                bool run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
        )
    elif mode == "0.1.77_extra_decode_call":
        ver_block = (
            "                bool run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
            "                while (!run_ok && !drive.d.failed && req_df2 && T > 1) {\n"
            "                    --T;\n"
            "                    run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
            "                }\n"
            "                if (fallback_flag) run_ok = ver.run(1, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
        )
    elif mode == "0.1.75.1_extra_decode_call":
        ver_block = (
            "                if (!ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err) || drive.d.failed) { return 1; }\n"
            "                if (fallback_flag) ver.run(1, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
        )
    elif mode == "both":
        ver_block = (
            "                if (!ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err) || drive.d.failed) {}\n"
            "                bool run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
            "                    run_ok = ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);\n"
        )
    else:
        ver_block = "                // unknown ver.run layout\n"

    files["engine/src/program/generate.cpp"] = (
        "int main() {\n"
        "            std::printf(\"INFO logit_bias=1 context=%lld\\n\", 0LL);\n"
        "            // Prefill ver.run outside decode slice must be allowed:\n"
        "            bool wok = ver.run(t, wtok.data(), 0, win_pool_fn, win_pool_user, wout.data(), werr);\n"
        "            bool req_bias_present = false;\n"
        "                    else if (key == \"pen_from\") req_pen_from = std::atoll(tok.c_str() + eq + 1);\n"
        "            std::string emb_path;\n"
        "            if (geni && endp != nullptr) {}\n"
        "            const int64_t n = (int64_t) ids.size();\n"
        "                            if (!v.pl_finish(outp.data(), err)) return die(err);\n"
        "                    if (!V1(A).pl_commit_async(a + 1, err)) return die(err);\n"
        + ver_block
        + "                if (!ver.commit(a + 1, err)) { return 1; }\n"
        "            if (yielded_at >= 0) std::printf(\"YIELDED %d %lld\\n\", yielded_slot, (long long) yielded_at);\n"
        "}\n"
    )
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def _make_strata_0181_tree(root: Path) -> Path:
    _make_synthetic_strata_tree(root, mode="0.1.77")
    verify = root / "engine/src/core/verify.cpp"
    pipeline = "        ensure_full_logits(T, false);   // run()'s host-side sampling, Philox(seed, pos0 + t)\n"
    source = verify.read_text().replace("ensure_head_logits(T);", "ensure_head_logits(T, false);")
    verify.write_text(source.replace(pipeline, pipeline + "        ensure_head_logits(T, false);\n"))

    generate = root / "engine/src/program/generate.cpp"
    source = generate.read_text().replace(
        "                bool run_ok = ver.run(",
        "            const bool srv_mtp_tree = serve_ubtree_ready && use_mtp;\n"
        "            const bool srv_ubtree_req = serve_ubtree_ready && (req_df2 || srv_mtp_tree);\n"
        "                bool run_ok = srv_round_tree\n"
        "                    ? ver.run_tree16(T, srv_tree16, p, decode_pool_fn, win_pool_user, outv.data(), err)\n"
        "                    : ver.run(",
    )
    generate.write_text(source.replace(
        "if (!ver.commit(a + 1, err)) {",
        "if (!(srv_round_tree ? ver.commit_tree16(srv_tree_path, a + 1, err) : ver.commit(a + 1, err))) {",
    ))
    return generate


def test_patch_strata_0181_linear_policy_and_tree_commit(tmp_path: Path):
    _make_strata_0181_tree(tmp_path)
    patched = patch_strata_01751(tmp_path)
    gen = patched["engine/src/program/generate.cpp"]
    for flag in ("srv_mtp_tree", "srv_ubtree_req"):
        assert f"const bool {flag} = !q4lp_active_policy && serve_ubtree_ready && " in gen
    assert "? ver.run_tree16(T, srv_tree16, p, decode_pool_fn, win_pool_user, outv.data(), err)\n                    : q4lp_run_ver();" in gen
    assert "--T;\n                    run_ok = q4lp_run_ver();" in gen
    assert "qwen4::strata_bridge::WindowScope q4lp_scope(&q4lp_w);" in gen
    assert gen.rindex("commit_barrier(") < gen.index("ver.commit_tree16(")
    verify = patched["engine/src/core/verify.cpp"]
    assert verify.count("ensure_head_logits(T, false);") == 3
    assert "ensure_head_logits(T);" not in verify


@pytest.mark.parametrize(("before", "after", "error"), [
    ("while (!run_ok", "ver.run_tree16(); while (!run_ok", "unexpected run_tree16"),
    ("serve_ubtree_ready && use_mtp", "serve_ubtree_ready || use_mtp", "tree gates"),
    ("serve_ubtree_ready && (req_df2", "another_flag && (req_df2", "tree gates"),
    ("run_ok = ver.run(", "run_ok = other.run(", "OOM retry"),
])
def test_patch_strata_0181_rejects_unrecognized_decode(tmp_path: Path, before, after, error):
    generate = _make_strata_0181_tree(tmp_path)
    generate.write_text(generate.read_text().replace(before, after))
    with pytest.raises(ValueError, match=error):
        patch_strata_01751(tmp_path)


@pytest.mark.parametrize("collect_history", [False, True])
def test_patch_strata_intermediate_server(tmp_path: Path, collect_history: bool):
    # 0.1.84 added retained images. 0.1.89 then collected history before OpenCC arrived.
    _make_strata_0181_tree(tmp_path)
    path = "terminal/serve/server.py"
    server = tmp_path / path
    source = server.read_text().replace("images(messages, cancel)", "images(messages, cancel, retained)")
    if collect_history:
        call = "self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred)"
        source = source.replace(f"yield from {call}", f"for item in {call}:\n                yield item")
    server.write_text(source)
    patched = patch_strata_01751(tmp_path)[path]
    assert patched == patch_strata_01751(tmp_path, server_only_text=source)[path]
    assert "images(messages, cancel, retained)" in patched
    assert "feed_typed_visible" in patched
    assert ("for item in _q4lp_visible(events):" in patched) == collect_history
    assert "_run_opencc" not in patched


def _make_strata_0193_tree(root: Path) -> Path:
    generate = _make_strata_0181_tree(root)
    src = generate.read_text().replace("srv_ubtree_req = ", "srv_ubtree_req = !batch_direct_slot && ")
    begin = src.index("                bool run_ok")
    end = src.index("            if (yielded_at", begin)
    generate.write_text(src[:begin] + """                bool run_ok = false;
                const bool indexed = linear_on ? gen_plan.kernel == exec::Kernel::slot_rows : batch_direct_slot;
                auto verify_direct = [&] { return ver.run_slot_rows(); };
                if (indexed) {
                    run_ok = verify_direct();
                } else {
                    run_ok = srv_round_tree ? ver.run_tree16(T, srv_tree16, p, decode_pool_fn, win_pool_user, outv.data(), err)
                                            : ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);
                }
                // Retry ver.run() with a smaller window.
                if (!run_ok) {
                    run_ok = linear_on && indexed ? verify_direct()
                                                  : ver.run(T, window.data(), p, decode_pool_fn, win_pool_user, outv.data(), err);
                }
                bool commit_ok = false;
                if (batch_direct_slot) {
                    commit_ok = ver.commit_slot_prefixes(d_keep.data(), err);
                } else {
                    commit_ok = srv_round_tree ? ver.commit_tree16(srv_tree_path, a + 1, err) : ver.commit(a + 1, err);
                }
""" + src[end:])
    sampler = root / "engine/src/kernels/cuda/sampler.cu"
    sampler.write_text(sampler.read_text().replace(
        "if (p.greedy || p.temperature <= 0.0f) {",
        "if (p.greedy || sampler_temperature_greedy(p.temperature)) {   // (a NaN or tiny temperature too: kSamplerMinTemperature)",
    ))
    server = root / "terminal/serve/server.py"
    server.write_text(server.read_text().replace("images(messages, cancel)", "images(messages, cancel, retained)").replace(
        "            yield from self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred)",
        "            for item in self._run_opencc(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred,\n"
        '                                         **({"raw": True} if raw else {})):\n'
        "                yield item",
    ))
    return generate


def test_patch_strata_0193_policy_paths(tmp_path: Path):
    _make_strata_0193_tree(tmp_path)
    patched = patch_strata_01751(tmp_path)
    gen = patched["engine/src/program/generate.cpp"]
    assert "srv_ubtree_req = !q4lp_active_policy && !batch_direct_slot" in gen
    assert "srv_mtp_tree = !q4lp_active_policy &&" in gen
    assert gen.index("q4lp_active_policy && (indexed") < gen.index("ver.run_slot_rows(")
    assert gen.count(": q4lp_run_ver();") == 2
    assert gen.rindex("commit_barrier(") < gen.index("ver.commit_slot_prefixes(")
    assert "!head_sampling_ || tmask_on || measure" in patched["engine/src/core/verify.cpp"]
    server = (tmp_path / "terminal/serve/server.py").read_text()
    assert patch_strata_01751(tmp_path, server_only_text=server)["terminal/serve/server.py"] == patched["terminal/serve/server.py"]
    assert "events = self._run_opencc(" in patched["terminal/serve/server.py"]
    assert "for item in _q4lp_visible(events):" in patched["terminal/serve/server.py"]


@pytest.mark.parametrize("method", ["run", "run_slot_rows", "run_tree16", "commit_slot_prefixes", "commit_tree16"])
def test_patch_strata_0193_unknown_verifier(tmp_path: Path, method):
    generate = _make_strata_0193_tree(tmp_path)
    generate.write_text(generate.read_text().replace("if (indexed)", f"ver.{method}(); if (indexed)"))
    with pytest.raises(ValueError, match="unexpected"):
        patch_strata_01751(tmp_path)


def test_patch_strata_0177_dflash2_and_oom_retry_window_scope(tmp_path: Path):
    """Verify Strata 0.1.77 patches BOTH initial ver.run and DFlash2 OOM retry loop with WindowScope and enables use_df2."""
    _make_synthetic_strata_tree(tmp_path, mode="0.1.77")
    patched = patch_strata_01751(tmp_path)
    gen = patched["engine/src/program/generate.cpp"]

    assert "run_tree16" not in gen and "commit_tree16" not in gen
    assert "ensure_head_logits(T, false);" not in patched["engine/src/core/verify.cpp"]

    # DFlash2 (use_df2) is now permitted while o.batch and coupled-mtp stay blocked.
    assert "|| use_df2" not in gen
    assert "o.batch ||" in gen
    assert "(use_mtp && mtp.coupled())" in gen

    # Both initial call and OOM narrow-window retry invoke q4lp_run_ver() (wrapped in WindowScope).
    assert "auto q4lp_run_ver = [&]() -> bool {" in gen
    assert "bool run_ok = q4lp_run_ver();" in gen
    assert "                    run_ok = q4lp_run_ver();" in gen
    # Prefill ver.run outside decode slice stays intact (+1), and inside decode slice only the 2 calls inside q4lp_run_ver remain.
    pl = gen.index("if (!V1(A).pl_commit_async(a + 1, err)) return die(err);")
    yd = gen.index('if (yielded_at >= 0) std::printf("YIELDED %d %lld\\n", yielded_slot, (long long) yielded_at);')
    assert gen[pl:yd].count("ver.run(") == 2
    assert gen.count("ver.run(") == 3
    # Serial commit_barrier rejection joins adapt_thr before returning to avoid std::terminate().
    assert "if (adapt_thr.joinable()) adapt_thr.join();\n                        std::printf(\"ERR q4lp: commit barrier rejected token before ver.commit\\n\");" in gen


def test_patch_strata_01751_legacy_compat(tmp_path: Path):
    """Verify legacy Strata 0.1.75.1 / 0.1.76 anchor remains supported without regression."""
    _make_synthetic_strata_tree(tmp_path, mode="0.1.75.1")
    patched = patch_strata_01751(tmp_path)
    gen = patched["engine/src/program/generate.cpp"]
    assert "|| use_df2" not in gen
    assert "const bool q4lp_run_ok = [&] {" in gen
    assert "if (!q4lp_run_ok || drive.d.failed) {" in gen
    pl = gen.index("if (!V1(A).pl_commit_async(a + 1, err)) return die(err);")
    yd = gen.index('if (yielded_at >= 0) std::printf("YIELDED %d %lld\\n", yielded_slot, (long long) yielded_at);')
    assert gen[pl:yd].count("ver.run(") == 2
    assert gen.count("ver.run(") == 3


@pytest.mark.parametrize(
    "bad_mode",
    [
        "0.1.77_missing_retry",
        "0.1.77_bad_order",
        "0.1.77_extra_decode_call",
        "0.1.75.1_extra_decode_call",
        "both",
        "unknown",
    ],
)
def test_patch_strata_fail_closed_on_mismatched_ver_run_anchors(tmp_path: Path, bad_mode: str):
    """Fail closed if Strata 0.1.77 OOM retry anchor is missing/reordered or anchors are ambiguous."""
    _make_synthetic_strata_tree(tmp_path, mode=bad_mode)
    with pytest.raises(ValueError, match="ver.run"):
        patch_strata_01751(tmp_path)
