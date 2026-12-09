"""Regression tests for v0.2.1 Script Lattice (Invariant U), DSH/agent-harness routing, and privacy-safe telemetry."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from qwen4_lang_policy import append_routing_telemetry, patch_strata_01751, resolve_language_plan


def test_korean_directive_variants_under_heavy_english_harness_wrapper():
    wrapper = (
        "<system-reminder>You are running inside an automated coding harness. "
        "Follow all workspace tool rules, inspect files carefully, and report exact paths and exit codes. "
        + ("The workspace contains Python, TypeScript, CMake, and CUDA files. " * 40)
        + "</system-reminder>\n"
    )
    for phrase in (
        "한글만 출력하라",
        "한글로만 써줘",
        "한국어만 출력해",
        "한국어로만 대답해줘",
        "우리말만 사용해",
        "Please use Korean.",
        "Korean only please.",
    ):
        plan = resolve_language_plan(
            {},
            [{"role": "user", "content": wrapper + phrase}],
            operator_enabled=True,
            engine_certified=True,
            tools_present=True,
        )
        assert plan.profile == "ko", f"failed for {phrase!r}: got {plan}"
        assert plan.wrapper_stripped is True


def test_short_korean_prose_not_drowned_by_long_english_logs_or_harness():
    msg = (
        "<t3_code_instructions>Prefer making reasonable assumptions and carrying out the user's request. "
        + ("Ordinary coding tasks need no extra tools and should preserve git history. " * 30)
        + "</t3_code_instructions>\n"
        "Here is the error trace from the build server:\n"
        "ERROR: undefined reference to symbol foo in module bar while linking target strata.\n"
        "이 에러 원인이 뭔지 확인해줘"
    )
    plan = resolve_language_plan(
        {}, [{"role": "user", "content": msg}],
        operator_enabled=True, engine_certified=True, tools_present=True,
    )
    assert plan.profile == "ko"


def test_multiturn_korean_agent_session_survives_many_english_tool_followups():
    messages = [
        {"role": "system", "content": "You are a coding assistant. Always write commit messages in English."},
        {"role": "user", "content": "현재 서빙 중인 서버 설정을 점검해줘."},
        {"role": "assistant", "content": "설정을 확인하겠습니다."},
        {"role": "user", "content": "<system-reminder>Exit code 0.</system-reminder>\nCheck the next file."},
        {"role": "assistant", "content": "다음 파일을 확인했습니다."},
        {"role": "user", "content": "Run the health check on port 18086."},
        {"role": "assistant", "content": "헬스체크 통과했습니다."},
        {"role": "user", "content": "Continue summarizing the output from the command above."},
    ]
    plan = resolve_language_plan(
        {}, messages, operator_enabled=True, engine_certified=True, tools_present=True,
    )
    assert plan.profile == "ko"
    assert plan.reason == "prior-user-hangul"


def test_system_prompt_english_rule_never_hijacks_korean_or_tool_requests():
    # System prompt containing "write commit messages in English" MUST NOT select en!
    p_ko = resolve_language_plan(
        {},
        [
            {"role": "system", "content": "Always write commit messages in English and use conventional commits."},
            {"role": "user", "content": "최근 커밋 로그 요약해줘"},
        ],
        operator_enabled=True, engine_certified=True, tools_present=True,
    )
    assert p_ko.profile == "ko"

    # System prompt alone with pure Latin tool turn + unset default_profile -> abstain (never infer en!)
    p_abstain = resolve_language_plan(
        {},
        [
            {"role": "system", "content": "No honorifics. Dry. answer is to use Korean."},
            {"role": "user", "content": "Check git status and summarize the diff from the build."},
        ],
        operator_enabled=True, engine_certified=True, tools_present=True,
    )
    assert p_abstain.profile is None
    assert p_abstain.header_value == "off/abstain"

    # With operator opt-in STRATA_DEFAULT_PROFILE=ko-open -> ko with use_mthr=False (zero English distortion!)
    p_open = resolve_language_plan(
        {},
        [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Check git status and summarize the diff from the build."},
        ],
        operator_enabled=True, engine_certified=True, tools_present=True, default_profile="ko-open",
    )
    assert p_open.profile == "ko"
    assert p_open.use_mthr is False
    assert p_open.directive is None
    assert p_open.header_value == "strict;profile=ko;tier=open"


def test_attributive_mentions_do_not_trigger_foreign_directives():
    for text in (
        "일본어로 작성된 에러 로그가 왜 나오는지 원인 분석해줘",
        "중국어로 출력되는 버그 고쳐줘",
        "영어로 쓰인 README를 요약해줘",
    ):
        plan = resolve_language_plan(
            {}, [{"role": "user", "content": text}],
            operator_enabled=True, engine_certified=True, tools_present=True,
        )
        assert plan.profile == "ko", f"mention hijacked {text!r}: got {plan}"


def test_unknown_multiline_wrapper_tags_stripped_without_drowning_short_prompts():
    p_ko = resolve_language_plan(
        {},
        [{"role": "user", "content": "<ide_selection>\n" + ("const value = compute(input);\n" * 60) + "</ide_selection>\n고쳐줘"}],
        operator_enabled=True, engine_certified=True, tools_present=True,
    )
    assert p_ko.profile == "ko"
    assert p_ko.wrapper_stripped is True

    p_ru = resolve_language_plan(
        {},
        [{"role": "user", "content": "<ide_selection>\n" + ("const value = compute(input);\n" * 60) + "</ide_selection>\nИсправь"}],
        operator_enabled=True, engine_certified=True, tools_present=True,
    )
    assert p_ru.profile in ("ru", "uk", "sr-Cyrl")
    assert p_ru.wrapper_stripped is True


def test_anthropic_tool_result_content_list_preserves_session_language():
    messages = [
        {"role": "user", "content": "이 파이썬 스크립트 에러 고쳐줘."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "Traceback (most recent call last)..."}]},
    ]
    plan = resolve_language_plan(
        {}, messages, operator_enabled=True, engine_certified=True, tools_present=True,
    )
    assert plan.profile == "ko"
    assert plan.reason == "prior-user-hangul"


def test_short_han_only_query_picks_ja_superset_never_banning_kana():
    p_short = resolve_language_plan(
        {}, [{"role": "user", "content": "修正方法"}],
        operator_enabled=True, engine_certified=True,
    )
    assert p_short.profile == "ja"
    assert p_short.reason == "inferred-user-han-superset"


def test_incompatible_non_latin_human_scripts_abstain_never_banning_human_script():
    messages = [
        {"role": "user", "content": "이 일본어 문장을 번역하지 말고 비교해줘."},
        {"role": "assistant", "content": "네."},
        {"role": "user", "content": "これは日本語のテスト文章です。"},
    ]
    plan = resolve_language_plan(
        {}, messages, operator_enabled=True, engine_certified=True,
    )
    assert plan.profile is None
    assert plan.header_value == "off/multilingual"
    assert set(plan.scripts_seen) == {"hang", "kana"}


def test_pure_english_plain_chat_routes_en_but_tools_abstain_by_default():
    messages = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "Explain why GPU L2 cache locality matters for LLM decoding."},
    ]
    plain = resolve_language_plan({}, messages, operator_enabled=True, engine_certified=True, tools_present=False)
    assert plain.profile == "en"

    with_tools = resolve_language_plan({}, messages, operator_enabled=True, engine_certified=True, tools_present=True)
    assert with_tools.profile is None
    assert with_tools.header_value == "off/abstain"


def test_explicit_english_directive_overrides_korean_prose_and_carries_over():
    p1 = resolve_language_plan(
        {}, [{"role": "user", "content": "아래 한국어 내용을 요약해서 answer in English."}],
        operator_enabled=True, engine_certified=True, tools_present=True,
    )
    assert p1.profile == "en"
    assert p1.reason == "explicit-directive"

    # Follow-up pure Latin turn keeps prior explicit directive
    p2 = resolve_language_plan(
        {},
        [
            {"role": "user", "content": "Please reply in Korean."},
            {"role": "assistant", "content": "네."},
            {"role": "user", "content": "Check the next log file."},
        ],
        operator_enabled=True, engine_certified=True, tools_present=True,
    )
    assert p2.profile == "ko"
    assert p2.reason == "prior-user-directive"

    # Returning to Hangul in a later turn overrides stale prior English directive (Invariant U!)
    p3 = resolve_language_plan(
        {},
        [
            {"role": "user", "content": "answer in English."},
            {"role": "assistant", "content": "Sure."},
            {"role": "user", "content": "아 그냥 서버 상태 확인해줘"},
        ],
        operator_enabled=True, engine_certified=True, tools_present=True,
    )
    assert p3.profile == "ko"
    assert p3.reason == "inferred-user-hangul"


def test_latest_directive_and_negated_directive():
    p1 = resolve_language_plan(
        {},
        [{"role": "user", "content": "reply in Korean. reply in English. reply in Korean."}],
        operator_enabled=True,
        engine_certified=True,
    )
    assert p1.profile == "ko"

    p2 = resolve_language_plan(
        {},
        [{"role": "user", "content": "영어로 답하지 말고 설명해줘."}],
        operator_enabled=True,
        engine_certified=True,
    )
    assert p2.profile == "ko"


def test_telemetry_jsonl_is_privacy_safe_and_analyzer_parses_it(tmp_path: Path):
    secret_prompt = "TOP_SECRET_USER_PROMPT_987654321 한글로 요약해줘"
    plan = resolve_language_plan(
        {}, [{"role": "user", "content": secret_prompt}],
        operator_enabled=True, engine_certified=True, tools_present=True,
    )
    tel_file = tmp_path / "routing-telemetry.jsonl"
    append_routing_telemetry(plan, tools_present=True, n_tools=4, n_messages=2, log_path=str(tel_file))

    raw = tel_file.read_text(encoding="utf-8")
    assert "TOP_SECRET_USER_PROMPT_987654321" not in raw
    assert "한글로" not in raw
    rec = json.loads(raw.strip())
    assert rec["profile"] == "ko"
    assert rec["tools"] is True
    assert rec["n_tools"] == 4
    assert rec["use_mthr"] is True

    script = Path(__file__).resolve().parents[1] / "benchmarks" / "analyze_telemetry.py"
    eng_log = tmp_path / "engine-mainstream.log"
    eng_log.write_text(
        "strata serve: q4lp profile=ko rows=2239 fast_greedy=0 gpu_masked=2239 forbid_top1_blocked=2 mthr_triggered=1 extra_allow=4 mthr=2.00 margin=0.50\n"
        "strata serve: q4lp profile=ko rows=2239 fast_greedy=0 gpu_masked=2239 forbid_top1_blocked=0 mthr_triggered=0 extra_allow=4 mthr=2.00 margin=0.50\n"
        "strata serve: q4lp profile=ko rows=500 fast_greedy=500 gpu_masked=0 forbid_top1_blocked=0 mthr_triggered=0 extra_allow=4 mthr=2.00 margin=0.50\n",
        encoding="utf-8",
    )
    out = subprocess.check_output(
        [sys.executable, str(script), "--telemetry", str(tel_file), "--engine-log", str(eng_log), "--json"],
        text=True,
    )
    summary = json.loads(out)
    assert summary["routing"]["total"] == 1
    assert summary["routing"]["inferred_en_under_tools"] == 0
    assert summary["routing"]["by_profile"] == {"ko": 1}
    assert summary["engine"]["total_gpu_requests"] == 2
    assert summary["engine"]["duplicate_rows_skipped"] == 1
    assert summary["engine"]["by_profile"]["ko"]["rows"] == 2739
    assert summary["engine"]["by_profile"]["ko"]["forbid_top1_blocked"] == 2


def test_server_patch_preserves_kv_prefix_cache_in_auto_mode():
    # Minimal fake server.py containing the exact patch anchors
    fake_server = (
        'from serve import logit_bias as bias_api  # noqa: E402\n'
        'class E:\n'
        '    def k(self, keys, sampling):\n'
        '        return keys + StrataEngine.projection_key(sampling) + bias_api.engine_key(sampling.get("logit_bias"))\n'
        'class S:\n'
        '    def prepare(self, req, messages, tools, kwargs):\n'
        '        # Cached tool images are references in browser history, never arbitrary file paths or huge base64 strings.\n'
        '        return messages\n'
        '    def run(self, ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred):\n'
        '        if True:\n'
        '            yield from self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred)\n'
        'class H:\n'
        '    def wrap(self):\n'
        '        def end_headers(self):\n'
        '            # HTTP/1.0 without keep-alive:\n'
        '            pass\n'
        '    def d(self, req, messages, tools, max_new, thinking, ids):\n'
        '        if True:\n'
        '            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))\n'
        '            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))\n'
        '            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))\n'
    )
    patched = patch_strata_01751(Path("."), server_only_text=fake_server)["terminal/serve/server.py"]
    assert "append_routing_telemetry(" in patched
    assert "STRATA_DEFAULT_PROFILE" in patched
    assert "STRATA_Q4LP_INJECT_DIRECTIVE" in patched
    assert "_qplan.use_mthr" in patched
    assert 'not sampling.get("strata_img_keys") and not sampling.get("strata_hy4_images")' in patched


def test_multimodal_prior_turn_or_harness_context_abstains_for_geni():
    # Case A: DSH-style harness appends a text-only user context message after the image turn.
    msgs_harness = [
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                {"type": "input_text", "text": "이 이미지의 색상을 한국어로 알려줘."},
            ],
        },
        {"role": "user", "content": "Current working directory: /workspace/app"},
    ]
    plan_a = resolve_language_plan(
        {}, msgs_harness, operator_enabled=True, engine_certified=True,
        tools_present=True, default_profile="ko-open",
    )
    assert plan_a.profile is None
    assert plan_a.reason == "non-text-input"
    assert plan_a.header_value == "off/non-text"

    # Case B: Follow-up text turn in a conversation whose earlier turn carried an image.
    msgs_followup = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "이 스크린샷 확인해줘"},
            ],
        },
        {"role": "assistant", "content": "확인했습니다."},
        {"role": "user", "content": "버튼 색깔만 다시 정리해줘"},
    ]
    plan_b = resolve_language_plan(
        {}, msgs_followup, operator_enabled=True, engine_certified=True,
        tools_present=True, default_profile="ko-open",
    )
    assert plan_b.profile is None
    assert plan_b.reason == "non-text-input"
    assert plan_b.header_value == "off/non-text"

    # Case C: strict/sealed mode must still fail-closed when any turn carries media.
    try:
        resolve_language_plan(
            {"language_policy": {"mode": "strict", "target": "ko"}},
            msgs_harness,
            operator_enabled=True,
            engine_certified=True,
        )
        raise AssertionError("expected ValueError for strict mode with prior media")
    except ValueError as exc:
        assert "non-text" in str(exc)


def test_allow_structured_opt_in_and_fail_closed_contract():
    msgs = [{"role": "user", "content": "다음 문단을 JSON 형식으로 한국어 번역해줘."}]
    # Default auto with json_object still abstains cleanly (zero surprise for arbitrary JSON clients)
    p_auto = resolve_language_plan(
        {"response_format": {"type": "json_object"}},
        msgs,
        operator_enabled=True,
        engine_certified=True,
    )
    assert p_auto.profile is None
    assert p_auto.header_value == "off/structured-output"

    # Strict without allow_structured still raises ValueError (existing contract unchanged)
    try:
        resolve_language_plan(
            {"response_format": {"type": "json_object"}, "language_policy": {"mode": "strict", "target": "ko"}},
            msgs,
            operator_enabled=True,
            engine_certified=True,
        )
        raise AssertionError("expected ValueError without allow_structured")
    except ValueError as exc:
        assert "structured-output" in str(exc)

    # Explicit strict + target=ko + allow_structured=True activates ko (allows Hang+Latn+ASCII JSON syntax, blocks Han/Kana/Cyrl)
    p_ok = resolve_language_plan(
        {
            "response_format": {"type": "json_object"},
            "language_policy": {"mode": "strict", "target": "ko", "allow_structured": True},
        },
        msgs,
        operator_enabled=True,
        engine_certified=True,
    )
    assert p_ok.profile == "ko"
    assert p_ok.header_value == "strict;profile=ko"

    # ru-strict-script forbids ASCII Latin JSON keys -> must stay rejected even with allow_structured=True
    try:
        resolve_language_plan(
            {
                "response_format": {"type": "json_object"},
                "language_policy": {"mode": "strict", "target": "ru-strict-script", "allow_structured": True},
            },
            msgs,
            operator_enabled=True,
            engine_certified=True,
        )
        raise AssertionError("expected ValueError for ru-strict-script with allow_structured")
    except ValueError as exc:
        assert "structured-output" in str(exc)


def test_stale_old_han_turn_does_not_permanently_disable_korean_session():
    messages = [
        {"role": "user", "content": "累计事项"},
        {"role": "assistant", "content": "확인했습니다."},
        {"role": "user", "content": "이제부터 한국어로 로그 분석해줘."},
        {"role": "assistant", "content": "분석했습니다."},
        {"role": "user", "content": "다음 파일도 한국어로 점검해줘."},
    ]
    plan = resolve_language_plan(
        {}, messages, operator_enabled=True, engine_certified=True, tools_present=True,
    )
    assert plan.profile == "ko"
    assert plan.reason == "inferred-user-hangul"
