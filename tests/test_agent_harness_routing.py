"""Regression tests for v0.2.1 Script Lattice (Invariant U), DSH/agent-harness routing, and privacy-safe telemetry."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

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
        '    def _update_info(self, fields):\n'
        '        self.info.update(fields)\n'
        '    def restart(self, info):\n'
        '        self.info = {**info, **self.info}\n'
        '    def k(self, keys, sampling):\n'
        '        return keys + StrataEngine.projection_key(sampling) + bias_api.engine_key(sampling.get("logit_bias"))\n'
        'class S:\n'
        '    def prepare(self, req, messages, tools, kwargs):\n'
        '        fetched = self._note_unreadable_tool_images(messages, cancel)\n'
        '        return messages\n'
        '    def run(self, ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred):\n'
        '        if inkling_images:\n'
        '            sampling = {**(sampling or {}), "strata_inkling_images": list(inkling_images)}\n'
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
    assert 'not sampling.get("strata_hy4_images") and not sampling.get("strata_inkling_images")' in patched
    assert 'not sampling.get("strata_img_keys")' not in patched
    assert 'fields["q4lp_geni"] = 0' in patched
    assert 'info.pop("q4lp_geni", None)' in patched
    assert "image_input_certified=_img_ok" in patched
    assert "uncertified multimodal image path cannot run with active lang_profile" in patched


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

    # Case C: strict/sealed mode must still fail-closed when any turn carries media on uncertified engine.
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


def test_certified_geni_image_mixed_text_followup_tool_image_and_non_image_fail_closed(tmp_path: Path):
    # 1. Mixed text + image turn (exact session 3308de66 pos=1517 pattern) preserves Korean text -> strict ko + MTHR
    msgs = [
        {"role": "user", "content": "아이돌 매니저 한글패치 점검 진행해줘."},
        {"role": "assistant", "content": "진행할게."},
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                {"type": "input_text", "text": "텍스트는 여전히 작업이 미비함."},
            ],
        },
    ]
    p_cur = resolve_language_plan(
        {}, msgs, operator_enabled=True, engine_certified=True, image_input_certified=True,
        tools_present=True, default_profile="ko-open",
    )
    assert p_cur.mode == "strict" and p_cur.profile == "ko" and p_cur.use_mthr is True
    assert p_cur.img_cur is True and p_cur.img_hist is False

    # 2. 35 follow-up Korean text turns after historical image stay strict/ko (zero off/non-text drift!)
    for i in range(35):
        msgs.append({"role": "assistant", "content": f"확인 {i}번 처리했어."})
        msgs.append({"role": "user", "content": f"다음 {i}번 작업 이어서 진행해줘."})
        pf = resolve_language_plan(
            {}, msgs, operator_enabled=True, engine_certified=True, image_input_certified=True,
            tools_present=True, default_profile="ko-open",
        )
        assert pf.mode == "strict" and pf.profile == "ko" and pf.use_mthr is True
        assert pf.img_cur is False and pf.img_hist is True

    # 3. Image-only turn after Korean history falls back to prior-user-hangul -> strict/ko
    msgs_img_only = [
        {"role": "user", "content": "이 화면 봐줘"},
        {"role": "assistant", "content": "올려줘."},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}}]},
    ]
    p_only = resolve_language_plan(
        {}, msgs_img_only, operator_enabled=True, engine_certified=True, image_input_certified=True,
        tools_present=True, default_profile="ko-open",
    )
    assert p_only.mode == "strict" and p_only.profile == "ko" and p_only.reason == "prior-user-hangul"
    assert p_only.img_cur is True and p_only.img_hist is False

    # 4. Tool-role screenshot image stays protected on certified GENI
    msgs_tool_img = [
        {"role": "user", "content": "브라우저 스크린샷 찍어서 확인해줘"},
        {"role": "tool", "content": [{"type": "image", "source": "/tmp/shot.png"}]},
        {"role": "user", "content": "상태 요약해줘"},
    ]
    p_tool = resolve_language_plan(
        {}, msgs_tool_img, operator_enabled=True, engine_certified=True, image_input_certified=True,
        tools_present=True, default_profile="ko-open",
    )
    assert p_tool.mode == "strict" and p_tool.profile == "ko" and p_tool.img_cur is False and p_tool.img_hist is True

    # 5. Non-image media (audio/video/file/input_file), unknown part types, and non-dict items in ANY turn or nested tool_result STILL fail-closed!
    for bad_msgs in (
        [{"role": "user", "content": [{"type": "input_audio", "data": "AAAA"}, {"type": "text", "text": "한국어로 설명해줘"}]}],
        [{"role": "user", "content": [{"type": "video", "url": "file:///a.mp4"}, {"type": "text", "text": "한국어로 설명해줘"}]}],
        [{"role": "user", "content": [{"type": "file", "file_id": "f1"}, {"type": "text", "text": "한국어로 설명해줘"}]}],
        [{"role": "user", "content": [{"type": "input_file", "file_id": "f2"}, {"type": "text", "text": "한국어로 설명해줘"}]}],
        [{"role": "user", "content": [{"type": "unknown_widget", "payload": 123}, {"type": "text", "text": "한국어로 설명해줘"}]}],
        [{"role": "assistant", "content": [{"type": "unknown_widget"}]}, {"role": "user", "content": "한국어로 설명해줘"}],
        [{"role": "tool", "content": [12]}, {"role": "user", "content": "한국어로 설명해줘"}],
        [{"role": "user", "content": [{"type": "tool_result", "content": [{"type": "input_file", "file_id": "x"}]}]}, {"role": "user", "content": "한국어로 설명해줘"}],
        [{"role": "user", "content": [{"type": "tool_result", "content": {"type": "input_file"}}]}, {"role": "user", "content": "한국어로 설명해줘"}],
        [{"role": "user", "content": [{"type": "function_call_output", "output": [{"type": "input_file"}]}]}, {"role": "user", "content": "한국어로 설명해줘"}],
        [{"role": "user", "content": [{"type": "function_call_output", "output": None}]}, {"role": "user", "content": "한국어로 설명해줘"}],
        [{"role": "user", "content": [{"type": "tool_result", "content": None}]}, {"role": "user", "content": "한국어로 설명해줘"}],
        [{"role": "user", "content": [{"type": "tool_result", "content": [12]}]}, {"role": "user", "content": "한국어로 설명해줘"}],
        [{"role": "user", "content": [{"type": []}]}, {"role": "user", "content": "한국어로 설명해줘"}],
        [{"role": "user", "content": [{"type": "tool_result", "content": [{"type": {}}]}]}, {"role": "user", "content": "한국어로 설명해줘"}],
        [None],
        [None, {"role": "user", "content": "한국어로 설명해줘"}],
    ):
        p_bad = resolve_language_plan(
            {}, bad_msgs, operator_enabled=True, engine_certified=True, image_input_certified=True,
        )
        assert p_bad.profile is None and p_bad.header_value == "off/non-text"
        # mode=off must NEVER crash with TypeError even on unhashable type fields!
        p_off = resolve_language_plan(
            {"language_policy": {"mode": "off"}}, bad_msgs, operator_enabled=True, engine_certified=True, image_input_certified=True,
        )
        assert p_off.mode == "off"
        with pytest.raises(ValueError, match="non-text"):
            resolve_language_plan(
                {"language_policy": {"mode": "strict", "target": "ko"}},
                bad_msgs, operator_enabled=True, engine_certified=True, image_input_certified=True,
            )

    # 6. Early returns (client-off, operator-off, structured-output, logprobs) still preserve img_cur/img_hist telemetry
    for req_early, op_en in (
        ({"language_policy": {"mode": "off"}}, True),
        ({}, False),
        ({"response_format": {"type": "json_object"}}, True),
        ({"logprobs": True}, True),
    ):
        pe = resolve_language_plan(
            req_early, msgs, operator_enabled=op_en, engine_certified=True, image_input_certified=True,
        )
        assert pe.img_cur is False and pe.img_hist is True

    # 7. Telemetry records img_cur & img_hist booleans
    tlog = tmp_path / "telem.jsonl"
    append_routing_telemetry(p_cur, tools_present=True, n_tools=10, n_messages=3, log_path=str(tlog))
    rec = json.loads(tlog.read_text(encoding="utf-8").strip())
    assert rec["img_cur"] is True and rec["img_hist"] is False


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


def test_stage1_explicit_policy_blocks_heuristic_preserve_extraction():
    """Regression for webnovel translator bug: 【보존1】 + JSON/Japanese dialogue quotes must NEVER punch
    holes in strict/allow_structured requests via _PRESERVE_RE."""
    msgs = [
        {"role": "system", "content": "한국어로 번역하라. 【보존1】 표지를 그대로 유지하라."},
        {
            "role": "user",
            "content": (
                '다음 일본어 문단을 JSON으로 번역하라. 【보존1】 표지는 그대로 보존:\n'
                '{"items":[{"id":"1","text":"「商人にとって、戦の気配は死活問題でございます。」"},'
                '{"id":"2","text":"「なんだ」"}]}'
            ),
        },
    ]
    plan = resolve_language_plan(
        {
            "response_format": {"type": "json_object"},
            "language_policy": {"mode": "strict", "target": "ko", "allow_structured": True},
        },
        msgs,
        operator_enabled=True,
        engine_certified=True,
    )
    assert plan.mode == "strict" and plan.profile == "ko"
    assert plan.preserve_literals == ()

    # Explicit preserve=[] in auto mode also suppresses heuristic extraction
    plan_empty = resolve_language_plan(
        {"language_policy": {"mode": "auto", "preserve": []}},
        [{"role": "user", "content": "'東京'은 원문 그대로 보존하고 한국어로 설명해 주세요."}],
        operator_enabled=True,
        engine_certified=True,
    )
    assert plan_empty.preserve_literals == ()

    # Even in implicit auto mode, JSON keys and long Japanese corner-bracket dialogue must not leak into preserve_literals
    plan_auto = resolve_language_plan(
        {},
        [
            {
                "role": "user",
                "content": (
                    '【보존1】 표지를 그대로 유지해서 번역해:\n'
                    '{"items":[{"id":"1","text":"「商人にとって、戦の気配は死活問題でございます。」"}]}'
                ),
            }
        ],
        operator_enabled=True,
        engine_certified=True,
    )
    assert plan_auto.profile == "ko"
    assert plan_auto.preserve_literals == ()


def test_stage1_ko_cjk_fallback_blocks_arabic_and_cyrillic_while_allowing_cjk_i18n():
    """When ko-cjk.q4lp is available, Hangul+Kana/Han coding sessions fall back to ko-cjk (blocking Arabic/Cyrillic)
    instead of turning protection completely off."""
    from qwen4_lang_policy.ucd import reference_allowed_bytes

    messages = [
        {"role": "user", "content": "ja.js의 故郷を最後に殴った 오역을 확인해줘."},
        {"role": "assistant", "content": "확인하겠습니다."},
        {"role": "user", "content": "멈춘 부분부터 이어서 작업을 진행할 것."},
    ]
    # Without ko-cjk table installed, safely abstains
    p_no_tbl = resolve_language_plan({}, messages, operator_enabled=True, engine_certified=True, tools_present=True)
    assert p_no_tbl.profile is None and p_no_tbl.header_value == "off/multilingual"

    # With ko-cjk available, activates ko-cjk (MTHR off)
    p_cjk = resolve_language_plan(
        {}, messages, operator_enabled=True, engine_certified=True, tools_present=True,
        available_profiles=frozenset(("ko", "ko-cjk", "en", "ja")),
    )
    assert p_cjk.profile == "ko-cjk"
    assert p_cjk.reason == "multilingual-ko-cjk"
    assert p_cjk.header_value == "strict;profile=ko-cjk;tier=open"
    assert p_cjk.use_mthr is False

    # Oracle check: ko-cjk allows Hangul + Japanese + Han + Latin, blocks Arabic ('را') and Cyrillic ('привет')
    assert reference_allowed_bytes('ja:727 "故郷を最後に殴った" 수정 완료'.encode("utf-8"), "ko-cjk")
    assert not reference_allowed_bytes("의심스러운 줄 را exact하게".encode("utf-8"), "ko-cjk")
    assert not reference_allowed_bytes("키릴 привет 혼입".encode("utf-8"), "ko-cjk")

    # If Cyrillic is also present in human turns, do not ban Cyrillic via ko-cjk -> abstain
    msgs_cyrl = [
        {"role": "user", "content": "러시아어 привет와 한국어를 비교해줘."},
    ]
    p_cyrl = resolve_language_plan(
        {}, msgs_cyrl, operator_enabled=True, engine_certified=True,
        available_profiles=frozenset(("ko", "ko-cjk", "ru")),
    )
    assert p_cyrl.profile is None and p_cyrl.header_value == "off/multilingual"


def test_mixed_hangul_han_prompt_and_cjk_tool_result_upgrade_to_ko_cjk():
    """Regressions from real KSAT chinese1-28 & Cassini ja.js (A=原史 B=原始) incidents."""
    # 1. Single-turn Korean + substantial unquoted Han (>=4) routes to ko-cjk (never bans Han!)
    msgs_zh = [{
        "role": "user",
        "content": "28. 문장 표현이 옳은 것만을 고른 것은?\na. 他一点儿也没喝水。\nb. 我们再等他一点儿吧。",
    }]
    p_zh = resolve_language_plan(
        {}, msgs_zh, operator_enabled=True, engine_certified=True,
        available_profiles=frozenset(("ko", "ko-cjk")),
    )
    assert p_zh.profile == "ko-cjk" and p_zh.use_mthr is False

    # 2. Tool results NEVER relax/disable Korean visible protection (reasoning CJK is handled via CHAN_THINK):
    for tool_out in ("A=原史\r\nB=原始\r\nC=原源\r\nD=原古\r\n", "原原原原", "ERROR: тест"):
        msgs_tool = [
            {"role": "user", "content": "오류를 설명해줘"},
            {"role": "tool", "content": tool_out},
            {"role": "user", "content": "계속 진행해봐."},
        ]
        p_tool = resolve_language_plan(
            {}, msgs_tool, operator_enabled=True, engine_certified=True,
            tools_present=True, available_profiles=frozenset(("ko", "ko-cjk")),
        )
        assert p_tool.profile == "ko" and p_tool.use_mthr is True

    # 2b. `evaluate_language_drift` normalizes `ko-cjk -> ko`
    from qwen4_lang_policy.serving import evaluate_language_drift
    assert evaluate_language_drift("한국어 문장으로 자연스럽게 설명하는 답변입니다. 충분한 한국어 텍스트입니다.", "ko-cjk").passed
    assert not evaluate_language_drift("This entire response drifted completely into natural English prose instead of Korean.", "ko-cjk").passed

    # 3. Korean + Arabic text abstains rather than banning Arabic
    msgs_arab = [{"role": "user", "content": "아랍어 문장을 해석해줘: هَذَا نَهْرٌ جَمِيلٌ"}]
    p_arab = resolve_language_plan(
        {}, msgs_arab, operator_enabled=True, engine_certified=True,
        available_profiles=frozenset(("ko", "ko-cjk")),
    )
    assert p_arab.profile is None and p_arab.header_value == "off/multilingual"


def test_stage1_visible_stream_guard_typed_holdback_and_no_char_expansion():
    from qwen4_lang_policy.engine import VisibleStreamGuard, VisibleStreamViolation

    # Exact literal '東京' must NOT allow stray '東' alone, and must hold back '東' until '京' arrives
    g = VisibleStreamGuard("ko", allowed_literals=("東京",), literal_max_occurrences=(4,))
    assert g.feed_typed_visible("일본 수도 ") == "일본 수도 "
    assert g.feed_typed_visible("東") == ""  # Held back, NOT prematurely emitted!
    assert g.feed_typed_visible("京입니다.") == "東京입니다."
    assert g.finish_typed_visible() == ""

    # Stray '東' followed by non-'京' raises BEFORE any forbidden char is emitted
    g2 = VisibleStreamGuard("ko", allowed_literals=("東京",), literal_max_occurrences=(4,))
    assert g2.feed_typed_visible("東") == ""
    try:
        g2.feed_typed_visible("방")
        raise AssertionError("expected VisibleStreamViolation for stray '東'")
    except VisibleStreamViolation:
        pass
    assert "東" not in g2.emitted_visible

    # Literal <tool_call> text inside already-typed visible content must NOT bypass visible script checks
    g3 = VisibleStreamGuard("ko", registered_tools=frozenset(("read",)))
    try:
        g3.feed_typed_visible("<tool_call><function=read>汚染</tool_call>")
        raise AssertionError("expected VisibleStreamViolation on typed visible content")
    except VisibleStreamViolation:
        pass


def test_stage2_ch_tool_patch_wires_lang_tool_and_no_mthr_mask():
    fake_server = (
        'from serve import logit_bias as bias_api  # noqa: E402\n'
        'class E:\n'
        '    def _update_info(self, fields):\n'
        '        self.info.update(fields)\n'
        '    def restart(self, info):\n'
        '        self.info = {**info, **self.info}\n'
        '    def k(self, keys, sampling):\n'
        '        return keys + StrataEngine.projection_key(sampling) + bias_api.engine_key(sampling.get("logit_bias"))\n'
        'class S:\n'
        '    def prepare(self, req, messages, tools, kwargs):\n'
        '        fetched = self._note_unreadable_tool_images(messages, cancel)\n'
        '        return messages\n'
        '    def run(self, ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred):\n'
        '        if inkling_images:\n'
        '            sampling = {**(sampling or {}), "strata_inkling_images": list(inkling_images)}\n'
        '        if True:\n'
        '            yield from self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred)\n'
        'class H:\n'
        '        def end_headers(self):\n'
        '            # HTTP/1.0 without keep-alive:\n'
        '            pass\n'
        '        def f(self, req, messages, tools, max_new, thinking, ids):\n'
        '            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))\n'
        '            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))\n'
        '            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))\n'
    )
    patched = patch_strata_01751(Path("."), server_only_text=fake_server)["terminal/serve/server.py"]
    assert "lang_tool=" in patched
    assert "_strata_lang_tool" in patched
    assert "lang_think=" in patched
    assert "_strata_lang_think" in patched
    assert "lang_turn_tok=" in patched
    assert "sealed mode is unsupported on Strata Service.run path" in patched
    assert "_q4lp_available_profiles" in patched
    assert "feed_typed_visible" in patched


def test_translation_directive_and_cautionary_han_and_tool_policy_routing():
    # 1. English translation directive with Windows path + from English to Korean -> explicit ko, MTHR ON!
    p_en_tr = resolve_language_plan(
        {},
        [{"role": "user", "content": r"Translate the file C:\work2\idol mode\ee_work\subbatches\sub_018.txt from English to Korean, then verify and fix it."}],
        operator_enabled=True, engine_certified=True, tools_present=True, default_profile="ko-open",
        available_profiles=frozenset(("ko", "ko-cjk", "en", "ja")),
    )
    assert p_en_tr.mode == "strict" and p_en_tr.profile == "ko" and p_en_tr.reason == "explicit-directive" and p_en_tr.use_mthr is True

    # Same prompt with no default_profile and no tools -> still ko (not en or off/abstain!)
    p_en_tr2 = resolve_language_plan(
        {},
        [{"role": "user", "content": r"Translate the file C:\work2\sub_018.txt from English to Korean and keep tokens."}],
        operator_enabled=True, engine_certified=True, tools_present=False,
    )
    assert p_en_tr2.profile == "ko" and p_en_tr2.reason == "explicit-directive" and p_en_tr2.use_mthr is True

    # 2. Cautionary Han examples inside Korean warning turn do NOT misroute to ko-cjk
    p_caut = resolve_language_plan(
        {},
        [{"role": "user", "content": "한자 누출 주의 东西/然后 같은 파편이 섞이지 않게 확인해줘"}],
        operator_enabled=True, engine_certified=True,
        available_profiles=frozenset(("ko", "ko-cjk")),
    )
    assert p_caut.profile == "ko" and p_caut.use_mthr is True

    # Genuine Chinese classical quote in Korean question STILL upgrades to ko-cjk
    p_real_han = resolve_language_plan(
        {},
        [{"role": "user", "content": "다음 논어 원문 學而時習之不亦說乎 해석해줘"}],
        operator_enabled=True, engine_certified=True,
        available_profiles=frozenset(("ko", "ko-cjk")),
    )
    assert p_real_han.profile == "ko-cjk"

    # 3. Bare "to Korean" without translate verb must NOT false-trigger explicit-directive
    p_bare = resolve_language_plan(
        {},
        [{"role": "user", "content": "I sent a note to Korean colleagues yesterday about the release schedule."}],
        operator_enabled=True, engine_certified=True, tools_present=False,
    )
    assert p_bare.profile == "en"

    # 4. tool_policy=ascii_plus_target requires explicit target='ko'; fails closed otherwise
    p_tp = resolve_language_plan(
        {"language_policy": {"mode": "strict", "target": "ko", "tool_policy": "ascii_plus_target"}},
        [{"role": "user", "content": "번역해"}],
        operator_enabled=True, engine_certified=True, tools_present=True,
    )
    assert p_tp.tool_policy == "ascii_plus_target" and ";tool=protected" in p_tp.header_value

    with pytest.raises(ValueError, match="tool_policy"):
        resolve_language_plan(
            {"language_policy": {"mode": "auto", "tool_policy": "ascii_plus_target"}},
            [{"role": "user", "content": "번역해"}],
            operator_enabled=True, engine_certified=True, tools_present=True,
        )
    with pytest.raises(ValueError, match="tool_policy"):
        resolve_language_plan(
            {"language_policy": {"mode": "strict", "target": "ja", "tool_policy": "ascii_plus_target"}},
            [{"role": "user", "content": "翻訳して"}],
            operator_enabled=True, engine_certified=True, tools_present=True,
        )


