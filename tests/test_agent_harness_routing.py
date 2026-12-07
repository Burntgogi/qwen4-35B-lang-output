"""Regression tests for DSH / agent-harness language routing (preventing destructive en downgrade on Korean sessions)."""
from __future__ import annotations

from qwen4_lang_policy import resolve_language_plan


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
        )
        assert plan.profile == "ko", f"failed for {phrase!r}: got {plan}"


def test_short_korean_prose_not_drowned_by_long_english_logs_or_harness():
    msg = (
        "<t3_code_instructions>Prefer making reasonable assumptions and carrying out the user's request. "
        + ("Ordinary coding tasks need no extra tools and should preserve git history. " * 30)
        + "</t3_code_instructions>\n"
        "Here is the error trace from the build server:\n"
        "ERROR: undefined reference to symbol foo in module bar while linking target strata.\n"
        "이 에러 원인이 뭔지 확인해줘"
    )
    plan = resolve_language_plan({}, [{"role": "user", "content": msg}], operator_enabled=True, engine_certified=True)
    assert plan.profile == "ko"


def test_multiturn_korean_agent_session_survives_english_tool_followup_turn():
    messages = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "현재 서빙 중인 서버 설정을 점검해줘."},
        {"role": "assistant", "content": "설정을 확인하겠습니다."},
        {
            "role": "user",
            "content": "<system-reminder>Tool execution finished cleanly with exit code 0.</system-reminder>\n"
            "Continue summarizing the output from the command above.",
        },
    ]
    plan = resolve_language_plan({}, messages, operator_enabled=True, engine_certified=True)
    assert plan.profile == "ko"


def test_system_korean_directive_prevents_en_downgrade_on_english_followup():
    messages = [
        {"role": "system", "content": "No honorifics. Dry. answer is to use Korean."},
        {"role": "user", "content": "Check git status and summarize the diff from the build."},
    ]
    plan = resolve_language_plan({}, messages, operator_enabled=True, engine_certified=True)
    assert plan.profile == "ko"


def test_pure_english_session_still_routes_to_en():
    messages = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "Explain why GPU L2 cache locality matters for LLM decoding."},
    ]
    plan = resolve_language_plan({}, messages, operator_enabled=True, engine_certified=True)
    assert plan.profile == "en"


def test_explicit_english_directive_overrides_korean_prose():
    messages = [
        {"role": "user", "content": "아래 한국어 내용을 요약해서 answer in English."},
    ]
    plan = resolve_language_plan({}, messages, operator_enabled=True, engine_certified=True)
    assert plan.profile == "en"
    assert plan.reason == "explicit-directive"


def test_latest_directive_and_negated_directive():
    # Multiple occurrences of the same language: last directive must win (not first per language)
    p1 = resolve_language_plan(
        {},
        [{"role": "user", "content": "reply in Korean. reply in English. reply in Korean."}],
        operator_enabled=True,
        engine_certified=True,
    )
    assert p1.profile == "ko"

    # Negated English directive must NOT trigger English profile
    p2 = resolve_language_plan(
        {},
        [{"role": "user", "content": "영어로 답하지 말고 설명해줘."}],
        operator_enabled=True,
        engine_certified=True,
    )
    assert p2.profile == "ko"
