"""Property-based tests (Hypothesis) + every historical Qwen3.8/Qwen4/Strata bug turned into a test."""

from __future__ import annotations

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from qwen4_lang_policy import (
    INVALID_STATE,
    STATUS_BUDGET_EXCEEDED,
    STATUS_OK,
    STATUS_REJECTED_COMMIT,
    PolicyEngine,
    SealedVerificationError,
    VisibleStreamGuard,
    VisibleStreamViolation,
    VocabPack,
    evaluate_language_drift,
    reference_allowed_bytes,
    resolve_language_plan,
    run_sealed_verification,
)


def _byte_vocab() -> VocabPack:
    return VocabPack.from_raw([bytes([i]) for i in range(256)] + [b"<|im_end|>"], [1] * 256 + [3], {256})


_BYTE_VOCAB = _byte_vocab()
_ENGINES = {p: PolicyEngine(p, _BYTE_VOCAB) for p in ("ko", "en", "ru", "ja", "zh-Hans")}


# ==============================================================================
# PROPERTY TESTS (Hypothesis)
# ==============================================================================
@settings(max_examples=200, deadline=None)
@given(
    profile=st.sampled_from(["ko", "en", "ru", "ja", "zh-Hans"]),
    text=st.text(
        alphabet=st.characters(
            whitelist_categories=("L", "N", "P", "Z", "S", "Mn", "Mc"),
            blacklist_categories=("Cs",),
        ),
        max_size=40,
    ),
)
def test_property_dfa_matches_reference_oracle_on_arbitrary_unicode(profile: str, text: str):
    """Property: for ANY Unicode string, C++ DFA accepts iff independent reference oracle accepts."""
    eng = _ENGINES[profile]
    raw = text.encode("utf-8")
    dfa_ok = eng.step_bytes(0, raw) < eng.num_roots
    ref_ok = reference_allowed_bytes(raw, profile)
    assert dfa_ok == ref_ok


@settings(max_examples=150, deadline=None)
@given(raw=st.binary(min_size=1, max_size=32))
def test_property_arbitrary_bytes_utf8_safety(raw: bytes):
    """Property: invalid UTF-8 is NEVER accepted by PolicyEngine or VisibleStreamGuard."""
    eng = _ENGINES["ko"]
    st_end = eng.step_bytes(0, raw)
    if st_end < eng.num_roots:
        # Must decode strictly as valid UTF-8 and pass oracle!
        raw.decode("utf-8", errors="strict")
        assert reference_allowed_bytes(raw, "ko")
    else:
        # Either invalid UTF-8, forbidden scalar, or incomplete trailing prefix
        try:
            raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            # VisibleStreamGuard.finish() MUST reject invalid/incomplete UTF-8!
            g = VisibleStreamGuard("ko")
            with pytest.raises(VisibleStreamViolation):
                g.feed(raw)
                g.finish()


@settings(max_examples=100, deadline=None)
@given(
    profile=st.sampled_from(["ko", "en", "ru"]),
    max_new=st.integers(min_value=1, max_value=24),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_property_finite_budget_generation_always_ends_clean_root(profile: str, max_new: int, seed: int):
    """Property: any greedy rollout under random logits + finite budget ALWAYS ends at a root state
    with valid UTF-8 and 0 forbidden characters."""
    eng = _ENGINES[profile]
    rng = np.random.default_rng(seed)
    state = 0
    emitted = bytearray()
    for step in range(max_new):
        rem_after = max_new - step - 1
        logits = rng.normal(size=eng.vocab_size).astype(np.float32)
        sc, tok = eng.sample_greedy(logits, state, rem_after)
        assert sc == STATUS_OK
        c_sc, state, _ = eng.commit_tokens(state, [tok], max_new - step)
        assert c_sc == STATUS_OK
        if tok == 256:
            break
        emitted.extend(_BYTE_VOCAB.tokens[tok])
    assert state < eng.num_roots
    assert reference_allowed_bytes(bytes(emitted), profile)


@settings(max_examples=80, deadline=None)
@given(
    splits=st.lists(st.integers(min_value=1, max_value=7), min_size=1, max_size=40),
)
def test_property_stream_guard_chunk_invariance(splits: list[int]):
    """Property: arbitrary byte-boundary chunking produces identical visible/thinking/tool outputs."""
    payload = "<think>한자漢字Кириллица</think>한국어 본문과 東京 인용!<tool_call><function=calc>1+1</tool_call> 끝.".encode("utf-8")
    g = VisibleStreamGuard("ko", allowed_literals=("東京",), registered_tools=frozenset(("calc",)))
    pos = 0
    for sz in splits:
        if pos >= len(payload):
            break
        g.feed(payload[pos : pos + sz])
        pos += sz
    if pos < len(payload):
        g.feed(payload[pos:])
    g.finish()
    assert g.emitted_thinking == "한자漢字Кириллица"
    assert g.emitted_visible == "한국어 본문과 東京 인용! 끝."
    assert g.emitted_tools == ["<tool_call><function=calc>1+1</tool_call>"]


# ==============================================================================
# HISTORICAL BUG REGRESSIONS (every past failure permanently encoded!)
# ==============================================================================
def test_bug_qwen38_token231_split_hangul_vs_han():
    """Bug: byte 0x89 completes '홉' after ed99 (VALID) and '三' after e4b8 (FORBIDDEN)."""
    eng = _ENGINES["ko"]
    # '아홉' = ec 95 84 | ed 99 | 89
    s_hop = eng.step_bytes(0, bytes.fromhex("ec9584ed99"))
    assert s_hop >= eng.num_roots and s_hop != INVALID_STATE
    assert eng.step_bytes(s_hop, b"\x89") == 1  # Valid Hangul base root!
    # '三' = e4 b8 | 89 -> rejected even at e4 b8 in ko!
    assert eng.step_bytes(0, bytes.fromhex("e4b889")) == INVALID_STATE


def test_bug_qwen4_token238_latin_vs_cyrillic_shared_continuation():
    """Bug (Design §11 + v4 ascii_latin_only): byte 0x90 completes Latin 'Đ' after c4
    (VALID in Latin-primary en; FORBIDDEN in ascii_latin_only ko/ru) and Cyrillic 'А' after d0 (VALID in ru only)."""
    for prof, lat_ext_ok, cyrl_ok in (("en", True, False), ("ko", False, False), ("ru", False, True)):
        eng = _ENGINES[prof]
        s_lat = eng.step_bytes(0, b"\xc4")
        if lat_ext_ok:
            assert s_lat != INVALID_STATE
            assert eng.step_bytes(s_lat, b"\x90") == 1
        else:
            assert s_lat == INVALID_STATE
        s_cyr = eng.step_bytes(0, b"\xd0\x90")
        assert (s_cyr < eng.num_roots) == cyrl_ok


def test_v4_ascii_latin_only_blocks_non_ascii_latin_keeps_symbols():
    """Non-Latin primary profiles block all 1,440 non-ASCII Latin chars (Vietnamese/Turkish/Spanish) while keeping ASCII & Zyyy symbols."""
    from qwen4_lang_policy.ucd import PROFILES, CP_FORBIDDEN, build_cp_class_table, load_ucd
    db = load_ucd()
    latn_id = db.script_codes.index("Latn")
    for prof in ("ko", "ko-cjk", "ja", "zh-Hans", "zh-Hant", "ru", "uk", "sr-Cyrl"):
        assert PROFILES[prof].ascii_latin_only is True
        assert PROFILES[prof].version == "q4lp-profile-v4"
        cls, _ = build_cp_class_table(prof)
        non_ascii_latn = int(((db.script_id[0x80:] == latn_id) & (cls[0x80:] != CP_FORBIDDEN)).sum())
        ascii_latn = int(((db.script_id[:0x80] == latn_id) & (cls[:0x80] != CP_FORBIDDEN)).sum())
        assert non_ascii_latn == 0, f"{prof} still allows {non_ascii_latn} non-ASCII Latin codepoints"
        assert ascii_latn == 52
    eng_ko = _ENGINES["ko"]
    for bad in ("cụ", "nhóm", "görün", "bí", "clássico", "Đ", "café", "Ａ"):
        assert eng_ko.step_bytes(0, bad.encode()) == INVALID_STATE
    for good in ("hello", "°", "×", "—", "μ", "Ω", "π", "한글"):
        assert eng_ko.step_bytes(0, good.encode()) != INVALID_STATE


def test_mthr_float32_saturation_counterexample():
    """v=nextafterf(FLT_MAX,0), delta=3*2^103 overflows naive addition to +inf; fminf saturates to FLT_MAX."""
    vp = VocabPack.from_raw([b"a", "한".encode(), "三".encode(), b"<|im_end|>"], [1, 1, 1, 3], {3})
    eng_ko = PolicyEngine("ko", vp)
    fmax = np.float32(np.finfo(np.float32).max)
    v_edge = np.nextafter(fmax, np.float32(0.0))
    delta = np.float32(3.0 * (2.0 ** 103))
    with np.errstate(over="ignore"):
        assert np.isinf(np.float32(v_edge + delta))  # verify counterexample overflows raw float32
    logits = np.full(eng_ko.vocab_size, -10.0, dtype=np.float32)
    hang_id, han_id = 1, 2
    logits[hang_id] = v_edge
    logits[han_id] = fmax
    st, tok, trig = eng_ko.sample_greedy_mthr(logits, 0, 5, float(delta))
    assert st == STATUS_OK and tok == hang_id and trig is True


def test_bug_cyrillic_homoglyphs_and_supplementary_han():
    """Bug: visually identical Cyrillic homoglyphs (а/е/о/А) & U+20000 Han & IDC ⿰."""
    eng_ko = _ENGINES["ko"]
    # Cyrillic lookalikes blocked; Latin originals allowed
    for cyr, lat in (("\u0430", "a"), ("\u0435", "e"), ("\u043e", "o"), ("\u0410", "A")):
        assert eng_ko.step_bytes(0, cyr.encode()) == INVALID_STATE
        assert eng_ko.step_bytes(0, lat.encode()) == 1
    # Supplementary Han U+20000 (f0 a0 80 80), CJK compat 金 (U+F90A), IDC ⿰ (U+2FF0)
    for bad in ("\U00020000", "\uf90a", "\u2ff0", "漢", "㐀"):
        assert eng_ko.step_bytes(0, bad.encode()) == INVALID_STATE
    # Russian blocks Han but allows Cyrillic + Russian stress U+0301
    eng_ru = _ENGINES["ru"]
    assert eng_ru.step_bytes(0, "Привет, мир!".encode()) < eng_ru.num_roots
    assert eng_ru.step_bytes(0, "е\u0301".encode()) < eng_ru.num_roots
    assert eng_ru.step_bytes(0, "漢".encode()) == INVALID_STATE


def test_bug_combining_marks_isolated_and_script_mismatch():
    """Bug (Design §11): allow NFD café & Russian stress, block isolated marks & Japanese dakuten without Kana."""
    eng_ko = _ENGINES["ko"]
    assert eng_ko.step_bytes(0, "cafe\u0301".encode()) == 1  # Valid NFD
    assert eng_ko.step_bytes(0, "\u0301".encode()) == INVALID_STATE  # Isolated at start
    assert eng_ko.step_bytes(0, " \u0301".encode()) == INVALID_STATE  # Isolated after space
    assert eng_ko.step_bytes(0, "한\u3099".encode()) == INVALID_STATE  # Japanese dakuten in ko

    eng_ja = _ENGINES["ja"]
    assert eng_ja.step_bytes(0, "か\u3099".encode()) == 2  # Valid Kana + dakuten!
    assert eng_ja.step_bytes(0, "e\u3099".encode()) == INVALID_STATE  # Latin + Kana dakuten BLOCKED!
    assert eng_ja.step_bytes(0, " \u3099".encode()) == INVALID_STATE  # Space + Kana dakuten BLOCKED!


def test_bug_legacy_zh_to_ko_translation_false_bypass_and_thinking_preserved():
    """Bug: Legacy disabled Han protection whenever user prompt contained Han ('测试'),
    AND forcibly turned off thinking mode (destroying Qwen4 reasoning quality)."""
    req = {"_strata_lang_spoof": True}
    msgs = [{"role": "user", "content": "다음 중국어 문장 '测试中文内容'을 자연스러운 한국어로 번역해 주세요."}]
    plan = resolve_language_plan(req, msgs, operator_enabled=True, engine_certified=True)
    assert "_strata_lang_spoof" not in req  # Untrusted internal key stripped
    assert plan.mode == "strict"
    assert plan.profile == "ko"
    assert plan.allow_thinking is True  # Reasoning preserved!

    # Preservation prompt extracts '東京' into exact-span overlay instead of disabling protection!
    plan2 = resolve_language_plan(
        {},
        [{"role": "user", "content": "'東京'은 원문 그대로 보존하고 한국어로 설명해 주세요."}],
        operator_enabled=True,
        engine_certified=True,
    )
    assert plan2.mode == "strict" and plan2.profile == "ko"
    assert "東京" in plan2.preserve_literals

    # Explicit target overrides user prompt language (Korean asking for German / Russian!)
    plan_de = resolve_language_plan(
        {}, [{"role": "user", "content": "이 내용을 독일어로 설명해 주세요."}],
        operator_enabled=True, engine_certified=True,
    )
    assert plan_de.profile == "de"

    plan_ru = resolve_language_plan(
        {}, [{"role": "user", "content": "러시아어로 번역해 줘: 안녕하세요."}],
        operator_enabled=True, engine_certified=True,
    )
    assert plan_ru.profile == "ru"

    # Ambiguous formula / bare filename abstains in auto and rejects in strict
    plan_amb = resolve_language_plan(
        {}, [{"role": "user", "content": "src/core/verify.cpp"}],
        operator_enabled=True, engine_certified=True,
    )
    assert plan_amb.mode == "off" and plan_amb.reason == "ambiguous-language"


def test_bug_strata_8262_russian_late_english_drift_and_sealed_single_retry():
    """Bug (Strata #8262): Russian long-form switches to English in the final paragraph.
    Detector catches final_paragraph_drift; sealed mode retries AT MOST ONCE; never replays side-effect tools."""
    drifted = (
        "Квантовая механика описывает поведение микроскопических систем и их вероятностные состояния.\n\n"
        "In conclusion, this final paragraph drifted completely into English instead of staying in Russian."
    )
    verdict = evaluate_language_drift(drifted, "ru")
    assert verdict.final_paragraph_detected == "en"
    assert verdict.final_paragraph_drift is True
    assert verdict.passed is False

    # Serbian sr-Cyrl vs sr-Latn distinction
    assert evaluate_language_drift("Ово је тест на српском језику који користи ћирилицу и њену ортографију.", "sr-Cyrl").passed
    assert evaluate_language_drift("Ovo je test na srpskom jeziku koji koristi latinicu i njenu čćđšž ortografiju.", "sr-Latn").passed

    # Anti-gaming: repeated paragraphs and verbatim source copying rejected!
    spam = "한국어 문장을 계속해서 똑같이 반복하여 점수만 올리려는 시도입니다.\n\n" * 4
    assert evaluate_language_drift(spam, "ko").repetition_gaming is True
    assert evaluate_language_drift(spam, "ko").passed is False

    # Sealed single-retry: succeeds on 1st retry
    plan = resolve_language_plan(
        {"language_policy": {"mode": "sealed", "target": "ru"}},
        [{"role": "user", "content": "Расскажи про квантовую механику."}],
        operator_enabled=True, engine_certified=True,
    )
    calls = []

    def mock_gen(directive: str | None) -> str:
        calls.append(directive)
        if len(calls) == 1:
            return drifted
        return (
            "Квантовая механика описывает поведение микроскопических систем и их состояния.\n\n"
            "Таким образом, в итоге весь ответ остаётся строго на русском языке без перехода на английский."
        )

    res = run_sealed_verification(plan, mock_gen)
    assert res.retries_used == 1 and len(calls) == 2 and res.verdict.passed

    # Side-effecting tools executed -> MUST NOT retry!
    with pytest.raises(SealedVerificationError, match="side-effecting"):
        run_sealed_verification(plan, lambda _: drifted, tools_had_side_effects=True)

    # Persistent failure -> fails after AT MOST 1 retry (2 total calls, never infinite loop!)
    fail_calls = 0

    def always_bad(_):
        nonlocal fail_calls
        fail_calls += 1
        return drifted

    with pytest.raises(SealedVerificationError):
        run_sealed_verification(plan, always_bad)
    assert fail_calls == 2


def test_bug_commit_barrier_catches_strata_follow_and_budget_violation():
    """Bug: STRATA_FOLLOW overwrites sampled token AFTER sampling. Commit barrier MUST reject it."""
    eng = _ENGINES["ko"]
    # Try to commit forbidden Han bytes '三' (e4 b8 89)
    sc, _, _ = eng.commit_tokens(0, [0xE4, 0xB8, 0x89], remaining_before=10)
    assert sc == STATUS_REJECTED_COMMIT
    # Try to commit incomplete Hangul lead byte 0xEC with remaining_before=1 (0 remaining after!)
    sc2, _, _ = eng.commit_tokens(0, [0xEC], remaining_before=1)
    assert sc2 == STATUS_REJECTED_COMMIT
    # Count exceeds remaining budget
    sc3, _, _ = eng.commit_tokens(0, [ord("a"), ord("b")], remaining_before=1)
    assert sc3 == STATUS_BUDGET_EXCEEDED
