"""Adversarial suppression tests reproducing and proving fixes for EVERY Astra audit counterexample."""
from __future__ import annotations
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest

from qwen4_lang_policy import (
    PINNED_UCD17_SHA256,
    STATUS_EMPTY_SUPPORT,
    STATUS_NON_FINITE,
    STATUS_OK,
    STATUS_REJECTED_COMMIT,
    CheckpointIdentity,
    CheckpointRegistry,
    ConversationSnapshot,
    PathQualificationEvidence,
    PolicyEngine,
    PolicySession,
    ProtectedRouteUnavailableError,
    SealedVerificationError,
    VisibleStreamGuard,
    VisibleStreamViolation,
    VocabPack,
    evaluate_language_drift,
    load_ucd,
    reference_allowed_bytes,
    resolve_language_plan,
    restore_conversation_state,
    run_sealed_verification,
)


def _byte_vocab() -> VocabPack:
    return VocabPack.from_raw([bytes([i]) for i in range(256)] + [b"<|im_end|>"], [1] * 256 + [3], {256})


# ==============================================================================
# 1. C++20 Strata pipeline barrier harness (Astra's #1 required acceptance test)
# ==============================================================================
def test_astra_c1_cpp_strata_follow_post_sampling_barrier():
    """Build and run native C++20 Strata bridge harness proving STRATA_FOLLOW forced
    Han/Cyrillic substitution is rejected BEFORE KV advancement and BEFORE stdout emission."""
    import shutil
    root = Path(__file__).resolve().parent.parent
    src = root / "tests" / "cpp_strata_barrier_harness.cpp"
    is_win = os.name == "nt"
    exe = root / "native" / ("cpp_strata_barrier_harness.exe" if is_win else "cpp_strata_barrier_harness")
    obj = root / "native" / "cpp_strata_barrier_harness.obj"
    vcvars = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")
    if is_win and shutil.which("cl"):
        res = subprocess.run(
            ["cl", "/nologo", "/std:c++20", "/O2", "/arch:AVX2", "/EHsc", "/W4", str(src), f"/Fe:{exe}", f"/Fo:{obj}"],
            capture_output=True, text=True,
        )
    elif is_win and vcvars.is_file():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            bat = Path(td) / "build_harness.bat"
            bat.write_text(
                f'@echo off\r\ncall "{vcvars}" >nul 2>&1 || exit /b 1\r\n'
                f'cl /nologo /std:c++20 /O2 /arch:AVX2 /EHsc /W4 "{src}" /Fe:"{exe}" /Fo:"{obj}"\r\n',
                encoding="ascii",
            )
            res = subprocess.run(["cmd.exe", "/d", "/c", str(bat)], capture_output=True, text=True)
    elif (cxx := shutil.which("g++") or shutil.which("clang++")):
        res = subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", str(src), "-o", str(exe)], capture_output=True, text=True)
    else:
        pytest.skip("C++20 compiler not available on PATH")
    assert res.returncode == 0, f"build failed:\n{res.stdout}\n{res.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, f"harness failed:\n{run.stdout}\n{run.stderr}"
    assert "PASS: cpp_strata_barrier_harness" in run.stdout


# ==============================================================================
# 2. Sealed output identity, unclosed <think>, allow_thinking=False
# ==============================================================================
def test_astra_c2_sealed_returns_validated_visible_and_blocks_unclosed_think():
    plan_ko = resolve_language_plan(
        {"language_policy": {"mode": "sealed", "target": "ko"}},
        [{"role": "user", "content": "한국어로 설명해 줘."}],
        operator_enabled=True, engine_certified=True,
    )
    # Unclosed <think>漢 MUST fail (Astra counterexample!)
    with pytest.raises(SealedVerificationError):
        run_sealed_verification(plan_ko, lambda _: "<think>漢")

    # Closed <think>漢</think> with empty visible MUST fail!
    with pytest.raises(SealedVerificationError):
        run_sealed_verification(plan_ko, lambda _: "<think>漢</think>")

    # Closed <think>漢</think> + valid Korean prose returns ONLY validated visible text (no 漢 in .text!)
    res = run_sealed_verification(plan_ko, lambda _: "<think>漢 思考中</think>한국어 본문 답변이 정상적으로 작성되었습니다.")
    assert "漢" not in res.text
    assert res.text == "한국어 본문 답변이 정상적으로 작성되었습니다."
    assert res.thinking == "漢 思考中"

    # When allow_thinking=False, <think>漢</think> is NOT exempt!
    plan_no_think = plan_ko.__class__(**{**plan_ko.__dict__, "allow_thinking": False})
    with pytest.raises(SealedVerificationError):
        run_sealed_verification(plan_no_think, lambda _: "<think>漢</think>한국어 본문 답변입니다.")


# ==============================================================================
# 3. Deny-by-default CheckpointRegistry & exhaustive_check cache honesty
# ==============================================================================
def test_astra_c3_registry_deny_by_default_and_exhaustive_honesty():
    reg = CheckpointRegistry()
    vocab = _byte_vocab()
    ident = CheckpointIdentity("sha-q8", "bin-01751", "run+pl_finish", "mtp-q4", "plain")

    # Omitting path_evidence MUST fail closed (no more default True!)
    with pytest.raises(ProtectedRouteUnavailableError):
        reg.stage_and_activate("ko", ident, vocab)

    # Mismatched binary or unverified forced mutation MUST fail closed!
    bad_ev = PathQualificationEvidence("wrong-bin", "run+pl_finish", True, True, True)
    with pytest.raises(ProtectedRouteUnavailableError):
        reg.stage_and_activate("ko", ident, vocab, path_evidence=bad_ev)
    bad_ev2 = PathQualificationEvidence("bin-01751", "run+pl_finish", False, True, True)
    with pytest.raises(ProtectedRouteUnavailableError):
        reg.stage_and_activate("ko", ident, vocab, path_evidence=bad_ev2)

    # Valid evidence without exhaustive_check caches exhaustive_verified=False;
    # subsequent activation WITH exhaustive_check=True MUST actually run & upgrade exhaustive_verified!
    good_ev = PathQualificationEvidence("bin-01751", "run+pl_finish", True, True, True)
    r1 = reg.stage_and_activate("ko", ident, vocab, path_evidence=good_ev, exhaustive_check=False)
    assert not r1.exhaustive_verified
    r2 = reg.stage_and_activate("ko", ident, vocab, path_evidence=good_ev, exhaustive_check=True)
    assert r2.table_reused and r2.exhaustive_verified


# ==============================================================================
# 4. EOS trailing suffix, Speculative residual zero-mass, FFI bounds, AVX2==Scalar, Deserialize
# ==============================================================================
def test_astra_h1_h2_h3_h4_h5_native_abi_spec_and_roundtrip():
    # H1: commit_tokens([EOS, Han]) MUST reject trailing unchecked suffix!
    vocab = VocabPack.from_raw([b"a", b"b", "漢".encode(), b"<|im_end|>"], [1, 1, 1, 3], {3})
    eng = PolicyEngine("ko", vocab)
    sc, _, _ = eng.commit_tokens(0, [3, 2], remaining_before=2)
    assert sc == STATUS_REJECTED_COMMIT

    # H2: Astra exact counterexample p=(.5,.5), q=(.75,.25), draft A(0), u_acc=0.9, u_res=0.0 -> MUST pick B(1)!
    tl = np.array([0.0, 0.0, 50.0, -np.inf], dtype=np.float32)  # p_M = (0.5, 0.5, 0, 0)
    q = np.array([0.75, 0.25, 0.0, 0.0], dtype=np.float32)
    sc_s, acc, tok = eng.speculative_verify_prob(0, 5, tl, q, 0, 0.9, 0.0)
    assert sc_s == STATUS_OK and not acc and tok == 1  # Strictly B (never zero-mass A!)
    # Negative u_acc & +inf draft prob rejected!
    assert eng.speculative_verify_prob(0, 5, tl, q, 2, -0.1, 0.5)[0] == STATUS_NON_FINITE
    q_inf = np.array([0.5, np.inf, 0.0, 0.0], dtype=np.float32)
    assert eng.speculative_verify_prob(0, 5, tl, q_inf, 0, 0.1, 0.5)[0] == STATUS_NON_FINITE

    # H3: FFI boundary validation rejects bad shapes, negative budgets, and out-of-range states!
    with pytest.raises(ValueError):
        eng.sample_greedy(np.zeros((4, 0), dtype=np.float32), 0, 5)
    with pytest.raises(ValueError):
        eng.sample_greedy(np.zeros(4, dtype=np.float32), 65536, 5)
    with pytest.raises(ValueError):
        eng.sample_greedy(np.zeros(4, dtype=np.float32), 0, -1)
    with pytest.raises(ValueError):
        eng.verify_exhaustive_equivalence(max_budget=-1)
    with pytest.raises(ValueError):
        eng.speculative_verify_prob(0, 5, tl, np.zeros(2, dtype=np.float32), 0, 0.5, 0.5)

    # H4: Scalar vs AVX2 differential equivalence across vocab sizes 63, 64, 65, 127, 128, 129!
    rng = np.random.default_rng(7)
    for V in (63, 64, 65, 127, 128, 129):
        toks = [b"a"] * (V - 1) + [b"<|im_end|>"]
        vpack = VocabPack.from_raw(toks, [1] * (V - 1) + [3], {V - 1})
        e_v = PolicyEngine("ko", vpack)
        for trial in range(10):
            lg = rng.normal(size=V).astype(np.float32)
            if trial == 0:  # tie test
                lg[0] = lg[V - 2] = 99.0
            elif trial == 1:
                lg[V - 2] = np.nan
            elif trial == 2:
                lg[V - 2] = np.inf
            elif trial == 3:
                lg[:] = -np.inf
            assert e_v.sample_greedy(lg, 0, 4, scalar=False) == e_v.sample_greedy(lg, 0, 4, scalar=True)

    # H5: Serialize -> deserialize round-trip & corruption check
    blob = eng.serialize()
    reloaded = PolicyEngine.from_serialized(blob, "ko", vocab)
    assert reloaded.verify_exhaustive_equivalence() == 0
    assert reloaded.advance_token(0, 0) == eng.advance_token(0, 0)
    bad_blob = bytearray(blob); bad_blob[15] ^= 0x01
    with pytest.raises(ValueError, match="corrupted"):
        PolicyEngine.from_serialized(bytes(bad_blob), "ko", vocab)


# ==============================================================================
# 5. Unified PolicySession (ExactSpanOverlay) + Hardened VisibleStreamGuard
# ==============================================================================
def test_astra_h6_h7_unified_session_and_hardened_stream_guard():
    # H6: Shared prefix literals (黄銅 & 黄金) + mixed base-allowed literal (a漢) committed via PolicySession!
    toks = [b"a", "한".encode(), "黄".encode(), "銅".encode(), "金".encode(), "漢".encode(), b"<|im_end|>"]
    vocab = VocabPack.from_raw(toks, [1, 1, 1, 1, 1, 1, 3], {6})
    eng = PolicyEngine("ko", vocab)
    sess = PolicySession(eng, literals=("黄銅".encode(), "黄金".encode(), "a漢".encode()), max_occurrences=(1, 1, 1))

    # Enter '黄' (tid=2): locked, bytes held (pub == b""), BOTH '銅'(3) and '金'(4) reachable!
    sc, pub = sess.commit_token(2, remaining_before=5)
    assert sc == STATUS_OK and pub == b"" and sess.span_locked
    # Trying to emit '한'(1) while locked MUST fail!
    assert sess.commit_token(1, remaining_before=4)[0] == STATUS_REJECTED_COMMIT
    # Complete '黄金' with '金'(4) -> unlocks and flushes '黄金' atomically!
    sc2, pub2 = sess.commit_token(4, remaining_before=4)
    assert sc2 == STATUS_OK and pub2 == "黄金".encode() and not sess.span_locked

    # Mixed base-allowed + forbidden literal 'a漢' tokenized as [a(0), 漢(5)]:
    sc3, pub3 = sess.commit_token(0, remaining_before=3)
    assert sc3 == STATUS_OK and pub3 == b"a" and not sess.span_locked
    sc4, pub4 = sess.commit_token(5, remaining_before=2)
    assert sc4 == STATUS_OK and pub4 == "漢".encode()

    # H7: Astra VisibleStreamGuard counterexamples ALL suppressed!
    # (a) Synthesis bypass: literals=("東京都市", "漢 字") MUST REJECT "漢東京都市字"!
    g_syn = VisibleStreamGuard("ko", allowed_literals=("東京都市", "漢 字"))
    with pytest.raises(VisibleStreamViolation):
        g_syn.feed("漢東京都市字"); g_syn.finish()

    # (b) Occurrence cap: quota=1 for "東京" rejects "東京東京"!
    g_cap = VisibleStreamGuard("ko", allowed_literals=("東京",), literal_max_occurrences=(1,))
    with pytest.raises(VisibleStreamViolation):
        g_cap.feed("東京東京"); g_cap.finish()

    # (c) Self-prefix literal "東東" succeeds in one chunk!
    g_self = VisibleStreamGuard("ko", allowed_literals=("東東",))
    g_self.feed("東東"); g_self.finish()
    assert g_self.emitted_visible == "東東"

    # (d) Base literal "e" preserves NFD context for "e\u0301" AND chunk-split "e" + "\u0301" passes!
    g_nfd = VisibleStreamGuard("ko", allowed_literals=("e",))
    g_nfd.feed("e"); g_nfd.feed("\u0301"); g_nfd.finish()
    assert g_nfd.emitted_visible == "e\u0301"

    # (e) Spoofed <function=search> inside tool argument text MUST fail!
    g_spoof = VisibleStreamGuard("ko", registered_tools=frozenset(("search",)))
    with pytest.raises(VisibleStreamViolation):
        g_spoof.feed("<tool_call>東京<function=search></tool_call>"); g_spoof.finish()

    # (f) Oversized single-chunk tool_call fails identically to split chunks!
    g_big = VisibleStreamGuard("ko", registered_tools=frozenset(("search",)), max_hold_bytes=32)
    with pytest.raises(VisibleStreamViolation):
        g_big.feed("<tool_call><function=search>" + "a" * 64 + "</tool_call>"); g_big.finish()


# ==============================================================================
# 6. Independent UCD 17.0 hand-verified expectations & pinned digest
# ==============================================================================
def test_astra_h8_independent_ucd17_expectations():
    assert load_ucd().sha256 == PINNED_UCD17_SHA256
    # Under ru: Cyrillic base + Cyrillic combining OK; Latin base + Cyrillic combining BLOCKED; isolated Me U+0488 BLOCKED!
    assert not reference_allowed_bytes("a\u0483".encode(), "ru")
    assert reference_allowed_bytes("а\u0483".encode(), "ru")
    assert not reference_allowed_bytes("\u0488".encode(), "ru")
    assert reference_allowed_bytes("а\u0488".encode(), "ru")
    assert reference_allowed_bytes("\u1c80".encode(), "ru")

    # Under ko: U+30FC, U+202E (RTL override), U+03A2 (unassigned), full Greek αβγ ALL BLOCKED!
    for bad in ("\u30fc", "\u202e", "\u03a2", "αβγ", "\uf900", "\u1c80"):
        assert not reference_allowed_bytes(bad.encode(), "ko"), f"should block {bad!r}"
    # Positive controls under ko: μm, Ω, π, 😀, 👩‍💻, 1️⃣, Hangul Jamo U+1100/U+A960 ALL ALLOWED!
    for good in ("μm", "Ω", "π", "😀", "👩‍💻", "1\ufe0f\u20e3", "\u1100", "\ua960"):
        assert reference_allowed_bytes(good.encode(), "ko"), f"should allow {good!r}"


# ==============================================================================
# 7. Intent routing, drift detector, and strict KV recovery provenance
# ==============================================================================
def test_astra_h9_h10_routing_drift_and_recovery_provenance():
    # H9a: Quoted directive must NOT hijack explicit directive!
    plan = resolve_language_plan(
        {}, [{"role": "user", "content": 'Explain the quote "answer in Korean" and respond in German.'}],
        operator_enabled=True, engine_certified=True,
    )
    assert plan.profile == "de"

    # H9b: sealed + bilingual table raises (not silent off!)
    with pytest.raises(ValueError):
        resolve_language_plan(
            {"language_policy": {"mode": "sealed"}},
            [{"role": "user", "content": "Make a bilingual table."}],
            operator_enabled=True, engine_certified=True,
        )

    # H9c: Traditional Chinese detected as zh-Hant; empty/short returns insufficient_evidence (passed=False)!
    v_zh = evaluate_language_drift("漢字語言繁體中文書寫測試內容文本", "zh-Hant")
    assert v_zh.whole_detected == "zh-Hant" and v_zh.passed and v_zh.status == "pass"

    v_empty = evaluate_language_drift("", "zh-Hant")
    assert v_empty.status == "insufficient_evidence" and not v_empty.passed
    v_short = evaluate_language_drift("Hello", "zh-Hant")
    assert v_short.status == "insufficient_evidence" and not v_short.passed

    # H9d: ru-strict-script & mid-paragraph clause switch & source-copy +1 sentence!
    assert evaluate_language_drift("Квантовая механика описывает вероятностные состояния микроскопических систем.", "ru-strict-script").passed
    single_para_switch = (
        "Квантовая механика описывает поведение систем. "
        "However this long English sentence switched completely into another language inside the same paragraph."
    )
    v_clause = evaluate_language_drift(single_para_switch, "ru")
    assert v_clause.clause_drift and not v_clause.passed

    src = "This is a long original source text about distributed consensus protocols and state machines."
    assert evaluate_language_drift(src + " Extra sentence.", "en", source_text=src).source_copy_gaming

    # H10: Strict KV recovery provenance rejects -1 offset, unknown channel, bin/path mismatch, pending mismatch!
    reg = CheckpointRegistry()
    vocab = _byte_vocab()
    id1 = CheckpointIdentity("sha-q8", "bin-A", "run+pl_finish", "mtp-q4", "plain")
    ev1 = PathQualificationEvidence("bin-A", "run+pl_finish", True, True, True)
    route1 = reg.stage_and_activate("ko", id1, vocab, path_evidence=ev1)

    prefix = tuple("아홉".encode()[:5])
    st = 0
    for t in prefix: st = route1.engine.advance_token(st, t)

    good_snap = ConversationSnapshot(
        "q4lp-conv-v3", "sha-q8", "bin-A", "run+pl_finish", vocab.pieces_sha256, None,
        route1.compile_asset_sha, 0, prefix, st, 3, 2, "visible",
    )
    assert restore_conversation_state(good_snap, route1) == ("RESTORE_OK", st)
    # Bad emitted_byte_offset=-1 -> RESTORE_REJECTED
    assert restore_conversation_state(ConversationSnapshot(**{**good_snap.__dict__, "emitted_byte_offset": -1}), route1)[0] == "RESTORE_REJECTED"
    # Unknown channel -> RESTORE_REJECTED
    assert restore_conversation_state(ConversationSnapshot(**{**good_snap.__dict__, "channel": "bogus"}), route1)[0] == "RESTORE_REJECTED"
    # Mid-scalar DFA state with pending_utf8_len=0 -> RESTORE_REJECTED
    assert restore_conversation_state(ConversationSnapshot(**{**good_snap.__dict__, "pending_utf8_len": 0}), route1)[0] == "RESTORE_REJECTED"
    # Different engine binary -> CACHE_MISS_REPREFILL
    id2 = CheckpointIdentity("sha-q8", "bin-B", "run+pl_finish", "mtp-q4", "plain")
    ev2 = PathQualificationEvidence("bin-B", "run+pl_finish", True, True, True)
    route2 = reg.stage_and_activate("ko", id2, vocab, path_evidence=ev2)
    assert restore_conversation_state(good_snap, route2)[0] == "CACHE_MISS_REPREFILL"
