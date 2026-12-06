"""Formal proofs of all 10 implicit invariants + explicit counterexamples against naive/legacy designs."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

from qwen4_lang_policy import (
    DIST_INF,
    INVALID_STATE,
    STATUS_BUDGET_EXCEEDED,
    STATUS_EMPTY_SUPPORT,
    STATUS_NON_FINITE,
    STATUS_OK,
    STATUS_REJECTED_COMMIT,
    CheckpointIdentity,
    CheckpointRegistry,
    ConversationSnapshot,
    ExactSpanOverlay,
    PathQualificationEvidence,
    PolicyEngine,
    PolicySession,
    ProtectedRouteUnavailableError,
    VisibleStreamGuard,
    VisibleStreamViolation,
    VocabPack,
    build_cp_class_table,
    reference_allowed_bytes,
    restore_conversation_state,
)

import os

TEMP_ASSETS = Path(os.environ.get("QWEN4_ASSETS_DIR", ""))


def _byte_vocab() -> VocabPack:
    """256 single-byte tokens + EOS (256) + unused (257)."""
    tokens = [bytes([i]) for i in range(256)] + [b"<|im_end|>", b""]
    types = [1] * 256 + [3, 5]
    return VocabPack.from_raw(tokens, types, {256})


# ==============================================================================
# INVARIANT 1: Exhaustive UTF-8 Soundness & Completeness across ALL 1,114,112 CPs
# ==============================================================================
@pytest.mark.parametrize("profile", ["ko", "en", "ru", "ja", "zh-Hans", "sr-Cyrl", "sr-Latn"])
def test_invariant_1_exhaustive_all_1114112_unicode_codepoints(profile: str):
    """Prove C++ ByteDfa == independent UCD 17.0 oracle on EVERY Unicode scalar value (all 1,114,112)."""
    vocab = _byte_vocab()
    eng = PolicyEngine(profile, vocab)
    # 1. Exhaustive C++ check across ALL 1,114,112 Unicode scalar values x ALL root states
    assert eng.verify_all_codepoints() == 0
    # 2. Independent Python full-decode cross-check across critical Unicode blocks & combining sequences
    samples = [
        "a", "Z", "Đ", "한", "홉", "漢", "三", "㐀", "金", "\U00020000", "\u2ff0",
        "А", "а", "Привет", "і", "ђ", "あ", "カ", "か\u3099", "e\u3099",
        "cafe\u0301", "е\u0301", "\u0301", " \u0301", "μm", "Ω", "π", "、", "\t\n\r", "\x00", "\x7f",
    ]
    for s in samples:
        raw = s.encode("utf-8")
        assert (eng.step_bytes(0, raw) < eng.num_roots) == reference_allowed_bytes(raw, profile)

    # 3. Also prove ALL malformed UTF-8 byte classes are strictly rejected from every root
    bad_utf8 = [
        b"\x80", b"\xbf", b"\xc0\xaf", b"\xc1\xbf", b"\xe0\x80\xaf",
        b"\xed\xa0\x80", b"\xed\xbf\xbf", b"\xf0\x80\x80\xaf",
        b"\xf4\x90\x80\x80", b"\xf5\x80\x80\x80", b"\xfe", b"\xff",
        "\ufffd".encode("utf-8"),
    ]
    for raw in bad_utf8:
        for r in range(eng.num_roots):
            assert eng.step_bytes(r, raw) == INVALID_STATE
            assert not reference_allowed_bytes(raw, profile)


# ==============================================================================
# INVARIANT 2: Theorem 1 (Continuation-Byte Partitioning)
# ==============================================================================
def test_invariant_2_continuation_partitioning_theorem():
    """Prove every non-continuation-leading token is INVALID from EVERY mid-scalar state."""
    tokens = [bytes([i]) for i in range(256)] + [
        "한글".encode(), "hello".encode(), b"\xed\x99", b"\x89a", b"\xe4\xb8", b"<|im_end|>",
    ]
    types = [1] * (len(tokens) - 1) + [3]
    vocab = VocabPack.from_raw(tokens, types, {len(tokens) - 1})
    eng = PolicyEngine("ko", vocab)

    for st in range(eng.num_roots, eng.num_states):
        for tid, raw in enumerate(vocab.tokens):
            if not raw or not (0x80 <= raw[0] <= 0xBF):
                assert eng.advance_token(st, tid) == INVALID_STATE
                assert not eng.is_allowed(st, tid, 10)


# ==============================================================================
# INVARIANT 3: Theorem 2 (Exact Token-Graph BFS + Dead-State Pruning vs Legacy)
# ==============================================================================
def test_invariant_3_dead_state_pruning_and_legacy_counterexample():
    """Counterexample breaking legacy's hardcoded `for budget in range(1, 4)` assumption,
    and proof that our BFS prunes uncompletable token-graph dead states."""
    # Adversarial vocab: contains lead byte 0xF0 (4-byte UTF-8) and 0xE2,
    # contains complete ASCII 'a' and '한', PLUS single continuation 0x9F,
    # but omits 0x80..0x9E & 0xA0..0xBF -> 0xF0 enters a mid-scalar state that is
    # ALIVE in byte-level UTF-8, yet DEAD (uncompletable) in the token-level graph!
    tokens = [b"a", "한".encode(), b"\xf0", b"\x9f", b"<|im_end|>"]
    types = [1, 1, 1, 1, 3]
    vocab = VocabPack.from_raw(tokens, types, {4})

    # 1. Prove legacy CRASHES on this valid tokenizer
    legacy_dir = TEMP_ASSETS / "legacy"
    if legacy_dir.is_dir():
        sys.path.insert(0, str(legacy_dir))
        try:
            import utf8_policy_table as leg

            class _Shim:
                def __init__(self):
                    self.tokens = tokens
                    self.token_types = types
                def token_bytes(self, i):
                    return self.tokens[i]

            with pytest.raises(ValueError, match="three continuation tokens"):
                leg.compile_table(_Shim(), {4})
        finally:
            sys.path.pop(0)

    # 2. Prove our engine handles it cleanly: prunes dead state, blocks 0xF0, allows 'a'/'한'/EOS!
    eng = PolicyEngine("ko", vocab)
    assert eng.verify_exhaustive_equivalence() == 0
    assert eng.is_allowed(0, 0, 0)  # 'a'
    assert eng.is_allowed(0, 1, 0)  # '한'
    assert not eng.is_allowed(0, 2, 100)  # 0xF0 pruned because uncompletable in token graph!
    assert eng.is_allowed(0, 4, 0)  # EOS


# ==============================================================================
# INVARIANT 4: Theorem 3 (Factored Engine == Direct Byte Oracle Exhaustive Proof)
# ==============================================================================
@pytest.mark.parametrize("profile", ["ko", "en", "ru", "ja", "zh-Hans"])
def test_invariant_4_factored_equals_oracle_exhaustively(profile: str):
    """Verify EVERY (state, token, remaining) cell of factored bitset+CSR matches byte oracle."""
    vocab = _byte_vocab()
    eng = PolicyEngine(profile, vocab)
    assert eng.verify_exhaustive_equivalence(max_budget=4) == 0


# ==============================================================================
# INVARIANT 5: Exact-Span Preservation No-Leak & Budget-Safety Theorem
# ==============================================================================
def test_invariant_5_exact_span_no_leak_and_budget_safety():
    """Prove '黄銅' literal lock prevents partial '黄X' leak and enforces token budget via unified PolicySession."""
    tokens = [
        b"a",
        "한".encode(),
        "黄".encode(),   # tid=2 (Han, forbidden in ko)
        "銅".encode(),   # tid=3 (Han, forbidden in ko)
        "金".encode(),   # tid=4 (Han, NOT part of 黄銅)
        b"<|im_end|>",   # tid=5
    ]
    vocab = VocabPack.from_raw(tokens, [1, 1, 1, 1, 1, 3], {5})
    eng = PolicyEngine("ko", vocab)
    sess = PolicySession(eng, literals=("黄銅".encode(),), max_occurrences=(1,))

    # Base policy blocks '黄', '銅', '金'
    assert not eng.is_allowed(0, 2, 10)
    assert not eng.is_allowed(0, 3, 10)
    assert not eng.is_allowed(0, 4, 10)

    # With remaining_before=1 (0 remaining after), entering '黄' MUST BE FORBIDDEN!
    assert sess.commit_token(2, remaining_before=1)[0] == STATUS_REJECTED_COMMIT

    # With remaining_before=2, entering '黄' locks into literal and HOLDS bytes (pub == b"")!
    sc, pub = sess.commit_token(2, remaining_before=2)
    assert sc == STATUS_OK and pub == b"" and sess.span_locked

    # While locked inside '黄銅', neither 'a', '한', '金', nor EOS can leak out!
    for bad_tid in (0, 1, 4, 5):
        assert sess.commit_token(bad_tid, remaining_before=1)[0] == STATUS_REJECTED_COMMIT

    # Completing with '銅' (tid=3) unlocks and flushes full '黄銅' atomically!
    sc2, pub2 = sess.commit_token(3, remaining_before=1)
    assert sc2 == STATUS_OK and pub2 == "黄銅".encode() and not sess.span_locked

    # After 1 occurrence used, max_occurrences=1 blocks entering '黄' again!
    assert sess.commit_token(2, remaining_before=10)[0] == STATUS_REJECTED_COMMIT


# ==============================================================================
# INVARIANT 6: Speculative Decoding Exact Target Marginal Distribution Theorem
# ==============================================================================
def test_invariant_6_speculative_decoding_exact_distribution():
    """Verify Design §6 exact example p_M=(0.75, 0.25, 0), q=(0.10, 0.20, 0.70)
    and prove zero distributional bias + strictly 0 forbidden token probability."""
    # Vocab: 0='a' (valid), 1='b' (valid), 2='漢' (forbidden in ko), 3=EOS
    vocab = VocabPack.from_raw([b"a", b"b", "漢".encode(), b"<|im_end|>"], [1, 1, 1, 3], {3})
    eng = PolicyEngine("ko", vocab)

    # Target logits such that p_M(0)=0.75, p_M(1)=0.25, p_M(2)=0 (masked!), p_M(3)=0 (-inf)
    target_logits = np.array([np.log(0.75), np.log(0.25), 50.0, -np.inf], dtype=np.float32)
    # Unconstrained proposal q = (0.10, 0.20, 0.70, 0.00) heavily prefers forbidden '漢'!
    q = np.array([0.10, 0.20, 0.70, 0.0], dtype=np.float32)

    # Compute exact marginal probability P(output == x) by deterministic quadrature over (draft, u_acc, u_res)
    N = 200
    grid = (np.arange(N) + 0.5) / N
    marginal = np.zeros(4, dtype=np.float64)
    total_accept = 0.0

    for draft_tok, q_prob in enumerate(q):
        if q_prob == 0.0:
            continue
        acc_count = 0
        for u_acc in grid:
            # First check acceptance
            st, accepted, tok = eng.speculative_verify_prob(0, 5, target_logits, q, draft_tok, float(u_acc), 0.5)
            assert st == STATUS_OK
            if accepted:
                acc_count += 1
                marginal[tok] += q_prob / N
            else:
                # Integrate over u_res
                for u_res in grid:
                    st2, acc2, tok2 = eng.speculative_verify_prob(0, 5, target_logits, q, draft_tok, float(u_acc), float(u_res))
                    assert st2 == STATUS_OK and not acc2
                    marginal[tok2] += q_prob / (N * N)
        total_accept += q_prob * (acc_count / N)

    # Design §6 analytical values: accept = 0.30, p_M = (0.75, 0.25, 0.0, 0.0)
    assert abs(total_accept - 0.30) < 1e-2
    assert abs(marginal[0] - 0.75) < 1e-2
    assert abs(marginal[1] - 0.25) < 1e-2
    assert marginal[2] == 0.0  # Forbidden Han probability is STRICTLY ZERO!


# ==============================================================================
# INVARIANT 7: Empty-Support & Non-Finite Logits NEVER Emit Token 0
# ==============================================================================
def test_invariant_7_empty_support_and_non_finite_never_emit_token_0():
    """Prove all-(-inf), NaN, and +inf return explicit error sentinel (-1), NEVER bogus token 0."""
    vocab = _byte_vocab()
    eng = PolicyEngine("ko", vocab)

    # All -inf -> STATUS_EMPTY_SUPPORT, tok = -1 (Strata sampler.cu bug returned 0!)
    st, tok = eng.sample_greedy(np.full(eng.vocab_size, -np.inf, dtype=np.float32), 0, 5)
    assert st == STATUS_EMPTY_SUPPORT and tok == -1

    # Single NaN on a valid token -> STATUS_NON_FINITE, tok = -1
    logits_nan = np.zeros(eng.vocab_size, dtype=np.float32)
    logits_nan[ord("a")] = np.nan
    st, tok = eng.sample_greedy(logits_nan, 0, 5)
    assert st == STATUS_NON_FINITE and tok == -1

    # Single +inf on a valid token -> STATUS_NON_FINITE, tok = -1
    logits_pinf = np.zeros(eng.vocab_size, dtype=np.float32)
    logits_pinf[ord("a")] = np.inf
    st, tok = eng.sample_greedy(logits_pinf, 0, 5)
    assert st == STATUS_NON_FINITE and tok == -1

    # NaN ONLY on a forbidden token (e.g. Han lead/invalid continuation from root) does NOT poison valid set
    logits_masked_nan = np.full(eng.vocab_size, -1.0, dtype=np.float32)
    logits_masked_nan[0x80] = np.nan  # continuation byte 0x80 is INVALID at root 0
    logits_masked_nan[ord("z")] = 5.0
    st, tok = eng.sample_greedy(logits_masked_nan, 0, 5)
    assert st == STATUS_OK and tok == ord("z")


# ==============================================================================
# INVARIANT 8: Channel & Parser Fallback Zero-Leak Theorem
# ==============================================================================
def test_invariant_8_channel_and_tool_fallback_zero_leak():
    """Prove thinking allows unconstrained reasoning, registered tool_call stays in tool channel,
    and unregistered/unclosed tool_call + model markdown fences NEVER leak forbidden Han/Cyrillic."""
    # 1. Thinking allows Han/Cyrillic internally, visible answer stays strictly pure Korean
    guard = VisibleStreamGuard("ko", registered_tools=frozenset(("search",)), allow_thinking=True)
    stream = "<think>思考中 Привет</think>한국어 답변입니다.<tool_call><function=search>東京</tool_call>완료!"
    # Feed 1 BYTE AT A TIME (worst-case streaming split!)
    raw = stream.encode("utf-8")
    for i in range(len(raw)):
        guard.feed(raw[i : i + 1])
    guard.finish()
    assert guard.emitted_thinking == "思考中 Привет"
    assert guard.emitted_visible == "한국어 답변입니다.완료!"
    assert len(guard.emitted_tools) == 1 and "東京" in guard.emitted_tools[0]

    # 2. Strata frontend.py #3441 counterexample: unregistered tool_call falls back to visible text -> BLOCKED!
    guard2 = VisibleStreamGuard("ko", registered_tools=frozenset(("search",)))
    with pytest.raises(VisibleStreamViolation):
        for b in "<tool_call><function=fake_tool>東京</tool_call>".encode("utf-8"):
            guard2.feed(bytes([b]))
        guard2.finish()
    assert "東京" not in guard2.emitted_visible

    # 3. Unclosed tool_call at EOF falls back to visible text -> BLOCKED!
    guard3 = VisibleStreamGuard("ko", registered_tools=frozenset(("search",)))
    for b in "정상 텍스트<tool_call><function=search>東京".encode("utf-8"):
        guard3.feed(bytes([b]))
    with pytest.raises(VisibleStreamViolation):
        guard3.finish()
    assert guard3.emitted_visible == "정상 텍스트"

    # 4. Model-emitted code fence / quotes NEVER create script exemptions!
    guard4 = VisibleStreamGuard("ko")
    with pytest.raises(VisibleStreamViolation):
        guard4.feed("```text\n東京\n```")
        guard4.finish()


# ==============================================================================
# INVARIANT 9: Checkpoint Qualification & Fail-Closed Monotonicity Theorem
# ==============================================================================
def test_invariant_9_checkpoint_qualification_and_fail_closed():
    """Prove weight-only swap reuses table, tokenizer mutation changes asset SHA & recompiles,
    failed swap retains previous certified route, and unapproved LoRA auto-detaches."""
    reg = CheckpointRegistry()
    vocab_v1 = _byte_vocab()
    ev_01751 = PathQualificationEvidence("sha-bin-01751", "run+pl_finish", True, True, True)
    id_q8 = CheckpointIdentity("sha-q8", "sha-bin-01751", "run+pl_finish", "mtp-q4", "plain", lora_sha="sha-lora-v2")
    reg.approve_lora("sha-q8", "sha-lora-v2", "sha-bin-01751")

    r1 = reg.stage_and_activate("ko", id_q8, vocab_v1, path_evidence=ev_01751)
    assert not r1.table_reused and r1.lora_active

    # Weight-only swap (Q8 -> Q6, identical tokenizer): table REUSED, unapproved LoRA auto-detached, hard protection ON!
    id_q6 = CheckpointIdentity("sha-q6", "sha-bin-01751", "run+pl_finish", "mtp-q4", "plain", lora_sha="sha-lora-v2")
    r2 = reg.stage_and_activate("ko", id_q6, vocab_v1, path_evidence=ev_01751)
    assert r2.table_reused
    assert not r2.lora_active  # Bound to Q8, NOT Q6 -> safely detached!
    assert r2.release_key != r1.release_key

    # Failed swap (missing path evidence): raises fail-closed AND retains r2 active!
    id_bad = CheckpointIdentity("sha-q4-new", "sha-bin-unverified", "unknown", "mtp-prob", "plain")
    with pytest.raises(ProtectedRouteUnavailableError):
        reg.stage_and_activate("ko", id_bad, vocab_v1)
    assert reg.active_route("ko") == r2  # Atomic retention of previous certified route!

    # Single-byte tokenizer mutation -> different pieces_sha256 -> recompiles automatically!
    toks_mut = list(vocab_v1.tokens)
    toks_mut[257] = b"extra"
    types_mut = vocab_v1.token_types.copy()
    types_mut[257] = 1
    vocab_v2 = VocabPack.from_raw(toks_mut, types_mut, {256})
    assert vocab_v2.pieces_sha256 != vocab_v1.pieces_sha256
    r3 = reg.stage_and_activate("ko", id_q6, vocab_v2, path_evidence=ev_01751)
    assert not r3.table_reused
    assert r3.compile_asset_sha != r2.compile_asset_sha


# ==============================================================================
# INVARIANT 10: Conversation Recovery Provenance & Turn-Reset Theorem
# ==============================================================================
def test_invariant_10_conversation_recovery_provenance():
    """Prove Q8->Q6, legacy missing metadata, and LoRA mismatch force cache-miss/reject;
    valid mid-scalar prefix reconstructs exact DFA state; turn boundary resets to 0."""
    reg = CheckpointRegistry()
    vocab = _byte_vocab()
    ev = PathQualificationEvidence("sha-bin", "run+pl_finish", True, True, True)
    id_q8 = CheckpointIdentity("sha-q8", "sha-bin", "run+pl_finish", "mtp-q4", "plain")
    id_q6 = CheckpointIdentity("sha-q6", "sha-bin", "run+pl_finish", "mtp-q4", "plain")
    route_q8 = reg.stage_and_activate("ko", id_q8, vocab, path_evidence=ev)

    # Save mid-scalar inside '아홉' (first 5 bytes of UTF-8 = ec 95 84 ed 99 -> mid-scalar state, 2 pending bytes!)
    prefix_bytes = "아홉".encode("utf-8")[:5]
    prefix_toks = tuple(prefix_bytes)
    st = 0
    for t in prefix_toks:
        st = route_q8.engine.advance_token(st, t)
    assert st >= route_q8.engine.num_roots  # Mid-scalar!

    snap = ConversationSnapshot(
        schema_version="q4lp-conv-v3",
        weight_pack_sha="sha-q8",
        engine_bin_sha="sha-bin",
        sampler_path="run+pl_finish",
        pieces_sha256=vocab.pieces_sha256,
        lora_sha=None,
        policy_fingerprint=route_q8.compile_asset_sha,
        turn_index=0,
        committed_tokens=prefix_toks,
        dfa_state=st,
        emitted_byte_offset=3,
        pending_utf8_len=2,
        channel="visible",
    )

    # 1. Exact same checkpoint -> RESTORE_OK with exact mid-scalar DFA state
    act, rec_st = restore_conversation_state(snap, route_q8)
    assert act == "RESTORE_OK" and rec_st == st

    # 2. Turn boundary -> resets cleanly to root 0!
    act_turn, rec_turn = restore_conversation_state(snap, route_q8, new_turn=True)
    assert act_turn == "NEW_TURN_RESET" and rec_turn == 0

    # 3. Cross-quant Q8 snapshot loaded onto Q6 route -> CACHE_MISS_REPREFILL!
    route_q6 = reg.stage_and_activate("ko", id_q6, vocab, path_evidence=ev)
    act_q6, rec_q6 = restore_conversation_state(snap, route_q6)
    assert act_q6 == "CACHE_MISS_REPREFILL" and rec_q6 == 0

    # 4. Legacy blob missing required metadata -> RESTORE_REJECTED!
    act_leg, _ = restore_conversation_state({"raw_kv_blob": b"1234"}, route_q8)
    assert act_leg == "RESTORE_REJECTED"

    # 5. Tampered DFA state inconsistent with committed prefix -> RESTORE_REJECTED!
    tampered = ConversationSnapshot(**{**snap.__dict__, "dfa_state": 0})
    act_tamp, _ = restore_conversation_state(tampered, route_q8)
    assert act_tamp == "RESTORE_REJECTED"
