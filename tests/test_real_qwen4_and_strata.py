"""Integration tests against the REAL Qwen4 248,320-token vocabulary and Strata 0.1.75.1 (209be8e612)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pytest

from qwen4_lang_policy import (
    INVALID_STATE,
    STATUS_OK,
    CheckpointIdentity,
    CheckpointRegistry,
    PathQualificationEvidence,
    PolicyEngine,
    VocabPack,
    patch_strata_01751,
)

import os

TEMP_ASSETS = Path(os.environ.get("QWEN4_ASSETS_DIR", ""))
QWEN4_TIKTOKEN = TEMP_ASSETS / "tiktoken.model" if str(TEMP_ASSETS) else Path("__missing__")
QWEN4_TOK_CFG = TEMP_ASSETS / "tokenizer_config.json" if str(TEMP_ASSETS) else Path("__missing__")
STRATA_ROOT = TEMP_ASSETS / "strata" if str(TEMP_ASSETS) else Path("__missing__")

_HAS_QWEN4_TOK = QWEN4_TIKTOKEN.is_file() and QWEN4_TOK_CFG.is_file()
_HAS_STRATA = STRATA_ROOT.is_dir()


@pytest.fixture(scope="module")
def qwen4_vocab() -> VocabPack:
    if not _HAS_QWEN4_TOK:
        pytest.skip("Real Qwen4 tiktoken.model not cached locally")
    return VocabPack.from_qwen4_tiktoken(QWEN4_TIKTOKEN, QWEN4_TOK_CFG)


@pytest.mark.skipif(not _HAS_QWEN4_TOK, reason="Real Qwen4 tokenizer not cached")
def test_real_qwen4_token231_and_token238_context_sensitivity(qwen4_vocab: VocabPack):
    """Verify actual Qwen4 token IDs 231 (0x89) and 238 (0x90) from Design §3 & §11."""
    assert len(qwen4_vocab.tokens) == 248320
    assert qwen4_vocab.tokens[231] == b"\x89"
    assert qwen4_vocab.tokens[238] == b"\x90"
    assert qwen4_vocab.tokens[32481] == b"\xed\x99"
    assert qwen4_vocab.tokens[95724] == b"\xe4\xb8"
    assert qwen4_vocab.tokens[128] == b"\xc4"
    assert qwen4_vocab.tokens[140] == b"\xd0"

    eng_ko = PolicyEngine("ko", qwen4_vocab)
    assert eng_ko.num_states > 63
    assert eng_ko.cont_token_count == 163

    # Token 231 (0x89) valid after 32481 ('ed99' -> '홉'), INVALID after 95724 ('e4b8' -> '三')
    st_ed99 = eng_ko.advance_token(0, 32481)
    assert st_ed99 >= eng_ko.num_roots
    assert eng_ko.is_allowed(st_ed99, 231, 0)
    assert eng_ko.advance_token(st_ed99, 231) == 1
    assert eng_ko.advance_token(0, 95724) == INVALID_STATE

    # Token 238 (0x90) valid after 128 ('c4' -> 'Đ') in Latin-primary en, FORBIDDEN in ascii_latin_only ko/ru!
    assert eng_ko.advance_token(0, 128) == INVALID_STATE
    assert eng_ko.advance_token(0, 140) == INVALID_STATE
    eng_en = PolicyEngine("en", qwen4_vocab)
    st_c4_en = eng_en.advance_token(0, 128)
    assert st_c4_en >= eng_en.num_roots
    assert eng_en.is_allowed(st_c4_en, 238, 0)
    assert eng_en.advance_token(st_c4_en, 238) == 1

    # In Russian profile, 128 ('c4') is forbidden (ascii_latin_only), 140 ('d0') + 238 ('90') -> 'А' lands on Cyrillic base root (2)!
    eng_ru = PolicyEngine("ru", qwen4_vocab)
    assert eng_ru.advance_token(0, 128) == INVALID_STATE
    st_d0 = eng_ru.advance_token(0, 140)
    assert st_d0 >= eng_ru.num_roots
    assert eng_ru.is_allowed(st_d0, 238, 0)
    assert eng_ru.advance_token(st_d0, 238) == 2  # Cyrillic base root!


@pytest.mark.skipif(not _HAS_QWEN4_TOK, reason="Real Qwen4 tokenizer not cached")
def test_real_qwen4_exhaustive_143m_cells_and_checkpoint_swap(qwen4_vocab: VocabPack):
    """Exhaustively prove 143M+ cells on real Qwen4 vocab and verify Q8->Q6 checkpoint swap."""
    reg = CheckpointRegistry()
    ev = PathQualificationEvidence("ee4d4eb86eec", "run+pl_finish+slot_row_draw", True, True, True)
    id_q8 = CheckpointIdentity("node-a-ud-q8-k-xl", "ee4d4eb86eec", "run+pl_finish+slot_row_draw", "mtp-q4-head", "plain")
    id_q6 = CheckpointIdentity("node-b-ud-q6-k-xl", "ee4d4eb86eec", "run+pl_finish+slot_row_draw", "mtp-q4-head", "plain")

    r_q8 = reg.stage_and_activate("ko", id_q8, qwen4_vocab, path_evidence=ev, exhaustive_check=True)
    assert not r_q8.table_reused and r_q8.exhaustive_verified
    assert r_q8.engine.runtime_bytes < 200_000

    # Q8 -> Q6 weight swap reuses verified table and keeps Han+Cyrillic blocked!
    r_q6 = reg.stage_and_activate("ko", id_q6, qwen4_vocab, path_evidence=ev)
    assert r_q6.table_reused and r_q6.exhaustive_verified
    assert r_q6.compile_asset_sha == r_q8.compile_asset_sha
    assert r_q6.release_key != r_q8.release_key

    # Synthetic logit induction: '三' and 'А' set to +100.0 -> greedy picks safe Korean token '한'!
    logits = np.full(len(qwen4_vocab.tokens), -5.0, dtype=np.float32)
    target_tok = "한".encode()
    found_target = False
    for tid, raw in enumerate(qwen4_vocab.tokens):
        if raw in ("三".encode(), "А".encode(), "漢".encode()):
            logits[tid] = 100.0
        elif raw == target_tok:
            logits[tid] = 10.0
            found_target = True
    assert found_target
    sc, chosen = r_q6.engine.sample_greedy(logits, 0, 5)
    assert sc == STATUS_OK
    assert qwen4_vocab.tokens[chosen] == target_tok
    # Verify AVX2 == scalar on real 248,320 vocab!
    assert r_q6.engine.sample_greedy(logits, 0, 5, scalar=True) == (sc, chosen)


@pytest.mark.skipif(not _HAS_STRATA, reason="Real Strata 0.1.75.1 checkout not cached")
def test_real_strata_01751_executable_patch_hooks():
    """Verify unified patcher injects REAL executable 5-file zero-copy GPU C++/CUDA/Python enforcement hooks."""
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
    assert "q4lp_mask_head_logits_gpu(" in patched["engine/src/core/verify.cpp"]
    assert "q4lp_sentinel_guard_and_reset_gpu(" in patched["engine/src/core/verify.cpp"]
    assert "qwen4::strata_bridge::commit_barrier(*q4lp_active_policy" in patched["engine/src/program/generate.cpp"]
    assert "qwen4::strata_bridge::detect_turn_initial_channel(" in patched["engine/src/program/generate.cpp"]
    assert "qwen4::strata_bridge::parse_lang_allow_checked(" in patched["engine/src/program/generate.cpp"]
    assert "qwen4::strata_bridge::get_normal_byte_bits_u32(*q4lp_win->policy)" in patched["engine/src/core/verify.cpp"]
    assert "def _q4lp_admit_and_guard(" in patched["terminal/serve/server.py"]
    assert "sealed mode is unsupported on Strata Service.run path" in patched["terminal/serve/server.py"]
    assert "_qguard.feed_typed_visible(_qp.text)" in patched["terminal/serve/server.py"]
    assert "_strata_lang_turn_tok" in patched["terminal/serve/server.py"]
    assert "X-Strata-Lang-Policy" in patched["terminal/serve/server.py"]
    # v0.4.1 GENI handshake + downgrade reset + admission after _note_unreadable_tool_images & before encode_prompt
    gen_src = patched["engine/src/program/generate.cpp"]
    srv_src = patched["terminal/serve/server.py"]
    assert "INFO logit_bias=1 q4lp_geni=1 " in gen_src
    assert "if (geni || req_prefill_only" not in gen_src
    assert 'fields["q4lp_geni"] = 0' in srv_src
    assert 'info.pop("q4lp_geni", None)' in srv_src
    assert "image_input_certified=_img_ok" in srv_src
    assert "uncertified multimodal image path cannot run with active lang_profile" in srv_src
    pos_note = srv_src.index("fetched = self._note_unreadable_tool_images(messages, cancel)")
    pos_admit = srv_src.index("_qplan, _qguard = _q4lp_admit_and_guard(")
    pos_enc = srv_src.index("ids = encoded_ids = self.encode_prompt(messages, tools, kwargs)")
    assert pos_note < pos_admit < pos_enc
