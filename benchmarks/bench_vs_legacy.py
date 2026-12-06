"""Honest, matched CPU microbenchmark: Legacy qwen38-fn-ko-output vs New Qwen4 Factored C++20/AVX2 Engine.

Reports matched root-vs-root and mid-vs-mid workloads, warm compile, factored mask bytes vs
full resident bytes (including token storage + EOS flags), with zero extrapolated claims.
"""
from __future__ import annotations
import os
from pathlib import Path
import sys
import time
import numpy as np
from qwen4_lang_policy import PolicyEngine, VocabPack, build_cp_class_table, load_ucd

TEMP_ASSETS = Path(os.environ.get("QWEN4_ASSETS_DIR", ""))


def main() -> None:
    vocab = VocabPack.from_qwen4_tiktoken(TEMP_ASSETS / "tiktoken.model", TEMP_ASSETS / "tokenizer_config.json")
    load_ucd()
    sys.path.insert(0, str(TEMP_ASSETS / "legacy"))
    import utf8_policy_table as leg

    class _LegTok:
        tokens = vocab.tokens
        token_types = vocab.token_types.tolist()
        def token_bytes(self, i: int) -> bytes: return self.tokens[i]

    # 1. Compile time (warm UCD / fresh DFA + 248,320-token table)
    leg.utf8_states.cache_clear()
    t0 = time.perf_counter()
    leg_rows = leg.utf8_states()
    leg_payload, _ = leg.compile_table(_LegTok(), set(vocab.eos_ids))
    leg_compile_ms = (time.perf_counter() - t0) * 1000.0

    build_cp_class_table.cache_clear()
    t1 = time.perf_counter()
    eng = PolicyEngine("ko", vocab)
    new_compile_ms = (time.perf_counter() - t1) * 1000.0
    new_blob = eng.serialize()

    # 2. Matched per-step greedy latency (same 500 iterations + warmup, both root AND mid-scalar)
    rng = np.random.default_rng(42)
    logits = rng.normal(size=len(vocab.tokens)).astype(np.float32)
    off_table = 20 + 4 * len(vocab.eos_ids)
    leg_root_row = np.frombuffer(leg_payload, dtype=np.uint8, offset=off_table, count=len(vocab.tokens))
    leg_root_bias = np.where(leg_root_row == 255, -np.inf, 0.0).astype(np.float32)
    leg_mid_st = int(leg_root_row[32481])  # ed99 ('홉' prefix)
    leg_mid_row = np.frombuffer(leg_payload, dtype=np.uint8, offset=off_table + leg_mid_st * len(vocab.tokens), count=len(vocab.tokens))
    leg_mid_bias = np.where(leg_mid_row == 255, -np.inf, 0.0).astype(np.float32)

    new_mid_st = eng.advance_token(0, 32481)

    # Warmup
    for _ in range(50):
        np.argmax(logits + leg_root_bias); np.argmax(logits + leg_mid_bias)
        eng.sample_greedy(logits, 0, 5); eng.sample_greedy(logits, new_mid_st, 5)

    N = 500
    t = time.perf_counter()
    for _ in range(N): np.argmax(logits + leg_root_bias)
    leg_root_us = (time.perf_counter() - t) * 1e6 / N

    t = time.perf_counter()
    for _ in range(N): np.argmax(logits + leg_mid_bias)
    leg_mid_us = (time.perf_counter() - t) * 1e6 / N

    t = time.perf_counter()
    for _ in range(N): eng.sample_greedy(logits, 0, 5)
    new_root_us = (time.perf_counter() - t) * 1e6 / N

    t = time.perf_counter()
    for _ in range(N): eng.sample_greedy(logits, new_mid_st, 5)
    new_mid_us = (time.perf_counter() - t) * 1e6 / N

    print("=== MATCHED CPU MICROBENCHMARK (Real Qwen4 248,320-token Vocab) ===")
    print(f"Compile time (warm UCD):    Legacy(34st Han-only) = {leg_compile_ms:7.2f} ms | New({eng.num_states}st UCD17) = {new_compile_ms:5.2f} ms ({leg_compile_ms/new_compile_ms:.1f}x faster)")
    print(f"Factored mask table bytes:  Legacy dense next     = {len(leg_payload)/1024:7.1f} KiB | New factored mask = {eng.runtime_bytes/1024:5.1f} KiB ({len(leg_payload)/eng.runtime_bytes:.1f}x smaller)")
    print(f"Self-contained v3 artifact: Legacy dense table    = {len(leg_payload)/1024:7.1f} KiB | New full+vocab+crc= {len(new_blob)/1024:5.1f} KiB ({len(leg_payload)/len(new_blob):.1f}x smaller)")
    print(f"Total C++ resident bytes:   New(masks+vocab+eos)  = {eng.total_resident_bytes/1024:7.1f} KiB (GPU-only masks need {eng.runtime_bytes/1024:.1f} KiB)")
    print(f"Greedy root step (N={N}):   Legacy(np+bias)       = {leg_root_us:7.1f} us  | New(AVX2+NaN chk) = {new_root_us:5.1f} us  ({leg_root_us/new_root_us:.2f}x)")
    print(f"Greedy mid  step (N={N}):   Legacy(np+bias)       = {leg_mid_us:7.1f} us  | New(CSR 163 tok)  = {new_mid_us:5.2f} us  ({leg_mid_us/new_mid_us:.1f}x)")


if __name__ == "__main__":
    main()
