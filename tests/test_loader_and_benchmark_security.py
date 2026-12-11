from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from benchmarks._endpoint import load_api_key, validate_base_url
from benchmarks.live_audit import post_chat
from qwen4_lang_policy import PolicyEngine, VocabPack
from qwen4_lang_policy.engine import _get_lib
from qwen4_lang_policy.serving import deployed_policy_sha256
import release


@pytest.fixture(scope="module")
def compiled():
    vocab = VocabPack.from_raw([b"a", b"\xed\x95", b"\x9c", b"<|im_end|>"], [1, 6, 6, 3], [3])
    return PolicyEngine("ko", vocab), vocab


def _seal(payload: bytes | bytearray) -> bytes:
    checksum = 14695981039346656037
    for byte in payload:
        checksum = ((checksum ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return bytes(payload) + struct.pack("<Q", checksum)


@pytest.mark.parametrize("case", [
    "vocab count above cap", "edge count above cap", "truncated section", "trailing bytes",
    "root offset", "token offset", "root state", "mid state", "edge token",
    "edge state", "root padding", "target padding", "EOS id",
])
def test_native_parser_rejects_invalid_sections(compiled, case):
    engine, _ = compiled
    payload = bytearray(engine.serialize()[:-8])
    vocab, eos_n, root_edges, mid_edges, token_bytes, _, roots, states, _, _ = struct.unpack_from("<6I4H", payload, 8)
    assert root_edges > 0 and mid_edges > 0
    root_trans = 40 + eos_n * 4 + states * 2
    mid_trans = root_trans + roots * 512
    masks = mid_trans + (states - roots) * 128
    root_offsets = masks + (roots + 1) * engine.bit_words * 8
    token_offsets = len(payload) - vocab - token_bytes - (vocab + 1) * 4
    first_edge = root_offsets + (roots + 1) * 4
    edits = {
        "vocab count above cap": ("<I", 8, 2_000_001),
        "edge count above cap": ("<I", 16, 16_000_001),
        "root offset": ("<I", root_offsets + 4, root_edges + 1),
        "token offset": ("<I", token_offsets + 4, token_bytes + 1),
        "root state": ("<H", root_trans, states),
        "mid state": ("<H", mid_trans, states),
        "edge token": ("<I", first_edge, vocab),
        "edge state": ("<H", first_edge + 4, states),
        "root padding": ("<Q", masks, 1 << vocab),
        "target padding": ("<Q", masks + roots * engine.bit_words * 8, 1 << vocab),
        "EOS id": ("<I", 40, vocab),
    }
    if case == "truncated section":
        del payload[-1:]
    elif case == "trailing bytes":
        payload.extend(b"\0")
    else:
        fmt, offset, value = edits[case]
        struct.pack_into(fmt, payload, offset, value)

    blob = _seal(payload)
    buf = (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob)
    lib = _get_lib()
    handle = lib.q4lp_deserialize(buf, len(blob))
    try:
        assert handle is None
    finally:
        lib.q4lp_free(handle)


@pytest.mark.parametrize("profile", ["ko", "ja", "ru-strict-script"])
def test_policy_roundtrip_is_bit_identical(compiled, profile):
    _, vocab = compiled
    engine = PolicyEngine(profile, vocab)
    blob = engine.serialize()
    digest = hashlib.sha256(blob).hexdigest()
    restored = PolicyEngine.from_serialized(
        blob, profile, vocab, expected_sha256=digest,
        expected_tokenizer_fingerprint=vocab.tokenizer_fingerprint,
    )
    assert restored.serialize() == blob


def test_explicit_policy_identity_mismatch(compiled):
    engine, vocab = compiled
    blob = engine.serialize()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        PolicyEngine.from_serialized(blob, "ko", vocab, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="tokenizer fingerprint mismatch"):
        PolicyEngine.from_serialized(blob, "ko", vocab, expected_tokenizer_fingerprint="0" * 64)
    other = VocabPack.from_raw([b"b", *vocab.tokens[1:]], [1, 6, 6, 3], [3])
    with pytest.raises(ValueError, match="tokenizer pieces"):
        PolicyEngine.from_serialized(blob, "ko", other, expected_tokenizer_fingerprint=other.tokenizer_fingerprint)


class Tokenizer:
    def __init__(self, first: str):
        self.tokens = [first, "<|im_end|>", "z"]
        self.token_types = [1, 3, 1]


class DifferentDecodedBytes(Tokenizer):
    def token_bytes(self, token_id: int) -> bytes:
        return b"b" if token_id == 0 else self.tokens[token_id].encode()


def test_release_and_serving_use_recorded_identity(tmp_path, monkeypatch):
    pack = tmp_path / "pack"
    pack.mkdir()
    tokenizer = Tokenizer("a")
    (pack / "vocab.json").write_text(json.dumps({text: i for i, text in enumerate(tokenizer.tokens)}))
    (pack / "token_type.json").write_text(json.dumps(tokenizer.token_types))
    vocab = release.load_pack_vocab(pack)

    tables = tmp_path / "tables"
    tables.mkdir()
    path = tables / "ko.q4lp"
    blob = PolicyEngine("ko", vocab).serialize()
    path.write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()
    meta = {
        "pack": str(pack), "vocab_size": len(vocab.tokens), "pieces_sha256": vocab.pieces_sha256,
        "control_schema_sha256": vocab.control_schema_sha256, "eos_ids": list(vocab.eos_ids),
        "tokenizer_fingerprint": vocab.tokenizer_fingerprint,
        "tables": {"ko": {"file": path.name, "sha256": sha}},
    }
    manifest = tmp_path / "runtime.json"
    manifest.write_text(json.dumps(meta))
    state = tmp_path / "policy-state"
    state.write_text("off\n")
    enable = ["enable", "--runtime", str(tmp_path)]
    monkeypatch.setenv("STRATA_Q4LP_DIR", str(tables))

    assert deployed_policy_sha256("ko", tokenizer) == sha
    assert PolicyEngine.from_file(path, "ko", vocab).serialize() == blob
    with pytest.raises(ValueError, match="tokenizer mismatch"):
        deployed_policy_sha256("ko", Tokenizer("b"))
    with pytest.raises(ValueError, match="tokenizer mismatch"):
        deployed_policy_sha256("ko", DifferentDecodedBytes("a"))

    path.write_bytes(PolicyEngine("en", vocab).serialize())
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        PolicyEngine.from_file(path, "ko", vocab)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        release.main(enable)

    path.write_bytes(blob)
    meta["tokenizer_fingerprint"] = "0" * 64
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="tokenizer mismatch"):
        release.main(enable)
    assert state.read_text() == "off\n"

    del meta["tokenizer_fingerprint"]  # Older manifests carry both component fingerprints.
    manifest.write_text(json.dumps(meta))
    assert deployed_policy_sha256("ko", tokenizer) == sha
    assert release.main(enable) == 0
    assert state.read_text() == "auto\n"


def test_native_bridge_checks_the_bytes_it_loads(tmp_path):
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("cl")
    if cxx is None:
        pytest.skip("C++20 compiler not available on PATH")
    src = Path(__file__).with_name("cpp_strata_barrier_harness.cpp").resolve()
    exe = tmp_path / "q4lp_bridge.exe"
    if Path(cxx).stem.lower() == "cl":
        flags = ["/nologo", "/std:c++20", "/EHsc", "/O2", str(src), f"/Fe:{exe}"]
    else:
        flags = ["-std=c++20", "-O2", str(src), "-o", str(exe)]
    subprocess.run([cxx, *flags], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "runtime.json").write_text("{}")
    path = tmp_path / "ko.q4lp"
    vocab = VocabPack.from_strata_tokens(["a", "<|im_end|>", "z"], [1, 3, 1])
    blob = PolicyEngine("ko", vocab).serialize()
    path.write_bytes(blob)
    command = [str(exe), str(path)]
    digest = hashlib.sha256(blob).hexdigest()
    subprocess.run([*command, digest], check=True, capture_output=True)
    for invalid_digest in ("0" * 64, ""):
        result = subprocess.run([*command, invalid_digest], capture_output=True)
        assert result.returncode == 1
        assert b"SHA-256" in result.stderr


@pytest.mark.parametrize("url", [
    "http://example.test:18086", "http://127.0.0.2", "http://[::1]extra",
    "https://user:pass@example.test", "http://user@127.0.0.1", "https://example.test\\@localhost",
])
def test_audit_rejects_invalid_endpoints(url):
    with pytest.raises(ValueError):
        validate_base_url(url)
    with pytest.raises(ValueError):
        post_chat(url, "test-key", {})


def test_audit_credentials_require_explicit_remote_binding(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "generic-key")
    monkeypatch.setenv("BENCHMARK_TARGET_KEY", "target-key")
    env_file = tmp_path / "audit.env"
    env_file.write_text("STRATA_API_KEY=local-key\n")
    remote = "https://example.test"
    assert load_api_key(remote, str(env_file), None) == ""
    assert load_api_key(remote, str(env_file), "BENCHMARK_TARGET_KEY") == "target-key"
    for host in ("localhost", "127.0.0.1", "[::1]"):
        assert load_api_key(f"http://{host}:18086", str(env_file), None) == "local-key"
