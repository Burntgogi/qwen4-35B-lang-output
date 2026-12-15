"""Isolated release manager for Qwen4 Language Policy on Strata 0.1.75.1 - 0.1.77."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

from qwen4_lang_policy import PROFILES, PolicyEngine, VocabPack, patch_strata_01751
from qwen4_lang_policy.engine import (
    check_manifest_tokenizer, manifest_policy_sha256, manifest_tokenizer_size, read_policy_blob, read_policy_manifest,
)

HERE = Path(__file__).resolve().parent
DEFAULT_PROFILES = ("ko", "ko-cjk", "en", "de", "ru", "ja", "zh-Hans", "zh-Hant")
STATE_ENV = "STRATA_LANG_POLICY_STATE"
DIR_ENV = "STRATA_Q4LP_DIR"
MTHR_ENV = "STRATA_Q4LP_MTHR"
COMMIT_RE = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _export_git_head(checkout: Path, dest: Path) -> str:
    git = ["git", "--no-replace-objects"]
    head = subprocess.check_output([*git, "rev-parse", "--verify", "HEAD^{commit}"], cwd=checkout, text=True).strip()
    if not COMMIT_RE.fullmatch(head):
        raise ValueError(f"invalid Strata git HEAD: {head!r}")
    dest.mkdir(parents=True)
    with tempfile.TemporaryFile() as buf:
        subprocess.run([*git, "archive", "--format=tar", head], cwd=checkout, stdout=buf, check=True)
        buf.seek(0)
        with tarfile.open(fileobj=buf) as tar:
            members = tar.getmembers()
            for m in members:
                if not (m.isfile() or m.isdir()):
                    raise tarfile.FilterError(f"rejected archive entry: {m.name!r}")
            tar.extractall(dest, members=members, filter="data")
    return head


def load_pack_vocab(pack_dir: Path, vocab_size: int = 0) -> VocabPack:
    """Load vocabulary from Strata pack/tokenizer (tiktoken.model, vocab.json+token_type.json, or HF tokenizer.json)."""
    if (pack_dir / "tiktoken.model").is_file() and (pack_dir / "tokenizer_config.json").is_file():
        return VocabPack.from_qwen4_tiktoken(pack_dir / "tiktoken.model", pack_dir / "tokenizer_config.json")
    tok_dir = pack_dir / "tokenizer" if (pack_dir / "tokenizer").is_dir() else pack_dir
    if (tok_dir / "tiktoken.model").is_file() and (tok_dir / "tokenizer_config.json").is_file():
        return VocabPack.from_qwen4_tiktoken(tok_dir / "tiktoken.model", tok_dir / "tokenizer_config.json")
    # GPT-2 byte-level BPE inverse map (standard Qwen / Strata byte encoding)
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    bdec = {chr(c): b for b, c in zip(bs, cs)}

    if (tok_dir / "vocab.json").is_file() and (tok_dir / "token_type.json").is_file():
        vocab_json = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8-sig"))
        kinds = json.loads((tok_dir / "token_type.json").read_text(encoding="utf-8-sig"))
        tokens = [""] * max(len(vocab_json), vocab_size)
        for text, idx in vocab_json.items():
            tokens[idx] = text
        return VocabPack.from_strata_tokens(tokens, kinds)

    if (tok_dir / "tokenizer.json").is_file():
        tj = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8-sig"))
        model_vocab: dict[str, int] = tj.get("model", {}).get("vocab", {})
        added = tj.get("added_tokens", [])
        max_id = max(
            [max(model_vocab.values(), default=-1)] + [int(t["id"]) for t in added if "id" in t]
        )
        n = max(max_id + 1, vocab_size)
        tokens = [b""] * n
        kinds = [5] * n
        ctrl = {}
        for text, idx in model_vocab.items():
            idx = int(idx)
            tokens[idx] = bytes(bdec[ch] for ch in text) if all(ch in bdec for ch in text) else text.encode("utf-8")
            kinds[idx] = 1
        for entry in added:
            idx = int(entry["id"])
            content = str(entry["content"])
            if entry.get("special", False):
                tokens[idx] = content.encode("utf-8")
                kinds[idx] = 3
                ctrl[idx] = content
            else:
                tokens[idx] = content.encode("utf-8")
                kinds[idx] = 1
    else:
        raise FileNotFoundError(f"no supported tokenizer files found under {tok_dir}")
    eos = [i for i, t in ctrl.items() if t in ("<|endoftext|>", "<|im_end|>")]
    if not eos:
        raise ValueError("could not locate EOS control tokens in pack")
    return VocabPack.from_raw(tokens, kinds, eos, ctrl)


def cmd_prepare(args: argparse.Namespace) -> int:
    runtime = args.runtime.resolve()
    if runtime.exists():
        raise ValueError(f"runtime already exists: {runtime}")
    strata_src = args.strata.resolve(strict=True)
    pack_dir = args.pack.resolve(strict=True)
    profiles = tuple(args.profiles.split(",")) if args.profiles else DEFAULT_PROFILES
    runtime.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".q4lp-stage-", dir=runtime.parent) as tmp:
        staged = Path(tmp) / "runtime"
        src = staged / "source"
        staged.mkdir(mode=0o700)
        commit = _export_git_head(strata_src, src)

        # Apply full 5-file zero-copy GPU Strata 0.1.75.1 patch + copy native headers & Python package
        patched = patch_strata_01751(src)
        for rel, content in patched.items():
            (src / rel).write_text(content, encoding="utf-8", newline="\n")
        for hdr in ("qwen4_policy.hpp", "qwen4_strata_bridge.hpp"):
            shutil.copyfile(HERE / "native" / hdr, src / "engine/src/core" / hdr)
            shutil.copyfile(HERE / "native" / hdr, src / "engine/src/program" / hdr)
        shutil.copyfile(HERE / "native/qwen4_gpu_mask.cuh", src / "engine/src/kernels/cuda/qwen4_gpu_mask.cuh")
        shutil.copytree(HERE / "qwen4_lang_policy", src / "terminal/qwen4_lang_policy")
        shutil.copytree(HERE / "assets/ucd17", src / "terminal/assets/ucd17")

        # Compile verified .q4lp tables for requested profiles
        vocab = load_pack_vocab(pack_dir, vocab_size=int(getattr(args, "vocab_size", 0) or 0))
        tables_dir = staged / "tables"
        tables_dir.mkdir()
        manifest_tables: dict[str, dict] = {}
        for prof in profiles:
            eng = PolicyEngine(prof, vocab)
            blob = eng.serialize()
            out_file = tables_dir / f"{prof}.q4lp"
            out_file.write_bytes(blob)
            manifest_tables[prof] = {
                "file": out_file.name,
                "sha256": hashlib.sha256(blob).hexdigest(),
                "profile_version": PROFILES[prof].version,
                "asset_fingerprint": eng.compile_asset_fingerprint,
                "states": eng.num_states,
                "mask_bytes": eng.runtime_bytes,
            }

        meta = {
            "upstream_commit": commit,
            "pack": str(pack_dir),
            "vocab_size": len(vocab.tokens),
            "pieces_sha256": vocab.pieces_sha256,
            "control_schema_sha256": vocab.control_schema_sha256,
            "tokenizer_fingerprint": vocab.tokenizer_fingerprint,
            "eos_ids": list(vocab.eos_ids),
            "tables": manifest_tables,
        }
        _write_atomic(staged / "runtime.json", (json.dumps(meta, indent=2) + "\n").encode("utf-8"))
        _write_atomic(staged / "policy-state", b"off\n")  # Safe default: starts OFF!
        staged.rename(runtime)
    print(runtime)
    return 0


def _verify_runtime(runtime: Path) -> None:
    tables_dir = runtime / "tables"
    meta = read_policy_manifest(tables_dir)
    if meta is None:
        raise ValueError("invalid runtime: missing runtime.json")
    size = manifest_tokenizer_size(meta)
    if size is not None:
        pack = meta.get("pack")
        if not isinstance(pack, str) or not pack:
            raise ValueError("missing tokenizer pack in runtime manifest")
        check_manifest_tokenizer(meta, load_pack_vocab(Path(pack), vocab_size=size))
    if "tables" in meta:
        tables = meta["tables"]
        if not isinstance(tables, dict) or not tables:
            raise ValueError("invalid Q4LP manifest tables")
        for profile in tables:
            if profile not in PROFILES:
                raise ValueError(f"unknown Q4LP manifest profile {profile!r}")
            filename = f"{profile}.q4lp"
            expected = manifest_policy_sha256(meta, profile, filename)
            if hashlib.sha256(read_policy_blob(tables_dir / filename)).hexdigest() != expected:
                raise ValueError(f"Q4LP policy SHA-256 mismatch for {profile!r}")


def cmd_policy(args: argparse.Namespace) -> int:
    runtime = args.runtime.resolve(strict=True)
    if not (runtime / "runtime.json").is_file():
        raise ValueError("invalid runtime: missing runtime.json")
    if args.action == "enable":
        _verify_runtime(runtime)
    if args.action != "status":
        state = "auto" if args.action == "enable" else "off"
        _write_atomic(runtime / "policy-state", (state + "\n").encode("ascii"))
    print((runtime / "policy-state").read_text(encoding="ascii").strip())
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("prepare", "enable", "disable", "status"):
        sp = sub.add_parser(name)
        sp.add_argument("--runtime", type=Path, required=True)
    sub.choices["prepare"].add_argument("--strata", type=Path, required=True)
    sub.choices["prepare"].add_argument("--pack", type=Path, required=True)
    sub.choices["prepare"].add_argument("--profiles", type=str, default=",".join(DEFAULT_PROFILES))
    sub.choices["prepare"].add_argument("--vocab-size", type=int, default=0)
    args = p.parse_args(argv)
    return cmd_prepare(args) if args.action == "prepare" else cmd_policy(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        sys.exit(f"q4lp-release: {exc}")
