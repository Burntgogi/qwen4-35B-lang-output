# Security and Privacy Audit

Review date: 2026-12-06 · Target release: `v0.2.0` (`qwen4-35B-lang-output`)

English · [한국어](security-audit.ko.md)

## Scope

This audit covers all publishable repository files: Python runtime and request routing (`qwen4_lang_policy/`), C++20/AVX2 and CUDA kernels (`native/`), Strata `0.1.75.1` patch generator (`registry.py`), isolated release manager (`release.py`), loopback verification tools (`smoke.py`, `benchmarks/live_audit.py`), test suite (`tests/`), and static web guides/infographics (`docs/`). Private host configurations, internal design drafts (excluded via `.gitignore`), model weight files, and operator credential stores are outside the published package.

## Hardening Controls Verified

| Area | Risk | Control Applied |
| --- | --- | --- |
| Git source export (`release.py`) | Local `git replace` objects or malicious tar entries (symlinks, devices, path traversal) could alter exported Strata sources. | Runs `git --no-replace-objects rev-parse --verify HEAD^{commit}` and `git archive`; rejects any non-file/non-dir tar member and extracts with Python 3.12 `tarfile.extractall(..., filter="data")`. |
| Runtime directory & atomic state (`release.py`) | Group/world-readable state files or partial writes on crash could corrupt policy state. | Stages runtimes under POSIX `0700` permissions; writes `runtime.json` and `policy-state` via `tempfile.NamedTemporaryFile` + atomic `Path.replace`. New runtimes start in `off` mode. |
| Profile path traversal (`qwen4_strata_bridge.hpp`) | Malicious `lang_profile` request keys could traverse outside `STRATA_Q4LP_DIR`. | Strictly allowlists `[A-Za-z0-9_-]` characters before constructing `<dir>/<profile>.q4lp`; rejects all other characters fail-closed. |
| Client override injection (`serving.py`) | Untrusted OpenAI request fields could try to inject internal `_strata_lang_*` keys or local file paths (`adapter_path`, `lora_path`, `head_mask_path`, `utf8_table_path`). | Strips all `_strata_lang_*` keys from inbound requests before admission and rejects forbidden path fields with HTTP 400. |
| Empty-support / NaN safety (`qwen4_gpu_mask.cuh`, `verify.cpp`) | Masking all logits or encountering NaN/Inf could fall back to token `0` in upstream sampling. | `q4lp_strict=true` emits `-1` on empty support and `q4lp_sentinel_guard_and_reset_kernel` overwrites `out[t]` with `-2` (non-finite) or `-1` (empty support); `Verifier` aborts fail-closed before KV commit. |
| Dynamic allowlist bounds (`registry.py`, `qwen4_strata_bridge.hpp`) | Unbounded `lang_allow` or literal repetition could bloat memory or bypass script guards. | Caps `lang_allow` at 64 unique valid-UTF-8 token IDs, bounds root-mask cache to 64 entries, and caps `VisibleStreamGuard` literal repetitions at `32` per registered literal while keeping strict `1` default in library API. |
| Verification HTTP clients (`smoke.py`, `benchmarks/live_audit.py`) | Proxy environment variables or HTTP redirects could exfiltrate `STRATA_API_KEY`. | Both tools use `urllib.request.build_opener(ProxyHandler({}), _NoRedirect())` and target `127.0.0.1` by default. |
| Test subprocess safety (`tests/test_astra_audit_suppression.py`) | `shell=True` triggers static security scanner warnings. | Replaced with explicit argument arrays (`shell=False`) across Windows MSVC and POSIX `g++`/`clang++`. |

## Privacy and Secret Scan Results

- Automated regex scan across all publishable files confirmed **0 API keys**, **0 private keys**, **0 email addresses**, **0 private/Tailscale IP addresses**, **0 personal filesystem paths**, and **0 internal server hostnames or usernames**.
- Local benchmark/test asset paths now read from `QWEN4_ASSETS_DIR` instead of hardcoded user directories.
- Internal design notes (`QWEN4_LANGUAGE_POLICY_DESIGN.md`) are excluded by `.gitignore`.

## Static Web Guides (`docs/index.html`, `docs/index.ko.html`)

- Self-contained HTML with **zero external scripts, zero external stylesheets, zero web fonts, zero analytics, and zero network requests**.
- Enforces a strict Content-Security-Policy (`default-src 'none'; script-src 'sha256-...'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'`).
- Path inputs in the command generator stay strictly in browser memory (never persisted to `localStorage` or transmitted). Copy buttons write to the clipboard only on explicit user click.

## Residual Operational Notes

- This add-on is a decoding-layer language policy, not a tenant isolation or OS sandbox boundary.
- Keep Strata bound to `127.0.0.1` behind your own authentication/TLS layer on shared hosts, and run with `--offline` unless remote media or MCP integrations are explicitly required.
- Never paste real API keys, full server profiles, or unredacted production prompts into public GitHub issues.
