<p align="center"><strong>English</strong> · <a href="README.ko.md">한국어</a></p>

<h1 align="center">qwen4-35B-lang-output</h1>

<p align="center">Zero-overhead UTF-8 byte-level DFA + GPU L2 bitset (&lt;124 KiB) + Theorem 4 fast-path + Margin-Aware MTHR + Phase 2 <code>CH_TOOL</code> channel separation for <strong>Qwen4-35B-A3B on Strata 0.1.75.1–0.1.77</strong> (MTP &amp; DFlash2). Blocks cross-script leaks across 16 profiles with zero weight changes.</p>

<p align="center">
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/"><img src="docs/assets/infographic-en.png" width="100%" alt="qwen4-35B-lang-output v0.3.0 overview"></a>
</p>

<p align="center">
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/"><strong>Interactive Guide (EN)</strong></a> ·
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/index.ko.html">인터랙티브 가이드 (KO)</a> ·
  <a href="https://github.com/Burntgogi/qwen4-35B-lang-output/releases/tag/v0.3.0">v0.3.0 Release</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="docs/configuration.md">API &amp; Config</a> ·
  <a href="docs/workflow.md">Flowcharts</a>
</p>

---

## Key Highlights (`v0.3.0`)

| Metric | Measured Result |
| --- | --- |
| **Dual RTX 3090 (MTP, `UD-Q8_K_XL`)** | Greedy **99.05%** (`191.1 / 192.9 tok/s`, Fast-Path `99.8%`) · Sampled **100.45%** (`192.9 / 192.0 tok/s`) |
| **Dual RTX 3090 (DFlash2, `0.1.77`)** | **223.1 tok/s** decode · **8,486 tok/s** 15K prefill · **1,962** live GPU blocks / **1,165** MTHR rescues |
| **Phase 2 `CH_TOOL` (`v0.3.0`)** | `<tool_call>…</tool_call>` C++/CUDA pass-through (`tool_ch=1`, EOS-in-TOOL blocked, MTHR suppressed on tool rows) — foreign-script file edits pass intact while visible Korean replies stay 0% leak |
| **Routing & Safety (`v0.2.1`–`v0.3.0`)** | Script Lattice (`Invariant U`), `ko-cjk` multilingual i18n fallback (blocks Arabic/Cyrillic), sealed `preserve_literals`, typed `VisibleStreamGuard` holdback, multimodal `GENI` abstain, opt-in `allow_structured` JSON |
| **Automated Suite** | `pytest` **73 passed, 5 skipped** + C++20 `spec=6` `CH_TOOL` &amp; `STRATA_FOLLOW` barrier harness **PASS** |

## Quick Start

Requires Linux, CUDA (`nvcc` 12.x/13.x), CMake, Ninja/Make, Git, Python 3.12+, and a working Strata `0.1.75.1–0.1.77` checkout + Qwen4 pack.

```bash
# 1. Prepare isolated runtime & compile .q4lp tables (original Strata checkout stays untouched)
RUNTIME="$HOME/.local/share/qwen4-35B-lang-output/v0.3.0"
python3 release.py prepare --strata /path/to/Strata --pack /path/to/qwen4-pack \
  --runtime "$RUNTIME" --profiles ko,ko-cjk,en,ru,ja,zh-Hans,zh-Hant

# 2. Build patched strata binary (set CUDA arch: 86=RTX30, 89=RTX40, 120=RTX50)
CUDA_VISIBLE_DEVICES="" cmake -S "$RUNTIME/source/engine" -B "$RUNTIME/build-q4_lite" \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_RPATH='$ORIGIN'
CUDA_VISIBLE_DEVICES="" cmake --build "$RUNTIME/build-q4_lite" --target strata -j "$(nproc)"

# 3. Export env vars in your Strata launcher & verify (zero-restart enable/disable)
export STRATA_LANG_POLICY_STATE="$RUNTIME/policy-state"
export STRATA_Q4LP_DIR="$RUNTIME/tables"
export STRATA_Q4LP_MTHR=2.0 STRATA_Q4LP_MARGIN=0.5
export PYTHONPATH="$RUNTIME/source/terminal:${PYTHONPATH:-}"

STRATA_API_KEY="$YOUR_KEY" python3 smoke.py --port 18086 --disabled
python3 release.py enable --runtime "$RUNTIME"
STRATA_API_KEY="$YOUR_KEY" python3 smoke.py --port 18086
# Instant rollback (no restart): python3 release.py disable --runtime "$RUNTIME"
```

## Supported Languages (16 Profiles · UCD 17.0)

| Group | Profiles | Allowed Scripts | Blocked Cross-Script Leaks |
| --- | --- | --- | --- |
| Korean | `ko`, `ko-cjk` | `Hang + Latn` (`ko-cjk` adds `Hani+Hira+Kana` for CJK i18n) | **0%** Han/Cyrl/Kana (`ko`), **0%** Arabic/Cyrl (`ko-cjk`) |
| English & Latin | `en`, `de`, `fr`, `es`, `pl`, `vi`, `sr-Latn` | `Latn` | **0%** Han, Hangul, Cyrillic, Kana |
| Cyrillic | `ru`, `uk`, `sr-Cyrl`, `ru-strict-script` | `Cyrl + Latn` (`Cyrl` only for strict) | **0%** Han, Hangul, Kana |
| Japanese | `ja` | `Hani + Hira + Kana + Latn` | **0%** Hangul, Cyrillic |
| Chinese | `zh-Hans`, `zh-Hant` | `Hani (+ Bopo) + Latn` | **0%** Hangul, Cyrillic, Kana |

## Detailed Documentation

- **[Architecture & Flowcharts](docs/workflow.md)** — UTF-8 byte DFA (token 231), Theorem 4 fast-path, GPU L2 bitsets, MTHR, and commit barriers
- **[Benchmarks, Telemetry & Scope](docs/benchmarks.md)** — Dual 3090 / 3070 Ti A/B tables, DFlash2 `0.1.77` results, and honest limitations
- **[Configuration, Request API & Telemetry](docs/configuration.md)** — All environment variables (`STRATA_DEFAULT_PROFILE`, `STRATA_LANG_TELEMETRY_LOG`, `allow_structured`, `preserve`)
- **[Community Leakage Audit](docs/community-verification.md)** — Real HuggingFace Qwen4 discussion cases verified `OFF` vs `AUTO`
- **[Security & Privacy Audit](docs/security-audit.md)** ([한국어](docs/security-audit.ko.md))
- **[References & License](docs/references.md)** — Upstream credits, discussions, and Apache-2.0 / Strata MIT / Unicode License v3 notices

---

Licensed under [Apache-2.0](LICENSE) · Sister repo for Qwen 3.8 Flash Next: [Burntgogi/qwen38-fn-ko-output](https://github.com/Burntgogi/qwen38-fn-ko-output).
