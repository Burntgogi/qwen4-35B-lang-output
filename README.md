<p align="center"><strong>English</strong> · <a href="README.ko.md">한국어</a></p>

<h1 align="center">qwen4-35B-lang-output</h1>

<p align="center">Zero-overhead UTF-8 byte-level DFA (<code>q4lp-profile-v4</code>) + GPU L2 bitset (&lt;124 KiB) + Theorem 4 fast-path + Margin-Aware MTHR + <code>CHAN_THINK</code> &amp; <code>CH_TOOL</code> channel separation for <strong>Qwen4-35B-A3B on Strata 0.1.75.1–0.1.93</strong> (MTP &amp; DFlash2). Blocks cross-script leaks across 16 profiles with zero weight changes.</p>

<p align="center">
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/"><img src="docs/assets/infographic-en.png" width="100%" alt="qwen4-35B-lang-output v0.3.0 overview"></a>
</p>

<p align="center">
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/"><strong>Interactive Guide (EN)</strong></a> ·
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/index.ko.html">인터랙티브 가이드 (KO)</a> ·
  <a href="https://github.com/Burntgogi/qwen4-35B-lang-output/releases/tag/v0.4.1">v0.4.1 Release</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="docs/configuration.md">API &amp; Config</a> ·
  <a href="docs/workflow.md">Flowcharts</a>
</p>

---

## Key Highlights (`v0.4.1`)

| Metric | Measured Result |
| --- | --- |
| **Dual RTX 3090 (MTP, `UD-Q8_K_XL`)** | Greedy **99.05%** (`191.1 / 192.9 tok/s`, Fast-Path `99.8%`) · Sampled **100.45%** (`192.9 / 192.0 tok/s`) |
| **Dual RTX 3090 (DFlash2, `0.1.77`)** | **223.1 tok/s** decode · **8,486 tok/s** 15K prefill · **1,962** live GPU blocks / **1,165** MTHR rescues |
| **`q4lp-profile-v4` Non-ASCII Latin Block (`v0.4.0`)** | Non-Latin primary profiles (`ko`, `ko-cjk`, `ja`, `zh-*`, `ru`, `uk`, `sr-Cyrl`) block all 1,440 non-ASCII `Latn` codepoints (`cụ`, `nhóm`, `görün`, `Đ`, `café`, fullwidth Latin) while keeping ASCII 52 letters &amp; `Zyyy` symbols (`° × —`). Requires `.q4lp` table recompile. |
| **`CHAN_THINK` &amp; `CH_TOOL` (`v0.4.0`)** | Dedicated `<think>…</think>` pass-through (UTF-8 boundary guard, MTHR suppressed) + unified per-turn forward channel detection (forced `<tool_call>` &amp; wrap-up 2nd pass) + opt-in `tool_policy="ascii_plus_target"` for protected Korean tool-body writes |
| **Routing, `GENI` &amp; Safety (`v0.3.1`–`v0.4.1`)** | Certified non-batch Qwen `GENI` image-input support (`INFO q4lp_geni=1` handshake + restart downgrade reset + text preservation in `text+image` turns), SHA-256 manifest + tokenizer binding, thread-safe policy caches, `Translate ... from <src> to <dst>` directive parsing, cautionary Han exclusion (`东西/然后`), float32 MTHR saturation, `sealed` fail-closed on Strata `Service.run` |
| **Automated Suite** | `pytest` **108 passed** (incl. loader/benchmark security suite, full 248K vocab + Strata patch, multimodal `GENI` handshake/routing regressions, and C++20 `spec=6` `CHAN_THINK`/`CH_TOOL`/`STRATA_FOLLOW` barrier harness) |

## Quick Start

Requires Linux, CUDA (`nvcc` 12.x/13.x), CMake, Ninja/Make, Git, Python 3.12+, and a working Strata `0.1.75.1–0.1.93` checkout + Qwen4 pack.

The five-file patch was checked against each engine source version from `0.1.77` through `0.1.93`. V100 CUDA builds were tested for `0.1.81` and `0.1.93`. From `0.1.81` onward, active policies use linear verification, including out-of-memory retries. Other requests retain native Tree16 eligibility. On `0.1.89–0.1.93`, protected requests require single-slot execution and reject direct slot verification and concurrent token masks.

```bash
# 1. Prepare isolated runtime & compile .q4lp tables (original Strata checkout stays untouched)
RUNTIME="$HOME/.local/share/qwen4-35B-lang-output/v0.4.1"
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
| Korean | `ko`, `ko-cjk` | `Hang + ASCII Latn` (`ko-cjk` adds `Hani+Hira+Kana` for CJK i18n) | **0%** Han/Cyrl/Kana/non-ASCII Latn (`ko`), **0%** Arabic/Cyrl/non-ASCII Latn (`ko-cjk`) |
| English & Latin | `en`, `de`, `fr`, `es`, `pl`, `vi`, `sr-Latn` | `Latn` | **0%** Han, Hangul, Cyrillic, Kana |
| Cyrillic | `ru`, `uk`, `sr-Cyrl`, `ru-strict-script` | `Cyrl + ASCII Latn` (`Cyrl` only for strict) | **0%** Han, Hangul, Kana, non-ASCII Latn |
| Japanese | `ja` | `Hani + Hira + Kana + ASCII Latn` | **0%** Hangul, Cyrillic, non-ASCII Latn |
| Chinese | `zh-Hans`, `zh-Hant` | `Hani (+ Bopo) + ASCII Latn` | **0%** Hangul, Cyrillic, Kana, non-ASCII Latn |

## Detailed Documentation

- **[Architecture & Flowcharts](docs/workflow.md)** — UTF-8 byte DFA (token 231), Theorem 4 fast-path, GPU L2 bitsets, MTHR, and commit barriers
- **[Benchmarks, Telemetry & Scope](docs/benchmarks.md)** — Dual 3090 / 3070 Ti A/B tables, DFlash2 `0.1.77` results, and honest limitations
- **[Configuration, Request API & Telemetry](docs/configuration.md)** — All environment variables (`STRATA_DEFAULT_PROFILE`, `STRATA_LANG_TELEMETRY_LOG`, `allow_structured`, `preserve`)
- **[Community Leakage Audit](docs/community-verification.md)** — Real HuggingFace Qwen4 discussion cases verified `OFF` vs `AUTO`
- **[Security & Privacy Audit](docs/security-audit.md)** ([한국어](docs/security-audit.ko.md))
- **[References & License](docs/references.md)** — Upstream credits, discussions, and SE-PL-P-1.2 / Strata MIT / Unicode License v3 notices

---

Licensed under [SE-PL-P-1.2](LICENSE) · Sister repo for Qwen 3.8 Flash Next: [Burntgogi/qwen38-fn-ko-output](https://github.com/Burntgogi/qwen38-fn-ko-output).
