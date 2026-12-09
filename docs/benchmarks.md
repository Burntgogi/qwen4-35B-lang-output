# Benchmarks, Telemetry & Scope (`v0.3.0`)

Detailed live server measurements, GPU telemetry, and honest technical boundaries for `qwen4-35B-lang-output`.

## 1. Live A/B Throughput & Leak Benchmarks

Measured with the repeatable outside-judge harness ([benchmarks/live_audit.py](../benchmarks/live_audit.py)) on two CUDA Linux servers running Qwen4-35B-A3B (`--pipeline-windows 2`, `--layer-split`, MTP speculative decoding):

| Server Profile | Quantization | Greedy A/B (`temp=0.0`, 256 tok median) | Sampled A/B (`temp=0.6`, 256 tok median) | Long Essay Han Leaks (700 tok, `temp=0.6`) |
| --- | --- | --- | --- | --- |
| Dual RTX 3090 (48 GB VRAM) | `UD-Q8_K_XL` + BF16 PLE | `OFF 192.92` vs `AUTO 191.09 tok/s` (**99.05%**) | `OFF 192.01` vs `AUTO 192.88 tok/s` (**100.45%**) | `OFF`: up to **10** Han chars · `AUTO`: **0** |
| RTX 3070 Ti + RTX 3070 (16 GB VRAM) | `UD-Q6_K_XL` + Q8_0 PLE | `OFF 77.31` vs `AUTO 73.15 tok/s` (**94.62%**) | `OFF 82.29` vs `AUTO 74.18 tok/s` (**90.14%**)¹ | `OFF`: up to **9** Han chars · `AUTO`: **0** |

¹ On 16 GB VRAM partial-offload servers, PCIe expert streaming causes natural run-to-run variance (`67–98 tok/s`).

## 2. Live Strata `0.1.77` + Qwen4 DFlash2 Verification (`v0.2.2`–`v0.3.0`)

- **Dual RTX 3090 (`UD-Q8_K_XL` + BF16 PLE, `512K` context, `--kv int8`, `--draft dflash2 --draft-tap block-input --spec 6`, `0.00 GiB` expert RAM spill)**:
  - Korean decode: **223.1 tok/s** · 15K prefill: **8,486 tok/s**.
  - Normal Korean: `X-Strata-Lang-Policy: strict;profile=ko`, `rows=213`, `fast_greedy=213`, `cjk_chars=0`.
  - Adversarial Han-forcing prompt: `cjk_chars=0` (`gpu_masked=1`, `forbid_top1_blocked=1`, `mthr_triggered=1`).
- **Phase 2 `CH_TOOL` + `ko-cjk` Live Verification (`v0.3.0`, Strata `0.1.77` DFlash2 `--spec 6`)**:
  - `tools=[edit_file]` under `strict;profile=ko`: emitted exact Japanese tool arguments (`故郷を最後に殴った` → `故郷を最後に振り返った`, `tool_ch=1`, `tool_rows=129`), then returned pure Korean visible text with `0` Han/Kana/Arabic chars.
  - `ko-cjk` i18n audit fallback (`strict;profile=ko-cjk;tier=open`): preserved Japanese source quotations while blocking Arabic/Cyrillic (`30` GPU top-1 blocks on forced-Arabic probe, `0` Arabic/Cyrillic leaks).
  - Structured JSON (`allow_structured=true`, `【보존1】`): `extra_allow=2`, `tool_ch=0`, valid JSON with `0` Han/Kana chars (heuristic `_PRESERVE_RE` closed on explicit structured calls).
- **Production Agent & Translation Telemetry (Strata `0.1.77`, `v0.2.1`–`v0.3.0`)**:
  - Across **772** `ko`-protected DFlash2 requests (`1.47M` decode rows): **`1,962`** forbidden top-1 cross-script spikes blocked directly on GPU, **`1,165`** natural Korean rescues via Margin-Aware MTHR, **`0`** unintended `en` downgrades under `tools=True`, **`0`** `VisibleStreamViolation` errors.

## 3. Functional & Unit Suite Highlights

- **Theorem 4 Fast-Path hit rate**: `901 / 903` rows (**99.78%**) on greedy A/B runs; `420 / 421` rows (**99.76%**) on thinking mode (`17 * 23 = 391`).
- **Tool Calling (`tools=[get_weather]`)**: `PASS` under both `OFF` and `AUTO` (`extra_allow=4`: `<think>`, `</think>`, `<tool_call>`, `</tool_call>`).
- **Quoted Foreign Literals (`'累计'`, `'事项'`)**: `PASS` — both quoted words preserved, `0` unquoted Han chars (`forbid_top1_blocked=4`, `mthr_triggered=4`, `fast_greedy=222/230`).
- **Offline `pytest` Suite (`v0.3.0`)**: **73 passed, 5 skipped** (the 5 skipped tests require optional local Qwen4 tokenizer / Strata checkout cache) + C++20 `spec=6` `CH_TOOL` barrier harness **PASS**. Covers exhaustive 1,114,112-codepoint UCD 17.0 proof (16 profiles including `ko-cjk`), C++20 commit-barrier + `CH_TOOL` harness, Hypothesis property tests, Strata `0.1.75.1`/`0.1.77` dual-anchor + fail-closed extra-call guard + `adapt_thr` cleanup, conversation-wide multimodal `GENI` abstain, `allow_structured` JSON opt-in, preserve-widening closure, typed `VisibleStreamGuard` holdback, Script Lattice (`Invariant U`), privacy-safe telemetry, and 4 community-reported regression tests.

## 4. Community-Reported Leakage Summary

Full tables and citations: [community-verification.md](community-verification.md).

- **Korean code comments (`ko`)**: `OFF` leaked **5 Simplified Han chars (`解决的问题`)** → `AUTO` **0** (`155.8 → 162.4 tok/s`).
- **Russian pure-Cyrillic prose (`ru-strict-script`, `#87`)**: `OFF` leaked **5 stray English words** → `AUTO` **0** (`121.8 → 125.7 tok/s`).
- **Korean Thinking ON (`ko`), German RAG (`de`, `#83`), Polish ML (`pl`, `#82`)**: `AUTO` maintained **0** cross-script leaks while intercepting 1–2 forbidden top-1 spikes per response on GPU.

## 5. Honest Scope & Limitations

- **Same-script switches**: Script-level GPU masking guarantees 0% cross-script leaks (e.g., Han in `ko`/`en`/`ru`), but cannot distinguish languages sharing the same script (`en` vs `de`/`fr`, or shared Han characters between `zh-Hans`/`zh-Hant`/`ja`). Those rely on prompt directives and [serving.py](../qwen4_lang_policy/serving.py) drift evaluation.
- **Pass-through paths**: `response_format` structured output (unless explicitly opted in with `allow_structured: true`), `logprobs`, multimodal image turns (`GENI`), and explicit bilingual tables abstain in `auto` mode (`X-Strata-Lang-Policy: off/...`) and fail closed with HTTP 400 under `strict`/`sealed`.
- **Target Strata builds**: Verified on **Strata 0.1.75.1** (`e654c31512`, MTP) through **Strata 0.1.77 / `v0.2.29`** (`3f72fa282`, MTP & Qwen4 DFlash2, `STRATA_GEOMETRY=q4_lite`, CUDA `sm_86`).
