<p align="center"><strong>English</strong> · <a href="README.ko.md">한국어</a></p>

<h1 align="center">qwen4-35B-lang-output<br>Zero-Overhead Multilingual Output Policy for Qwen4 on Strata</h1>

<p align="center">A checkpoint-agnostic UTF-8 byte-level DFA, L2-resident GPU bitset mask, Theorem 4 greedy fast-path, and Margin-Aware MTHR add-on for Strata 0.1.75.1–0.1.77 (MTP &amp; Qwen4 DFlash2). Blocks cross-script leaks (such as Han or Cyrillic characters in Korean, English, or Russian replies) without modifying model weights.</p>

<p align="center">
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/"><img src="docs/assets/infographic-en.png" width="100%" alt="One-page overview of qwen4-35B-lang-output architecture, Theorem 4 fast-path, Margin-Aware MTHR, and live GPU benchmarks"></a>
</p>

<p align="center">
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/"><strong>Open Interactive Guide (English)</strong></a> ·
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/index.ko.html">인터랙티브 가이드 (한국어)</a> ·
  <a href="docs/assets/infographic-en.png">One-Page Infographic (EN)</a> ·
  <a href="docs/assets/infographic-ko.png">1장 인포그래픽 (KO)</a>
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> ·
  <a href="#supported-languages">Languages (15)</a> ·
  <a href="#measured-live-results">Benchmarks</a> ·
  <a href="docs/community-verification.md">Community Audit</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#verification-and-rollback">Verification &amp; Rollback</a> ·
  <a href="docs/workflow.md">Flowcharts</a> ·
  <a href="docs/security-audit.md">Security &amp; Privacy Audit</a>
</p>

> Built as the multilingual Qwen4 successor to [Burntgogi/qwen38-fn-ko-output](https://github.com/Burntgogi/qwen38-fn-ko-output). It runs as an independent repository targeting **Strata 0.1.75.1 – 0.1.77 (`v0.2.29`)** (`q4_lite`, `--pipeline-windows 2`, `--layer-split`, MTP &amp; Qwen4 DFlash2 speculative decoding) and **15 language profiles**.

---

## Why This Exists

Multilingual MoE models such as Qwen4-35B-A3B occasionally emit stray Han or Cyrillic tokens during Korean, English, or European-language generation (especially in long responses or under temperature sampling).

- **Why naive token banning fails**: Qwen4 uses a 248,320-token byte-level BPE vocabulary where UTF-8 continuation bytes are shared across scripts. For example, token `231` (`0x89`) completes the Hangul syllable `홉` after token `32481` (`0xED 0x99`), but completes the Han character `三` after token `95724` (`0xE4 0xB8`). Banning token `231` statically breaks valid Korean text.
- **Why not LoRA alone**: Fine-tuning and re-quantizing a 35B MoE + PLE + MTP model for every quantization (`UD-Q8_K_XL`, `UD-Q6_K_XL`, future checkpoints) is expensive, risks degrading reasoning or coding accuracy, and still cannot mathematically guarantee 0% cross-script leakage under sampling.
- **What this add-on guarantees**: It tracks exact UTF-8 byte-level DFA state across speculative decode windows and enforces script rules in GPU L2 cache (~124 KiB), while keeping model weights 100% untouched.

## How It Works

```mermaid
flowchart LR
    A["HTTP Request<br/>OpenAI / Responses / Anthropic"] --> B["Service.prepare()<br/>Route profile &amp; build lang_allow"]
    B --> C{"Policy Active?"}
    C -- "No (off / abstain)" --> Z["Original Strata Path<br/>0% change"]
    C -- "Yes" --> D["Decode Window (T = 1..6 for --spec 6, max 16)<br/>MTP / DFlash2 &amp; --pipeline-windows 2"]
    D --> E{"Theorem 4 Fast-Path?<br/>Greedy &amp; all T argmax valid"}
    E -- "Yes (~99.8% greedy rows)" --> G["Skip 248K logits &amp;<br/>all 3 GPU kernels (~0 us)"]
    E -- "No (sampled or leak spike)" --> F["GPU L2 Bitset Mask<br/>+ Margin-Aware MTHR<br/>+ Sentinel Guard (-1/-2)"]
    G --> H["Commit Barrier<br/>(before KV commit)"]
    F --> H
    H --> I["VisibleStreamGuard<br/>+ X-Strata-Lang-Policy"]
```

1. **Request Admission (`v0.2.1` Script Lattice / Invariant U) & Dynamic `lang_allow`** ([serving.py](qwen4_lang_policy/serving.py), [registry.py](qwen4_lang_policy/registry.py)): Scans all human turns as a pure function (skipping `tool_result`/`function_call_output` parts and stripping agent/IDE XML harness wrappers) and never infers a Latin-only `en` mask when `tools` or harness wrappers are active. In `auto` mode, `messages[0]` is left untouched to preserve long KV prefix caches. Dynamically resolves `<think>`, `</think>`, `<tool_call>`, `</tool_call>` and quoted foreign literals (`preserve_literals`) into a bounded `lang_allow` token ID list.
2. **UTF-8 Byte-Level DFA + Factored Bitsets** ([ucd.py](qwen4_lang_policy/ucd.py), [qwen4_policy.hpp](native/qwen4_policy.hpp)): Compiles a Unicode 17.0.0 (`UCD-17.0.0`) byte-level DFA into a `< 124 KiB` L2-resident bitset table (`.q4lp`). Reuses the exact same table across quantizations (`UD-Q8_K_XL`, `UD-Q6_K_XL`) whenever the tokenizer matches.
3. **Theorem 4 Greedy Optimistic Fast-Path** ([qwen4_strata_bridge.hpp](native/qwen4_strata_bridge.hpp)): On greedy decode without penalties, if Strata's unmasked bitplane argmax tokens `h_out[0..T-1]` are already valid in the DFA, the engine skips full 248,320-element FP32 logit materialization and all 3 GPU kernels. This is mathematically exact (`argmax` over the valid set equals the unmasked `argmax`, and `max_forbid <= max_valid` so MTHR cannot trigger).
4. **L2-Resident GPU Mask + Margin-Aware MTHR** ([qwen4_gpu_mask.cuh](native/qwen4_gpu_mask.cuh)): When masking is needed, root bitsets stay resident in GPU L2 cache (0 bytes PCIe per step). If a forbidden token decisively beats the best valid token (`max_forbid > max_valid + margin`, default `margin=0.5`), Margin-Aware MTHR boosts valid target-script tokens (`+2.0` on `ko`) to rescue natural Korean instead of falling back to awkward English Runner-ups, while leaving normal English technical terms (`HTTP`, `Python`, `API`) 100% untouched.
5. **Fail-Closed Sentinel Guard, Commit Barrier & Stream Guard**: Rejects empty support (`-1`) or non-finite logits (`-2`) before KV cache commit, verifies accepted tokens before `ver.commit()` / `pl_commit_async()`, and validates streamed UTF-8 chunks and literal quotas in `VisibleStreamGuard`.

Full step-by-step diagrams: [docs/workflow.md](docs/workflow.md).

## Supported Languages

All **15 profiles** are defined against pinned **UCD 17.0.0** ([ucd.py](qwen4_lang_policy/ucd.py)). Any subset can be compiled into `.q4lp` tables via `release.py prepare --profiles ...`.

| Category | Profiles | Allowed Scripts | Cross-Script Leak Guarantee |
| --- | --- | --- | --- |
| Korean | `ko` | `Hang + Latn` (+ CJK punct) | **0%** Han, Cyrillic, Kana |
| English & Latin | `en`, `de`, `fr`, `es`, `pl`, `vi`, `sr-Latn` | `Latn` | **0%** Han, Hangul, Cyrillic, Kana |
| Cyrillic | `ru`, `uk`, `sr-Cyrl`, `ru-strict-script` | `Cyrl + Latn` (`Cyrl` only for strict) | **0%** Han, Hangul, Kana |
| Japanese | `ja` | `Hani + Hira + Kana + Latn` | **0%** Hangul, Cyrillic |
| Chinese | `zh-Hans`, `zh-Hant` | `Hani (+ Bopo) + Latn` | **0%** Hangul, Cyrillic, Kana |

### Honest Scope & Limitations

- **Same-script switches**: Script-level GPU masking guarantees 0% cross-script leaks (e.g., Han in `ko`/`en`/`ru`), but cannot distinguish languages that share the same script (e.g., `en` vs `de`/`fr`, or shared Han characters between `zh-Hans` and `zh-Hant`). Those cases rely on the system directive and [serving.py](qwen4_lang_policy/serving.py) drift detection.
- **Pass-through paths**: Requests using `response_format` JSON schema / structured output, `logprobs`, multimodal image turns, or explicit multilingual parallel tables automatically abstain in `auto` mode (`X-Strata-Lang-Policy: off/...`) and return HTTP 400 if forced with `mode: "strict"`. On Strata's `prompt_and_validate` JSON path (`json_object` / `json_schema`), callers that need GPU cross-script blocking inside JSON values (e.g., Korean translation pipelines) may explicitly opt in via `language_policy: {"mode": "strict", "target": "ko", "allow_structured": true}` (ASCII JSON keys and Latin text remain allowed under `ko`; `ru-strict-script` remains fail-closed).
- **Target Strata builds**: Verified against **Strata 0.1.75.1** (`e654c31512de7dce66cd767c210ffb28d8e26fb9`, MTP) and **Strata 0.1.77 / `v0.2.29`** (`3f72fa282`, MTP &amp; Qwen4 DFlash2 `--draft dflash2 --draft-tap block-input --spec 6`, `STRATA_GEOMETRY=q4_lite`, CUDA `sm_86`). Other versions require patch-anchor and live verification.

## Measured Live Results

Measured with the repeatable outside-judge harness ([benchmarks/live_audit.py](benchmarks/live_audit.py)) on two live CUDA Linux servers running Qwen4-35B-A3B (`--pipeline-windows 2`, `--layer-split`, MTP speculative decoding):

| Server Profile | Quantization | Greedy A/B (`temp=0.0`, 256 tok median) | Sampled A/B (`temp=0.6`, 256 tok median) | Long Essay Han Leaks (700 tok, `temp=0.6`) |
| --- | --- | --- | --- | --- |
| Dual RTX 3090 (48 GB VRAM) | `UD-Q8_K_XL` + BF16 PLE | `OFF 192.92` vs `AUTO 191.09 tok/s` (**99.05%**) | `OFF 192.01` vs `AUTO 192.88 tok/s` (**100.45%**) | `OFF`: up to **10** Han chars · `AUTO`: **0** |
| RTX 3070 Ti + RTX 3070 (16 GB VRAM) | `UD-Q6_K_XL` + Q8_0 PLE | `OFF 77.31` vs `AUTO 73.15 tok/s` (**94.62%**) | `OFF 82.29` vs `AUTO 74.18 tok/s` (**90.14%**)¹ | `OFF`: up to **9** Han chars · `AUTO`: **0** |

¹ On 16 GB VRAM partial-offload servers, PCIe expert streaming causes natural run-to-run variance (`67–98 tok/s`).

### Live Functional & GPU Telemetry Highlights (Dual RTX 3090, `v0.2.0`)

- **Theorem 4 Fast-Path hit rate**: `901 / 903` rows (**99.78%**) on greedy A/B runs; `420 / 421` rows (**99.76%**) on thinking mode (`17 * 23 = 391`).
- **Tool Calling (`tools=[get_weather]`)**: `PASS` under both `OFF` and `AUTO` (`extra_allow=4`: `<think>`, `</think>`, `<tool_call>`, `</tool_call>`).
- **Quoted Foreign Literals (`'累计'`, `'事项'`)**: `PASS` — both quoted words preserved, `0` unquoted Han chars; live GPU telemetry recorded `4` unquoted Han top-1 blocks and `4` MTHR rescues (`fast_greedy=222/230`).
- **Forced Chinese-Context Pressure (`language_policy={"mode":"strict","target":"ko"}`)**: `PASS` — `0` Han chars, `2` GPU top-1 blocks + `2` MTHR triggers.
- **Unit & Invariant Suite (`v0.2.4`)**: `69 passed, 5 skipped` in offline `pytest` (adds explicit `allow_structured` JSON opt-in / fail-closed tests and recent-window `multilingual-scripts` recovery tests on top of the `v0.2.3` suite).
- **Live Agent-Harness Telemetry (`v0.2.1`)**: Verified across 223 live tool-calling agent requests (`99.1%` tools active, `74.4%` English tool follow-up turns after Korean prompts) on both servers with **0** unintended `en` downgrades and **0** stream-guard violations.
- **Live Qwen4 DFlash2 Verification (`v0.2.2`, Strata `0.1.77`)**: Verified on Dual RTX 3090 (`UD-Q8_K_XL` + BF16 PLE, `512K` context, `--kv int8`, `--draft dflash2 --draft-tap block-input --spec 6`, `0.00 GiB` expert RAM spill): **223.1 tok/s** Korean decode, **8,486 tok/s** 15K prefill, `X-Strata-Lang-Policy: strict;profile=ko`, `rows=213` / `fast_greedy=213` / `cjk_chars=0` on normal Korean, and `cjk_chars=0` (`gpu_masked=1`, `forbid_top1_blocked=1`, `mthr_triggered=1`) under adversarial Han-forcing prompts. Also deployed and live-verified on RTX 3070 Ti + RTX 3070 (`UD-Q6_K_XL`, Strata `0.1.77`).

### Community-Reported Regression Audit (Nov–Dec 2026)

Reproduced real Qwen4-35B-A3B leakage reports from HuggingFace Discussions ([`#45`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45), [`#82`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/82), [`#83`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/83), [`#87`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/87), [`unsloth #31`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/31)) and Korean/Japanese/European local-LLM deployments via [`benchmarks/community_audit.py`](benchmarks/community_audit.py) on Dual RTX 3090 (`UD-Q8_K_XL`, `temp=0.7`):

- **Korean code comments (`ko`)**: `OFF` leaked **5 Simplified Han chars (`解决的问题`)** → `AUTO` **0** (`forbid_top1_blocked=1`, `mthr=1`, `155.8 → 162.4 tok/s`).
- **Russian pure-Cyrillic prose (`ru-strict-script`, `#87`)**: `OFF` leaked **5 stray English words (`These Special dried reeds dwelling`)** → `AUTO` **0** (`forbid_top1_blocked=4`, `121.8 → 125.7 tok/s`).
- **Korean Thinking ON (`ko`), German RAG (`de`, `#83`), Polish ML (`pl`, `#82`)**: `AUTO` maintained **0** cross-script leaks while intercepting **1–2** forbidden top-1 spikes per response directly on GPU.
- **Honest boundaries**: Same-script English words inside Latin-allowed profiles (`de`/`pl`/`ja`) and non-JIS Simplified-only Hanzi inside Japanese (`ja`) share the target Unicode script and are not hard-blocked by pure UCD script masking. Full tables, citations, and trade-offs: [docs/community-verification.md](docs/community-verification.md).

## Installation

### Requirements

- Linux with NVIDIA CUDA toolkit (`nvcc` 12.x/13.x), CMake, Ninja/Make, Git, Python 3.12+
- A working Qwen4-35B-A3B Strata pack and profile JSON

### 1. Prepare Isolated Runtime & Compile `.q4lp` Tables

```bash
STRATA=/path/to/Strata
PACK=/path/to/qwen4-pack
RUNTIME="$HOME/.local/share/qwen4-35B-lang-output/v0.2.4"

python3 release.py prepare \
  --strata "$STRATA" \
  --pack "$PACK" \
  --runtime "$RUNTIME" \
  --profiles ko,en,ru,ja,zh-Hans,zh-Hant
```

`prepare` exports clean `HEAD` from `$STRATA` using `git --no-replace-objects` and Python `tarfile(..., filter="data")`, applies the 5-file GPU patch, compiles `.q4lp` tables, and initializes `policy-state` to `off`. Your original Strata checkout stays untouched.

### 2. Build Patched `strata` (`q4_lite`)

Set `GPU_ARCH` for your GPU (e.g. `86` for RTX 3090 / 3070 Ti / 3070, `89` for RTX 4090, `120` for RTX 5090):

```bash
CUDA_VISIBLE_DEVICES="" cmake -S "$RUNTIME/source/engine" -B "$RUNTIME/build-q4_lite" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_BUILD_RPATH='$ORIGIN'

CUDA_VISIBLE_DEVICES="" cmake --build "$RUNTIME/build-q4_lite" --target strata -j "$(nproc)"
```

### 3. Configure Environment & Start Server

Export these variables in your Strata service launcher (keep `--offline` unless remote URLs/MCP are required):

```bash
export STRATA_LANG_POLICY_STATE="$RUNTIME/policy-state"
export STRATA_Q4LP_DIR="$RUNTIME/tables"
export STRATA_Q4LP_MTHR=2.0
export STRATA_Q4LP_MARGIN=0.5
export PYTHONPATH="$RUNTIME/source/terminal:${PYTHONPATH:-}"

# Optional v0.2.1 operator knobs (all unset by default in the repository):
# export STRATA_DEFAULT_PROFILE=ko-open                     # Pure-Latin tool/wrapper fallback: allows Hang+Latn, blocks Han, disables MTHR
# export STRATA_LANG_TELEMETRY_LOG="$RUNTIME/routing-telemetry.jsonl"  # Privacy-safe metadata JSONL (zero prompt text)
# export STRATA_Q4LP_INJECT_DIRECTIVE=1                     # Opt-in legacy messages[0] directive injection in auto mode (off by default to preserve KV cache)
```

Summarize collected telemetry and GPU engine counters anytime with:

```bash
python3 benchmarks/analyze_telemetry.py \
  --telemetry "$RUNTIME/routing-telemetry.jsonl" \
  --engine-log /path/to/engine-mainstream.log
```

## Verification and Rollback

### Smoke Test & Zero-Restart Kill-Switch

```bash
# 1. Verify OFF baseline (policy-state starts as "off")
STRATA_API_KEY="$YOUR_KEY" python3 smoke.py --port 18086 --disabled

# 2. Enable policy WITHOUT restarting Strata
python3 release.py enable --runtime "$RUNTIME"
STRATA_API_KEY="$YOUR_KEY" python3 smoke.py --port 18086

# 3. Run full 15-case adversarial + A/B throughput audit
python3 benchmarks/live_audit.py \
  --host 127.0.0.1 --port 18086 \
  --model qwen4-35b-a3b-ud-q8_k_xl \
  --state-file "$RUNTIME/policy-state"

# 4. Instant zero-restart disable (takes effect on the next request)
python3 release.py disable --runtime "$RUNTIME"
```

### Per-Request Control

- Response header: `X-Strata-Lang-Policy: strict;profile=ko` (or `off`, `off/abstain`, `off/structured-output`).
- Request field:
  ```json
  "language_policy": {
    "mode": "auto",
    "target": "ko",
    "preserve": ["累计", "事项"]
  }
  ```
  Supported `mode` values: `"auto"` (default), `"strict"`, `"sealed"`, `"off"`.

### Running Local Tests

```bash
python3 -m pytest -v
# Optional: set QWEN4_ASSETS_DIR to a directory with tiktoken.model, tokenizer_config.json, and strata/
# to also run the full 248,320-token exhaustive Qwen4 + Strata anchor tests.
```

## References and Upstream Sources

- **Upstream inference engine**: [Niko1221/Strata](https://github.com/Niko1221/Strata) (`0.1.75.1` commit `e654c31512de7dce66cd767c210ffb28d8e26fb9` through `0.1.77` / `v0.2.29` commit `3f72fa282`, MIT License) — target runtime and patch anchors.
- **Architectural predecessor**: [Burntgogi/qwen38-fn-ko-output](https://github.com/Burntgogi/qwen38-fn-ko-output) — prior Qwen 3.8 Flash Next Korean output-policy repository and documentation pattern.
- **Target model & evaluation quantizations**: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (248,320-token byte-BPE vocabulary) and [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q8_K_XL`, `UD-Q6_K_XL` used in live benchmarks).
- **Unicode script tables**: [Unicode Character Database (UCD) 17.0.0](https://www.unicode.org/Public/17.0.0/ucd/) ([Unicode License v3](https://www.unicode.org/license.txt)).
- **Community leakage reports & related mitigations (Nov–Dec 2026)**:
  - Discussions: [Qwen4-35B-A3B #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45), [#82](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/82), [#83](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/83), [#87](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/87), [unsloth #31](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/31).
  - Related weight/LoRA community projects referenced for comparison: [pbomaster/Qwen4-35B-A3B-KO-Gate-GGUF](https://huggingface.co/pbomaster/Qwen4-35B-A3B-KO-Gate-GGUF), [mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF](https://huggingface.co/mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF), [soyaakinohara/Qwen4-35B-A3B-ja-fixed-GGUF](https://huggingface.co/soyaakinohara/Qwen4-35B-A3B-ja-fixed-GGUF), [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA).

## License and Attribution

- This project (add-on code, CUDA/C++ kernels, tests, benchmarks, and documentation) is open-source software licensed under the **[Apache License 2.0](LICENSE)** (`SPDX-License-Identifier: Apache-2.0`).
- Strata-derived patch anchors retain the [Strata MIT License](licenses/Strata-MIT.txt) (upstream: [Niko1221/Strata](https://github.com/Niko1221/Strata)).
- Unicode Character Database files (`assets/ucd17/`) follow the [Unicode License v3](https://www.unicode.org/license.txt). See [NOTICE](NOTICE) for full attribution notices.
