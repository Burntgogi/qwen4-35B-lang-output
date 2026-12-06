# Community-Reported Leakage Verification (2026-11-16 to 2026-12-07)

This report tests **`qwen4-35B-lang-output` (v0.2.0)** against real multilingual leakage bugs reported by the Qwen4-35B-A3B community over the last three weeks, using both deterministic byte-level unit regressions and live `OFF` vs `AUTO` A/B runs on Dual RTX 3090 (`Qwen4-35B-A3B-UD-Q8_K_XL`, Strata `0.1.75.1`, `q4_lite`).

---

## 1. Real Community Sources Collected

| Language | Primary Community Sources (Nov–Dec 2026) | Reported Symptom |
|---|---|---|
| **Korean (`ko`)** | [`pbomaster/Qwen4-35B-A3B-KO-Gate-GGUF`](https://huggingface.co/pbomaster/Qwen4-35B-A3B-KO-Gate-GGUF) (8,517 dl), Korean local-LLM forums | Mid-sentence Simplified Chinese (`解决的问题`, `累计`, `上来`, `事项`, `吗`), Kana, and Cyrillic leaks in prose and code comments; spikes with `temp >= 0.7` and thinking ON. |
| **German (`de`)** | [`Qwen/Qwen4-35B-A3B` Discussion #83](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/83), [#45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45), [`unsloth/Qwen4-35B-A3B-GGUF` #31](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/31) | 4–10% of German RAG answers leak Chinese (`"Die einzige相关信息"`, `"Grundsatz允许"`), Cyrillic (`"соответende"`), or English (`"Ich hope"`). Thinking ON roughly doubles leakage (11% vs 5%). |
| **Polish (`pl`)** | [`Qwen/Qwen4-35B-A3B` Discussion #82](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/82) | Chinese (`"platforma i模型 programowania"`, `"cały训练"`) and Cyrillic suffixes (`"bazodanство"`) in both BF16 and Q4. |
| **Japanese (`ja`)** | [`Qwen/Qwen4-35B-A3B` Discussion #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45), [`mattyatea/...JA-NoZhLeak-GGUF`](https://huggingface.co/mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF) (6,324 dl), [`soyaakinohara/...ja-fixed`](https://huggingface.co/soyaakinohara/Qwen4-35B-A3B-ja-fixed-GGUF) (59,407 dl), [`keitokei1994/...inhibited-zh-korea-eng-gguf`](https://huggingface.co/keitokei1994/unsloth-Qwen4-35B-A3B-inhibited-zh-korea-eng-gguf) | In 274 ELYZA+Rakuda Japanese outputs, stock Qwen4 leaked unintended languages in 75.9% (208/274): Simplified-only Chinese 63.5%, Korean Hangul 10.6%, and stray English (`overnight`, `tiny`, `varied`). |
| **Russian (`ru`)** | [`Qwen/Qwen4-35B-A3B` Discussion #87](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/87) & multilingual reports | CJK/Hangul leaks plus stray English words inside Russian prose (`These`, `Special`, `dried`, `reeds`, `dwelling`). |
| **Community Weight/LoRA Fixes** | [`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) (Rank-37 `lm_head` LoRA, 17.7 MiB, 1,909 dl) | Trains `lm_head` LoRA to suppress cross-language leakage including same-script English in non-English text; requires model-side adapter loading per serving stack. |

---

## 2. Live `OFF` vs `AUTO` Verification (Dual RTX 3090 · `UD-Q8_K_XL`)

Run with [`benchmarks/community_audit.py`](../benchmarks/community_audit.py) at `temperature=0.7`, `top_p=0.9`, `seed=42`, GPU idle before run (`0%` util).

| Case | Profile | `OFF` Leaks (Stock Qwen4) | `AUTO` Leaks (`qwen4-35B-lang-output`) | GPU `forbid_top1_blocked` (`mthr`) | Throughput (`OFF` → `AUTO`) |
|---|---|---|---:|---:|---:|
| **C1: Korean tech doc + code comments** | `ko` | **5 Han chars (`解决的问题`)** | **0** | `1` (`mthr=1`) | `155.8` → **`162.4` tok/s** |
| **C2: Korean Thinking ON (deep trace)** | `ko` | 0 (in this seed) | **0** | **`2`** (`mthr=1`) | `161.0` → `155.5` tok/s |
| **C3: German academic RAG (`#83`)** | `de` | 0 (in this seed) | **0** | **`1`** (`mthr=0`) | `145.0` → **`145.8` tok/s** |
| **C4: Polish ML/DB technical prose (`#82`)** | `pl` | 0 (in this seed) | **0** | **`2`** (`mthr=0`) | `162.0` → `159.6` tok/s |
| **C5: Japanese prose (`#45`)** | `ja` | 0 Hangul/Cyrl *(3 stray Latin words: `varied`, `rou`, `stock`)* | **0 Hangul/Cyrl** *(0 Latin words in this run)* | `0` (`mthr=0`) | `153.9` → `151.0` tok/s |
| **C6: Russian pure-Cyrillic prose (`#87`)** | `ru-strict-script` | **5 English words (`These Special dried reeds dwelling`)** | **0** | **`4`** (`mthr=0`) | `121.8` → **`125.7` tok/s** |

> **What GPU `forbid_top1_blocked` proves even when `OFF` had 0 leaks on a given seed:**  
> Under `C2` (Korean Thinking ON), `C3` (German `#83`), and `C4` (Polish `#82`), the model's top-1 argmax actually attempted to emit a forbidden cross-script token **1 to 2 times per response**, and the L2-resident GPU mask intercepted every single one before KV commit.

---

## 3. Deterministic Byte-Level Regression Tests

[`tests/test_community_cases.py`](../tests/test_community_cases.py) replays exact community-reported leak payloads token-by-token through the compiled UTF-8 DFA tables (**4/4 PASS**):

- `test_hf83_german_han_and_cyrillic_blocked`: `"相关信息"`, `"允许"`, `"соответ"` → **blocked** on `de`; normal German umlauts (`äöüß`) → **allowed**.
- `test_hf82_polish_han_and_cyrillic_blocked`: `"模型"`, `"训练"`, `"ство"` → **blocked** on `pl`; Polish diacritics (`ąćęłńóśźż`) → **allowed**.
- `test_hf45_japanese_hangul_and_cyrillic_blocked`: Hangul & Cyrillic → **blocked** on `ja`; Japanese Kanji/Kana → **allowed**.
- `test_hf87_russian_strict_script_blocks_stray_english_and_han`: stray English (`"overnight"`, `"tiny"`, `"These"`) & Han → **blocked** on `ru-strict-script`; Cyrillic → **allowed**.

---

## 4. Honest Architectural Boundaries (What Script Masking Does NOT Block)

To keep evaluation objective, two community failure modes share the **same Unicode script** as the target language and therefore cannot be eliminated by script-level DFA masking alone:

1. **Same-script English words inside Latin-allowed profiles (`de`, `pl`, `fr`, `es`, `ko`, `ja`, `zh-Hans`)**:  
   Because profiles like `de` and `pl` use the Latin script (and `ko`/`ja`/`zh` keep `Latn` open for API names, identifiers, and code blocks), stray English words like `"Ich hope..."` (German `#83`) or `"overnight"` / `"varied"` (Japanese `#45`) are not hard-blocked by the UTF-8 script mask.
   - **Mitigation today**: Use `*-strict-script` (e.g., `ru-strict-script` or `ko-strict-script`) for non-Latin prose with no code/English terms — as proven in **C6**, `ru-strict-script` cut `5` stray English words down to **`0`** (`forbid_top1_blocked=4`).
   - **Complementary approach**: For Latin-script languages (`de`, `pl`) or mixed code+prose, combine `qwen4-35B-lang-output` (100% hard cross-script guarantee) with system prompt steering or an `lm_head` LoRA such as `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`.
2. **Simplified-only Hanzi inside Japanese (`ja`)**:  
   Unicode assigns both Japanese Kanji and Simplified-only Chinese Hanzi (`濑`, `这`, `为`) to the single `Hani` script. Pure UCD `Hani` masking guarantees **0% Hangul (eliminating the 10.6% Hangul leak in `#45`) and 0% Cyrillic**, while blocking non-JIS Simplified-only Hanzi requires a JIS X 0208/0213 character-subset table on top of the DFA (planned as an optional `ja-jis` profile).
