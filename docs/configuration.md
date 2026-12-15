# Configuration, Request API & Telemetry (`v0.4.1`)

## 1. Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `STRATA_LANG_POLICY_STATE` | *(required)* | Path to the 1-line kill-switch file (`off` or `auto`). Toggled without restarting Strata via `release.py enable/disable`. |
| `STRATA_Q4LP_DIR` | *(required)* | Directory containing compiled `.q4lp` tables (`<profile>.q4lp`). |
| `STRATA_Q4LP_MTHR` | `2.0` | Target-script logit boost delta on `ko` when `max_forbid > max_valid + margin`. |
| `STRATA_Q4LP_MARGIN` | `0.5` | Lead margin required before MTHR fires (keeps normal technical English untouched). |
| `STRATA_DEFAULT_PROFILE` | *(unset)* | Optional operator fallback for pure-Latin tool/wrapper turns. Set `ko-open` to allow `Hang + Latn` with `mthr=0.0` (`strict;profile=ko;tier=open`). |
| `STRATA_LANG_TELEMETRY_LOG` | *(unset)* | Optional JSONL path for privacy-safe routing metadata (zero prompt text, zero secrets). |
| `STRATA_Q4LP_INJECT_DIRECTIVE` | `0` (`unset`) | Set `1` to opt into legacy `messages[0]` directive prepending in `auto` mode (off by default to preserve long KV prefix caches). |

## 2. Per-Request `language_policy` API

Pass an optional `language_policy` object in `/v1/chat/completions`, `/v1/responses`, or `/v1/messages`:

```json
"language_policy": {
  "mode": "auto",
  "target": "ko",
  "tool_policy": "passthrough",
  "preserve": ["累计", "事项"],
  "allow_structured": false
}
```

- **`mode`**: `"auto"` (default), `"strict"`, `"sealed"`, `"off"`. Note: Strata's streaming `Service.run` rejects `"sealed"` fail-closed (HTTP 400) because buffered end-to-end drift verification runs only on non-streaming sealed callers.
- **`target`**: Any of the 16 supported profile IDs (`ko`, `ko-cjk`, `en`, `de`, `fr`, `es`, `pl`, `vi`, `sr-Latn`, `ru`, `uk`, `sr-Cyrl`, `ru-strict-script`, `ja`, `zh-Hans`, `zh-Hant`). In `q4lp-profile-v4`, non-Latin primary profiles restrict Latin to ASCII (`cp < 128`) and block non-ASCII Latin diacritics/fullwidth letters.
- **`tool_policy`**: `"passthrough"` (default) or `"ascii_plus_target"` (opt-in, currently requires explicit `target="ko"` — applies the `ko` DFA inside `<tool_call>…</tool_call>` with MTHR suppressed and `</tool_call>` allowed at UTF-8 ROOT only).
- **`preserve`**: Explicit out-of-profile foreign literals allowed verbatim (in-profile literals need no extra mask tokens). In `auto` mode, heuristic quote extraction is restricted to implicit non-structured requests and bound preserve phrasing.
- **`allow_structured`**: Explicit opt-in (`true`) for Strata's `prompt_and_validate` JSON structured output (`json_object` / `json_schema`). Requires an explicit `target` whose script allows ASCII JSON syntax (e.g., `ko`, `en`; `ru-strict-script` remains fail-closed).
- **Response header**: `X-Strata-Lang-Policy: strict;profile=ko` (or `strict;profile=ko;tier=open`, `strict;profile=ko-cjk;tier=open`, `off`, `off/abstain`, `off/non-text`, `off/structured-output`, `off/multilingual`).

## 3. Routing & Channel Behavior (`Script Lattice / Invariant U` + `CHAN_THINK` + `CH_TOOL`)

- Pure-function scan over all human turns in `messages` (skips `tool_result` / `function_call_output` parts, strips agent/IDE XML wrappers, recognizes `Translate <path/object> from <src> to|into <dst>` directives, and excludes cautionary Han examples such as `东西/然后` near warning cues).
- Never infers a Latin-only `en` mask when `tools` or harness wrappers are present.
- Scopes incompatible non-Latin script checks to the most recent 2 non-Latin human turns; when `ko-cjk.q4lp` is present, Hangul + Kana/Han i18n sessions degrade safely to `strict;profile=ko-cjk;tier=open` (blocking Arabic/Cyrillic/non-ASCII Latin) instead of `off/multilingual`.
- **`CHAN_THINK` &amp; `CH_TOOL` channel separation**: On every generation pass, the engine runs unified forward per-turn detection (`detect_turn_initial_channel` after the last `<|im_start|>` turn marker) to enter `CHAN_THINK` (for `<think>` prefill), `CHAN_TOOL` (for forced `<tool_call>`), or `CHAN_VIS` (including wrap-up 2nd pass after `</think>`). Inside `<think>…</think>`, language masking and MTHR are suppressed while UTF-8 completion boundaries are enforced; inside `<tool_call>…</tool_call>`, `passthrough` (default) or `ascii_plus_target` (opt-in `ko`) applies with EOS blocked and closing tag enforced on the final budget slot.
- Certified non-batch Qwen `GENI` engines (`INFO q4lp_geni=1`, excluding Hy4/Inkling/Ling32/q4s/`Hy4FlashPictures`) keep language protection active on image-bearing turns and subsequent follow-up turns (preserving human text in `text+image` messages and logging `img_cur`/`img_hist` in telemetry). Audio/video/file and uncertified multimodal paths still abstain (`off/non-text`) fail-closed.
- Leaves `messages[0]` untouched in `auto` mode so long KV prefix caches stay warm.

## 4. Telemetry & Audit Commands

```bash
# Summarize privacy-safe routing JSONL + Strata GPU engine log
python3 benchmarks/analyze_telemetry.py \
  --telemetry "$RUNTIME/routing-telemetry.jsonl" \
  --engine-log /path/to/engine-mainstream.log

# Full 15-case adversarial + A/B throughput audit
python3 benchmarks/live_audit.py \
  --host 127.0.0.1 --port 18086 \
  --model qwen4-35b-a3b-ud-q8_k_xl \
  --state-file "$RUNTIME/policy-state"

# Run local test suite (optional QWEN4_ASSETS_DIR unlocks 5 full-vocab/Strata tests)
python3 -m pytest -v
```
