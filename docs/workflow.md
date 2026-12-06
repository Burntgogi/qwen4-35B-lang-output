# Architecture and Execution Workflow

English · Detailed flowcharts for `qwen4-35B-lang-output` v0.2.0 on Strata `0.1.75.1`.

## 1. End-to-End Request & GPU Decode Pipeline

```mermaid
flowchart TD
    A["Client Request (/v1/chat/completions, /v1/responses, /v1/messages)"] --> B["Service.prepare() · resolve_language_plan()"]
    B --> C{"Policy Active?<br/>(policy-state=auto/on & text path)"}
    C -- "No (off / logprobs / structured-output / abstain)" --> Z["Original Strata Unmodified Path<br/>X-Strata-Lang-Policy: off[/reason]"]
    C -- "Yes (profile=ko|en|ru|ja|zh-Hans|zh-Hant|...)" --> D["Build Dynamic lang_allow<br/>&lt;think&gt;/&lt;/think&gt; (if thinking)<br/>&lt;tool_call&gt;/&lt;/tool_call&gt; (if tools)<br/>quoted preserve_literals (valid UTF-8 only)"]
    D --> E["Strata Engine Decode Window (T = 1..5, --spec, --pipeline-windows 2)"]
    E --> F{"Theorem 4 Fast-Path?<br/>greedy & no penalties &<br/>h_out[0..T-1] all valid"}
    F -- "Yes (~99.8% of greedy rows)" --> G["Skip 248K FP32 logits & all 3 GPU kernels<br/>(~0.00 us overhead, mathematically exact)"]
    F -- "No (sampled or forbidden greedy argmax)" --> H["Pass 1: L2-Resident Bitset Mask + Stats<br/>(<=124 KiB root masks in L2, 0 PCIe)"]
    H --> I{"Margin-Aware MTHR?<br/>mthr_delta > 0 &<br/>max_forbid > max_valid + margin"}
    I -- "Yes" --> J["Pass 2: Boost Valid Target-Script Logits (+delta)"]
    I -- "No" --> K["Upstream Strata Sampler (q4lp_strict=true)"]
    J --> K
    K --> L["Pass 3: Sentinel Guard (-1/-2) + GPU Telemetry + Auto-Reset"]
    G --> M["Commit Barrier (before ver.commit / pl_commit_async)"]
    L --> M
    M --> N["VisibleStreamGuard (UTF-8 + channel + literal quota verification)"]
    N --> O["Stream Response + X-Strata-Lang-Policy: strict;profile=..."]
```

## 2. Byte-Level UTF-8 Context Sensitivity (Why Static Token Banning Fails)

```mermaid
flowchart LR
    R["Root State (0)"] -->|"Token 32481 (0xED 0x99)"| S1["Mid-Scalar Hangul State"]
    R -->|"Token 95724 (0xE4 0xB8)"| X1["BLOCKED (Han Lead Bytes)"]
    S1 -->|"Token 231 (0x89) ALLOWED"| H1["Completes '홉' (U+D649) -> Root (1)"]
    R -->|"Token 231 (0x89) at Root"| X2["BLOCKED (Orphan Continuation)"]
```

## 3. Install, Verify, and Zero-Restart Rollback Lifecycle

```mermaid
flowchart LR
    P1["1. release.py prepare<br/>Export clean Strata HEAD + compile .q4lp tables<br/>(policy-state starts OFF)"] --> P2["2. CMake + CUDA Build<br/>STRATA_GEOMETRY=q4_lite, sm_86<br/>(GPU hidden during build)"]
    P2 --> P3["3. Smoke OFF Check<br/>smoke.py --disabled<br/>Confirm off-path parity"]
    P3 --> P4["4. release.py enable<br/>policy-state -> auto (zero restart)"]
    P4 --> P5["5. Live Audit<br/>smoke.py + benchmarks/live_audit.py"]
    P5 -- "Any issue" --> P6["Instant Kill-Switch<br/>release.py disable (zero restart)<br/>or restore backup binary"]
```
