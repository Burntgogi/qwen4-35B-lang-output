<p align="center"><a href="README.md">English</a> · <strong>한국어</strong></p>

<h1 align="center">qwen4-35B-lang-output<br>Strata용 Qwen4 제로-오버헤드 다국어 출력 정책</h1>

<p align="center">Strata 0.1.75.1~0.1.77(MTP·Qwen4 DFlash2)에서 모델 가중치를 건드리지 않고 한국어·영어·러시아어·독일어·폴란드어 등 15개 언어의 이질 스크립트(한자·키릴 등) 누출을 0%로 차단하는 UTF-8 바이트 DFA + L2 GPU 비트셋 + Theorem 4 Greedy Fast-Path + Margin-Aware MTHR 애드온.</p>

<p align="center">
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/index.ko.html"><img src="docs/assets/infographic-ko.png" width="100%" alt="qwen4-35B-lang-output 작동 구조, Theorem 4 Fast-Path, Margin-Aware MTHR, 실서버 벤치마크 1장 인포그래픽"></a>
</p>

<p align="center">
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/index.ko.html"><strong>인터랙티브 가이드 열기 (한국어)</strong></a> ·
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/">Interactive Guide (English)</a> ·
  <a href="docs/assets/infographic-ko.png">1장 인포그래픽 (한국어)</a> ·
  <a href="docs/assets/infographic-en.png">One-Page Infographic (EN)</a>
</p>

<p align="center">
  <a href="#작동-원리">작동 원리</a> ·
  <a href="#지원-언어-15개-프로파일">지원 언어 (15)</a> ·
  <a href="#실서버-검증-결과">실측 결과</a> ·
  <a href="docs/community-verification.md">커뮤니티 사례 검증</a> ·
  <a href="#설치-방법">설치 방법</a> ·
  <a href="#검증-및-롤백">검증·롤백</a> ·
  <a href="docs/workflow.md">작동 흐름도</a> ·
  <a href="docs/security-audit.ko.md">보안·개인정보 감사</a>
</p>

> [Burntgogi/qwen38-fn-ko-output](https://github.com/Burntgogi/qwen38-fn-ko-output)의 Qwen4 다국어 후속 프로젝트입니다. **Strata 0.1.75.1 ~ 0.1.77 (`v0.2.29`)**(`q4_lite`, `--pipeline-windows 2`, `--layer-split`, MTP 및 Qwen4 DFlash2 추측 디코딩)과 **15개 언어 프로파일**을 대상으로 독립 저장소로 구성했습니다.

---

## 왜 이 방식이 필요한가

Qwen4-35B-A3B 같은 다국어 MoE 모델은 한국어·영어·유럽어 장문 생성이나 샘플링(`temp > 0`) 중 간헐적으로 한자나 키릴 문자를 섞어 출력합니다.

- **단순 토큰 차단이 깨지는 이유**: Qwen4의 248,320개 바이트 BPE 어휘는 UTF-8 연속 바이트 토큰을 여러 문자가 공유합니다. 예를 들어 토큰 `231`(`0x89`)은 `32481`(`0xED 0x99`) 뒤에서는 한글 `홉`을 완성하지만, `95724`(`0xE4 0xB8`) 뒤에서는 한자 `三`을 완성합니다. 토큰 `231`을 일괄 금지하면 정상 한국어가 깨집니다.
- **LoRA 단독 적용의 한계**: 35B MoE + PLE + MTP 모델을 양자화(`UD-Q8_K_XL`, `UD-Q6_K_XL`)마다 재학습·머지·재양자화하는 비용이 크고, 추론·코딩 성능 저하 위험이 있으며, 샘플링 환경에서 누출 `0%`를 수학적으로 보장할 수 없습니다.
- **이 애드온의 해결 방식**: 모델 가중치는 1비트도 바꾸지 않고, UTF-8 바이트 상태기계(DFA)와 GPU L2 상주 비트셋(~124 KiB)으로 디코딩 시점에 허용 문자만 통과시킵니다.

## 작동 원리

```mermaid
flowchart LR
    A["HTTP 요청<br/>OpenAI / Responses / Anthropic"] --> B["Service.prepare()<br/>언어 라우팅 &amp; lang_allow 생성"]
    B --> C{"정책 활성?"}
    C -- "아니오 (off / abstain)" --> Z["기존 Strata 원본 경로<br/>0% 변경"]
    C -- "예" --> D["디코딩 윈도우 (T = 1..6, --spec 6 기준 / 최대 16)<br/>MTP / DFlash2 &amp; --pipeline-windows 2"]
    D --> E{"Theorem 4 Fast-Path?<br/>Greedy &amp; 전 행 argmax 유효"}
    E -- "예 (Greedy ~99.8%)" --> G["248K 로짓 전개 및<br/>GPU 커널 3개 전체 생략 (~0 us)"]
    E -- "아니오 (샘플링 또는 누출 스파이크)" --> F["GPU L2 비트셋 마스킹<br/>+ Margin-Aware MTHR<br/>+ 센티넬 가드 (-1/-2)"]
    G --> H["커밋 배리어<br/>(KV 커밋 직전 검증)"]
    F --> H
    H --> I["VisibleStreamGuard<br/>+ X-Strata-Lang-Policy 헤더"]
```

1. **요청 분류(`v0.2.1` Script Lattice / Invariant U) 및 동적 `lang_allow`** ([serving.py](qwen4_lang_policy/serving.py), [registry.py](qwen4_lang_policy/registry.py)): 모든 사용자 턴을 순수 함수로 스캔하고(`tool_result`/`function_call_output` 제외, 에이전트·IDE XML 래퍼 제거), `tools`나 하네스 래퍼가 활성화된 상태에서는 Latin 전용 `en` 마스크를 자동 추론하지 않습니다. `auto` 모드에서는 긴 KV 프리픽스 캐시 보존을 위해 `messages[0]`을 변형하지 않습니다. `<tool_call>`/`</tool_call>`, `<think>`/`</think>` 및 인용 보존 요청(`preserve_literals`)만 동적 `lang_allow`로 허용합니다.
2. **UTF-8 바이트 DFA + 인수분해 비트셋** ([ucd.py](qwen4_lang_policy/ucd.py), [qwen4_policy.hpp](native/qwen4_policy.hpp)): 고정된 Unicode 17.0.0(`UCD-17.0.0`) 기준으로 `< 124 KiB` `.q4lp` 테이블을 컴파일합니다. 토크나이저가 같으면 `UD-Q8_K_XL`, `UD-Q6_K_XL` 등 어떤 양자화에서도 재컴파일 없이 재사용됩니다.
3. **Theorem 4 Greedy Optimistic Fast-Path** ([qwen4_strata_bridge.hpp](native/qwen4_strata_bridge.hpp)): 페널티 없는 Greedy 디코딩에서 Strata의 unmasked argmax(`h_out[0..T-1]`)가 전 행 유효하면 248,320 FP32 로짓 전개와 GPU 커널 3개를 수학적 무손실로 전부 생략합니다.
4. **GPU L2 상주 마스킹 + Margin-Aware MTHR** ([qwen4_gpu_mask.cuh](native/qwen4_gpu_mask.cuh)): 마스킹이 필요한 스텝에서는 GPU L2에 상주한 루트 비트셋을 PCIe 전송 0바이트로 적용합니다. 금지 토큰이 유효 1순위를 `margin(0.5)` 이상 앞설 때만 대상 언어 토큰에 `+2.0` 부스트를 걸어 어색한 영어 대체 대신 자연스러운 한국어를 살리고, 정상 영어 기술어(`HTTP`, `Python`, `API`)는 100% 그대로 둡니다.
5. **Fail-Closed 센티넬·커밋 배리어·스트림 가드**: 빈 후보 집합(`-1`)·NaN/Inf(`-2`) 발생 시 KV 커밋 전에 중단하고, `ver.commit()`/`pl_commit_async()` 직전 커밋 배리어와 `VisibleStreamGuard`로 이중 검증합니다.

상세 흐름도: [docs/workflow.md](docs/workflow.md).

## 지원 언어 (15개 프로파일)

**UCD 17.0.0** 기준 **15개 프로파일**을 지원합니다([ucd.py](qwen4_lang_policy/ucd.py)). `release.py prepare --profiles ...`로 필요한 프로파일 `.q4lp` 테이블을 생성합니다.

| 구분 | 프로파일 | 허용 스크립트 | 이질 스크립트 누출 보장 |
| --- | --- | --- | --- |
| 한국어 | `ko` | `Hang + Latn` (+ CJK 구두점) | 한자·키릴·가나 **0%** |
| 영어·라틴계 | `en`, `de`, `fr`, `es`, `pl`, `vi`, `sr-Latn` | `Latn` | 한자·한글·키릴·가나 **0%** |
| 키릴계 | `ru`, `uk`, `sr-Cyrl`, `ru-strict-script` | `Cyrl + Latn` (`strict`는 `Cyrl` 단독) | 한자·한글·가나 **0%** |
| 일본어 | `ja` | `Hani + Hira + Kana + Latn` | 한글·키릴 **0%** |
| 중국어 | `zh-Hans`, `zh-Hant` | `Hani (+ Bopo) + Latn` | 한글·키릴·가나 **0%** |

### 솔직한 적용 범위와 한계

- **동일 스크립트 간 전환**: 서로 다른 문자 체계 간 누출(예: `ko`/`en`/`ru` 속 한자)은 GPU에서 수학적 0%로 차단하지만, 같은 라틴 문자를 쓰는 언어 간 전환(`en`↔`de`/`fr`)이나 간체·번체 공통 한자는 문자표만으로 구분할 수 없어 프롬프트 지시와 [serving.py](qwen4_lang_policy/serving.py) 드리프트 감지기로 보완합니다.
- **우회(Pass-through) 경로**: `response_format` 구조화 출력, `logprobs`, 이미지 입력, 다국어 병렬 표 요청은 `auto` 모드에서 자동으로 비적용(`X-Strata-Lang-Policy: off/...`)되며, `mode: "strict"` 강제 시 HTTP 400을 반환합니다. 단, Strata의 `prompt_and_validate` 기반 JSON(`json_object`/`json_schema`)에서 한국어 번역 결과 등 JSON 값 내부의 한자·가나·키릴 차단이 필요한 경우 `language_policy: {"mode": "strict", "target": "ko", "allow_structured": true}`로 명시적 opt-in이 가능합니다(`ko`는 ASCII JSON 키·영문을 모두 허용하며 `ru-strict-script`는 fail-closed 차단 유지).
- **검증 대상 버전**: **Strata 0.1.75.1**(`e654c31512de7dce66cd767c210ffb28d8e26fb9`, MTP) 및 **Strata 0.1.77 / `v0.2.29`**(`3f72fa282`, MTP·Qwen4 DFlash2 `--draft dflash2 --draft-tap block-input --spec 6`, `STRATA_GEOMETRY=q4_lite`, CUDA `sm_86`) 기준으로 검증했습니다.

## 실서버 검증 결과

외부 판정 스크립트([benchmarks/live_audit.py](benchmarks/live_audit.py))로 두 대의 CUDA Linux 실서버(`--pipeline-windows 2`, `--layer-split`, MTP 추측 디코딩)에서 측정한 실측치입니다:

| 서버 사양 | 양자화 | Greedy A/B (`temp=0.0`, 256 tok 중앙값) | Sampled A/B (`temp=0.6`, 256 tok 중앙값) | 700토큰 장문 한자 누출 (`temp=0.6`) |
| --- | --- | --- | --- | --- |
| Dual RTX 3090 (48 GB VRAM) | `UD-Q8_K_XL` + BF16 PLE | `OFF 192.92` vs `AUTO 191.09 tok/s` (**99.05%**) | `OFF 192.01` vs `AUTO 192.88 tok/s` (**100.45%**) | `OFF`: 최대 **10자** · `AUTO`: **0자** |
| RTX 3070 Ti + RTX 3070 (16 GB VRAM) | `UD-Q6_K_XL` + Q8_0 PLE | `OFF 77.31` vs `AUTO 73.15 tok/s` (**94.62%**) | `OFF 82.29` vs `AUTO 74.18 tok/s` (**90.14%**)¹ | `OFF`: 최대 **9자** · `AUTO`: **0자** |

¹ 16 GB VRAM 부분 오프로드 환경에서는 PCIe expert 스트리밍으로 인해 회차별 자연 편차(`67–98 tok/s`)가 큽니다.

### 주요 기능·GPU 텔레메트리 실측 (Dual RTX 3090, `v0.2.0`)

- **Theorem 4 Fast-Path 적중률**: Greedy A/B `901 / 903`행(**99.78%**), Thinking(`17 * 23 = 391`) `420 / 421`행(**99.76%**).
- **Tool Calling (`get_weather`)**: `OFF`/`AUTO` 모두 정상 호출 (`extra_allow=4`: `<think>`, `</think>`, `<tool_call>`, `</tool_call>`).
- **인용 외국어 보존 (`'累计'`, `'事项'`)**: 두 인용어 보존 + 미인용 한자 `0자`, GPU 텔레메트리에서 미인용 한자 1순위 `4회` 차단 및 MTHR `4회` 발동 확인.
- **강제 중국어 프롬프트 압박 (`strict`/`ko`)**: 한자 `0자`, GPU 1순위 차단 `2회` + MTHR `2회` 발동 확인.
- **자동 테스트 (`v0.2.4`)**: 오프라인 `pytest` **69 통과, 5 스킵** (`v0.2.3` 검증에 명시적 `allow_structured` JSON opt-in·fail-closed 검증 및 최근 비라틴 턴 윈도우 복구 회귀 테스트 추가).
- **실사용 에이전트 텔레메트리 (`v0.2.1`)**: 실서버 2대 툴콜 트래픽 223건(`tools=True` 99.1%, 한국어 후속 영어 툴 턴 74.4%)에서 `en` 오추론 **0건**, 스트림 가드 위반 **0건** 확인.
- **Qwen4 DFlash2 실서버 검증 (`v0.2.2`, Strata `0.1.77`)**: Dual RTX 3090(`UD-Q8_K_XL` + BF16 PLE, `512K` 컨텍스트, `--kv int8`, `--draft dflash2 --draft-tap block-input --spec 6`, RAM 스필 `0.00 GiB`)에서 한국어 디코드 **223.1 tok/s**, 15K 프리필 **8,486 tok/s**, 정상 한국어 `rows=213` / `fast_greedy=213` / `cjk_chars=0`, 강제 한자 유도 프롬프트에서 `cjk_chars=0` (`gpu_masked=1`, `forbid_top1_blocked=1`, `mthr_triggered=1`) 실측 검증 완료. RTX 3070 Ti + RTX 3070(`UD-Q6_K_XL`, Strata `0.1.77`) 배포 및 검증 완료.

### 커뮤니티 보고 누출 사례 검증 (2026-11 ~ 2026-12)

최근 3주간 HuggingFace Discussions([`#45`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45), [`#82`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/82), [`#83`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/83), [`#87`](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/87), [`unsloth #31`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/31))와 한국·일본·유럽 커뮤니티에서 보고된 실제 Qwen4-35B-A3B 누출 사례를 [`benchmarks/community_audit.py`](benchmarks/community_audit.py)로 Dual RTX 3090(`UD-Q8_K_XL`, `temp=0.7`)에서 `OFF` vs `AUTO` 실측 검증했습니다:

- **한국어 코드 주석 (`ko`)**: `OFF`에서 **중국어 간체 5자(`解决的问题`)** 누출 → `AUTO` **0자** (`forbid_top1_blocked=1`, `mthr=1`, `155.8 → 162.4 tok/s`).
- **러시아어 순수 키릴 산문 (`ru-strict-script`, `#87`)**: `OFF`에서 **영단어 5개(`These Special dried reeds dwelling`)** 누출 → `AUTO` **0개** (`forbid_top1_blocked=4`, `121.8 → 125.7 tok/s`).
- **한국어 Thinking ON (`ko`), 독일어 RAG (`de`, `#83`), 폴란드어 ML (`pl`, `#82`)**: `AUTO`에서 이질 스크립트 누출 **0건** 유지 및 응답당 GPU top-1 금지 스파이크 **1~2회** 실시간 차단 확인.
- **정직한 경계**: 라틴 허용 프로파일(`de`/`pl`/`ja`) 내 뜬금 영어 단어나 일본어(`ja`) 내 비JIS 간체자는 대상 언어와 동일한 유니코드 스크립트(`Latn`/`Hani`)를 공유하므로 순수 UCD 스크립트 마스킹만으로는 강제 차단되지 않습니다. 상세 출처·수치·보완책: [docs/community-verification.md](docs/community-verification.md).

## 설치 방법

### 사전 요구사항

- Linux + NVIDIA CUDA 툴킷(`nvcc` 12.x/13.x), CMake, Ninja/Make, Git, Python 3.12+
- 정상 작동 중인 Qwen4-35B-A3B Strata 팩 및 프로필 JSON

### 1. 격리 런타임 준비 및 `.q4lp` 테이블 컴파일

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

`prepare`는 `git --no-replace-objects`와 `tarfile(..., filter="data")`로 깨끗한 `HEAD`를 복사해 5개 파일 패치와 `.q4lp` 컴파일을 수행하며, 초기 `policy-state`를 안전하게 `off`로 설정합니다.

### 2. 패치된 `strata` 빌드 (`q4_lite`)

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

### 3. 환경변수 설정 후 서버 시작

```bash
export STRATA_LANG_POLICY_STATE="$RUNTIME/policy-state"
export STRATA_Q4LP_DIR="$RUNTIME/tables"
export STRATA_Q4LP_MTHR=2.0
export STRATA_Q4LP_MARGIN=0.5
export PYTHONPATH="$RUNTIME/source/terminal:${PYTHONPATH:-}"

# v0.2.1 선택 운영 환경변수 (저장소 기본값은 모두 미설정):
# export STRATA_DEFAULT_PROFILE=ko-open                     # 순수 라틴 툴/래퍼 요청 기본 폴백: Hang+Latn 허용, 한자 차단, MTHR 비활성
# export STRATA_LANG_TELEMETRY_LOG="$RUNTIME/routing-telemetry.jsonl"  # 프라이버시 안전 메타데이터 JSONL (프롬프트 원문 미기록)
# export STRATA_Q4LP_INJECT_DIRECTIVE=1                     # auto 모드에서 messages[0] 지시문 주입 옵트인 (기본 OFF로 KV 캐시 보존)
```

수집된 라우팅·GPU 텔레메트리 집계:

```bash
python3 benchmarks/analyze_telemetry.py \
  --telemetry "$RUNTIME/routing-telemetry.jsonl" \
  --engine-log /path/to/engine-mainstream.log
```

## 검증 및 롤백

```bash
# 1. OFF 상태 기준선 검증
STRATA_API_KEY="$YOUR_KEY" python3 smoke.py --port 18086 --disabled

# 2. 서버 재기동 없이 정책 활성화
python3 release.py enable --runtime "$RUNTIME"
STRATA_API_KEY="$YOUR_KEY" python3 smoke.py --port 18086

# 3. 15개 적대적·기능·A/B 전체 감사
python3 benchmarks/live_audit.py \
  --host 127.0.0.1 --port 18086 \
  --model qwen4-35b-a3b-ud-q8_k_xl \
  --state-file "$RUNTIME/policy-state"

# 4. 재기동 없는 즉시 해제 (다음 요청부터 적용)
python3 release.py disable --runtime "$RUNTIME"
```

## 참고 및 원 출처

- **업스트림 추론 엔진**: [Niko1221/Strata](https://github.com/Niko1221/Strata) (`0.1.75.1` 커밋 `e654c31512de7dce66cd767c210ffb28d8e26fb9` ~ `0.1.77` / `v0.2.29` 커밋 `3f72fa282`, MIT License) — 패치 대상 엔진 및 파생 앵커 원 출처.
- **선행 아키텍처 참고**: [Burntgogi/qwen38-fn-ko-output](https://github.com/Burntgogi/qwen38-fn-ko-output) — Qwen 3.8 Flash Next 한국어 출력 정책 선행 저장소 및 문서 구조 참고.
- **대상 모델 및 평가 양자화**: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (248,320 바이트 BPE 어휘) 및 [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (실서버 벤치마크에 사용한 `UD-Q8_K_XL`, `UD-Q6_K_XL`).
- **유니코드 문자 데이터베이스**: [Unicode Character Database (UCD) 17.0.0](https://www.unicode.org/Public/17.0.0/ucd/) ([Unicode License v3](https://www.unicode.org/license.txt)).
- **커뮤니티 누출 보고 및 비교 참고 프로젝트 (2026-11 ~ 2026-12)**:
  - 토론 출처: [Qwen4-35B-A3B #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45), [#82](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/82), [#83](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/83), [#87](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/87), [unsloth #31](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/31).
  - 비교 참고한 가중치·LoRA 커뮤니티 프로젝트: [pbomaster/Qwen4-35B-A3B-KO-Gate-GGUF](https://huggingface.co/pbomaster/Qwen4-35B-A3B-KO-Gate-GGUF), [mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF](https://huggingface.co/mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF), [soyaakinohara/Qwen4-35B-A3B-ja-fixed-GGUF](https://huggingface.co/soyaakinohara/Qwen4-35B-A3B-ja-fixed-GGUF), [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA).

## 라이선스 및 고지

- 본 프로젝트(애드온 코드·CUDA/C++ 커널·테스트·벤치마크·문서)는 **[Apache License 2.0](LICENSE)** (`SPDX-License-Identifier: Apache-2.0`) 오픈소스 라이선스로 배포합니다.
- Strata 파생 패치 앵커는 [Strata MIT License](licenses/Strata-MIT.txt)를 유지합니다(원 출처: [Niko1221/Strata](https://github.com/Niko1221/Strata)).
- UCD 17.0.0 파일(`assets/ucd17/`)은 [Unicode License v3](https://www.unicode.org/license.txt)를 따릅니다. 상세 고지는 [NOTICE](NOTICE)를 참고하세요.
