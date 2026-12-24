<p align="center"><a href="README.md">English</a> · <strong>한국어</strong></p>

<h1 align="center">qwen4-35B-lang-output</h1>

<p align="center"><strong>Strata 0.1.75.1–0.1.93</strong>(MTP·Qwen4 DFlash2)에서 모델 가중치를 건드리지 않고 16개 프로파일의 이질 스크립트 혼입을 0%로 차단하는 UTF-8 바이트 DFA(<code>q4lp-profile-v4</code>) + GPU L2 비트셋(&lt;124 KiB) + Theorem 4 Fast-Path + Margin-Aware MTHR + <code>CHAN_THINK</code>·<code>CH_TOOL</code> 채널 분리 애드온.</p>

<p align="center">
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/index.ko.html"><img src="docs/assets/infographic-ko.png" width="100%" alt="qwen4-35B-lang-output v0.3.0 요약 인포그래픽"></a>
</p>

<p align="center">
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/index.ko.html"><strong>인터랙티브 가이드 (한국어)</strong></a> ·
  <a href="https://burntgogi.github.io/qwen4-35B-lang-output/">Interactive Guide (EN)</a> ·
  <a href="https://github.com/Burntgogi/qwen4-35B-lang-output/releases/tag/v0.4.1">v0.4.1 릴리스</a> ·
  <a href="docs/benchmarks.md">실측·텔레메트리</a> ·
  <a href="docs/configuration.md">API·환경변수</a> ·
  <a href="docs/workflow.md">작동 흐름도</a>
</p>

---

## 핵심 요약 (`v0.4.1`)

| 항목 | 실측 결과 |
| --- | --- |
| **Dual RTX 3090 (MTP, `UD-Q8_K_XL`)** | Greedy **99.05%** (`191.1 / 192.9 tok/s`, Fast-Path `99.8%`) · Sampled **100.45%** (`192.9 / 192.0 tok/s`) |
| **Dual RTX 3090 (DFlash2, `0.1.77`)** | 디코드 **223.1 tok/s** · 15K 프리필 **8,486 tok/s** · 실사용 GPU 차단 **1,962회** / MTHR 복구 **1,165회** |
| **`q4lp-profile-v4` 비ASCII Latin 차단 (`v0.4.0`)** | 비라틴 주 언어 프로파일(`ko`, `ko-cjk`, `ja`, `zh-*`, `ru`, `uk`, `sr-Cyrl`)에서 비ASCII `Latn` 1,440자(`cụ`, `nhóm`, `görün`, `Đ`, `café`, 전각 영문) 차단, ASCII 52자·`Zyyy` 기호(`° × —`) 유지. `.q4lp` 테이블 재컴파일 필요. |
| **`CHAN_THINK` &amp; `CH_TOOL` (`v0.4.0`)** | `<think>…</think>` 전용 패스스루(UTF-8 경계 보호·MTHR 억제) + 턴 단위 순방향 채널 복원(강제 `<tool_call>`·wrap-up 2패스) + 요청별 `tool_policy="ascii_plus_target"` 한국어 도구 본문 보호 |
| **라우팅·`GENI`·안전성 (`v0.3.1`–`v0.4.1`)** | 인증된 비배치 Qwen `GENI` 이미지 입력 정식 지원(`INFO q4lp_geni=1` 핸드셰이크·재시작 리셋·`text+image` 혼합 텍스트 보존), 네이티브 SHA-256 매니페스트·토크나이저 바인딩, 스레드 안전 정책 캐시, `Translate ... from <src> to <dst>` 인식, 주의 한자(`东西/然后`) 제외, float32 MTHR 포화, Strata `Service.run` `sealed` fail-closed |
| **자동 테스트** | `pytest` **108 통과** (로더·벤치마크 보안, 전체 248K 어휘·Strata 패치, 멀티모달 `GENI` 핸드셰이크·라우팅 회귀, C++20 `spec=6` `CHAN_THINK`·`CH_TOOL`·`STRATA_FOLLOW` 배리어 하네스 포함) |

## 빠른 시작

Linux, CUDA(`nvcc` 12.x/13.x), CMake, Ninja/Make, Git, Python 3.12+ 및 Strata `0.1.75.1–0.1.93` 체크아웃·Qwen4 팩이 필요합니다.

엔진 `0.1.77`부터 `0.1.93`까지 각 버전의 소스 파일 5개에 패치를 적용해 확인했습니다. V100 CUDA 빌드는 `0.1.81`과 `0.1.93`에서 확인했습니다. `0.1.81`부터 정책이 활성화된 요청은 메모리 부족으로 재시도할 때도 선형 검증을 사용합니다. 그 외 요청은 Strata의 기본 조건에 따라 Tree16을 사용할 수 있습니다. `0.1.89–0.1.93`의 정책 적용 경로는 단일 슬롯을 대상으로 하며 직접 슬롯 검증과 별도 토큰 마스크 조합은 지원하지 않습니다.

```bash
# 1. 격리 런타임 준비 및 .q4lp 테이블 컴파일 (원본 Strata 체크아웃 무변경)
RUNTIME="$HOME/.local/share/qwen4-35B-lang-output/v0.4.1"
python3 release.py prepare --strata /path/to/Strata --pack /path/to/qwen4-pack \
  --runtime "$RUNTIME" --profiles ko,ko-cjk,en,ru,ja,zh-Hans,zh-Hant

# 2. 패치된 strata 빌드 (GPU 아키텍처: 86=RTX30, 89=RTX40, 120=RTX50)
CUDA_VISIBLE_DEVICES="" cmake -S "$RUNTIME/source/engine" -B "$RUNTIME/build-q4_lite" \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_RPATH='$ORIGIN'
CUDA_VISIBLE_DEVICES="" cmake --build "$RUNTIME/build-q4_lite" --target strata -j "$(nproc)"

# 3. 런처 환경변수 설정 후 검증 (서버 재기동 없이 즉시 활성화·해제)
export STRATA_LANG_POLICY_STATE="$RUNTIME/policy-state"
export STRATA_Q4LP_DIR="$RUNTIME/tables"
export STRATA_Q4LP_MTHR=2.0 STRATA_Q4LP_MARGIN=0.5
export PYTHONPATH="$RUNTIME/source/terminal:${PYTHONPATH:-}"

STRATA_API_KEY="$YOUR_KEY" python3 smoke.py --port 18086 --disabled
python3 release.py enable --runtime "$RUNTIME"
STRATA_API_KEY="$YOUR_KEY" python3 smoke.py --port 18086
# 즉시 롤백 (재기동 불필요): python3 release.py disable --runtime "$RUNTIME"
```

## 지원 언어 (16개 프로파일 · UCD 17.0)

| 구분 | 프로파일 | 허용 스크립트 | 차단 보장 |
| --- | --- | --- | --- |
| 한국어 | `ko`, `ko-cjk` | `Hang + ASCII Latn` (`ko-cjk`는 CJK i18n용 `Hani+Hira+Kana` 추가) | 한자·키릴·가나·비ASCII Latn **0%** (`ko`), 아랍어·키릴·비ASCII Latn **0%** (`ko-cjk`) |
| 영어·라틴계 | `en`, `de`, `fr`, `es`, `pl`, `vi`, `sr-Latn` | `Latn` | 한자·한글·키릴·가나 **0%** |
| 키릴계 | `ru`, `uk`, `sr-Cyrl`, `ru-strict-script` | `Cyrl + ASCII Latn` (`strict`는 `Cyrl` 단독) | 한자·한글·가나·비ASCII Latn **0%** |
| 일본어 | `ja` | `Hani + Hira + Kana + ASCII Latn` | 한글·키릴·비ASCII Latn **0%** |
| 중국어 | `zh-Hans`, `zh-Hant` | `Hani (+ Bopo) + ASCII Latn` | 한글·키릴·가나·비ASCII Latn **0%** |

## 상세 문서

- **[작동 구조 및 흐름도](docs/workflow.md)** — UTF-8 바이트 DFA(토큰 231 공유 문제), Theorem 4 Fast-Path, L2 비트셋, MTHR, 커밋 배리어
- **[실측 벤치마크·텔레메트리·적용 한계](docs/benchmarks.md)** — Dual 3090 / 3070 Ti 실측표, DFlash2 `0.1.77` 결과, 정직한 한계
- **[환경변수·요청 API·텔레메트리 집계](docs/configuration.md)** — `STRATA_DEFAULT_PROFILE`, `STRATA_LANG_TELEMETRY_LOG`, `allow_structured`, `preserve`
- **[커뮤니티 누출 사례 검증](docs/community-verification.md)** — HuggingFace Qwen4 보고 사례 `OFF` vs `AUTO` 실측
- **[보안·개인정보 감사](docs/security-audit.ko.md)** ([English](docs/security-audit.md))
- **[참고 출처 및 라이선스](docs/references.md)** — 업스트림 출처, 비교 프로젝트, SE-PL-P-1.2 / Strata MIT / Unicode License v3 고지

---

[SE-PL-P-1.2](LICENSE) 라이선스 · Qwen 3.8 Flash Next 자매 저장소: [Burntgogi/qwen38-fn-ko-output](https://github.com/Burntgogi/qwen38-fn-ko-output).
