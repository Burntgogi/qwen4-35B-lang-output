# 보안 및 개인정보 감사

검토일: 2026-12-06 · 배포 대상: `v0.2.0` (`qwen4-35B-lang-output`)

[English](security-audit.md) · 한국어

## 검토 범위

공개 배포 대상 전체 파일을 대상으로 감사를 수행함: Python 정책 엔진 및 요청 라우터(`qwen4_lang_policy/`), C++20/AVX2 및 CUDA 커널(`native/`), Strata `0.1.75.1` 패치 생성기(`registry.py`), 격리 배포 관리자(`release.py`), 루프백 검증 도구(`smoke.py`, `benchmarks/live_audit.py`), 테스트(`tests/`), 정적 웹 가이드 및 인포그래픽(`docs/`). 사설 서버 설정, 내부 설계 초안(`.gitignore` 제외), 모델 가중치, 자격증명 저장소는 공개 패키지 범위 밖임.

## 적용 및 검증된 보안 통제

| 항목 | 위험 | 적용된 통제 |
| --- | --- | --- |
| Git 소스 내보내기 (`release.py`) | 로컬 `git replace` 객체나 악성 tar 항목(심볼릭 링크·경로 이탈)이 패치 대상 소스를 변조할 수 있음. | `git --no-replace-objects rev-parse --verify HEAD^{commit}` 및 `git archive` 사용. 일반 파일·디렉터리 외 tar 항목을 거부하고 Python 3.12 `tarfile.extractall(..., filter="data")`로 추출. |
| 런타임 권한·원자적 상태 저장 (`release.py`) | 과도한 파일 권한 또는 비정상 종료 시 부분 기록으로 정책 상태가 손상될 수 있음. | 런타임 스테이징 디렉터리를 POSIX `0700`으로 생성하고 `runtime.json`과 `policy-state`를 `NamedTemporaryFile` + 원자적 `Path.replace`로 교체. 신규 런타임은 기본 `off`로 시작. |
| 프로파일 경로 이탈 차단 (`qwen4_strata_bridge.hpp`) | 악의적 `lang_profile` 값이 `STRATA_Q4LP_DIR` 밖 파일을 읽으려 할 수 있음. | `[A-Za-z0-9_-]` 외 모든 문자를 거부(fail-closed)한 뒤 `<dir>/<profile>.q4lp` 경로만 허용. |
| 클라이언트 내부 키 주입 차단 (`serving.py`) | 외부 OpenAI 요청 본문에 `_strata_lang_*` 내부 키나 로컬 경로(`adapter_path`, `lora_path`, `head_mask_path`, `utf8_table_path`)를 삽입할 수 있음. | 입구에서 `_strata_lang_*` 키를 전량 제거하고 금지된 경로 필드가 있으면 HTTP 400으로 거부. |
| 빈 후보 집합·NaN 안전성 (`qwen4_gpu_mask.cuh`, `verify.cpp`) | 전체 마스킹 또는 NaN/Inf 발생 시 업스트림 샘플러가 토큰 `0`으로 폴백할 수 있음. | `q4lp_strict=true`에서 빈 집합 시 `-1`, `q4lp_sentinel_guard_and_reset_kernel`에서 NaN/Inf 시 `-2`를 기록하고 KV 커밋 전에 즉시 중단(fail-closed). |
| 동적 허용 목록 상한 (`registry.py`, `qwen4_strata_bridge.hpp`) | 무제한 `lang_allow` 또는 리터럴 반복으로 메모리 증가나 가드 우회가 발생할 수 있음. | `lang_allow`는 유효한 완전 UTF-8 토큰 최대 64개로 제한, 루트 마스크 캐시는 최대 64개 엔트리로 상한, `VisibleStreamGuard`는 서버 어댑터에서 등록 리터럴당 최대 32회 제한(라이브러리 기본값은 1회 유지). |
| 검증 HTTP 클라이언트 (`smoke.py`, `benchmarks/live_audit.py`) | 프록시 환경변수나 HTTP 리디렉션으로 `STRATA_API_KEY`가 외부로 유출될 수 있음. | 두 도구 모두 `build_opener(ProxyHandler({}), _NoRedirect())`를 사용하고 기본 호스트를 `127.0.0.1`로 제한. |
| 테스트 `subprocess` 안전성 (`tests/test_astra_audit_suppression.py`) | `shell=True` 호출이 정적 보안 분석기 경고를 유발함. | Windows MSVC 및 POSIX `g++`/`clang++` 모두 명시적 인자 배열(`shell=False`) 호출로 교체. |

## 개인정보·비밀값 스캔 결과

- 공개 대상 전체 파일 자동 스캔 결과: **API 키 0건, 개인키 0건, 이메일 0건, 사설/Tailscale IP 0건, 개인 로컬 경로 0건, 사설 서버 호스트명·계정명 0건**.
- 테스트 및 벤치마크의 로컬 자산 경로는 하드코딩을 제거하고 `QWEN4_ASSETS_DIR` 환경변수로 전환함.
- 내부 설계 메모(`QWEN4_LANGUAGE_POLICY_DESIGN.md`)는 `.gitignore`로 공개 커밋에서 제외함.

## 정적 웹 가이드 (`docs/index.html`, `docs/index.ko.html`)

- **외부 스크립트·외부 CSS·웹 폰트·분석 도구·네트워크 호출 0건**인 완전 독립형 HTML.
- 엄격한 CSP(`default-src 'none'; script-src 'sha256-...'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'`) 적용.
- 명령 생성기에 입력한 경로는 브라우저 메모리에서만 처리되며 `localStorage` 저장이나 외부 전송이 없음.

## 운영 시 유의사항

- 이 패키지는 디코딩 계층 언어 출력 정책이며, OS 샌드박스나 멀티테넌트 보안 경계를 대체하지 않음.
- 공용 호스트에서는 Strata를 `127.0.0.1`에 바인드하고 별도 인증·TLS 계층을 두며, 원격 미디어·MCP가 필요하지 않으면 `--offline` 옵션을 유지할 것.
- 공개 이슈 제보 시 실제 API 키, 전체 프로필 파일, 민감한 원문 프롬프트를 올리지 말 것.
