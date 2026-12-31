# 04. API 명세서

> **프로젝트명:** 배추 이물검출 AI 서빙 및 품질 분석 시스템 (3조 김치워리어)  
> **문서 버전:** v1.9
>
> **최종 수정일:** 2026-12-30

---

## 1. API 목록 (전체 요약)

| API ID | 기능 ID | 화면 ID | 분류 | Method | Endpoint | 권한 | 요약 |
| --- | --- | --- | --- | :---: | --- | --- | --- |
| `A-01` | `F-001` | SCR-01 | 인증 | `POST` | `/api/v1/auth/signup/` | 공개 | 회원가입 신청 (`PENDING` 저장, 복구 코드 1회 표시) |
| `A-02` | `F-002` | SCR-02 | 인증 | `POST` | `/api/v1/auth/login/` | 공개 | 로그인 (JWT Access · Refresh 발급) |
| `A-03` | `F-002` | 공통 (`api.js`) | 인증 | `POST` | `/api/v1/auth/token/refresh/` | 공개 (Refresh 필요) | Access 재발급 (Simple JWT `TokenRefreshView` 기반 `SafeTokenRefreshView`) |
| `A-05` | `F-002` | 공통 (`api.js` 화면 접근 확인) | 인증 | `GET` | `/api/v1/auth/me/` | 로그인 | 현재 로그인 사용자 정보·권한·담당 라인 조회 |
| `A-06` | `F-002` | 공통 헤더 (SCR-03~08) | 인증 | `POST` | `/api/v1/auth/logout/` | 로그인 | 로그아웃 (Refresh 블랙리스트 폐기 `205` + 브라우저 토큰 삭제) |
| `A-07` | `F-002` | SCR-02 | 인증 | `POST` | `/api/v1/auth/password-reset/` | 공개 (복구 코드 필요) | 비밀번호 찾기 — 아이디와 복구 코드로 새 비밀번호 저장 |
| `A-08` | `F-002` | 내 복구 코드 (`/account/`) | 인증 | `POST` | `/api/v1/auth/recovery-code/` | 로그인 | 내 복구 코드 새로 만들기 (지금 비밀번호 확인) |
| `L-01` | `F-003` | SCR-03 | 라인 | `POST` | `/api/v1/lines/{id}/start/` | 작업자(담당) | 모의 컨베이어 라인 검사 시작 |
| `L-02` | `F-003` | SCR-03 | 라인 | `POST` | `/api/v1/lines/{id}/stop/` | 작업자(담당) | 라인 검사 정지 |
| `L-03` | `F-003` | SCR-03, SCR-05 | 라인 | `GET` | `/api/v1/lines/` | 로그인 | 담당(또는 전체) 라인·장치·모델·기준 상태 조회 |
| `I-01` | `F-003` | SCR-03 | 검사 | `POST` | `/api/v1/inspections/` | 로그인(담당 라인) | 이미지 검사 접수 (`202` + `job_id`, Worker 가 FastAPI 호출 → 판정·저장) |
| `I-02` | `F-004` | SCR-04 | 검사 | `GET` | `/api/v1/events/{event_id}/` | 로그인 | 특정 검사 결과 상세(BBox·검출 객체·근거) 조회 |
| `I-03` | `F-004` | SCR-03, SCR-04 | 검사 | `GET` | `/api/v1/events/` | 로그인 | 검사 이력 목록 조회 (기간·교대·라인·장치·판정·이물 필터) |
| `I-05` | `F-003` | SCR-03 | 검사 | `GET` | `/api/v1/jobs/{job_id}/` | 로그인(담당) | 검사 작업 상태(`PENDING`/`RUNNING`/`SUCCESS`/`FAILED`) 조회 — 화면 상태 조회(Polling) |
| `I-06` | `F-003` | SCR-03 | 검사 | `POST` | `/api/v1/events/{id}/action/` | 작업자 | NG 판정 건 작업자 조치(`REMOVED`/`REINSERTED`) 기록 |
| `I-07` | `F-003` | SCR-03, SCR-04, SCR-08 | 검사 | `GET` | `/api/v1/events/{event_id}/image/` | 로그인(담당) | 검사에 쓴 사진 원본 조회 (캔버스에 BBox 와 함께 표시). `?size=small` 은 목록용 작은 사진 |
| `I-08` | `F-003` | — (Raspberry Pi) | 검사 | `GET` | `/api/v1/jobs/latest/?device_id=` | 로그인(담당 라인) | 장치의 가장 최근 검사 작업과 판정 조회 (없으면 `204`) — 웹 신호등 |
| `C-01` | `F-003` | SCR-03 | 촬영 | `POST` | `/api/v1/captures/` | 로그인(담당 라인) | 카메라 촬영 검사 요청 (`202` + `capture_id`) |
| `C-02` | `F-003` | SCR-03 | 촬영 | `GET` | `/api/v1/captures/{capture_id}/` | 로그인(담당) | 촬영 상태 조회 — 사진이 도착하면 `job_id` 가 생긴다 |
| `C-03` | `F-003` | — (카메라 PC) | 촬영 | `POST` | `/api/v1/captures/take/` | 로그인(담당 라인) | 카메라 프로그램이 대기 중인 요청을 가져감 (없으면 `204`) |
| `C-04` | `F-003` | — (카메라 PC) | 촬영 | `POST` | `/api/v1/captures/{capture_id}/photo/` | 로그인(담당) | 찍은 사진 올리기 → 검사 접수, 또는 카메라 오류 보고 |
| `H-01` | `F-004` | SCR-05 | 인수인계 | `GET` | `/api/v1/handover/` | 로그인 | 날짜·교대·라인별 인수인계 보고서 조회 |
| `H-02` | `F-004` | SCR-05 | 인수인계 | `POST` | `/api/v1/handover/` | 로그인 | 교대 인수인계 메모 저장/덮어쓰기 |
| `H-03` | `F-005` | SCR-05 | 인수인계 | `POST` | `/api/v1/handover/{id}/confirm/` | 관리자 | 관리자 인수인계 메모 확인 기록 |
| `R-01` | `F-005` | SCR-08 | 판정검토 | `GET` | `/api/v1/review/?type=unknown\|failed` | 관리자 | 판정보류 Event / 작업실패 Job 대기 목록 조회 |
| `R-02` | `F-005` | SCR-08 | 판정검토 | `POST` | `/api/v1/events/{id}/review/` | 관리자 | 판정보류 최종 확정(`OK`/`NG` + 정정 사유 필수) |
| `R-03` | `F-005` | SCR-08 | 판정검토 | `POST` | `/api/v1/jobs/{id}/retry/` | 관리자 | 실패 Job 동일 이미지 재시도 (새 Job 생성) |
| `D-01` | `F-005` | SCR-06 | 대시보드 | `POST` | `/api/v1/marts/refresh/` | 관리자 | Lakehouse · Data Mart 갱신 실행 |
| `D-02` | `F-005` | SCR-06 | 대시보드 | `GET` | `/api/v1/marts/latest/` | 관리자 | 최신 `MartSnapshot` 생성 시각·요약 조회 |
| `D-03` | `F-005` | SCR-06 | 대시보드 | `GET` | `/api/v1/dashboard/summary/?from=&to=&shift=` | 관리자 | 기간 · 교대별 품질 요약 (불량률 · 판정보류율 · 작업 실패율 · AI 응답 · NG 조치율) |
| `D-04` | `F-005` | SCR-06 | 대시보드 | `GET` | `/api/v1/dashboard/shifts/?from=&to=&shift=` | 관리자 | 날짜 · 교대별 OK · NG · 판정보류 (`mart_shift`) |
| `D-05` | `F-005` | SCR-06 | 대시보드 | `GET` | `/api/v1/dashboard/defect-types/?from=&to=&shift=` | 관리자 | 이물 유형별 확정 이물 수 (`mart_defect_type`) |
| `D-06` | `F-005` | SCR-06 | 대시보드 | `GET` | `/api/v1/dashboard/devices/?from=&to=&shift=` | 관리자 | 장치별 OK · NG · 판정보류 (`mart_device`) |
| `D-07` | `F-005` | SCR-06 | 대시보드 | `GET` | `/api/v1/dashboard/models/?from=&to=` | 관리자 | 모델별 추론 수 · 평균 응답시간 (`mart_model`, 교대 구분 없음) |
| `D-08` | `F-005` | SCR-06 | 대시보드 | `GET` | `/api/v1/dashboard/failures/?from=&to=` | 관리자 | 최근 작업 실패(`FAILED`) 목록 · 재시도 안 한 건수 (운영 DB 실시간) |
| `U-01` | `F-005` | SCR-07 | 사용자 | `GET` | `/api/v1/users/` | 관리자 | 사용자 목록과 지정할 수 있는 라인 조회 |
| `U-02` | `F-005` | SCR-07 | 사용자 | `PATCH` | `/api/v1/users/{id}/` | 관리자 | 가입 승인 · 반려, 담당 라인 지정 |
| `U-03` | `F-005` | SCR-07 | 사용자 | `DELETE` | `/api/v1/users/{id}/` | 관리자 | 계정 삭제 (검사 기록은 남음) |
| `U-04` | `F-005` | SCR-07 | 사용자 | `POST` | `/api/v1/users/{id}/recovery-code/` | 관리자 | 작업자 복구 코드 발급 (본인에게 전달) |
| `F-01` | `F-003` | — (내부: Django → FastAPI) | 내부 AI | `POST` | `FastAPI /predict` *(내부)* | 서버 내부 | YOLO 객체검출 + 밝기/블러 품질 지표 산출 |
| `F-02` | `F-003` | — (내부) | 내부 AI | `GET` | `FastAPI /health` *(내부)* | 서버 내부 | AI 서버 상태 및 로드된 모델 버전 확인 |

> 브라우저는 FastAPI(`F-01`, `F-02`)를 직접 호출하지 않으며, 반드시 Django DRF API를 경유한다.
>
> **API 수:** Django 업무 API 39개(37개 URL) + 내부 AI API 2개 = 총 41개 API 동작. 모니터링 전용 경로인 Django `/metrics`, `/pipeline-metrics`와 FastAPI `/metrics`는 제외한다.
>
> **화면 ID 기준**: 각 화면의 JS(`static/kimchi/js/*.js`)가 실제로 호출하는 API 로 적었다. `A-05`(내 정보)는 모든 로그인 화면이 `api.js` `guardPage()` 에서 호출한다. `I-05`(작업 상태)는 `SCR-03` 상태 조회(Polling)에 쓴다. `C-03` · `C-04` · `I-08` 은 화면이 아니라 장비 프로그램(`edge/`)이 호출한다.
>
> **빈 번호**: `A-04`, `A-07`, `I-04`는 현재 사용하지 않는 번호이며 다른 API에 다시 쓰지 않는다. `A-03` 은 토큰 재발급 `/auth/token/refresh/` 이다.
>
> **ID 표기 주의**: 내부 AI API `F-01`·`F-02` 는 기능 ID `F-001`~`F-005` 와 접두어가 같아 헷갈릴 수 있다. 이름을 바꿀 경우 팀 합의 후 `AI-01`·`AI-02` 등으로 통일한다.

---

## 2. 업무 API 상세 명세

### 2-1. 라인 제어 및 검사 실행 (`L-01~03`, `I-01~08`)
- **`L-01` `POST /api/v1/lines/{id}/start/`**: 담당 라인 확인 후 `is_running = TRUE` 전환.
  - 오류: 담당 라인 아님 → `403` (`NOT_ASSIGNED_LINE`), 사용 중지 라인 → `403` (`LINE_DISABLED`), 이미 운전 중 → `409` (`LINE_ALREADY_RUNNING`).
- **`L-02` `POST /api/v1/lines/{id}/stop/`**: `is_running = FALSE` 전환 (이미 생성된 Job은 끝까지 처리).
- **`I-01` `POST /api/v1/inspections/`** *(비동기)*: 입력 · 권한 확인 → 이미지 저장 → `InspectionJob(status='PENDING')` 저장(커밋) → Redis 큐에 `job_id` 등록 → **`202 Accepted`** `{ "job_id", "request_id", "status": "PENDING", "status_url": "/api/v1/jobs/{job_id}/" }`. FastAPI 추론 · 판정 · `InferenceEvent` + `DetectionResult`(`>= 0.25`) 저장은 Celery Worker(`kimchi/tasks.py` `run_inspection_job` → `services.execute_inspection()`)가 한다. 결과는 `I-05` 로 상태를 조회한 뒤 `SUCCESS` 면 `event_id` 로 `I-02` 를 조회한다.
  - **큐 등록 실패(Redis 중지 등) → `503 QUEUE_UNAVAILABLE`** `{ "code", "message", "job_id" }`, Job 은 `FAILED`(`QUEUE_ERROR`). 접수 성공(`202`)으로 응답하지 않는다.
  - **동기 비교 모드**: 서버 환경변수 `INSPECTION_ASYNC=0` 이면 요청 안에서 추론 · 저장하고 `201 Created` `{ "job_id", "status", "error_message", "event" }` 를 돌려준다 (동기/비동기 시간 비교용). AI 서버 오류/타임아웃 시 `Job.status = 'FAILED'`, `event = null`.
  - **Request**: `multipart/form-data` — `device_id`, `input_ref`(원본 파일명), `file`(JPEG/PNG/WEBP 검사 사진 1장, 20MB 이하). 실제 이미지 해상도 제한은 FastAPI에서 디코딩 전에 검사한다.
  - **이미지 보관**: Django가 `MEDIA_ROOT/inspect/<device_id>_<YYYYmmdd-HHMMSS>_<난수>.<확장자>` 로 저장하고, 그 경로(`inspect/...`)를 `InspectionJob.input_ref` 에 기록한다 (사용자 파일명을 서버 경로로 쓰지 않음). 이미지 파일은 Git 에 올리지 않는다.
  - **이미지 없음 → `400 IMAGE_REQUIRED`** (Job 미생성). 20MB 초과 → `400 IMAGE_TOO_LARGE`. 이미지 없이 OK 로 저장하는 Mock 경로는 없다.
  - **실험 옵션**: 헤더 `X-Experiment-Delay-Ms`(0~5000) · `X-Experiment-Force-Error`(0/1)는 모니터링 실험 전용이다. `AI_ALLOW_EXPERIMENT_OPTIONS=1` 일 때만 받고, 기본값(운영)에서는 `400 EXPERIMENT_DISABLED`, 범위를 벗어나면 `400 INVALID_EXPERIMENT`.
  - **시뮬레이터 입력**: 요청 본문의 `detections`·`details`·`ai_http_ms`·`simulate_error` 는 판정 규칙 테스트 전용이다. `AI_ALLOW_MANUAL_DETECTIONS=1` 일 때만 받고, 기본값(운영)에서는 `400 MANUAL_INPUT_DISABLED`. `detections` 의 각 항목은 `class_id`·`confidence`·`bbox`(`[x1, y1, x2, y2]`, 0~1 비율)가 모두 필수이며, `bbox` 가 없으면 `400` (Job 미생성) — 서버가 좌표를 채워 넣지 않는다.
  - **FAILED `error_message`**: `IMAGE_NOT_FOUND` · `AI_SERVER_UNAVAILABLE`(연결 실패 · 끊김) · `AI_TIMEOUT`(로컬 기본 10초, Compose 기본 30초 초과; `AI_SERVER_TIMEOUT`으로 조정) · `AI_INVALID_IMAGE`(FastAPI 400·413·422) · `AI_MODEL_NOT_READY`(503) · `AI_SERVER_ERROR`(그 밖의 오류) · `AI_BAD_RESPONSE`(응답이 6장 `F-01` 형식이 아님 — Class 0~6, confidence·bbox 0~1 확인). 비동기 검사에서 `AI_SERVER_UNAVAILABLE` · `AI_MODEL_NOT_READY` 는 바로 실패하지 않고 `PENDING` 으로 되돌아가 약 3분 동안 자동으로 다시 시도하며, 모두 실패했을 때만 `FAILED` 가 된다.
- **`I-03` `GET /api/v1/events/?from=&to=&date=&shift=&line=&device=&decision=&class_id=&basis=`**: 조건에 맞는 검사 이력을 최근 순으로 조회 (`200 OK`). 조건은 모두 생략할 수 있다.
  - `from` · `to`: KST 날짜 범위(양 끝 날 포함). `date`: 하루. 읽을 수 없는 날짜는 무시한다.
  - `line`: 라인 이름, `device`: 장치 ID. 검사 화면은 고른 라인의 결과만 보이게 `device` 로 조회한다.
  - `class_id`: 이 클래스가 확정 이물(확신도가 NG 기준 이상)로 나온 검사. 대시보드 이물 유형(`D-05`)과 같은 조건이다.
  - `decision`: 관리자가 확정한 판정이 있으면 그 판정으로 거른다. `basis=dashboard` 를 붙이면 대시보드와 같은 기준, 곧 **관리자가 바꾸기 전 AI 판정**으로 거르고 시험용 장치(`TEST-CAM*`)를 뺀다. 대시보드 그래프를 눌러 연 이력의 건수가 그래프와 같게 하려고 둔 값이다.
- **`I-02` `GET /api/v1/events/{event_id}/`**: 해당 `event_id`의 BBox·검출 객체 목록·판정 근거 상세 반환 (`200 OK`, 미존재 시 `404`). 각 검출 객체에는 검사 당시 저장된 `DecisionRule`과 `DetectionClass`를 기준으로 계산한 `display_status`(`NG` / `REVIEW` / `INFO`)가 포함된다. 화면은 임계값을 다시 계산하지 않고 이 값을 표시한다.
- **`I-06` `POST /api/v1/events/{id}/action/`**: 요청 `{ "action_type": "REMOVED" | "REINSERTED" }` → `action_type`·`action_by`·`action_at` 기록 (`200 OK`). 담당 라인 아님 `403 NOT_ASSIGNED_LINE`, NG가 아닌 결과 `400 NOT_NG_EVENT`.
- **`I-07` `GET /api/v1/events/{event_id}/image/`**: `Job.input_ref` 에 저장된 검사 사진 원본을 바이트로 반환 (`200 OK`, `image/jpeg` · `png` · `webp` · `bmp`). 담당 라인 아님 `403 NOT_ASSIGNED_LINE`, 사진 파일 없음 `404 IMAGE_NOT_FOUND`(데모 데이터 등).
  - `?size=small`: 이력 · 판정 검토 목록에 쓰는 작은 사진(최대 240×240, JPEG). 저장해 두지 않고 요청 때 원본을 줄여 만든다. 권한과 오류는 원본과 같고, 사진으로 읽을 수 없는 파일은 `404 IMAGE_NOT_FOUND`.
  - `/media/` 주소로 직접 열지 않고 권한을 확인하는 이 API 로만 제공한다. 사진이 아닌 확장자로 저장된 파일은 `application/octet-stream` 으로 보낸다.
  - `<img src>` 는 JWT 헤더를 붙이지 못하므로 화면은 `apiFetch(url, { asBlob: true })` 로 받아 캔버스에 그린다.
- **`I-08` `GET /api/v1/jobs/latest/?device_id=LINE1-CAM01`**: 이 장치에서 가장 최근에 접수한 검사 작업 1건 (`200 OK`). 아직 검사가 없으면 `204`. 검사 중이거나 작업 실패면 `decision` 은 `null` 이다.
  - 오류: 없는 장치 `404`, 담당 라인 아님 `403 NOT_ASSIGNED_LINE`.
  - Raspberry Pi 의 `edge/signal_light.py` 가 1초마다 호출한다. 표시 규칙은 [11](11_EdgeAI및장비연동보고서.md) 3-1 에 있다.

### 2-1-1. 카메라 촬영 검사 (`C-01~04`)
카메라는 Windows PC 에 USB 로 연결돼 있어 서버가 직접 찍을 수 없다. 화면이 요청을 남기면 카메라 PC 의 `edge/win_camera.py` 가 가져가 찍어 올린다. 사진이 도착한 뒤는 `I-01` 과 같은 순서(이미지 저장 → Job → Redis → Worker)로 처리한다.

- **`C-01` `POST /api/v1/captures/`**: 요청 `{ "device_id" }` → `202` `{ "capture_id", "status": "WAITING", "job_id": null, "error_message": null }`.
  - 오류: 카메라 프로그램이 10초 넘게 조용함 → `409 CAMERA_OFFLINE`, 이 장치에서 이미 촬영 중 → `409 CAPTURE_IN_PROGRESS`.
- **`C-02` `GET /api/v1/captures/{capture_id}/`**: 상태 `WAITING` → `SHOOTING` → `DONE`(`job_id` 있음) / `FAILED` / `TIMEOUT`. 요청한 지 20초 안에 사진이 오지 않으면 `TIMEOUT`. 끝난 요청은 5분 뒤 사라진다(`404 CAPTURE_NOT_FOUND`).
- **`C-03` `POST /api/v1/captures/take/`**: 요청 `{ "device_id" }`. 1초마다 호출하며 연결 확인을 겸한다. 요청 하나는 한 번만 가져갈 수 있다.
- **`C-04` `POST /api/v1/captures/{capture_id}/photo/`**: `multipart/form-data` `file`(JPEG, 20MB 이하) → `202`, 카메라 오류는 `{ "error": "이유" }` → `200`. 시간이 지난 사진은 `409 CAPTURE_EXPIRED` 로 받지 않는다. 같은 사진을 다시 보내면 처음 결과를 돌려주고 검사는 하나만 만든다.
- 공통 오류: 담당 라인 아님 `403 NOT_ASSIGNED_LINE`, 사용 중지 라인 `403 LINE_DISABLED`, Redis 중지 `503 CAPTURE_UNAVAILABLE`.
- 촬영 요청은 임시 값이라 DB 가 아니라 Redis 에 둔다 (`kimchi/captures.py`). 검사 기록의 `Job.user` 는 카메라 계정이 아니라 촬영을 누른 사람이다.

### 2-2. 교대 인수인계 (`H-01~03`)
- **`H-01` `GET /api/v1/handover/?date=YYYY-MM-DD&shift=DAY&line=LINE1`**: 요약 카드(`total`, `ok`, `ng`, `unknown`, `unknown_open`, `ng_rate_pct`, `failed_job`, `failed_open`), 이물 TOP 3, 특이사항(`UNKNOWN`/`FAILED`), 메모 반환 (`200 OK`). 특이사항은 교대 기록이라 관리자가 처리한 뒤에도 빠지지 않고, `status` 로 처리 여부를 알려 준다 — `OPEN`(미처리) · `REVIEWED`(판정 검토로 확정, `result` = `OK`/`NG`) · `RETRIED`(재시도함, `result` = 새 작업 상태), `handled_by` = 처리한 관리자. `*_open` 은 아직 처리 안 한 건수.
- **`H-02` `POST /api/v1/handover/`**: 요청 `{ "date", "shift", "line", "note" }` → 같은 날짜·교대·라인 메모 저장/덮어쓰기 (`201`). 관리자가 확인(H-03)한 메모는 `409 HANDOVER_LOCKED` — 확인 여부 검사와 저장을 조건부 UPDATE 한 번으로 해서, 저장 직전에 확인돼도 덮어쓰지 않는다.
- **`H-03` `POST /api/v1/handover/{id}/confirm/`**: 관리자 전용, `confirmed_by`·`confirmed_at` 기록 (`200 OK`, 작업자 `403`). 이미 확인한 메모는 `409` (`ALREADY_CONFIRMED`) — 확인 기록은 한 번만 남기고 정정은 Admin 에서.

### 2-3. 판정 검토 (`R-01~03` — 관리자 전용)
- **`R-01` `GET /api/v1/review/?type=unknown|failed`**: 미확정 `UNKNOWN` Event 또는 `FAILED` Job 목록을 오래된 순으로 반환 (`200 OK`).
- **`R-02` `POST /api/v1/events/{id}/review/`**: 요청 `{ "final_decision": "OK" | "NG", "review_reason": "필수 사유" }` → 확정 저장 (`review_reason` 누락 시 `400`). 이미 검토한 결과는 `409` (`ALREADY_REVIEWED`) — 두 관리자가 동시에 보내도 먼저 온 1건만 저장, 정정은 Admin 에서. AI 판정이 판정보류(`UNKNOWN`)가 아닌 결과(`OK` · `NG`)는 `400` (`NOT_UNKNOWN_EVENT`) — AI 판정 정정은 Admin 에서(변경 이력이 남음).
- **`R-03` `POST /api/v1/jobs/{id}/retry/`**: 원래 `FAILED` Job은 유지하고 동일 `input_ref`로 새 Job(`retry_of`) 생성·재요청 (`202 Accepted`). 이미 재시도한 Job 을 다시 재시도하면 `409` (`ALREADY_RETRIED`, 중복 재시도 방지)
  - 새 Job(`PENDING`)을 검사 버튼과 같은 큐 · Task 로 실행한다 (`202`, 응답 `status` 는 접수 시점 값). 큐 등록 실패 시 `503 QUEUE_UNAVAILABLE`. `MEDIA_ROOT` 에 저장된 같은 이미지를 FastAPI 로 다시 보내며, 이미지가 없으면 새 Job 도 `FAILED`(`IMAGE_NOT_FOUND`)로 남긴다.
  - **동시 재시도 · 멈춘 작업**: 원래 Job 행을 잠그고 확인하므로 동시에 여러 번 요청해도 새 Job 은 1개다 (나머지 `409`). `RUNNING` 에 멈춘 Job 은 `python manage.py fail_stuck_jobs` 로 `FAILED`(`STUCK_JOB`)로 바꾼 뒤 재시도한다 (`--dry-run` 으로 대상 먼저 확인, 기본 30분 초과만).

---

## 3. 관리자 통계 API (`D-01` ~ `D-08`)

- **`D-01` `POST /api/v1/marts/refresh/`**: 운영 DB → Bronze → Silver → Gold Mart 4종 생성 → 정합성 검증 통과 시 `MartSnapshot` 기록 (`201 Created`). 같은 집계를 Celery Beat 가 자동으로도 실행하므로, 기다리지 않고 바로 반영할 때 쓴다.
- **`D-02` `GET /api/v1/marts/latest/`**: 가장 최근 `MartSnapshot`의 `id`, `generated_at`, `source_count`, `output_dir`, `range`, `rows` 반환. 대시보드가 10초마다 조회해 `id` 가 바뀌면 화면을 다시 그린다.
- **`D-03` ~ `D-08` `GET /api/v1/dashboard/.../?from=YYYY-MM-DD&to=YYYY-MM-DD`**:
  - 기간은 KST 날짜이고, 생략하면 전체 기간이다. 기간 길이 제한은 없다.
  - 공통 검증: `from > to` → `400 INVALID_RANGE`, 날짜 형식 오류 → `400 INVALID_DATE`.
  - 분모가 0인 비율(`ng_rate_pct`, `job_fail_rate_pct` 등)은 `null` 반환(화면에서 `—` 표시).
- **교대 `?shift=OFF_SHIFT|DAY|NIGHT`**: `D-03` ~ `D-06` 에 같은 뜻으로 적용된다. 잘못된 값 → `400 INVALID_SHIFT`.
  - `D-07` 은 `mart_model` 에 교대 열이 없어 기간만 적용한다. 응답의 `shift_applied` 가 `false` 로 알려 준다.
  - `D-08` 은 운영 DB 실시간 목록이라 교대로 거르지 않는다.
- **`D-08` `open_count`**: 실패 작업 중 아직 재시도하지 않은 건수. 대시보드 "확인 필요" 안내에 쓴다.

---

## 4. 회원가입 · JWT 인증 API

### `A-01` 회원가입 신청 (`POST /api/v1/auth/signup/`)
- **Request**: `{ "username": "worker01", "password": "********", "password2": "********" }` *(토큰 없이 호출)*
- **Response (`201 Created`)**: `{ "id": 3, "username": "worker01", "approval_status": "PENDING", "recovery_code": "XXXX-XXXX-XXXX" }` — 복구 코드는 이때 한 번만 준다 (DB 에는 해시만 남음)
- **오류 (`400`)**: 아이디 중복, 비밀번호 규칙 위반, `password != password2`

### `A-02` 로그인 (`POST /api/v1/auth/login/`)
- **Request**: `{ "username": "worker01", "password": "********" }` *(토큰 없이 호출 — 남은 토큰이 있어도 보지 않는다)*
- **Response (`200 OK`)**: `{ "access": "<JWT>", "refresh": "<JWT>", "user": { "id": 3, "username": "worker01", "is_staff": false, "approval_status": "APPROVED", "assigned_lines": [...] } }` (세션 쿠키는 만들지 않는다)
- **브라우저 저장**: `auth.js` → `saveTokens()` 가 `localStorage` 의 `access_token` · `refresh_token` 에 저장 (교육용 저장 방식 — 운영은 HttpOnly 쿠키 검토)
- **구현**: 승인 대기 · 반려 사유를 구분하려고 `TokenObtainPairView` 대신 기존 `LoginView` 에서 `RefreshToken.for_user()` 로 발급. 세션 `login()` 이 해 주던 마지막 로그인 시각(`last_login`) 갱신은 `update_last_login()` 으로 직접 한다
- **오류**: 아이디/비밀번호 불일치(`401`), `PENDING`/`REJECTED`/비활성 계정(`403`, 사유별 메시지 구분), 같은 IP 에서 1분에 10번 넘게 시도(`429` "로그인 시도 초과, N초 뒤 다시 시도" + `Retry-After` 헤더, 비율은 `.env` `LOGIN_RATE`)

### `A-05` 내 정보 조회 (`GET /api/v1/auth/me/`) & `A-06` 로그아웃 (`POST /api/v1/auth/logout/`)
- **내 정보 (`A-05`)**: JWT 로 인증된 사용자의 `id`, `username`, `is_staff`, 담당 라인 목록, 복구 코드를 만들었는지(`has_recovery_code`) 반환 (토큰 없음 · 만료 · 위조 시 `401`, 로그인 뒤 반려 · 비활성화된 계정의 토큰도 `401`)
- **로그아웃 (`A-06`)**: Request `{ "refresh": "<JWT>" }` (+ `Authorization: Bearer <access>`) → 서버가 그 Refresh 를 Simple JWT 블랙리스트에 올리고 `205 Reset Content`. 이후 그 Refresh 로 `A-03` 을 부르면 `401` (`Token is blacklisted`). 브라우저는 응답과 관계없이 `clearTokens()` 로 토큰을 지우고 `/login/` 이동
  - **오류**: `refresh` 없음 `400 REFRESH_REQUIRED`, 깨짐 · 만료 · 이미 폐기 `400 INVALID_REFRESH`, 다른 사람의 Refresh `403 NOT_YOUR_TOKEN`, Access 없음 · 만료 `401`
  - 이미 발급된 Access 는 만료(30분)까지 남는다 — JWT 특성이라 Access 수명을 짧게 둔다

### `A-03` Access 재발급 (`POST /api/v1/auth/token/refresh/`)
- **Request**: `{ "refresh": "<JWT>" }` · **Response (`200 OK`)**: `{ "access": "<새 JWT>" }`
- **오류 (`401` `token_not_valid`)**: Refresh 만료 · 위조 · Access 를 넣은 경우, 로그아웃으로 폐기된(블랙리스트) 경우, 계정이 비활성(`is_active = FALSE`)이 되거나 반려(`approval_status = 'REJECTED'`)된 경우 (`USER_AUTHENTICATION_RULE` = `kimchi.authentication.can_use_token`), 관리 화면에서 반려 · 비활성화돼 그때까지 받은 Refresh 가 블랙리스트에 들어간 경우 (다시 승인돼도 다시 로그인해야 함), 계정이 지워진 경우 (`no_active_account`)
- **화면 처리 (`api.js`)**: 업무 API 가 `401` 이면 한 번만 재발급 → 같은 요청을 다시 보낸다. 재발급도 실패하면 토큰 삭제 후 `/login/?expired=1&next=<보던 화면>` — 다시 로그인하면 보던 화면으로 돌아간다. `403`(권한 부족)은 재발급하지 않는다

### `A-07` 비밀번호 찾기 (`POST /api/v1/auth/password-reset/`) & `A-08` 내 복구 코드 (`POST /api/v1/auth/recovery-code/`)
- 가입할 때 이메일을 받지 않고 메일 서버도 없어, 메일 대신 **복구 코드**로 본인을 확인한다. 코드는 31자(헷갈리는 `0 O 1 I L` 제외) 중 12자를 임의로 뽑고, 소문자 · 빈칸 · 줄표 차이는 같은 코드로 본다 (`recovery.py`)
- **비밀번호 찾기 (`A-07`)**: Request `{ "username": "worker01", "recovery_code": "XXXX-XXXX-XXXX", "password": "********", "password2": "********" }` *(토큰 없이 호출)* → `200` `{ "recovery_code": "<새 코드>" }`. 쓴 코드는 바로 못 쓰고, 예전에 받은 Refresh 는 모두 폐기된다. 승인 상태는 바뀌지 않는다
  - **오류**: 아이디가 없음 · 코드가 틀림 · 코드를 만든 적 없음은 모두 같은 `400 INVALID_RECOVERY_CODE` (아이디가 있는지 알려 주지 않는다), 비밀번호 규칙 위반 · 불일치 `400` (코드는 그대로 남음), 같은 IP 에서 1분에 10번 넘게 시도 `429 RECOVERY_THROTTLED` (비율은 `LOGIN_RATE`)
- **내 복구 코드 (`A-08`)**: Request `{ "password": "<지금 비밀번호>" }` → `200` `{ "recovery_code": "<새 코드>" }`. 예전 코드는 못 쓴다. 비밀번호가 틀리면 `400 WRONG_PASSWORD`

### `U-01` ~ `U-04` 사용자 관리 (`/api/v1/users/` — 관리자 전용)
- **목록 (`U-01` `GET`)**: `{ "lines": [{ "id": 1, "device_id": "LINE1-CAM01", "name": "...", "line_name": "LINE1" }], "users": [{ "id": 3, "username": "worker01", "approval_status": "PENDING", "is_active": false, "is_staff": false, "line_ids": [], "date_joined": "...", "last_login": null }] }`. 최근 가입한 순서이고 `lines` 에는 사용 중인 라인만 있다
- **승인 · 라인 (`U-02` `PATCH`)**: Request `{ "approval_status": "APPROVED", "line_ids": [1, 2] }` → 바뀐 사용자 1명(`200`). 두 값 중 보낸 것만 바꾼다. `approval_status` 는 `APPROVED` · `REJECTED` 만 받고, `line_ids` 는 담당 라인 전체를 새로 정한다 (사용 중지된 라인의 지정은 그대로 둔다)
  - `REJECTED` 로 바꾸면 이미 받은 토큰도 바로 막힌다. 다시 승인해도 새로 로그인해야 한다
- **삭제 (`U-03` `DELETE`)**: `204`. 검사 기록은 남고 검사한 사람만 비워진다 (`SET NULL`)
- **복구 코드 발급 (`U-04` `POST`)**: `200` `{ "recovery_code": "<새 코드>" }`. 비밀번호도 코드도 잊은 작업자에게 전해 주면 새 비밀번호는 본인이 `A-07` 로 정한다
- **오류**: 값 없음 · 없는 라인 `400`, 관리자 계정 `403 ADMIN_ACCOUNT` (자기 자신과 다른 관리자를 실수로 막지 않게 한다. 필요하면 Django Admin 에서 바꾼다), 없는 사용자 `404 USER_NOT_FOUND`, 인수인계를 작성한 계정 삭제 `409 HAS_HANDOVER`

---

## 5. API별 인증 및 접근 권한 요약

> `A-01` · `A-02` · `A-03` · `A-07` 외 모든 API 는 `Authorization: Bearer <access>` 헤더가 필요하다 (`api.js` `apiFetch()` 가 자동 첨부). 헤더는 브라우저가 자동으로 보내지 않으므로 API 에는 CSRF 토큰이 필요 없다 — `/admin/` 의 세션 · CSRF 보호는 그대로 둔다.

| 권한 수준 | DRF Permission | 대상 API | 위반 시 응답 |
| --- | --- | --- | :---: |
| 공개 | `AllowAny` | `A-01`, `A-02`, `A-03`, `A-07` | - |
| 로그인 사용자 | `ApprovedJWTAuthentication` (Simple JWT + 승인 확인) + `IsAuthenticated` | `A-05`, `A-06`, `A-08`, `L-01~03`, `I-01~03`, `I-05~08`, `C-01~04`, `H-01~02` | `401` (토큰 없음 · 만료 · 위조) |
| 담당 라인 제한 | `IsAuthenticated` + 소유/라인 검증 | `L-01`, `L-02`, `I-01`, `I-02`, `I-05~08`, `C-01~04`, `H-01`, `H-02` (작업자 담당 라인 외 차단 `NOT_ASSIGNED_LINE`). 목록 `L-03` · `I-03` 은 담당 라인 것만 보여 줌 | `403 Forbidden` |
| 관리자 전용 | `IsAdminStaff` (`permissions.py`, `is_staff = TRUE`) | `H-03`, `R-01~03`, `D-01~08`, `U-01~04`, `/admin/` | `403 Forbidden` |

---

## 6. FastAPI 내부 AI 추론 API 상세 명세

> 브라우저는 FastAPI(`http://127.0.0.1:8001`)를 직접 호출하지 않으며, Django 서버(`drf/kimchi/ai_client.py` `call_fastapi_predict()`, `services.py` `execute_inspection()`에서 호출)만 내부 HTTP로 호출한다. FastAPI는 순수 객체검출 추론과 이미지 품질 지표 산출만 전담하며, OK/NG/UNKNOWN 판정 및 DB 저장은 Django가 전담한다.

### `F-02` AI 서버 상태 확인 (`GET http://127.0.0.1:8001/health`)
- **역할**: FastAPI 서버 기동 여부 및 `final_best.pt` 모델 로딩 준비 상태 확인
- **Response (`200 OK`)**:
  ```json
  {
    "status": "ok",
    "model_ready": true,
    "model_key": "yolo11s_cabbage",
    "model_version": "exp050",
    "runtime": "pytorch",
    "weight_path": "models/best.pt",
    "imgsz": 2240,
    "conf": 0.25,
    "classes": {"0": "leaf_paper", "1": "plastic_stone_metal", "2": "branch", "3": "insect", "4": "rubber_glove_unused", "5": "disease_browning", "6": "green_onion_pepper"}
  }
  ```
- **`runtime`**: 추론 실행기. `pytorch`(PC · EC2) / `tensorrt`(Jetson GPU, `AI_ENGINE_PATH`) / `onnx`(Jetson CPU 폴백) / `ensemble`(`AI_ENSEMBLE_CONFIG` 를 켠 조합 모델)
- **모델 미준비 시**: `503 Service Unavailable` (`model_ready: false`)

### `F-01` 배추 이미지 이물검출 추론 (`POST http://127.0.0.1:8001/predict`)
- **참조 기능 ID**: `F-003` (AI 검사 시작)
- **Request**: `multipart/form-data`, `file` 필드에 검사 사진 1장 (JPEG/PNG/WEBP, 20MB 이하 — 실제 촬영본 4848×2704 약 3MB)
- **추론 설정 (학습 확정값, 임의 변경 금지)**: 모델 `exp050`(YOLO11s) · `imgsz 2240` · `conf 0.25` · `iou` 기본값 0.7 — 근거 `ai/subject8/reports/final_model_selection.md`. 서버 시작 시 모델을 한 번 로딩·예열하고 요청마다 재사용한다.
- **조합 검출기 (선택)**: 서버를 `AI_ENSEMBLE_CONFIG=../ai/subject8/configs/best_model_v11_2.yaml` 로 켜면 모델 여러 개를 합친 최종 모델 `ens_v11_2` 로 추론한다. 요청·응답 형식은 같고 `model_version` 이 `ens_v11_2` 다. 갈변은 `confidence >= 0.2`, 나머지 Class 는 `>= 0.25` 만 반환한다. 설정을 읽지 못하면 `exp050` 으로 바꾸지 않고 `503` 을 낸다.
- **Response (`200 OK`)**:
  ```json
  {
    "model_key": "yolo11s_cabbage",
    "model_version": "exp050",
    "detections": [
      {"class_id": 3, "class_name": "insect", "confidence": 0.91, "bbox": [0.412, 0.285, 0.498, 0.360]}
    ],
    "details": {
      "image_width": 1920,
      "image_height": 1080,
      "inference_ms": 42.5,
      "mean_brightness": 128.4,
      "blur_score": 145.2
    }
  }
  ```
- **이미지 입력 제한**: 압축 파일 20MB 이하, JPEG/PNG/WEBP, 가로·세로 각각 10,000px 이하, 전체 2,000만 픽셀 이하, 가로·세로 비율 최대 8:1. PIL 헤더로 크기를 확인한 뒤 OpenCV 디코딩을 수행한다. 해상도 초과는 `413`, 손상·미지원 형식·비정상 비율은 `400`으로 반환한다.
- **데이터 기준**:
  - `confidence`: `0.0 ~ 1.0` (`conf >= 0.25` 검출 반환, 검출 없음은 정상 응답으로 `detections: []`)
  - `bbox`: 원본 이미지 대비 정규화 좌표 `[x1, y1, x2, y2]` (`0.0 ~ 1.0`)
  - `mean_brightness`: 원본 흑백 평균 (`0 ~ 255`)
  - `blur_score`: **가로 1280 으로 줄인 흑백 이미지**의 Laplacian 분산. 원본(4848×2704)에서 계산하면 선명한 사진도 24 ~ 29 로 낮게 나와 판정 기준에 모두 걸리므로, 해상도와 무관하게 같은 기준을 쓰도록 축소 후 계산한다 (Validation 104장: 선명 125 ~ 167, 인공 흐림 3.6 ~ 34.5).
- **오류 기준**:
  - `400 Bad Request`: 이미지 파일 누락·손상·지원하지 않는 형식 (Django는 `FAILED` 또는 오류 안내 처리, 절대 `OK`로 저장하지 않음)
  - `403 Forbidden`: `AI_ALLOW_EXPERIMENT_OPTIONS=0` 상태에서 실험 헤더(`X-Experiment-Delay-Ms` · `X-Experiment-Force-Error`) 전달
  - `413 Content Too Large`: 20MB 또는 해상도 제한 초과
  - `422 Unprocessable Entity`: multipart `file` 필드 누락
  - `503 Service Unavailable`: 모델 미로딩 상태
  - `500 Internal Server Error` / 타임아웃: 추론 실패 (Django `InspectionJob.status = 'FAILED'`, `error_message` 기록)

---

## 7. API별 구현 위치 및 실제 호출 검증

> 2026-12-10 로컬 서버(Django `:8000` + FastAPI `:8001`, YOLO `exp050`)에 실제로 요청을 보내 받은 응답이다. `I-01` · `I-05` · `R-03`은 비동기 구성(Django + Redis + Celery Worker + FastAPI)에서 호출한 응답이다. 비밀번호는 `********`로 가렸다. 응답이 긴 목록은 앞부분만 적었다.

### 7-1. 요구사항 · 뷰 함수 · 호출 결과 요약

| API ID | 기능 ID | 화면 ID (코드 호출) | 요구사항 ID | 뷰 (파일 · 클래스/함수) | 호출하는 화면 코드 | 호출 결과 |
| --- | --- | --- | --- | --- | --- | --- |
| `A-01` | `F-001` | SCR-01 | FR-01 | drf/kimchi/api_views.py · SignupView | static/kimchi/js/auth.js | 201 Created · 2026-12-10 로컬 호출 |
| `A-02` | `F-002` | SCR-02 | FR-02 | drf/kimchi/api_views.py · LoginView | static/kimchi/js/auth.js | 200 OK · 2026-12-10 로컬 호출 |
| `A-03` | `F-002` | 공통 (api.js `apiFetch()` 401 → 재발급) | FR-02 | drf/kimchi/api_views.py · SafeTokenRefreshView | static/kimchi/js/api.js · apiFetch() | 200 OK · 2026-12-11 로컬 실서버(화면 F12) |
| `A-05` | `F-002` | SCR-03~08 (공통) | FR-02 | drf/kimchi/api_views.py · MeView | static/kimchi/js/api.js · guardPage() | 200 OK · 2026-12-10 로컬 호출 |
| `A-06` | `F-002` | 공통 헤더 (로그인 후 모든 화면) | FR-03 | drf/kimchi/api_views.py · LogoutView | static/kimchi/js/api.js | 205 Reset Content · 2026-12-11 로컬 실서버 |
| `A-07` | `F-002` | SCR-02 | FR-02 | drf/kimchi/api_views.py · PasswordResetView | static/kimchi/js/auth.js | 200 OK · 2026-12-31 로컬 호출(화면) |
| `A-08` | `F-002` | 내 복구 코드 (`/account/`) | FR-02 | drf/kimchi/api_views.py · RecoveryCodeView | static/kimchi/js/auth.js | 200 OK · 2026-12-31 로컬 호출(화면) |
| `L-01` | `F-003` | SCR-03 | FR-04 | drf/kimchi/api_views.py · LineStartView | static/kimchi/js/inspection.js | 200 OK · 2026-12-10 로컬 호출 |
| `L-02` | `F-003` | SCR-03 | FR-04 | drf/kimchi/api_views.py · LineStopView | static/kimchi/js/inspection.js | 200 OK · 2026-12-10 로컬 호출 |
| `L-03` | `F-003` | SCR-03, SCR-05 | FR-04, FR-07 | drf/kimchi/api_views.py · LineListView | static/kimchi/js/inspection.js, handover.js | 200 OK · 2026-12-10 로컬 호출 |
| `I-01` | `F-003` | SCR-03 | FR-04, FR-05 | drf/kimchi/api_views.py · InspectionCreateView → tasks.enqueue_inspection_job()<br>drf/kimchi/tasks.py · run_inspection_job() (Celery Worker) → services.execute_inspection() | static/kimchi/js/inspection.js | 202 Accepted · 2026-12-10 로컬 호출 (비동기 접수, `job_id` 반환) |
| `I-02` | `F-004` | SCR-03, SCR-04 | FR-06 | drf/kimchi/api_views.py · EventDetailView | static/kimchi/js/inspection.js, history.js | 200 OK · 2026-12-10 로컬 호출 |
| `I-03` | `F-004` | SCR-03, SCR-04 | FR-05, FR-06 | drf/kimchi/api_views.py · EventListView | static/kimchi/js/inspection.js, history.js | 200 OK · 2026-12-10 로컬 호출 |
| `I-05` | `F-003` | SCR-03 | FR-04 | drf/kimchi/api_views.py · JobDetailView | static/kimchi/js/inspection.js (`pollJob()`) | 200 OK · 2026-12-10 로컬 호출 (`PENDING` → `RUNNING` → `SUCCESS`) |
| `I-06` | `F-003` | SCR-03 | FR-05 | drf/kimchi/api_views.py · EventActionView | static/kimchi/js/inspection.js | 200 OK · 2026-12-10 로컬 호출 |
| `I-07` | `F-003` | SCR-03, SCR-04, SCR-08 | FR-05, FR-06, FR-12 | drf/kimchi/api_views.py · EventImageView | static/kimchi/js/photo.js (`showEvent()`, `smallPhoto()`) | 200 OK · 2026-12-31 테스트 DB + 실제 FastAPI, 브라우저 확인 |
| `I-08` | `F-003` | 없음 (Raspberry Pi) | FR-05 | drf/kimchi/api_views.py · LatestJobView | edge/signal_light.py · watch() | 200 OK / 204 No Content · 2026-12-29 로컬 호출 |
| `C-01` | `F-003` | SCR-03 | FR-04 | drf/kimchi/api_captures.py · CaptureCreateView | static/kimchi/js/inspection.js (`captureAndGetJobId()`) | 202 Accepted · 2026-12-29 로컬 호출 (모의 카메라) |
| `C-02` | `F-003` | SCR-03 | FR-04 | drf/kimchi/api_captures.py · CaptureDetailView | static/kimchi/js/inspection.js (`captureAndGetJobId()`) | 200 OK · 2026-12-29 로컬 호출 (모의 카메라) |
| `C-03` | `F-003` | 없음 (카메라 PC) | FR-04 | drf/kimchi/api_captures.py · CaptureTakeView | edge/win_camera.py · CameraServer.take() | 200 OK / 204 No Content · 2026-12-29 로컬 호출 (모의 카메라) |
| `C-04` | `F-003` | 없음 (카메라 PC) | FR-04 | drf/kimchi/api_captures.py · CapturePhotoView | edge/win_camera.py · CameraServer.send_photo() | 202 Accepted · 2026-12-29 로컬 호출 (모의 카메라) |
| `H-01` | `F-004` | SCR-05 | FR-07 | drf/kimchi/api_views.py · HandoverView.get | static/kimchi/js/handover.js | 200 OK · 2026-12-10 로컬 호출 |
| `H-02` | `F-004` | SCR-05 | FR-07 | drf/kimchi/api_views.py · HandoverView.post | static/kimchi/js/handover.js | 201 Created · 2026-12-10 로컬 호출 (확인 완료된 메모 수정 시 409 HANDOVER_LOCKED도 확인) |
| `H-03` | `F-005` | SCR-05 | FR-07 | drf/kimchi/api_views.py · HandoverConfirmView | static/kimchi/js/handover.js | 200 OK · 2026-12-10 로컬 호출 |
| `R-01` | `F-005` | SCR-08 | FR-12 | drf/kimchi/api_views.py · ReviewListView | static/kimchi/js/review.js | 200 OK · 2026-12-10 로컬 호출 (판정보류 0건 상태) |
| `R-02` | `F-005` | SCR-08 | FR-12 | drf/kimchi/api_views.py · EventReviewView | static/kimchi/js/review.js | 200 OK · 2026-12-10 로컬 호출 |
| `R-03` | `F-005` | SCR-08 | FR-12 | drf/kimchi/api_views.py · JobRetryView → tasks.enqueue_inspection_job() | static/kimchi/js/review.js | 202 Accepted · 2026-12-10 로컬 호출 (일부러 깨진 이미지로 만든 FAILED Job 재시도, 접수 시 새 Job `PENDING` → Worker 실행 후 FAILED) |
| `D-01` | `F-005` | SCR-06 | FR-13 | drf/kimchi/api_dashboard.py · MartRefreshView | static/kimchi/js/dashboard.js | 201 Created · 2026-12-10 로컬 호출 |
| `D-02` | `F-005` | SCR-06 | FR-13 | drf/kimchi/api_dashboard.py · MartLatestView | static/kimchi/js/dashboard.js | 200 OK · 2026-12-10 로컬 호출 |
| `D-03` | `F-005` | SCR-06 | FR-14 | drf/kimchi/api_dashboard.py · SummaryView | static/kimchi/js/dashboard.js | 200 OK · 2026-12-10 로컬 호출 |
| `D-04` | `F-005` | SCR-06 | FR-14 | drf/kimchi/api_dashboard.py · ShiftsView | static/kimchi/js/dashboard.js | 200 OK · 2026-12-10 로컬 호출 |
| `D-05` | `F-005` | SCR-06 | FR-15 | drf/kimchi/api_dashboard.py · DefectTypesView | static/kimchi/js/dashboard.js | 200 OK · 2026-12-10 로컬 호출 |
| `D-06` | `F-005` | SCR-06 | FR-16 | drf/kimchi/api_dashboard.py · DevicesView | static/kimchi/js/dashboard.js | 200 OK · 2026-12-10 로컬 호출 |
| `D-07` | `F-005` | SCR-06 | FR-16 | drf/kimchi/api_dashboard.py · ModelsView | static/kimchi/js/dashboard.js | 200 OK · 2026-12-10 로컬 호출 |
| `D-08` | `F-005` | SCR-06 | FR-16 | drf/kimchi/api_dashboard.py · FailuresView | static/kimchi/js/dashboard.js | 200 OK · 2026-12-10 로컬 호출 |
| `U-01` | `F-005` | SCR-07 | FR-08 | drf/kimchi/api_users.py · UserListView | static/kimchi/js/users.js | 200 OK · 2026-12-30 로컬 호출(화면) |
| `U-02` | `F-005` | SCR-07 | FR-08 | drf/kimchi/api_users.py · UserDetailView.patch | static/kimchi/js/users.js | 200 OK · 2026-12-30 로컬 호출(화면) |
| `U-03` | `F-005` | SCR-07 | FR-08 | drf/kimchi/api_users.py · UserDetailView.delete | static/kimchi/js/users.js | 204 No Content · 2026-12-30 로컬 호출(화면) |
| `U-04` | `F-005` | SCR-07 | FR-08 | drf/kimchi/api_users.py · UserRecoveryCodeView | static/kimchi/js/users.js | 200 OK · 2026-12-31 로컬 호출(화면) |
| `F-01` | `F-003` | 없음 (서버 내부, I-01 경유) | FR-04 | ai-server/main.py · predict() | drf/kimchi/ai_client.py · call_fastapi_predict() | 200 OK · 2026-12-10 로컬 호출 |
| `F-02` | `F-003` | 없음 (서버 내부) | FR-04 | ai-server/main.py · health() | 없음 (서버 상태 확인용) | 200 OK · 2026-12-10 로컬 호출 |

### 7-2. 요청 · 응답 JSON

#### `A-01` `POST` `/api/v1/auth/signup/`

- 요구사항 FR-01 · 기능 `F-001` · 뷰 drf/kimchi/api_views.py · SignupView · 결과 201 Created · 2026-12-10 로컬 호출

요청:

```json
{
  "username": "apitest_123311",
  "password": "********",
  "password2": "********"
}
```

응답:

```json
{
  "id": 4,
  "username": "apitest_123311",
  "approval_status": "PENDING"
}
```

#### `A-02` `POST` `/api/v1/auth/login/`

- 요구사항 FR-02 · 기능 `F-002` · 뷰 drf/kimchi/api_views.py · LoginView · 결과 200 OK · 2026-12-11 로컬 실서버

요청:

```json
{
  "username": "<관리자 계정>",
  "password": "********"
}
```

응답:

```json
{
  "access": "<JWT — 30분>",
  "refresh": "<JWT — 12시간>",
  "user": {
    "id": 1,
    "username": "<관리자 계정>",
    "is_staff": true,
    "approval_status": "APPROVED",
    "assigned_lines": [
      {
        "id": 1,
        "device_id": "LINE1-CAM01",
        "name": "1라인 카메라 1",
        "line_name": "LINE1"
      },
      "... 외 1건"
    ]
  }
}
```

#### `A-03` `POST` `/api/v1/auth/token/refresh/`

- 요구사항 FR-02 · 기능 `F-002` · 뷰 drf/kimchi/api_views.py · SafeTokenRefreshView (Simple JWT `TokenRefreshView` 기반) · 결과 200 OK · 2026-12-11 로컬 실서버(화면 F12)

요청:

```json
{
  "refresh": "<JWT>"
}
```

응답:

```json
{
  "access": "<새 JWT>"
}
```

토큰 없이 업무 API 호출 (`401`):

```json
{
  "detail": "Authentication credentials were not provided."
}
```

만료된 Access 로 호출 (`401`):

```json
{
  "detail": "Given token not valid for any token type",
  "code": "token_not_valid",
  "messages": ["... token_class: AccessToken, message: Token is expired ..."]
}
```

#### `A-05` `GET` `/api/v1/auth/me/`

- 요구사항 FR-02 · 기능 `F-002` · 뷰 drf/kimchi/api_views.py · MeView · 결과 200 OK · 2026-12-10 로컬 호출
- 비고: 모든 로그인 화면이 `api.js` `guardPage()` 에서 호출 (화면 접근 확인 · 이름 · 관리자 메뉴)

요청:

```
(본문 없음)
```

응답:

```json
{
  "id": 1,
  "username": "<관리자 계정>",
  "is_staff": true,
  "approval_status": "APPROVED",
  "assigned_lines": [
    {
      "id": 1,
      "device_id": "LINE1-CAM01",
      "name": "1라인 카메라 1",
      "line_name": "LINE1"
    },
    "... 외 1건"
  ]
}
```

#### `A-06` `POST` `/api/v1/auth/logout/`

- 요구사항 FR-03 · 기능 `F-002` · 뷰 drf/kimchi/api_views.py · LogoutView · 결과 205 Reset Content · 2026-12-11 로컬 실서버(화면 F12)
- 비고: 공통 헤더 로그아웃 버튼 (`api.js`)

요청:

```json
{
  "refresh": "<JWT>"
}
```

응답:

```
(본문 없음)
```

#### `L-01` `POST` `/api/v1/lines/{id}/start/`

- 요구사항 FR-04 · 기능 `F-003` · 뷰 drf/kimchi/api_views.py · LineStartView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
(본문 없음)
```

응답:

```json
{
  "id": 1,
  "device_id": "LINE1-CAM01",
  "name": "1라인 카메라 1",
  "line_name": "LINE1",
  "device_type": "conveyor_sim",
  "is_running": true,
  "is_active": true,
  "last_seen_at": "2026-12-10T12:32:55.445053+09:00"
}
```

#### `L-02` `POST` `/api/v1/lines/{id}/stop/`

- 요구사항 FR-04 · 기능 `F-003` · 뷰 drf/kimchi/api_views.py · LineStopView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
(본문 없음)
```

응답:

```json
{
  "id": 1,
  "device_id": "LINE1-CAM01",
  "name": "1라인 카메라 1",
  "line_name": "LINE1",
  "device_type": "conveyor_sim",
  "is_running": false,
  "is_active": true,
  "last_seen_at": "2026-12-10T12:33:12.254872+09:00"
}
```

#### `L-03` `GET` `/api/v1/lines/`

- 요구사항 FR-04, FR-07 · 기능 `F-003` · 뷰 drf/kimchi/api_views.py · LineListView · 결과 200 OK · 2026-12-10 로컬 호출
- 비고: SCR-05(인수인계)에서도 호출하지만 05에는 없음

요청:

```
(본문 없음)
```

응답:

```json
[
  {
    "id": 1,
    "device_id": "LINE1-CAM01",
    "name": "1라인 카메라 1",
    "line_name": "LINE1",
    "device_type": "conveyor_sim",
    "is_running": false,
    "is_active": true,
    "last_seen_at": "2026-12-10T12:32:55.445053+09:00"
  },
  "... 외 1건"
]
```

#### `I-01` `POST` `/api/v1/inspections/`

- 요구사항 FR-04, FR-05 · 기능 `F-003` · 뷰 drf/kimchi/api_views.py · InspectionCreateView → tasks.enqueue_inspection_job() → (Worker) tasks.run_inspection_job() → services.execute_inspection() · 결과 **202 Accepted** · 2026-12-10 실서버 호출 (아래 `201` 응답 예시는 동기 비교 모드 `INSPECTION_ASYNC=0`)

비동기 응답 (`202`, 기본):

```json
{
  "job_id": "92493bb8-bbc7-43a1-ba04-64ee71eb2c17",
  "request_id": "e16dc43e-3271-4d62-bafc-4a26ce5c6514",
  "status": "PENDING",
  "status_url": "/api/v1/jobs/92493bb8-bbc7-43a1-ba04-64ee71eb2c17/"
}
```

큐 등록 실패 (`503`):

```json
{ "code": "QUEUE_UNAVAILABLE", "message": "검사 작업 접수 실패, 잠시 후 다시 시도", "job_id": "05d81129-a523-4199-9da0-5734b0c91cab" }
```

요청:

```json
{
  "device_id": "LINE1-CAM01",
  "input_ref": "sample.jpg",
  "file": "<이미지 파일 multipart>"
}
```

응답:

```json
{
  "job_id": "94592667-70b7-4e17-a86e-2e8efdddb1b2",
  "status": "SUCCESS",
  "error_message": null,
  "event": {
    "id": 4,
    "event_id": "LINE1-CAM01-20261210-123312-93b5e9",
    "job_id": "94592667-70b7-4e17-a86e-2e8efdddb1b2",
    "device_id": "LINE1-CAM01",
    "line_name": "LINE1",
    "input_ref": "inspect/LINE1-CAM01_20261210-123311_57f1e3.jpg",
    "ai_model": "yolo11s_cabbage:exp050",
    "decision_rule_version": "v1.0",
    "predicted_label": "green_onion_pepper",
    "confidence": 0.9181,
    "...": "키 14개 더"
  }
}
```

#### `I-02` `GET` `/api/v1/events/{event_id}/`

- 요구사항 FR-06 · 기능 `F-004` · 뷰 drf/kimchi/api_views.py · EventDetailView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
(본문 없음)
```

응답:

```json
{
  "id": 4,
  "event_id": "LINE1-CAM01-20261210-123312-93b5e9",
  "job_id": "94592667-70b7-4e17-a86e-2e8efdddb1b2",
  "device_id": "LINE1-CAM01",
  "line_name": "LINE1",
  "input_ref": "inspect/LINE1-CAM01_20261210-123311_57f1e3.jpg",
  "ai_model": "yolo11s_cabbage:exp050",
  "decision_rule_version": "v1.0",
  "predicted_label": "green_onion_pepper",
  "confidence": 0.9181,
  "...": "키 14개 더"
}
```

#### `I-03` `GET` `/api/v1/events/`

- 요구사항 FR-05, FR-06 · 기능 `F-004` · 뷰 drf/kimchi/api_views.py · EventListView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
쿼리: decision=NG
```

응답:

```json
{
  "count": 4,
  "next": null,
  "previous": null,
  "results": [
    {
      "id": 4,
      "event_id": "LINE1-CAM01-20261210-123312-93b5e9",
      "job_id": "94592667-70b7-4e17-a86e-2e8efdddb1b2",
      "device_id": "LINE1-CAM01",
      "line_name": "LINE1",
      "input_ref": "inspect/LINE1-CAM01_20261210-123311_57f1e3.jpg",
      "ai_model": "yolo11s_cabbage:exp050",
      "decision_rule_version": "v1.0",
      "predicted_label": "green_onion_pepper",
      "confidence": 0.9181,
      "...": "키 14개 더"
    },
    "... 외 3건"
  ]
}
```

#### `I-05` `GET` `/api/v1/jobs/{job_id}/`

- 요구사항 FR-04 · 기능 `F-003` · 뷰 drf/kimchi/api_views.py · JobDetailView · 결과 200 OK · 2026-12-10 로컬 호출
- 비고: `SCR-03` `inspection.js` `pollJob()` 이 `I-01` `202` 뒤 1초 간격으로 호출 (최대 60초). `SUCCESS` 면 `event_id` 로 `I-02` 조회. 담당 라인이 아니면 `403 NOT_ASSIGNED_LINE`.
- 응답 `durations_ms`: Worker 가 기록한 구간 시간 — `queue_wait`(큐 대기) · `ai_http`(FastAPI 왕복) · `db_save`(결과 저장) · `total`

요청:

```
(본문 없음)
```

응답:

`SUCCESS` 시점 (같은 Job 을 접수 직후 조회하면 `"status": "PENDING"`, `"event_id": null`, `"durations_ms": {}`):

```json
{
  "id": "aad86dec-ef3d-43d0-a847-4b79682412d4",
  "device_id": "LINE1-CAM01",
  "line_name": "LINE1",
  "user": "<관리자 계정>",
  "task": "cabbage_inspection",
  "status": "SUCCESS",
  "input_ref": "inspect/LINE1-CAM01_20261210-162707_b1a37d.jpg",
  "request_id": "195a02f6-bb1c-4af2-82d5-d2be3f843a35",
  "durations_ms": {
    "ai_http": 335.6,
    "queue_wait": 97.4,
    "db_save": 18.2,
    "total": 362.6
  },
  "error_message": null,
  "retry_of": null,
  "...": "키 2개 더"
}
```

#### `I-06` `POST` `/api/v1/events/{id}/action/`

- 요구사항 FR-05 · 기능 `F-003` · 뷰 drf/kimchi/api_views.py · EventActionView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```json
{
  "action_type": "REMOVED"
}
```

응답:

```json
{
  "id": 4,
  "event_id": "LINE1-CAM01-20261210-123312-93b5e9",
  "job_id": "94592667-70b7-4e17-a86e-2e8efdddb1b2",
  "device_id": "LINE1-CAM01",
  "line_name": "LINE1",
  "input_ref": "inspect/LINE1-CAM01_20261210-123311_57f1e3.jpg",
  "ai_model": "yolo11s_cabbage:exp050",
  "decision_rule_version": "v1.0",
  "predicted_label": "green_onion_pepper",
  "confidence": 0.9181,
  "...": "키 14개 더"
}
```

#### `I-07` `GET` `/api/v1/events/{event_id}/image/`

- 요구사항 FR-05 · 기능 `F-003` · 뷰 drf/kimchi/api_views.py · EventImageView · 자동 테스트 `tests_event_image.py` 9개 (2026-12-31)

요청:

```
(본문 없음, Authorization: Bearer <access>)
```

응답: JSON 이 아니라 사진 원본 바이트 (`Content-Type: image/jpeg` 등, `Cache-Control: private, no-store`). 오류만 JSON 이다.

```json
{
  "code": "IMAGE_NOT_FOUND",
  "message": "저장된 검사 사진 없음"
}
```

#### `I-08` `GET` `/api/v1/jobs/latest/?device_id=LINE1-CAM01`

- 요구사항 FR-05 · 기능 `F-003` · 뷰 drf/kimchi/api_views.py · LatestJobView · 결과 200 OK · 2026-12-29 로컬 호출
- 비고: Raspberry Pi `edge/signal_light.py` 가 1초마다 호출한다. 검사가 한 번도 없으면 본문 없이 `204`.

요청:

```
(본문 없음)
```

응답:

```json
{
  "job_id": "edc7a504-87a2-47b7-9cb6-9b45c195735f",
  "device_id": "LINE1-CAM01",
  "status": "SUCCESS",
  "decision": "NG",
  "predicted_label": "plastic_stone_metal",
  "error_message": null,
  "created_at": "2026-12-29T05:41:40.903663Z"
}
```

#### `H-01` `GET` `/api/v1/handover/`

- 요구사항 FR-07 · 기능 `F-004` · 뷰 drf/kimchi/api_views.py · HandoverView.get · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
쿼리: date=2026-12-10&line=LINE1
```

응답:

```json
{
  "date": "2026-12-10",
  "shift": "DAY",
  "line": "LINE1",
  "cards": {
    "total": 4,
    "ok": 0,
    "ng": 4,
    "unknown": 0,
    "unknown_open": 0,
    "ng_rate_pct": 100.0,
    "failed_job": 0,
    "failed_open": 0
  },
  "top_defects": [
    {
      "class_id": 6,
      "class_label_ko": "파·고추",
      "count": 24
    }
  ],
  "issues": [],
  "note": {
    "id": 1,
    "text": "API 호출 점검용 메모",
    "written_by": "<관리자 계정>",
    "written_at": "2026-12-10T03:32:37.029568+00:00",
    "confirmed_by": "<관리자 계정>",
    "confirmed_at": "2026-12-10T03:32:37.038027+00:00"
  }
}
```

특이사항이 있을 때 `issues` 한 줄 (판정보류를 관리자가 NG 로 정한 경우):

```json
{
  "time": "17:32",
  "type": "UNKNOWN",
  "device_id": "LINE1-CAM01",
  "message": "IMAGE_TOO_DARK: 조명 어두움 (mean_brightness=10.0)",
  "status": "REVIEWED",
  "result": "NG",
  "handled_by": "<관리자 계정>"
}
```

#### `H-02` `POST` `/api/v1/handover/`

- 요구사항 FR-07 · 기능 `F-004` · 뷰 drf/kimchi/api_views.py · HandoverView.post · 결과 201 Created · 2026-12-10 로컬 호출 (확인 완료된 메모 수정 시 409 HANDOVER_LOCKED도 확인)
- 비고: H-01과 같은 URL · 같은 뷰 클래스

요청:

```json
{
  "date": "2026-11-28",
  "shift": "DAY",
  "line": "LINE1",
  "note": "API 호출 점검용 메모"
}
```

응답:

```json
{
  "id": 2,
  "date": "2026-11-28",
  "shift": "DAY",
  "line": "LINE1",
  "device_id": "LINE1-CAM01",
  "note": "API 호출 점검용 메모",
  "written_by": "<관리자 계정>",
  "written_at": "2026-12-10T12:33:12.310897+09:00",
  "confirmed_by": null,
  "confirmed_at": null
}
```

#### `H-03` `POST` `/api/v1/handover/{id}/confirm/`

- 요구사항 FR-07 · 기능 `F-005` · 뷰 drf/kimchi/api_views.py · HandoverConfirmView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
(본문 없음)
```

응답:

```json
{
  "id": 2,
  "date": "2026-11-28",
  "shift": "DAY",
  "line": "LINE1",
  "device_id": "LINE1-CAM01",
  "note": "API 호출 점검용 메모",
  "written_by": "<관리자 계정>",
  "written_at": "2026-12-10T12:33:12.310897+09:00",
  "confirmed_by": "<관리자 계정>",
  "confirmed_at": "2026-12-10T12:33:12.318980+09:00"
}
```

#### `R-01` `GET` `/api/v1/review/`

- 요구사항 FR-12 · 기능 `F-005` · 뷰 drf/kimchi/api_views.py · ReviewListView · 결과 200 OK · 2026-12-10 로컬 호출 (판정보류 0건 상태)

요청:

```
쿼리: type=unknown
```

응답:

```json
{
  "count": 0,
  "next": null,
  "previous": null,
  "results": []
}
```

#### `R-02` `POST` `/api/v1/events/{id}/review/`

- 요구사항 FR-12 · 기능 `F-005` · 뷰 drf/kimchi/api_views.py · EventReviewView · 결과 200 OK · 2026-12-10 로컬 호출
- 참고: 아래 예시는 2026-12-10 호출 기록이다. 2026-12-14부터 판정보류(`UNKNOWN`)가 아닌 결과에 보내면 `400 NOT_UNKNOWN_EVENT` (06 `R-14`).

요청:

```json
{
  "final_decision": "NG",
  "review_reason": "API 호출 점검: 육안 확인 결과 이물 있음"
}
```

응답:

```json
{
  "id": 4,
  "event_id": "LINE1-CAM01-20261210-123312-93b5e9",
  "job_id": "94592667-70b7-4e17-a86e-2e8efdddb1b2",
  "device_id": "LINE1-CAM01",
  "line_name": "LINE1",
  "input_ref": "inspect/LINE1-CAM01_20261210-123311_57f1e3.jpg",
  "ai_model": "yolo11s_cabbage:exp050",
  "decision_rule_version": "v1.0",
  "predicted_label": "green_onion_pepper",
  "confidence": 0.9181,
  "...": "키 14개 더"
}
```

#### `R-03` `POST` `/api/v1/jobs/{job_id}/retry/`

- 요구사항 FR-12 · 기능 `F-005` · 뷰 drf/kimchi/api_views.py · JobRetryView · 결과 202 Accepted · 2026-12-10 로컬 호출 (일부러 깨진 이미지로 만든 FAILED Job 재시도, 새 Job도 FAILED)

요청:

```
(본문 없음)
```

응답:

```json
{
  "id": "033814df-89a5-4ecd-9735-458b42389521",
  "device_id": "LINE1-CAM01",
  "line_name": "LINE1",
  "user": "<관리자 계정>",
  "task": "cabbage_inspection",
  "status": "PENDING",
  "input_ref": "inspect/LINE1-CAM01_20261210-162708_20317a.jpg",
  "request_id": "205f8640-870b-4044-8e05-3b8614f18daf",
  "durations_ms": {},
  "error_message": null,
  "retry_of": "0ecabc15-2a4a-4a36-89d3-aca4f8ba7733",
  "...": "키 2개 더"
}
```

접수 응답의 `status`는 `PENDING`이다. 이후 `I-05`로 조회하면 깨진 이미지라 `FAILED`(`AI_INVALID_IMAGE`)가 된다.

#### `D-01` `POST` `/api/v1/marts/refresh/`

- 요구사항 FR-13 · 기능 `F-005` · 뷰 drf/kimchi/api_dashboard.py · MartRefreshView · 결과 201 Created · 2026-12-10 로컬 호출

요청:

```
(본문 없음)
```

응답:

```json
{
  "id": 3,
  "generated_at": "2026-12-10T03:33:12.453705Z",
  "source_count": 4,
  "output_dir": "lakehouse/20261210-123312-381021",
  "range": {
    "from": "2026-12-10",
    "to": "2026-12-10"
  },
  "rows": {
    "mart_shift": 1,
    "mart_defect_type": 1,
    "mart_device": 1,
    "mart_model": 1
  },
  "totals": {
    "total": 4,
    "ok": 0,
    "ng": 4,
    "unknown": 0,
    "ng_rate_pct": 100.0,
    "unknown_rate_pct": 0.0,
    "finished_job_count": 6,
    "failed_job_count": 2,
    "job_fail_rate_pct": 33.3
  },
  "elapsed_ms": 72.6
}
```

#### `D-02` `GET` `/api/v1/marts/latest/`

- 요구사항 FR-13 · 기능 `F-005` · 뷰 drf/kimchi/api_dashboard.py · MartLatestView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
(본문 없음)
```

응답:

```json
{
  "id": 3,
  "generated_at": "2026-12-10T03:33:12.453705Z",
  "source_count": 4,
  "output_dir": "lakehouse/20261210-123312-381021",
  "range": {
    "from": "2026-12-10",
    "to": "2026-12-10"
  },
  "rows": {
    "mart_shift": 1,
    "mart_defect_type": 1,
    "mart_device": 1,
    "mart_model": 1
  }
}
```

#### `D-03` `GET` `/api/v1/dashboard/summary/`

- 요구사항 FR-14 · 기능 `F-005` · 뷰 drf/kimchi/api_dashboard.py · SummaryView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
(본문 없음)
```

응답:

```json
{
  "shift": null,
  "total": 4,
  "ok": 0,
  "ng": 4,
  "unknown": 0,
  "ng_rate_pct": 100.0,
  "unknown_rate_pct": 0.0,
  "finished_job_count": 6,
  "failed_job_count": 2,
  "job_fail_rate_pct": 33.3,
  "...": "키 8개 더",
  "shift_applied": false
}
```

#### `D-04` `GET` `/api/v1/dashboard/shifts/`

- 요구사항 FR-14 · 기능 `F-005` · 뷰 drf/kimchi/api_dashboard.py · ShiftsView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
(본문 없음)
```

응답:

```json
{
  "rows": [
    {
      "date": "2026-12-10",
      "shift": "DAY",
      "ok": 0,
      "ng": 4,
      "unknown": 0,
      "total": 4,
      "ng_rate_pct": 100.0,
      "failed_job_count": 2
    }
  ],
  "by_shift": [
    {
      "shift": "OFF_SHIFT",
      "ok": 0,
      "ng": 0,
      "unknown": 0,
      "total": 0,
      "ng_rate_pct": null
    },
    "... 외 2건"
  ],
  "snapshot": {
    "id": 3,
    "generated_at": "2026-12-10T03:33:12.453705Z"
  },
  "from": null,
  "to": null,
  "shift": null,
  "shift_applied": false
}
```

#### `D-05` `GET` `/api/v1/dashboard/defect-types/`

- 요구사항 FR-15 · 기능 `F-005` · 뷰 drf/kimchi/api_dashboard.py · DefectTypesView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
(본문 없음)
```

응답:

```json
{
  "items": [
    {
      "class_id": 6,
      "class_name": "green_onion_pepper",
      "class_label_ko": "파·고추",
      "count": 24
    }
  ],
  "total": 24,
  "snapshot": {
    "id": 3,
    "generated_at": "2026-12-10T03:33:12.453705Z"
  },
  "from": null,
  "to": null,
  "shift": null,
  "shift_applied": false
}
```

#### `D-06` `GET` `/api/v1/dashboard/devices/`

- 요구사항 FR-16 · 기능 `F-005` · 뷰 drf/kimchi/api_dashboard.py · DevicesView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
(본문 없음)
```

응답:

```json
{
  "items": [
    {
      "device_id": "LINE1-CAM01",
      "line_name": "LINE1",
      "total": 4,
      "ng": 4,
      "unknown": 0,
      "unknown_rate_pct": 0.0
    }
  ],
  "snapshot": {
    "id": 3,
    "generated_at": "2026-12-10T03:33:12.453705Z"
  },
  "from": null,
  "to": null,
  "shift": null,
  "shift_applied": false
}
```

#### `D-07` `GET` `/api/v1/dashboard/models/`

- 요구사항 FR-16 · 기능 `F-005` · 뷰 drf/kimchi/api_dashboard.py · ModelsView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
(본문 없음)
```

응답:

```json
{
  "items": [
    {
      "model_key": "yolo11s_cabbage",
      "model_version": "exp050",
      "event_count": 4,
      "avg_ai_http_ms": 415.3,
      "avg_inference_ms": 298.3
    }
  ],
  "snapshot": {
    "id": 3,
    "generated_at": "2026-12-10T03:33:12.453705Z"
  },
  "from": null,
  "to": null,
  "shift": null,
  "shift_applied": false
}
```

#### `D-08` `GET` `/api/v1/dashboard/failures/`

- 요구사항 FR-16 · 기능 `F-005` · 뷰 drf/kimchi/api_dashboard.py · FailuresView · 결과 200 OK · 2026-12-10 로컬 호출

요청:

```
쿼리: page=1&page_size=10
```

응답:

```json
{
  "count": 2,
  "open_count": 1,
  "page": 1,
  "page_size": 10,
  "num_pages": 1,
  "items": [
    {
      "job_id": "200dcf32-e762-4c13-a091-7950a9b5825c",
      "created_at": "2026-12-10T03:33:12.364291Z",
      "date": "2026-12-10",
      "shift": "DAY",
      "device_id": "LINE1-CAM01",
      "line_name": "LINE1",
      "error_code": "AI_INVALID_IMAGE",
      "error_message": "AI_INVALID_IMAGE: FastAPI HTTP 400: 유효하지 않거나 손상된 이미지 파일",
      "request_id": "5d9dbd93-f6e6-459f-9100-a906b13bf0d2",
      "retried": false
    },
    "... 외 1건"
  ]
}
```

#### `F-01` `POST` `FastAPI :8001 /predict`

- 요구사항 FR-04 · 기능 `F-003` · 뷰 ai-server/main.py · predict() · 결과 200 OK · 2026-12-10 로컬 호출
- 비고: API ID가 기능 ID(F-001)와 헷갈림

요청:

```json
{
  "file": "<이미지 파일 multipart>"
}
```

응답:

```json
{
  "model_key": "yolo11s_cabbage",
  "model_version": "exp050",
  "detections": [
    {
      "class_id": 6,
      "class_name": "green_onion_pepper",
      "confidence": 0.9181,
      "bbox": "[...]"
    },
    "... 외 6건"
  ],
  "details": {
    "image_width": 4848,
    "image_height": 2704,
    "inference_ms": 49.9,
    "mean_brightness": 183.57,
    "blur_score": 140.86
  }
}
```

#### `F-02` `GET` `FastAPI :8001 /health`

- 요구사항 FR-04 · 기능 `F-003` · 뷰 ai-server/main.py · health() · 결과 200 OK · 2026-12-10 로컬 호출
- 비고: API ID가 기능 ID(F-001)와 헷갈림

요청:

```
(본문 없음)
```

응답:

```json
{
  "status": "ok",
  "model_ready": true,
  "model_key": "yolo11s_cabbage",
  "model_version": "exp050",
  "runtime": "pytorch",
  "weight_path": "ai/subject8/models/final/final_best.pt",
  "imgsz": 2240,
  "conf": 0.25,
  "classes": {
    "0": "leaf_paper",
    "1": "plastic_stone_metal",
    "2": "branch",
    "3": "insect",
    "4": "rubber_glove_unused",
    "5": "disease_browning",
    "6": "green_onion_pepper"
  }
}
```

#### `C-01` `POST` `/api/v1/captures/`

- 요구사항 FR-04 · 기능 `F-003` · 뷰 drf/kimchi/api_captures.py · CaptureCreateView · 코드 기준 명세 (`202 Accepted`)

요청:

```json
{
  "device_id": "LINE1-CAM01"
}
```

응답 (`202 Accepted`):

```json
{
  "capture_id": "a1b2c3d4-0000-4000-8000-000000000001",
  "status": "WAITING",
  "job_id": null,
  "error_message": null
}
```

#### `C-02` `GET` `/api/v1/captures/{capture_id}/`

- 요구사항 FR-04 · 기능 `F-003` · 뷰 drf/kimchi/api_captures.py · CaptureDetailView · 코드 기준 명세 (`200 OK`)

요청:

```
(본문 없음)
```

응답 (`200 OK`):

```json
{
  "capture_id": "a1b2c3d4-0000-4000-8000-000000000001",
  "status": "DONE",
  "job_id": "fdd60f22-0000-4000-8000-000000000001",
  "error_message": null
}
```

#### `C-03` `POST` `/api/v1/captures/take/`

- 요구사항 FR-04 · 기능 `F-003` · 뷰 drf/kimchi/api_captures.py · CaptureTakeView · 코드 기준 명세 (`200 OK` / 대기 없음 `204 No Content`)

요청:

```json
{
  "device_id": "LINE1-CAM01"
}
```

응답 (`200 OK` — 대기 요청이 없으면 `204 No Content`):

```json
{
  "capture_id": "a1b2c3d4-0000-4000-8000-000000000001",
  "status": "SHOOTING",
  "job_id": null,
  "error_message": null
}
```

#### `C-04` `POST` `/api/v1/captures/{capture_id}/photo/`

- 요구사항 FR-04 · 기능 `F-003` · 뷰 drf/kimchi/api_captures.py · CapturePhotoView · 코드 기준 명세 (`202 Accepted` / 카메라 오류 보고 `200 OK`)

요청 (`multipart/form-data`):

```
file=@photo.jpg   (카메라 촬영 실패 시 JSON: {"error": "촬영 실패 사유"})
```

응답 (`202 Accepted`):

```json
{
  "capture_id": "a1b2c3d4-0000-4000-8000-000000000001",
  "status": "DONE",
  "job_id": "fdd60f22-0000-4000-8000-000000000001",
  "error_message": null
}
```

#### `U-01` `GET` `/api/v1/users/`

- 요구사항 FR-08 · 기능 `F-005` · 뷰 drf/kimchi/api_users.py · UserListView · 코드 기준 명세 (`200 OK`, 관리자 전용)

요청:

```
(본문 없음)
```

응답 (`200 OK`):

```json
{
  "lines": [
    {
      "id": 1,
      "device_id": "LINE1-CAM01",
      "name": "라인 1 카메라",
      "line_name": "LINE1"
    }
  ],
  "users": [
    {
      "id": 3,
      "username": "worker01",
      "approval_status": "PENDING",
      "is_active": false,
      "is_staff": false,
      "line_ids": [],
      "date_joined": "2026-12-30T06:00:00Z",
      "last_login": null
    }
  ]
}
```

#### `U-02` `PATCH` `/api/v1/users/{id}/`

- 요구사항 FR-08 · 기능 `F-005` · 뷰 drf/kimchi/api_users.py · UserDetailView.patch · 코드 기준 명세 (`200 OK`, 관리자 전용)

요청:

```json
{
  "approval_status": "APPROVED",
  "line_ids": [1]
}
```

응답 (`200 OK`):

```json
{
  "id": 3,
  "username": "worker01",
  "approval_status": "APPROVED",
  "is_active": true,
  "is_staff": false,
  "line_ids": ["LINE1-CAM01"],
  "date_joined": "2026-12-30T06:00:00Z",
  "last_login": null
}
```

#### `U-03` `DELETE` `/api/v1/users/{id}/`

- 요구사항 FR-08 · 기능 `F-005` · 뷰 drf/kimchi/api_users.py · UserDetailView.delete · 코드 기준 명세 (`204 No Content`, 관리자 전용)

요청:

```
(본문 없음)
```

응답 (`204 No Content`):

```
(본문 없음)
```
