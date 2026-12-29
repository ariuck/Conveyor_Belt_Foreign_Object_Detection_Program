# 11. Edge AI 및 장비 연동 보고서

> **프로젝트명:** 배추 이물검출 AI 서빙 및 품질 분석 시스템 (3조 김치워리어)  
> **현재 상태:** Jetson 배포 이미지 · 웹 신호등 · 카메라 촬영 프로그램 구현, PC 검증 완료 / Raspberry Pi 4 실물 확인 완료 / 실물 Jetson 배포 · PC 연결 확인 완료 (시험 그림) / 다흥 카메라 · 컨베이어 벨트는 **`⏳ 예정`**  
> **작성 원칙 ([07_공통개발규약.md](07_공통개발규약.md)):** 실제 실행·측정하지 않은 항목은 완료로 표기하지 않고 `⏳ 예정`으로 구분합니다.

---

## 1. 장비 구성 및 연결도

장비마다 한 가지 일만 맡깁니다. Jetson 은 추론만, Raspberry Pi 는 결과 표시만 하고, 판정과 저장은 PC 의 Django 가 합니다.

```mermaid
flowchart LR
    CAM["다흥 USB 카메라"] -->|"사진 한 장"| WIN["카메라 PC (Windows)<br/>edge/win_camera.py"]
    WIN -->|"촬영 요청 조회 · JPEG 업로드"| DJ["PC · Django<br/>접수 · 판정 · 화면"]
    DJ -->|"Redis"| WK["PC · Celery Worker"]
    WK -->|"POST /predict"| JET["Jetson<br/>ai-server (ONNX)"]
    JET -->|"검출 JSON"| WK
    WK -->|"OK / NG / UNKNOWN 저장"| DB[("PostgreSQL")]
    DB --- DJ
    RPI["Raspberry Pi<br/>edge/signal_light.py"] -->|"1초마다 최근 결과 조회 (I-08)"| DJ
    RPI --> WEB["웹 신호등<br/>녹색 · 황색 · 적색"]
```

| 장비 | 역할 | 통신 방식 | 현재 상태 |
| :--- | :--- | :--- | :---: |
| **PC (Docker Compose)** | Django · Celery Worker · PostgreSQL · Redis · 모니터링 | HTTP / Redis / TCP | ✅ 실기동 검증 완료 |
| **Jetson Orin Nano Super** | AI 추론 서버 (`ai-server`, 2장) | HTTP `:8001` (사설 네트워크) | ✅ 실물 배포 · 추론 확인 (2026-12-29, 2-3) |
| **Raspberry Pi 4** | 최근 검사 결과를 웹 신호등으로 표시 (3장) | SSH 연결 안의 HTTP | ✅ 실물 확인 (2026-12-29) |
| **카메라 PC (Windows)** | 촬영 요청을 받아 사진을 찍어 올림 (2-4) | USB → HTTP | ✅ 모의 카메라 검증 / ⏳ 실물 예정 |
| **컨베이어 벨트** | 배추 이송 및 연속 촬영 | — | ⏳ 예정 |

작업자 이상 동작으로 컨베이어를 멈추는 릴레이 제어는 [13](13_스마트팩토리확장계획서.md) 계획이며 이 구성에 들어 있지 않습니다.

---

## 2. Jetson AI 추론

### 2-1. 실행 방식

Jetson 은 PC 와 CPU 종류가 달라(ARM64) PC 이미지를 그대로 쓸 수 없습니다. 같은 `ai-server` 코드로 Jetson 용 이미지([`Dockerfile.jetson`](../deploy/Dockerfile.jetson))를 따로 만듭니다.

| 항목 | PC · EC2 | Jetson | 이렇게 정한 이유 |
| :--- | :--- | :--- | :--- |
| 모델 파일 | `final_best.pt` | 같은 모델을 변환한 `best.onnx` | PyTorch 없이 실행할 수 있다 |
| 추론 실행기 | PyTorch | ONNX Runtime (CPU) | Jetson 의 남은 디스크가 적어 작은 이미지가 필요하다 |
| 이미지 크기 (압축 전) | 약 1.8GB | **약 0.48GB** | — |
| 요청 · 응답 형식 | `F-01` · `F-02` | 같음 | Django 를 고치지 않고 주소만 바꾼다 |

`AI_WEIGHT_PATH` 가 `.onnx` 로 끝나면 ONNX 로 추론합니다([`onnx_detector.py`](../ai-server/onnx_detector.py)). 지금 무엇으로 추론하는지는 `/health` 의 `runtime` 으로 확인합니다. Jetson GPU(TensorRT) 사용은 `⏳ 예정` 입니다.

### 2-2. 변환 전후 비교 (2026-12-29, PC)

| 항목 | 결과 |
| :--- | :--- |
| 판정 (Test 사진 82장, 4848×2704) | ✅ 82장 모두 같음 |
| 검출 개수 | ✅ 422개 = 422개 |
| 확신도 최대 차이 | 0.0000027 |
| 상자 위치 최대 차이 | 사진 크기의 0.029% |
| 1장 추론 시간 (PC CPU, 11장 중앙값) | PyTorch 449ms · ONNX 441ms |
| 추론 중 최대 메모리 (컨테이너, 1600×900 사진) | 약 1.0GB (제한 2.5GB) |

- 82장이 모두 `NG` 라서 정상 사진의 판정은 이 비교에 들어 있지 않습니다.
- PC 에서 잰 시간이며 Jetson 속도가 아닙니다. 실물 Jetson 에서 잰 값은 5장에 있습니다.
- ARM64 이미지는 PC 의 흉내 환경에서 실행해 PC 와 같은 결과(시험 그림 확신도 0.919)를 확인했습니다.

### 2-3. 배포와 연결

이미지 만들기 · 전송 · 되돌리기는 EC2 와 같은 스크립트를 씁니다. 순서와 준비물은 [12](12_서비스배포및운영보고서.md) 2-6 에 있습니다. 배포한 뒤 PC 를 Jetson 에 연결합니다.

1. PC 에서 Jetson 상태를 확인합니다. `"model_ready":true` 와 `"runtime":"onnx"` 가 보여야 합니다.

   ```bash
   curl http://<jetson-ip>:8001/health
   ```

2. 저장소 루트 `.env` 에 `AI_SERVER_URL=http://<jetson-ip>:8001` 을 적고 다시 켭니다.

   ```bash
   docker compose up -d django worker
   ```

   Kubernetes 는 아래 명령으로 바꿉니다. 저장소에 올라가는 `k8s-monitoring/01-config.yaml` 에는 장비 주소를 적지 않습니다.

   ```bash
   kubectl --context=kimchi-k8s -n kimchi set env deployment/django deployment/worker AI_SERVER_URL=http://<jetson-ip>:8001
   ```

3. 검사를 1건 실행하고 **같은 검사 작업 ID** 가 Jetson 로그에 있는지 봅니다. `/health` 만으로는 추론을 Jetson 이 했다는 증거가 되지 않습니다.

   ```bash
   docker logs kimchi-ai --tail 20
   ```

AI 서버에는 로그인이 없습니다. 배포 스크립트는 사설 네트워크 주소로 접속한 장비에만 배포하며, 공유기에서 8001 번을 외부로 열지 않습니다.

Jetson 지표를 Grafana 에서 보려면 `monitoring/prometheus.yml` 의 `jetson` 예시를 켭니다 (`⏳ 예정`).

**확인 결과 (2026-12-29, 실물 Jetson Orin Nano Super · Docker Compose)**

| 확인 | 결과 |
| :--- | :--- |
| 장비 환경 | ARM64 · Jetson Linux R36.4.4 · JetPack 6.2.1 · Docker 29.10.2 · 배포 전 여유 디스크 4.4GB |
| GitHub 이 만든 이미지를 `send.sh` 로 배포 | ✅ 첫 배포 성공, 전송부터 추론 검사까지 1분 19초 |
| `/health` (PC 에서 호출) | ✅ `model_ready: true` · `runtime: onnx` · `exp050` |
| 배포 스크립트의 추론 검사 (회색 원 그림) | ✅ 플라스틱류·돌·금속류, 확신도 0.919 (PC 와 같음) |
| `AI_SERVER_URL` 을 Jetson 으로 바꾸고 검사 1건 | ✅ 같은 작업 ID 가 Worker · Jetson · DB 에 있음 ([06](06_실행검증및연결도.md) 6-1) |
| 정상 사진 (`OK`) · 실제 배추 사진 · 검사 화면 버튼 | ⏳ 예정 (위 1건은 API 로 접수) |
| Kubernetes Worker 에서 Jetson 호출 | ⏳ 예정 |

Jetson 을 끄거나 주소가 바뀌면 검사가 실패합니다. `.env` 의 `AI_SERVER_URL` 을 지우고 `docker compose up -d django worker` 를 실행하면 PC 의 `ai-server` 로 돌아갑니다.

### 2-4. 카메라 촬영 검사

검사 화면에서 `카메라 촬영 검사` 를 누르면 카메라 PC 가 한 장 찍어 올리고, 그 뒤는 파일 업로드 검사와 똑같이 처리됩니다. API 는 [`04` 2-1-1](04_API명세서.md) 에 있습니다.

**준비 (카메라 PC)**

1. 다흥 Galaxy SDK 를 설치하고, SDK 에 들어 있는 `gxipy` 폴더를 `edge/win_camera.py` 옆에 둡니다.
2. `pip install -r edge/requirements.txt`
3. 카메라용 계정을 가입 · 승인하고 관리 화면에서 담당 장치를 지정합니다.

**실행**

```bash
python edge/win_camera.py --server http://127.0.0.1:8000 --device LINE1-CAM01 --user 카메라계정
```

카메라가 없으면 `--image 사진.jpg` 를 붙여 정해진 사진으로 연습할 수 있습니다. Compose 의 Django 는 같은 PC 에서만 접속되므로(`127.0.0.1`), 카메라 PC 가 따로 있으면 3-2 처럼 SSH 로 8000 번을 연결합니다.

**확인 결과 (2026-12-29, 모의 카메라 + 실제 `exp050`)**

| 상황 | 결과 |
| :--- | :--- |
| 버튼 → 촬영 → 추론 → 화면 표시 | ✅ 2.2초 (GPU PC, 동기 모드 1회), Redis · Worker 구성에서도 성공 |
| 동시에 12번 요청 | ✅ 1건만 접수, 11건 `CAPTURE_IN_PROGRESS` |
| 카메라 오류 · 프로그램 꺼짐 · 응답 없음 | ✅ 화면에 이유 표시, 검사는 만들지 않음 |
| 다흥 카메라 실물 촬영 | ⏳ 예정 (코드는 작성, 실물 미확인) |

---

## 3. Raspberry Pi 결과 표시

[`edge/signal_light.py`](../edge/signal_light.py) 가 1초마다 장치의 최근 검사를 조회해(`I-08`) 웹 신호등으로 보여 줍니다. 실제 LED · 릴레이(GPIO)는 쓰지 않습니다. Python 기본 기능만 쓰므로 Raspberry Pi 에 추가로 설치할 것이 없습니다.

![웹 신호등 — 정상 · 판정보류 · 불량](images/edge/signal_light.png)

### 3-1. 표시 규칙

| 검사 상태 | 불 | 이유 · 다음 행동 |
| :---: | :---: | :--- |
| `OK` | 녹색 | 통과 |
| `UNKNOWN` | 황색 | 관리자가 판정 검토(`SCR-08`)에서 확인 |
| `NG` | 적색 | 작업자가 검사 화면에서 `[제거]` / `[재투입]` 기록 |
| `PENDING` · `RUNNING` | 모두 꺼짐 | 검사 중. 60초가 넘으면 오류로 표시 |
| `FAILED` | 모두 꺼짐 + 오류 | 작업 실패는 불량이 아니므로 적색으로 표시하지 않는다 |
| 조회 실패 | 모두 꺼짐 + 오류 | 지난 결과가 지금 결과로 보이지 않게 한다 |

프로그램을 켜거나 연결이 끊겼다 이어졌을 때 이미 끝나 있던 검사는 보여 주지 않고 새 검사를 기다립니다.

### 3-2. 배포와 실행

1. 신호등용 계정을 가입 · 승인하고 관리 화면에서 담당 장치를 지정합니다.
2. PC 의 `~/.config/kimchi/target` 에 `PI_HOST=계정@주소` 를 적고 보냅니다. 시험 → 전송 → 파일 대조(SHA-256) 순서로 진행하고, 이전 파일은 `~/kimchi-light-old` 에 남습니다.

   ```bash
   bash deploy/send_light.sh
   ```

3. 같은 파일에 신호등용 계정을 `LIGHT_USER=` · `LIGHT_PASSWORD=` 로 적고 신호등을 켭니다. PC 의 김치 프로그램(Compose)이 켜져 있어야 합니다.

   ```bash
   bash deploy/run_light.sh
   ```

4. PC 브라우저로 `http://127.0.0.1:18080` 을 엽니다. 끝내려면 `Ctrl+C` 를 누릅니다. Raspberry Pi 의 프로그램도 함께 꺼집니다.

[`run_light.sh`](../deploy/run_light.sh) 는 SSH 연결 하나로 두 방향을 잇습니다. Raspberry Pi 는 PC 의 Django 를, PC 는 신호등 화면(8080)을 봅니다. 두 포트 모두 다른 장비에는 열리지 않습니다.

---

## 4. 컨베이어 통합 검증

### 4-1. 소프트웨어 통합 검증 (2026-12-29)

PC 한 대에서 모의 카메라 → Django → Redis → Worker → Jetson 용 이미지 → 신호등을 모두 실행했습니다. 같은 검사 작업 ID 를 대조한 기록은 [06](06_실행검증및연결도.md) 6장에 있습니다.

![이물(회색 원) 그림을 촬영 검사한 화면](images/edge/inspection_ng.png)

| 시나리오 | 흐름 | PC 검증 | Raspberry Pi 실물 |
| :--- | :--- | :---: | :---: |
| 정상 통과 (`OK`) | 촬영 → 추론 → 녹색 | ✅ 1.5초 | ✅ 1.6 ~ 2.5초 |
| 이물 검출 (`NG`) | 촬영 → 추론 → 적색 | ✅ 2.0초 | ✅ 2.0 ~ 2.9초 |
| 판정보류 (`UNKNOWN`) | 흐린 사진 → 황색 | ✅ 2.0초 | ✅ 2.0 ~ 2.2초 |
| Jetson 중지 | Worker 가 재시도 → 신호등 꺼짐, 60초 뒤 오류 표시 | ✅ | ⏳ 예정 |
| PC(Django) 연결 끊김 | 신호등 꺼짐 + 오류 → 연결되면 다시 표시 | ✅ | ✅ |

시간은 촬영을 요청한 때부터 신호등이 바뀔 때까지 잰 값입니다. PC 검증은 1회씩, Raspberry Pi 는 3회씩 쟀습니다. Raspberry Pi 확인에서도 카메라는 모의 카메라, AI 서버는 PC 의 `ai-server` 를 썼습니다.

### 4-2. 남은 실물 확인 순서 (`⏳ 예정`)

1. ✅ Jetson 배포 → `/health` → 검사 1건의 작업 ID 를 Jetson 로그에서 확인 (2026-12-29, 2-3)
2. 다흥 카메라로 촬영 검사 1건
3. 두 장비를 연결한 상태로 Raspberry Pi 신호등에서 같은 작업 ID 확인
4. 컨베이어에서 정상 · 이물 배추를 차례로 검사하고 5장 표를 채움

---

## 5. 장비별 성능 및 한계

| 항목 | PC 측정값 | Jetson | Raspberry Pi |
| :--- | :---: | :---: | :---: |
| 1장 추론 시간 | ONNX 441ms | 약 3.1 ~ 3.3초 (아래 설명) | — |
| 추론 중 메모리 | 약 1.0GB | 약 0.92GB (제한 2.5GB) | — |
| 촬영 요청 → 신호등 | 1.5 ~ 2.0초 | ⏳ 예정 | 1.6 ~ 2.9초 |
| 신호등 프로그램 메모리 | — | — | 24MB |
| 온도 · 연속 실행 | — | ⏳ 예정 | ⏳ 예정 |

- **Jetson 추론은 PC 보다 느립니다.** 같은 시험 그림(1600×900, 입력 2240, CPU)을 11장씩 두 번 재서 중앙값이 3.1초 · 3.3초였습니다 (가장 짧은 값 2.9초, 가장 긴 값 4.3초). 같은 그림을 PC 의 `ai-server` 컨테이너(PyTorch CPU)에서 재면 0.48초입니다. 표의 441ms 는 실제 사진을 다른 조건에서 잰 값이라 바로 비교하지 않습니다.
- **신호등은 최근 1건만 보여 줍니다.** 1초 안에 여러 검사가 끝나면 앞의 결과는 신호등에 나오지 않습니다. 모든 결과는 검사 이력(`SCR-04`)에 남습니다.
- **신호등은 안전장치가 아닙니다.** 네트워크로 결과를 보여 줄 뿐 컨베이어를 멈추지 않습니다.
- **Jetson GPU 는 쓰지 않습니다.** 지금 CPU 속도로는 한 장씩 처리해 1분에 20장이 안 됩니다. 라인 속도에 부족하면 TensorRT 를 검토합니다.
- **조합 모델 `ens_v10_2` 는 Jetson 이미지에 넣지 않았습니다.** Jetson 은 서비스 기본값 `exp050` 만 실행합니다.
