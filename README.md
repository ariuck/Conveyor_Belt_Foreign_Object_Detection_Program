# 배추 이물 검사 시스템

배추를 찍으면 이물을 찾아 정상 · 불량을 판정하고, 결과를 신호등과 대시보드에 보여 준다. 6인 팀 프로젝트.

[바로 실행](#바로-실행) · [이렇게 정한 이유](#이렇게-정한-이유) · [문제 해결 과정](docs/17_문제해결과정.md) · [팀 역할](#팀) · [설계 문서](docs/README.md) · [Figma](https://www.figma.com/design/l6y6xXDBbAqLZx05B7PQYF)

## 결과

**처음 보는 사진 81장에서 이물 5종 mAP50-95 87.3%** (기준 모델 82.4%)

| 문제 | 한 일 | 전 → 후 | 근거 |
| --- | --- | --- | --- |
| 라인 3개(초당 3장)에서 검사가 밀림 | AI 추론을 CPU 에서 GPU 로 | 평균 완료 31.8초 → **0.22초** | [10](docs/10_시스템모니터링및최적화보고서.md) 2-5 |
| AI 서버가 2분 꺼지면 검사를 잃음 | 연결 실패만 골라 자동 재시도 | 실패 125건 → **0건** (300건 중) | [10](docs/10_시스템모니터링및최적화보고서.md) 2-5 |
| 라인 옆 Jetson 에서 추론이 느림 | ONNX(CPU) 에서 TensorRT(GPU) 로 | 추론 2.4초 → **0.23초** | [11](docs/11_EdgeAI및장비연동보고서.md) 2-6 |
| 대시보드 요약이 느림 | 집계 파일 캐시, 필요한 열만 읽기 | 14.56ms → **3.26ms** | [10](docs/10_시스템모니터링및최적화보고서.md) 5장 |

| 품질 대시보드 (시험 검사 72건) | 이물 종류별 Test 점수 |
| :---: | :---: |
| ![품질 대시보드](docs/images/edge/dashboard_auto_after.png) | ![이물 종류별 Test 점수와 작은 나뭇가지 비율](docs/images/foreign_object_summary.png) |

## 구조

```mermaid
flowchart LR
    UI["웹 화면 (SCR-01 ~ SCR-08)<br/>Django Templates · HTML · JS"] <-->|"REST API (/api/v1/)<br/>JWT Bearer"| DRF["Django + DRF (drf/kimchi)<br/>인증 · 판정 규칙 · ORM · Admin"]
    DRF <-->|"OLTP 저장·조회"| DB[("PostgreSQL<br/>kimchi_db")]
    DRF -->|"Job(PENDING) 저장 후<br/>job_id 등록"| MQ[("Redis<br/>작업 큐")]
    MQ --> WK["Celery Worker (drf/kimchi/tasks.py)<br/>services.execute_inspection()"]
    WK <-->|"상태 RUNNING → SUCCESS/FAILED<br/>결과 저장"| DB
    WK -->|"내부 HTTP POST /predict (:8001)<br/>X-Job-ID"| AI["FastAPI AI 서빙 (ai-server/main.py)<br/>PC: YOLO best.pt / Jetson: TensorRT · ONNX<br/>OpenCV 품질 지표"]
    CAM["카메라 PC<br/>edge/win_camera.py"] -->|"촬영 요청 조회 · 사진 업로드"| DRF
    PI["Raspberry Pi 웹 신호등<br/>edge/signal_light.py"] -->|"1초마다 최근 결과 조회 (I-08)"| DRF
    DB -->|"Bronze → Silver → Gold<br/>Celery Beat 가 30초마다 확인"| LH["Lakehouse · Data Mart<br/>(Parquet / JSON)"]
    LH -->|"D-01 ~ D-08"| UI
```

1. 사진이 들어오면 Django 가 작업을 저장하고 바로 응답한다.
2. Celery Worker 가 AI 서버에 추론을 맡기고, Django 의 판정 규칙으로 `OK` · `NG` · `UNKNOWN`(판정보류)을 정한다.
3. 결과는 신호등에 바로 뜨고, 30초마다 Lakehouse 로 집계되어 대시보드가 바뀐다.

**기술:** YOLO11 · PyTorch · TensorRT · FastAPI · Django REST Framework · Celery · Redis · PostgreSQL · Parquet · Docker Compose · Kubernetes · Prometheus · Grafana · GitHub Actions

## 이렇게 정한 이유

| 갈림길 | 고른 것 | 이유와 근거 | 한계 |
| --- | --- | --- | --- |
| 추론이 끝날 때까지 기다리기 / 작업 큐 | 작업 큐 (Redis · Celery) | 접수 응답이 282ms → 60ms. AI 서버가 멈춰도 요청이 묶이지 않는다 ([06](docs/06_실행검증및연결도.md) 1-5) | 결과가 뜨는 시간 자체는 조금 늦다 (292 → 346ms) |
| 사진을 무작위로 나누기 / 촬영 묶음째 나누기 | 촬영 묶음째 | 이어 찍은 사진이 학습과 평가에 섞이면 점수가 부풀려진다 ([17](docs/17_문제해결과정.md) 1장) | 파/고추는 묶음이 적어 Test 6장이 학습과 같은 때 찍은 사진이다 |
| 가장 정확한 모델 하나 / 쓰는 곳마다 다르게 | 쓰는 곳마다 다르게 | 가장 정확한 모델은 한 장에 약 2초라 라인에 맞지 않는다. 모델 177개를 같은 기준으로 다시 채점해 골랐다 ([15](docs/15_이물검출성능정리.md)) | 관리할 모델이 3개다 |
| Jetson 에 모델 3개 결합 / 1개 | 1개 (`exp268`) | 3개는 점수가 1.5%p 높지만 틀린 표시가 11 → 22곳으로 늘었다 ([11](docs/11_EdgeAI및장비연동보고서.md) 2-6) | 점수는 PC 의 3개 결합보다 낮다 |
| 갈변도 자동 판정 / 사람이 확인 | 사람이 확인 | 원인은 모델보다 빠진 라벨이었다. 라벨을 채워도 Test 9.5% 라 판정에 쓰지 않는다 ([17](docs/17_문제해결과정.md) 4장) | 갈변은 후보로만 표시한다 |

## 아직 안 되는 것

- 실제 배추와 움직이는 컨베이어에서는 확인하지 못했다. 카메라는 멈춘 벨트에 놓은 인쇄 사진 10장으로 확인했다.
- 정상 김치 사진이 없어, 잘못 울리는 비율은 이물 없는 조각 471개로만 추정했다 (0 ~ 1개).
- 최종 모델은 Test 를 본 뒤 갈변 부분을 바꾼 것이다. 갈변까지 6종 점수는 Test 를 처음 봤을 때 73.7%, 지금 74.3% 다.
- EC2 에서는 설치 · 검사 1건 · 교체 · 복구 · 모니터링까지 확인했다. 카메라와 신호등 연결은 PC 에서만 확인했다.

## 두 가지 버전

```mermaid
flowchart LR
    U1["브라우저<br/>사진 올리기"] --> E1
    C1["카메라 PC<br/>촬영"] -->|"HTTPS"| E1
    E1 --> L1["Raspberry Pi<br/>신호등"]
    subgraph SV["서버 버전 · AWS EC2 한 대"]
        E1["화면 · 판정 · DB"] --> A1["AI 추론<br/>PyTorch"]
    end
    subgraph FV["공장 버전 · 공장 안 네트워크"]
        C2["카메라 PC<br/>촬영"] --> P2["공장 PC<br/>화면 · 판정 · DB"] --> J2["Jetson<br/>AI 추론 (TensorRT / ONNX)"]
        P2 --> L2["Raspberry Pi<br/>신호등"]
    end
```

| | 서버 버전 (EC2) | 공장 버전 (Jetson) |
| --- | --- | --- |
| 쓰는 때 | 여러 사람이 인터넷으로 볼 때 | 라인 옆에서 찍고 바로 판정할 때 |
| AI 추론 | 같은 EC2 | Jetson (TensorRT GPU) |
| 설치 | [12](docs/12_서비스배포및운영보고서.md) 2-5 | [11](docs/11_EdgeAI및장비연동보고서.md) |

화면 · API · 판정 기준 · DB 는 같다. 배포 파일만 [`deploy/`](deploy/README.md) 에서 나뉜다.

## 화면과 장비

`검사` · `검사 이력` · `인수인계` · `판정 검토` · `대시보드` · `사용자 관리` 를 포함해 화면 8개다. 전체 흐름은 [화면 연결 그림](docs/images/screen_flow_sketch.svg), 버튼별 동작은 [05](docs/05_화면설계서.md) 에 있다.

![실물 하드웨어 구성 — 다흥 USB 카메라 · 조명 후드 · 컨베이어 벨트](docs/images/edge/hardware_conveyor_camera.png)

- **전체 검사 시연 영상 (2분 31초 — 다흥 카메라 · Jetson · 신호등):** [docs/images/edge/camera_inspection_demo.mp4](docs/images/edge/camera_inspection_demo.mp4)
- **실물 컨베이어 · 다흥 카메라 동작 영상 (10초, 인쇄 샘플 이송 · 연결 확인용):** [docs/images/edge/conveyor_camera_demo.mp4](docs/images/edge/conveyor_camera_demo.mp4)
- **실물 검사 결과 · 웹 신호등 · 대시보드 자동 반영(`71건 → 72건`):** [docs/11 EdgeAI및장비연동보고서](docs/11_EdgeAI및장비연동보고서.md)

## 바로 실행

Docker 가 있으면 된다. 저장소 전체는 학습 기록까지 약 6GB 라서, 실행에 필요한 것만 약 150MB 받는다.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/ariuck/Conveyor_Belt_Foreign_Object_Detection_Program.git
cd Conveyor_Belt_Foreign_Object_Detection_Program
git sparse-checkout set --no-cone '/*' '!/ai/' '/ai/subject8/models/final/'

cp .env.example .env        # 비밀번호와 키를 채운다 (만드는 명령은 18 의 ④)
docker compose -f compose.yaml up --build -d
docker compose -f compose.yaml exec django python manage.py migrate
docker compose -f compose.yaml exec django python manage.py createsuperuser
```

`http://127.0.0.1:8000/login/` 에서 로그인한다. 개발 환경 · 모니터링 · Kubernetes · EC2 · Jetson 은 [18 설치와 실행](docs/18_설치와실행.md) 에 있다.

## 문서

| 궁금한 것 | 문서 |
| --- | --- |
| 막혔던 문제와 판단 | [17 문제해결과정](docs/17_문제해결과정.md) |
| 기능이 어느 코드로 이어지는지 | [00 전체연결가이드](docs/00_전체연결가이드.md) |
| 모델과 실험 | [15 이물검출성능정리](docs/15_이물검출성능정리.md) · [09 AI실험및성능개선보고서](docs/09_AI실험및성능개선보고서.md) · [08 AI모델개발계획및설계서](docs/08_AI모델개발계획및설계서.md) |
| 설계 | [01 기능](docs/01_기능정의서.md) · [02 ERD](docs/02_ERD.md) · [03 테이블](docs/03_테이블명세서.md) · [04 API](docs/04_API명세서.md) · [05 화면](docs/05_화면설계서.md) |
| 운영 · 배포 · 장애 | [10 모니터링](docs/10_시스템모니터링및최적화보고서.md) · [11 장비 연동](docs/11_EdgeAI및장비연동보고서.md) · [12 배포](docs/12_서비스배포및운영보고서.md) · [16 복합 장애](docs/16_복합장애시나리오_자동확장비교.md) |
| 검증 기록 · 규칙 | [06 실행검증및연결도](docs/06_실행검증및연결도.md) · [07 공통개발규약](docs/07_공통개발규약.md) |
| 확장 계획 | [13 확장계획서](docs/13_스마트팩토리확장계획서.md) · [14 운영시나리오](docs/14_스마트팩토리운영시나리오.md) |

## 팀

| 팀원 | 주요 담당 | 직접 구현 및 주요 성과 |
| --- | --- | --- |
| **강동연** (`ariuck`) | 팀장 · 모니터링 · Edge 연동 | Prometheus·Grafana 운영 알림 규칙 및 표준 로그 체계 정립, 실물 Jetson 첫 배포·연동, 다흥카메라 실시간 화면(`edge/live_view.py`)·원클릭 실행(`start_camera.py`), 운영 검증 스크립트 |
| **지혜성** (`Hyesung`) | AI 모델 · 백엔드 · 모니터링 · Jetson GPU | DB 11개 테이블 확장 · REST API 26개 · Data Mart 집계 구현, Docker Compose 와 Prometheus·Grafana 첫 구성, 부하 실험 A~D, 대시보드 읽기 캐시, PR 자동 테스트(`ci.yml`), 라벨 정제와 모델 개선(`kimchi_v7`~`v11`), Jetson GPU(TensorRT) 추론 전환(`trt_session.py`), 다흥 카메라 실물 10장 검사, Celery Beat 대시보드 자동 반영 |
| **김석범** (`tjrqja021206-a11y`) | AWS EC2 · CI/CD · 백엔드 운영 · AI 실험 | AWS EC2 운영 배포(`deploy/ec2/compose.ec2.yaml`, `deploy/ec2/service.sh`), GitHub Actions CI/CD 자동 빌드·추론 검사·배포 파이프라인, 사용자 관리 화면(`users.html`), 인수인계 DB 집계 최적화, `v6` 이물 합성 실험(`exp200~202`) |
| **손상우** (`sonsw4010-cmyk`) | 초기 웹·AI 서빙 · AI 실험(`v6~v8`) · K8s/Edge 검증 | 초기 DB/화면/규약 설계, Django 화면 6종(`SCR-01~05, 08`)·FastAPI `ai-server` 초기 구현 및 연동 테스트(53 tests), PostgreSQL 커넥션 풀 최적화(`CONN_MAX_AGE=60`), `08·09` AI 설계·실험 보고서 작성, `v6` 소형 갈변 보호·`box=10` 파인튜닝(`exp160~169`) 및 Model Soup(`soup2_v6_cp3`)으로 Val 104장 mAP50-95 단일 0.7875 · WBF 0.8036 달성, K8s 장애복구·HPA 검증 및 Raspberry Pi·Jetson 연동 |
| **김동훈** (`ccbb1296`) | 모니터링 · K8s 복합장애 · AI 실험 | 모니터링 시나리오(`S1~S5`) 재현 측정, Kubernetes 복합 장애 및 HPA 끔/켬 비교 검증(`16_복합장애시나리오`), `v6` 갈변 개선 실험(`exp061, 075~078, 120`), 쿼리 최적화 |
| **이후영** (`Hu250506`) | 백엔드 개선 · AI P2 검증 · 문서 체계 | 검사 이력 페이지네이션·인수인계 동시 수정 버그 해결, `v6` P2 아키텍처 실험(`exp069~071, 140`), CI/CD 초안 및 최종 산출물 문서 구조 정리 |
