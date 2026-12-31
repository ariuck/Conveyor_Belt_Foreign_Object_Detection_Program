# 배포 파일 (`deploy/`)

같은 코드를 두 가지 버전으로 설치한다. **폴더 이름이 곧 버전이다.** 두 버전의 차이와 고르는 기준은 [README](../README.md) "두 가지 버전"에 있다.

```text
deploy/
├── ec2/       서버 버전 (EC2) 에서만 쓰는 파일
├── jetson/    공장 버전 (Jetson) 에서만 쓰는 파일
├── common/    두 버전이 함께 쓰는 스크립트
└── service.sh 이미 설치한 EC2 를 위한 연결 파일. ec2/service.sh 를 대신 실행한다 (지우지 않는다)
```

### `ec2/` — 서버 버전

| 파일 | 하는 일 | 실행하는 곳 |
| :--- | :--- | :--- |
| [`service.sh`](ec2/service.sh) | 전체 서비스 설치 · 교체 · 백업 · 자동 종료 | EC2 |
| [`compose.ec2.yaml`](ec2/compose.ec2.yaml) | 운영용 컨테이너 설정. 모니터링은 공장 버전의 [`compose.override.yaml`](../compose.override.yaml) 을 불러 쓴다 | `service.sh` 가 사용 |
| [`caddy/`](ec2/caddy/Caddyfile) | 밖에서 들어오는 입구 (HTTPS · 화면 파일) | `service.sh` 가 사용 |
| [`Dockerfile.ai`](ec2/Dockerfile.ai) | EC2 용 AI 이미지 (PyTorch CPU) | EC2 · GitHub |
| [`ec2.env`](ec2/ec2.env) | AI 서버만 EC2 에 올릴 때의 설정 | `common/` 스크립트가 사용 |

### `jetson/` — 공장 버전

| 파일 | 하는 일 | 실행하는 곳 |
| :--- | :--- | :--- |
| [`Dockerfile.jetson`](jetson/Dockerfile.jetson) | Jetson 용 AI 이미지 (ONNX · TensorRT) | GitHub · 내 PC |
| [`jetson.env`](jetson/jetson.env) | Jetson 배포 설정 (포트 · 메모리 · GPU 사용) | `common/` 스크립트가 사용 |
| [`export_onnx.py`](jetson/export_onnx.py) | 모델을 ONNX 로 변환 | 이미지를 만들 때 |
| [`make_engine.sh`](jetson/make_engine.sh) · [`cut_onnx.py`](jetson/cut_onnx.py) | Jetson GPU 용 모델 파일 만들기 | 내 PC |
| [`compose.edge.yaml`](jetson/compose.edge.yaml) | Jetson 이 없을 때 PC 에서 같은 모델로 시험 | 내 PC |

Jetson 에서만 쓰는 추론 코드는 [`ai-server/jetson/`](../ai-server/jetson/onnx_detector.py) 에 있다.

### `common/` — 두 버전 공용

| 파일 | 하는 일 | 실행하는 곳 |
| :--- | :--- | :--- |
| [`send_light.sh`](common/send_light.sh) · [`run_light.sh`](common/run_light.sh) | Raspberry Pi 신호등 보내기 · 켜기. EC2 에 연결할 때는 `SERVER=https://주소` 를 앞에 적는다 | 내 PC |
| [`watch.sh`](common/watch.sh) · [`send.sh`](common/send.sh) · [`build.sh`](common/build.sh) | AI 이미지를 장비로 보내기. 뒤에 `jetson` 이나 `ec2` 를 적는다 | 내 PC |
| [`update.sh`](common/update.sh) | 받은 이미지로 교체하고, 추론에 실패하면 되돌리기. `send.sh` 가 실행한다 | Jetson · EC2 |

카메라와 신호등 프로그램은 [`edge/`](../edge) 에 있고 두 버전이 같은 것을 쓴다. 장비 주소와 계정은 저장소에 올리지 않고 PC 의 `~/.config/kimchi/target` 에만 적는다.

- 서버 버전 설치: [docs/12 2-5](../docs/12_서비스배포및운영보고서.md), 카메라 연결은 [docs/11 2-5](../docs/11_EdgeAI및장비연동보고서.md)
- 공장 버전 설치: [docs/11](../docs/11_EdgeAI및장비연동보고서.md) (Jetson 2-4 · 카메라 2-5 · 신호등 3-2), 이미지 전송은 [docs/12 2-6](../docs/12_서비스배포및운영보고서.md)
