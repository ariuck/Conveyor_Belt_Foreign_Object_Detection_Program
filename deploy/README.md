# 배포 파일 (`deploy/`)

같은 코드를 두 가지 버전으로 설치한다. 두 버전의 차이와 고르는 기준은 [README](../README.md) "두 가지 버전"에 있다.

| 버전 | 파일 | 하는 일 | 실행하는 곳 |
| :--- | :--- | :--- | :--- |
| **서버 버전 (EC2)** | [`service.sh`](service.sh) | 전체 서비스 설치 · 교체 · 백업 · 자동 종료 | EC2 |
| | [`caddy/`](caddy/Caddyfile) · [`../compose.ec2.yaml`](../compose.ec2.yaml) | 입구(HTTPS · 화면 파일)와 운영용 컨테이너 설정. `service.sh` 가 쓴다. 모니터링 설정은 공장 버전의 `compose.override.yaml` 을 불러 쓴다 | EC2 |
| **공장 버전 (Jetson)** | [`Dockerfile.jetson`](Dockerfile.jetson) · [`jetson.env`](jetson.env) · [`export_onnx.py`](export_onnx.py) | Jetson 용 AI 이미지와 설정 | GitHub · 내 PC |
| **두 버전 공용** | [`send_light.sh`](send_light.sh) · [`run_light.sh`](run_light.sh) | Raspberry Pi 신호등 보내기 · 켜기. EC2 에 연결할 때는 `SERVER=https://주소` 를 앞에 적는다 | 내 PC |
| **AI 서버만 배포** | [`watch.sh`](watch.sh) · [`send.sh`](send.sh) · [`build.sh`](build.sh) | AI 이미지를 장비로 보내기. 뒤에 `jetson` 을 적으면 공장 버전, `ec2` 를 적으면 EC2 | 내 PC |
| | [`update.sh`](update.sh) | 받은 이미지로 교체하고, 추론에 실패하면 되돌리기. `send.sh` 가 실행한다 | Jetson · EC2 |
| | [`Dockerfile.ai`](Dockerfile.ai) · [`ec2.env`](ec2.env) | AI 서버만 EC2 에 올릴 때의 이미지와 설정. 이미지는 서버 버전도 함께 쓴다 | GitHub · 내 PC |

장비 주소와 계정은 저장소에 올리지 않고 PC 의 `~/.config/kimchi/target` 에만 적는다.

- 서버 버전 설치: [docs/12 2-5](../docs/12_서비스배포및운영보고서.md), 카메라 연결은 [docs/11 2-5](../docs/11_EdgeAI및장비연동보고서.md)
- 공장 버전 설치: [docs/11](../docs/11_EdgeAI및장비연동보고서.md) (Jetson 2-4 · 카메라 2-5 · 신호등 3-2), 이미지 전송은 [docs/12 2-6](../docs/12_서비스배포및운영보고서.md)
