#!/usr/bin/env bash
# [EC2 · Jetson] 새 이미지를 등록하고 AI 컨테이너를 교체한다.
# 추론 테스트에 실패하면 이전 컨테이너로 되돌린다.
# send.sh 가 장비로 복사해서 실행하므로 내 PC 에서 직접 실행하지 않는다.
# 장비마다 다른 값(이미지 이름 · 포트 · 메모리)은 같이 복사된 device.env 에서 읽는다.
# 사용법: update.sh <TAG>         교체
#         update.sh <TAG> check   서버 메모리와 디스크만 확인 (아무것도 바꾸지 않음)

# 명령어 실행 중 오류가 발생하면 중단
set -euo pipefail

APP=kimchi-ai
BACKUP=kimchi-previous

fail() {
  echo "[update] 중단: $1" >&2
  exit 1
}

# Jetson GPU 로 추론할 때 필요한 실행 옵션. 장비에 설치된 TensorRT · CUDA 를 읽기 전용으로 연결한다.
GPU_OPTIONS=()
set_gpu_options() {
  local python=/usr/lib/python3.10/dist-packages/tensorrt cuda=/usr/local/cuda/targets/aarch64-linux/lib libs=/usr/lib/aarch64-linux-gnu name
  GPU_OPTIONS=(--runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all
    -e AI_ENGINE_PATH=/app/models/best.engine -e PYTHONPATH=/opt/gpu/python -e LD_LIBRARY_PATH=/opt/gpu/lib:/opt/gpu/cuda
    -v "$python:/opt/gpu/python/tensorrt:ro" -v "$cuda:/opt/gpu/cuda:ro")
  for name in libnvinfer.so.10 libnvinfer_plugin.so.10 libnvonnxparser.so.10; do
    GPU_OPTIONS+=(-v "$(readlink -f "$libs/$name"):/opt/gpu/lib/$name:ro")
  done
  for name in "$python" "$cuda" "$libs/libnvinfer.so.10" "$libs/libnvinfer_plugin.so.10" "$libs/libnvonnxparser.so.10"; do
    [ -e "$name" ] || fail "TensorRT 파일이 없습니다: $name (deploy/jetson/jetson.env 의 USE_GPU 를 0 으로 바꾸면 CPU 로 실행합니다)"
  done
}

# 전달받은 이미지 태그와 형식 확인
TAG="${1:?배포할 TAG를 입력하세요}"
[[ "$TAG" =~ ^[0-9a-f]{40}-[0-9]+-[0-9]+$ ]] || fail "TAG 형식이 올바르지 않습니다: $TAG"

# shellcheck source=/dev/null
source "$(dirname "$0")/device.env"
[ "${USE_GPU:-0}" = 1 ] && set_gpu_options

# docker 그룹에 들어 있으면 그대로, 아니면 비밀번호 없는 sudo 로 실행한다
if docker info >/dev/null 2>&1; then
  dk() { docker "$@"; }
elif sudo -n docker info >/dev/null 2>&1; then
  dk() { sudo -n docker "$@"; }
else
  fail "Docker 를 비밀번호 없이 쓸 수 없습니다. 이 장비에서 'sudo usermod -aG docker \$USER' 를 한 번 실행하고 다시 시도하세요."
fi

# AI 서버에는 로그인이 없다. 밖으로 여는 장비는 공유기 안의 사설 주소로 접속된 경우에만 배포한다.
if [ "$LISTEN" != 127.0.0.1 ]; then
  HERE=$(awk '{print $3}' <<<"${SSH_CONNECTION:-}")
  python3 -c 'import ipaddress, sys; sys.exit(not ipaddress.ip_address(sys.argv[1]).is_private)' "$HERE" 2>/dev/null ||
    fail "사설 네트워크 주소로 접속한 장비가 아닙니다: ${HERE:-알 수 없음}"
fi

# 서버가 이 이미지를 실행할 수 있는 크기인지 확인
MEMORY_MB=$(awk '/^MemTotal/ {print int($2 / 1024)}' /proc/meminfo)
FREE_MB=$(df --output=avail -m / | tail -n 1 | tr -d ' ')
[ "$MEMORY_MB" -ge "$MIN_MEMORY_MB" ] || fail "메모리 부족: ${MEMORY_MB}MB (${MIN_MEMORY_MB}MB 이상 필요합니다. EC2 는 t3.small 이상)"
[ "$FREE_MB" -ge "$MIN_DISK_MB" ] || fail "디스크 여유 공간 부족: ${FREE_MB}MB (${MIN_DISK_MB}MB 이상 필요합니다)"
if [ "${2:-}" = check ]; then
  echo "[update] 서버 확인 통과: 메모리 ${MEMORY_MB}MB, 디스크 여유 ${FREE_MB}MB"
  exit 0
fi

# 배포 폴더로 이동
cd "$HOME/kimchi"

# 동시에 여러 배포가 실행되지 않도록 잠금 설정
exec 9>update.lock
flock -n 9 || fail "다른 배포가 진행 중입니다."

# 배포 버전 폴더로 이동하여 필수 파일 확인
cd "$TAG"
for name in image.tar.gz ai.env probe.py tag.txt; do
  test -s "$name" || fail "파일이 없습니다: $name"
done
test "$(cat tag.txt)" = "$TAG" || fail "tag.txt와 배포할 TAG가 다릅니다"

# 새로운 Docker 이미지 등록 및 확인. 등록이 끝난 압축 파일은 지운다.
dk load -i image.tar.gz || {
  rm -f image.tar.gz
  fail "이미지를 등록하지 못했습니다. 디스크 여유 공간을 확인하세요."
}
dk image inspect "$IMAGE:$TAG" >/dev/null
rm -f image.tar.gz

# 현재 실행 중인 컨테이너 확인 (첫 배포라면 없음)
OLD_ID=$(dk ps -aq --no-trunc --filter "name=^/${APP}$")

# 현재 컨테이너를 백업 이름으로 바꾸고 중지. 더 오래된 백업은 정리한다.
if [ -n "$OLD_ID" ]; then
  if dk inspect "$BACKUP" >/dev/null 2>&1; then
    dk rm "$BACKUP"
  fi
  dk rename "$OLD_ID" "$BACKUP"
fi

# 기존 컨테이너 중지, 신규 컨테이너 실행, 추론 테스트
if { [ -z "$OLD_ID" ] || dk stop "$OLD_ID"; } &&
  dk run -d \
    --name "$APP" \
    --restart unless-stopped \
    --memory "$MEMORY_LIMIT" \
    --memory-swap "$MEMORY_LIMIT" \
    --env-file ai.env \
    --log-opt max-size=5m \
    --log-opt max-file=2 \
    -p "$LISTEN:$PORT:8001" \
    "${GPU_OPTIONS[@]}" \
    "$IMAGE:$TAG" &&
  python3 probe.py "$PORT"; then
  # 성공한 배포 버전 기록
  echo "$TAG" >"$HOME/kimchi/current"
  echo "[update] 배포 성공: $TAG"
  echo "[update] 실행 중인 이미지: $(dk image inspect -f '{{.Architecture}} {{.Id}}' "$IMAGE:$TAG")"
else
  echo "[update] 배포 실패" >&2
  # 신규 배포 실패 시 AI 서버 로그 확인 후 실패한 컨테이너 제거
  dk logs --tail 30 "$APP" || true
  dk rm -f "$APP" || true
  # 기존 컨테이너 복구
  if [ -n "$OLD_ID" ]; then
    dk rename "$OLD_ID" "$APP"
    dk start "$OLD_ID"
    echo "[update] 이전 컨테이너를 다시 실행했습니다." >&2
  fi
  # 실패한 이미지가 쌓여 디스크가 차지 않게 지운다 (이전 컨테이너가 쓰는 이미지면 지워지지 않는다)
  dk rmi "$IMAGE:$TAG" || true
  # send.sh 와 watch.sh 에 배포 실패 전달
  exit 1
fi

# 어떤 컨테이너도 쓰지 않는 옛 김치 이미지만 정리 (현재 버전과 바로 이전 버전은 남는다)
mapfile -t CONTAINERS < <(dk ps -aq)
USED=$(dk inspect -f '{{.Config.Image}}' "${CONTAINERS[@]}")
dk images "$IMAGE" --format '{{.Repository}}:{{.Tag}}' | while read -r old; do
  grep -qxF "$old" <<<"$USED" || dk rmi "$old" || true
done
