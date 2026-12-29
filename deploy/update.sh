#!/usr/bin/env bash
# [EC2] 새 이미지를 등록하고 AI 컨테이너를 교체한다.
# 추론 테스트에 실패하면 이전 컨테이너로 되돌린다.
# send.sh 가 EC2 로 복사해서 실행하므로 내 PC 에서 직접 실행하지 않는다.
# 사용법: update.sh <TAG>         교체
#         update.sh <TAG> check   서버 메모리와 디스크만 확인 (아무것도 바꾸지 않음)

# 명령어 실행 중 오류가 발생하면 중단
set -euo pipefail

IMAGE=kimchi-ai-cpu
APP=kimchi-ai
BACKUP=kimchi-previous
# 같은 EC2 의 다른 컨테이너가 8001 을 쓸 수 있어 8002 를 쓴다. 외부에는 열지 않는다.
PORT=8002
# 실제 추론 때 최대 약 1.35GB 를 쓴다. 넘치면 서버 전체가 멈추지 않고 이 컨테이너만 꺼지게 한다.
MEMORY_LIMIT=1600m
MIN_MEMORY_MB=1800
# 새 이미지 약 1.8GB + 압축 파일 약 0.6GB
MIN_DISK_MB=3500

fail() {
  echo "[update] 중단: $1" >&2
  exit 1
}

# 전달받은 이미지 태그와 형식 확인
TAG="${1:?배포할 TAG를 입력하세요}"
[[ "$TAG" =~ ^[0-9a-f]{40}-[0-9]+-[0-9]+$ ]] || fail "TAG 형식이 올바르지 않습니다: $TAG"

# 서버가 이 이미지를 실행할 수 있는 크기인지 확인
MEMORY_MB=$(awk '/^MemTotal/ {print int($2 / 1024)}' /proc/meminfo)
FREE_MB=$(df --output=avail -m / | tail -n 1 | tr -d ' ')
[ "$MEMORY_MB" -ge "$MIN_MEMORY_MB" ] || fail "메모리 부족: ${MEMORY_MB}MB (메모리 2GB 인 t3.small 이상이 필요합니다)"
[ "$FREE_MB" -ge "$MIN_DISK_MB" ] || fail "디스크 여유 공간 부족: ${FREE_MB}MB (${MIN_DISK_MB}MB 이상 필요합니다)"
if [ "${2:-}" = check ]; then
  echo "[update] 서버 확인 통과: 메모리 ${MEMORY_MB}MB, 디스크 여유 ${FREE_MB}MB"
  exit 0
fi

# EC2 배포 폴더로 이동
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
sudo -n docker load -i image.tar.gz
sudo -n docker image inspect "$IMAGE:$TAG" >/dev/null
rm -f image.tar.gz

# 현재 실행 중인 컨테이너 확인 (첫 배포라면 없음)
OLD_ID=$(sudo -n docker ps -aq --no-trunc --filter "name=^/${APP}$")

# 현재 컨테이너를 백업 이름으로 바꾸고 중지. 더 오래된 백업은 정리한다.
if [ -n "$OLD_ID" ]; then
  if sudo -n docker inspect "$BACKUP" >/dev/null 2>&1; then
    sudo -n docker rm "$BACKUP"
  fi
  sudo -n docker rename "$OLD_ID" "$BACKUP"
fi

# 기존 컨테이너 중지, 신규 컨테이너 실행, 추론 테스트
if { [ -z "$OLD_ID" ] || sudo -n docker stop "$OLD_ID"; } &&
  sudo -n docker run -d \
    --name "$APP" \
    --restart unless-stopped \
    --memory "$MEMORY_LIMIT" \
    --memory-swap "$MEMORY_LIMIT" \
    --env-file ai.env \
    --log-opt max-size=5m \
    --log-opt max-file=2 \
    -p "127.0.0.1:$PORT:8001" \
    "$IMAGE:$TAG" &&
  python3 probe.py "$PORT"; then
  # 성공한 배포 버전 기록
  echo "$TAG" >"$HOME/kimchi/current"
  echo "[update] 배포 성공: $TAG"
else
  echo "[update] 배포 실패" >&2
  # 신규 배포 실패 시 AI 서버 로그 확인 후 실패한 컨테이너 제거
  sudo -n docker logs --tail 30 "$APP" || true
  sudo -n docker rm -f "$APP" || true
  # 기존 컨테이너 복구
  if [ -n "$OLD_ID" ]; then
    sudo -n docker rename "$OLD_ID" "$APP"
    sudo -n docker start "$OLD_ID"
    echo "[update] 이전 컨테이너를 다시 실행했습니다." >&2
  fi
  # send.sh 와 watch.sh 에 배포 실패 전달
  exit 1
fi

# 어떤 컨테이너도 쓰지 않는 옛 김치 이미지만 정리 (현재 버전과 바로 이전 버전은 남는다)
USED=$(sudo -n docker ps -aq | xargs -r sudo -n docker inspect -f '{{.Config.Image}}')
sudo -n docker images "$IMAGE" --format '{{.Repository}}:{{.Tag}}' | while read -r old; do
  grep -qxF "$old" <<<"$USED" || sudo -n docker rmi "$old" || true
done
