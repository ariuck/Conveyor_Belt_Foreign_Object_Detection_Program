#!/usr/bin/env bash
# [내 PC] GitHub 을 거치지 않고 지금 폴더의 코드로 배포 파일을 만든다. main 에 합치기 전에 장비에서 시험할 때 쓴다.
# 사용법: bash deploy/common/build.sh [ec2|jetson]   (끝나면 이어서 실행할 배포 명령을 알려 준다)

set -euo pipefail
cd "$(dirname "$0")/../.."

DEVICE="${1:-jetson}"
# 장비의 CPU 종류
case "$DEVICE" in
  ec2) PLATFORM=linux/amd64 ;;
  jetson) PLATFORM=linux/arm64 ;;
  *)
    echo "장비는 ec2 또는 jetson 입니다: $DEVICE" >&2
    exit 1
    ;;
esac
# shellcheck source=/dev/null
source "deploy/$DEVICE/$DEVICE.env"

# GitHub 에서 만든 버전과 같은 형식. 가운데 값은 만든 시각이다.
TAG="$(git rev-parse HEAD)-$(date +%Y%m%d%H%M%S)-1"
D="$HOME/kimchi-releases/$DEVICE/$TAG"

docker build --platform "$PLATFORM" -f "$DOCKERFILE" -t "$IMAGE:$TAG" .
mkdir -p "$D"
docker save "$IMAGE:$TAG" | gzip >"$D/image.tar.gz"
cp ci/ai.env.example "$D/ai.env"
echo "$TAG" >"$D/tag.txt"
docker rmi "$IMAGE:$TAG" >/dev/null

echo "만든 파일: $D ($(du -h "$D/image.tar.gz" | cut -f1))"
echo "배포하려면: bash deploy/common/send.sh $TAG $DEVICE"
