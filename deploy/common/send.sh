#!/usr/bin/env bash
# [내 PC] 내려받은 배포 파일을 장비로 보내고 update.sh 를 실행한다.
# 사용법: bash deploy/common/send.sh <TAG> [ec2|jetson]   (장비를 적지 않으면 ec2)
# 준비물: ~/.config/kimchi/target, ~/kimchi-releases/<장비>/<TAG>/
#   target 파일에는 쓰는 장비의 값만 적는다.
#     EC2     KEY=키파일경로   EC2_IP=주소
#     Jetson  JETSON_HOST=계정@주소   (ssh-copy-id 로 키를 등록해 둔다)

# 명령어 실행 중 오류가 발생하면 중단
set -euo pipefail

fail() {
  echo "[send] 중단: $1" >&2
  exit 1
}

# 프로젝트 최상위 폴더로 이동
cd "$(dirname "$0")/../.."

# GitHub CI 에서 생성한 이미지 태그 전달받기 (커밋SHA-실행ID-시도번호)
TAG="${1:?배포할 TAG를 입력하세요}"
[[ "$TAG" =~ ^[0-9a-f]{40}-[0-9]+-[0-9]+$ ]] || fail "TAG 형식이 올바르지 않습니다: $TAG"

DEVICE="${2:-ec2}"
[[ "$DEVICE" == ec2 || "$DEVICE" == jetson ]] || fail "장비는 ec2 또는 jetson 입니다: $DEVICE"

# 접속 정보 불러오기 (서버 주소와 키 위치는 공개 저장소에 올리지 않고 내 PC 에만 둔다)
TARGET="$HOME/.config/kimchi/target"
test -s "$TARGET" || fail "접속 정보 파일이 없습니다: $TARGET"
# shellcheck source=/dev/null
source "$TARGET"
# SSH 접속 옵션: 등록된 장비만 접속하고, 비밀번호 입력을 기다리지 않는다.
SSH_OPTIONS=(-o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=10)
if [ "$DEVICE" = ec2 ]; then
  : "${KEY:?target 파일에 KEY가 없습니다}" "${EC2_IP:?target 파일에 EC2_IP가 없습니다}"
  HOST="ubuntu@$EC2_IP"
  SSH_OPTIONS+=(-i "$KEY")
else
  HOST="${JETSON_HOST:?target 파일에 JETSON_HOST가 없습니다}"
fi

# 다운로드한 Artifact 의 파일과 버전 확인
D="$HOME/kimchi-releases/$DEVICE/$TAG"
for name in image.tar.gz ai.env tag.txt; do
  test -s "$D/$name" || fail "파일이 없습니다: $D/$name"
done
test "$(cat "$D/tag.txt")" = "$TAG" || fail "tag.txt와 배포할 TAG가 다릅니다"

# 이미지를 보내기 전에 장비의 메모리와 디스크가 충분한지 먼저 확인
echo "[send] $DEVICE 확인과 폴더 준비: ~/kimchi/$TAG"
ssh "${SSH_OPTIONS[@]}" "$HOST" "mkdir -p ~/kimchi/$TAG"
scp "${SSH_OPTIONS[@]}" deploy/common/update.sh "$HOST:kimchi/$TAG/"
scp "${SSH_OPTIONS[@]}" "deploy/$DEVICE/$DEVICE.env" "$HOST:kimchi/$TAG/device.env"
ssh "${SSH_OPTIONS[@]}" "$HOST" "bash ~/kimchi/$TAG/update.sh $TAG check"

# Docker 이미지, 환경설정, 테스트 스크립트 전송
echo "[send] 배포 파일 전송"
scp "${SSH_OPTIONS[@]}" \
  "$D/image.tar.gz" \
  "$D/ai.env" \
  "$D/tag.txt" \
  ci/probe.py \
  "$HOST:kimchi/$TAG/"

# 장비에 접속하여 update.sh 실행
echo "[send] $DEVICE 에서 update.sh 실행"
ssh "${SSH_OPTIONS[@]}" "$HOST" "bash ~/kimchi/$TAG/update.sh $TAG"
