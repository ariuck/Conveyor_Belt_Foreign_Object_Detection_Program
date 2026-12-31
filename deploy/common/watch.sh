#!/usr/bin/env bash
# [내 PC] AI 이미지 CI 를 30초마다 확인하고, 새 CI 가 성공하면 장비에 자동 배포한다.
# 사용법: bash deploy/common/watch.sh [ec2|jetson]   (장비를 적지 않으면 ec2, 종료하려면 Ctrl+C)
# 두 장비에 모두 배포하려면 터미널 2개에서 하나씩 실행한다.

# 오류 발생 시 실행 중단
set -euo pipefail

# 프로젝트 최상위 폴더 이동
cd "$(dirname "$0")/../.."

# 배포할 장비의 이미지 이름 읽기
DEVICE="${1:-ec2}"
[[ "$DEVICE" == ec2 || "$DEVICE" == jetson ]] || {
  echo "장비는 ec2 또는 jetson 입니다: $DEVICE" >&2
  exit 1
}
# shellcheck source=/dev/null
source "deploy/$DEVICE/$DEVICE.env"

# 현재 GitHub 저장소 정보 가져오기
REPO=$(gh repo view --json nameWithOwner -q .nameWithOwner)

# 가장 최근 main 브랜치의 CI 실행 정보를 조회하는 함수
latest_ci() {
  gh api "repos/$REPO/actions/workflows/ai-ci.yml/runs?branch=main&event=push&per_page=1" \
    --jq '.workflow_runs[0] // empty | [.id, .run_attempt, .head_sha, .status, (.conclusion // "-")] | @tsv'
}

# 시작 시점의 CI 실행을 기록하여 이미 끝난 버전의 중복 배포 방지
RUN=$(latest_ci)
read -r ID ATTEMPT SHA STATUS CONCLUSION <<<"$RUN" || true
SEEN="${ID:-}-${ATTEMPT:-}"
# 시작할 때 아직 실행 중인 CI 가 있으면 그 결과부터 배포 대상으로 본다.
[[ "${STATUS:-}" == "completed" ]] || SEEN=""

echo "================================"
echo "김치 AI 서버 자동 배포 감시 시작 ($DEVICE)"
echo "저장소: $REPO"
echo "다음에 main 에 합쳐지는 AI 변경부터 자동 배포합니다."
echo "종료하려면 Ctrl+C"
echo "================================"

# 30초마다 GitHub Actions 실행 결과 확인
while sleep 30; do
  # 인터넷이 잠깐 끊겨도 감시를 끝내지 않고 다음 차례에 다시 조회
  RUN=$(latest_ci) || {
    echo "GitHub 조회 실패: 30초 뒤 다시 시도합니다."
    continue
  }
  # 아직 한 번도 실행된 적이 없으면 대기
  [[ -n "$RUN" ]] || continue
  read -r ID ATTEMPT SHA STATUS CONCLUSION <<<"$RUN"

  # CI 실행이 끝나지 않았으면 대기
  [[ "$STATUS" == "completed" ]] || continue
  # 이미 확인한 실행이면 건너뛰기
  [[ "$ID-$ATTEMPT" != "$SEEN" ]] || continue
  SEEN="$ID-$ATTEMPT"

  # CI 가 실패하면 배포하지 않음
  if [[ "$CONCLUSION" != "success" ]]; then
    echo "CI 실패($CONCLUSION): 자동 배포 중단"
    continue
  fi
  # main 의 마지막 커밋과 비교하지 않는다. 팀원이 문서만 합쳐도 마지막 커밋이 바뀌어 배포가 빠지기 때문이다.
  # 위에서 항상 가장 최근 CI 만 조회하므로 옛 버전이 배포되지는 않는다.

  # CI 에서 생성한 Docker 이미지 태그와 다운로드 폴더 구성
  TAG="$SHA-$ID-$ATTEMPT"
  D="$HOME/kimchi-releases/$DEVICE/$TAG"
  echo "CI 성공: $TAG"

  # CI 에서 검증한 Docker 이미지 다운로드. 받다가 끊긴 파일이 남아 있으면 다시 받을 수 없으므로 먼저 지운다.
  echo "Artifact 다운로드 시작"
  mkdir -p "$D"
  rm -f "$D/image.tar.gz" "$D/ai.env" "$D/tag.txt"
  gh run download "$ID" --repo "$REPO" --name "$IMAGE-$TAG" --dir "$D" || {
    echo "Artifact 다운로드 실패: 30초 뒤 다시 시도합니다."
    SEEN=""
    continue
  }

  # 배포 스크립트를 실행하여 장비에 자동 배포
  if bash deploy/common/send.sh "$TAG" "$DEVICE"; then
    echo "CD 자동 배포 완료: $TAG"
    # 배포가 끝난 이미지 파일은 PC 에 남겨 두지 않는다
    rm -f "$D/image.tar.gz"
  else
    echo "CD 자동 배포 실패: 위 오류를 확인한 뒤 아래 명령으로 다시 시도하세요."
    echo "bash deploy/common/send.sh $TAG $DEVICE"
  fi
done
