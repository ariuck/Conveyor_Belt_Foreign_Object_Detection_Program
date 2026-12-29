#!/usr/bin/env bash
# [내 PC] 신호등 프로그램을 시험한 뒤 Raspberry Pi 로 보내고, 도착한 파일이 같은지 확인한다.
# 사용법: bash deploy/send_light.sh
# 준비물: ~/.config/kimchi/target 에 PI_HOST=계정@주소 (비밀번호를 물으면 Raspberry Pi 비밀번호를 입력한다)

set -euo pipefail
cd "$(dirname "$0")/../edge"

TARGET="$HOME/.config/kimchi/target"
test -s "$TARGET" || {
  echo "[light] 중단: 접속 정보 파일이 없습니다: $TARGET" >&2
  exit 1
}
# shellcheck source=/dev/null
source "$TARGET"
: "${PI_HOST:?target 파일에 PI_HOST가 없습니다}"

FILES=(signal_light.py signal_rules.py signal_light.html django_api.py)

echo "[light] 보내기 전 시험"
python3 -B -m unittest

# 임시 폴더로 보내 확인한 뒤 바꾼다. 도중에 끊겨도 쓰던 파일은 그대로 남고, 이전 파일은 kimchi-light-old 에 둔다.
# SSH 접속 한 번으로 끝내 비밀번호를 여러 번 묻지 않는다.
echo "[light] $PI_HOST 로 전송"
SUMS=$(sha256sum "${FILES[@]}")
tar -cf - "${FILES[@]}" | ssh "$PI_HOST" "set -e
  rm -rf ~/kimchi-light-new
  mkdir ~/kimchi-light-new
  cd ~/kimchi-light-new
  tar -xf -
  echo '$SUMS' | sha256sum -c -
  python3 -B -c 'import signal_light'
  cd ~
  rm -rf kimchi-light-old
  if [ -d kimchi-light ]; then mv kimchi-light kimchi-light-old; fi
  mv kimchi-light-new kimchi-light"

echo "[light] 완료. Raspberry Pi 터미널에서 아래 명령으로 실행하세요."
echo "cd ~/kimchi-light && python3 signal_light.py --device LINE1-CAM01 --user 신호등계정"
