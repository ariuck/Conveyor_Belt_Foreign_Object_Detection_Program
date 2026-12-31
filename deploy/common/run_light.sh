#!/usr/bin/env bash
# [내 PC] Raspberry Pi 의 신호등을 켜고 이 PC 와 연결한다. 켜 둔 동안만 동작하며 끝내려면 Ctrl+C.
# 사용법: bash deploy/common/run_light.sh [장치이름]   (장치이름을 적지 않으면 LINE1-CAM01)
#   서버 버전(EC2)의 결과를 보려면 주소를 준다: SERVER=https://주소 bash deploy/common/run_light.sh
#   EC2 의 계정이 다르면 target 에 EC2_LIGHT_USER · EC2_LIGHT_PASSWORD 를 더 적는다.
# 준비물: deploy/common/send_light.sh 로 보낸 프로그램, 실행 중인 김치 프로그램(Compose),
#         ~/.config/kimchi/target 의 PI_HOST · LIGHT_USER · LIGHT_PASSWORD
# Compose 가 아닌 Django 를 쓰면 주소를 직접 준다: DJANGO=127.0.0.1:18000 bash deploy/common/run_light.sh

set -euo pipefail
cd "$(dirname "$0")/../.."

fail() {
  echo "[light] 중단: $1" >&2
  exit 1
}

TARGET="$HOME/.config/kimchi/target"
test -s "$TARGET" || fail "접속 정보 파일이 없습니다: $TARGET"
# shellcheck source=/dev/null
source "$TARGET"
SERVER="${SERVER:-}"
if [ -n "$SERVER" ]; then
  # Pi 가 인터넷으로 직접 접속한다. 비밀번호가 그대로 보이는 http 주소는 받지 않는다
  [[ "$SERVER" =~ ^https://[A-Za-z0-9.-]+(:[0-9]+)?$ ]] || fail "SERVER 는 https:// 로 시작하는 주소만 적습니다: $SERVER"
  LIGHT_USER="${EC2_LIGHT_USER:-${LIGHT_USER:-}}"
  LIGHT_PASSWORD="${EC2_LIGHT_PASSWORD:-${LIGHT_PASSWORD:-}}"
fi
: "${PI_HOST:?target 파일에 PI_HOST가 없습니다}" "${LIGHT_USER:?target 파일에 LIGHT_USER가 없습니다}"
: "${LIGHT_PASSWORD:?target 파일에 LIGHT_PASSWORD가 없습니다}"
DEVICE="${1:-LINE1-CAM01}"
[[ "$DEVICE" =~ ^[A-Za-z0-9_-]+$ ]] || fail "장치 이름이 올바르지 않습니다: $DEVICE"

TUNNEL=()
if [ -z "$SERVER" ]; then
  DJANGO="${DJANGO:-$(docker compose port django 8000 2>/dev/null || true)}"
  [ -n "$DJANGO" ] || fail "김치 프로그램이 꺼져 있습니다. docker compose up -d 로 먼저 켜세요."
  SERVER=http://127.0.0.1:18000
  TUNNEL=(-R "127.0.0.1:18000:$DJANGO")
fi

# 비밀번호는 명령줄이나 화면에 남지 않게 Pi 의 나만 읽는 파일로 넘기고, 프로그램이 켜질 때 읽고 바로 지운다.
printf '%s' "$LIGHT_PASSWORD" |
  ssh -o ConnectTimeout=10 "$PI_HOST" 'umask 077; rm -f ~/.kimchi-light-password; cat > ~/.kimchi-light-password' ||
  fail "Raspberry Pi 에 연결하지 못했습니다. 전원과 네트워크를 확인하세요."

# -R: Pi 가 PC 의 Django 를 본다 (EC2 에 연결할 때는 쓰지 않는다). -L: PC 가 Pi 의 신호등 화면을 본다. -tt: 연결이 끝나면 Pi 의 프로그램도 함께 끝난다.
# 화면 포트는 양쪽 다 18080 이다. Pi 가 출력하는 주소를 PC 에서 그대로 열 수 있다.
ssh -tt -o ConnectTimeout=10 -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  "${TUNNEL[@]}" \
  -L 127.0.0.1:18080:127.0.0.1:18080 \
  "$PI_HOST" \
  "KIMCHI_PASSWORD=\$(cat ~/.kimchi-light-password); rm -f ~/.kimchi-light-password; export KIMCHI_PASSWORD
   cd ~/kimchi-light && exec python3 signal_light.py --server $SERVER --device $DEVICE --user $LIGHT_USER --port 18080" || {
  # 프로그램이 켜지기 전에 끝났으면 비밀번호 파일이 남아 있으므로 지운다
  ssh -o ConnectTimeout=10 "$PI_HOST" 'rm -f ~/.kimchi-light-password' || true
  fail "신호등이 꺼졌습니다. 신호등을 이미 켜 두었거나 연결이 끊겼는지 확인하세요."
}
