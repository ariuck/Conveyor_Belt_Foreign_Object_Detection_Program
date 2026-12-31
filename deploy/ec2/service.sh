#!/usr/bin/env bash
# [EC2] 전체 서비스(화면 · DB · Worker · AI)를 운영용으로 설치하고 관리한다. 저장소를 받은 폴더에서 실행한다.
# 사용법: bash deploy/ec2/service.sh <명령>
#   setup         처음 한 번. Docker 설치 → 비밀번호 생성 → 자동 꺼짐 · 백업 예약 → 실행
#   admin         관리자 계정 만들기 (아이디와 비밀번호를 직접 입력)
#   update [버전]  GitHub 검사를 통과한 새 버전으로 교체 (기본 main). 실패하면 이전 버전으로 되돌린다
#   start         지금 폴더의 버전으로 다시 만들어 실행
#   status        컨테이너 · 메모리 · 디스크 · 꺼질 시각 확인
#   keep [시간]    서버가 꺼질 시각을 지금부터 다시 잰다 (기본 4시간)
#   backup        DB 백업 (최근 7개 보관)
#   restore-test  방금 만든 백업을 임시 DB 에 되살려 원래 DB 와 비교

set -euo pipefail
cd "$(dirname "$0")/../.."

HOURS=4                          # 켜진 뒤 이만큼 지나면 EC2 를 끈다. 켜 둔 채 잊어 크레딧을 다 쓰는 일을 막는다
KEEP_BACKUPS=7
BACKUPS="$HOME/kimchi-backups"
CHECK_DB=kimchi_restore_check
# 저장소에는 모델 파일이 약 5GB 있어 실행에 필요한 폴더만 받는다
FOLDERS=(ai-server ai/detection/models/final ci deploy drf monitoring)

fail() {
  echo "[service] 중단: $1" >&2
  exit 1
}

say() { echo "[service] $1"; }

# 처음 설치한 직후에는 docker 그룹이 아직 적용되지 않아 sudo 로 실행한다
dk() {
  if docker info >/dev/null 2>&1; then docker "$@"; else sudo docker "$@"; fi
}

compose() {
  dk compose --env-file .env --env-file .release -f compose.yaml -f deploy/ec2/compose.ec2.yaml "$@"
}

# .env 의 값 하나를 읽는다. 없으면 두 번째 값을 쓴다
setting() {
  local value
  value=$(sed -n "s/^$1=//p" .env | tail -n 1)
  echo "${value:-$2}"
}

make_env() {
  [ ! -e .env ] || {
    # 모니터링이 생기기 전에 설치한 서버에는 Grafana 비밀번호가 없다
    grep -q '^GRAFANA_ADMIN_PASSWORD=' .env ||
      python3 -c 'import secrets; print("\nGRAFANA_ADMIN_PASSWORD=" + secrets.token_urlsafe(32))' >>.env
    return 0
  }
  say "비밀번호와 키를 새로 만들어 .env 에 저장합니다 (화면에 표시하지 않습니다)"
  (
    umask 077
    python3 - >.env <<'PY'
import secrets
for name in ("POSTGRES_ADMIN_PASSWORD", "POSTGRES_PASSWORD", "GRAFANA_ADMIN_PASSWORD"):
    print(f"{name}={secrets.token_urlsafe(32)}")
for name in ("DJANGO_SECRET_KEY", "JWT_SIGNING_KEY"):
    print(f"{name}={secrets.token_urlsafe(64)}")
print("CELERY_CONCURRENCY=2")
print("# 인터넷에 공개할 때만 두 줄의 # 을 지운다 (docs/12 2-5)")
print("# SITE_DOMAIN=내도메인")
print("# WEB_BIND=0.0.0.0")
PY
  )
}

# 화면이 입구(Caddy)를 거쳐 제대로 나오는지 본다
check_web() {
  local domain url code path want
  domain=$(setting SITE_DOMAIN "")
  url="http://127.0.0.1:$(setting HTTP_PORT 80)"
  local options=(-s -o /dev/null -w '%{http_code}' --max-time 10 --retry 12 --retry-delay 5 --retry-connrefused)
  if [ -n "$domain" ]; then
    url="https://$domain:$(setting HTTPS_PORT 443)"
    # 서버 안에서 자기 도메인으로 접속한다. 인증서를 받는 동안은 다시 시도한다
    options+=(--retry-all-errors --connect-to "::127.0.0.1:")
  fi
  while read -r path want; do
    code=$(curl "${options[@]}" "$url$path") || true
    [ "$code" = "$want" ] || {
      echo "[service] $path 응답이 $code 입니다 (기대 $want)" >&2
      return 1
    }
  done <<'EOF'
/login/ 200
/static/kimchi/css/common.css 200
/metrics 404
EOF
  say "화면 확인 통과: $url"
}

# 이미지를 만들고 실행한 뒤 추론과 화면까지 확인한다
start() {
  local sha
  make_env
  # 새 버전에 필요한 폴더가 늘었을 수 있다 (일부 폴더만 받은 서버에서만)
  [ "$(git config core.sparseCheckout)" != true ] || git sparse-checkout add "${FOLDERS[@]}"
  sha=$(git rev-parse HEAD)
  echo "RELEASE=$sha" >.release
  compose build &&
    compose up -d --wait --wait-timeout 300 --remove-orphans &&
    compose restart proxy && # Caddyfile 만 바뀌면 컨테이너가 그대로라 다시 읽게 한다
    python3 ci/probe.py "$(setting AI_HOST_PORT 8001)" &&
    check_web &&
    say "실행 중인 버전: $sha"
}

# GitHub 의 자동 검사가 모두 끝나고 통과한 버전만 배포한다
check_ci() {
  local repo
  repo=$(git remote get-url origin | sed -E 's#^.*github\.com[:/]##; s#\.git$##')
  curl -fsSL "https://api.github.com/repos/$repo/commits/$1/check-runs?per_page=100" | python3 -c '
import json, sys
runs = json.load(sys.stdin)["check_runs"]
bad = [r["name"] for r in runs if r["conclusion"] not in ("success", "skipped", "neutral")]
if bad or not runs:
    sys.exit("통과하지 않았거나 아직 끝나지 않은 검사: " + (", ".join(bad) or "검사 기록 없음"))
print(f"[service] GitHub 검사 {len(runs)}개 통과 확인")'
}

# 지금 버전과 바로 이전 버전의 이미지만 남긴다
clean_images() {
  local image
  while read -r image; do
    dk rmi "$image" >/dev/null || true
  done < <(dk images --format '{{.Repository}}:{{.Tag}}' | grep -E '^kimchi-(backend|ai-cpu):[0-9a-f]{40}$' | grep -vE ":($1|$2)\$")
}

update() {
  local new old
  test -s .env || fail "먼저 setup 을 실행하세요."
  git diff --quiet HEAD || fail "이 폴더에 직접 고친 파일이 있습니다. git status 로 확인하세요."
  git fetch --quiet --depth 1 origin "${1:-main}"
  new=$(git rev-parse FETCH_HEAD)
  old=$(git rev-parse HEAD)
  [ "$new" != "$old" ] || {
    say "이미 최신 버전입니다: $new"
    return 0
  }
  check_ci "$new" || fail "검사를 통과한 버전만 배포합니다."
  backup
  say "교체: ${old:0:7} -> ${new:0:7}"
  git checkout --quiet --detach "$new"
  # 필요한 폴더와 설정은 버전마다 다르므로 그 버전의 스크립트로 켠다 (deploy/service.sh 는 어느 버전에나 있다)
  if bash deploy/service.sh start; then
    clean_images "$new" "$old"
    return 0
  fi
  compose logs --tail 30 django ai-server >&2 || true
  say "배포 실패. 이전 버전으로 되돌립니다."
  git checkout --quiet --detach "$old"
  bash deploy/service.sh start || fail "이전 버전도 켜지지 않았습니다. bash deploy/ec2/service.sh status 로 확인하세요."
  fail "새 버전에 문제가 있어 이전 버전(${old:0:7})으로 돌아왔습니다."
}

# 컨테이너 안의 관리자 계정으로 실행한다 (비밀번호가 명령줄에 남지 않는다)
db() { compose exec -T postgres sh -c "$1"; }

backup() {
  local file
  mkdir -p "$BACKUPS"
  chmod 700 "$BACKUPS"
  file="$BACKUPS/kimchi_$(date +%Y%m%d-%H%M%S).dump"
  # 도중에 끊긴 파일이 백업으로 남지 않게 다 받은 뒤 이름을 바꾼다
  db 'pg_dump -Fc -U "$POSTGRES_USER" "$POSTGRES_DB"' >"$file.part" || {
    rm -f "$file.part"
    fail "백업하지 못했습니다. DB 가 켜져 있는지 확인하세요."
  }
  mv "$file.part" "$file"
  find "$BACKUPS" -name 'kimchi_*.dump' | sort -r | tail -n +$((KEEP_BACKUPS + 1)) | xargs -r rm -f
  say "백업 완료: $file ($(du -h "$file" | cut -f1))"
}

# 테이블마다 몇 건인지 센다
count_rows() {
  compose exec -T postgres sh -c "psql -v ON_ERROR_STOP=1 -At -U \"\$POSTGRES_USER\" -d $1" <<'EOF'
SELECT table_name, (xpath('/row/n/text()', query_to_xml(format('SELECT count(*) AS n FROM %I.%I', table_schema, table_name), false, true, '')))[1]
FROM information_schema.tables WHERE table_schema = 'public' ORDER BY 1;
EOF
}

restore_test() {
  local file before after
  backup
  file=$(find "$BACKUPS" -name 'kimchi_*.dump' | sort | tail -n 1)
  db "dropdb --if-exists -U \"\$POSTGRES_USER\" $CHECK_DB && createdb -U \"\$POSTGRES_USER\" $CHECK_DB"
  db "pg_restore --exit-on-error -U \"\$POSTGRES_USER\" -d $CHECK_DB" <"$file"
  before=$(count_rows "$(setting POSTGRES_DB kimchi_db)")
  after=$(count_rows "$CHECK_DB")
  db "dropdb -U \"\$POSTGRES_USER\" $CHECK_DB"
  [ -n "$before" ] && [ "$before" = "$after" ] || fail "되살린 DB 의 건수가 다릅니다. 검사가 없을 때 다시 해 보세요."
  say "복원 확인 통과: 테이블 $(wc -l <<<"$after")개의 건수가 모두 같습니다"
}

admin() { compose exec django python manage.py createsuperuser; }

keep() {
  local hours="${1:-$HOURS}"
  [[ "$hours" =~ ^[1-9][0-9]?$ ]] || fail "시간은 1 ~ 99 의 숫자로 적으세요: $hours"
  sudo shutdown -c 2>/dev/null || true
  sudo shutdown -h "+$((hours * 60))" 2>/dev/null || fail "꺼질 시각을 정하지 못했습니다"
  say "$(date -d "+$hours hours" '+%m월 %d일 %H:%M') 에 서버가 꺼집니다"
}

# 서버가 켜질 때마다 꺼질 시각을 정하고, 10분 뒤와 그 뒤 하루마다 백업한다
install_timers() {
  sudo tee /etc/systemd/system/kimchi-autostop.service >/dev/null <<EOF
[Unit]
Description=Kimchi: stop this server after $HOURS hours

[Service]
Type=oneshot
ExecStart=/usr/sbin/shutdown -h +$((HOURS * 60))

[Install]
WantedBy=multi-user.target
EOF
  sudo tee /etc/systemd/system/kimchi-backup.service >/dev/null <<EOF
[Unit]
Description=Kimchi: database backup

[Service]
Type=oneshot
User=$USER
ExecStart=/usr/bin/bash $PWD/deploy/service.sh backup
EOF
  sudo tee /etc/systemd/system/kimchi-backup.timer >/dev/null <<EOF
[Unit]
Description=Kimchi: database backup after boot and daily

[Timer]
OnBootSec=10min
OnUnitActiveSec=1d

[Install]
WantedBy=timers.target
EOF
  sudo systemctl daemon-reload
  sudo systemctl enable --quiet kimchi-autostop.service kimchi-backup.timer
}

setup() {
  local memory free
  memory=$(awk '/^MemTotal/ {print int($2 / 1024)}' /proc/meminfo)
  free=$(df --output=avail -BG / | tail -n 1 | tr -dc 0-9)
  [ "$memory" -ge 3500 ] || fail "메모리 부족: ${memory}MB (4GB 이상이 필요합니다. 예: c7i-flex.large)"
  [ "$free" -ge 15 ] || fail "디스크 여유 공간 부족: ${free}GB (15GB 이상 필요합니다. EC2 를 만들 때 30GB 로 정하세요)"
  git sparse-checkout set "${FOLDERS[@]}"
  if [ -z "$(swapon --show)" ]; then
    say "이미지를 만드는 동안 메모리가 모자라지 않게 디스크 2GB 를 예비로 둡니다"
    sudo fallocate -l 2G /swapfile
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile >/dev/null
    sudo swapon /swapfile
    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
  fi
  if ! command -v docker >/dev/null; then
    say "Docker 를 설치합니다"
    sudo apt-get update -q
    sudo apt-get install -y -q docker.io docker-compose-v2 docker-buildx
    sudo usermod -aG docker "$USER"
  fi
  install_timers
  keep
  start
  sudo systemctl start kimchi-backup.timer # DB 가 켜진 뒤에 백업을 시작한다
  say "설치 완료. 이어서 관리자 계정을 만드세요: bash deploy/ec2/service.sh admin"
}

status() {
  compose ps --format 'table {{.Service}}\t{{.Status}}'
  free -h | head -n 2
  df -h / | tail -n 1
  say "버전: $(cat .release)"
  if [ -r /run/systemd/shutdown/scheduled ]; then
    say "꺼질 시각: $(date -d "@$(($(sed -n 's/^USEC=//p' /run/systemd/shutdown/scheduled) / 1000000))" '+%m월 %d일 %H:%M')"
  else
    say "자동으로 꺼지지 않습니다. bash deploy/ec2/service.sh keep 으로 정하세요"
  fi
}

# 함수로 묶어 두면 update 가 이 파일을 새 버전으로 바꿔도 읽어 둔 내용으로 끝까지 실행된다
main() {
  [ ! -e .env ] || make_env # 새로 생긴 설정이 빠져 있으면 어떤 명령도 되지 않으므로 먼저 채운다
  case "${1:-}" in
    setup | admin | start | status | backup) "$1" ;;
    restore-test) restore_test ;;
    update | keep) "$@" ;;
    *) sed -n '2,12s/^# \{0,1\}//p' "$0" ;;
  esac
}

main "$@"
exit
