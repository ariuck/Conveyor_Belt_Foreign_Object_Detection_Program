"""카메라 PC(Windows)에서 사이트 · 자동 검사 · 실시간 화면을 한 번에 켠다. 설명은 docs/11 2-5 에 있다.

설정은 옆의 .env 에서 읽는다 (camera.env.example 을 복사해 만든다). 비밀번호가 들어 있어 Git 에 올리지 않는다.
이 PC 의 Docker Desktop · WSL 에서 서비스를 돌릴 때만 COMPOSE_DIR 을 적는다. 비우면 사이트는 켜지 않고 확인만 한다.
"""

import os
import shlex
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

import live_view
import win_camera

SETTINGS = Path(__file__).with_name(".env")
SCREEN = f"http://127.0.0.1:{live_view.PORT}"
DOCKER = r"C:\Program Files\Docker\Docker\Docker Desktop.exe"
SITE_WAIT = 240
STUCK_SECONDS = 25      # 컨테이너를 켜고 이만큼 지나도 응답이 없으면 Django 를 다시 켠다


def say(text):
    print(text, flush=True)


def read_settings(path=SETTINGS):
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    pairs = [line.split("=", 1) for line in lines if "=" in line and not line.startswith("#")]
    settings = {name.strip(): value.strip() for name, value in pairs}
    missing = [name for name in ("KIMCHI_USER", "KIMCHI_PASSWORD", "DEVICE") if not settings.get(name)]
    if missing:
        raise ValueError(f"{path.name} 에 {', '.join(missing)} 값 없음")
    return settings


def server_url(settings):
    return (settings.get("SERVER") or "http://127.0.0.1:8000").rstrip("/")


def camera_args(settings):
    args = ["--server", server_url(settings), "--device", settings["DEVICE"], "--user", settings["KIMCHI_USER"],
            "--auto", settings.get("AUTO_SECONDS") or "5", "--live"]
    if settings.get("ROI"):
        args += ["--roi", *settings["ROI"].split()]
    if settings.get("EXPOSURE"):
        args += ["--exposure", settings["EXPOSURE"]]
    return args


def load_sdk_settings():
    """SDK 를 설치하기 전에 열린 창에서도 되게 카메라 SDK 환경변수를 Windows 에서 직접 읽는다."""
    import winreg

    path = r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
        for i in range(winreg.QueryInfoKey(key)[1]):
            name, value, _ = winreg.EnumValue(key, i)
            if "GALAXY" in name.upper() or "GENICAM" in name.upper():
                os.environ.setdefault(name, value)
            elif name.upper() == "PATH":
                os.environ["PATH"] += ";" + winreg.ExpandEnvironmentStrings(value)


def alive(url):
    try:
        with urllib.request.urlopen(url, timeout=3) as res:
            return res.status == 200
    except OSError:
        return False


def docker_ready():
    return subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True).returncode == 0


def compose_script(folder, command):
    # ~ 는 WSL 의 홈 폴더로 풀려야 하므로 따옴표 밖에 둔다
    home, rest = ("~/", folder[2:]) if folder.startswith("~/") else ("", folder)
    return f"cd {home}{shlex.quote(rest)} && docker compose {command}"


def compose(folder, command):
    script = compose_script(folder, command)
    return subprocess.run(["wsl", "-e", "bash", "-lc", script], capture_output=True).returncode == 0


def start_site(url, folder):
    """멈춘 컨테이너까지 켠다. PC 를 켠 직후에는 DB 같은 일부가 저절로 켜지지 않을 때가 있다."""
    if not folder:
        return alive(url)
    if not docker_ready():
        say("      꺼져 있어서 켜는 중 (1~3분 걸림)")
        subprocess.Popen([DOCKER])
    begin, up_at = time.monotonic(), None
    while time.monotonic() - begin < SITE_WAIT:
        if up_at is None:
            if docker_ready() and compose(folder, "up -d --no-build"):      # 이미 켜진 것은 그대로 두고 꺼진 것만 켠다
                up_at = time.monotonic()
        elif alive(url):
            return True
        elif time.monotonic() - up_at > STUCK_SECONDS:     # DB 보다 먼저 켜진 Django 는 오류 난 채 멈춰 있어 다시 켜야 한다
            compose(folder, "restart django")
            up_at = time.monotonic()
        time.sleep(1)
    return False


def main():
    if alive(SCREEN):
        say("이미 켜져 있습니다. 화면만 엽니다")
        webbrowser.open(SCREEN)
        return 0
    try:
        settings = read_settings()
    except (OSError, ValueError) as exc:
        say(f"설정을 읽지 못함: {exc}\ncamera.env.example 을 .env 로 복사해 값을 적어 주세요")
        return 1
    load_sdk_settings()
    os.environ["KIMCHI_PASSWORD"] = settings["KIMCHI_PASSWORD"]
    say("[1/2] 사이트 확인")
    if not start_site(server_url(settings) + "/login/", settings.get("COMPOSE_DIR")):
        say("      사이트가 켜지지 않음. Docker Desktop 창과 .env 의 SERVER · COMPOSE_DIR 확인 필요")
        return 1
    say("      켜져 있음")
    say("[2/2] 화면 열기. 보는 동안 이 창을 닫지 마세요 (최소화는 괜찮음, 끝내려면 Ctrl+C)\n")
    sys.argv = ["win_camera.py", *camera_args(settings)]
    return win_camera.main()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("종료")
