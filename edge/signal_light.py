"""Raspberry Pi 에서 실행하는 웹 신호등 — 장치의 가장 최근 검사 결과를 녹색 · 황색 · 적색으로 보여 준다.

1초마다 Django 에 최근 검사를 묻고(I-08), 브라우저에는 신호등과 컨베이어 화면을 제공한다.
검사 기록은 읽기만 한다. 실제 LED · 릴레이(GPIO)는 쓰지 않으며, 벨트는 화면에서만 멈춘다(line_rules.py).

실행 (Raspberry Pi, 추가 설치 없음)
  python3 signal_light.py --device LINE1-CAM01 --user 계정이름
  비밀번호는 실행하면 물어본다 (환경변수 KIMCHI_PASSWORD 가 있으면 그 값을 쓴다).
  서버 버전(EC2)에 연결할 때는 --server 에 https:// 주소를 적는다.
  화면은 http://127.0.0.1:8080 이다. PC 에서 보는 방법은 docs/11 3장에 있다.
"""

import argparse
import json
import sys
import threading
import time
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlencode

from django_api import Server, ServerError, read_password
from line_rules import Line
from signal_rules import classify

PAGE = Path(__file__).with_name("signal_light.html")
POLL_SECONDS = 1
SERVER_TIMEOUT = 3
LOGIN_RETRY_SECONDS = 10    # 로그인은 1분에 10번까지만 받아 주므로 천천히 다시 시도한다
SLOW_JOB_SECONDS = 60       # 검사 화면이 결과를 기다리는 시간과 같다
MAX_BODY = 1000             # 버튼 요청은 몇십 글자면 충분하다
FINISHED = ("SUCCESS", "FAILED")
SEEN = 50                   # 서버가 한 번에 주는 검사(10건)보다 넉넉하면 된다
STALE_SECONDS = 15          # 조회가 이만큼 멈추면 이전 불을 믿지 않는다


class SignalLight:
    """지금 켜야 할 불. 조회하는 쪽이 바꾸고 화면이 읽는다."""

    def __init__(self):
        self.state = {}
        self.updated = 0.0
        self.connected = False
        self.old_id = None        # 연결하기 전에 이미 끝난 검사. 새 결과로 보이지 않게 건너뛴다
        self.current_id = None
        self.seen = []            # 결과를 이미 본 검사
        self.results = []         # 벨트 규칙에 아직 넘기지 않은 앞선 검사의 결과
        self.started = 0.0
        self.show("START", "Django 연결 중")

    def show(self, status, detail, job=None):
        job = job or {}
        state = {"status": status, "detail": detail, "job_id": job.get("job_id"), "device_id": job.get("device_id"),
                 "created_at": job.get("created_at")}
        if state != self.state:
            print(time.strftime("%H:%M:%S"), status, state["job_id"] or "-", detail, flush=True)
        self.state, self.updated = state, time.monotonic()

    def catch_up(self, job):
        """지난 조회 뒤에 끝난 앞선 검사를 오래된 것부터 보여 준다. 최근 1건만 보면 1초 안에 지나간 불량을 놓친다."""
        for old in reversed(job.get("before", [])):        # 예전 서버는 before 를 보내지 않는다
            if old["status"] in FINISHED and old["job_id"] not in self.seen:
                self.seen.append(old["job_id"])
                if self.connected:                         # 연결하기 전에 끝난 검사는 새 결과가 아니다
                    self.show(*classify(old), {"device_id": job["device_id"], **old})
                    self.results.append(self.state)
        if job["status"] in FINISHED and job["job_id"] not in self.seen:
            self.seen.append(job["job_id"])
        del self.seen[:-SEEN]

    def take_results(self):
        results, self.results = self.results, []
        return results

    def on_job(self, job):
        if job:
            self.catch_up(job)
        job_id = job["job_id"] if job else None
        if not self.connected:
            self.connected = True
            finished = job and job["status"] in FINISHED
            self.old_id = job_id if finished and job_id != self.current_id else None
        if job is None or job_id == self.old_id:
            self.show("WAITING", "새 검사 기다리는 중")
            return
        if job_id != self.current_id:
            self.current_id, self.started = job_id, time.monotonic()
        status, detail = classify(job)
        if status == "RUNNING" and time.monotonic() - self.started > SLOW_JOB_SECONDS:
            status, detail = "ERROR", f"{SLOW_JOB_SECONDS}초 넘게 검사가 끝나지 않음"
        self.show(status, detail, job)

    def on_error(self, detail):
        """조회하지 못하면 이전 불을 끈다. 지난 결과가 지금 결과로 보이면 안 된다."""
        self.connected = False
        self.show("ERROR", detail)

    def read(self):
        if time.monotonic() - self.updated > STALE_SECONDS:
            return {"status": "ERROR", "detail": "조회 멈춤, 신호등 프로그램 다시 실행 필요"}
        return self.state


def watch(server, light, line, device):
    path = "jobs/latest/?" + urlencode({"device_id": device})
    while True:
        wait = POLL_SECONDS
        try:
            light.on_job(server.call(path))
        except ServerError as exc:
            light.on_error(f"서버 오류: {exc}")
            if exc.status in (401, 403, 429):
                wait = LOGIN_RETRY_SECONDS
        except (OSError, HTTPException) as exc:
            print(f"연결 오류: {exc}", flush=True)
            light.on_error("Django 연결 실패, 네트워크(SSH · 인터넷)와 서버 확인 필요")
        except (ValueError, KeyError, TypeError) as exc:
            light.on_error(f"응답 형식 오류: {type(exc).__name__}")
        for result in light.take_results():
            line.update(result)
        line.update(light.read())      # 화면을 아무도 보지 않아도 불량이 나오면 멈춘다
        time.sleep(wait)


class Screen(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.answer(PAGE.read_bytes(), "text/html")
        elif self.path == "/api/status":
            signal = self.server.light.read()
            self.server.line.update(signal)      # 조회가 멈춘 것은 여기서만 알 수 있다
            self.answer_json({**signal, "line": self.server.line.read()})
        else:
            self.send_error(404)

    def do_POST(self):
        """화면 버튼. JSON 만 받는다 — 다른 웹사이트가 몰래 보내는 요청은 브라우저가 막는다."""
        if self.path != "/api/line" or self.headers.get_content_type() != "application/json":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            action = json.loads(self.rfile.read(size))["action"] if 0 < size <= MAX_BODY else None
        except (ValueError, KeyError, TypeError):
            action = None
        self.answer_json({"refused": self.server.line.act(action), "line": self.server.line.read()})

    def answer_json(self, data):
        self.answer(json.dumps(data, ensure_ascii=False).encode(), "application/json")

    def answer(self, body, mime):
        self.send_response(200)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass   # 화면이 1초마다 조회하므로 남기지 않는다


def main():
    parser = argparse.ArgumentParser(description="최근 검사 결과를 신호등으로 보여 준다")
    parser.add_argument("--server", default="http://127.0.0.1:18000", help="Django 주소 (기본: SSH 로 연결한 PC, EC2 는 https://주소)")
    parser.add_argument("--device", required=True, help="장치 이름 (예: LINE1-CAM01)")
    parser.add_argument("--user", required=True, help="신호등용 계정")
    parser.add_argument("--port", type=int, default=8080, help="신호등 화면 포트")
    args = parser.parse_args()

    server = Server(args.server, args.user, read_password(), timeout=SERVER_TIMEOUT)
    try:
        server.login()
    except (ServerError, OSError) as exc:
        print(f"시작 실패: {exc}")
        return 1
    # 이 장비 안에서만 열린다. 다른 컴퓨터는 SSH 로 연결해서 본다
    with ThreadingHTTPServer(("127.0.0.1", args.port), Screen) as web:
        web.light, web.line = SignalLight(), Line()
        threading.Thread(target=watch, args=(server, web.light, web.line, args.device), daemon=True).start()
        print(f"신호등 화면: http://127.0.0.1:{args.port} (끝내려면 Ctrl+C)", flush=True)
        try:
            web.serve_forever()
        except KeyboardInterrupt:
            print("신호등 종료")
    return 0


if __name__ == "__main__":
    sys.exit(main())
