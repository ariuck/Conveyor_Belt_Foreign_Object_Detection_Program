"""신호등 화면 위쪽에 카메라 영상과 방금 검사한 사진을 더한다. win_camera.py --live 가 켠다.

영상은 보여 주기만 하고 저장하지 않는다. 박스는 검사한 사진 위에만 그린다
(추론에 몇 초가 걸려, 움직이는 영상 위에 그리면 배추가 지나간 자리에 박스가 남는다).
"""

import json
import socket
import threading
import time
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path

import signal_light
from django_api import Server
from line_rules import Line

PANEL = Path(__file__).with_name("live_panel.html")
PLACE = b'<main id="panel" data-status="START">'     # 이 줄 바로 아래에 넣는다
FRAME_SECONDS = 0.04    # 장면 사이에 쉬는 시간. 그 틈에 검사 촬영이 끼어든다
STALE_SECONDS = 3       # 영상이 이만큼 멈추면 지난 장면을 지금 모습처럼 보여 주지 않는다
PORT = 8080


def reason_text(event):
    """'IMAGE_BLURRY: 초점 흐림 (blur_score=10.2)' -> '초점 흐림'"""
    reasons = event.get("reasons") or []
    return str(reasons[0]).split(": ", 1)[-1].split(" (")[0] if reasons else ""


class Live:
    """카메라 쪽이 채우고 화면이 읽는다."""

    def __init__(self, camera):
        self.camera = camera
        self.frame, self.frame_at = None, 0.0
        self.photo, self.result = None, None
        self.state = "검사 대기"
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        broken = False
        while not self.stopped.wait(FRAME_SECONDS):
            try:
                self.frame, self.frame_at = self.camera.preview(), time.monotonic()
                if broken:
                    print("영상 다시 연결됨", flush=True)
                broken = False
            except Exception as exc:    # SDK 오류는 종류가 많다. 한두 장 빠지는 것은 넘어가고 계속 끊길 때만 알린다
                if not broken and time.monotonic() - self.frame_at > STALE_SECONDS:
                    broken = True
                    print(f"영상 끊김: {exc}", flush=True)

    def stop(self):
        self.stopped.set()
        self.thread.join(timeout=8)     # 카메라를 닫기 전에 찍던 장면을 끝낸다

    def finished(self, job_id, jpeg, shot_at, event, text):
        """검사가 끝났다. event 가 없으면 검사 실패"""
        decision = event["decision"] if event else "ERROR"
        self.photo = (job_id, jpeg)
        self.result = {
            "id": job_id, "decision": decision, "at": shot_at, "text": text,
            "reason": reason_text(event) if event and decision == "UNKNOWN" else "",
            "detections": [
                {"name": d["class_label_ko"], "confidence": d["confidence"], "ng": d["display_status"] == "NG",
                 "bbox": d["bbox"]}
                for d in (event["detections"] if event else [])
            ],
        }

    def read(self):
        return {"state": self.state, "result": self.result}


def make_screen(base):
    """신호등 화면(signal_light.Screen)에 영상과 사진을 더한다."""
    page = signal_light.PAGE.read_bytes().replace("Raspberry Pi 와 연결 끊김".encode(), "카메라 프로그램과 연결 끊김".encode())
    if page.count(PLACE) != 1:
        raise RuntimeError("signal_light.html 모양이 바뀌어 영상을 넣을 자리를 찾지 못함")
    page = page.replace(PLACE, PLACE + PANEL.read_bytes())

    class LiveScreen(base):
        def do_GET(self):
            live, path = self.server.live, self.path.split("?")[0]
            if path == "/":
                self.answer(page, "text/html")
            elif path == "/frame.jpg":
                fresh = live.frame and time.monotonic() - live.frame_at < STALE_SECONDS
                self.image(live.frame if fresh else None)
            elif path.startswith("/photo/"):
                photo = live.photo
                self.image(photo[1] if photo and path == f"/photo/{photo[0]}" else None)
            elif path == "/api/live":
                self.answer(json.dumps(live.read(), ensure_ascii=False).encode(), "application/json")
            else:
                super().do_GET()

        def image(self, jpeg):
            if jpeg is None:
                self.send_error(503)
            else:
                self.answer(jpeg, "image/jpeg")

        def handle_one_request(self):
            try:
                super().handle_one_request()
            except (ConnectionError, TimeoutError):    # 화면을 새로 고치거나 닫으면 받던 사진이 끊긴다
                self.close_connection = True

    return LiveScreen


class HeldLight(signal_light.SignalLight):
    """자동 검사는 쉬지 않고 이어지므로, 다음 결과가 나올 때까지 앞 결과의 불을 켜 둔다."""

    def show(self, status, detail, job=None):
        if status == "RUNNING" and self.state.get("status") in ("OK", "NG", "UNKNOWN"):
            self.updated = time.monotonic()
            return
        super().show(status, detail, job)


def start_screen(live, server_url, user, password, device, hold):
    """신호등과 실시간 영상을 한 화면으로 켜고 브라우저를 연다. 이 컴퓨터에서만 열린다."""
    with socket.socket() as probe:     # Windows 는 같은 포트를 두 프로그램이 열어도 막지 않으므로 먼저 확인한다
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"{PORT} 포트를 쓰는 화면이 이미 켜져 있음, 그 창에서 Ctrl+C 로 끄고 다시 실행")
    server = Server(server_url, user, password, timeout=signal_light.SERVER_TIMEOUT)
    server.login()
    web = ThreadingHTTPServer(("127.0.0.1", PORT), make_screen(signal_light.Screen))
    web.daemon_threads, web.live = True, live
    web.light, web.line = HeldLight() if hold else signal_light.SignalLight(), Line()
    threading.Thread(target=signal_light.watch, args=(server, web.light, web.line, device), daemon=True).start()
    threading.Thread(target=web.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{PORT}"
    print(f"실시간 화면: {url}", flush=True)
    webbrowser.open(url)
