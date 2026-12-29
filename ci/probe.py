"""AI 서버 단독 실행 검사: 서버 상태(/health)와 실제 이물 검출(/predict)을 확인한다.

사용법: python3 ci/probe.py 포트번호 [최대 대기 초]
예시:   python3 ci/probe.py 28001

성공하면 종료 코드 0, 실패하면 1을 반환한다.
회사 사진은 공개 저장소에 올릴 수 없어 회색 원을 그린 그림으로 검사한다.
Python 표준 라이브러리만 사용하므로 EC2 에 따로 설치할 것이 없다.
"""

import http.client
import json
import struct
import sys
import time
import urllib.request
import zlib

# 밝은 배경에 회색 원 1개. exp050 이 돌(plastic_stone_metal)로 찾는다. 모델을 바꾸면 다시 확인한다.
WIDTH, HEIGHT = 1600, 900
CENTER_X, CENTER_Y, RADIUS = 800, 450, 60
BACKGROUND, STONE = bytes((215, 200, 150)), bytes((90, 90, 90))
EXPECTED_CLASS = "plastic_stone_metal"
MIN_CONFIDENCE = 0.5
# 검출 상자의 중심이 그린 원에서 이만큼(사진 크기 대비 비율)까지 벗어나도 통과
MAX_CENTER_ERROR = 0.05

# 서버가 모델을 읽고 예열할 때까지 기다린다.
DEFAULT_WAIT_SECONDS = 180

# 서버에 연결하지 못했거나 응답이 올바르지 않을 때 발생하는 오류들
REQUEST_ERRORS = (OSError, http.client.HTTPException, ValueError, KeyError, TypeError)


class ProbeError(Exception):
    """검사를 통과하지 못했을 때 사용하는 오류."""


def make_test_png():
    """회색 원을 그린 PNG 그림을 만든다."""
    rows = bytearray()
    for y in range(HEIGHT):
        half = int(max(0, RADIUS**2 - (y - CENTER_Y) ** 2) ** 0.5)
        left = BACKGROUND * (CENTER_X - half)
        right = BACKGROUND * (WIDTH - CENTER_X - half)
        rows += b"\x00" + left + STONE * (2 * half) + right

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b"")


def request_json(url, data=None, headers=None, timeout=5):
    """data 가 없으면 GET, 있으면 POST 로 요청하고 JSON 응답을 돌려준다. 4xx · 5xx 는 OSError 로 알려 준다."""
    request = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def check_health(base, wait_seconds):
    """서버가 준비될 때까지 /health 를 반복 호출하고, 사용 중인 모델 버전을 돌려준다."""
    print(f"[1/2] GET /health 준비 대기 (최대 {wait_seconds}초)")
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            body = request_json(f"{base}/health")
            if body["model_ready"] is True and body["model_version"]:
                print(f"[통과] /health model={body['model_key']} {body['model_version']}, imgsz={body['imgsz']}")
                return body["model_version"]
            reason = f"응답={body}"
        except REQUEST_ERRORS as error:
            reason = str(error)
        if time.monotonic() >= deadline:
            raise ProbeError(f"/health 가 준비되지 않음. 마지막 상태: {reason}")
        time.sleep(1)


def check_predict(base, version):
    """그림 1장을 실제로 추론하고, 그린 자리에서 이물을 찾았는지 검사한다."""
    print("[2/2] POST /predict (회색 원 그림)")
    boundary = "kimchi-probe-boundary"
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="probe.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
    )
    data = head.encode() + make_test_png() + f"\r\n--{boundary}--\r\n".encode()
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}", "X-Job-ID": "deploy-probe"}
    try:
        body = request_json(f"{base}/predict", data, headers, timeout=60)
        details = body["details"]
        size = (details["image_width"], details["image_height"])
        inference_ms = float(details["inference_ms"])
        found = [d for d in body["detections"] if d["class_name"] == EXPECTED_CLASS and is_on_target(d["bbox"])]
        best = max((float(d["confidence"]) for d in found), default=0.0)
    except REQUEST_ERRORS as error:
        raise ProbeError(f"/predict 요청 실패: {type(error).__name__}: {error}") from error

    if body.get("model_version") != version:
        raise ProbeError(f"/health 의 모델({version})과 추론 모델이 다름: {body.get('model_version')}")
    if size != (WIDTH, HEIGHT):
        raise ProbeError(f"사진 크기가 다름: {size}")
    if best < MIN_CONFIDENCE:
        raise ProbeError(f"그린 자리에서 {EXPECTED_CLASS} 를 찾지 못함: {body['detections']}")
    print(f"[통과] /predict class={EXPECTED_CLASS}, confidence={best:.4f}, 추론 시간 {inference_ms:.0f} ms")


def is_on_target(bbox):
    """검출 상자의 중심이 그린 원의 자리에 있는지 확인한다. bbox 는 0~1 비율 [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    error_x = abs((x1 + x2) / 2 - CENTER_X / WIDTH)
    error_y = abs((y1 + y2) / 2 - CENTER_Y / HEIGHT)
    return max(error_x, error_y) <= MAX_CENTER_ERROR


def main(args):
    # GitHub Actions 로그에도 출력이 실행 순서대로 바로 나타나게 한다.
    sys.stdout.reconfigure(line_buffering=True)
    if len(args) not in (1, 2) or not all(arg.isdecimal() for arg in args):
        print("사용법: python3 ci/probe.py 포트번호 [최대 대기 초]", file=sys.stderr)
        return 1
    base = f"http://127.0.0.1:{int(args[0])}"
    wait_seconds = int(args[1]) if len(args) == 2 else DEFAULT_WAIT_SECONDS
    try:
        version = check_health(base, wait_seconds)
        check_predict(base, version)
    except ProbeError as error:
        print(f"[실패] {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
