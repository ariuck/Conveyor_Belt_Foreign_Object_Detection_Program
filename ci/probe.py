#!/usr/bin/env python3
"""AI 서버가 실제로 추론하는지 확인한다. CI 와 EC2 에서 같은 파일을 쓴다.

    python3 ci/probe.py 28001      # 내 PC · CI
    python3 probe.py 8001          # EC2 안

1. GET  /health   모델이 준비될 때까지 기다린다.
2. POST /predict  코드로 그린 그림을 보내 추론 결과를 받는다.

모두 통과하면 종료 코드 0, 하나라도 실패하면 1 로 끝난다.
EC2 에 따로 설치할 것이 없도록 Python 기본 기능만 쓴다.
회사 사진은 공개 저장소에 올릴 수 없어 그림으로 검사한다. 이물을 맞히는지는 보지 않는다.
"""
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

READY_SECONDS = 300      # 모델이 준비될 때까지 기다리는 최대 시간
PREDICT_SECONDS = 120    # 추론 한 번을 기다리는 최대 시간
SIZE = 640               # 검사용 그림의 가로 · 세로


class ProbeError(Exception):
    """검사 실패. 이유를 글로 담는다."""


def make_png():
    """회색 바탕에 초록 사각형을 그린 PNG 를 만든다."""
    background, box = bytes((140, 140, 140)), bytes((90, 180, 60))
    plain = background * SIZE
    boxed = background * 100 + box * 200 + background * (SIZE - 300)
    # PNG 는 줄마다 맨 앞에 0(필터 없음)을 붙인다
    pixels = b"".join(b"\x00" + (boxed if 100 <= y < 300 else plain) for y in range(SIZE))

    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")


def call(request, timeout):
    """요청을 보내고 (상태 코드, JSON) 을 돌려준다. 400 · 500 대 응답도 그대로 돌려준다."""
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            status, body = resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        status, body = exc.code, exc.read()
    try:
        return status, json.loads(body)
    except ValueError as exc:
        raise ProbeError(f"HTTP {status}, 응답이 JSON 이 아닙니다: {body[:200]!r}") from exc


def wait_until_ready(base):
    """서버가 응답할 때까지 기다린다.

    AI 서버는 모델을 다 읽은 뒤에야 응답을 시작한다. 그래서 연결이 안 되면 더 기다리고,
    응답이 왔는데 준비가 안 됐다면(503) 모델을 읽지 못한 것이므로 바로 실패로 끝낸다.
    """
    deadline = time.monotonic() + READY_SECONDS
    while True:
        try:
            status, body = call(f"{base}/health", timeout=5)
            break
        except OSError as exc:      # 아직 켜지는 중 (연결 거부 · 시간 초과)
            if time.monotonic() >= deadline:
                raise ProbeError(f"{READY_SECONDS}초 안에 서버가 응답하지 않았습니다: {exc}") from exc
            time.sleep(2)
    if status != 200 or body.get("model_ready") is not True:
        raise ProbeError(f"모델을 읽지 못했습니다: HTTP {status} {body}")
    return body


def predict(base):
    """/predict 에 그림을 보내고 필수 항목이 모두 왔는지 확인한다."""
    boundary = "kimchi-probe"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="probe.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
    ).encode() + make_png() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        f"{base}/predict", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    status, result = call(request, timeout=PREDICT_SECONDS)
    if status != 200:
        raise ProbeError(f"HTTP {status} {result}")

    details = result.get("details") or {}
    if not isinstance(result.get("detections"), list):
        raise ProbeError(f"detections 가 없습니다: {result}")
    if (details.get("image_width"), details.get("image_height")) != (SIZE, SIZE):
        raise ProbeError(f"보낸 그림과 크기가 다릅니다: {details}")
    if not details.get("inference_ms", 0) > 0:
        raise ProbeError(f"추론 시간이 없습니다: {details}")
    return result


def main():
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        print("사용법: python3 probe.py 포트번호   (예: python3 ci/probe.py 28001)")
        return 1
    base = f"http://127.0.0.1:{sys.argv[1]}"
    try:
        print(f"[1/2] GET {base}/health (최대 {READY_SECONDS}초 대기)", flush=True)
        health = wait_until_ready(base)
        print(f"[통과] 모델 {health.get('model_key')} {health.get('model_version')}, 입력 크기 {health.get('imgsz')}")

        print(f"[2/2] POST {base}/predict", flush=True)
        result = predict(base)
        print(f"[통과] 추론 {result['details']['inference_ms']} ms, 검출 {len(result['detections'])}건")
    except (ProbeError, OSError) as exc:
        print(f"[실패] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
