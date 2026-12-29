"""카메라 PC(Windows)에서 실행하는 촬영 프로그램 — 검사 화면의 '카메라 촬영 검사' 버튼과 연결된다.

1초마다 Django 에 촬영 요청이 있는지 묻고, 있으면 다흥(Daheng) USB 카메라로 한 장 찍어 JPEG 로 올린다.
검사 · 판정 · 저장은 서버가 한다. 이 프로그램은 추론하지 않는다.

준비 (카메라 PC)
  1. 다흥 Galaxy SDK 를 설치한다. SDK 에 들어 있는 gxipy 폴더를 edge 폴더 안에 둔다.
  2. pip install -r requirements.txt
  3. 카메라용 계정을 만들어 승인하고 담당 장치를 지정한다 (관리 화면).

실행
  python win_camera.py --server http://127.0.0.1:8000 --device LINE1-CAM01 --user 계정이름
  비밀번호는 실행하면 물어본다 (환경변수 KIMCHI_PASSWORD 가 있으면 그 값을 쓴다).

카메라 없이 연습
  python win_camera.py --device LINE1-CAM01 --user 계정이름 --image 사진.jpg
"""

import argparse
import http.client
import io
import json
import sys
import time
from pathlib import Path

from django_api import Server, ServerError, read_password

POLL_SECONDS = 1
RETRY_SECONDS = 3          # 서버에 연결하지 못했을 때 쉬는 시간
UPLOAD_TRIES = 3
SHOT_TIMEOUT_MS = 5000
JPEG_QUALITY = 95


class CameraServer(Server):
    """촬영 API (C-03 요청 가져오기 · C-04 사진 올리기)"""

    def take(self, device):
        """대기 중인 촬영 요청 번호. 없으면 None"""
        capture = self.call("captures/take/", json.dumps({"device_id": device}).encode())
        return capture["capture_id"] if capture else None

    def send_photo(self, capture_id, jpeg):
        boundary = "kimchi-camera-boundary"
        head = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="camera.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        )
        body = head.encode() + jpeg + f"\r\n--{boundary}--\r\n".encode()
        return self.call(f"captures/{capture_id}/photo/", body, f"multipart/form-data; boundary={boundary}")

    def send_error(self, capture_id, reason):
        return self.call(f"captures/{capture_id}/photo/", json.dumps({"error": reason}).encode())


class DahengCamera:
    """다흥 USB 카메라. 소프트웨어 트리거를 써서 요청받은 뒤에 새로 찍은 사진만 가져온다."""

    def __init__(self, exposure_us=None):
        import gxipy as gx   # 다흥 SDK. 연습 모드(--image)에서는 필요 없다

        manager = gx.DeviceManager()
        count, _ = manager.update_device_list()
        if count == 0:
            raise RuntimeError("다흥 카메라를 찾지 못했습니다. USB 연결을 확인하고, Galaxy Viewer 가 켜져 있으면 끄세요.")
        self.camera = manager.open_device_by_index(1)
        self.camera.TriggerMode.set(gx.GxSwitchEntry.ON)
        self.camera.TriggerSource.set(gx.GxTriggerSourceEntry.SOFTWARE)
        if exposure_us:
            self.camera.ExposureTime.set(float(exposure_us))
        self.camera.stream_on()

    def shoot(self):
        from PIL import Image

        self.camera.TriggerSoftware.send_command()
        raw = self.camera.data_stream[0].get_image(timeout=SHOT_TIMEOUT_MS)
        if raw is None or raw.get_status() != 0:    # 0 = 정상 프레임
            raise RuntimeError("카메라가 사진을 보내지 않았거나 사진이 온전하지 않습니다.")
        buffer = io.BytesIO()
        Image.fromarray(raw.convert("RGB").get_numpy_array()).save(buffer, "JPEG", quality=JPEG_QUALITY)
        return buffer.getvalue()

    def close(self):
        self.camera.stream_off()
        self.camera.close_device()


class PracticeCamera:
    """카메라 대신 정해진 사진 파일을 보낸다."""

    def __init__(self, path):
        self.path = Path(path)
        self.shoot()   # 파일이 없으면 시작할 때 바로 알린다

    def shoot(self):
        return self.path.read_bytes()

    def close(self):
        pass


def handle(server, camera, capture_id):
    """요청 하나를 찍어 올린다. 찍지 못하면 이유를 서버에 알려 화면에 보이게 한다."""
    print(f"촬영 요청 {capture_id[:8]}", flush=True)
    try:
        jpeg = camera.shoot()
    except Exception as exc:   # SDK 오류 종류가 많다. 어떤 오류든 화면에 알리고 다음 요청을 기다린다
        print(f"  촬영 실패: {exc}", flush=True)
        server.send_error(capture_id, str(exc) or type(exc).__name__)
        return
    for attempt in range(1, UPLOAD_TRIES + 1):
        try:
            result = server.send_photo(capture_id, jpeg)
            # 다시 보낸 사진이면 처음 보낸 것이 아직 처리 중이라 검사 번호가 없을 수 있다
            job = f"검사 {result['job_id'][:8]}" if result["job_id"] else result["error_message"] or "서버가 처리하고 있습니다"
            print(f"  업로드 완료 {len(jpeg) / 1024:.0f}KB, {job}", flush=True)
            return
        except (OSError, http.client.HTTPException) as exc:   # 같은 사진을 다시 보내도 서버는 검사를 하나만 만든다
            print(f"  업로드 실패 {attempt}/{UPLOAD_TRIES}: {exc}", flush=True)
            time.sleep(1)


def run(server, camera, device):
    print(f"촬영 대기 중: {device} (끝내려면 Ctrl+C)", flush=True)
    while True:
        try:
            capture_id = server.take(device)
            if capture_id:
                handle(server, camera, capture_id)
                continue
        except ServerError as exc:
            print(f"서버 오류: {exc}", flush=True)
            if exc.status in (401, 403, 404):    # 계정 · 담당 장치 · 장치 이름이 잘못됐다. 다시 해도 같다
                return 1
            time.sleep(RETRY_SECONDS)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            print(f"서버에 연결하지 못했습니다. {RETRY_SECONDS}초 뒤 다시 시도합니다: {exc}", flush=True)
            time.sleep(RETRY_SECONDS)
        time.sleep(POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description="검사 화면의 촬영 요청을 받아 사진을 찍어 올린다")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="Django 주소")
    parser.add_argument("--device", required=True, help="장치 이름 (예: LINE1-CAM01)")
    parser.add_argument("--user", required=True, help="카메라용 계정")
    parser.add_argument("--exposure", type=float, help="노출 시간(마이크로초). 비우면 카메라 설정 그대로")
    parser.add_argument("--image", help="카메라 없이 연습할 때 보낼 사진")
    args = parser.parse_args()

    server = CameraServer(args.server, args.user, read_password())
    try:
        server.login()
        camera = PracticeCamera(args.image) if args.image else DahengCamera(args.exposure)
    except ImportError as exc:
        print(f"필요한 프로그램이 없습니다: {exc}. 파일 위쪽 '준비'를 확인하세요.")
        return 1
    except (ServerError, RuntimeError, OSError) as exc:
        print(f"시작하지 못했습니다: {exc}")
        return 1
    try:
        return run(server, camera, args.device)
    except KeyboardInterrupt:
        print("촬영 프로그램을 끝냅니다.")
        return 0
    finally:
        camera.close()


if __name__ == "__main__":
    sys.exit(main())
