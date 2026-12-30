"""카메라 PC(Windows)에서 실행하는 촬영 프로그램 — 검사 화면의 '카메라 촬영 검사' 버튼과 연결된다.

1초마다 Django 에 촬영 요청이 있는지 묻고, 있으면 다흥(Daheng) USB 카메라로 한 장 찍어 JPEG 로 올린다.
검사 · 판정 · 저장은 서버가 한다. 이 프로그램은 추론하지 않는다.

준비 (카메라 PC)
  1. 다흥 Galaxy SDK 를 설치한다. SDK 에 들어 있는 gxipy 는 설치 폴더에서 자동으로 찾는다.
  2. pip install -r requirements.txt
  3. 카메라용 계정을 만들어 승인하고 담당 장치를 지정한다 (관리 화면).

카메라 확인 (서버 · 계정 없이, Galaxy Viewer 는 끄고 실행)
  python win_camera.py --list                          연결된 카메라 보기
  python win_camera.py --once                          한 장 찍어 photos 폴더에 저장
  python win_camera.py --once --roi 1216 1536 2944 1728   촬영 영역(X Y 너비 높이)을 정해 한 장

실행
  python win_camera.py --server http://127.0.0.1:8000 --device LINE1-CAM01 --user 계정이름
  비밀번호는 실행하면 물어본다 (환경변수 KIMCHI_PASSWORD 가 있으면 그 값을 쓴다).

  --save 를 붙이면 보낸 사진과 촬영 정보를 photos/검사번호 폴더에 남긴다.

카메라 없이 연습
  python win_camera.py --device LINE1-CAM01 --user 계정이름 --image 사진.jpg
"""

import argparse
import hashlib
import http.client
import importlib.util
import io
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from django_api import Server, ServerError, read_password

POLL_SECONDS = 1
RETRY_SECONDS = 3          # 서버에 연결하지 못했을 때 쉬는 시간
UPLOAD_TRIES = 3
SHOT_TIMEOUT_MS = 5000
JPEG_QUALITY = 95
MAX_PIXELS = 20_000_000    # AI 서버가 받는 최대 크기. 카메라 전체 화면(5328×4608)은 이보다 크다
PHOTOS = Path(__file__).with_name("photos")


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


def load_sdk():
    """다흥 SDK 의 gxipy. 옆에 두지 않았으면 설치 폴더에서 찾는다. 연습 모드(--image)에서는 쓰지 않는다."""
    if importlib.util.find_spec("gxipy") is None:
        for key in ("ProgramFiles", "ProgramFiles(x86)"):
            sdk = Path(os.environ.get(key, "")) / "Daheng Imaging"
            found = sorted(sdk.rglob("gxipy/__init__.py")) if sdk.is_dir() else []
            if found:
                sys.path.append(str(found[0].parent.parent))
                break
    try:
        import gxipy
    except KeyError as exc:    # SDK 가 설치하면서 만든 환경 변수를 이 터미널이 아직 모른다
        raise RuntimeError(f"SDK 설정 {exc} 없음, 터미널 새로 열기 필요 (그래도 같으면 컴퓨터 다시 시작)") from exc
    return gxipy


def list_cameras():
    _, cameras = load_sdk().DeviceManager().update_device_list()
    print(f"연결된 카메라 {len(cameras)}대")
    for camera in cameras:
        print(f"  {camera.get('model_name')}  SN {camera.get('sn')}")


class DahengCamera:
    """다흥 USB 카메라. 소프트웨어 트리거를 써서 요청받은 뒤에 새로 찍은 사진만 가져온다."""

    def __init__(self, exposure_us=None, roi=None, max_pixels=None):
        gx = load_sdk()
        # manager 가 사라지면 SDK 가 닫히므로 카메라를 쓰는 동안 들고 있는다
        self.manager = gx.DeviceManager()
        count, found = self.manager.update_device_list()
        if count == 0:
            raise RuntimeError("다흥 카메라 없음, USB 연결 확인 · Galaxy Viewer 종료 필요")
        try:
            self.camera = self.manager.open_device_by_index(1)
        except Exception as exc:
            raise RuntimeError(f"카메라 열기 실패, Galaxy Viewer 종료 필요: {exc}") from exc
        try:
            self.camera.AcquisitionMode.set(gx.GxAcquisitionModeEntry.CONTINUOUS)
            self.camera.TriggerSelector.set(gx.GxTriggerSelectorEntry.FRAME_START)
            self.camera.TriggerMode.set(gx.GxSwitchEntry.ON)
            self.camera.TriggerSource.set(gx.GxTriggerSourceEntry.SOFTWARE)
            if exposure_us:
                self.camera.ExposureTime.set(float(exposure_us))
            if roi:
                self.set_roi(roi)
            width, height = self.camera.Width.get(), self.camera.Height.get()
            if max_pixels and width * height > max_pixels:
                raise RuntimeError(f"촬영 영역 {width}×{height}, 최대 {max_pixels // 10000:,}만 픽셀. --roi 로 배추만 지정 필요")
            self.info = {"model": found[0].get("model_name"), "sn": found[0].get("sn")}
            self.camera.stream_on()
        except Exception as exc:    # SDK 오류는 종류가 많아 한 가지로 바꿔 알린다
            self.camera.close_device()    # 열어 둔 채 끝나면 다음 실행에서 카메라를 열 수 없다
            raise RuntimeError(f"카메라 설정 실패: {exc}") from exc

    def set_roi(self, roi):
        """촬영 영역. 위치를 0 으로 돌린 뒤 크기를 먼저 정해야 센서 밖으로 나가지 않는다."""
        x, y, width, height = roi
        steps = (("OffsetX", 0), ("OffsetY", 0), ("Width", width), ("Height", height), ("OffsetX", x), ("OffsetY", y))
        for name, value in steps:
            feature = getattr(self.camera, name)
            feature.set(value)
            if feature.get() != value:
                raise RuntimeError(f"촬영 영역 {name} {value}, 카메라 값 {feature.get()}")

    def shoot(self):
        from PIL import Image

        self.camera.data_stream[0].flush_queue()    # 이전에 남은 사진을 버린다
        shot_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
        self.camera.TriggerSoftware.send_command()
        raw = self.camera.data_stream[0].get_image(timeout=SHOT_TIMEOUT_MS)
        if raw is None or raw.get_status() != 0:    # 0 = 정상 프레임
            raise RuntimeError("카메라 사진이 없거나 온전하지 않음")
        self.info.update(
            shot_at=shot_at, frame_id=raw.get_frame_id(),
            roi=[getattr(self.camera, name).get() for name in ("OffsetX", "OffsetY", "Width", "Height")],
            exposure_us=self.camera.ExposureTime.get(), gain_db=self.camera.Gain.get(),
        )
        buffer = io.BytesIO()
        Image.fromarray(raw.convert("RGB").get_numpy_array()).save(buffer, "JPEG", quality=JPEG_QUALITY)
        return buffer.getvalue()

    def close(self):
        self.camera.stream_off()
        self.camera.TriggerMode.set(0)    # 0 = 끔. 켜 둔 채 끝나면 Galaxy Viewer 에 화면이 나오지 않는다
        self.camera.close_device()


class PracticeCamera:
    """카메라 대신 정해진 사진 파일을 보낸다."""

    def __init__(self, path):
        self.path = Path(path)
        self.info = {"image": self.path.name}    # 카메라로 찍은 사진과 구별한다
        self.shoot()   # 파일이 없으면 시작할 때 바로 알린다

    def shoot(self):
        return self.path.read_bytes()

    def close(self):
        pass


def save_one(camera):
    """서버 없이 한 장 찍어 이 컴퓨터에 저장한다. 성공하면 0"""
    try:
        jpeg = camera.shoot()
    except Exception as exc:    # handle() 과 같은 이유
        print(f"촬영 실패: {exc}")
        return 1
    PHOTOS.mkdir(exist_ok=True)
    path = PHOTOS / time.strftime("%Y%m%d_%H%M%S.jpg")
    path.write_bytes(jpeg)
    print(f"저장 완료 {len(jpeg) / 1024:.0f}KB: {path}")
    return 0


def keep(jpeg, info, capture_id, job_id):
    """보낸 사진과 촬영 정보를 검사 번호 폴더에 남긴다. SHA-256 으로 서버에 저장된 사진과 같은지 확인할 수 있다."""
    folder = PHOTOS / (job_id or capture_id)
    meta = {"job_id": job_id, "capture_id": capture_id, **info,
            "bytes": len(jpeg), "sha256": hashlib.sha256(jpeg).hexdigest()}
    try:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "sent.jpg").write_bytes(jpeg)
        (folder / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:    # 저장하지 못해도 검사는 이미 접수됐다
        print(f"  사진 보관 실패: {exc}", flush=True)


def handle(server, camera, capture_id, save=False):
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
            job = f"검사 {result['job_id'][:8]}" if result["job_id"] else result["error_message"] or "서버 처리 중"
            print(f"  업로드 완료 {len(jpeg) / 1024:.0f}KB, {job}", flush=True)
            if save:
                keep(jpeg, camera.info, capture_id, result["job_id"])
            return
        except (OSError, http.client.HTTPException) as exc:   # 같은 사진을 다시 보내도 서버는 검사를 하나만 만든다
            print(f"  업로드 실패 {attempt}/{UPLOAD_TRIES}: {exc}", flush=True)
            time.sleep(1)


def run(server, camera, device, save=False):
    print(f"촬영 대기 중: {device} (끝내려면 Ctrl+C)", flush=True)
    while True:
        try:
            capture_id = server.take(device)
            if capture_id:
                handle(server, camera, capture_id, save)
                continue
        except ServerError as exc:
            print(f"서버 오류: {exc}", flush=True)
            if exc.status in (401, 403, 404):    # 계정 · 담당 장치 · 장치 이름이 잘못됐다. 다시 해도 같다
                return 1
            time.sleep(RETRY_SECONDS)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            print(f"서버 연결 실패, {RETRY_SECONDS}초 뒤 다시 시도: {exc}", flush=True)
            time.sleep(RETRY_SECONDS)
        time.sleep(POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description="검사 화면의 촬영 요청을 받아 사진을 찍어 올린다")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="Django 주소")
    parser.add_argument("--device", help="장치 이름 (예: LINE1-CAM01)")
    parser.add_argument("--user", help="카메라용 계정")
    parser.add_argument("--list", action="store_true", help="연결된 카메라만 보고 끝낸다")
    parser.add_argument("--once", action="store_true", help="서버 없이 한 장 찍어 저장하고 끝낸다")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "너비", "높이"),
                        help="촬영 영역. 비우면 카메라 설정 그대로")
    parser.add_argument("--exposure", type=float, help="노출 시간(마이크로초). 비우면 카메라 설정 그대로")
    parser.add_argument("--image", help="카메라 없이 연습할 때 보낼 사진")
    parser.add_argument("--save", action="store_true", help="보낸 사진과 촬영 정보를 photos 폴더에 남긴다")
    args = parser.parse_args()
    if not (args.list or args.once) and not (args.device and args.user):
        parser.error("--device 와 --user 가 필요합니다")
    if args.roi and args.image:
        parser.error("--roi 는 실제 카메라에서만 씁니다")

    try:
        if args.list:
            list_cameras()
            return 0
        if not args.once:
            server = CameraServer(args.server, args.user, read_password())
            server.login()
        camera = PracticeCamera(args.image) if args.image else DahengCamera(
            args.exposure, args.roi, None if args.once else MAX_PIXELS)
    except ImportError as exc:
        print(f"필요한 프로그램 없음: {exc} (파일 위쪽 '준비' 확인)")
        return 1
    except (ServerError, RuntimeError, OSError) as exc:
        print(f"시작 실패: {exc}")
        return 1
    try:
        if args.once:
            return save_one(camera)
        return run(server, camera, args.device, args.save)
    except KeyboardInterrupt:
        print("촬영 프로그램 종료")
        return 0
    finally:
        camera.close()


if __name__ == "__main__":
    sys.exit(main())
