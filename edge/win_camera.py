"""카메라 PC(Windows)에서 실행하는 촬영 프로그램 — 검사 화면의 '카메라 촬영 검사' 버튼과 연결된다.

1초마다 Django 에 촬영 요청이 있는지 묻고, 있으면 다흥(Daheng) USB 카메라로 한 장 찍어 JPEG 로 올린다.
검사 · 판정 · 저장은 서버가 한다. 이 프로그램은 추론하지 않는다.

준비 (카메라 PC)
  1. 다흥 Galaxy SDK 를 설치한다. SDK 에 들어 있는 gxipy 는 설치 폴더에서 자동으로 찾는다.
  2. pip install -r requirements.txt
  3. 카메라용 계정을 만들어 승인하고 담당 라인을 지정한다 (사용자 관리 화면).

카메라 확인 (서버 · 계정 없이, Galaxy Viewer 는 끄고 실행)
  python win_camera.py --list                          연결된 카메라 보기
  python win_camera.py --once                          한 장 찍어 photos 폴더에 저장
  python win_camera.py --once --roi 1216 1536 2944 1728   촬영 영역(X Y 너비 높이)을 정해 한 장

실행
  python win_camera.py --server http://127.0.0.1:8000 --device LINE1-CAM01 --user 계정이름
  비밀번호는 실행하면 물어본다 (환경변수 KIMCHI_PASSWORD 가 있으면 그 값을 쓴다).
  서버 버전(EC2)에 연결할 때는 --server 에 https:// 주소를 적는다.

  --save 를 붙이면 찍은 사진과 촬영 정보를 이 PC 의 photos/검사번호 폴더에 남긴다 (start_camera.py 는 기본으로 남긴다).

자동 검사 · 실시간 화면 (버튼을 누르지 않아도 5초마다 찍어 검사, 끝내려면 Ctrl+C)
  python win_camera.py --server http://127.0.0.1:8000 --device LINE1-CAM01 --user 계정이름 --auto 5 --live
  --live 는 카메라 영상 · 검사한 사진 · 신호등을 한 화면(http://127.0.0.1:8080)에 보여 준다. 카메라는 나중에 꽂아도 된다.
  한 번에 켜려면 start_camera.py 를 쓴다.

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
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import live_view
from django_api import Server, ServerError, read_password

POLL_SECONDS = 1
AUTO_POLL_SECONDS = 0.3    # 자동 검사는 결과를 더 자주 확인해 다음 장을 빨리 찍는다
RETRY_SECONDS = 3          # 서버에 연결하지 못했을 때 쉬는 시간
UPLOAD_TRIES = 3
SHOT_TRIES = 3             # 사진이 온전하지 않을 때 다시 찍는 횟수
SHOT_TIMEOUT_MS = 5000
AUTO_MIN_SECONDS = 3
AUTO_REST_SECONDS = 1.3    # 결과가 나온 뒤 쉬는 시간. 신호등은 1초마다 최근 검사만 보므로 바로 다시 찍으면 결과를 놓친다
AUTO_JOB_SECONDS = 60      # 검사 화면이 결과를 기다리는 시간과 같다
AUTO_MAX_FAILS = 5         # 연속으로 이만큼 실패하면 자동 검사를 멈춘다 (실패 기록이 계속 쌓이지 않게)
JPEG_QUALITY = 95
MAX_PIXELS = 20_000_000    # AI 서버가 받는 최대 크기. 카메라 전체 화면(5328×4608)은 이보다 크다
PREVIEW_TIMEOUT_MS = 1000
REOPEN_SECONDS = 3         # 끊긴 카메라를 다시 여는 간격
REOPEN_MISSES = 3          # 사진이 연속으로 이만큼 오지 않으면 카메라를 다시 연다
PREVIEW_WIDTH = 1000       # 실시간 화면에 보일 크기. 검사 사진은 줄이지 않는다
PREVIEW_QUALITY = 75
PHOTOS = Path(__file__).with_name("photos")
MIN_FREE_GB = 5            # 남은 디스크가 이보다 적으면 사진을 남기지 않는다. 검사는 계속한다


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

    def request_capture(self, device):
        """검사 화면의 버튼과 같은 촬영 요청(C-01). 이미 촬영 중이면 넘어간다."""
        try:
            self.call("captures/", json.dumps({"device_id": device}).encode())
        except ServerError as exc:
            if exc.code != "CAPTURE_IN_PROGRESS":
                raise

    def result(self, job_id):
        """(끝났는지, 성공했는지, 화면에 보일 결과, 검사 결과)"""
        job = self.call(f"jobs/{job_id}/")
        if job["status"] == "SUCCESS":
            event = self.call(f"events/{job['event_id']}/")
            found = sum(d["display_status"] == "NG" for d in event["detections"])
            return True, True, f"{event['decision']}, 이물 {found}개", event
        if job["status"] == "FAILED":
            return True, False, f"검사 실패: {job['error_message']}", None
        return False, False, "", None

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


def to_jpeg(pixels, quality):
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


class NoCamera(RuntimeError):
    """카메라가 없거나 다른 프로그램이 쓰고 있다. 기다리면 풀릴 수 있다."""


class DahengCamera:
    """다흥 USB 카메라. 소프트웨어 트리거를 써서 요청받은 뒤에 새로 찍은 사진만 가져온다."""

    def __init__(self, exposure_us=None, roi=None, max_pixels=None, wait=False):
        """wait 면 카메라가 없어도 시작하고, 꽂으면 그때 연결한다."""
        self.exposure_us, self.roi, self.max_pixels = exposure_us, roi, max_pixels
        self.lock = threading.Lock()    # 실시간 화면과 검사 촬영이 카메라를 번갈아 쓴다
        self.broken, self.misses, self.tried = False, 0, 0.0
        self.camera, self.info = None, {}
        try:
            self.open()
        except NoCamera as exc:
            if not wait:
                raise
            self.broken = True
            print(f"{exc}\n카메라를 꽂으면 저절로 이어집니다", flush=True)

    def open(self):
        gx = load_sdk()
        # manager 가 사라지면 SDK 가 닫히므로 카메라를 쓰는 동안 들고 있는다
        self.manager = gx.DeviceManager()
        count, found = self.manager.update_device_list()
        if count == 0:
            raise NoCamera("다흥 카메라 없음, USB 연결 확인 · Galaxy Viewer 종료 필요")
        try:
            self.camera = self.manager.open_device_by_index(1)
        except Exception as exc:
            raise NoCamera(f"카메라 열기 실패, Galaxy Viewer 종료 필요: {exc}") from exc
        try:
            self.camera.AcquisitionMode.set(gx.GxAcquisitionModeEntry.CONTINUOUS)
            self.camera.TriggerSelector.set(gx.GxTriggerSelectorEntry.FRAME_START)
            self.camera.TriggerMode.set(gx.GxSwitchEntry.ON)
            self.camera.TriggerSource.set(gx.GxTriggerSourceEntry.SOFTWARE)
            if self.exposure_us:
                self.camera.ExposureTime.set(float(self.exposure_us))
            if self.roi:
                self.set_roi(self.roi)
            width, height = self.camera.Width.get(), self.camera.Height.get()
            if self.max_pixels and width * height > self.max_pixels:
                raise RuntimeError(f"촬영 영역 {width}×{height}, 최대 {self.max_pixels // 10000:,}만 픽셀. --roi 로 배추만 지정 필요")
            self.info = {"model": found[0].get("model_name"), "sn": found[0].get("sn")}
            self.camera.stream_on()
        except Exception as exc:    # SDK 오류는 종류가 많아 한 가지로 바꿔 알린다
            self.camera.close_device()    # 열어 둔 채 끝나면 다음 실행에서 카메라를 열 수 없다
            self.camera = None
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

    def grab(self, timeout_ms, record=False):
        """사진 한 장. record 면 촬영 정보를 info 에 남긴다."""
        with self.lock:
            if self.broken:
                self.reopen()
            try:
                self.camera.data_stream[0].flush_queue()    # 이전에 남은 사진을 버린다
                shot_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
                self.camera.TriggerSoftware.send_command()
                raw = self.camera.data_stream[0].get_image(timeout=timeout_ms)
            except Exception:       # USB 가 빠졌다 다시 꽂히면 이전 연결로는 계속 실패한다
                self.broken = True
                raise
            self.misses = self.misses + 1 if raw is None else 0
            self.broken = self.misses >= REOPEN_MISSES
            if raw is None or raw.get_status() != 0:    # 0 = 정상 프레임
                raise RuntimeError("카메라 사진이 없거나 온전하지 않음")
            if record:
                self.info.update(
                    shot_at=shot_at, frame_id=raw.get_frame_id(),
                    roi=[getattr(self.camera, name).get() for name in ("OffsetX", "OffsetY", "Width", "Height")],
                    exposure_us=self.camera.ExposureTime.get(), gain_db=self.camera.Gain.get(),
                )
            return raw.convert("RGB").get_numpy_array()

    def reopen(self):
        if time.monotonic() - self.tried < REOPEN_SECONDS:
            raise RuntimeError("카메라 다시 연결하는 중")
        self.tried = time.monotonic()
        self.release()
        self.open()
        self.broken, self.misses = False, 0
        print("카메라 다시 연결됨", flush=True)

    def release(self):
        if self.camera is None:
            return
        # 트리거 모드를 켜 둔 채 끝나면 Galaxy Viewer 에 화면이 나오지 않는다 (0 = 끔)
        for step in (self.camera.stream_off, lambda: self.camera.TriggerMode.set(0), self.camera.close_device):
            try:
                step()
            except Exception:       # 이미 끊긴 카메라는 닫을 때도 오류가 난다
                pass
        self.camera = None

    def shoot(self):
        return to_jpeg(self.grab(SHOT_TIMEOUT_MS, record=True), JPEG_QUALITY)

    def preview(self):
        """실시간 화면용 작은 사진. 저장하거나 검사하지 않는다."""
        pixels = self.grab(PREVIEW_TIMEOUT_MS)
        step = max(1, round(pixels.shape[1] / PREVIEW_WIDTH))
        return to_jpeg(pixels[::step, ::step].copy(), PREVIEW_QUALITY)

    def close(self):
        with self.lock:
            self.release()


class PracticeCamera:
    """카메라 대신 정해진 사진 파일을 보낸다."""

    broken = False

    def __init__(self, path):
        self.path = Path(path)
        self.info = {"image": self.path.name}    # 카메라로 찍은 사진과 구별한다
        self.shoot()   # 파일이 없으면 시작할 때 바로 알린다

    def shoot(self):
        return self.path.read_bytes()

    def preview(self):
        return self.shoot()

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
    """찍은 사진과 촬영 정보를 검사 번호 폴더에 남긴다. 서버가 받지 못한 사진은 촬영 요청 번호로 남긴다.

    SHA-256 으로 서버에 저장된 사진과 같은지 확인할 수 있다.
    """
    folder = PHOTOS / (job_id or capture_id)
    meta = {"job_id": job_id, "capture_id": capture_id, **info,
            "bytes": len(jpeg), "sha256": hashlib.sha256(jpeg).hexdigest()}
    try:
        if shutil.disk_usage(PHOTOS.parent).free < MIN_FREE_GB * 1024**3:
            print(f"  사진 보관 안 함: 남은 디스크 {MIN_FREE_GB}GB 미만, photos 폴더 정리 필요", flush=True)
            return
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "sent.jpg").write_bytes(jpeg)
        (folder / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError as exc:    # 저장하지 못해도 검사는 이미 접수됐다
        print(f"  사진 보관 실패: {exc}", flush=True)


def shoot_again(camera):
    """사진이 온전하지 않으면 몇 번 더 찍는다."""
    for attempt in range(1, SHOT_TRIES + 1):
        try:
            return camera.shoot()
        except Exception as exc:    # handle() 과 같은 이유
            if attempt == SHOT_TRIES:
                raise
            print(f"  다시 촬영 {attempt}/{SHOT_TRIES - 1}: {exc}", flush=True)


def handle(server, camera, capture_id, save=False):
    """요청 하나를 찍어 올리고 (검사 번호, 사진)을 돌려준다. 찍지 못하면 이유를 서버에 알려 화면에 보이게 한다."""
    print(f"촬영 요청 {capture_id[:8]}", flush=True)
    try:
        jpeg = shoot_again(camera)
    except Exception as exc:   # SDK 오류 종류가 많다. 어떤 오류든 화면에 알리고 다음 요청을 기다린다
        print(f"  촬영 실패: {exc}", flush=True)
        server.send_error(capture_id, str(exc) or type(exc).__name__)
        return None, None
    job_id = None
    try:
        for attempt in range(1, UPLOAD_TRIES + 1):
            try:
                result = server.send_photo(capture_id, jpeg)
                job_id = result["job_id"]
                # 다시 보낸 사진이면 처음 보낸 것이 아직 처리 중이라 검사 번호가 없을 수 있다
                job = f"검사 {job_id[:8]}" if job_id else result["error_message"] or "서버 처리 중"
                print(f"  업로드 완료 {len(jpeg) / 1024:.0f}KB, {job}", flush=True)
                return job_id, jpeg
            except (OSError, http.client.HTTPException) as exc:   # 같은 사진을 다시 보내도 서버는 검사를 하나만 만든다
                print(f"  업로드 실패 {attempt}/{UPLOAD_TRIES}: {exc}", flush=True)
                time.sleep(1)
        return None, None
    finally:
        if save:    # 보내지 못한 사진이야말로 이 PC 에만 남는다
            keep(jpeg, camera.info, capture_id, job_id)


class Auto:
    """자동 검사. 앞 검사가 끝나고 정한 시간이 지나면 촬영을 요청한다. 버튼을 누른 검사도 같은 순서로 처리한다."""

    def __init__(self, seconds, live=None):
        self.seconds, self.live = seconds, live      # seconds 가 없으면 버튼으로 한 검사의 결과만 기다린다
        self.jpeg, self.shot_at = None, ""
        self.job_id, self.started, self.finished, self.fails = None, 0.0, 0.0, 0

    def tell(self, text):
        if self.live:
            self.live.state = text

    def on_shot(self, job_id, jpeg=None):
        self.job_id, self.jpeg = job_id, jpeg
        self.started, self.shot_at = time.monotonic(), time.strftime("%H:%M:%S")
        # 찍지 못한 것은 검사 기록이 남지 않으므로 세지 않는다. 카메라가 돌아오면 이어서 검사한다
        self.tell("검사 중" if job_id else "촬영 실패, 카메라 다시 연결하는 중")

    def count(self, ok):
        self.fails = 0 if ok else self.fails + 1
        if self.seconds and self.fails >= AUTO_MAX_FAILS:
            self.seconds = None
            self.tell("자동 검사 멈춤, 카메라 창 확인")
            print(f"연속 {AUTO_MAX_FAILS}번 실패, 자동 검사 멈춤 (버튼 검사는 계속 가능, 원인 확인 후 다시 실행)", flush=True)

    def step(self, server, device, broken=False):
        if self.job_id:
            done, ok, text, event = server.result(self.job_id)
            if not done and time.monotonic() - self.started > AUTO_JOB_SECONDS:
                done, text = True, f"{AUTO_JOB_SECONDS}초 넘게 검사가 끝나지 않음"
            if done:
                print(f"  결과 {time.strftime('%H:%M:%S')} {text}", flush=True)
                if self.live:
                    self.live.finished(self.job_id, self.jpeg, self.shot_at, event, text)
                self.job_id, self.finished = None, time.monotonic()
                self.tell("다음 촬영 준비" if self.seconds else "검사 대기")
                self.count(ok)
        if broken:      # 카메라가 없는 동안에는 촬영을 요청하지 않는다
            self.tell("카메라 기다리는 중")
            return False
        now = time.monotonic()
        if (self.seconds and self.job_id is None and now - self.started >= self.seconds
                and now - self.finished >= AUTO_REST_SECONDS):
            self.started = now
            server.request_capture(device)
            return True
        return False


def run(server, camera, device, save=False, auto_seconds=None, live=None):
    print(f"촬영 대기 중: {device} (끝내려면 Ctrl+C)", flush=True)
    auto = Auto(auto_seconds, live) if auto_seconds or live else None
    if auto_seconds:
        print(f"자동 검사 시작: {auto_seconds:g}초마다", flush=True)
    while True:
        try:
            capture_id = server.take(device)
            if capture_id:
                job_id, jpeg = handle(server, camera, capture_id, save)
                if auto:
                    auto.on_shot(job_id, jpeg)
                continue
            # 끊긴 카메라는 실시간 화면이 다시 연결한다. 실시간 화면이 없으면 촬영할 때 연결하므로 기다리지 않는다
            if auto and auto.step(server, device, bool(live and camera.broken)):
                continue
        except ServerError as exc:
            print(f"서버 오류: {exc}", flush=True)
            # 계정 · 담당 장치 · 장치 이름이 잘못됐으면 다시 해도 같다. 촬영 요청만 사라진 것이면 다음 요청을 기다린다
            if exc.status in (401, 403, 404) and exc.code != "CAPTURE_NOT_FOUND":
                return 1
            time.sleep(RETRY_SECONDS)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            print(f"서버 연결 실패, {RETRY_SECONDS}초 뒤 다시 시도: {exc}", flush=True)
            time.sleep(RETRY_SECONDS)
        time.sleep(AUTO_POLL_SECONDS if auto and (auto.job_id or auto.seconds) else POLL_SECONDS)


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
    parser.add_argument("--auto", type=float, metavar="초", help="버튼 없이 이 간격마다 찍어 검사한다 (예: 5)")
    parser.add_argument("--live", action="store_true", help="카메라 영상 · 검사한 사진 · 신호등 화면을 연다")
    parser.add_argument("--image", help="카메라 없이 연습할 때 보낼 사진")
    parser.add_argument("--save", action="store_true", help="찍은 사진과 촬영 정보를 photos 폴더에 남긴다")
    args = parser.parse_args()
    if not (args.list or args.once) and not (args.device and args.user):
        parser.error("--device 와 --user 가 필요합니다")
    if args.auto is not None and not args.auto >= AUTO_MIN_SECONDS:
        parser.error(f"--auto 는 {AUTO_MIN_SECONDS}초 이상이어야 합니다")
    if args.roi and args.image:
        parser.error("--roi 는 실제 카메라에서만 씁니다")

    try:
        if args.list:
            list_cameras()
            return 0
        if not args.once:
            password = read_password()
            server = CameraServer(args.server, args.user, password)
            server.login()
        camera = PracticeCamera(args.image) if args.image else DahengCamera(
            args.exposure, args.roi, None if args.once else MAX_PIXELS, wait=args.live)
    except ImportError as exc:
        print(f"필요한 프로그램 없음: {exc} (파일 위쪽 '준비' 확인)")
        return 1
    except (ServerError, RuntimeError, OSError) as exc:
        print(f"시작 실패: {exc}")
        return 1
    live = None
    try:
        if args.once:
            return save_one(camera)
        if args.live:
            live = live_view.Live(camera)
            live_view.start_screen(live, args.server, args.user, password, args.device, hold=bool(args.auto))
        return run(server, camera, args.device, args.save, args.auto, live)
    except (ServerError, RuntimeError, OSError) as exc:
        print(f"시작 실패: {exc}")
        return 1
    except KeyboardInterrupt:
        print("촬영 프로그램 종료")
        return 0
    finally:
        if live:
            live.stop()
        camera.close()


if __name__ == "__main__":
    sys.exit(main())
