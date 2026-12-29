"""카메라 촬영 요청 보관 — 검사 화면과 카메라 PC(edge/win_camera.py)를 잇는다.

카메라는 Windows PC 에 USB 로 붙어 있어 서버가 직접 찍을 수 없다. 그래서 화면이 요청을 남기면
카메라 프로그램이 가져가 사진을 찍어 올린다. 사진이 도착한 뒤는 파일 업로드 검사(I-01)와 똑같이 처리한다.

요청은 몇 초면 끝나는 임시 값이라 DB 표를 만들지 않고 캐시(Redis)에 둔다. 검사 기록은 InspectionJob 에 남는다.
- 장치마다 진행 중인 요청은 하나다. add() 는 값이 없을 때만 저장하므로 동시에 눌러도 하나만 통과한다.
- WAIT_SECONDS 안에 사진이 오지 않으면 TIMEOUT 이고, 그 뒤에 온 사진은 받지 않는다 (옛 사진이 새 검사로 저장되지 않게).
"""

import time
import uuid

from django.core.cache import caches

WAITING = "WAITING"      # 카메라 프로그램이 가져가기를 기다림
SHOOTING = "SHOOTING"    # 카메라 프로그램이 가져가 찍는 중
DONE = "DONE"            # 사진 도착, 검사 작업(job_id) 생성
FAILED = "FAILED"        # 카메라 오류 · 잘못된 사진
TIMEOUT = "TIMEOUT"

WAIT_SECONDS = 20        # 요청부터 사진 도착까지 기다리는 최대 시간
KEEP_SECONDS = 300       # 끝난 요청을 화면이 확인할 수 있게 남겨 두는 시간
ONLINE_SECONDS = 10      # 카메라 프로그램이 이 시간 안에 물어봤으면 연결된 것으로 본다


def _cache():
    return caches["captures"]


def _save(capture):
    _cache().set(f"capture:{capture['capture_id']}", capture, KEEP_SECONDS)


def mark_camera_online(device):
    _cache().set(f"camera:{device.id}", 1, ONLINE_SECONDS)


def is_camera_online(device):
    return _cache().get(f"camera:{device.id}") is not None


def create(device, user):
    """촬영 요청을 남긴다. 이 장치에 진행 중인 요청이 있으면 None."""
    capture = {
        "capture_id": str(uuid.uuid4()), "device_pk": device.id, "user_pk": user.id,
        "status": WAITING, "job_id": None, "error_message": None, "created": time.time(),
    }
    if not _cache().add(f"device:{device.id}", capture["capture_id"], WAIT_SECONDS):
        return None
    _save(capture)
    return capture


def get(capture_id):
    """요청 하나를 읽는다. 없거나 보관 시간이 지났으면 None."""
    capture = _cache().get(f"capture:{capture_id}")
    if capture and capture["status"] in (WAITING, SHOOTING) and time.time() - capture["created"] > WAIT_SECONDS:
        capture["status"] = TIMEOUT
        capture["error_message"] = f"CAMERA_TIMEOUT: {WAIT_SECONDS}초 안에 사진이 오지 않았습니다."
    return capture


def take(device):
    """카메라 프로그램이 이 장치의 대기 중인 요청을 가져간다. 없으면 None."""
    capture_id = _cache().get(f"device:{device.id}")
    capture = get(capture_id) if capture_id else None
    if capture is None or capture["status"] != WAITING:
        return None
    if not _cache().add(f"taken:{capture_id}", 1, KEEP_SECONDS):   # 카메라 프로그램을 두 개 켰어도 하나만 찍는다
        return None
    capture["status"] = SHOOTING
    _save(capture)
    return capture


def claim_photo(capture_id):
    """사진 처리 권한을 한 번만 준다. 카메라 프로그램이 같은 사진을 다시 보내도 검사는 하나만 만든다."""
    return _cache().add(f"photo:{capture_id}", 1, KEEP_SECONDS)


def finish(capture, job_id=None, error_message=None):
    """요청을 끝내고 장치를 비워 다음 촬영을 받을 수 있게 한다."""
    capture["status"] = DONE if job_id else FAILED
    capture["job_id"] = str(job_id) if job_id else None
    capture["error_message"] = error_message
    _save(capture)
    if _cache().get(f"device:{capture['device_pk']}") == capture["capture_id"]:
        _cache().delete(f"device:{capture['device_pk']}")
