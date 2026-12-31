"""카메라 촬영 검사 API (C-01 ~ C-04). 요청 보관 규칙은 captures.py 에 있다."""

import logging
import time

from django.conf import settings
from django.shortcuts import get_object_or_404
from redis.exceptions import RedisError
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from . import captures
from .api_views import MAX_INSPECTION_IMAGE_BYTES, create_inspection_job
from .models import Device, User
from .permissions import error_response, has_device_access, not_assigned_response
from .pipeline_log import log_event, ms_since
from .services import execute_inspection
from .tasks import enqueue_inspection_job

logger = logging.getLogger("kimchi.views")


def _capture_body(capture):
    return {k: capture[k] for k in ("capture_id", "status", "job_id", "error_message")}


class CaptureView(APIView):
    """촬영 API 공통: 로그인 · 담당 라인 확인, Redis 중지 안내."""

    permission_classes = [IsAuthenticated]

    def handle_exception(self, exc):
        if isinstance(exc, RedisError):
            log_event(logger, "capture.store.fail", logging.ERROR, error=type(exc).__name__)
            return error_response("CAPTURE_UNAVAILABLE", "촬영 요청 실패, 잠시 후 다시 시도",
                                  status.HTTP_503_SERVICE_UNAVAILABLE)
        return super().handle_exception(exc)

    def check_device(self, device):
        """촬영할 수 없는 장치면 오류 응답, 괜찮으면 None."""
        if not has_device_access(self.request.user, device.id):
            return not_assigned_response()
        if not device.is_active:
            return error_response("LINE_DISABLED", "사용 중지된 라인", status.HTTP_403_FORBIDDEN)
        return None

    def find_capture(self, capture_id):
        """(요청, 장치, 오류 응답). 오류가 있으면 앞의 둘은 쓰지 않는다."""
        capture = captures.get(capture_id)
        if capture is None:
            return None, None, error_response("CAPTURE_NOT_FOUND", "없거나 지난 촬영 요청",
                                              status.HTTP_404_NOT_FOUND)
        device = get_object_or_404(Device, pk=capture["device_pk"])
        return capture, device, self.check_device(device)


class CaptureCreateView(CaptureView):
    """C-01 촬영 요청 (검사 화면)"""

    def post(self, request):
        device = get_object_or_404(Device, device_id=str(request.data.get("device_id", "")))
        error = self.check_device(device)
        if error:
            return error
        if not captures.is_camera_online(device):
            return error_response("CAMERA_OFFLINE", "카메라 프로그램 연결 안 됨, 카메라 PC 확인 필요",
                                  status.HTTP_409_CONFLICT)
        capture = captures.create(device, request.user)
        if capture is None:
            return error_response("CAPTURE_IN_PROGRESS", "이미 촬영 중인 장치", status.HTTP_409_CONFLICT)
        log_event(logger, "capture.requested", capture_id=capture["capture_id"], device=device.device_id,
                  user_id=request.user.id)
        return Response(_capture_body(capture), status=status.HTTP_202_ACCEPTED)


class CaptureDetailView(CaptureView):
    """C-02 촬영 상태 (검사 화면이 반복 조회)"""

    def get(self, request, capture_id):
        capture, _, error = self.find_capture(capture_id)
        return error or Response(_capture_body(capture))


class CaptureTakeView(CaptureView):
    """C-03 대기 중인 요청 가져가기 (카메라 프로그램이 1초마다 호출). 없으면 204"""

    def post(self, request):
        device = get_object_or_404(Device, device_id=str(request.data.get("device_id", "")))
        error = self.check_device(device)
        if error:
            return error
        captures.mark_camera_online(device)
        capture = captures.take(device)
        if capture is None:
            return Response(status=status.HTTP_204_NO_CONTENT)
        log_event(logger, "capture.taken", capture_id=capture["capture_id"], device=device.device_id)
        return Response(_capture_body(capture))


class CapturePhotoView(CaptureView):
    """C-04 찍은 사진 올리기 (카메라 프로그램). 찍지 못했으면 file 대신 error 에 이유를 보낸다."""

    def post(self, request, capture_id):
        t0 = time.perf_counter()
        capture, device, error = self.find_capture(capture_id)
        if error:
            return error
        if capture["status"] == captures.TIMEOUT:
            return error_response("CAPTURE_EXPIRED", "촬영 시간이 지난 사진", status.HTTP_409_CONFLICT)
        if not captures.claim_photo(capture_id):
            return Response(_capture_body(captures.get(capture_id)))   # 같은 사진을 다시 보낸 것 — 처음 결과를 돌려준다

        uploaded = request.FILES.get("file")
        reported = str(request.data.get("error") or "")[:200]
        problem = None
        if reported:
            problem = f"CAMERA_ERROR: {reported}"
        elif uploaded is None or not uploaded.size:
            problem = "IMAGE_REQUIRED: 사진이 없거나 비어 있음"
        elif uploaded.size > MAX_INSPECTION_IMAGE_BYTES:
            problem = "IMAGE_TOO_LARGE: 검사 사진은 20MB 이하만 가능"
        if problem:
            captures.finish(capture, error_message=problem)
            log_event(logger, "capture.failed", logging.WARNING, capture_id=capture_id, error=problem.split(":")[0])
            # 카메라 오류를 알려 온 것은 정상 처리(200), 사진이 잘못된 것은 요청 오류(400)
            return Response(_capture_body(capture), status=status.HTTP_200_OK if reported else status.HTTP_400_BAD_REQUEST)

        # 검사한 사람은 카메라 계정이 아니라 화면에서 촬영을 누른 사람이다
        user = User.objects.filter(pk=capture["user_pk"]).first()
        try:
            job, _ = create_inspection_job(device, user, uploaded)
        except Exception:   # 디스크 부족 등. 알리지 않으면 화면이 20초 뒤 "사진이 오지 않음"이라고 틀리게 안내한다
            captures.finish(capture, error_message="IMAGE_SAVE_FAILED: 서버가 사진을 저장하지 못함")
            raise
        captures.finish(capture, job_id=job.id)
        if settings.INSPECTION_ASYNC:
            enqueue_inspection_job(job)   # 등록에 실패하면 Job 이 FAILED(QUEUE_ERROR)로 남아 화면에 표시된다
        else:
            execute_inspection(device=device, input_ref=job.input_ref, user=user, job=job)
        log_event(logger, "capture.done", capture_id=capture_id, job_id=job.id, response_ms=ms_since(t0))
        return Response(_capture_body(capture), status=status.HTTP_202_ACCEPTED)
