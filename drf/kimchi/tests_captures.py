"""카메라 촬영 검사 API 테스트 (C-01 ~ C-04). 카메라 · Redis · Worker 없이 확인할 수 있는 규칙."""
import shutil
import tempfile
import time
from unittest.mock import patch

from django.core.cache import caches
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings
from kombu.exceptions import OperationalError
from redis.exceptions import ConnectionError as RedisConnectionError
from rest_framework.test import APIClient, APITestCase

from . import captures
from .models import Device, InferenceEvent, InspectionJob, User, UserLine
from .testing import login_jwt

TEST_MEDIA_ROOT = tempfile.mkdtemp(prefix="kimchi_test_captures_")
NG_RESULT = (
    [{"class_id": 3, "class_name": "insect", "confidence": 0.91, "bbox": [0.1, 0.2, 0.3, 0.4]}],
    {"inference_ms": 40.0, "mean_brightness": 130.0, "blur_score": 300.0},
    55.0,
    {"model_key": "yolo11s_cabbage", "model_version": "exp050"},
)
URL = "/api/v1/captures/"


def make_user(username, **kwargs):
    return User.objects.create_user(
        username=username, password="password123!", is_active=True,
        approval_status=User.ApprovalStatus.APPROVED, **kwargs,
    )


@override_settings(MEDIA_ROOT=TEST_MEDIA_ROOT, INSPECTION_ASYNC=True)
class CaptureTest(APITestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(TEST_MEDIA_ROOT, ignore_errors=True)

    def setUp(self):
        caches["captures"].clear()
        self.device, self.other_device = Device.objects.filter(is_active=True).order_by("id")[:2]
        self.worker = make_user("cap_worker")       # 화면에서 촬영을 누르는 사람
        self.camera_user = make_user("cap_camera")  # win_camera.py 가 로그인하는 계정
        for user in (self.worker, self.camera_user):
            UserLine.objects.create(user=user, device=self.device)
        self.screen = login_jwt(APIClient(), self.worker)
        self.camera = login_jwt(APIClient(), self.camera_user)

    def _take(self, client=None, device=None):
        return (client or self.camera).post(f"{URL}take/", {"device_id": (device or self.device).device_id}, format="json")

    def _request(self, client=None, device=None):
        return (client or self.screen).post(URL, {"device_id": (device or self.device).device_id}, format="json")

    def _photo(self, capture_id, data=b"\xff\xd8img"):
        file = SimpleUploadedFile("camera.jpg", data, content_type="image/jpeg")
        return self.camera.post(f"{URL}{capture_id}/photo/", {"file": file}, format="multipart")

    def _start(self):
        """카메라 연결 → 촬영 요청 → 카메라가 가져감. capture_id 를 돌려준다."""
        self.assertEqual(self._take().status_code, 204)
        capture_id = self._request().data["capture_id"]
        self.assertEqual(self._take().data["capture_id"], capture_id)
        return capture_id

    @patch("kimchi.services.call_fastapi_predict", return_value=NG_RESULT)
    def test_full_flow_saves_result_for_the_person_who_pressed_the_button(self, mock_predict):
        self.assertEqual(self._take().status_code, 204)
        r = self._request()
        self.assertEqual((r.status_code, r.data["status"]), (202, "WAITING"))
        capture_id = r.data["capture_id"]
        self.assertEqual(self._take().data["status"], "SHOOTING")
        r = self._photo(capture_id)
        self.assertEqual((r.status_code, r.data["status"]), (202, "DONE"))

        shown = self.screen.get(f"{URL}{capture_id}/").data
        job = InspectionJob.objects.get(id=shown["job_id"])
        self.assertEqual((job.status, job.user, job.device), ("SUCCESS", self.worker, self.device))
        self.assertEqual(InferenceEvent.objects.get(job=job).decision, "NG")
        self.assertEqual(mock_predict.call_args.args[0] if mock_predict.call_args.args
                         else mock_predict.call_args.kwargs["file_bytes"], b"\xff\xd8img")

    def test_offline_camera_is_reported_right_away(self):
        r = self._request()
        self.assertEqual((r.status_code, r.data["code"]), (409, "CAMERA_OFFLINE"))

    def test_only_one_capture_per_device_at_a_time(self):
        self._start()
        r = self._request()
        self.assertEqual((r.status_code, r.data["code"]), (409, "CAPTURE_IN_PROGRESS"))

    def test_request_is_taken_once_even_with_two_camera_programs(self):
        self._start()
        self.assertEqual(self._take().status_code, 204)

    @patch("kimchi.services.call_fastapi_predict", return_value=NG_RESULT)
    def test_sending_the_same_photo_twice_makes_one_job(self, _):
        capture_id = self._start()
        first, second = self._photo(capture_id), self._photo(capture_id)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(first.data["job_id"], second.data["job_id"])
        self.assertEqual(InspectionJob.objects.count(), 1)

    @patch("kimchi.services.call_fastapi_predict", return_value=NG_RESULT)
    def test_next_capture_is_possible_after_the_photo_arrives(self, _):
        self._photo(self._start())
        self.assertEqual(self._request().status_code, 202)

    def test_late_photo_is_rejected_and_shown_as_timeout(self):
        capture_id = self._start()
        with patch("kimchi.captures.time.time", return_value=time.time() + captures.WAIT_SECONDS + 1):
            shown = self.screen.get(f"{URL}{capture_id}/").data
            r = self._photo(capture_id)
        self.assertEqual(shown["status"], "TIMEOUT")
        self.assertIn("CAMERA_TIMEOUT", shown["error_message"])
        self.assertEqual((r.status_code, r.data["code"]), (409, "CAPTURE_EXPIRED"))
        self.assertFalse(InspectionJob.objects.exists())

    def test_camera_error_reaches_the_screen_without_a_job(self):
        capture_id = self._start()
        r = self.camera.post(f"{URL}{capture_id}/photo/", {"error": "USB 연결 끊김"}, format="json")
        self.assertEqual(r.status_code, 200)
        shown = self.screen.get(f"{URL}{capture_id}/").data
        self.assertEqual((shown["status"], shown["error_message"]), ("FAILED", "CAMERA_ERROR: USB 연결 끊김"))
        self.assertFalse(InspectionJob.objects.exists())
        self.assertEqual(self._request().status_code, 202)   # 오류 뒤에도 다시 촬영할 수 있다

    def test_empty_and_oversize_photos_are_rejected(self):
        self.assertEqual(self._photo(self._start(), b"").status_code, 400)
        with patch("kimchi.api_captures.MAX_INSPECTION_IMAGE_BYTES", 3):
            r = self._photo(self._start())
        self.assertEqual(r.status_code, 400)
        self.assertIn("IMAGE_TOO_LARGE", r.data["error_message"])
        self.assertFalse(InspectionJob.objects.exists())

    def test_queue_failure_is_visible_as_failed_job(self):
        capture_id = self._start()
        with patch("kimchi.tasks.run_inspection_job.apply_async", side_effect=OperationalError("down")):
            r = self._photo(capture_id)
        job = InspectionJob.objects.get(id=r.data["job_id"])
        self.assertEqual(job.status, "FAILED")
        self.assertIn("QUEUE_ERROR", job.error_message)

    def test_photo_the_server_could_not_save_is_reported_with_the_real_reason(self):
        capture_id = self._start()
        self.camera.raise_request_exception = False
        with patch("kimchi.api_views.save_inspection_image", side_effect=OSError("No space left on device")), \
                self.assertLogs("django.request", "ERROR"):
            self.assertEqual(self._photo(capture_id).status_code, 500)
        shown = self.screen.get(f"{URL}{capture_id}/").data
        self.assertEqual(shown["status"], captures.FAILED)
        self.assertIn("IMAGE_SAVE_FAILED", shown["error_message"])
        self.assertEqual(self._request().status_code, 202)   # 바로 다시 찍을 수 있다

    def test_other_line_and_disabled_line_are_blocked(self):
        self.assertEqual(self._take(device=self.other_device).data["code"], "NOT_ASSIGNED_LINE")
        self.assertEqual(self._request(device=self.other_device).data["code"], "NOT_ASSIGNED_LINE")
        capture_id = self._start()
        outsider = login_jwt(APIClient(), make_user("cap_outsider"))
        self.assertEqual(outsider.get(f"{URL}{capture_id}/").status_code, 403)
        self.assertEqual(outsider.post(f"{URL}{capture_id}/photo/", {"error": "x"}, format="json").status_code, 403)
        Device.objects.filter(pk=self.device.pk).update(is_active=False)
        self.assertEqual(self._take().data["code"], "LINE_DISABLED")

    def test_login_is_required(self):
        self.assertEqual(self._take(client=APIClient()).status_code, 401)
        self.assertEqual(self._request(client=APIClient()).status_code, 401)

    def test_unknown_capture_and_device(self):
        r = self.screen.get(f"{URL}00000000-0000-0000-0000-000000000000/")
        self.assertEqual((r.status_code, r.data["code"]), (404, "CAPTURE_NOT_FOUND"))
        self.assertEqual(self.screen.post(URL, {"device_id": "NOPE"}, format="json").status_code, 404)
        self.assertEqual(self.screen.post(URL, {}, format="json").status_code, 404)

    def test_redis_down_returns_503(self):
        with patch("kimchi.captures._cache", side_effect=RedisConnectionError("down")):
            r = self._request()
        self.assertEqual((r.status_code, r.data["code"]), (503, "CAPTURE_UNAVAILABLE"))
