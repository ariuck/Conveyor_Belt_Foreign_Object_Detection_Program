"""최근 검사 조회 API 테스트 (I-08). 신호등이 읽는 값과 권한을 확인한다."""
from datetime import timedelta
from unittest.mock import patch

from django.utils import timezone
from rest_framework.test import APIClient, APITestCase

from .models import Device, InspectionJob, User, UserLine
from .services import execute_inspection
from .testing import login_jwt

URL = "/api/v1/jobs/latest/"
NG_RESULT = (
    [{"class_id": 3, "class_name": "insect", "confidence": 0.91, "bbox": [0.1, 0.2, 0.3, 0.4]}],
    {"inference_ms": 40.0, "mean_brightness": 130.0, "blur_score": 300.0},
    55.0,
    {"model_key": "yolo11s_cabbage", "model_version": "exp050"},
)


class LatestJobTest(APITestCase):
    def setUp(self):
        self.device, self.other_device = Device.objects.filter(is_active=True).order_by("id")[:2]
        self.user = User.objects.create_user(
            username="light", password="password123!", is_active=True, approval_status=User.ApprovalStatus.APPROVED,
        )
        UserLine.objects.create(user=self.user, device=self.device)
        self.light = login_jwt(APIClient(), self.user)

    def get(self, device=None):
        return self.light.get(URL, {"device_id": (device or self.device).device_id})

    def test_no_inspection_returns_204(self):
        self.assertEqual(self.get().status_code, 204)

    def test_newest_job_of_this_device_only(self):
        now = timezone.now()
        InspectionJob.objects.create(device=self.device, input_ref="old.jpg", created_at=now - timedelta(minutes=1), status="FAILED")
        newest = InspectionJob.objects.create(device=self.device, input_ref="new.jpg", created_at=now)
        InspectionJob.objects.create(device=self.other_device, input_ref="other.jpg", created_at=now + timedelta(minutes=1))
        data = self.get().json()
        self.assertEqual((data["job_id"], data["status"], data["decision"]), (str(newest.id), "PENDING", None))

    def test_finished_job_has_decision(self):
        job = InspectionJob.objects.create(device=self.device, input_ref="inspect/a.jpg", user=self.user)
        with patch("kimchi.services.call_fastapi_predict", return_value=NG_RESULT):
            execute_inspection(device=self.device, input_ref=job.input_ref, user=self.user, job=job, image_bytes=b"x")
        data = self.get().json()
        self.assertEqual((data["job_id"], data["status"], data["decision"]), (str(job.id), "SUCCESS", "NG"))

    def test_earlier_jobs_follow_newest_first(self):
        now = timezone.now()
        jobs = [InspectionJob.objects.create(device=self.device, input_ref=f"{i}.jpg", created_at=now + timedelta(seconds=i))
                for i in range(12)]
        with patch("kimchi.services.call_fastapi_predict", return_value=NG_RESULT):
            execute_inspection(device=self.device, input_ref="10.jpg", user=self.user, job=jobs[10], image_bytes=b"x")
        InspectionJob.objects.create(device=self.other_device, input_ref="other.jpg", created_at=now)
        with self.assertNumQueries(4):      # 계정 · 장치 · 담당 라인 · 검사. 앞의 검사 수만큼 늘지 않는다
            data = self.get().json()
        self.assertEqual(data["job_id"], str(jobs[11].id))
        self.assertEqual([j["job_id"] for j in data["before"]], [str(j.id) for j in jobs[10:1:-1]])
        self.assertEqual([(j["status"], j["decision"]) for j in data["before"][:2]], [("SUCCESS", "NG"), ("PENDING", None)])

    def test_access(self):
        self.assertEqual(self.get(self.other_device).json()["code"], "NOT_ASSIGNED_LINE")
        self.assertEqual(self.light.get(URL).status_code, 404)
        self.assertEqual(APIClient().get(URL, {"device_id": self.device.device_id}).status_code, 401)
