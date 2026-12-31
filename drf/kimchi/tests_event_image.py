"""검사 사진 API(I-07) 테스트 — 담당 라인만 볼 수 있고, 저장 폴더 밖 파일 · 문서 형식은 내려주지 않는다."""
import shutil
import tempfile
from io import BytesIO

from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils import timezone
from PIL import Image

from .models import AIModel, DecisionRule, Device, InferenceEvent, InspectionJob, User, UserLine
from .services import save_inspection_image
from .testing import login_jwt

TEST_MEDIA_ROOT = tempfile.mkdtemp(prefix="kimchi_test_image_")
JPEG = b"\xff\xd8\xff\xe0fakejpeg"


def real_photo(fmt="JPEG", size=(1200, 600), orientation=None):
    """왼쪽 절반이 빨강, 오른쪽 절반이 파랑인 사진."""
    img = Image.new("RGB", size, "blue")
    img.paste("red", (0, 0, size[0] // 2, size[1]))
    out = BytesIO()
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    img.save(out, fmt, **({"exif": exif} if orientation else {}))
    return out.getvalue()


@override_settings(MEDIA_ROOT=TEST_MEDIA_ROOT)
class EventImageTests(TestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(TEST_MEDIA_ROOT, ignore_errors=True)

    def setUp(self):
        self.line1 = Device.objects.get(device_id="LINE1-CAM01")
        self.worker = self._user("img_worker")
        UserLine.objects.create(user=self.worker, device=self.line1)

    def _user(self, name, **extra):
        return User.objects.create_user(
            name, password="pw-12345678", is_active=True, approval_status=User.ApprovalStatus.APPROVED, **extra
        )

    def _event(self, input_ref, event_id="IMG-1"):
        now = timezone.now()
        job = InspectionJob.objects.create(device=self.line1, status="SUCCESS", input_ref=input_ref)
        return InferenceEvent.objects.create(
            event_id=event_id, job=job, ai_model=AIModel.objects.get(is_active=True),
            decision_rule=DecisionRule.objects.get(is_active=True), source_mode=InferenceEvent.SourceMode.CONVEYOR_SIM,
            predicted_label="normal", decision="OK", reasons=[], details={}, captured_at=now, recorded_at=now,
        )

    def _get(self, user, event_id="IMG-1", **params):
        if user:
            login_jwt(self.client, user)
        return self.client.get(reverse("api-event-image", args=[event_id]), params)

    def test_assigned_worker_gets_saved_photo(self):
        self._event(save_inspection_image(self.line1, JPEG, "cabbage.jpg"))
        r = self._get(self.worker)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content, JPEG)
        self.assertEqual(r["Content-Type"], "image/jpeg")
        self.assertEqual(r["Cache-Control"], "private, no-store")

    def test_admin_gets_photo_of_every_line(self):
        self._event(save_inspection_image(self.line1, JPEG, "cabbage.PNG"))
        r = self._get(self._user("img_admin", is_staff=True))
        self.assertEqual((r.status_code, r["Content-Type"]), (200, "image/png"))

    def test_unassigned_worker_and_anonymous_are_blocked(self):
        self._event(save_inspection_image(self.line1, JPEG, "cabbage.jpg"))
        self.assertEqual(self._get(None).status_code, 401)
        r = self._get(self._user("img_other"))
        self.assertEqual((r.status_code, r.json()["code"]), (403, "NOT_ASSIGNED_LINE"))

    def test_missing_or_outside_file_is_404(self):
        refs = ["inspect/none.jpg", "demo/LINE1-CAM01/none.jpg", "../../etc/passwd", "/etc/passwd"]
        for i, ref in enumerate(refs):
            with self.subTest(ref=ref):
                self._event(ref, f"IMG-404-{i}")
                r = self._get(self.worker, f"IMG-404-{i}")
                self.assertEqual((r.status_code, r.json()["code"]), (404, "IMAGE_NOT_FOUND"))

    def test_unknown_event_is_404(self):
        self.assertEqual(self._get(self.worker, "NO-SUCH-EVENT").status_code, 404)

    def test_document_extension_is_not_served_as_document(self):
        for i, name in enumerate(["x.html", "x.svg"]):
            with self.subTest(name=name):
                self._event(save_inspection_image(self.line1, b"<script>alert(1)</script>", name), f"IMG-DOC-{i}")
                r = self._get(self.worker, f"IMG-DOC-{i}")
                self.assertEqual(r["Content-Type"], "application/octet-stream")
                self.assertEqual(r["X-Content-Type-Options"], "nosniff")

    def test_small_photo_for_lists(self):
        for fmt, name in [("JPEG", "a.jpg"), ("PNG", "a.png"), ("WEBP", "a.webp"), ("BMP", "a.bmp")]:
            with self.subTest(fmt=fmt):
                original = real_photo(fmt)
                self._event(save_inspection_image(self.line1, original, name), f"IMG-S-{fmt}")
                r = self._get(self.worker, f"IMG-S-{fmt}", size="small")
                self.assertEqual((r.status_code, r["Content-Type"]), (200, "image/jpeg"))
                self.assertEqual((r["Cache-Control"], r["X-Content-Type-Options"]), ("private, no-store", "nosniff"))
                small = Image.open(BytesIO(r.content))
                self.assertEqual(small.size, (240, 120))
                self.assertGreater(small.getpixel((20, 60))[0], 200)    # 왼쪽 빨강
                self.assertGreater(small.getpixel((220, 60))[2], 200)   # 오른쪽 파랑
                self.assertEqual(self._get(self.worker, f"IMG-S-{fmt}").content, original)   # 원본은 그대로

    def test_small_photo_follows_phone_rotation(self):
        self._event(save_inspection_image(self.line1, real_photo(orientation=6), "phone.jpg"))   # 6: 시계 방향 90도
        small = Image.open(BytesIO(self._get(self.worker, size="small").content))
        self.assertEqual(small.size, (120, 240))
        self.assertGreater(small.getpixel((60, 20))[0], 200)   # 왼쪽이던 빨강이 위로 온다

    def test_small_photo_has_same_permission_and_404_for_unreadable_file(self):
        self._event(save_inspection_image(self.line1, JPEG, "broken.jpg"))
        self.assertEqual(self._get(None, size="small").status_code, 401)
        self.assertEqual(self._get(self._user("img_other2"), size="small").status_code, 403)
        r = self._get(self.worker, size="small")
        self.assertEqual((r.status_code, r.json()["code"]), (404, "IMAGE_NOT_FOUND"))
