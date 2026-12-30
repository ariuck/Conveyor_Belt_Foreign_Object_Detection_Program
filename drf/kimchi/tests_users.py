"""사용자 관리 API (U-01 ~ U-03) — 승인 · 반려 · 담당 라인 · 삭제와 권한."""
from datetime import date

from rest_framework.test import APITestCase
from rest_framework_simplejwt.tokens import RefreshToken

from .models import Device, HandoverNote, InspectionJob, User, UserLine

URL = "/api/v1/users/"


class UserManagementTest(APITestCase):
    def setUp(self):
        self.lines = list(Device.objects.filter(is_active=True).order_by("id")[:2])
        self.admin = User.objects.create_user("um_admin", password="x", is_staff=True)
        self.worker = User.objects.create_user("um_worker", password="x")
        self.newbie = User.objects.create_user(
            "um_new", password="pass-word-123", is_active=False, approval_status=User.ApprovalStatus.PENDING
        )
        self.client.force_authenticate(self.admin)

    def patch(self, user, **body):
        return self.client.patch(f"{URL}{user.pk}/", body, format="json")

    def line_ids(self, user):
        return set(UserLine.objects.filter(user=user).values_list("device_id", flat=True))

    def test_only_admin_can_use(self):
        for user, expected in ((self.worker, 403), (None, 401)):
            self.client.force_authenticate(user)
            target = f"{URL}{self.newbie.pk}/"
            codes = [self.client.get(URL).status_code, self.client.delete(target).status_code,
                     self.client.patch(target, {"approval_status": "APPROVED"}, format="json").status_code]
            self.assertEqual(codes, [expected] * 3)
        self.newbie.refresh_from_db()
        self.assertEqual(self.newbie.approval_status, "PENDING")

    def test_list_shows_users_without_password_in_fixed_queries(self):
        UserLine.objects.create(user=self.worker, device=self.lines[0])
        with self.assertNumQueries(3):   # 사용자 · 담당 라인 · 라인 목록. 사용자가 늘어도 같다
            data = self.client.get(URL).data
        rows = {row["username"]: row for row in data["users"]}
        self.assertEqual(rows["um_worker"]["line_ids"], [self.lines[0].pk])
        self.assertEqual(rows["um_new"]["approval_status"], "PENDING")
        self.assertNotIn("password", rows["um_new"])
        self.assertIn(self.lines[0].pk, [line["id"] for line in data["lines"]])

    def test_approve_with_lines_lets_user_log_in(self):
        login = {"username": "um_new", "password": "pass-word-123"}
        self.assertEqual(self.client.post("/api/v1/auth/login/", login, format="json").status_code, 403)
        res = self.patch(self.newbie, approval_status="APPROVED", line_ids=[d.pk for d in self.lines])
        self.assertEqual((res.status_code, res.data["approval_status"], res.data["is_active"]), (200, "APPROVED", True))
        self.assertEqual(self.line_ids(self.newbie), {d.pk for d in self.lines})
        self.assertEqual(self.client.post("/api/v1/auth/login/", login, format="json").status_code, 200)

    def test_changing_lines_keeps_approval_and_disabled_line(self):
        off = Device.objects.create(device_id="UM-OFF", name="중지", line_name="OFF", is_active=False)
        UserLine.objects.bulk_create([UserLine(user=self.worker, device=d) for d in (self.lines[0], off)])
        self.assertEqual(self.patch(self.worker, line_ids=[self.lines[1].pk]).status_code, 200)
        self.assertEqual(self.line_ids(self.worker), {self.lines[1].pk, off.pk})
        self.assertEqual(self.patch(self.worker, line_ids=[]).data["approval_status"], "APPROVED")
        self.assertEqual(self.line_ids(self.worker), {off.pk})

    def test_reject_blocks_tokens_already_issued(self):
        refresh = RefreshToken.for_user(self.worker)
        self.assertEqual(self.patch(self.worker, approval_status="REJECTED").status_code, 200)
        self.patch(self.worker, approval_status="APPROVED")   # 다시 승인해도 예전 토큰은 못 쓴다
        res = self.client.post("/api/v1/auth/token/refresh/", {"refresh": str(refresh)}, format="json")
        self.assertEqual(res.status_code, 401)

    def test_bad_values_change_nothing(self):
        for body in ({}, {"approval_status": "PENDING"}, {"approval_status": "APPROVED", "line_ids": [999999]}):
            self.assertEqual(self.patch(self.newbie, **body).status_code, 400, body)
        self.newbie.refresh_from_db()
        self.assertEqual(self.newbie.approval_status, "PENDING")

    def test_admin_accounts_are_protected(self):
        other = User.objects.create_user("um_admin2", password="x", is_staff=True)
        for user in (self.admin, other):
            self.assertEqual(self.patch(user, approval_status="REJECTED").data["code"], "ADMIN_ACCOUNT")
            self.assertEqual(self.client.delete(f"{URL}{user.pk}/").status_code, 403)
        self.assertEqual(User.objects.filter(is_staff=True, is_active=True, approval_status="APPROVED").count(), 2)

    def test_delete_keeps_inspection_records(self):
        job = InspectionJob.objects.create(device=self.lines[0], user=self.worker, status="SUCCESS", input_ref="um/1.jpg")
        UserLine.objects.create(user=self.worker, device=self.lines[0])
        self.assertEqual(self.client.delete(f"{URL}{self.worker.pk}/").status_code, 204)
        self.assertFalse(User.objects.filter(pk=self.worker.pk).exists())
        job.refresh_from_db()
        self.assertIsNone(job.user_id)
        again = self.client.delete(f"{URL}{self.worker.pk}/")
        self.assertEqual((again.status_code, again.data["code"]), (404, "USER_NOT_FOUND"))

    def test_handover_writer_cannot_be_deleted(self):
        HandoverNote.objects.create(device=self.lines[0], written_by=self.worker, note="메모",
                                    date=date(2026, 12, 30), shift="DAY")
        res = self.client.delete(f"{URL}{self.worker.pk}/")
        self.assertEqual((res.status_code, res.data["code"]), (409, "HAS_HANDOVER"))
        self.assertTrue(User.objects.filter(pk=self.worker.pk).exists())
