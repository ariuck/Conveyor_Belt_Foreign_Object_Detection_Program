"""비밀번호 찾기 — 복구 코드 발급(A-01 · A-08 · U-04)과 새 비밀번호로 바꾸기(A-07)."""
from unittest import mock

from rest_framework.test import APITestCase
from rest_framework.throttling import ScopedRateThrottle
from rest_framework_simplejwt.tokens import RefreshToken

from . import recovery
from .models import User

RESET = "/api/v1/auth/password-reset/"
MY_CODE = "/api/v1/auth/recovery-code/"
OLD, NEW = "old-pass-1234", "new-pass-5678"


class PasswordResetTest(APITestCase):
    def setUp(self):
        self.user = User.objects.create_user("pr_worker", password=OLD)
        self.code = recovery.issue_code(self.user)
        self.user.save()

    def reset(self, code=None, username="pr_worker", password=NEW, password2=None):
        body = {"username": username, "recovery_code": code or self.code, "password": password,
                "password2": password2 or password}
        return self.client.post(RESET, body, format="json")

    def login(self, password, username="pr_worker"):
        body = {"username": username, "password": password}
        return self.client.post("/api/v1/auth/login/", body, format="json").status_code

    def test_signup_code_changes_password_without_admin(self):
        body = {"username": "pr_new", "password": OLD, "password2": OLD}
        code = self.client.post("/api/v1/auth/signup/", body, format="json").data["recovery_code"]
        saved = User.objects.get(username="pr_new")
        self.assertNotIn(code, saved.recovery_code)   # DB 에는 해시만 남는다
        self.assertEqual(self.reset(code, "pr_new").status_code, 200)
        self.assertEqual(self.login(NEW, "pr_new"), 403)   # 비밀번호를 바꿔도 가입 승인은 그대로 필요하다
        User.objects.filter(pk=saved.pk).update(approval_status="APPROVED", is_active=True)
        self.assertEqual(self.login(NEW, "pr_new"), 200)

    def test_code_works_once_and_new_code_is_given(self):
        res = self.reset()
        self.assertEqual((res.status_code, self.login(OLD), self.login(NEW)), (200, 401, 200))
        self.assertEqual(self.reset(password="third-pass-9012").status_code, 400)   # 쓴 코드
        self.assertEqual(self.reset(res.data["recovery_code"], password="third-pass-9012").status_code, 200)

    def test_code_ignores_case_and_separators(self):
        self.assertEqual(self.reset(self.code.lower().replace("-", " ")).status_code, 200)

    def test_wrong_code_and_unknown_user_look_the_same(self):
        no_code = User.objects.create_user("pr_no_code", password=OLD)
        answers = [self.reset("AAAA-BBBB-CCCC"), self.reset(username="pr_nobody"), self.reset(username=no_code.username)]
        self.assertEqual({(r.status_code, r.data["code"], r.data["message"]) for r in answers},
                         {(400, "INVALID_RECOVERY_CODE", "아이디 또는 복구 코드 불일치")})
        self.assertEqual(self.login(OLD), 200)

    def test_password_rules_are_the_same_as_signup(self):
        for password, password2 in (("short", None), ("12345678", None), (NEW, "different-1234")):
            self.assertEqual(self.reset(password=password, password2=password2).status_code, 400)
        self.assertEqual(self.login(OLD), 200)   # 규칙에 걸리면 코드도 쓰지 않은 것으로 남는다
        self.assertEqual(self.reset().status_code, 200)

    def test_reset_ends_earlier_logins(self):
        refresh = RefreshToken.for_user(self.user)
        self.reset()
        res = self.client.post("/api/v1/auth/token/refresh/", {"refresh": str(refresh)}, format="json")
        self.assertEqual(res.status_code, 401)

    def test_too_many_tries_are_blocked(self):
        with mock.patch.dict(ScopedRateThrottle.THROTTLE_RATES, {"recovery": "2/min"}):
            codes = [self.reset("AAAA-BBBB-CCCC").status_code for _ in range(3)]
            blocked = self.reset()   # 맞는 코드도 기다린 뒤에 받는다
        self.assertEqual(codes, [400, 400, 429])
        self.assertEqual(blocked.status_code, 429)
        self.assertIn("Retry-After", blocked.headers)

    def test_my_code_needs_current_password(self):
        self.assertEqual(self.client.post(MY_CODE, {"password": OLD}, format="json").status_code, 401)
        self.client.force_authenticate(self.user)
        self.assertEqual(self.client.post(MY_CODE, {"password": "wrong"}, format="json").status_code, 400)
        code = self.client.post(MY_CODE, {"password": OLD}, format="json").data["recovery_code"]
        self.client.force_authenticate(None)
        self.assertEqual((self.reset().status_code, self.reset(code).status_code), (400, 200))   # 예전 코드 · 새 코드

    def test_me_tells_whether_code_exists_but_not_the_hash(self):
        for user, expected in ((self.user, True), (User.objects.create_user("pr_old", password=OLD), False)):
            self.client.force_authenticate(user)
            data = self.client.get("/api/v1/auth/me/").data
            self.assertEqual(data["has_recovery_code"], expected)
            self.assertNotIn("recovery_code", data)

    def test_admin_gives_code_to_worker_only(self):
        admin = User.objects.create_user("pr_admin", password=OLD, is_staff=True)
        url = f"/api/v1/users/{self.user.pk}/recovery-code/"
        self.client.force_authenticate(self.user)
        self.assertEqual(self.client.post(url).status_code, 403)
        self.client.force_authenticate(admin)
        self.assertEqual(self.client.post(f"/api/v1/users/{admin.pk}/recovery-code/").status_code, 403)
        code = self.client.post(url).data["recovery_code"]
        self.client.force_authenticate(None)
        self.assertEqual((self.reset(code).status_code, self.login(NEW)), (200, 200))

    def test_pages_have_what_the_script_needs(self):
        shared = ('id="recovery-result"', 'id="recovery-code"', 'id="recovery-copy-btn"', "auth.js")
        for url, ids in (
            ("/signup/", ("signup-form", "signup-message", "signup-submit-btn")),
            ("/password-reset/", ("reset-form", "reset-username", "reset-code", "reset-password", "reset-password2",
                                  "reset-message", "reset-submit-btn")),
            ("/account/", ("account-form", "account-password", "account-message", "account-submit-btn")),
        ):
            res = self.client.get(url)
            for text in (*shared, *(f'id="{name}"' for name in ids)):
                self.assertContains(res, text)
        self.assertContains(self.client.get("/login/"), 'id="forgot-password-btn" href="/password-reset/"')
