"""기록이 사실대로 남는지 확인 — 지어낸 시간값 없음(R-6), 검토 · 확인 기록 덮어쓰기 방지(R-7), 판정 기준 작성자(created_by)."""
import tempfile
from collections import Counter
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from django.contrib import admin
from django.db import connection
from django.test import RequestFactory, TestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.urls import reverse
from django.utils import timezone
from rest_framework import status
from rest_framework.test import APITestCase

from . import api_views
from .lakehouse import read_mart, refresh_marts
from .models import DecisionRule, DetectionResult, Device, HandoverNote, InferenceEvent, InspectionJob, User
from .sample_data import load_step07_sample
from .services import build_handover_report, execute_inspection
from .shifts import shift_of
from .testing import login_jwt


class NoMadeUpTimingTest(TestCase):
    """R-6: 시간을 모르는 검사는 시간을 비워 두고, 대시보드 평균에서 빠진다."""

    def setUp(self):
        self.device = Device.objects.get(device_id="LINE1-CAM01")

    def test_manual_input_without_times_stores_no_times(self):
        job, event = execute_inspection(self.device, "manual/no-times.jpg", raw_detections=[])
        self.assertEqual(job.status, InspectionJob.Status.SUCCESS)
        job.refresh_from_db()
        event.refresh_from_db()
        self.assertNotIn("ai_http", job.durations_ms)      # 예전: 120 (지어낸 값)
        self.assertNotIn("inference_ms", event.details)    # 예전: 25.0 (지어낸 값)
        self.assertIn("total", job.durations_ms)            # 실제로 잰 처리 시간은 그대로 남는다

    def test_measured_times_are_kept(self):
        job, event = execute_inspection(
            self.device, "manual/with-times.jpg", raw_detections=[],
            details={"inference_ms": 40.0}, ai_http_ms=300.0,
        )
        job.refresh_from_db()
        event.refresh_from_db()
        self.assertEqual(job.durations_ms["ai_http"], 300.0)
        self.assertEqual(event.details["inference_ms"], 40.0)

    def test_dashboard_average_uses_only_measured_times(self):
        execute_inspection(self.device, "manual/a.jpg", raw_detections=[], details={"inference_ms": 40.0}, ai_http_ms=300.0)
        execute_inspection(self.device, "manual/b.jpg", raw_detections=[])   # 시간 모름
        with tempfile.TemporaryDirectory() as tmp, override_settings(LAKEHOUSE_DIR=Path(tmp)):
            snap = refresh_marts()
            mm = read_mart(snap, "mart_model")
        row = mm.iloc[0]
        self.assertEqual(int(row["event_count"]), 2)
        self.assertEqual(int(row["ai_http_count"]), 1)
        self.assertEqual(float(row["avg_ai_http_ms"]), 300.0)          # 예전: (300 + 120) / 2 = 210
        self.assertEqual(float(row["avg_inference_ms"]), 40.0)         # 예전: (40 + 25) / 2 = 32.5


class PhotoTimeTest(TestCase):
    """captured_at 은 결과가 나온 시각이 아니라 사진이 들어온 시각이다 (03 테이블 명세서 · 교대 집계 기준)."""

    def make_job(self, created_at, **kw):
        job = InspectionJob.objects.create(device=Device.objects.get(device_id="LINE1-CAM01"), input_ref="x.jpg", **kw)
        InspectionJob.objects.filter(pk=job.pk).update(created_at=created_at)
        job.refresh_from_db()
        return job

    def run_job(self, job):
        return execute_inspection(job.device, job.input_ref, job=job, raw_detections=[])[1]

    def test_late_result_stays_in_the_shift_of_the_photo(self):
        arrived = timezone.now().replace(hour=6, minute=59, second=30, microsecond=0)   # UTC 06:59:30 = KST 15:59:30
        late = arrived + timedelta(minutes=3)
        with patch("kimchi.services.timezone.now", return_value=late):
            event = self.run_job(self.make_job(arrived))
        self.assertEqual((event.captured_at, event.recorded_at), (arrived, late))
        self.assertEqual((shift_of(event.captured_at)[1], shift_of(event.recorded_at)[1]), ("DAY", "NIGHT"))

    def test_retry_uses_the_first_photo_time(self):
        arrived = timezone.now() - timedelta(days=1)
        first = self.make_job(arrived, status=InspectionJob.Status.FAILED)
        second = self.make_job(arrived + timedelta(hours=9), status=InspectionJob.Status.FAILED, retry_of=first)
        third = self.make_job(timezone.now(), retry_of=second)
        self.assertEqual(self.run_job(third).captured_at, arrived)


class WriteOnceReviewAndConfirmTest(APITestCase):
    """R-7: 검토(R-02) · 인수인계 확인(H-03)은 한 번만 기록된다. 다시 보내면 409, 처음 기록은 그대로."""

    def setUp(self):
        load_step07_sample()
        self.admin1 = User.objects.create_superuser(username="admin1", password="Password123!")
        self.admin2 = User.objects.create_superuser(username="admin2", password="Password123!")
        self.e004 = InferenceEvent.objects.get(event_id="E004")   # UNKNOWN · 검토 전

    def _review(self, user, decision, reason):
        login_jwt(self.client, user)
        return self.client.post(f"/api/v1/events/{self.e004.id}/review/",
                                {"final_decision": decision, "review_reason": reason}, format="json")

    def test_second_review_is_rejected_and_first_is_kept(self):
        self.assertEqual(self._review(self.admin1, "OK", "정상 배추").status_code, status.HTTP_200_OK)
        r = self._review(self.admin2, "NG", "다시 보니 이물")
        self.assertEqual(r.status_code, status.HTTP_409_CONFLICT)
        self.assertEqual(r.data["code"], "ALREADY_REVIEWED")
        self.e004.refresh_from_db()
        self.assertEqual((self.e004.final_decision, self.e004.review_reason, self.e004.reviewed_by.username),
                         ("OK", "정상 배추", "admin1"))

    def test_review_landing_in_between_is_not_overwritten(self):
        """화면을 연 뒤 저장 직전에 다른 관리자가 먼저 검토한 경우 — 확인과 저장이 UPDATE 한 번이라 덮어쓰지 않는다."""
        real_get = api_views.get_object_or_404

        def get_then_other_admin_reviews(*args, **kwargs):
            obj = real_get(*args, **kwargs)
            InferenceEvent.objects.filter(pk=obj.pk).update(
                final_decision="NG", review_reason="먼저 저장", reviewed_by=self.admin2, reviewed_at=timezone.now())
            return obj   # 뷰는 아직 '검토 전' 상태의 객체를 들고 있다

        with patch.object(api_views, "get_object_or_404", get_then_other_admin_reviews):
            r = self._review(self.admin1, "OK", "늦게 저장")
        self.assertEqual(r.status_code, status.HTTP_409_CONFLICT)
        self.e004.refresh_from_db()
        self.assertEqual((self.e004.final_decision, self.e004.reviewed_by.username), ("NG", "admin2"))

    def test_review_only_accepts_unknown_events(self):
        """R-02 는 판정보류(UNKNOWN) 확정 전용. AI 가 OK · NG 로 판정한 결과는 API 로 바꾸지 않는다 (정정은 Admin)."""
        login_jwt(self.client, self.admin1)
        for event_id, new_decision in (("E001", "NG"), ("E002", "OK")):   # E001 = OK, E002 = NG
            ev = InferenceEvent.objects.get(event_id=event_id)
            r = self.client.post(f"/api/v1/events/{ev.id}/review/",
                                 {"final_decision": new_decision, "review_reason": "API 로 정정 시도"}, format="json")
            self.assertEqual(r.status_code, status.HTTP_400_BAD_REQUEST, event_id)
            self.assertEqual(r.data["code"], "NOT_UNKNOWN_EVENT")
            ev.refresh_from_db()
            self.assertEqual((ev.final_decision, ev.review_reason, ev.reviewed_by_id), (None, None, None))

    def test_second_confirm_is_rejected_and_first_is_kept(self):
        note = HandoverNote.objects.filter(confirmed_at__isnull=True).first()
        login_jwt(self.client, self.admin1)
        self.assertEqual(self.client.post(f"/api/v1/handover/{note.id}/confirm/").status_code, status.HTTP_200_OK)
        note.refresh_from_db()
        first_at = note.confirmed_at
        login_jwt(self.client, self.admin2)
        r = self.client.post(f"/api/v1/handover/{note.id}/confirm/")
        self.assertEqual(r.status_code, status.HTTP_409_CONFLICT)
        self.assertEqual(r.data["code"], "ALREADY_CONFIRMED")
        note.refresh_from_db()
        self.assertEqual((note.confirmed_by.username, note.confirmed_at), ("admin1", first_at))

    def _save_note(self, note, text):
        return self.client.post("/api/v1/handover/", {
            "date": note.date.isoformat(), "shift": note.shift, "line": note.device.line_name, "note": text,
        }, format="json")

    def test_note_confirmed_in_between_is_not_overwritten(self):
        """메모 저장(H-02)이 메모를 읽은 직후 관리자가 확인한 경우 — 확인된 내용을 덮어쓰지 않는다."""
        note = HandoverNote.objects.filter(confirmed_at__isnull=True).first()
        before = (note.note, note.written_by_id, note.written_at)
        login_jwt(self.client, self.admin1)
        confirmed = []

        def confirm_after_first_read(execute, sql, params, many, context):
            result = execute(sql, params, many, context)
            if not confirmed and sql.startswith("SELECT") and "inspections_handovernote" in sql:
                confirmed.append(True)
                HandoverNote.objects.filter(pk=note.pk).update(confirmed_by=self.admin2, confirmed_at=timezone.now())
            return result

        with connection.execute_wrapper(confirm_after_first_read):
            r = self._save_note(note, "늦게 저장")
        self.assertTrue(confirmed)
        self.assertEqual(r.status_code, status.HTTP_409_CONFLICT)
        self.assertEqual(r.data["code"], "HANDOVER_LOCKED")
        note.refresh_from_db()
        self.assertEqual((note.note, note.written_by_id, note.written_at), before)
        self.assertEqual(note.confirmed_by, self.admin2)

    def test_unconfirmed_note_can_be_created_and_rewritten(self):
        """확인 전 메모는 새로 쓰고 고칠 수 있고, 같은 날짜 · 교대 · 장치에 한 줄만 남는다."""
        base = HandoverNote.objects.filter(confirmed_at__isnull=True).first()
        new = HandoverNote(date=base.date.replace(year=2025), shift=base.shift, device=base.device)
        for user, text in ((self.admin1, "처음"), (self.admin2, "고침")):
            login_jwt(self.client, user)
            r = self._save_note(new, text)
            self.assertEqual(r.status_code, status.HTTP_201_CREATED)
            self.assertEqual((r.data["note"], r.data["written_by"]), (text, user.username))
        saved = HandoverNote.objects.get(date=new.date, shift=new.shift, device=new.device)
        self.assertEqual((saved.note, saved.written_by), ("고침", self.admin2))

    def test_admin_site_can_still_correct(self):
        """정정 경로: Admin 에서 검토 결과 · 확인 기록을 고칠 수 있다 (읽기 전용 칸이 아님)."""
        request = RequestFactory().get("/admin/")
        request.user = self.admin1
        ev_admin = admin.site._registry[InferenceEvent]
        note_admin = admin.site._registry[HandoverNote]
        self.assertNotIn("final_decision", ev_admin.get_readonly_fields(request, self.e004))
        self.assertNotIn("confirmed_by", note_admin.get_readonly_fields(request))


class DecisionRuleAuthorTest(TestCase):
    """⑤ created_by: Admin 에서 판정 기준을 만들면 만든 관리자가 기록되고, 다른 관리자가 고쳐도 바뀌지 않는다."""

    def setUp(self):
        self.admin1 = User.objects.create_superuser(username="rule_admin1", password="Password123!")
        self.admin2 = User.objects.create_superuser(username="rule_admin2", password="Password123!")

    def _post(self, user, url, version):
        self.client.force_login(user)
        r = self.client.post(url, {"version": version, "ng_threshold": "0.5", "review_threshold": "0.25"})
        self.assertEqual(r.status_code, 302, getattr(r, "context", None) and r.context["adminform"].form.errors)

    def test_creator_is_recorded_and_kept_on_edit(self):
        self._post(self.admin1, reverse("admin:kimchi_decisionrule_add"), "v-test")
        rule = DecisionRule.objects.get(version="v-test")
        self.assertEqual(rule.created_by, self.admin1)
        self._post(self.admin2, reverse("admin:kimchi_decisionrule_change", args=[rule.pk]), "v-test-2")
        rule.refresh_from_db()
        self.assertEqual((rule.version, rule.created_by), ("v-test-2", self.admin1))


class HandoverIssueStatusTest(TestCase):
    """인수인계 특이사항: 판정보류 · 실패는 교대 기록으로 남기고, 이미 처리했는지(status)와 미처리 건수를 같이 준다."""

    def setUp(self):
        load_step07_sample()
        self.admin = User.objects.create_superuser(username="admin1", password="Password123!")
        self.e004 = InferenceEvent.objects.get(event_id="E004")                  # LINE2 야간 UNKNOWN
        self.j004 = InspectionJob.objects.get(input_ref="samples/J004.jpg")     # LINE1 주간 FAILED

    def _report(self, when, line):
        d, s = shift_of(when)
        return build_handover_report(d, s, line)

    def _issue(self, report, kind):
        return next(i for i in report["issues"] if i["type"] == kind)

    def test_open_items_are_marked_open(self):
        r = self._report(self.e004.captured_at, "LINE2")
        self.assertEqual(self._issue(r, "UNKNOWN")["status"], "OPEN")
        self.assertEqual(r["cards"]["unknown_open"], r["cards"]["unknown"])   # 샘플: 판정보류 모두 검토 전

        r = self._report(self.j004.created_at, "LINE1")
        self.assertEqual(self._issue(r, "FAILED")["status"], "OPEN")
        self.assertEqual((r["cards"]["failed_job"], r["cards"]["failed_open"]), (1, 1))

    def test_reviewed_unknown_stays_listed_but_marked_reviewed(self):
        InferenceEvent.objects.filter(pk=self.e004.pk).update(
            final_decision="NG", review_reason="육안 확인", reviewed_by=self.admin, reviewed_at=timezone.now())
        r = self._report(self.e004.captured_at, "LINE2")
        issue = next(i for i in r["issues"] if i["type"] == "UNKNOWN" and i["status"] != "OPEN")
        self.assertEqual((issue["status"], issue["result"], issue["handled_by"]), ("REVIEWED", "NG", "admin1"))
        # 교대 기록(AI 판정 건수)은 그대로, 미처리만 1 줄어든다
        self.assertEqual(r["cards"]["unknown_open"], r["cards"]["unknown"] - 1)

    def test_retried_failure_shows_retry_result(self):
        InspectionJob.objects.create(device=self.j004.device, user=self.admin, input_ref=self.j004.input_ref,
                                     status=InspectionJob.Status.SUCCESS, retry_of=self.j004)
        r = self._report(self.j004.created_at, "LINE1")
        issue = self._issue(r, "FAILED")
        self.assertEqual((issue["status"], issue["result"], issue["handled_by"]), ("RETRIED", "SUCCESS", "admin1"))
        self.assertEqual(r["cards"]["failed_open"], 0)

    def test_cards_and_top_defects_match_counting_one_by_one(self):
        """건수와 이물 순위를 DB 가 세어도 하나씩 센 값과 같다."""
        d, s = shift_of(self.j004.created_at)
        rule = DecisionRule.objects.get(is_active=True)
        for n, (decision, found) in enumerate([("OK", []), ("NG", [(1, 0.9), (1, 0.8), (3, 0.9)]), ("NG", [(3, 0.9), (2, 0.9)]),
                                               ("UNKNOWN", [(6, rule.ng_threshold - 0.01)]), ("NG", [(1, 0.9), (0, 0.9)])]):
            job = InspectionJob.objects.create(device=self.j004.device, input_ref=f"samples/t{n}.jpg", status="SUCCESS")
            ev = InferenceEvent.objects.create(event_id=f"T{n}", job=job, decision_rule=rule, decision=decision,
                                               captured_at=self.j004.created_at)
            for class_id, conf in found:
                DetectionResult.objects.create(inference_event=ev, detection_class_id=class_id, confidence=conf,
                                               bbox_x1=0.1, bbox_y1=0.1, bbox_x2=0.2, bbox_y2=0.2)
        events = [e for e in InferenceEvent.objects.filter(job__device__line_name="LINE1") if shift_of(e.captured_at) == (d, s)]
        defects = Counter(
            det.detection_class_id for e in events for det in e.detections.all()
            if det.confidence >= e.decision_rule.ng_threshold and det.detection_class.is_defect and det.detection_class.is_enabled
        )
        r = build_handover_report(d, s, "LINE1")
        self.assertEqual([r["cards"][k] for k in ("total", "ok", "ng", "unknown")],
                         [len(events), *(sum(e.decision == k for e in events) for k in ("OK", "NG", "UNKNOWN"))])
        self.assertEqual([(t["class_id"], t["count"]) for t in r["top_defects"]],
                         sorted(defects.items(), key=lambda x: (-x[1], x[0]))[:3])

    def test_status_lookup_does_not_add_query_per_issue(self):
        """처리 상태를 붙여도 특이사항 수만큼 쿼리가 늘지 않는다 (N+1 없음)."""
        d, s = shift_of(self.j004.created_at)
        with CaptureQueriesContext(connection) as before:
            build_handover_report(d, s, "LINE1")
        for i in range(3):
            failed = InspectionJob.objects.create(device=self.j004.device, input_ref=f"samples/x{i}.jpg",
                                                  status=InspectionJob.Status.FAILED, created_at=self.j004.created_at)
            InspectionJob.objects.create(device=self.j004.device, user=self.admin, input_ref=failed.input_ref,
                                         status=InspectionJob.Status.PENDING, retry_of=failed)
        with CaptureQueriesContext(connection) as after:
            r = build_handover_report(d, s, "LINE1")
        self.assertEqual(r["cards"]["failed_job"], 4)
        self.assertEqual(len(after), len(before))
