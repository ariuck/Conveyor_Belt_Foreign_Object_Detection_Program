"""장비 프로그램 시험. 카메라 · 서버 · Raspberry Pi 없이 규칙만 확인한다. 실행: python -m unittest (edge 폴더)"""
import contextlib
import io
import unittest
from unittest.mock import MagicMock, patch

import signal_light
import win_camera
from django_api import Server, ServerError
from signal_light import SignalLight
from signal_rules import classify
from win_camera import handle


def job(job_id, status, decision=None):
    return {"job_id": job_id, "device_id": "LINE1-CAM01", "status": status, "decision": decision, "created_at": "2026-01-01"}


class QuietTest(unittest.TestCase):
    def setUp(self):
        out = contextlib.redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)


class RulesTest(unittest.TestCase):
    def test_light_turns_on_only_for_finished_verdict(self):
        for status, decision, expected in (
            ("SUCCESS", "OK", "OK"), ("SUCCESS", "NG", "NG"), ("SUCCESS", "UNKNOWN", "UNKNOWN"),
            ("PENDING", None, "RUNNING"), ("RUNNING", None, "RUNNING"),
            ("FAILED", None, "ERROR"), ("SUCCESS", None, "ERROR"), ("OTHER", "OK", "ERROR"),
        ):
            self.assertEqual(classify(job("a", status, decision))[0], expected, (status, decision))


class SignalLightTest(QuietTest):
    def setUp(self):
        super().setUp()
        self.light = SignalLight()

    def status(self):
        return self.light.read()["status"]

    def test_old_result_is_not_shown_as_new(self):
        self.light.on_job(job("old", "SUCCESS", "NG"))
        self.assertEqual(self.status(), "WAITING")
        self.light.on_job(job("new", "PENDING"))
        self.assertEqual(self.status(), "RUNNING")
        self.light.on_job(job("new", "SUCCESS", "NG"))
        self.assertEqual((self.status(), self.light.read()["job_id"]), ("NG", "new"))

    def test_job_running_at_start_is_followed(self):
        self.light.on_job(job("a", "RUNNING"))
        self.light.on_job(job("a", "SUCCESS", "OK"))
        self.assertEqual(self.status(), "OK")

    def test_no_inspection_yet(self):
        self.light.on_job(None)
        self.assertEqual(self.status(), "WAITING")
        self.light.on_job(job("first", "SUCCESS", "OK"))
        self.assertEqual(self.status(), "OK")

    def test_disconnect_turns_light_off_and_same_job_comes_back(self):
        self.light.on_job(None)
        self.light.on_job(job("a", "SUCCESS", "NG"))
        self.light.on_error("끊김")
        self.assertEqual(self.status(), "ERROR")
        self.assertIsNone(self.light.read()["job_id"])
        self.light.on_job(job("a", "SUCCESS", "NG"))
        self.assertEqual(self.status(), "NG")

    def test_slow_job_and_stopped_polling(self):
        with patch.object(signal_light.time, "monotonic", return_value=0) as clock:
            self.light.on_job(job("a", "PENDING"))
            clock.return_value = 61
            self.light.on_job(job("a", "PENDING"))
            self.assertEqual(self.status(), "ERROR")
            self.light.on_job(job("a", "SUCCESS", "OK"))
            self.assertEqual(self.status(), "OK")
            clock.return_value = 80
            self.assertEqual(self.status(), "ERROR")


class ServerTest(unittest.TestCase):
    def test_expired_token_logs_in_once_more(self):
        server = Server("http://x/", "u", "p")
        with patch.object(server, "_send", side_effect=[ServerError(401, "", ""), {"access": "new"}, {"ok": 1}]) as send:
            self.assertEqual(server.call("jobs/latest/"), {"ok": 1})
        self.assertEqual((send.call_count, server.token), (3, "new"))

    def test_other_errors_do_not_log_in(self):
        server = Server("http://x", "u", "p")
        with patch.object(server, "_send", side_effect=ServerError(403, "NOT_ASSIGNED_LINE", "")) as send:
            self.assertRaises(ServerError, server.call, "jobs/latest/")
        send.assert_called_once()

    def test_answer_from_another_program_is_explained(self):
        answer = MagicMock(status=200)
        answer.__enter__.return_value = answer
        answer.read.return_value = b"<html>"
        with patch("urllib.request.urlopen", return_value=answer):
            with self.assertRaises(ServerError) as raised:
                Server("http://x", "u", "p").login()
        self.assertEqual(raised.exception.code, "NOT_JSON")


class CameraTest(QuietTest):
    def test_camera_failure_is_reported_to_screen(self):
        calls = []

        class FakeServer:
            def send_error(self, capture_id, reason):
                calls.append((capture_id, reason))

        class BrokenCamera:
            def shoot(self):
                raise RuntimeError("USB 끊김")

        handle(FakeServer(), BrokenCamera(), "capture-1")
        self.assertEqual(calls, [("capture-1", "USB 끊김")])

    def test_photo_sent_again_while_server_is_still_working(self):
        server, camera = MagicMock(), MagicMock()
        camera.shoot.return_value = b"jpeg"
        server.send_photo.side_effect = [TimeoutError("응답 없음"), {"job_id": None, "error_message": None}]
        with patch.object(win_camera.time, "sleep"):
            handle(server, camera, "capture-1")
        self.assertEqual(server.send_photo.call_count, 2)


if __name__ == "__main__":
    unittest.main()
