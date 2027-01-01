"""장비 프로그램 시험. 카메라 · 서버 · Raspberry Pi 없이 규칙만 확인한다. 실행: python -m unittest (edge 폴더)"""
import contextlib
import hashlib
import http.client
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

import live_view
import signal_light
import start_camera
import win_camera
from django_api import Server, ServerError, check_address
from line_rules import Line
from signal_light import Screen, SignalLight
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


class CatchUpTest(QuietTest):
    """1초 조회 사이에 검사가 2건 이상 끝나도 앞의 불량으로 벨트가 멈춰야 한다."""

    def setUp(self):
        super().setUp()
        self.light, self.line = SignalLight(), Line()

    def poll(self, newest, *before):
        """watch() 가 한 번 조회할 때 하는 일. before 는 새 검사부터"""
        server = MagicMock()
        server.call.return_value = newest and {**newest, "before": list(before)}
        with patch.object(signal_light.time, "sleep", side_effect=StopIteration), self.assertRaises(StopIteration):
            signal_light.watch(server, self.light, self.line, "LINE1-CAM01")

    def start(self):
        self.poll(job("old", "SUCCESS", "OK"), job("older", "SUCCESS", "NG"))
        self.line.act("start")
        self.assertEqual((self.line.state, sum(self.line.counts.values())), ("RUN", 0))    # 켜기 전 검사는 세지 않는다

    def test_defect_between_polls_stops_belt_once(self):
        self.start()
        now = job("b", "SUCCESS", "OK"), job("a", "SUCCESS", "NG"), job("old", "SUCCESS", "OK")
        self.poll(*now)
        self.assertEqual((self.line.state, self.light.read()["job_id"]), ("STOP_QUALITY", "b"))
        self.line.act("start")
        self.poll(*now)
        self.assertEqual((self.line.state, self.line.counts["NG"], self.line.counts["OK"]), ("RUN", 1, 1))

    def test_slow_defect_finishing_after_newer_job(self):
        self.start()
        self.poll(job("b", "SUCCESS", "OK"), job("a", "RUNNING"))
        self.assertEqual(self.line.state, "RUN")
        self.poll(job("b", "SUCCESS", "OK"), job("a", "SUCCESS", "NG"))
        self.assertEqual((self.line.state, self.line.counts["OK"]), ("STOP_QUALITY", 1))

    def test_failed_inspection_between_polls_stops_belt(self):
        self.start()
        self.poll(job("b", "RUNNING"), job("a", "FAILED"))
        self.assertEqual(self.line.state, "STOP_FAULT")

    def test_held_light_moves_on_to_missed_result(self):
        self.light = live_view.HeldLight()
        self.start()
        self.poll(job("c", "RUNNING"), job("b", "SUCCESS", "OK"), job("a", "SUCCESS", "NG"))
        self.assertEqual((self.light.read()["job_id"], self.line.state), ("b", "STOP_QUALITY"))

    def test_old_server_without_before(self):
        self.light.on_job(None)
        self.light.on_job(job("a", "SUCCESS", "NG"))
        self.assertEqual((self.light.read()["status"], self.light.take_results()), ("NG", []))


class LineTest(QuietTest):
    """컨베이어 화면. 한 번 멈추면 이유가 없어지고 사람이 해제해야 다시 움직인다."""

    def setUp(self):
        super().setUp()
        self.line = Line()
        self.see("WAITING")
        self.line.act("start")
        self.assertEqual(self.line.state, "RUN")

    def see(self, status, job_id=None):
        self.line.update({"status": status, "job_id": job_id})

    def restart(self):
        self.assertIsNone(self.line.act("reset"))
        self.assertIsNone(self.line.act("start"))

    def test_only_defect_or_missed_inspection_stops(self):
        for status, expected in (("RUNNING", "RUN"), ("OK", "RUN"), ("UNKNOWN", "RUN"), ("NG", "STOP_QUALITY"), ("ERROR", "STOP_FAULT")):
            self.see(status, status)
            self.assertEqual(self.line.state, expected, status)
            if expected != "RUN":
                self.restart()

    def test_stays_stopped_until_released_and_same_defect_does_not_stop_again(self):
        self.see("NG", "a")
        self.see("OK", "b")
        self.assertEqual(self.line.state, "STOP_QUALITY")
        self.assertIsNone(self.line.act("start"))         # 불량은 배추를 내리고 한 번에 다시 시작한다
        self.see("NG", "c")
        self.restart()
        self.see("NG", "c")
        self.assertEqual((self.line.state, self.line.counts["NG"]), ("RUN", 2))

    def test_cannot_release_while_hand_or_emergency_or_disconnected(self):
        for on, off in (("hand_on", "hand_off"), ("emergency_on", "emergency_off")):
            self.line.act(on)
            self.assertEqual(self.line.state, "STOP_SAFETY")
            self.assertIsNotNone(self.line.act("reset"))
            self.line.act(off)
            self.assertEqual(self.line.state, "STOP_SAFETY")      # 손을 치워도 저절로 움직이지 않는다
            self.assertIsNotNone(self.line.act("start"))          # 안전 정지는 해제를 건너뛸 수 없다
            self.restart()
        self.see("ERROR")
        self.assertEqual(self.line.state, "STOP_FAULT")
        self.assertIsNotNone(self.line.act("reset"))
        self.see("WAITING")
        self.assertEqual(self.line.state, "STOP_FAULT")
        self.assertIsNotNone(self.line.act("start"))              # 장애 정지도 마찬가지다
        self.restart()

    def test_more_urgent_reason_wins(self):
        self.see("NG", "a")
        self.line.act("hand_on")
        self.see("ERROR")
        self.assertEqual((self.line.state, self.line.read()["stops"]), ("STOP_SAFETY", 1))

    def test_defect_restart_is_refused_while_hand_is_near(self):
        self.see("NG", "a")
        self.line.act("hand_on")
        self.line.act("hand_off")
        self.assertIsNotNone(self.line.act("start"))              # 손이 들어왔으면 안전 정지 순서를 따른다
        self.assertEqual(self.line.state, "STOP_SAFETY")

    def test_cannot_start_with_hand_near(self):
        self.line.act("stop")
        self.line.act("hand_on")
        self.assertIsNotNone(self.line.act("start"))
        self.assertEqual(self.line.state, "IDLE")

    def test_three_defects_in_a_row_ask_to_check_process(self):
        for job_id in "abc":
            self.see("NG", job_id)
            reason = self.line.reason
            self.restart()
        self.assertIn("3번", reason)

    def test_late_result_replaces_timeout(self):
        self.see("ERROR", "a")
        self.see("OK", "a")
        self.assertEqual((self.line.counts["ERROR"], self.line.counts["OK"], len(self.line.recent)), (0, 1, 1))

    def test_practice_is_not_counted(self):
        self.line.act("practice_ng")
        self.assertEqual((self.line.state, self.line.counts["NG"]), ("STOP_QUALITY", 0))


class ScreenTest(QuietTest):
    def setUp(self):
        super().setUp()
        self.web = ThreadingHTTPServer(("127.0.0.1", 0), Screen)
        self.web.light, self.web.line = SignalLight(), Line()
        threading.Thread(target=self.web.serve_forever, daemon=True).start()
        self.addCleanup(self.web.server_close)
        self.addCleanup(self.web.shutdown)

    def request(self, method, path, body=None, content_type="application/json"):
        conn = http.client.HTTPConnection("127.0.0.1", self.web.server_port, timeout=5)
        self.addCleanup(conn.close)
        conn.request(method, path, body, {"Content-Type": content_type})
        answer = conn.getresponse()
        return answer.status, answer.read()

    def test_button_and_status(self):
        self.web.light.on_job(None)
        self.request("GET", "/api/status")
        status, body = self.request("POST", "/api/line", json.dumps({"action": "start"}))
        self.assertEqual((status, json.loads(body)["refused"]), (200, None))
        self.web.light.on_job(job("a", "SUCCESS", "NG"))
        data = json.loads(self.request("GET", "/api/status")[1])
        self.assertEqual((data["status"], data["line"]["state"]), ("NG", "STOP_QUALITY"))

    def test_wrong_requests_change_nothing(self):
        for body in ("", "{", "[]", "{}", '{"action": []}', '{"action": "x"}'):
            status, answer = self.request("POST", "/api/line", body)
            self.assertEqual((status, bool(json.loads(answer)["refused"])), (200, True), body)
        self.assertEqual(self.request("POST", "/api/line", '{"action": "start"}', "text/plain")[0], 404)
        self.assertEqual(self.web.line.state, "IDLE")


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


class AddressTest(unittest.TestCase):
    def test_password_is_not_sent_in_plain_text_over_internet(self):
        server = Server("http://kimchi.example.com", "u", "p")
        with patch("django_api.urllib.request.urlopen") as sent, self.assertRaisesRegex(OSError, "https://kimchi.example.com"):
            server.login()
        sent.assert_not_called()

    def test_address_needs_scheme(self):
        with self.assertRaisesRegex(OSError, "https://"):
            check_address("kimchi.example.com")

    def test_ec2_and_factory_addresses_are_accepted(self):
        for base in ("https://kimchi.example.com", "http://127.0.0.1:8000", "http://192.168.0.10:8000", "http://localhost:8000"):
            check_address(base)


class CameraTest(QuietTest):
    def fake_sdk(self):
        """값을 기억하는 가짜 카메라"""
        def feature(value=0):
            made = MagicMock()
            made.get.side_effect = lambda: made.value
            made.set.side_effect = lambda new: setattr(made, "value", new)
            made.value = value
            return made

        sdk = MagicMock()
        device = sdk.DeviceManager.return_value.open_device_by_index.return_value
        sdk.DeviceManager.return_value.update_device_list.return_value = (1, [{"model_name": "ME2S", "sn": "A1"}])
        for name in ("OffsetX", "OffsetY", "Width", "Height"):
            setattr(device, name, feature())
        return sdk, device

    def test_roi_is_applied_before_stream(self):
        sdk, device = self.fake_sdk()
        with patch.object(win_camera, "load_sdk", return_value=sdk):
            win_camera.DahengCamera(roi=[1216, 1536, 2944, 1728])
        self.assertEqual([getattr(device, n).value for n in ("OffsetX", "OffsetY", "Width", "Height")],
                         [1216, 1536, 2944, 1728])
        order = [call[0] for call in device.mock_calls]
        self.assertLess(order.index("Width.set"), order.index("stream_on"))

    def test_camera_is_closed_when_roi_is_refused(self):
        sdk, device = self.fake_sdk()
        device.Width.set.side_effect = lambda value: None    # 카메라가 값을 받지 않음
        with patch.object(win_camera, "load_sdk", return_value=sdk), self.assertRaises(RuntimeError):
            win_camera.DahengCamera(roi=[0, 0, 100, 100])
        device.close_device.assert_called_once()
        device.stream_on.assert_not_called()

    def test_too_large_area_is_refused_before_inspection(self):
        sdk, device = self.fake_sdk()
        device.Width.value, device.Height.value = 5328, 4608
        with patch.object(win_camera, "load_sdk", return_value=sdk):
            with self.assertRaisesRegex(RuntimeError, "--roi"):
                win_camera.DahengCamera(max_pixels=win_camera.MAX_PIXELS)
            device.close_device.assert_called_once()
            win_camera.DahengCamera(roi=[1216, 1536, 2944, 1728], max_pixels=win_camera.MAX_PIXELS)
        device.stream_on.assert_called_once()

    def test_trigger_is_turned_off_for_viewer(self):
        sdk, device = self.fake_sdk()
        with patch.object(win_camera, "load_sdk", return_value=sdk):
            win_camera.DahengCamera().close()
        self.assertEqual(device.TriggerMode.set.call_args.args, (0,))

    def test_sent_photo_is_kept_with_its_job(self):
        server, camera = MagicMock(), MagicMock(info={"sn": "A1"})
        camera.shoot.return_value = b"jpeg"
        server.send_photo.return_value = {"job_id": "job-1", "error_message": None}
        with tempfile.TemporaryDirectory() as folder, patch.object(win_camera, "PHOTOS", Path(folder, "photos")):
            handle(server, camera, "capture-1")
            self.assertFalse(Path(folder, "photos").exists())
            handle(server, camera, "capture-1", save=True)
            kept = Path(folder, "photos", "job-1")
            meta = json.loads((kept / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual((kept / "sent.jpg").read_bytes(), b"jpeg")
        self.assertEqual((meta["job_id"], meta["sn"], meta["sha256"]), ("job-1", "A1", hashlib.sha256(b"jpeg").hexdigest()))

    def test_once_saves_photo_without_server(self):
        with tempfile.TemporaryDirectory() as folder:
            photo = Path(folder, "in.jpg")
            photo.write_bytes(b"jpeg")
            with patch.object(win_camera, "PHOTOS", Path(folder, "photos")), \
                    patch.object(sys, "argv", ["win_camera.py", "--once", "--image", str(photo)]), \
                    patch.object(win_camera, "CameraServer") as server:
                self.assertEqual(win_camera.main(), 0)
            server.assert_not_called()
            self.assertEqual([p.read_bytes() for p in Path(folder, "photos").iterdir()], [b"jpeg"])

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

    def test_lost_capture_does_not_stop_program_but_wrong_device_does(self):
        server, camera = MagicMock(), MagicMock()
        camera.shoot.return_value = b"jpeg"
        server.take.side_effect = ["a" * 32, ServerError(404, "", "장치 없음")]
        server.send_photo.side_effect = ServerError(404, "CAPTURE_NOT_FOUND", "없거나 지난 촬영 요청")
        with patch.object(win_camera.time, "sleep"):
            self.assertEqual(win_camera.run(server, camera, "LINE1-CAM01"), 1)
        self.assertEqual(server.take.call_count, 2)      # 요청이 사라진 뒤에도 다음 요청을 물어봤다

    def test_photo_sent_again_while_server_is_still_working(self):
        server, camera = MagicMock(), MagicMock()
        camera.shoot.return_value = b"jpeg"
        server.send_photo.side_effect = [TimeoutError("응답 없음"), {"job_id": None, "error_message": None}]
        with patch.object(win_camera.time, "sleep"):
            handle(server, camera, "capture-1")
        self.assertEqual(server.send_photo.call_count, 2)


class ReconnectTest(QuietTest):
    """실시간 화면(--live)에서 카메라가 없거나 빠졌을 때"""

    def setUp(self):
        super().setUp()
        self.device = MagicMock()
        self.device.Width.get.return_value = self.device.Height.get.return_value = 100
        self.sdk = MagicMock()
        self.manager = self.sdk.DeviceManager.return_value
        self.manager.open_device_by_index.return_value = self.device
        self.plug(True)
        for target in (patch.object(win_camera, "load_sdk", return_value=self.sdk),
                       patch.object(win_camera, "REOPEN_SECONDS", 0), patch.object(win_camera, "to_jpeg", return_value=b"jpeg")):
            target.start()
            self.addCleanup(target.stop)

    def plug(self, connected):
        self.manager.update_device_list.return_value = (1, [{}]) if connected else (0, [])
        image = self.device.data_stream.__getitem__.return_value.get_image
        image.side_effect = None if connected else OSError("Device offline")
        image.return_value.get_status.return_value = 0

    def test_camera_can_be_plugged_in_later(self):
        self.plug(False)
        self.assertRaises(win_camera.NoCamera, win_camera.DahengCamera)
        camera = win_camera.DahengCamera(wait=True)
        self.assertTrue(camera.broken)
        self.assertRaises(RuntimeError, camera.shoot)
        self.plug(True)
        self.assertEqual((camera.shoot(), camera.broken), (b"jpeg", False))

    def test_unplugged_camera_is_opened_again(self):
        camera = win_camera.DahengCamera(exposure_us=5000)
        self.plug(False)
        self.assertRaises(OSError, camera.shoot)
        self.assertTrue(camera.broken)
        self.plug(True)
        self.assertEqual(camera.shoot(), b"jpeg")
        self.assertEqual(self.device.ExposureTime.set.call_args_list[-1].args, (5000.0,))    # 설정도 다시 넣는다
        self.assertEqual(self.manager.open_device_by_index.call_count, 2)

    def test_wrong_setting_stops_even_when_waiting(self):
        with self.assertRaisesRegex(RuntimeError, "--roi"):
            win_camera.DahengCamera(max_pixels=100, wait=True)


class AutoTest(QuietTest):
    def setUp(self):
        super().setUp()
        self.now = 100.0
        clock = patch.object(win_camera.time, "monotonic", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        self.server = MagicMock()
        self.auto = win_camera.Auto(5)

    def step(self, seconds=0, broken=False):
        self.now += seconds
        return self.auto.step(self.server, "LINE1-CAM01", broken)

    def test_next_photo_waits_for_result(self):
        self.assertTrue(self.step())
        self.auto.on_shot("job-1")
        self.server.result.return_value = (False, False, "", None)
        self.assertFalse(self.step(10))
        self.server.result.return_value = (True, True, "OK", None)
        self.assertFalse(self.step())       # 신호등이 결과를 읽을 시간을 준다
        self.assertTrue(self.step(win_camera.AUTO_REST_SECONDS + 0.1))

    def test_nothing_is_requested_without_camera(self):
        self.assertFalse(self.step(10, broken=True))
        self.server.request_capture.assert_not_called()
        self.assertTrue(self.step())

    def test_stops_after_repeated_failures(self):
        self.server.result.return_value = (True, False, "검사 실패", None)
        for _ in range(win_camera.AUTO_MAX_FAILS):
            self.assertTrue(self.step(10))
            self.auto.on_shot("job")
            self.step(1)
        self.assertFalse(self.step(100))

    def test_capture_started_by_button_is_not_an_error(self):
        server = win_camera.CameraServer("http://x", "u", "p")
        with patch.object(server, "call", side_effect=ServerError(409, "CAPTURE_IN_PROGRESS", "")):
            server.request_capture("LINE1-CAM01")
        with patch.object(server, "call", side_effect=ServerError(403, "NOT_ASSIGNED_LINE", "")):
            self.assertRaises(ServerError, server.request_capture, "LINE1-CAM01")


class LiveScreenTest(QuietTest):
    def setUp(self):
        super().setUp()
        camera = MagicMock()
        camera.preview.side_effect = RuntimeError("카메라 없음")
        self.live = live_view.Live(camera)
        self.live.stop()
        self.web = ThreadingHTTPServer(("127.0.0.1", 0), live_view.make_screen(Screen))
        self.web.light, self.web.line, self.web.live = SignalLight(), Line(), self.live
        threading.Thread(target=self.web.serve_forever, daemon=True).start()
        self.addCleanup(self.web.server_close)
        self.addCleanup(self.web.shutdown)

    def get(self, path):
        connection = http.client.HTTPConnection("127.0.0.1", self.web.server_port, timeout=5)
        connection.request("GET", path)
        answer = connection.getresponse()
        body = answer.read()
        connection.close()
        return answer.status, body

    def test_page_has_video_and_signal(self):
        status, body = self.get("/")
        self.assertEqual(status, 200)
        for name in (b'id="liveVideo"', b'id="liveShot"', b'id="title"'):
            self.assertIn(name, body)
        self.assertEqual(self.get("/api/status")[0], 200)

    def test_old_frame_is_not_shown_as_live(self):
        self.assertEqual(self.get("/frame.jpg")[0], 503)
        self.live.frame, self.live.frame_at = b"now", live_view.time.monotonic()
        self.assertEqual(self.get("/frame.jpg"), (200, b"now"))
        self.live.frame_at -= live_view.STALE_SECONDS + 1
        self.assertEqual(self.get("/frame.jpg")[0], 503)

    def test_photo_matches_result(self):
        event = {"decision": "UNKNOWN", "reasons": ["IMAGE_BLURRY: 초점 흐림 (blur_score=10.2)"], "detections": []}
        self.live.finished("job-1", b"photo", "10:00:00", event, "")
        result = json.loads(self.get("/api/live")[1])["result"]
        self.assertEqual((result["id"], result["decision"], result["reason"]), ("job-1", "UNKNOWN", "초점 흐림"))
        self.assertEqual(self.get("/photo/job-1"), (200, b"photo"))
        self.assertEqual(self.get("/photo/other")[0], 503)

    def test_light_keeps_last_result_while_next_runs(self):
        light = live_view.HeldLight()
        light.on_job(None)
        light.on_job(job("a", "SUCCESS", "NG"))
        light.on_job(job("b", "RUNNING"))
        self.assertEqual((light.read()["status"], light.read()["job_id"]), ("NG", "a"))
        light.on_job(job("b", "SUCCESS", "OK"))
        self.assertEqual(light.read()["status"], "OK")


class StartCameraTest(QuietTest):
    def test_settings_become_camera_options(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, ".env")
            path.write_text("# 설명\nDEVICE=L1\nKIMCHI_USER=u\nKIMCHI_PASSWORD=a=b#c\nROI=1 2 3 4\nEXPOSURE=\n", encoding="utf-8")
            settings = start_camera.read_settings(path)
            path.write_text("DEVICE=L1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "KIMCHI_PASSWORD"):
                start_camera.read_settings(path)
        self.assertEqual(settings["KIMCHI_PASSWORD"], "a=b#c")
        self.assertEqual(start_camera.camera_args(settings), [
            "--server", "http://127.0.0.1:8000", "--device", "L1", "--user", "u", "--auto", "5", "--live", "--roi", "1", "2", "3", "4"])

    def test_local_docker_is_used_only_for_this_pc(self):
        folder = {"COMPOSE_DIR": "~/group_3"}
        self.assertEqual(start_camera.compose_folder(folder), "~/group_3")
        self.assertIsNone(start_camera.compose_folder({**folder, "SERVER": "https://kimchi.example.com"}))

    def test_remote_site_is_only_checked(self):
        with patch.object(start_camera, "alive", side_effect=[False, True]), \
                patch.object(start_camera, "docker_ready") as docker, patch.object(start_camera, "compose") as compose:
            self.assertTrue(start_camera.start_site("https://x", None))
        docker.assert_not_called()
        compose.assert_not_called()

    def test_home_folder_is_left_for_wsl(self):
        self.assertEqual(start_camera.compose_script("~/my app", "up -d"), "cd ~/'my app' && docker compose up -d")

    def test_stuck_site_is_restarted(self):
        now = iter(range(0, 1000, 10))
        with patch.object(start_camera, "docker_ready", return_value=True), \
                patch.object(start_camera, "compose", return_value=True) as compose, \
                patch.object(start_camera, "alive", side_effect=[False, False, False, True]), \
                patch.object(start_camera.time, "monotonic", side_effect=lambda: next(now)), \
                patch.object(start_camera.time, "sleep"):
            self.assertTrue(start_camera.start_site("http://x", "~/g"))
        self.assertEqual([call.args[1] for call in compose.call_args_list][:2], ["up -d --no-build", "restart django"])


if __name__ == "__main__":
    unittest.main()
