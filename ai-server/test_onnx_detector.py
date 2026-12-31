"""ONNX 추론 시험. 모델 파일 없이 가짜 출력으로 전처리 · 좌표 변환 · 겹친 상자 정리를 확인한다."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import main
from jetson.onnx_detector import OnnxDetector, fit_to_input, remove_overlaps


class FakeSession:
    """정해 둔 후보 상자를 돌려주는 가짜 모델"""

    candidates = []   # (중심 x, 중심 y, 너비, 높이, Class 번호, 확신도)
    names = main.CLASS_NAMES

    def __init__(self, path, providers):
        self.input_shape = None

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={"names": str(self.names)})

    def run(self, _outputs, inputs):
        self.input_shape = inputs["images"].shape
        output = np.zeros((1, 4 + len(self.names), max(len(self.candidates), 1)), np.float32)
        for i, (*box, class_id, score) in enumerate(self.candidates):
            output[0, :4, i] = box
            output[0, 4 + class_id, i] = score
        return [output]


class OnnxDetectorTest(unittest.TestCase):
    def setUp(self):
        for p in (patch("jetson.onnx_detector.ort.InferenceSession", FakeSession), patch.object(FakeSession, "candidates", [])):
            p.start()
            self.addCleanup(p.stop)

    def test_fit_to_input_keeps_ratio_and_pads_to_stride(self):
        for (h, w), expected in {(2704, 4848): (1280, 2240), (900, 1600): (1280, 2240), (640, 640): (2240, 2240)}.items():
            fitted, scale, left, top = fit_to_input(np.zeros((h, w, 3), np.uint8), 2240)
            self.assertEqual(fitted.shape[:2], expected)
            self.assertAlmostEqual(scale, 2240 / w)
        # 1600x900 → 2240x1260, 세로가 20 모자라 위아래로 10 씩 회색을 채운다
        fitted, _, left, top = fit_to_input(np.zeros((900, 1600, 3), np.uint8), 2240)
        self.assertEqual((left, top), (0, 10))
        self.assertTrue((fitted[:10] == 114).all() and (fitted[-10:] == 114).all() and (fitted[10:-10] == 0).all())

    def test_box_returns_to_original_photo_ratio(self):
        # 입력 좌표 (1120, 640) 은 여백 10 을 빼면 사진 정가운데
        FakeSession.candidates = [(1120, 640, 224, 126, 3, 0.9)]
        [(class_id, score, box)] = OnnxDetector("x.onnx", 2240, 0.25).predict(np.zeros((900, 1600, 3), np.uint8))
        self.assertEqual(class_id, 3)
        self.assertAlmostEqual(score, 0.9, places=5)
        np.testing.assert_allclose(box, [0.45, 0.45, 0.55, 0.55], atol=1e-6)

    def test_low_score_and_overlap_removed_but_other_class_kept(self):
        FakeSession.candidates = [
            (500, 500, 100, 100, 2, 0.6),
            (505, 500, 100, 100, 2, 0.8),   # 위와 많이 겹치고 더 확실하다 → 이것만 남는다
            (505, 500, 100, 100, 5, 0.5),   # 같은 자리지만 다른 Class → 남는다
            (900, 900, 100, 100, 2, 0.2),   # 기준 0.25 미만
        ]
        found = OnnxDetector("x.onnx", 2240, 0.25).predict(np.zeros((900, 1600, 3), np.uint8))
        self.assertEqual([(c, round(s, 1)) for c, s, _ in found], [(2, 0.8), (5, 0.5)])

    def test_nothing_found(self):
        self.assertEqual(OnnxDetector("x.onnx", 2240, 0.25).predict(np.zeros((900, 1600, 3), np.uint8)), [])
        self.assertEqual(len(remove_overlaps(np.zeros((0, 4)), np.zeros(0))), 0)

    def test_box_outside_photo_is_clipped(self):
        FakeSession.candidates = [(5, 640, 100, 100, 1, 0.9)]
        [(_, _, box)] = OnnxDetector("x.onnx", 2240, 0.25).predict(np.zeros((900, 1600, 3), np.uint8))
        self.assertEqual(box[0], 0.0)

    def test_gpu_is_used_only_for_supported_size(self):
        used = []

        class FakeGpu(FakeSession):
            def __init__(self, path):
                super().__init__(path, None)

            def accepts(self, shape):
                return shape[2] <= 1600

            def run(self, outputs, inputs):
                used.append(inputs["images"].shape)
                return super().run(outputs, inputs)

        FakeSession.candidates = [(1120, 640, 224, 126, 3, 0.9)]
        with patch.dict("sys.modules", {"jetson.trt_session": SimpleNamespace(TrtSession=FakeGpu)}):
            detector = OnnxDetector("x.onnx", 2240, 0.25, "x.engine")
        used.clear()
        for size in ((900, 1600, 3), (640, 640, 3)):   # 두 번째는 입력이 2240x2240 이라 CPU 로 처리한다
            self.assertEqual(len(detector.predict(np.zeros(size, np.uint8))), 1)
        self.assertEqual(used, [(1, 3, 1280, 2240)])

    def test_engine_of_other_model_is_refused(self):
        class OtherModel(FakeSession):
            def __init__(self, path):
                super().__init__(path, None)

            def run(self, outputs, inputs):
                return [super().run(outputs, inputs)[0] + 0.2]

        with patch.dict("sys.modules", {"jetson.trt_session": SimpleNamespace(TrtSession=OtherModel)}), self.assertRaises(ValueError):
            OnnxDetector("x.onnx", 2240, 0.25, "x.engine")

    def load_server(self):
        state = main.ModelState()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best.onnx"
            path.touch()
            with patch.dict("os.environ", {"AI_WEIGHT_PATH": str(path)}):
                state.load()
        return state

    def test_server_picks_onnx_by_file_name(self):
        state = self.load_server()
        self.assertTrue(state.ready)
        self.assertEqual(state.runtime, "onnx")
        FakeSession.candidates = [(1120, 640, 224, 126, 3, 0.9)]
        self.assertEqual(len(state.detect(np.zeros((900, 1600, 3), np.uint8))), 1)

    def test_server_hides_ignored_class(self):
        state = self.load_server()
        FakeSession.candidates = [(1120, 640, 224, 126, 3, 0.9), (400, 300, 60, 60, 5, 0.9)]
        img = np.zeros((900, 1600, 3), np.uint8)
        self.assertEqual({d[0] for d in state.detect(img)}, {3, 5})
        with patch.object(main, "IGNORE_CLASSES", {5}):
            self.assertEqual({d[0] for d in state.detect(img)}, {3})

    def test_server_refuses_model_with_other_classes(self):
        with patch.object(FakeSession, "names", {0: "rocket"}), self.assertLogs("ai-server", "ERROR"):
            state = self.load_server()
        self.assertFalse(state.ready)


if __name__ == "__main__":
    unittest.main()
