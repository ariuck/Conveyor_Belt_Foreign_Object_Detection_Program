"""90도로 돌린 사진에서 박스가 물체와 함께 움직이는지 확인."""
import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ultralytics.utils.instance import Instances  # noqa: E402

from src.rot90 import Rot90  # noqa: E402


def label(x, y, w, h, size=(300, 300)):
    im = np.zeros((*size, 3), np.uint8)
    im[y:y + h, x:x + w] = 255
    return {"img": im, "cls": np.zeros((1, 1)),
            "instances": Instances(np.array([[x, y, x + w, y + h]], np.float32), np.zeros((0, 1000, 2), np.float32), bbox_format="xyxy", normalized=False)}


class Rot90Test(unittest.TestCase):
    def test_box_follows_object(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            out = Rot90(1.0)(label(*rng.integers(0, 200, 2), *rng.integers(10, 90, 2)))
            ys, xs = np.nonzero(out["img"][..., 0])
            self.assertEqual(out["instances"].bboxes[0].tolist(), [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])

    def test_about_half_are_turned(self):
        random.seed(0)
        turned = 0
        for _ in range(400):
            x0, y0, x1, y1 = Rot90()(label(0, 0, 20, 60))["instances"].bboxes[0]
            turned += x1 - x0 > y1 - y0      # 세로로 긴 물체가 가로로 길어지면 돌아간 것
        self.assertTrue(150 < turned < 250, turned)

    def test_only_square_images_are_turned(self):
        out = Rot90(1.0)(label(10, 20, 30, 40, size=(200, 300)))
        self.assertEqual(out["instances"].bboxes[0].tolist(), [10, 20, 40, 60])


if __name__ == "__main__":
    unittest.main()
