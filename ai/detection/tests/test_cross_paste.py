"""붙인 이물의 박스가 그림과 맞는지, 같은 묶음의 이물은 쓰지 않는지 확인."""
import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cross_paste import CrossPaste  # noqa: E402

GREEN = (20, 200, 120)          # 배추로 보는 색 (채도 60 이상)


def obj(group, c, color):
    return group, "s", c, np.full((40, 60, 3), color, np.uint8), np.ones((40, 60), np.uint8)


def label(stem="a"):
    return {"im_file": f"/x/{stem}.jpg", "img": np.full((600, 900, 3), GREEN, np.uint8), "ori_shape": (600, 900),
            "cls": np.zeros((1, 1), np.float32), "bboxes": np.array([[.5, .5, .1, .1]], np.float32)}


class CrossPasteTest(unittest.TestCase):
    pool = [obj("G1", "0", (255, 0, 0)), obj("G2", "1", (0, 0, 255)), obj("G2", "3", (0, 0, 250))]

    def paste(self, **k):
        return CrossPaste(self.pool, {"a": "G1", "b": "G2", "z": "G17"}, ["z"], **k)

    def test_boxes_match_pixels(self):
        for seed in range(20):
            src = label("a")
            before = src["img"].copy()
            out = self.paste(prob=1.0)(src, random.Random(seed))
            self.assertEqual(out["cls"].ravel().tolist()[0], 0)
            self.assertEqual(sorted(out["cls"].ravel().tolist()[1:]), [1, 3])
            seen = np.zeros((600, 900), bool)
            for x, y, w, h in out["bboxes"][1:]:
                seen[round((y - h / 2) * 600) - 2:round((y + h / 2) * 600) + 2, round((x - w / 2) * 900) - 2:round((x + w / 2) * 900) + 2] = True
            changed = (np.abs(out["img"].astype(int) - before).max(2) > 60)
            self.assertTrue(changed.any())
            self.assertFalse((changed & ~seen).any())

    def test_own_group_is_not_used(self):
        for seed in range(20):
            out = self.paste(prob=1.0)(label("b"), random.Random(seed))
            self.assertEqual(out["cls"].ravel().tolist()[1:], [0])

    def test_no_cabbage_and_unknown_photos_stay(self):
        for stem in ("z", "other"):
            self.assertEqual(len(self.paste(prob=1.0)(label(stem))["cls"]), 1)

    def test_about_half_are_pasted(self):
        rng, p = random.Random(0), self.paste()
        n = sum(len(p(label("a"), rng)["cls"]) > 1 for _ in range(400))
        self.assertTrue(150 < n < 250, n)


if __name__ == "__main__":
    unittest.main()
