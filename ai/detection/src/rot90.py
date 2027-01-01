"""학습 사진을 90도씩 돌린다. 이물은 벨트 위에 아무 방향으로나 놓이는데, 기본 학습은 좌우 · 상하 뒤집기만 쓴다.

임의 각도로 돌리면 박스가 헐거워진다. 90도는 정사각형 학습 화면을 그대로 돌리므로 박스가 정확하다.
"""
import contextlib
import random

import numpy as np
from ultralytics.data.dataset import YOLODataset


class Rot90:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, labels):
        h, w = labels["img"].shape[:2]
        if h != w or random.random() >= self.p:
            return labels
        labels["img"] = np.ascontiguousarray(np.rot90(labels["img"]))      # 반시계 90도: (x, y) → (y, w - x)
        ins = labels["instances"]
        ins.convert_bbox("xyxy")
        ins.denormalize(w, h)       # 이미 px 이면 그대로
        x0, y0, x1, y1 = ins.bboxes.T.copy()
        ins.bboxes[:] = np.stack([y0, w - x1, y1, w - x0], 1)
        return labels


class RotYOLODataset(YOLODataset):
    """학습용 사진에만 넣는다 (데이터 불러오는 프로세스에서도 이 클래스로 되살아나도록 모듈 최상위에 둔다)"""

    def build_transforms(self, hyp):
        t = super().build_transforms(hyp)
        if self.augment:
            t.insert(len(t.transforms) - 1, Rot90())
        return t


@contextlib.contextmanager
def rot90_training():
    from ultralytics.data import build
    old, build.YOLODataset = build.YOLODataset, RotYOLODataset
    try:
        yield
    finally:
        build.YOLODataset = old
