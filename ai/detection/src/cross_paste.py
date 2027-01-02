"""다른 촬영 묶음의 이물을 오려, 학습 중 사진을 불러올 때마다 배추 위에 붙인다.

이유: 잎/종이는 대부분 세 묶음(G12 · G13 · G16)에만 있어, 처음 보는 묶음에서 이름을 자주 틀린다. 같은 이물을 다른 묶음의 배추 위에서도 보게 한다.
오리는 방법 · 붙이는 방법은 src/synth_v6.py · src/online_synth.py 와 같고, 갈변은 붙이지 않는다.
"""
import random
from pathlib import Path

import cv2

from src import synth_v6
from src.online_synth import OnlineSynth


def cut_photo(job):
    """사진 한 장에서 깔끔하게 오려지는 이물 [(묶음, 사진, Class, 패치, 마스크)]"""
    img, lbl, group = job
    im, out = cv2.imread(str(img)), []
    H, W = im.shape[:2]
    for r in synth_v6.read_labels(lbl):
        if r[0] in synth_v6.OBJ_CLASSES:
            got = synth_v6.cutout(im, (float(r[1]) * W, float(r[2]) * H, float(r[3]) * W, float(r[4]) * H))
            if got:
                out.append((group, Path(img).stem, r[0], *got))
    return out


class CrossPaste(OnlineSynth):
    """objects: cut_photo 의 결과. group_of: {사진: 묶음}. 그 사진과 묶음이 다른 이물만 2개(종류는 고르게) 붙인다"""

    def __init__(self, objects, group_of, no_cabbage, prob=0.5):
        self.pool, self.group_of, self.skip = objects, group_of, frozenset(no_cabbage)
        self.prob, self.spots, self.size_px, self.srcs, self.objs = prob, 0, (0, 0), [], {}

    def eligible(self, label):
        return Path(label["im_file"]).stem in self.group_of and Path(label["im_file"]).stem not in self.skip

    def classes(self, rng):
        return rng.sample(sorted(self.objs), min(2, len(self.objs)))

    def __call__(self, label, rng=random):
        if not self.eligible(label):
            return label
        mine, self.objs = self.group_of[Path(label["im_file"]).stem], {}
        for g, _, c, p, m in self.pool:
            if g != mine:
                self.objs.setdefault(c, []).append((p, m))
        return super().__call__(label, rng)
