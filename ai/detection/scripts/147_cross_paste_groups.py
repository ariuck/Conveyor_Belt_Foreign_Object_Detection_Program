"""exp409 ~ 413: 다른 촬영 묶음의 이물을 오려 붙여 학습하면 처음 보는 묶음에서 나아지는지, 촬영 묶음을 바꿔 가며 5번 학습해 비교한다. GPU 필요.

    .venv/bin/python scripts/147_cross_paste_groups.py objects | train | score
대조군은 이미 학습한 exp397 ~ 401 이다 (scripts/138). 사진 · 구조 · 2240 · 50 epoch · seed 123 · 학습 횟수가 모두 같고, 이물 붙이기만 다르다.
이유: 잎/종이 718개 중 556개가 세 묶음(G12 · G13 · G16)에 있다. 한 묶음에만 있던 이물은 배경까지 함께 외워 이름을 틀리기 쉽다.
붙이는 것: 그 조의 학습 사진에서 오린 이물만 쓴다. 배추가 있는 사진의 절반에, 그 사진과 다른 묶음의 이물 2개(종류는 고르게)를 불러올 때마다 새로 붙인다 (src/cross_paste.py)
정한 것 (결과를 보기 전, 2027-01-02). Test 는 읽지 않는다:
  ① 2조 · 3조부터 학습한다. 두 조가 모두 낮아지면 나머지는 학습하지 않는다
  ② 채택 기준은 scripts/145 와 같다: 5개 조 평균 +0.5%p 이상 · 낮아진 조 1개 이하 · 찾은 이물 2,993개 이상 · 틀린 표시 325곳 이하 · 사진을 다시 뽑아 90% 이상에서 높음
  ③ 통과하면 같은 방법으로 서비스용 모델을 새로 학습해 공식 Val 로 다시 확인한다
결과: 평균 78.62 → 81.05%, 다시 뽑아도 높은 비율 100%, 찾은 이물 2,998 → 3,015개, 틀린 표시 325 → 310곳. 1조 · 5조가 1.0 · 1.3%p 낮아져 (1개 이하) ② 미달.
     한 번씩만 학습한 비교라 seed 를 바꿔 대조군과 함께 다시 학습한다 (scripts/148)
"""
import contextlib
import importlib.util
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
argv, sys.argv = sys.argv, sys.argv[:1]
s = importlib.util.spec_from_file_location("m145", ROOT / "scripts/145_rot90_groups.py")
m145 = importlib.util.module_from_spec(s)
s.loader.exec_module(m145)
from src.cross_paste import CrossPaste, cut_photo  # noqa: E402

cv, OUT, ORDER, KEY = m145.cv, m145.OUT, m145.ORDER, m145.KEY
SAVE = OUT / "objects.pkl"


def objects():
    jobs = [(cv.SRC / f"images/{split}/{stem}.jpg", cv.SRC / f"labels/{split}/{stem}.txt", g) for stem, g, split, _ in cv.photos()]
    with Pool(12) as p:
        out = [o for got in p.imap(cut_photo, jobs, 8) for o in got]
    pickle.dump(out, open(SAVE, "wb"))
    print("오린 이물", {t: sum(o[2] == str(c) for o in out) for c, t in cv.CLS.items()})


def paster(k, prob=0.5):
    """k 조의 학습 사진에서 오린 이물만 쓴다"""
    of = cv.fold_of()
    groups = {stem: g for stem, g, *_ in cv.photos() if of[stem] != str(k)}
    pool = [o for o in pickle.load(open(SAVE, "rb")) if o[1] in groups]
    return CrossPaste(pool, groups, [n for n, g in groups.items() if g == "G17"], prob)


@contextlib.contextmanager
def paste_training(synth):
    from ultralytics.models.yolo.detect import train as det
    from src.online_synth import SynthYOLODataset
    old = det.DetectionTrainer.build_dataset

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = old(self, img_path, mode, batch)
        if mode == "train":
            ds.__class__, ds.synth = SynthYOLODataset, synth
        return ds

    det.DetectionTrainer.build_dataset = build_dataset
    try:
        yield
    finally:
        det.DetectionTrainer.build_dataset = old


def fit(name, k, save, seed, synth=None):
    """k 조를 빼고 학습한 뒤 k 조의 예측을 저장한다. synth 가 없으면 대조군"""
    import cv2
    import torch
    from src.ensemble import EnsembleDetector
    from src.train_detector import train_detector
    if save.exists():
        return
    if not (ROOT / f"runs/{name}/done.txt").exists():
        with paste_training(synth) if synth else contextlib.nullcontext():
            train_detector("yolo11s.pt", str(cv.build(k) / "data.yaml"), epochs=50, imgsz=2240, batch=2, seed=seed, project=str(ROOT / "runs"), name=name,
                           hsv_v=0.6, flipud=0.5, plots=False)
        (ROOT / f"runs/{name}/done.txt").write_text("50 epoch\n")
    torch.cuda.empty_cache()
    det = EnsembleDetector([ROOT / f"runs/{name}/weights/last.pt"], 2240, ["none"])
    pickle.dump({p.stem: det.predict_raw(cv2.imread(str(p))) for p in sorted((OUT / f"fold{k}/images/val").glob("*.jpg"))}, open(save, "wb"))
    del det
    torch.cuda.empty_cache()


def report(name, k, new, old="pred"):
    """한 조의 결과를 한 줄로 찍고, 낮아졌으면 True"""
    a, b = (r for r, _ in m145.compare(k, new=new, old=old))
    print(f"끝: {name} | 이물 4종 {a[KEY]:.4f} → {b[KEY]:.4f} | 찾음 {a['찾음']} → {b['찾음']} | 이름 {a['이름까지 맞음']} → {b['이름까지 맞음']} | 틀린 표시 {a['틀린 표시']} → {b['틀린 표시']}", flush=True)
    return b[KEY] < a[KEY]


def train():
    low = 0
    for i, k in enumerate(ORDER):
        name = f"exp{408 + k}_v10_cv{k}_paste_seed123"
        fit(name, k, OUT / f"paste_{k}.pkl", 123, paster(k))
        low += report(name, k, "paste_")
        if i == 1 and low == 2:
            print("2조 · 3조가 모두 낮아져 멈춘다 (정한 것 ①)")
            return


def score():
    m145.score("paste_", "이물 붙이기", "paste_groups.csv")


if __name__ == "__main__":
    if argv[1:] in (["objects"], ["train"], ["score"]):
        globals()[argv[1]]()
    else:
        sys.exit(__doc__)
