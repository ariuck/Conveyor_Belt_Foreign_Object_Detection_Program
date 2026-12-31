"""모델 구조를 YOLO26s 로 바꾸면 이물을 더 잘 찾는지 본다. 구조만 바꾸고 나머지는 exp066 ~ 068 과 같다. GPU 필요.

    .venv/bin/python scripts/135_yolo26_v6.py train exp393    학습 (이미 끝난 것은 건너뜀)
    .venv/bin/python scripts/135_yolo26_v6.py val             Val 로 YOLO11s 5개와 비교 → reports/yolo26_val.csv
이유: 지금까지 학습한 모델은 모두 YOLO11 이다. YOLO26 은 작은 물체의 정답 배정을 바꾼 구조라, 우리 약점(60px 미만 이물)에 맞는지 확인한다.
고르는 규칙 (결과를 보기 전에 정함, 2026-12-31). Test 는 보지 않는다:
  ① exp393 의 Val 이물 mAP50-95 가 YOLO11s 5개 중 가장 낮은 값(0.872)보다 낮으면 여기서 멈춘다
  ② 3개 평균이 YOLO11s 5개 평균(0.877)보다 0.01 이상 높고, 확신도 0.25 에서 찾은 이물 평균(506.6)이 줄지 않으면 이물 합성 단계로 넘어간다
"""
import csv
import importlib.util
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
argv, sys.argv = sys.argv, sys.argv[:1]

START = "yolo26s.pt"
RUNS = {"exp393": ("exp393_v6_yolo26s_seed123", 123), "exp394": ("exp394_v6_yolo26s_seed7", 7), "exp395": ("exp395_v6_yolo26s_seed42", 42)}
CONTROL = ["exp066_v6_s_imgsz2240_aug_seed123", "exp067_v6_s_imgsz2240_aug_seed7", "exp068_v6_s_imgsz2240_aug",
           "exp077_v6_s_imgsz2240_aug_seed1", "exp078_v6_s_imgsz2240_aug_seed2"]


def weight(name):
    """학습한 폴더에 없으면 저장소에 올린 가중치를 쓴다"""
    run = ROOT / f"runs/{name}/weights/best.pt"
    return run if run.is_file() else ROOT / f"models/history/kimchi_v6/{name}.pt"


def train(keys):
    from src.train_detector import train_detector
    if not Path(START).is_file():
        sys.exit(f"{START} 가 없습니다. Ultralytics assets v8.4.0 에서 받아 ai/detection/ 에 두세요.")
    for k in keys:
        name, seed = RUNS[k]
        if weight(name).is_file():
            print("이미 있음:", name)
            continue
        train_detector(START, "configs/dataset_v6.yaml", epochs=50, imgsz=2240, batch=2, seed=seed, project=str(ROOT / "runs"), name=name,
                       hsv_v=0.6, flipud=0.5)


def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def predict(B, name):
    """Val 예측을 저장하고 돌려준다. 이미 있으면 그대로 쓴다"""
    import cv2
    old = [f for f in (B.CACHE / f"fo_{name}.pkl", B.CACHE / f"all_{name}.pkl", B.CACHE / f"val_{name}.pkl") if f.exists()]
    if old:
        return pickle.load(open(old[0], "rb"))["pred"]
    from src.ensemble import EnsembleDetector
    det = EnsembleDetector([weight(name)], 2240, ["none"])
    out = {("val", p.stem): det.predict_raw(cv2.imread(str(p))) for p in B.photos("val")}
    pickle.dump({"pred": out}, open(B.CACHE / f"val_{name}.pkl", "wb"))
    return out


def val():
    """이물 5종 Val 점수. 정답과 채점은 scripts/70 · 131 과 같다"""
    import numpy as np
    B = load("m131", "131_rescore_all_models.py").B
    ap, G, rows = B.load_ap(), {k: v for k, v in B.truth().items() if k[0] == "val"}, []
    done = [n for n, _ in RUNS.values() if weight(n).is_file()]
    for name in CONTROL + done:
        P = {k: tuple(map(np.asarray, v)) for k, v in predict(B, name).items() if k[0] == "val"}
        A = {}
        for c, t in B.CLS.items():
            p = [(P[k][0][P[k][2] == c].astype(np.float32), P[k][1][P[k][2] == c]) for k in G]
            g = [G[k][0][G[k][1] == c].astype(np.float32) for k in G]
            A[t] = ap.ap(ap.hits(p, g), p, g)[0]
        n = hit = wrong = small = small_n = 0
        for k, (gb, _) in G.items():
            b, s, _c = B.one_name(*P[k])
            f = B.found(b[s >= 0.25], gb)
            tiny = (gb[:, 2:] - gb[:, :2]).max(1) < 60 if len(gb) else np.zeros(0, bool)
            n, hit, wrong = n + len(gb), hit + int((f >= 0).sum()), wrong + int((f < 0).sum())
            small, small_n = small + int(tiny[f[f >= 0]].sum()), small_n + int(tiny.sum())
        rows.append({"모델": name, "구조": "YOLO26s" if name in done else "YOLO11s", "이물 mAP50-95": round(float(np.mean(list(A.values()))), 4),
                     **{t: round(float(v), 4) for t, v in A.items()}, "찾음": hit, "틀린 표시": wrong, "60px 미만": f"{small}/{small_n}", "이물 수": n})
    for r in rows:
        print(*r.values(), sep=" | ")
    for t in ("YOLO11s", "YOLO26s"):
        x = [r for r in rows if r["구조"] == t]
        if x:
            print(t, len(x), "개 평균", *(round(float(np.mean([r[k] for r in x])), 4) for k in ("이물 mAP50-95", "찾음", "틀린 표시")))
    if done:
        with open(ROOT / "reports/yolo26_val.csv", "w", encoding="utf-8-sig", newline="") as h:
            w = csv.DictWriter(h, rows[0], lineterminator="\n")
            w.writeheader(), w.writerows(rows)


if __name__ == "__main__":
    if argv[1:2] == ["train"] and argv[2:]:
        train(argv[2:])
    elif argv[1:] == ["val"]:
        val()
    else:
        sys.exit(__doc__)
