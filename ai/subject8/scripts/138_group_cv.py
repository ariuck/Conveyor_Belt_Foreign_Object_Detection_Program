"""촬영 묶음을 바꿔 가며 5번 학습 · 채점해, 이물 점수가 촬영 묶음에 따라 얼마나 달라지는지 잰다. GPU 필요.

    .venv/bin/python scripts/138_group_cv.py folds     묶음을 5개로 나눔 → manifests/group_cv.csv
    .venv/bin/python scripts/138_group_cv.py train     5번 학습하고 바로 예측 저장 (끝난 것은 건너뜀)
    .venv/bin/python scripts/138_group_cv.py score     점수 → reports/group_cv.csv
이유: Val 104장 · Test 81장은 촬영 묶음 몇 개뿐이라, 점수가 그 묶음에서만 나온 값인지 알 수 없다.
정한 것 (결과를 보기 전, 2026-12-31). 모델을 고르거나 점수를 올리는 실험이 아니다:
  ① 같은 촬영 묶음의 사진은 학습과 채점에 나눠 넣지 않는다
  ② G17(배추 없는 이물 사진)과 G00(파/고추가 거의 이 묶음에만 있음)은 항상 학습에만 쓴다. 그래서 파/고추는 채점하지 않고 이물 4종만 잰다
  ③ 채점 사진으로 가장 좋은 epoch 을 고르지 않고 마지막 epoch(last.pt)을 쓴다. 확신도 기준은 서비스와 같은 0.25
  ④ 학습 조건은 exp066 과 같다 (YOLO11s · 2240 · 50 epoch · seed 123). 모델 1개라 여러 개를 합친 최종 모델보다 낮게 나온다
  ⑤ Bridge 56장은 읽지 않는다. Test 사진도 학습에 들어가므로 이 모델 5개는 서비스에 쓰지 않는다
점수를 본 뒤 까닭을 알려고 더 센 것: 찾은 것 중 이름까지 맞은 수, 틀린 표시 중 갈변 라벨과 겹치는(IoU 0.5 이상) 수. 점수 계산은 바꾸지 않았다
"""
import csv
import importlib.util
import os
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
argv, sys.argv = sys.argv, sys.argv[:1]

K, SRC, OUT, LIST = 5, ROOT / "data/yolo_v10", ROOT / "data/group_cv", ROOT / "manifests/group_cv.csv"
TRAIN_ONLY = ("G00", "G17")
CLS = {0: "잎/종이", 1: "플라스틱", 2: "나뭇가지", 3: "벌레"}
NAMES = ["leaf_paper", "plastic_stone_metal", "branch", "insect", "rubber_glove_unused", "disease_browning", "green_onion_pepper"]
RUN = "exp{}_v10_cv{}_seed123"      # exp397 ~ 401


def photos():
    """[(stem, 묶음, 지금 나눔, Class 별 개수)]. Bridge 는 빼고 읽는다"""
    out = []
    for r in csv.DictReader(open(ROOT / "manifests/split_manifest_v6.csv", encoding="utf-8-sig")):
        if r["split"] in ("train", "val", "test"):
            stem = Path(r["이미지 파일명"]).stem
            y = [int(line.split()[0]) for line in (SRC / f"labels/{r['split']}/{stem}.txt").read_text().splitlines() if line.strip()]
            out.append((stem, r["capture_group"], r["split"], np.array([1] + [y.count(c) for c in CLS])))
    return out


def folds():
    """사진 수와 이물 4종 개수가 가장 고르게 나뉘는 조합을 찾는다"""
    P = photos()
    names = sorted({g for _, g, *_ in P} - set(TRAIN_ONLY))
    X = np.array([sum(c for _, g, _, c in P if g == n) for n in names], float)
    share, rng, best = X / X.sum(0), np.random.default_rng(0), (9e9, None)
    for _ in range(200000):
        a = rng.integers(0, K, len(names))
        s = np.zeros((K, X.shape[1]))
        np.add.at(s, a, share)
        d = ((s - 1 / K) ** 2).sum()
        if d < best[0]:
            best = d, a
    of = dict(zip(names, best[1] + 1))
    with open(LIST, "w", encoding="utf-8-sig", newline="") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(["사진", "촬영 묶음", "채점하는 조"])
        w.writerows([s, g, of.get(g, "학습만")] for s, g, *_ in P)
    for k in range(1, K + 1):
        m = [n for n in names if of[n] == k]
        print(k, m, dict(zip(["사진", *CLS.values()], X[[names.index(n) for n in m]].sum(0).astype(int).tolist())))


def fold_of():
    return {r["사진"]: r["채점하는 조"] for r in csv.DictReader(open(LIST, encoding="utf-8-sig"))}


def build(k):
    of, d = fold_of(), OUT / f"fold{k}"
    if not d.exists():
        for stem, _, split, _ in photos():
            to = "val" if of[stem] == str(k) else "train"
            for kind, ext in (("images", "jpg"), ("labels", "txt")):
                (d / kind / to).mkdir(parents=True, exist_ok=True)
                os.link(SRC / kind / split / f"{stem}.{ext}", d / kind / to / f"{stem}.{ext}") if ext == "jpg" else \
                    shutil.copy2(SRC / kind / split / f"{stem}.{ext}", d / kind / to / f"{stem}.{ext}")
        (d / "data.yaml").write_text(f"path: {d}\ntrain: images/train\nval: images/val\nnames: {NAMES}\n", encoding="utf-8")
    return d


def train():
    import cv2
    import torch
    from src.ensemble import EnsembleDetector
    from src.train_detector import train_detector
    for k in range(1, K + 1):
        name, d = RUN.format(396 + k, k), build(k)
        last, save = ROOT / f"runs/{name}/weights/last.pt", OUT / f"pred{k}.pkl"
        if save.exists():
            print("이미 있음:", name)
            continue
        if not (ROOT / f"runs/{name}/done.txt").exists():
            train_detector("yolo11s.pt", str(d / "data.yaml"), epochs=50, imgsz=2240, batch=2, seed=123, project=str(ROOT / "runs"), name=name,
                           hsv_v=0.6, flipud=0.5, plots=False)
            (ROOT / f"runs/{name}/done.txt").write_text("50 epoch\n")
        torch.cuda.empty_cache()
        det = EnsembleDetector([last], 2240, ["none"])
        out = {p.stem: det.predict_raw(cv2.imread(str(p))) for p in sorted((d / "images/val").glob("*.jpg"))}
        pickle.dump(out, open(save, "wb"))
        del det
        torch.cuda.empty_cache()
        print("끝:", name, len(out), "장", flush=True)


def score():
    s = importlib.util.spec_from_file_location("m130", ROOT / "scripts/130_jetson_lite.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    B, ap, rows = m.B, m.B.load_ap(), []
    T = {k[1]: v for k, v in B.truth().items()}
    for k in range(1, K + 1):
        f = OUT / f"pred{k}.pkl"
        if not f.exists():
            continue
        P = {n: tuple(map(np.asarray, v)) for n, v in pickle.load(open(f, "rb")).items()}
        G = {n: truth(n) if n not in T else T[n] for n in P}
        rows.append({"조": k, "사진": len(P), **measure(B, ap, P, G)})
    for r in rows:
        print(*r.values(), sep=" | ")
    with open(ROOT / "reports/group_cv.csv", "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, rows[0], lineterminator="\n")
        w.writeheader(), w.writerows(rows)
    v = np.array([r["이물 4종 mAP50-95"] for r in rows])
    print(f"평균 {v.mean():.4f} · 가장 낮음 {v.min():.4f} · 가장 높음 {v.max():.4f}")


def truth(stem, brown=False):
    """v10 라벨 → (박스 px, Class). Train 사진은 채점용 정답 파일이 없어 라벨에서 바로 읽는다. brown = 갈변만"""
    f = next(SRC.glob(f"labels/*/{stem}.txt"))
    a = np.array([line.split()[:5] for line in f.read_text().splitlines() if line.strip()], float).reshape(-1, 5)
    a = a[(a[:, 0] == 5) == brown]
    c, wh = a[:, 1:3] * (4848, 2704), a[:, 3:5] * (4848, 2704)
    return np.hstack([c - wh / 2, c + wh / 2]).astype(np.float32), a[:, 0].astype(int)


def measure(B, ap, P, G):
    A = {}
    for c, t in CLS.items():
        p = [(P[n][0][P[n][2] == c].astype(np.float32), P[n][1][P[n][2] == c]) for n in G]
        g = [G[n][0][G[n][1] == c].astype(np.float32) for n in G]
        A[t] = float(ap.ap(ap.hits(p, g), p, g)[0])
    n = hit = name = wrong = brown = 0
    for k, (g, gc) in G.items():
        b, s, c = B.one_name(*P[k])
        b, c = b[s >= 0.25], c[s >= 0.25]
        f = B.found(b, g)
        n, hit, wrong = n + len(g), hit + int((f >= 0).sum()), wrong + int((f < 0).sum())
        name += int((gc[f[f >= 0]] == c[f >= 0]).sum())
        d = truth(k, brown=True)[0]
        brown += int((B.iou(b[f < 0], d).max(1) >= 0.5).sum()) if len(d) and (f < 0).any() else 0
    return {"이물 4종 mAP50-95": round(float(np.mean(list(A.values()))), 4), **{t: round(v, 4) for t, v in A.items()}, "이물 수": n, "찾음": hit, "이름까지 맞음": name,
            "틀린 표시": wrong, "틀린 표시 중 갈변 자리": brown}


if __name__ == "__main__":
    if argv[1:] in (["folds"], ["train"], ["score"]):
        globals()[argv[1]]()
    else:
        sys.exit(__doc__)
