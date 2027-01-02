"""exp404 ~ 408: 학습 사진을 90도씩 돌리면 처음 보는 촬영 묶음에서 나아지는지, 촬영 묶음을 바꿔 가며 5번 학습해 비교한다. GPU 필요.

    .venv/bin/python scripts/145_rot90_groups.py train | score
대조군은 이미 학습한 exp397 ~ 401 이다 (scripts/138). 사진 · 구조 · 2240 · 50 epoch · seed 123 이 모두 같고, 90도 회전(확률 0.5, src/rot90.py)만 다르다.
이유: 이물은 벨트 위에 아무 방향으로나 놓이는데 지금 학습은 좌우 · 상하 뒤집기만 쓴다. 회전은 해 본 적이 없다.
정한 것 (결과를 보기 전, 2027-01-01). Test 는 읽지 않는다:
  ① 2조 · 3조부터 학습한다 (이름을 가장 많이 틀린 조). 두 조가 모두 낮아지면 나머지는 학습하지 않는다
  ② 채택 기준은 scripts/144 와 같다: 5개 조 평균 +0.5%p 이상 · 낮아진 조 1개 이하 · 찾은 이물 2,993개 이상 · 틀린 표시 325곳 이하.
     여기에 사진을 1,000번 다시 뽑아 90% 이상에서 높을 것을 더한다 (한 번씩만 학습한 비교라 우연을 걸러야 한다)
  ③ 통과하면 같은 방법으로 서비스용 모델을 새로 학습해 공식 Val 로 다시 확인한다
결과: 평균 78.62 → 80.61%, 낮아진 조 1개, 다시 뽑아도 높은 비율 100%, 찾은 이물 2,998 → 3,003개. 틀린 표시가 325 → 339곳이라 ② 미달.
     서비스용 모델은 다시 학습하지 않는다
"""
import csv
import importlib.util
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
argv, sys.argv = sys.argv, sys.argv[:1]
s = importlib.util.spec_from_file_location("g144", ROOT / "scripts/144_unseen_groups.py")
g = importlib.util.module_from_spec(s)
s.loader.exec_module(g)
cv, OUT, ORDER, KEY = g.cv, g.OUT, (2, 3, 1, 4, 5), "이물 4종 mAP50-95"


def compare(k, boot=0, new="rot90_", old="pred"):
    """k 조의 (대조군, 새 학습) 점수와, 사진을 다시 뽑은 점수"""
    m = g.load("m130", "130_jetson_lite.py")
    B, ap = m.B, m.B.load_ap()
    T = {a[1]: v for a, v in B.truth().items()}
    out = []
    for f in (old, new):
        P = {n: tuple(map(np.asarray, v)) for n, v in pickle.load(open(OUT / f"{f}{k}.pkl", "rb")).items()}
        G = {n: T[n] if n in T else cv.truth(n) for n in P}
        r, D = cv.measure(B, ap, P, G), []
        for c in cv.CLS:
            p = [(P[n][0][P[n][2] == c].astype(np.float32), P[n][1][P[n][2] == c]) for n in G]
            t = [G[n][0][G[n][1] == c].astype(np.float32) for n in G]
            D.append((ap.hits(p, t), p, t))
        rng = np.random.default_rng(0)
        one = lambda d, o: ap.ap(*([x[i] for i in o] for x in d))[0] if sum(len(d[2][i]) for i in o) else np.nan  # noqa: E731
        out.append((r, np.array([np.nanmean([one(d, o) for d in D]) for o in (rng.integers(0, len(G), len(G)) for _ in range(boot))])))
    return out


def train():
    import cv2
    import torch
    from src.ensemble import EnsembleDetector
    from src.rot90 import rot90_training
    from src.train_detector import train_detector
    low = 0
    for i, k in enumerate(ORDER):
        name, save = f"exp{403 + k}_v10_cv{k}_rot90_seed123", OUT / f"rot90_{k}.pkl"
        if not save.exists():
            if not (ROOT / f"runs/{name}/done.txt").exists():
                with rot90_training():
                    train_detector("yolo11s.pt", str(cv.build(k) / "data.yaml"), epochs=50, imgsz=2240, batch=2, seed=123, project=str(ROOT / "runs"), name=name,
                                   hsv_v=0.6, flipud=0.5, plots=False)
                (ROOT / f"runs/{name}/done.txt").write_text("50 epoch\n")
            torch.cuda.empty_cache()
            det = EnsembleDetector([ROOT / f"runs/{name}/weights/last.pt"], 2240, ["none"])
            pickle.dump({p.stem: det.predict_raw(cv2.imread(str(p))) for p in sorted((OUT / f"fold{k}/images/val").glob("*.jpg"))}, open(save, "wb"))
            del det
            torch.cuda.empty_cache()
        a, b = (r for r, _ in compare(k))
        low += b[KEY] < a[KEY]
        print(f"끝: {name} | 이물 4종 {a[KEY]:.4f} → {b[KEY]:.4f} | 찾음 {a['찾음']} → {b['찾음']} | 이름 {a['이름까지 맞음']} → {b['이름까지 맞음']} | 틀린 표시 {a['틀린 표시']} → {b['틀린 표시']}", flush=True)
        if i == 1 and low == 2:
            print("2조 · 3조가 모두 낮아져 멈춘다 (정한 것 ①)")
            return


def score(new="rot90_", title="90도 회전", save="rot90_groups.csv", old="pred"):
    rows, S = [], []
    for k in sorted(ORDER):
        if (OUT / f"{new}{k}.pkl").exists():
            (a, sa), (b, sb) = compare(k, 1000, new, old)
            rows += [{"조": k, "학습": "대조군", **a}, {"조": k, "학습": title, **b}]
            S.append(sb - sa)
    for r in rows:
        print(*r.values(), sep=" | ")
    with open(ROOT / "reports" / save, "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, rows[0], lineterminator="\n")
        w.writeheader(), w.writerows(rows)
    a, b = rows[::2], rows[1::2]
    d, tot = [y[KEY] - x[KEY] for x, y in zip(a, b)], lambda q, z: sum(r[z] for r in q)
    print(f"평균 {np.mean([r[KEY] for r in a]):.4f} → {np.mean([r[KEY] for r in b]):.4f} · 낮아진 조 {sum(x < 0 for x in d)} · 다시 뽑아도 높은 비율 {(np.mean(S, 0) > 0).mean():.1%}")
    print(*(f"{z} {tot(a, z)} → {tot(b, z)}" for z in ("찾음", "이름까지 맞음", "틀린 표시")), sep=" · ")
    if len(a) == cv.K:
        print("기준:", "통과" if np.mean(d) >= .005 and sum(x < 0 for x in d) <= 1 and tot(b, "찾음") >= tot(a, "찾음") - 5 and tot(b, "틀린 표시") <= tot(a, "틀린 표시") and (np.mean(S, 0) > 0).mean() >= .9 else "미달")


if __name__ == "__main__":
    if argv[1:] in (["train"], ["score"]):
        globals()[argv[1]]()
    else:
        sys.exit(__doc__)
