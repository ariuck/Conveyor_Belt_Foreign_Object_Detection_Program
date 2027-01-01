"""갈변을 하나하나 찾는 대신 "이 사진에 갈변이 얼마나 많은가"로 쓸 수 있는지 잰다 (Exp 18). 학습 없음, 저장한 예측만 쓴다 (CPU).

    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/141_browning_amount.py    → reports/06_browning/amount.csv
이유: 사람끼리도 점 하나하나의 답은 갈리지만(5명의 답이 모두 같은 곳은 58%), 많고 적음은 덜 갈릴 수 있다. 관리자에게는 "갈변이 많은 배추부터 보기"가 더 쓸모 있다.
정답: Test 81장, 사람이 단 갈변만 (5명 다수결 + 원래 라벨). AI 가 단 라벨은 모델에 유리해 쓰지 않는다.
비교: 모델이 표시한 개수 · 넓이 / 모델 없이 갈색 픽셀만 센 값
기준 (결과를 보기 전에 정함, 2027-01-01): 순위 상관이 0.7 이상이고 색만 센 값보다 0.1 이상 높으면 "많은 순서로 보기" 후보로 둔다.
함께 재는 것 → reports/06_browning/loose_match.csv: 놓친 갈변이 자리를 못 찾은 것인지, 네모 크기만 다른 것인지. 세는 방법을 느슨하게 바꿔 본다.
확신도 기준 0.2 는 Val 에서 이미 정한 값이다. Test 는 확인에만 쓰고 여기서 기준을 고르지 않는다.
"""
import csv
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("m109", ROOT / "scripts/109_reviewed_labels_v11.py")
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)


def rank(v):
    """같은 값은 평균 순위"""
    v = np.asarray(v, float)
    return np.array([(v < x).sum() + ((v == x).sum() - 1) / 2 for x in v])


def corr(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def brown_pixels(im):
    """배추(채도 있는 곳) 안에서 어둡고 붉은 쪽인 픽셀의 비율. 기준은 모델 결과와 맞춰 보지 않고 정했다"""
    im = cv2.resize(im, (1616, 901), interpolation=cv2.INTER_AREA)
    L, a, b = (cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(int)[..., i] for i in range(3))
    cab = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 1] > 50
    return float((cab & (L < 130) & (a > 130) & (b > 138)).sum() / max(cab.sum(), 1))


def main(thr=.2):
    t = m.load("m101", "101_score_faint_v11.py")
    b = t.b
    new = [f"exp{361 + i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
    t.NEED[:] = new
    stems, P = t.predict("test")
    Q = b.fuse([P[n] for n in new], .7)
    rows = [r for r in t.rows("manifests/kimchi_v11/browning_reviewed.csv") if r["split"] == "test" and not r["source"].startswith("AI")]
    size = lambda X: float(((X[:, 2] - X[:, 0]) * (X[:, 3] - X[:, 1])).sum()) if len(X) else 0.  # noqa: E731
    G = [t.arr([t.xy(r) for r in rows if r["stem"] == k]) for k in stems]
    K = [np.asarray(x)[np.asarray(c) >= thr].reshape(-1, 4) for x, c in Q]
    color = [brown_pixels(cv2.imread(str(ROOT / f"data/yolo_v10/images/test/{k}.jpg"))) for k in stems]
    human = {"개수": [len(g) for g in G], "넓이": [size(g) for g in G]}
    model = {"모델 표시 개수": [len(x) for x in K], "모델 표시 넓이": [size(x) for x in K], "색만 (모델 없음)": color}
    print(len(stems), "장, 사람이 단 갈변", sum(human["개수"]), "· 모델 표시", sum(model["모델 표시 개수"]))
    rng, out = np.random.default_rng(0), []
    for h, y in human.items():
        for name, x in model.items():
            x, y = np.array(x), np.array(y)
            bs = [corr(x[i], y[i]) for i in rng.integers(0, len(y), (1000, len(y)))]
            top = set(np.argsort(-y, kind="stable")[:20]) & set(np.argsort(-x, kind="stable")[:20])
            out.append({"사람이 단 갈변": h, "비교한 값": name, "순위 상관": round(corr(x, y), 3), "95% 아래": round(np.percentile(bs, 2.5), 3),
                        "95% 위": round(np.percentile(bs, 97.5), 3), "많은 20장 중 겹치는 사진": len(top)})
            print(*out[-1].values(), sep=" | ")
    m.save(ROOT / "reports/06_browning/amount.csv", out)
    loose(t, stems, Q)


def loose(t, stems, Q):
    """같은 갈변을 찾았다고 보는 방법을 바꿔 센다. 마지막 칸은 표시를 80px 옮겨 우연히 맞는 수다"""
    rows, R = [r for r in t.rows("manifests/kimchi_v11/browning_reviewed.csv") if r["split"] == "test"], []
    for k, (x, c) in zip(stems, Q):
        g, x, c = [r for r in rows if r["stem"] == k], np.asarray(x, float).reshape(-1, 4), np.asarray(c)
        if not g:
            continue
        G = np.array([t.xy(r) for r in g], float)
        L, v, mid = (G[:, 2:] - G[:, :2]).max(1), t.iou(x, G), lambda b: (b[:, :2] + b[:, 2:]) / 2  # noqa: E731
        inside = lambda s_: np.abs(mid(x)[:, None] + s_ - mid(G)[None]).max(2) <= np.maximum(L / 2, 5)  # noqa: B023, E731
        for j, r in enumerate(g):
            R.append([r["source"] if r["source"].startswith("AI") else "사람", *(bool((h[:, j] & (c >= q)).any())
                      for h, q in ((v >= .5, .2), (v >= .3, .2), (inside(0), .2), (inside(0), .05), (inside(80), .2)))])
    out = []
    for who in ("사람", "AI 갈변", "AI 애매"):
        a = np.array([r[1:] for r in R if r[0] == who], int)
        out.append({"라벨을 단 쪽": who, "갈변": len(a), **dict(zip(("네모가 절반 겹침 (지금 기준)", "네모가 30% 겹침", "표시 중심이 갈변 안", "표시 중심이 갈변 안, 확신도 0.05", "우연히 맞는 수"), a.sum(0).tolist()))})
        print(*out[-1].values(), sep=" | ")
    m.save(ROOT / "reports/06_browning/loose_match.csv", out)


if __name__ == "__main__":
    main()
