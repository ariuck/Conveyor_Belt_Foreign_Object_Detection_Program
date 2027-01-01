"""조명 색에 약한 것을 원본 점수를 잃지 않고 고칠 수 있는지 잰다. 학습 없음, Val 만 쓴다 (Exp 19).

    .venv/bin/python scripts/143_color_and_mix.py range     Train 659장의 색 범위 (CPU)
    .venv/bin/python scripts/143_color_and_mix.py run       → reports/color_and_mix_val.csv (GPU, 약 5분)
    .venv/bin/python scripts/143_color_and_mix.py camera <폴더>   실제 카메라로 찍은 인쇄 사진에서 비교 → reports/color_fix_camera.csv
이유: 나쁜 사진으로 이어 학습한 exp403 은 노란 조명에서 찾은 이물이 279 → 487개로 늘었지만, 원본에서 508 → 499개로 줄어 쓰지 않았다 (scripts/142).
방법 A. 가중치 섞기: exp268 과 exp403 의 가중치를 0.7:0.3 · 0.5:0.5 · 0.3:0.7 로 평균한다. 추론 시간은 그대로다
방법 B. 색 맞춤: 사진 평균의 빨강/초록 · 파랑/초록이 Train 범위를 벗어날 때만 가까운 쪽 끝으로 맞춘다. 범위 안의 사진은 한 픽셀도 바꾸지 않는다
채택 기준 (결과를 보기 전에 정함, 2027-01-01). exp268 과 비교해 모두 만족할 때만 후보로 둔다:
  ① 원본에서 찾은 이물이 3개 넘게 줄지 않고, 틀린 표시가 5곳 넘게 늘지 않고, mAP50-95 가 0.5%p 넘게 떨어지지 않는다
  ② A 는 움직임 가로 15px · 노란 조명 · 푸른 조명, B 는 노란 조명 · 푸른 조명 · 다흥 카메라 색에서 모두
     찾은 이물이 30개 이상 늘고 틀린 표시가 5곳 넘게 늘지 않는다
  A 에서 둘 이상이 만족하면 exp268 의 비율이 큰 쪽을 쓴다 (원본 점수를 덜 건드린다)
결과: A 는 원본에서 찾은 이물이 4 ~ 7개 줄어 ① 미달. B 는 노란 조명의 틀린 표시가 2 → 9곳이라 ② 미달이고,
  실제 카메라로 찍은 인쇄 사진에서는 찾은 이물이 47 → 29개(59개 중)로 줄었다. 둘 다 쓰지 않는다.
한계: 색을 바꾼 사진은 평균 색을 일정하게 곱해 만든 것이라 방법 B 에 유리하다. 실제 조명으로 찍은 사진에서 다시 확인해야 한다.
"""
import importlib.util
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
argv, sys.argv = sys.argv, sys.argv[:1]
s = importlib.util.spec_from_file_location("t140", ROOT / "scripts/140_line_conditions.py")
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
B, CACHE = m.B, m.B.CACHE
RANGE = ROOT / "reports/train_color_range.json"
USE = ["원본", "움직임 가로 15px", "노란 조명", "푸른 조명", "다흥 카메라 색", "빛 1.5배"]
MIX = {"섞기 0.7:0.3": .3, "섞기 0.5:0.5": .5, "섞기 0.3:0.7": .7}


def ratio(im):
    b, g, r = im[::8, ::8].reshape(-1, 3).astype(float).mean(0)
    return r / g, b / g


def color_range():
    fs = sorted((ROOT / "data/yolo_v10/images/train").glob("*.jpg"))
    with ThreadPoolExecutor(6) as ex:
        a = np.array(list(ex.map(lambda f: ratio(cv2.imread(str(f))), fs)))
    d = {"사진": len(fs), "빨강/초록": [round(float(v), 4) for v in (a[:, 0].min(), a[:, 0].max())],
         "파랑/초록": [round(float(v), 4) for v in (a[:, 1].min(), a[:, 1].max())]}
    RANGE.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(d)


def fix_color(im, lim):
    """Train 범위를 벗어난 색만 범위 끝으로 옮긴다"""
    now = ratio(im)
    gain = [np.clip(v, *lim[k]) / v for v, k in zip(now, ("빨강/초록", "파랑/초록"))]
    if gain == [1, 1]:
        return im
    return np.clip(im * np.array([gain[1], 1, gain[0]], np.float32), 0, 255).astype(np.uint8)


def mixed(w):
    """두 모델의 가중치를 (1-w):w 로 평균한 파일"""
    import torch
    from src import registry
    out = CACHE / f"mix_{w}.pt"
    a = torch.load(ROOT / "models/final/service_single.pt", map_location="cpu", weights_only=False)
    b = torch.load(registry.find_weight("exp403_v10_from268_line_seed7"), map_location="cpu", weights_only=False)
    x, y = a["model"].float().state_dict(), b["model"].float().state_dict()
    assert x.keys() == y.keys()
    a["model"].load_state_dict({k: (1 - w) * v + w * y[k] if v.is_floating_point() else v for k, v in x.items()})
    torch.save(a, out)
    return out


def run():
    from src.ensemble import EnsembleDetector
    lim, ps, G, ap = json.loads(RANGE.read_text(encoding="utf-8")), B.photos("val"), m.L.val_truth(), B.load_ap()
    file = CACHE / "color_and_mix.pkl"
    if not file.exists():
        D = {n: EnsembleDetector([mixed(w)], 2240, ["none"]) for n, w in MIX.items()}
        one = EnsembleDetector([ROOT / "models/final/service_single.pt"], 2240, ["none"])
        P, same = {(n, c): {} for n in [*MIX, "색 맞춤"] for c in USE}, 0

        def make(p):
            im = cv2.imread(str(p))
            return p.stem, [(c, x, fix_color(x, lim)) for c in USE for x in (m.COND[c](im),)]
        with ThreadPoolExecutor(3) as ex:
            for k in range(0, len(ps), 3):
                for stem, r in ex.map(make, ps[k:k + 3]):
                    for c, x, fixed in r:
                        for n, d in D.items():
                            P[n, c][stem] = d.predict_raw(x)
                        P["색 맞춤", c][stem] = one.predict_raw(fixed)
                        same += c == "원본" and fixed is x
        print("원본 중 색을 바꾸지 않은 사진", same, "/", len(ps))
        pickle.dump(P, open(file, "wb"))
    P = pickle.load(open(file, "rb"))
    for c in USE:
        P["exp268", c] = pickle.load(open(m.file(c), "rb"))["exp268"]
    R, rows = {}, []
    for n in ["exp268", *MIX, "색 맞춤"]:
        for c in USE:
            p = {k: tuple(map(np.asarray, v)) for k, v in P[n, c].items()}
            hit = wrong = 0
            for k, (g, y) in G.items():
                b, s_, _ = B.one_name(*p[k])
                f = B.found(b[s_ >= .25], g[y != 5])
                hit, wrong = hit + int((f >= 0).sum()), wrong + int((f < 0).sum())
            R[n, c] = float(np.mean([m.M.ap_of(ap, [p[k] for k in G], [G[k] for k in G], x)[0] for x in B.CLS])), hit, wrong
            rows.append({"방법": n, "촬영 조건": c, "이물 mAP50-95": round(R[n, c][0], 4), "찾은 이물 (526개 중)": hit, "틀린 표시": wrong})
            print(*rows[-1].values(), sep=" | ")
        a, b = R["exp268", "원본"], R[n, "원본"]
        need = ("노란 조명", "푸른 조명", "다흥 카메라 색" if n == "색 맞춤" else "움직임 가로 15px")
        print("  ①", b[1] >= a[1] - 3 and b[2] <= a[2] + 5 and b[0] >= a[0] - .005,
              "②", all(R[n, c][1] >= R["exp268", c][1] + 30 and R[n, c][2] <= R["exp268", c][2] + 5 for c in need))
    m.save("color_and_mix_val.csv", rows)


def features(im):
    """인쇄 사진과 원본을 잇는 특징점. 좌표는 원래 크기"""
    s_ = 1400 / im.shape[1]
    g = cv2.createCLAHE(3, (8, 8)).apply(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA))
    k, d = cv2.ORB_create(1500, fastThreshold=8).detectAndCompute(g, None)
    return np.float32([x.pt for x in k]) / s_, d


def camera(folder):
    """실제 카메라로 찍은 인쇄 사진. 원본을 찾은 사진만 원본의 라벨을 옮겨 센다.
    원본이 3장뿐이고 모두 학습에 쓴 사진이라 점수가 아니다. 방법끼리 비교할 때만 본다."""
    from src import registry
    from src.ensemble import EnsembleDetector
    lim = json.loads(RANGE.read_text(encoding="utf-8"))
    one = [ROOT / "models/final/service_single.pt"]
    D = {"exp268": (one, False), "exp268 + 색 맞춤": (one, True), "섞기 0.5:0.5": ([CACHE / "mix_0.5.pt"], False),
         "exp403": ([registry.find_weight("exp403_v10_from268_line_seed7")], False), "ens_soup3": ([registry.find_weight(n) for n in B.SOUP], False),
         "ens_soup3 + 색 맞춤": ([registry.find_weight(n) for n in B.SOUP], True)}
    D = {n: (EnsembleDetector(w, 2240, ["none"]), c) for n, (w, c) in D.items()}
    src = {}
    for n in ("250411_111048457647", "250411_160845945710", "250411_160102367806"):
        im = cv2.imread(str(ROOT / f"data/yolo_v10/images/train/{n}.jpg"))
        h, w = im.shape[:2]
        a = np.loadtxt(ROOT / f"data/yolo_v10/labels/train/{n}.txt", ndmin=2)
        a = a[a[:, 0] != 5]
        src[n] = (*features(im), np.stack([(a[:, 1] - a[:, 3] / 2) * w, (a[:, 2] - a[:, 4] / 2) * h, (a[:, 1] + a[:, 3] / 2) * w, (a[:, 2] + a[:, 4] / 2) * h], 1))
    rows = []
    for f in sorted(Path(folder).iterdir()):
        im = cv2.imread(str(f))
        if im is None or im.shape[1] != 2864:
            continue
        p, d = features(im)
        for n, (q, e, box) in src.items():
            g = [x for x, y in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d, e, k=2) if x.distance < .75 * y.distance]
            if len(g) < 100:
                continue
            Hm, ok = cv2.findHomography(np.float32([q[x.trainIdx] for x in g]), np.float32([p[x.queryIdx] for x in g]), cv2.RANSAC, 12)
            if Hm is None or ok.sum() < 100:
                continue
            if not len(box):
                box = np.zeros((1, 4)) - 1e6        # 이물이 없는 사진. 자리 밖이라 아래에서 빠진다
            c = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]] for x1, y1, x2, y2 in box]).reshape(-1, 1, 2), Hm).reshape(-1, 4, 2)
            truth = np.concatenate([c.min(1), c.max(1)], 1)
            mid = (truth[:, :2] + truth[:, 2:]) / 2
            truth = truth[(mid > 0).all(1) & (mid < [im.shape[1], im.shape[0]]).all(1)]
            row = {"사진": f.stem, "원본": n, "이물": len(truth)}
            for name, (det, fix) in D.items():
                b, s_, _ = B.one_name(*map(np.asarray, det.predict_raw(fix_color(im, lim) if fix else im)))
                hit = B.found(b[s_ >= .25], truth)
                row |= {f"{name} 찾음": int((hit >= 0).sum()), f"{name} 틀림": int((hit < 0).sum())}
            rows.append(row)
    m.save("color_fix_camera.csv", rows)
    for n in src:
        r = [x for x in rows if x["원본"] == n]
        print(n, "사진", len(r), "이물", sum(x["이물"] for x in r), *(f"| {k} {sum(x[f'{k} 찾음'] for x in r)}/{sum(x[f'{k} 틀림'] for x in r)}" for k in D))


if __name__ == "__main__":
    {"range": color_range, "run": run, "camera": lambda: camera(argv[2])}[argv[1]]()
