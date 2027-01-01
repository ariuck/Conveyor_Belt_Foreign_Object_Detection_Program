"""라인에서 생기는 촬영 조건(흐림 · 밝기 · 색 · 노이즈)에서도 이물을 찾는지 잰다. 학습 없음, Val 만 쓴다 (Exp 17).

    .venv/bin/python scripts/140_line_conditions.py run      조건마다 예측 저장 → data/yolo_v10_cache/line_*.pkl (GPU, 이미 있는 것은 건너뜀)
    .venv/bin/python scripts/140_line_conditions.py table    → reports/line_conditions.csv
    .venv/bin/python scripts/140_line_conditions.py twice    한 이물을 두 번 찍을 때 → reports/line_two_shots.csv
이유: 지금까지의 점수는 모두 벨트를 세우고 잘 찍은 사진으로 쟀다. 움직이는 벨트에서는 사진이 흐려지고 조명도 달라진다.
      모델이 못 찾는 사진을 흐림 · 밝기 검사(Django)가 걸러 주지 못하면 불량이 정상으로 나간다.
방법: Val 104장을 일부러 나쁘게 만들어 서비스 모델 2개로 검사한다. 이물 자리는 그대로라 라벨을 그대로 쓴다.
기준 (결과를 보기 전에 정함, 2027-01-01):
  ① 찾은 이물이 원본보다 10개(526개의 약 2%) 넘게 줄면 그 조건에서는 믿을 수 없다고 본다
  ② 믿을 수 없는 조건인데 사진의 절반 이상이 흐림 · 밝기 검사를 통과하면 위험한 조건이다 → 검사 기준이나 학습을 고친다
판단 칸은 처음 검사(밝기 · blur_score) 기준이다. 결과를 보고 motion_score 12 미만을 거르는 검사를 서비스에 더했고, 마지막 두 칸에 적는다.
"다흥 카메라 색"은 실물 다흥 카메라로 찍은 인쇄 사진 38장의 평균(빨강/초록 0.85 · 파랑/초록 0.62 · 밝기 133)에 Val 사진을 맞춘 것이다 (학습 사진은 0.95 · 0.71 · 180).
  이 조건은 앞의 결과를 본 뒤 까닭을 알려고 더했다. 인쇄물의 색이 섞여 있어 카메라만의 차이는 아니다.
한계: 만든 사진이라 실제 벨트 사진을 대신하지 못한다. 어느 정도까지 괜찮은지 미리 알아보는 값이다.
"""
import csv
import importlib.util
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
argv, sys.argv = sys.argv, sys.argv[:1]
s = importlib.util.spec_from_file_location("m131", ROOT / "scripts/131_rescore_all_models.py")
M = importlib.util.module_from_spec(s)
s.loader.exec_module(M)
import cv2  # noqa: E402
import numpy as np  # noqa: E402

B, L, W, H = M.B, M.L, 4848, 2704
MODELS = {"exp268": None, "ens_soup3": B.SOUP}
SHIFT = 1212 + 17         # 두 번째 사진에서 이물이 옮겨 간 거리 (사진 가로의 약 1/4)


def motion(n, down=False):
    """n px 만큼 움직이며 찍은 흐림 (가로 또는 세로)"""
    return lambda im: cv2.blur(im, (1, n) if down else (n, 1))


def light(f):
    """빛의 양을 f 배로. 화면 값이 아니라 실제 빛의 양에서 곱하고, 넘치면 하얗게 날아간다"""
    t = np.arange(256) / 255
    t = np.where(t <= .04045, t / 12.92, ((t + .055) / 1.055) ** 2.4) * f
    t = np.where(t <= .0031308, t * 12.92, 1.055 * np.maximum(t, 1e-9) ** (1 / 2.4) - .055)
    t = np.clip(t * 255, 0, 255).round().astype(np.uint8)
    return lambda im: cv2.LUT(im, t)


def tint(r, b):
    """조명 색이 바뀐 사진. 빨강을 r 배, 파랑을 b 배"""
    return lambda im: np.clip(im * np.array([b, 1, r], np.float32), 0, 255).astype(np.uint8)


def noise(sd):
    def f(im):
        n = np.empty(im.shape, np.int16)
        cv2.randn(n, 0, sd)
        return np.clip(im + n, 0, 255).astype(np.uint8)
    return f


def jpeg(q):
    return lambda im: cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


COND = {"원본": lambda im: im,
        **{f"움직임 가로 {n}px": motion(n) for n in (5, 9, 15, 25, 41, 61)}, **{f"움직임 세로 {n}px": motion(n, True) for n in (15, 41)},
        **{f"초점 흐림 {n}": (lambda n: lambda im: cv2.GaussianBlur(im, (0, 0), n))(n) for n in (2, 4, 7, 11)},
        **{f"빛 {f}배": light(f) for f in (.1, .25, .5, 1.5, 2.5, 4)},
        "노란 조명": tint(1.15, .8), "푸른 조명": tint(.85, 1.15), "다흥 카메라 색": lambda im: light(.55)(tint(.895, .87)(im)), **{f"노이즈 {n}": noise(n) for n in (8, 20)}, **{f"JPEG 품질 {q}": jpeg(q) for q in (50, 25)}}


def quality(im):
    """ai-server/main.py 의 quality_metrics 와 같은 계산"""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    a = cv2.mean(g)[0]
    g = cv2.resize(g, (1280, round(g.shape[0] * 1280 / g.shape[1])), interpolation=cv2.INTER_AREA)
    f = g.astype(np.float32)
    return a, float(cv2.Laplacian(g, cv2.CV_64F).var()), min(float(np.diff(f, 2, axis=x).var()) for x in (0, 1))


def file(c):
    return B.CACHE / f"line_{c.replace(' ', '_')}.pkl"


def run():
    from src import registry
    from src.ensemble import EnsembleDetector
    a, ps = time.time(), B.photos("val")
    todo = {c: f for c, f in (COND | {"옮겨 찍음": lambda im: np.roll(im, SHIFT, 1)}).items() if not file(c).exists()}
    D = {"exp268": EnsembleDetector([ROOT / "models/final/service_single.pt"], 2240, ["none"]),
         "ens_soup3": EnsembleDetector([registry.find_weight(m) for m in B.SOUP], 2240, ["none"], .7)}
    out = {c: {"quality": {}, **{m: {} for m in D}} for c in todo}

    def make(p):
        im = cv2.imread(str(p))
        r = {c: f(im) for c, f in todo.items()}
        return p.stem, r, {c: quality(x) for c, x in r.items()}
    with ThreadPoolExecutor(3) as ex:
        for k in range(0, len(ps), 3):           # 사진 1장에 조건 25개라 메모리를 많이 쓴다
            for stem, r, q in ex.map(make, ps[k:k + 3]):
                for c, im in r.items():
                    out[c]["quality"][stem] = q[c]
                    for m, d in D.items():
                        out[c][m][stem] = d.predict_raw(im)
            print(f"{min(k + 3, len(ps))}/{len(ps)} · {time.time() - a:.0f}초", flush=True)
    for c in todo:
        pickle.dump(out[c], open(file(c), "wb"))


def save(f, rows):
    with open(ROOT / f"reports/{f}", "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, rows[0], lineterminator="\n")
        w.writeheader(), w.writerows(rows)


def add_motion():
    """motion_score 는 첫 결과를 보고 더한 검사다. 그 전에 저장한 조건에는 값만 더 잰다 (CPU)"""
    def one(p):
        im = cv2.imread(str(p))
        return p.stem, {c: quality(COND[c](im)) for c in todo}
    todo = {c: pickle.load(open(file(c), "rb")) for c in COND}
    todo = {c: d for c, d in todo.items() if len(next(iter(d["quality"].values()))) == 2}
    with ThreadPoolExecutor(6) as ex:
        for stem, q in ex.map(one, B.photos("val") if todo else []):
            for c, d in todo.items():
                d["quality"][stem] = q[c]
    for c, d in todo.items():
        pickle.dump(d, open(file(c), "wb"))


def table():
    add_motion()
    ap, G, rows, base = B.load_ap(), L.val_truth(), [], {}
    for m in MODELS:
        for c in COND:
            d = pickle.load(open(file(c), "rb"))
            P = {k: tuple(map(np.asarray, v)) for k, v in d[m].items()}
            lp, lg = [P[k] for k in G], [G[k] for k in G]
            mAP = float(np.mean([M.ap_of(ap, lp, lg, x)[0] for x in B.CLS]))
            hit = wrong = lost = ok = now = 0
            for k, (g, y) in G.items():
                g = g[y != 5]
                b, s_, _ = B.one_name(*P[k])
                f = B.found(b[s_ >= .25], g)
                n, (bright, blur, move) = int((f >= 0).sum()), d["quality"][k]
                passed = 30 <= bright <= 225 and blur >= 50
                now += passed and move >= 12
                hit, wrong, ok, lost = hit + n, wrong + int((f < 0).sum()), ok + passed, lost + (len(g) - n) * passed
            base.setdefault(m, hit)
            bad = base[m] - hit > 10
            rows.append({"모델": m, "촬영 조건": c, "이물 mAP50-95": round(mAP, 4), "찾은 이물 (526개 중)": hit, "틀린 표시": wrong, "품질 검사를 통과한 사진 (104장 중)": ok,
                         "통과한 사진에서 놓친 이물": lost, "blur_score 중앙값": round(float(np.median([q[1] for q in d["quality"].values()])), 1),
                         "밝기 중앙값": round(float(np.median([q[0] for q in d["quality"].values()])), 1), "판단": "위험" if bad and ok >= 52 else "검사가 거름" if bad else "괜찮음",
                         "motion_score 중앙값": round(float(np.median([q[2] for q in d["quality"].values()])), 1), "움직임 검사까지 통과한 사진": now})
            print(*rows[-1].values(), sep=" | ", flush=True)
    save("line_conditions.csv", rows)


def twice():
    """벨트가 천천히 움직여 같은 이물이 두 사진에 찍힐 때, 한 번이라도 찾으면 찾은 것으로 센다. 확신도 기준만 낮춘 것과 비교한다"""
    G, rows = L.val_truth(), []
    A, Z = (pickle.load(open(file(c), "rb")) for c in ("원본", "옮겨 찍음"))
    for m in MODELS:
        def count(pick):
            hit = wrong = n = 0
            for k, (g, y) in G.items():
                g = g[y != 5]
                keep = (g[:, 2] + SHIFT < W) | (g[:, 0] + SHIFT >= W)      # 옮긴 사진의 가장자리에서 잘린 이물과 그 자리의 표시는 뺀다
                b, cut, g = pick(k), g[~keep], g[keep]
                side = ((np.minimum(b[:, None, 2], cut[None, :, 2]) > np.maximum(b[:, None, 0], cut[None, :, 0])) & (np.minimum(b[:, None, 3], cut[None, :, 3]) > np.maximum(b[:, None, 1], cut[None, :, 1]))).any(1)
                f = B.found(b, g)
                f = f[(f >= 0) | ~side]
                hit, wrong, n = hit + int((f >= 0).sum()), wrong + int((f < 0).sum()), n + len(g)
            return hit, wrong, n

        def one(d, k, t, back=0):
            b, s_, c = B.one_name(*map(np.asarray, d[m][k]))
            b, s_ = b[s_ >= t].copy(), s_[s_ >= t]
            b[:, [0, 2]] -= back
            left = b[:, 2] <= 0
            b[left] += [W, 0, W, 0]
            return b, s_

        def both(k, t):
            (a, p), (b, q) = one(A, k, t), one(Z, k, t, SHIFT)
            new = B.iou(b, a).max(1) < .5 if len(a) and len(b) else np.ones(len(b), bool)     # 두 사진에서 같은 자리는 한 번만 센다
            o = np.argsort(-np.concatenate([p, q[new]]))
            return np.concatenate([a, b[new]])[o]
        for name, pick in (("한 번 촬영, 기준 0.25", lambda k: one(A, k, .25)[0]), ("옮겨서 한 번, 기준 0.25", lambda k: one(Z, k, .25, SHIFT)[0]),
                           ("두 번 촬영, 기준 0.25", lambda k: both(k, .25)), *((f"한 번 촬영, 기준 {t}", lambda k, t=t: one(A, k, t)[0]) for t in (.2, .15, .1))):
            h, w, n = count(pick)
            rows.append({"모델": m, "방법": name, "찾은 이물": h, "전체": n, "틀린 표시": w})
            print(*rows[-1].values(), sep=" | ")
    save("line_two_shots.csv", rows)


if __name__ == "__main__":
    {"run": run, "table": table, "twice": twice}[argv[1]]()
