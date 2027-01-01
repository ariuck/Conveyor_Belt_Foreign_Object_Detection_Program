"""흐림 · 밝기 · 조명 색에 약한 것을 학습으로 고칠 수 있는지 본다 (exp402 · exp403). GPU 전용.

    .venv/bin/python scripts/142_line_robust_train.py build | train [이름] | eval
학습: 지금 Jetson 모델 exp268 에서 10 epoch 이어 학습 (lr0 0.0002, exp297 과 같은 조건 · 같은 사진 목록 709장)
  exp402 (대조군)  사진을 그대로 쓴다
  exp403 (새 모델)  실제 사진 659장 중 329장을 흐림 · 밝기 · 조명 색을 바꾼 사진으로 바꾼다. 사진 수와 라벨은 같다
이유: exp268 은 조명이 노랗게 바뀌면 찾은 이물이 508 → 279개, 옆으로 15px 움직이면 429개로 준다. 흐림 · 밝기 검사는 둘 다 걸러 주지 못했다 (scripts/140).
채택 기준 (결과를 보기 전에 정함, 2027-01-01). exp268 과 비교해 모두 만족할 때만 후보로 둔다. Val 로만 고르고 Test 는 읽지 않는다:
  ① 원본 사진에서 찾은 이물이 3개 넘게 줄지 않고, 틀린 표시가 5곳 넘게 늘지 않고, mAP50-95 가 0.5%p 넘게 떨어지지 않는다
  ② 움직임 가로 15px · 노란 조명 · 푸른 조명 세 조건 모두에서 찾은 이물이 30개 이상 늘고, 틀린 표시가 5곳 넘게 늘지 않는다
  ③ 대조군은 ② 를 만족하지 못한다 (만족하면 바꾼 사진의 효과가 아니라 더 학습한 효과다)
결과: 대조군과 새 모델 모두 ① 미달이라 쓰지 않는다. 새 모델은 노란 조명 279 → 487개, 가로 15px 429 → 462개로 늘었지만 원본은 508 → 499개, 틀린 표시 12 → 26곳이다.
"""
import importlib.util
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["KIMCHI_DATA"] = "v10"
argv, sys.argv = sys.argv, sys.argv[:1]
import cv2  # noqa: E402
import yaml  # noqa: E402

OUT, LIST = ROOT / "data/yolo_v10_aug/line", "exp297_v10_soup3cp3_ftsyn50_seed7"
RUNS = {"exp402_v10_from268_control_seed7": False, "exp403_v10_from268_line_seed7": True}


def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def build():
    """사진 목록 2개. 바꾸는 정도는 시험(scripts/140)의 단계와 같은 값을 쓰지 않고 범위에서 무작위로 뽑는다"""
    files = (ROOT / f"data/yolo_v10_aug/train_{LIST}.txt").read_text(encoding="utf-8").split()
    t140, rng = load("t140", "140_line_conditions.py"), random.Random(142)
    real = [f for f in files if "/yolo_v10/images/train/" in f]
    pick = set(rng.sample(real, len(real) // 2))
    for d in ("images/train", "labels/train"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    jobs = []
    for f in sorted(pick):
        k, fn = rng.random(), None
        if k < .35:
            fn = t140.motion(rng.randint(7, 60), rng.random() < .3)
        elif k < .45:
            fn = (lambda s_: lambda im: cv2.GaussianBlur(im, (0, 0), s_))(rng.uniform(1.5, 8))
        elif k < .65:
            fn = t140.light(rng.uniform(.15, .6) if rng.random() < .5 else rng.uniform(1.2, 2.5))
        if fn is None or rng.random() < .3:         # 나머지 35% 와 위의 30% 는 조명 색을 바꾼다
            fn = (lambda g, h: lambda im: h(g(im) if g else im))(fn, t140.tint(rng.uniform(.8, 1.2), rng.uniform(.75, 1.25)))
        jobs.append((Path(f), fn))

    def make(job):
        f, fn = job
        q = OUT / "images/train" / f"{f.stem}_line.jpg"
        cv2.imwrite(str(q), fn(cv2.imread(str(f))), [cv2.IMWRITE_JPEG_QUALITY, 95])
        (OUT / "labels/train" / f"{q.stem}.txt").write_bytes((ROOT / f"data/yolo_v10/labels/train/{f.stem}.txt").read_bytes())
        return str(f), str(q)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex:
        made = dict(ex.map(make, jobs))
    cfg = yaml.safe_load((ROOT / f"data/yolo_v10_aug/{LIST}.yaml").read_text(encoding="utf-8"))
    for n, new in RUNS.items():
        (OUT / f"{n}.txt").write_text("\n".join(made.get(f, f) if new else f for f in files) + "\n", encoding="utf-8")
        (OUT / f"{n}.yaml").write_text(yaml.safe_dump({**cfg, "train": str(OUT / f"{n}.txt")}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print("사진", len(files), "· 바꾼 사진", len(made))


def train(names=None):
    from src import registry
    t22 = load("t22", "22_train_v6.py")
    for n in names or RUNS:
        if registry.weight_path(n).exists():
            continue
        cond = {**t22.v5.tb.BASELINE, **t22.RUNS["exp297"]["change"], "model_name": str(ROOT / "models/final/service_single.pt")}
        res = t22.train_detector(data_yaml=str(OUT / f"{n}.yaml"), project=str(ROOT / "runs"), name=n, **cond)
        assert all(ok for ok, _ in t22.check_training(res).values()), n
        t22.copy_weight(res["best"], registry.weight_path(n))
        print(f"{n} {res['seconds'] // 60}분", flush=True)


def evaluate():
    from src import registry
    from src.ensemble import EnsembleDetector
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    m = load("t140", "140_line_conditions.py")
    B, G, ap, ps, rows = m.B, m.L.val_truth(), m.B.load_ap(), m.B.photos("val"), []
    D = {n: EnsembleDetector([registry.find_weight(n)], 2240, ["none"]) for n in RUNS if not (B.CACHE / f"linefix_{n}.pkl").exists()}
    out = {n: {c: {} for c in m.COND} for n in D}
    with ThreadPoolExecutor(4) as ex:
        for k in range(0, len(ps) if D else 0, 4):
            for stem, r in ex.map(lambda p: (lambda im: (p.stem, {c: f(im) for c, f in m.COND.items()}))(cv2.imread(str(p))), ps[k:k + 4]):
                for c, im in r.items():
                    for n, d in D.items():
                        out[n][c][stem] = d.predict_raw(im)
    for n in D:
        m.pickle.dump(out[n], open(B.CACHE / f"linefix_{n}.pkl", "wb"))
    get = {"exp268": {c: m.pickle.load(open(m.file(c), "rb"))["exp268"] for c in m.COND}} | {n: m.pickle.load(open(B.CACHE / f"linefix_{n}.pkl", "rb")) for n in RUNS}
    R = {}
    for n, P in get.items():
        for c in m.COND:
            p = {k: tuple(map(np.asarray, v)) for k, v in P[c].items()}
            hit = wrong = 0
            for k, (g, y) in G.items():
                b, s_, _ = B.one_name(*p[k])
                f = B.found(b[s_ >= .25], g[y != 5])
                hit, wrong = hit + int((f >= 0).sum()), wrong + int((f < 0).sum())
            R[n, c] = float(np.mean([m.M.ap_of(ap, [p[k] for k in G], [G[k] for k in G], x)[0] for x in B.CLS])), hit, wrong
    for c in m.COND:
        rows.append({"촬영 조건": c, **{f"{n.split('_')[0]} {q}": round(v, 4) for n in get for q, v in zip(("이물 mAP50-95", "찾은 이물", "틀린 표시"), R[n, c])}})
        print(*rows[-1].values(), sep=" | ")
    m.save("line_robust_val.csv", rows)
    for n in RUNS:
        a, b = R["exp268", "원본"], R[n, "원본"]
        one = b[1] >= a[1] - 3 and b[2] <= a[2] + 5 and b[0] >= a[0] - .005
        two = all(R[n, c][1] >= R["exp268", c][1] + 30 and R[n, c][2] <= R["exp268", c][2] + 5 for c in ("움직임 가로 15px", "노란 조명", "푸른 조명"))
        print(n, "①", one, "②", two)


if __name__ == "__main__":
    {"build": build, "train": lambda: train(argv[2:]), "eval": evaluate}[argv[1]]()
