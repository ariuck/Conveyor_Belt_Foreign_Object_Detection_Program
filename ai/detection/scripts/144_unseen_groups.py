"""Exp 20: 처음 보는 촬영 묶음에서 이름 · 틀린 표시를 줄이는 방법 3가지를, 이미 학습한 모델 5개(exp397 ~ 401)로 비교한다. 검출 모델은 새로 학습하지 않는다. GPU 필요.

    .venv/bin/python scripts/144_unseen_groups.py run | score
이유: 지금 Val 은 이물 526개 중 3개만 놓쳐 더 나아졌는지 재기 어렵다. 촬영 묶음을 바꿔 재면 78.6% 이고, 찾은 것 중 8% 는 이름을 틀린다 (scripts/138).
  이름만 모두 맞으면 83.5%, 틀린 표시만 없으면 82.1%, 박스만 정확하면 88.7% 다.
방법
  뒤집기     네 방향으로 뒤집어 본 결과를 합친다 (src/ensemble.py)
  통계 다시  BatchNorm 평균 · 분산을 Train 사진으로 다시 잰다. 한 번에 2장씩 학습해 이 값이 흔들렸을 수 있다
  이름 확인  찾은 자리를 원본 해상도로 잘라 DINOv2 특징 + 선형 분류기로 이름을 다시 본다. 분류기는 그 조의 Train 라벨로만 배운다.
             가장 높은 확신도는 그대로 두므로 찾은 이물 수는 거의 바뀌지 않는다. 섞는 비율(0.25 · 0.5 · 0.75)은 나머지 4개 조의 평균이 가장 높은 값을 쓴다
채택 기준 (결과를 보기 전에 정함, 2027-01-01). 모두 만족할 때만 서비스 모델에 적용해 공식 Val 로 다시 확인한다. Test 는 읽지 않는다:
  ① 5개 조 평균이 0.5%p 이상 오르고, 낮아진 조가 1개 이하다
  ② 찾은 이물이 5개 넘게 줄지 않는다 (지금 2,998개)
  ③ 틀린 표시가 늘지 않는다 (지금 325곳)
"""
import csv
import importlib.util
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
argv, sys.argv = sys.argv, sys.argv[:1]


def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


cv = load("cv", "138_group_cv.py")
OUT, K, WEIGHTS = cv.OUT, cv.K, (0.25, 0.5, 0.75)
FO = [0, 1, 2, 3, 6]


def weight(k):
    return ROOT / f"runs/{cv.RUN.format(396 + k, k)}/weights/last.pt"


def read(p):
    import cv2
    return cv2.imread(str(p))


def predict(det, k):
    ps = sorted((OUT / f"fold{k}/images/val").glob("*.jpg"))
    with ThreadPoolExecutor(6) as ex:
        out = {}
        for i in range(0, len(ps), 12):
            for p, im in zip(ps[i:i + 12], ex.map(read, ps[i:i + 12])):
                out[p.stem] = det.predict_raw(im)
    return out


def recount(k):
    """Train 사진(뒤집기 · 모자이크 없음)으로 BatchNorm 값을 다시 잰 모델"""
    import torch
    from ultralytics.data.augment import LetterBox
    from ultralytics.nn.tasks import load_checkpoint
    net = load_checkpoint(str(weight(k)), device="cpu")[0].float().eval().cuda()
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None       # 모든 사진의 단순 평균
            m.train()
    ps, lb = sorted((OUT / f"fold{k}/images/train").glob("*.jpg")), LetterBox((2240, 2240))
    get = lambda p: lb(image=read(p))[..., ::-1].transpose(2, 0, 1).copy()  # noqa: E731
    with ThreadPoolExecutor(6) as ex, torch.inference_mode(), torch.autocast("cuda"):
        for i in range(0, len(ps) - 3, 4):
            net(torch.from_numpy(np.stack(list(ex.map(get, ps[i:i + 4])))).cuda().float() / 255)
    return net.fuse(verbose=False).eval()


def crops(im, boxes):
    """박스 긴 변의 1.5배 정사각형(적어도 64px)을 잘라 224px 로"""
    import cv2
    out = []
    for x0, y0, x1, y1 in np.asarray(boxes, float):
        r, cx, cy = max(64, 1.5 * max(x1 - x0, y1 - y0)) / 2, (x0 + x1) / 2, (y0 + y1) / 2
        m = np.array([[224 / (2 * r), 0, 112 - cx * 112 / r], [0, 224 / (2 * r), 112 - cy * 112 / r]])
        if r > 224:     # 많이 줄일 때 계단이 생기지 않게 먼저 면적 평균으로 줄인다
            a, b, c, d = (int(round(v)) for v in (max(0, cx - r), max(0, cy - r), min(im.shape[1], cx + r), min(im.shape[0], cy + r)))
            s = 224 / (2 * r)
            q = cv2.resize(im[b:d, a:c], (max(1, round((c - a) * s)), max(1, round((d - b) * s))), interpolation=cv2.INTER_AREA)
            m = np.array([[1, 0, (a - cx + r) * s], [0, 1, (b - cy + r) * s]])
            out.append(cv2.warpAffine(q, m, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101))
        else:
            out.append(cv2.warpAffine(im, m, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101))
    return np.stack(out)[..., ::-1]


def feats(jobs):
    """[(사진 경로, 박스들)] → 사진마다 (박스, 네 방향, 768) 특징"""
    import torch
    net = torch.hub.load(str(Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"), "dinov2_vits14", source="local", verbose=False).cuda().eval()
    mean, std = (torch.tensor(v).view(1, 3, 1, 1).cuda() for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))

    @torch.inference_mode()
    def run(a):
        x = (torch.from_numpy(a.copy()).cuda().permute(0, 3, 1, 2).float() / 255 - mean) / std
        v = []
        for d in ((), (3,), (2,), (2, 3)):
            o = []
            for q in (x.flip(d) if d else x).split(128):
                with torch.autocast("cuda"):
                    t = net.forward_features(q)
                o.append(torch.nn.functional.normalize(torch.cat([t["x_norm_clstoken"], t["x_norm_patchtokens"].mean(1)], 1).float(), dim=1))
            v.append(torch.cat(o))
        return torch.stack(v, 1).cpu().numpy().astype(np.float32)
    out = []
    with ThreadPoolExecutor(6) as ex:
        for i in range(0, len(jobs), 12):
            for a in ex.map(lambda j: crops(read(j[0]), j[1]) if len(j[1]) else None, jobs[i:i + 12]):
                out.append(run(a) if a is not None else np.zeros((0, 4, 768), np.float32))
    return out


def classifier(x, y):
    """선형 분류기 (Class 마다 무게를 같게). x (N, 768), y 0 ~ 4"""
    import torch
    torch.manual_seed(0)
    x, y = torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()
    n = torch.bincount(y, minlength=len(FO)).float()
    w, net = (1 / n.clamp(min=1)), torch.nn.Linear(x.shape[1], len(FO)).cuda()
    opt = torch.optim.LBFGS(net.parameters(), max_iter=200, line_search_fn="strong_wolfe")

    def step():
        opt.zero_grad()
        d = torch.nn.functional.cross_entropy(net(x * 20), y, weight=w) + 1e-3 * net.weight.pow(2).sum()
        d.backward()
        return d
    opt.step(step)
    return lambda q: net(torch.from_numpy(q).cuda() * 20).softmax(-1).mean(1).detach().cpu().numpy()    # 네 방향 평균


def run():
    import torch
    from src.ensemble import EnsembleDetector
    for k in range(1, K + 1):
        for name in ("flip", "recount"):
            f = OUT / f"exp20_{name}{k}.pkl"
            if f.exists():
                continue
            det = EnsembleDetector([weight(k)], 2240, ["none", "h", "v", "hv"] if name == "flip" else ["none"])
            if name == "recount":
                det.models = [recount(k)]
            pickle.dump(predict(det, k), open(f, "wb"))
            del det
            torch.cuda.empty_cache()
            print("끝:", name, k, flush=True)
    img = {p.stem: p for s in ("train", "val", "test") for p in (ROOT / f"data/yolo_v10/images/{s}").glob("*.jpg")}
    f = OUT / "exp20_gt_feats.pkl"
    if not f.exists():
        stems = [s for s, *_ in cv.photos()]
        T = {s: cv.truth(s) for s in stems}
        pickle.dump({s: (v, T[s][1]) for s, v in zip(stems, feats([(img[s], T[s][0]) for s in stems]))}, open(f, "wb"))
    F, of = pickle.load(open(f, "rb")), cv.fold_of()
    for k in range(1, K + 1):
        P = pickle.load(open(OUT / f"pred{k}.pkl", "rb"))
        tr = [s for s in F if of[s] != str(k) and len(F[s][1])]
        x, y = np.concatenate([F[s][0] for s in tr]), np.concatenate([F[s][1] for s in tr])
        m = np.isin(y, FO)
        x, y = x[m], np.array([FO.index(c) for c in y[m]])
        ask = classifier(x.reshape(-1, 768), np.repeat(y, 4))
        keep = {s: (np.asarray(p[1]) >= 0.01) & (np.asarray(p[2]) != 5) for s, p in P.items()}
        v = feats([(img[s], np.asarray(P[s][0])[keep[s]]) for s in P])
        pickle.dump({s: (keep[s], ask(q) if len(q) else np.zeros((0, len(FO)))) for s, q in zip(P, v)}, open(OUT / f"exp20_name{k}.pkl", "wb"))
        # 분류기만의 정확도 (정답 자리)
        va = [s for s in F if of[s] == str(k) and len(F[s][1])]
        a, b = ask(np.concatenate([F[s][0] for s in va])).argmax(1), np.array([FO.index(c) for c in np.concatenate([F[s][1] for s in va])])
        print(f"{k}조 분류기: 정답 자리 이름 {np.mean(a == b):.1%} ({len(b)}개)", flush=True)


def renamed(p, name, w):
    """검출 이름과 분류기 이름을 w 로 섞는다. 가장 높은 이름이 원래 확신도를 갖는다"""
    import torch
    from torchvision.ops import batched_nms
    b, s, c = map(np.asarray, p)
    keep, q = name
    one = np.array([[x == y for y in FO] for x in c[keep]], float).reshape(-1, len(FO))
    m = (1 - w) * one + w * q
    m = s[keep][:, None] * m / m.max(1, keepdims=True) if len(m) else m
    i, j = np.nonzero(m >= 0.001)
    B2 = np.concatenate([b[~keep], b[keep][i]]).astype(np.float32)
    S2 = np.concatenate([s[~keep], m[i, j]]).astype(np.float32)
    C2 = np.concatenate([c[~keep], np.array(FO)[j]]).astype(int)
    o = batched_nms(torch.from_numpy(B2), torch.from_numpy(S2), torch.from_numpy(C2), 0.7).numpy()
    return B2[o], S2[o], C2[o]


def score():
    m130 = load("m130", "130_jetson_lite.py")
    B, ap = m130.B, m130.B.load_ap()
    T = {k[1]: v for k, v in B.truth().items()}
    R = {}
    for k in range(1, K + 1):
        P0 = pickle.load(open(OUT / f"pred{k}.pkl", "rb"))
        G = {n: T[n] if n in T else cv.truth(n) for n in P0}
        N = pickle.load(open(OUT / f"exp20_name{k}.pkl", "rb"))
        sets = {"그대로": P0, **{t: pickle.load(open(OUT / f"exp20_{f}{k}.pkl", "rb")) for t, f in (("뒤집기", "flip"), ("통계 다시", "recount"))},
                **{f"이름 확인 {w}": {n: renamed(P0[n], N[n], w) for n in P0} for w in WEIGHTS}}
        for t, P in sets.items():
            R[t, k] = cv.measure(B, ap, {n: tuple(map(np.asarray, v)) for n, v in P.items()}, G)
    key = "이물 4종 mAP50-95"
    for k in range(1, K + 1):
        w = max(WEIGHTS, key=lambda w: np.mean([R[f"이름 확인 {w}", j][key] for j in range(1, K + 1) if j != k]))
        R["이름 확인 (비율은 다른 4개 조로)", k] = R[f"이름 확인 {w}", k]
    rows, base = [], [R["그대로", k][key] for k in range(1, K + 1)]
    for t in dict.fromkeys(t for t, _ in R):
        a = [R[t, k] for k in range(1, K + 1)]
        v, tot = [r[key] for r in a], {q: sum(r[q] for r in a) for q in ("찾음", "이름까지 맞음", "틀린 표시")}
        ok = np.mean(v) - np.mean(base) >= .005 and sum(x < y for x, y in zip(v, base)) <= 1 and tot["찾음"] >= 2993 and tot["틀린 표시"] <= 325
        rows.append({"방법": t, **{f"{k}조": x for k, x in enumerate(v, 1)}, "평균": round(float(np.mean(v)), 4), **tot, "기준": "" if t == "그대로" else "통과" if ok else "미달"})
        print(*rows[-1].values(), sep=" | ")
    with open(ROOT / "reports/unseen_groups.csv", "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, rows[0], lineterminator="\n")
        w.writeheader(), w.writerows(rows)


if __name__ == "__main__":
    if argv[1:] in (["run"], ["score"]):
        globals()[argv[1]]()
    else:
        sys.exit(__doc__)
