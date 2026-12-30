"""지금까지 학습한 모델을 모두 같은 사진 · 같은 라벨로 다시 채점한다.

    .venv/bin/python scripts/131_rescore_all_models.py list      채점할 모델과 뺀 모델
    .venv/bin/python scripts/131_rescore_all_models.py run 0 2   Val 104장 · Test 81장 예측 저장 (GPU, 이미 있는 것은 건너뜀. 0 2 = 둘로 나눈 것 중 첫째)
    .venv/bin/python scripts/131_rescore_all_models.py table     → reports/all_models_reviewed.csv
    .venv/bin/python scripts/131_rescore_all_models.py sizes     입력 크기별 점수 (Val)
    .venv/bin/python scripts/131_rescore_all_models.py speed     사진 1장 시간 (GPU 를 혼자 쓸 때, table 보다 먼저) → reports/all_models_speed.csv
    .venv/bin/python scripts/131_rescore_all_models.py boot      exp050 과의 차이가 우연인지 (사진을 다시 뽑아 95% 구간) → reports/all_models_vs_exp050.csv
라벨: 이물 5종은 kimchi_v10 그대로, 갈변은 사람 검수 기준 라벨(manifests/kimchi_v11/browning_reviewed.csv, 대부분 AI 가 단 참고 라벨)과 원래 라벨 둘 다.
입력 크기는 모델마다 학습한 크기를 쓴다. Val · Test 사진을 학습에 쓴 옛 모델(kimchi_v1 ~ v4)과 갈변만 보는 조각 모델(1408)은 뺀다.
쓸 모델은 Val 로 고른다. Test 는 고른 뒤 확인하는 값이다.
"""
import csv
import importlib.util
import pickle
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
argv, sys.argv = sys.argv, sys.argv[:1]
s = importlib.util.spec_from_file_location("m130", ROOT / "scripts/130_jetson_lite.py")
L = importlib.util.module_from_spec(s)
s.loader.exec_module(L)
B = L.B
import cv2  # noqa: E402
import numpy as np  # noqa: E402

W, H = 4848, 2704
SPEED = ROOT / "reports/all_models_speed.csv"
SIZES = (("60px 미만", 0, 60), ("60 ~ 200px", 60, 200), ("200px 이상", 200, 1e9))
COMBOS = {"평균 모델 3개 결합": B.SOUP, "exp200~202 결합": B.SETS[5][2], "exp266~268 결합": B.SETS[10][2], "exp296~298 결합": B.SETS[12][2],
          "fo_v10 (6개 결합)": B.SOUP + [f"exp{n}_v10_fragments_seed{s}" for n, s in ((312, 123), (313, 7), (314, 42))]}


def train_args(name):
    f = ROOT / f"runs/{name}/args.yaml"
    t = f.read_text(encoding="utf-8") if f.is_file() else ""
    g = lambda k: (re.search(rf"^{k}: (.*)$", t, re.M) or [0, ""])[1].split("/")[-1]  # noqa: E731
    return g("model"), int(g("imgsz") or 2240)


def shape(n):
    """모델 구조. 이어 학습한 모델은 처음 시작한 모델까지 거슬러 올라간다"""
    m, seen = n, set()
    while (ROOT / f"runs/{m}/args.yaml").is_file() and m not in seen:
        seen.add(m)
        up = train_args(m)[0]
        if up.startswith("yolo"):
            m = up
            break
        m = up.split(".")[0]
    return "11s-P2" if "-p2" in m or re.search(r"_p2(_|$)", n) else next((k for k in ("11n", "11m") if k in m), "11s")


def models():
    use, skip = {}, {}
    for f in sorted([*(ROOT / "models/improved").glob("*.pt"), *(ROOT / "models/baseline").glob("*.pt"), *(ROOT / "models/history").rglob("*.pt")]):
        n, (_, z) = f.stem, train_args(f.stem)
        if n in use or n in skip:
            continue
        if re.search(r"_v[1-4](_|$)", n) or f.parent.name in ("kimchi_v1", "kimchi_v2", "kimchi_v3", "kimchi_v4") or f.parent.name == "baseline":
            skip[n] = "Val · Test 사진을 학습에 썼을 수 있음"
        elif f.parent.name == "kimchi_v11" and not n.startswith("soup"):
            skip[n] = "갈변 전담 또는 검증 모델"
        elif z == 1408:
            skip[n] = "갈변만 보는 조각 모델"
        else:
            use[n] = (f, z)
    return use, skip


def pred_file(n):
    old = B.CACHE / f"fo_{n}.pkl"
    return old if old.exists() else B.CACHE / f"all_{n}.pkl"


def run(part=0, parts=1, group=8):
    from src.ensemble import EnsembleDetector
    use, a = models()[0], time.time()
    todo = [n for n in list(use)[part::parts] if not pred_file(n).exists()]
    files = [(sp, p) for sp in ("val", "test") for p in B.photos(sp)]
    for i in range(0, len(todo), group):
        dets, out = {}, {}
        for n in todo[i:i + group]:
            try:
                dets[n], out[n] = EnsembleDetector([use[n][0]], use[n][1], ["none"]), {}
            except Exception as e:      # 층 구조가 달라 읽지 못하는 모델은 이름을 남기고 넘어간다
                print("건너뜀", n, str(e)[:120], flush=True)
        sec = dict.fromkeys(dets, 0.0)
        with ThreadPoolExecutor(6) as ex:
            for k in range(0, len(files), 12):
                for (sp, p), im in zip(files[k:k + 12], ex.map(lambda f: cv2.imread(str(f[1])), files[k:k + 12])):
                    for n, d in dets.items():
                        t = time.time()
                        out[n][sp, p.stem] = d.predict_raw(im)
                        sec[n] += time.time() - t
        for n in dets:
            pickle.dump({"pred": out[n], "sec": sec[n] / len(files)}, open(B.CACHE / f"all_{n}.pkl", "wb"))
        print(f"{min(i + group, len(todo))}/{len(todo)} · {time.time() - a:.0f}초", flush=True)


def speed():
    """GPU 를 혼자 쓸 때 사진 1장 시간 (사진 읽기는 뺀다). 구조와 입력 크기가 같으면 시간도 같아 하나씩만 잰다. Val 12장, 처음 3장은 버린다"""
    import torch
    from src.ensemble import EnsembleDetector
    use, one, ims = models()[0], {}, [cv2.imread(str(p)) for p in B.photos("val")[:15]]
    for n, (f, z) in use.items():
        kind = shape(n)
        one.setdefault(f"{kind} {z}", lambda f=f, z=z: EnsembleDetector([f], z, ["none"]).predict_raw)
    for k in (3, 6):
        ms = COMBOS["평균 모델 3개 결합" if k == 3 else "fo_v10 (6개 결합)"]
        one[f"{k}개 결합"] = lambda ms=ms: EnsembleDetector([use[m][0] for m in ms], 2240, ["none"], 0.7).predict_raw
    one["최종 모델"] = lambda: EnsembleDetector.from_config(ROOT / "configs/best_model_v11_2.yaml").predict
    out = []
    for k, make in one.items():
        f, T = make(), []
        for im in ims:
            t = time.perf_counter()
            f(im)
            T.append(time.perf_counter() - t)
        out.append({"구분": k, "1장 초 (중앙값)": round(float(np.median(T[3:])), 3), "가장 긴 값": round(max(T[3:]), 3)})
        print(*out[-1].values(), flush=True)
        del f
        torch.cuda.empty_cache()
    with open(SPEED, "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, out[0], lineterminator="\n")
        w.writeheader(), w.writerows(out)


def boot(names=("평균 모델 3개 결합", "fo_v10 (6개 결합)", "ens_v11_2 (최종)", "exp203_v6_cp3_ftreal_seed123", "soup4_v6_cp3_seed123", "soup3_v6_cp3_seed123", "exp268_v8_cp2_ep80_ftsyn50_seed7"), n=400):
    """exp050 과의 이물 mAP50-95 차이가 우연인지: 사진을 다시 뽑아 95% 구간을 구한다"""
    fin = finals()
    get = lambda m: fin[m] if m in fin else B.fused(COMBOS[m])[0] if m in COMBOS else pickle.load(open(pred_file(m), "rb"))["pred"]  # noqa: E731
    P, out = {m: {k: tuple(map(np.asarray, v)) for k, v in get(m).items()} for m in ("exp050_v5_s_imgsz2240_aug_seed2", *names)}, []
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(boot_one, [(m, sp, p, n) for m, p in P.items() for sp in ("val", "test")]))
    base = {sp: v for m, sp, v in R if m.startswith("exp050")}
    for m, sp, v in R:
        if not m.startswith("exp050"):
            d = v - base[sp]
            out.append({"모델": m, "사진": sp, "차이(%p)": round(d[0] * 100, 1), "95% 아래": round(np.percentile(d[1:], 2.5) * 100, 1), "95% 위": round(np.percentile(d[1:], 97.5) * 100, 1)})
            print(*out[-1].values())
    with open(ROOT / "reports/all_models_vs_exp050.csv", "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, out[0], lineterminator="\n")
        w.writeheader(), w.writerows(out)


def boot_one(job):
    m, sp, pred, n = job
    ap, G = B.load_ap(), truths()[sp, "원래"]
    ks, rng, S = list(G), np.random.default_rng(0), {}
    for c in B.CLS:
        p = [(pred[sp, k][0][pred[sp, k][2] == c].astype(np.float32), pred[sp, k][1][pred[sp, k][2] == c]) for k in ks]
        g = [G[k][0][G[k][1] == c].astype(np.float32) for k in ks]
        S[c] = ap.hits(p, g), p, g
    pick = [np.arange(len(ks))] + [rng.integers(0, len(ks), len(ks)) for _ in range(n)]
    def one(c, o):      # 다시 뽑은 사진에 그 이물이 하나도 없으면 평균에서 뺀다 (모든 모델이 같은 사진을 뽑으므로 조건이 같다)
        return ap.ap(*([x[i] for i in o] for x in S[c]))[0] if sum(len(S[c][2][i]) for i in o) else np.nan
    return m, sp, np.array([np.nanmean([one(c, o) for c in B.CLS]) for o in pick])


def truths():
    """(split, 라벨 이름) → {사진: (박스, Class)}"""
    T = {("val", "원래"): L.val_truth(), ("test", "원래"): {r[0]: (np.asarray(r[4], float), np.asarray(r[5])) for r in pickle.load(open(B.CACHE / "final_test_v10.pkl", "rb"))}}
    rows = list(csv.DictReader(open(ROOT / "manifests/kimchi_v11/browning_reviewed.csv", encoding="utf-8-sig")))
    for sp in ("val", "test"):
        T[sp, "검수"] = {}
        for k, (b, y) in T[sp, "원래"].items():
            x = np.array([[float(r[c]) for c in ("x1", "y1", "x2", "y2")] for r in rows if r["split"] == sp and r["stem"] == k], float).reshape(-1, 4)
            T[sp, "검수"][k] = np.concatenate([np.asarray(b, float)[y != 5], x]), np.concatenate([y[y != 5], np.full(len(x), 5)])
    return T


def ap_of(ap, P, G, c):
    p = [(b[k == c].astype(np.float32), s_[k == c]) for b, s_, k in P]
    g = [b[y == c].astype(np.float32) for b, y in G]
    return tuple(map(float, ap.ap(ap.hits(p, g), p, g)[:2])) if sum(len(x) for x, _ in p) else (0.0, 0.0)


def score_one(job):
    name, pred, info = job
    ap, T, r = B.load_ap(), truths(), dict(info)
    if isinstance(pred, dict):
        pass
    elif isinstance(pred, list):    # 여러 모델 결합
        pred = B.fused(pred)[0]
    else:
        pred = pickle.load(open(pred, "rb"))["pred"]
    for sp in ("val", "test"):
        G = T[sp, "원래"]
        P = {k: tuple(map(np.asarray, pred[sp, k])) for k in G}
        lp, lg = [P[k] for k in G], [G[k] for k in G]
        A = {c: ap_of(ap, lp, lg, c) for c in B.CLS}
        r[f"{sp} 이물 mAP50-95"], r[f"{sp} 이물 mAP50"] = (float(np.mean([a[i] for a in A.values()])) for i in (0, 1))
        r.update({f"{sp} {B.CLS[c]}": A[c][0] for c in B.CLS})
        r[f"{sp} 갈변 원래"] = ap_of(ap, lp, lg, 5)[0]
        r[f"{sp} 갈변 검수"] = ap_of(ap, lp, [T[sp, "검수"][k] for k in G], 5)[0]
        # 서비스 기준 0.25: 이물 자리를 찾은 개수(이름은 따지지 않음)와 틀린 표시, 이물 크기별
        fo, D = [b[y != 5] for b, y in lg], [B.one_name(*p) for p in lp]
        F = [B.found(d[0][d[1] >= .25], g) for d, g in zip(D, fo)]
        got = [np.isin(np.arange(len(g)), f[f >= 0]) for f, g in zip(F, fo)]
        size, hit = np.concatenate([(g[:, 2:] - g[:, :2]).max(1) for g in fo if len(g)]), np.concatenate([h for h in got if len(h)])
        r[f"{sp} 찾음"], r[f"{sp} 틀린 표시"] = f"{int(hit.sum())}/{len(hit)}", int(sum((f < 0).sum() for f in F))
        for n, lo, hi in SIZES:
            m = (size >= lo) & (size < hi)
            r[f"{sp} {n}"] = f"{int(hit[m].sum())}/{int(m.sum())}"
        r[f"{sp} 갈변으로 불량이 되는 사진"] = f"{sum(bool(((p[2] == 5) & (p[1] >= .5)).any()) for p in lp)}/{len(lp)}"
    return name, r


def finals():
    """최종 모델 둘의 저장한 예측. ens_v11_2 는 이물 예측이 ens_v10_2 와 같고 갈변만 새 전담 6개로 바꾼 것이다"""
    s = importlib.util.spec_from_file_location("m101", ROOT / "scripts/101_score_faint_v11.py")
    t = importlib.util.module_from_spec(s)
    s.loader.exec_module(t)
    src = {"val": [o[:3] for o in pickle.load(open(B.CACHE / "e2e_best_model_v10_2.pkl", "rb"))],
           "test": [r[1:4] for r in pickle.load(open(B.CACHE / "final_test_v10.pkl", "rb"))]}
    new = [f"exp{361 + i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(t.CLEAN)]
    t.NEED[:], old, fin = new, {}, {}
    for sp, preds in src.items():
        _, P = t.predict(sp)
        brown = t.b.fuse([P[n] for n in new], .7)
        for p, o, (x, c) in zip(B.photos(sp), preds, brown):
            b, s_, k = map(np.asarray, o)
            old[sp, p.stem], m = (b, s_, k), k != 5
            fin[sp, p.stem] = np.concatenate([b[m], np.asarray(x, float).reshape(-1, 4)]), np.concatenate([s_[m], c]), np.concatenate([k[m], np.full(len(c), 5)])
    return {"ens_v10_2 (이전 최종)": old, "ens_v11_2 (최종)": fin}


def sizes():
    """같은 모델을 작은 입력으로 돌렸을 때 (Val 만). 예측은 scripts/130 이 만든 것을 쓴다"""
    ap, G, out = B.load_ap(), L.val_truth(), []
    for n in ("exp050_v5_s_imgsz2240_aug_seed2", "soup3_v6_cp3_seed123", "soup3_v6_cp3_seed42", "soup3_v6_cp3_seed7"):
        for z in (960, 1280, 1600, 1920, 2240):
            r = L.score(pickle.load(open(B.CACHE / f"lite_{n}_{z}.pkl", "rb")), G, ap)
            out.append({"모델": n, "입력": z, **{k: round(float(r[k]), 4) for k in ("이물 mAP50-95", "이물 mAP50")}, "0.25 찾음": r["0.25 찾음"], "0.25 틀린 표시": r["0.25 틀린 표시"]})
            print(*out[-1].values())
    return out


def table():
    use, jobs = models()[0], []
    sec = {r["구분"]: float(r["1장 초 (중앙값)"]) for r in csv.DictReader(open(SPEED, encoding="utf-8-sig"))}
    for n, (f, z) in use.items():
        if pred_file(n).exists():
            kind = shape(n)
            data = (re.search(r"_(v\d+)", n) or re.search(r"(v\d+)", f.parent.name) or [0, "v5"])[1]
            jobs.append((n, pred_file(n), {"모델": n, "모델 크기": kind, "입력": z, "데이터": data, "모델 수": 1, "PC GPU 초": sec[f"{kind} {z}"]}))
    jobs += [(n, ms, {"모델": n, "모델 크기": "11s", "입력": 2240, "데이터": "결합", "모델 수": len(ms), "PC GPU 초": sec[f"{len(ms)}개 결합"]}) for n, ms in COMBOS.items()]
    jobs += [(n, p, {"모델": n, "모델 크기": "11s", "입력": "2240 + 조각 1408", "데이터": "결합", "모델 수": 12, "PC GPU 초": sec["최종 모델"]}) for n, p in finals().items()]
    with ProcessPoolExecutor(6) as ex:
        rows = [r for _, r in ex.map(score_one, jobs)]
    rows.sort(key=lambda r: -r["val 이물 mAP50-95"])
    for r in rows:
        r.update({k: round(v, 4) for k, v in r.items() if isinstance(v, float)})
    with open(ROOT / "reports/all_models_reviewed.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader(), w.writerows(rows)
    print(len(rows), "개 채점")


if __name__ == "__main__":
    if argv[1] == "list":
        u, k = models()
        print("채점", len(u), "뺌", len(k))
        from collections import Counter
        print(Counter(z for _, z in u.values()), Counter(k.values()), "남은 예측", sum(not pred_file(n).exists() for n in u))
    else:
        {"run": run, "table": table, "sizes": sizes, "speed": speed, "boot": boot}[argv[1]](*map(int, argv[2:]))
