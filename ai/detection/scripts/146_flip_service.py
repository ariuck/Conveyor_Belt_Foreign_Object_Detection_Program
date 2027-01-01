"""Exp 21: 처음 보는 묶음에서 좋아진 뒤집기(Exp 20)를 지금 쓰는 모델에 넣어 공식 Val 로 다시 확인한다.

    .venv/bin/python scripts/146_flip_service.py jetson     exp268. 저장된 예측(scripts/136)을 읽어 GPU 가 필요 없다
    .venv/bin/python scripts/146_flip_service.py pc         ens_soup3. GPU 필요
비교: 그대로 · 좌우 2장(두 배 걸림) · 네 방향 4장(네 배 걸림). 겹친 박스는 WBF 0.7 로 합치고 확신도 기준은 서비스와 같은 0.25
채택 기준 (결과를 보기 전에 정함, 2027-01-01. scripts/134 의 ① ~ ③ 과 같다). Test 는 읽지 않는다:
  ① 확인한 라벨과 원래 라벨 둘 다에서 이물 5종 mAP50-95 가 높다
  ② Val 사진을 1,000번 다시 뽑았을 때 90% 이상에서 높다
  ③ 찾은 이물이 줄지 않고, 틀린 표시가 5곳 넘게 늘지 않는다
결과 (exp268): 네 방향 88.58 → 88.68%, 다시 뽑아도 높은 비율 66%, 찾은 이물 509 → 507개. ② ③ 미달이라 쓰지 않는다
결과 (ens_soup3): 네 방향 89.59 → 90.11%, 찾은 이물 507개 그대로, 틀린 표시 20 → 9곳, 다시 뽑아도 높은 비율 88%. ② 미달이라 쓰지 않는다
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
s = importlib.util.spec_from_file_location("m134", ROOT / "scripts/134_retrain_reviewed_v10.py")
m134 = importlib.util.module_from_spec(s)
s.loader.exec_module(m134)
from src.fusion import weighted_box_fusion as wbf  # noqa: E402

SETS = {"그대로": ("none",), "좌우": ("none", "h"), "네 방향": ("none", "h", "v", "hv")}
FILES = {"jetson": ("exp268", ["exp268_v8_cp2_ep80_ftsyn50_seed7"]), "pc": ("ens_soup3", ["soup3_v6_cp3_seed123", "soup3_v6_cp3_seed7", "soup3_v6_cp3_seed42"])}


def views(who):
    """{(모델, 방향): {사진: (박스, 확신도, Class)}}"""
    names = FILES[who][1]
    old = pickle.load(open(ROOT / "data/yolo_v10_cache/exp15_fo_cache.pkl", "rb"))["val"]
    if all((n, f"2240_{f}") in old for n in names for f in SETS["네 방향"]):
        return {(n, f): old[n, f"2240_{f}"] for n in names for f in SETS["네 방향"]}
    save = ROOT / f"data/yolo_v10_cache/exp21_{who}.pkl"
    if not save.exists():
        import cv2
        from src import registry
        from src.ensemble import EnsembleDetector
        out = {}
        for n in names:
            for f in SETS["네 방향"]:
                det = EnsembleDetector([registry.find_weight(n)], 2240, [f])
                out[n, f] = {p.stem: det.predict_raw(cv2.imread(str(p))) for p in sorted((ROOT / "data/yolo_v10/images/val").glob("*.jpg"))}
        pickle.dump(out, open(save, "wb"))
    return pickle.load(open(save, "rb"))


def main(who):
    m, G = m134.truth("val")
    B, AP = m.B, m.B.load_ap()
    V, names, ks = views(who), FILES[who][1], list(G["원래"])
    R = {}
    for t, fs in SETS.items():
        P = {}
        for k in ks:
            q = [tuple(map(np.asarray, V[n, f][k])) for n in names for f in fs]
            b, c, y = q[0] if len(q) == 1 else map(np.asarray, wbf(q, 0.7))
            P[k] = np.asarray(b, np.float32).reshape(-1, 4), np.asarray(c, np.float32), np.asarray(y, int)
        r = {}
        for lab, g in G.items():
            D = []
            for c in B.CLS:
                p, q = [(P[k][0][P[k][2] == c], P[k][1][P[k][2] == c]) for k in ks], [np.asarray(g[k][0])[g[k][1] == c].astype(np.float32) for k in ks]
                D.append((AP.hits(p, q), p, q))
            one = lambda d, o: AP.ap(*([x[i] for i in o] for x in d))[0] if sum(len(d[2][i]) for i in o) else np.nan  # noqa: E731
            r[lab] = float(np.mean([one(d, range(len(ks))) for d in D]))
            if lab == "확인":
                rng = np.random.default_rng(0)
                r["뽑기"] = np.array([np.nanmean([one(d, o) for d in D]) for o in (rng.integers(0, len(ks), len(ks)) for _ in range(1000))])
                F = [B.found(d[0][d[1] >= 0.25], np.asarray(g[k][0])[g[k][1] != 5]) for k, d in ((k, B.one_name(*P[k])) for k in ks)]
                r["찾음"], r["틀림"] = int(sum((f >= 0).sum() for f in F)), int(sum((f < 0).sum() for f in F))
        R[t] = r
    a, rows = R["그대로"], []
    for t, r in R.items():
        up = float((r["뽑기"] > a["뽑기"]).mean())
        ok = r["확인"] > a["확인"] and r["원래"] > a["원래"] and up >= .9 and r["찾음"] >= a["찾음"] and r["틀림"] <= a["틀림"] + 5
        rows.append({"모델": FILES[who][0], "보는 방향": t, "이물 mAP50-95 (원래 라벨)": round(r["원래"], 4), "이물 mAP50-95 (확인한 라벨)": round(r["확인"], 4),
                     "다시 뽑아도 높은 비율": "" if t == "그대로" else round(up, 3), "찾은 이물": r["찾음"], "틀린 표시": r["틀림"], "기준": "" if t == "그대로" else "통과" if ok else "미달"})
        print(*rows[-1].values(), sep=" | ", flush=True)
    f = ROOT / "reports/flip_service_val.csv"
    old = [r for r in csv.DictReader(open(f, encoding="utf-8-sig")) if r["모델"] != FILES[who][0]] if f.exists() else []
    with open(f, "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, rows[0], lineterminator="\n")
        w.writeheader(), w.writerows(old + rows)


if __name__ == "__main__":
    if argv[1:] in (["jetson"], ["pc"]):
        main(argv[1])
    else:
        sys.exit(__doc__)
