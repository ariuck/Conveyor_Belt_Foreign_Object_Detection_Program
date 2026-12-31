"""모델 표시를 보지 않고 사람이 갈변을 처음부터 그리는 화면과 채점. GPU 없이 된다.

    .venv/bin/python scripts/139_draw_browning.py make [폴더]     → data/review_draw/index.html + photos/ (회사 사진이라 Git 에 올리지 않는다)
    .venv/bin/python scripts/139_draw_browning.py one [파일]      → 사진까지 넣은 파일 하나 (약 19MB). 다른 컴퓨터에서 표시할 때 쓴다
    .venv/bin/python scripts/139_draw_browning.py score 갈변표시.csv   → reports/06_browning/drawn_val20.csv
이유: 지금 갈변 라벨은 대부분 모델이 찾은 자리를 AI 가 판정한 것이다. 최종 모델은 그런 곳은 96% 를 찾지만 사람이 단 곳은 58% 만 찾는다 (scripts/109 source).
정한 것 (결과를 보기 전, 2026-12-31):
  ① 사진은 Val 의 큰 두 묶음(G05 · G13)에서 10장씩 무작위로 뽑는다. 갈변 수나 모델 결과를 보고 고르지 않는다
  ② 화면에는 라벨, 모델 표시, 몇 곳인지를 보여 주지 않는다. 12칸을 다 본 사진만 채점한다
  ③ 네모가 겹치거나 중심이 가까우면(scripts/108 near) 같은 곳으로 본다. 작은 점은 손으로 그린 네모가 조금만 달라도 IoU 가 크게 낮아진다. IoU 0.5 로 센 값도 함께 적는다
  ④ 애매는 정답으로도 틀린 표시로도 세지 않는다
  ⑤ 사람이 그린 갈변 중 지금 라벨에 없는 곳이 20% 이상이면 Train 라벨도 사람이 다시 단다. 20% 미만이면 라벨을 더 달지 않는다
이 결과로 최종 모델을 바꾸지 않는다. 20장뿐이라 모델끼리 비교하기에는 적다.
"""
import base64
import csv
import importlib.util
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
argv, sys.argv = sys.argv, sys.argv[:1]
KEY = ("x1", "y1", "x2", "y2")


def rows(f):
    return list(csv.DictReader(open(f, encoding="utf-8-sig")))


def load(n, f):
    s = importlib.util.spec_from_file_location(n, ROOT / "scripts" / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def pick():
    rng, out = random.Random(139), []
    for g in ("G05", "G13"):
        out += rng.sample(sorted(Path(r["이미지 파일명"]).stem for r in rows(ROOT / "manifests/split_manifest_v6.csv") if r["split"] == "val" and r["capture_group"] == g), 10)
    rng.shuffle(out)
    return out


def make(out=ROOT / "data/review_draw"):
    out, S = Path(out), pick()
    (out / "photos").mkdir(parents=True, exist_ok=True)
    for s in S:
        shutil.copyfile(ROOT / f"data/yolo_v10/images/val/{s}.jpg", out / f"photos/{s}.jpg")
    page = (ROOT / "scripts/139_draw_browning.html").read_text(encoding="utf-8")
    assert "/*DATA*/[]" in page
    (out / "index.html").write_text(page.replace("/*DATA*/[]", json.dumps(S)), encoding="utf-8")
    print(out / "index.html", len(S), "장")


def one(out=ROOT / "data/review_draw/갈변표시.html"):
    """사진은 WebP(품질 85)로 줄여 넣는다. 크기는 원본 그대로다"""
    import cv2
    S, F = pick(), {}
    for s in S:
        im = cv2.imread(str(ROOT / f"data/yolo_v10/images/val/{s}.jpg"))
        F[s] = "data:image/webp;base64," + base64.b64encode(cv2.imencode(".webp", im, [cv2.IMWRITE_WEBP_QUALITY, 85])[1]).decode()
    page = (ROOT / "scripts/139_draw_browning.html").read_text(encoding="utf-8")
    assert "/*DATA*/[]" in page and "/*PHOTOS*/{}" in page
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(page.replace("/*DATA*/[]", json.dumps(S)).replace("/*PHOTOS*/{}", json.dumps(F)), encoding="utf-8")
    print(out, len(S), "장", round(Path(out).stat().st_size / 1e6, 1), "MB")


def pair(A, B, how):
    """A 의 앞쪽부터 B 하나에 하나씩 짝짓는다. 반환: A 마다 짝이 된 B 번호 또는 -1"""
    used, out = set(), []
    for a in A:
        c = [(how(a, b), j) for j, b in enumerate(B) if j not in used]
        v, j = max(c, default=(0, -1))
        out.append(j if v > 0 else -1)
        used.add(out[-1])
    return out


def score(f, thr=0.2):
    m, near = load("m101", "101_score_faint_v11.py"), load("m108", "108_review_sample_v11.py").near
    xy = lambda r: [float(r[k]) for k in KEY]  # noqa: E731

    def iou(a, b):
        w, h = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
        s = w * h
        return s / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - s + 1e-9)
    HOW = {"같은 자리": lambda a, b: near(a, b) * (iou(a, b) + 1e-6), "IoU 0.5": lambda a, b: iou(a, b) if iou(a, b) >= 0.5 else 0}
    D, S = rows(f), pick()
    seen = {r["stem"]: int(r["seen"]) for r in D}
    assert set(seen) <= set(S), "이 화면에서 만든 파일이 아님"
    done = [s for s in S if seen.get(s) == 12]
    print(f"다 본 사진 {len(done)} / {len(S)}")
    if not done:
        return
    names = [f"exp{361 + i}_v11_relabel_from{n[3:6]}_{n.split('_')[-1]}" for i, n in enumerate(m.CLEAN)]
    stems, P = m.predict("val")
    model = {}
    for k, (b, c) in zip(stems, m.b.fuse([P[n] for n in names], 0.70)):
        c = np.asarray(c)
        o = [i for i in np.argsort(-c) if c[i] >= thr]
        model[k] = np.asarray(b, float).reshape(-1, 4)[o].tolist()
    old, out = rows(ROOT / "manifests/kimchi_v11/browning_reviewed.csv"), []
    for how, fn in HOW.items():
        for size, lo, hi in (("전체", 0, 1e9), ("15px 미만", 0, 15), ("15px 이상", 15, 1e9)):
            r = {"세는 방법": how, "긴 변": size, "사람이 그린 갈변": 0, "모델이 찾음": 0, "지금 라벨에 있음": 0, "모델 표시": 0, "사람도 갈변": 0, "사람은 애매": 0, "지금 라벨": 0, "라벨 중 사람도 그림": 0}
            for s in done:
                me = [xy(d) for d in D if d["stem"] == s and d["kind"] == "갈변"]
                un = [xy(d) for d in D if d["stem"] == s and d["kind"] == "애매"]
                lab = [xy(q) for q in old if q["split"] == "val" and q["stem"] == s]
                big = lambda b: lo <= max(b[2] - b[0], b[3] - b[1]) < hi  # noqa: B023, E731
                hit, has = pair(model[s], me, fn), pair(lab, me, fn)
                r["사람이 그린 갈변"] += sum(map(big, me))
                r["모델이 찾음"] += sum(big(me[j]) for j in hit if j >= 0)
                r["지금 라벨에 있음"] += sum(big(me[j]) for j in has if j >= 0)
                r["모델 표시"] += sum(map(big, model[s]))
                r["사람도 갈변"] += sum(j >= 0 and big(b) for j, b in zip(hit, model[s]))
                rest = [b for j, b in zip(hit, model[s]) if j < 0]
                r["사람은 애매"] += sum(j >= 0 and big(b) for j, b in zip(pair(rest, un, fn), rest))
                r["지금 라벨"] += sum(map(big, lab))
                r["라벨 중 사람도 그림"] += sum(j >= 0 and big(b) for j, b in zip(has, lab))
            out.append(r)
            print(" | ".join(f"{k} {v}" for k, v in r.items()))
    n, k = out[0]["사람이 그린 갈변"], out[0]["지금 라벨에 있음"]
    if n:
        print(f"지금 라벨에 없는 곳 {n - k}/{n} ({1 - k / n:.0%}) →", "Train 도 사람이 다시 단다" if 1 - k / n >= 0.2 else "라벨을 더 달지 않는다")
    save = ROOT / "reports/06_browning/drawn_val20.csv"
    with open(argv[3] if argv[3:] else save, "w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, out[0], lineterminator="\n")
        w.writeheader(), w.writerows(out)


if __name__ == "__main__":
    if argv[1:2] == ["make"]:
        make(*argv[2:3])
    elif argv[1:2] == ["one"]:
        one(*argv[2:3])
    elif argv[1:2] == ["score"] and argv[2:]:
        score(argv[2])
    else:
        sys.exit(__doc__)
